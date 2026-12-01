# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.9.1", "transformers==4.57.1", "accelerate==1.9.0", "safetensors==0.6.2", "huggingface-hub==0.36.0",
#   "sentencepiece==0.2.0", "protobuf==6.31.1", "pyarrow==21.0.0",
# ]
# ///
"""Tandem v2 hub: one shared translator between two model families, through hidden states (stage 1 only).

A source model's residual stream at eight evenly spaced depths is projected per model into a shared width,
pooled into two slots per token, and refined by local self-attention (the encoder memory). For the target, eight
latent depth slots per token start from the target's own token embedding, attend locally to each other and to the
last eight source tokens' memory, and are mixed per target layer and projected per model into that layer's
residual input. The target's frozen input norm and K/V projections turn it into K/V. Stage 1 fits pre-RoPE K/V
with per-head normalized squared error; both language models run without gradients. Directions: A->B, B->A,
and self-reconstruction A->A, B->B.

  hub.py speed --length 8192           -> receiver-only time for hub + cache versus native prefill, per target
  hub.py train --minutes 150 --out DIR  -> DIR/hub.pt, DIR/log.jsonl
"""
import argparse
import bisect
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers import DynamicCache

from hub_kv import MODELS, kv_from_hidden, load, rotate_half

WIDTH, SAMPLED, SLOTS, LATENT, WINDOW = 512, 8, 2, 8, 8


def sampled_layers(count):
    """Eight evenly spaced residual depths from the embeddings (0) to the last layer's output (count)."""
    return [round(i * count / (SAMPLED - 1)) for i in range(SAMPLED)]


def local_index(last, window, device):
    """For each query position, the window of indices ending at last[i] (oldest first), and a validity mask."""
    last = torch.as_tensor(last, device=device)
    index = last[:, None] - torch.arange(window - 1, -1, -1, device=device)
    return index.clamp(min=0), (index >= 0) & (last[:, None] >= 0)


class Attention(nn.Module):
    """Queries [N, q, d] attend to gathered keys [N, k, d] with a learned bias per head and key slot."""

    def __init__(self, keys, heads=8):
        super().__init__()
        self.heads = heads
        self.norm, self.q, self.kv = nn.RMSNorm(WIDTH), nn.Linear(WIDTH, WIDTH, bias=False), nn.Linear(WIDTH, 2 * WIDTH, bias=False)
        self.o = nn.Linear(WIDTH, WIDTH, bias=False)
        self.bias = nn.Parameter(torch.zeros(heads, keys))

    def forward(self, x, memory, mask, extra=None):
        n, qn, _ = x.shape
        h, d = self.heads, WIDTH // self.heads
        q = self.q(self.norm(x)).view(n, qn, h, d).transpose(1, 2)  # [N, H, q, d]
        k, v = self.kv(memory).chunk(2, -1)
        k, v = (t.view(n, -1, h, d).transpose(1, 2) for t in (k, v))  # [N, H, k, d]
        logits = q @ k.transpose(-1, -2) / math.sqrt(d) + self.bias[None, :, None, :]
        if extra is not None:  # [N, H, k]: a per-key bias computed outside, such as character alignment.
            logits = logits + extra[:, :, None, :]
        weights = logits.masked_fill(~mask[:, None, None, :], float('-inf')).softmax(-1).nan_to_num(0.0)
        return x + self.o((weights @ v).transpose(1, 2).reshape(n, qn, WIDTH))


class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm, self.up, self.down = nn.RMSNorm(WIDTH), nn.Linear(WIDTH, 6 * WIDTH, bias=False), nn.Linear(3 * WIDTH, WIDTH, bias=False)

    def forward(self, x):
        a, b = self.up(self.norm(x)).chunk(2, -1)
        return x + self.down(F.silu(a) * b)


def gather(states, index, mask):
    """states [M, s, d] gathered by index [N, w] into [N, w*s, d], with a matching mask [N, w*s]."""
    n, w = index.shape
    return states[index].reshape(n, w * states.shape[1], WIDTH), mask[:, :, None].expand(n, w, states.shape[1]).reshape(n, -1)


class Hub(nn.Module):
    def __init__(self, configs, encoder_blocks=2, decoder_blocks=4, align=False):
        super().__init__()
        self.align = nn.Linear(2, 8) if align else None  # Character overlap and offset -> cross-attention bias.
        self.names = list(configs)
        self.inputs = nn.ModuleDict({m: nn.ModuleList(nn.Sequential(nn.RMSNorm(c['hidden']), nn.Linear(c['hidden'], WIDTH))
                                                      for _ in range(SAMPLED)) for m, c in configs.items()})
        self.pool = nn.Parameter(torch.zeros(SLOTS, SAMPLED))  # Softmax over sampled depths, per memory slot.
        self.encoder = nn.ModuleList(nn.ModuleList((Attention(WINDOW * SLOTS), SwiGLU())) for _ in range(encoder_blocks))
        self.seed = nn.ModuleDict({m: nn.Sequential(nn.RMSNorm(c['hidden']), nn.Linear(c['hidden'], WIDTH)) for m, c in configs.items()})
        self.latent = nn.Parameter(torch.randn(LATENT, WIDTH) * 0.02)
        self.decoder = nn.ModuleList(nn.ModuleList((Attention(WINDOW * LATENT), Attention(WINDOW * SLOTS), SwiGLU()))
                                     for _ in range(decoder_blocks))
        self.norm = nn.RMSNorm(WIDTH)
        self.mix = nn.ParameterDict({m: nn.Parameter(torch.zeros(c['layers'], LATENT)) for m, c in configs.items()})
        self.film = nn.ParameterDict({m: nn.Parameter(torch.zeros(c['layers'], 2, WIDTH)) for m, c in configs.items()})
        self.outputs = nn.ModuleDict({m: nn.Linear(WIDTH, c['hidden']) for m, c in configs.items()})
        for m in configs:
            nn.init.zeros_(self.outputs[m].weight)
            nn.init.zeros_(self.outputs[m].bias)

    def memory(self, source, states):
        """Source memory [S, slots, d] from sampled residual states [8, S, hidden]."""
        dtype = self.latent.dtype
        x = torch.stack([f(s.to(dtype)) for f, s in zip(self.inputs[source], states)], 1)  # [S, 8, d]
        x = torch.einsum('ps,nsd->npd', self.pool.softmax(-1), x)
        index, mask = local_index(torch.arange(len(x), device=x.device), WINDOW, x.device)
        for attention, mlp in self.encoder:
            keys, keep = gather(x, index, mask)
            x = mlp(attention(x, keys, keep))
        return x

    def forward(self, source, target, states, embeddings, last, zero_memory=False, features=None, dropout=0.0):
        """Per-layer residual inputs [layer, N, hidden] for target tokens; last[t] = latest source token for t.

        zero_memory replaces the source memory with zeros: what the target side alone predicts.
        """
        memory = self.memory(source, states)
        if zero_memory:
            memory = torch.zeros_like(memory)
        e = embeddings.to(self.latent.dtype)
        if dropout and self.training:  # Hide some target tokens so the decoder must read the source memory.
            e = e * (torch.rand(len(e), 1, device=e.device) >= dropout)
        y = self.seed[target](e)[:, None] + self.latent  # [N, latent, d]
        own, own_mask = local_index(torch.arange(len(y), device=y.device), WINDOW, y.device)
        cross, cross_mask = local_index(last, WINDOW, y.device)
        extra = None
        if self.align is not None and features is not None:  # [N, W, 2] -> [N, H, W * slots]
            extra = self.align(features.to(y.dtype)).permute(0, 2, 1).repeat_interleave(SLOTS, -1)
        for self_attention, cross_attention, mlp in self.decoder:
            keys, keep = gather(y, own, own_mask)
            y = self_attention(y, keys, keep)
            keys, keep = gather(memory, cross, cross_mask)
            y = mlp(cross_attention(y, keys, keep, extra))
        y = self.norm(y)
        mixed = torch.einsum('lk,nkd->lnd', self.mix[target].softmax(-1), y)
        scale, shift = self.film[target].unbind(1)
        mixed = mixed * (1 + scale[:, None]) + shift[:, None]
        return e[None] + self.outputs[target](mixed)  # Residual around the token embedding.


def latest_source(source_offsets, target_offsets):
    """For each target token, the index of the last source token starting before the target token ends."""
    starts = [s for s, _ in source_offsets]
    return [bisect.bisect_left(starts, end) - 1 if end > start else -1 for start, end in target_offsets]


def alignment(source_offsets, target_offsets, last, device):
    """[N, W, 2] per target token and window source token: character overlap share and centre offset / 16."""
    out = torch.zeros(len(target_offsets), WINDOW, 2)
    for t, ((ts, te), end) in enumerate(zip(target_offsets, last)):
        for w in range(WINDOW):
            i = end - (WINDOW - 1 - w)
            if end < 0 or i < 0:
                continue
            ss, se = source_offsets[i]
            out[t, w, 0] = max(0, min(se, te) - max(ss, ts)) / max(1, te - ts)
            out[t, w, 1] = max(-4.0, min(4.0, ((ss + se) - (ts + te)) / 32))
    return out.to(device)


def tokenize(tokenizer, text, limit):
    """Token IDs with the model's own BOS if it uses one, character offsets (BOS gets (0, 0)), cut to limit."""
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded.input_ids, encoded.offset_mapping
    bos = tokenizer.bos_token_id if tokenizer('a').input_ids[0] == tokenizer.bos_token_id else None
    if bos is not None:
        ids, offsets = [bos] + ids, [(0, 0)] + offsets
    return ids[:limit], offsets[:limit]


def passages(count, seed=20261201):
    """Training text: WikiText-103 openings and SQuAD / RACE train passages from the v1 mix (no questions)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'kv_translation'))
    from data import wiki_cases
    from mcq import items
    texts = [c.prompt.split('\n\nQuestion: ')[0].removeprefix('Passage:\n') for c in wiki_cases(count // 2)]
    for task in ('squad-train', 'race-train'):
        texts += [c.prompt.split('\n\nQuestion: ')[0].removeprefix('Passage:\n') for c, _, _ in items(task, count // 4)]
    random.Random(seed).shuffle(texts)
    return texts


class Pair:
    """Both frozen models and tokenizers on one GPU."""

    def __init__(self):
        self.tokenizers, self.models = {}, {}
        for name in MODELS:
            self.tokenizers[name], self.models[name] = load(name)
            self.models[name].requires_grad_(False)

    def configs(self):
        return {m: {'hidden': x.config.hidden_size, 'layers': x.config.num_hidden_layers} for m, x in self.models.items()}

    @torch.no_grad()
    def states(self, name, ids):
        model = self.models[name]
        out = model(input_ids=torch.tensor([ids], device=model.device), output_hidden_states=True)
        return out.hidden_states  # Embeddings, then each layer's output: count + 1 tensors [1, token, hidden].


def pre_rope(model, layer, x):
    """Pre-RoPE keys and values [token, kv heads, dim] from residual inputs x [token, hidden]; grads flow to x."""
    block = model.model.layers[layer]
    attention, config = block.self_attn, model.config
    dim = getattr(config, 'head_dim', None) or config.hidden_size // config.num_attention_heads
    h = block.input_layernorm(x.to(model.dtype))
    k = attention.k_proj(h).view(len(x), -1, dim)
    if hasattr(attention, 'k_norm'):
        k = attention.k_norm(k)
    return k.float(), attention.v_proj(h).view(len(x), -1, dim).float()


def stage1_loss(pair, hub, source, target, text, limit, zero_memory=False, dropout=0.0):
    tokens = {m: tokenize(pair.tokenizers[m], text, limit) for m in (source, target)}
    (s_ids, s_off), (t_ids, t_off) = tokens[source], tokens[target]
    source_states = pair.states(source, s_ids)
    target_states = pair.states(target, t_ids) if target != source else source_states
    picks = sampled_layers(pair.models[source].config.num_hidden_layers)
    states = [source_states[i][0] for i in picks]
    model = pair.models[target]
    embeddings = target_states[0][0]
    last = latest_source(s_off, t_off)
    features = alignment(s_off, t_off, last, embeddings.device) if hub.align is not None else None
    predicted = hub(source, target, states, embeddings, last, zero_memory, features, dropout)
    keep = torch.tensor([o[1] > o[0] for o in t_off], device=embeddings.device)  # Skip BOS: it stays native.
    total = 0.0
    for layer in range(model.config.num_hidden_layers):
        with torch.no_grad():
            k, v = pre_rope(model, layer, target_states[layer][0])
        pk, pv = pre_rope(model, layer, predicted[layer])
        for a, b in ((pk, k), (pv, v)):
            scale = b[keep].pow(2).mean((0, 2), keepdim=True).clamp(min=1e-6)  # Per head.
            total = total + ((a[keep] - b[keep]).pow(2) / scale).mean()
    return total / (2 * model.config.num_hidden_layers)


def train(args):
    pair = Pair()
    device = next(iter(pair.models.values())).device
    hub = Hub(pair.configs(), align=args.align).to(device)
    if args.resume:  # Continue stage 1 from a saved hub with a fresh schedule.
        hub.load_state_dict(torch.load(args.resume, map_location=device, weights_only=False)['state'])
    print(f'hub parameters {sum(p.numel() for p in hub.parameters()) / 1e6:.1f}M', flush=True)
    optimizer = torch.optim.AdamW(hub.parameters(), lr=args.lr, weight_decay=0.01)
    total = args.steps
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda n: min(1.0, (n + 1) / args.warmup) * (
        args.floor + (1 - args.floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, n / total)))))
    texts = passages(args.texts)
    held, texts = texts[:args.held], texts[args.held:]
    names = list(MODELS)
    directions = [(names[0], names[1], 0.375), (names[1], names[0], 0.375), (names[0], names[0], 0.125), (names[1], names[1], 0.125)]
    choose, log, started = random.Random(20261201), (args.out / 'log.jsonl').open('a'), time.time()

    def evaluate(zero_memory=False):
        hub.eval()
        with torch.no_grad():
            return {f'{s}->{t}': sum(stage1_loss(pair, hub, s, t, x, args.limit, zero_memory).item() for x in held) / len(held)
                    for s, t, _ in directions}

    if args.ablate:  # Held error with the source memory and without it, then stop.
        print(json.dumps({'held': evaluate(), 'held_zero_memory': evaluate(True)}), flush=True)
        return

    record = {'step': 0, 'held': evaluate()}
    print(json.dumps(record), flush=True)
    log.write(json.dumps(record) + '\n')
    step, running = 0, []
    while step < total and time.time() - started < args.minutes * 60:
        u, edge = choose.random(), 0.0
        for s, t, share in directions:
            edge += share
            if u < edge:
                break
        hub.train()
        loss = stage1_loss(pair, hub, s, t, texts[step % len(texts)], args.limit, dropout=args.dropout)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(hub.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        running.append(loss.item())
        step += 1
        if step % args.every == 0 or step == total:
            record = {'step': step, 'train': sum(running) / len(running), 'held': evaluate(),
                      'minutes': (time.time() - started) / 60}
            running.clear()
            print(json.dumps(record), flush=True)
            log.write(json.dumps(record) + '\n')
            log.flush()
            torch.save({'state': hub.state_dict(), 'configs': pair.configs(), 'models': MODELS, 'step': step,
                        'align': args.align, 'dropout': args.dropout},
                       args.out / 'hub.pt')
    print('TRAIN DONE', flush=True)


@torch.no_grad()
def speed(args):
    pair = Pair()
    device = next(iter(pair.models.values())).device
    hub = Hub(pair.configs()).to(device, torch.bfloat16).eval()
    text = ' '.join(passages(400))  # Long enough for any length.
    names = list(MODELS)

    def timed(fn, repeats=5):
        fn()
        torch.cuda.synchronize()
        values = []
        for _ in range(repeats):
            start = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            values.append((time.perf_counter() - start) * 1000)
        return sorted(values)[len(values) // 2]

    for source, target in ((names[0], names[1]), (names[1], names[0])):
        model = pair.models[target]
        s_ids, s_off = tokenize(pair.tokenizers[source], text, args.length)
        t_ids, t_off = tokenize(pair.tokenizers[target], text, args.length)
        suffix = pair.tokenizers[target]('\nQuestion: What is this about?\nAnswer:', add_special_tokens=False).input_ids
        states = pair.states(source, s_ids)
        picks = [states[i][0].to(torch.bfloat16) for i in sampled_layers(pair.models[source].config.num_hidden_layers)]
        last = latest_source(s_off, t_off)
        embeddings = model.model.embed_tokens(torch.tensor(t_ids, device=device))
        positions = torch.arange(len(t_ids), device=device)

        def native():
            model(input_ids=torch.tensor([t_ids + suffix], device=device), logits_to_keep=1)

        def hubbed():
            x = hub(source, target, picks, embeddings, last)
            cache = DynamicCache(config=model.config)
            for layer in range(model.config.num_hidden_layers):
                cache.update(*kv_from_hidden(model, layer, x[layer], positions), layer)
            pos = torch.arange(len(t_ids), len(t_ids) + len(suffix), device=device)
            model(input_ids=torch.tensor([suffix], device=device), past_key_values=cache, cache_position=pos,
                  position_ids=pos[None], logits_to_keep=1)
        n, h = timed(native), timed(hubbed)
        memory = torch.cuda.max_memory_allocated() / 2 ** 30
        print(json.dumps({'source': source, 'target': target, 'tokens': len(t_ids), 'native_ms': n, 'hub_ms': h,
                          'speedup': n / h, 'peak_gb': memory}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('speed', 'train'))
    parser.add_argument('--resume', type=Path, help='Start from this hub.pt')
    parser.add_argument('--dropout', type=float, default=0.0, help='Share of target token embeddings hidden in training')
    parser.add_argument('--align', action='store_true', help='Character alignment bias in cross-attention')
    parser.add_argument('--ablate', action='store_true', help='With --resume: held error with and without memory')
    parser.add_argument('--length', type=int, default=8192)
    parser.add_argument('--limit', type=int, default=2048, help='Training tokens per text')
    parser.add_argument('--texts', type=int, default=20000)
    parser.add_argument('--held', type=int, default=16)
    parser.add_argument('--steps', type=int, default=8000)
    parser.add_argument('--minutes', type=float, default=150)
    parser.add_argument('--every', type=int, default=500)
    parser.add_argument('--warmup', type=int, default=200)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--floor', type=float, default=0.1, help='Cosine decays the learning rate to this share')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.command == 'speed':
        speed(args)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        train(args)


if __name__ == '__main__':
    main()
