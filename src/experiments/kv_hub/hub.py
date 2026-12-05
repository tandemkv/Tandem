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

  hub.py speed --length 8192 32768     -> receiver-only time for hub + cache versus native prefill, per target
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

from hub_kv import MODELS, kv_from_hidden, load, project, rotate

WIDTH, SAMPLED, SLOTS, LATENT, WINDOW = 512, 8, 2, 8, 8
# Tokens of overlap between tiles. Every hub block looks back WINDOW - 1 tokens, so 2 encoder blocks reach 14 tokens
# back and 4 decoder blocks reach 28; with 32 the tiled output equals the untiled output.
HALO = 32


def sampled_layers(count, sampled=SAMPLED):
    """Evenly spaced residual depths from the embeddings (0) to the last layer's output (count)."""
    return [round(i * count / (sampled - 1)) for i in range(sampled)]


def local_index(last, window, device):
    """For each query position, the window of indices ending at last[i] (oldest first), and a validity mask."""
    last = torch.as_tensor(last, device=device)
    index = last[:, None] - torch.arange(window - 1, -1, -1, device=device)
    return index.clamp(min=0), (index >= 0) & (last[:, None] >= 0)


class Attention(nn.Module):
    """Queries [N, q, d] attend to gathered keys [N, k, d] with a learned bias per head and key slot."""

    def __init__(self, keys, width=WIDTH, heads=8):
        super().__init__()
        self.heads, self.width = heads, width
        self.norm, self.q, self.kv = nn.RMSNorm(width), nn.Linear(width, width, bias=False), nn.Linear(width, 2 * width, bias=False)
        self.o = nn.Linear(width, width, bias=False)
        self.bias = nn.Parameter(torch.zeros(heads, keys))

    def forward(self, x, memory, mask, extra=None):
        n, qn, _ = x.shape
        h, d = self.heads, self.width // self.heads
        q = self.q(self.norm(x)).view(n, qn, h, d).transpose(1, 2)  # [N, H, q, d]
        k, v = self.kv(memory).chunk(2, -1)
        k, v = (t.view(n, -1, h, d).transpose(1, 2) for t in (k, v))  # [N, H, k, d]
        logits = q @ k.transpose(-1, -2) / math.sqrt(d) + self.bias[None, :, None, :]
        if extra is not None:  # [N, H, k]: a per-key bias computed outside, such as character alignment.
            logits = logits + extra[:, :, None, :]
        weights = logits.masked_fill(~mask[:, None, None, :], float('-inf')).softmax(-1).nan_to_num(0.0)
        return x + self.o((weights @ v).transpose(1, 2).reshape(n, qn, self.width))


class SwiGLU(nn.Module):
    def __init__(self, width=WIDTH):
        super().__init__()
        self.norm, self.up, self.down = nn.RMSNorm(width), nn.Linear(width, 6 * width, bias=False), nn.Linear(3 * width, width, bias=False)

    def forward(self, x):
        a, b = self.up(self.norm(x)).chunk(2, -1)
        return x + self.down(F.silu(a) * b)


def gather(states, index, mask):
    """states [M, s, d] gathered by index [N, w] into [N, w*s, d], with a matching mask [N, w*s]."""
    n, w = index.shape
    return states[index].reshape(n, w * states.shape[1], states.shape[2]), mask[:, :, None].expand(n, w, states.shape[1]).reshape(n, -1)


class Hub(nn.Module):
    def __init__(self, configs, encoder_blocks=2, decoder_blocks=4, align=False, width=WIDTH, sampled=SAMPLED,
                 slots=SLOTS, latent=LATENT, layered=(), direct=None, cross=WINDOW, factorized=False):
        super().__init__()
        self.shape = {'width': width, 'sampled': sampled, 'slots': slots, 'latent': latent,  # Saved with the weights.
                      'layered': list(layered), 'direct': dict(direct or {}), 'cross': cross, 'factorized': factorized}
        self.slots = slots
        self.align = nn.Linear(2, 8) if align else None  # Character overlap and offset -> cross-attention bias.
        self.names = list(configs)
        self.inputs = nn.ModuleDict({m: nn.ModuleList(nn.Sequential(nn.RMSNorm(c['hidden']), nn.Linear(c['hidden'], width))
                                                      for _ in range(sampled)) for m, c in configs.items()})
        self.pool = nn.Parameter(torch.zeros(slots, sampled))  # Softmax over sampled depths, per memory slot.
        self.encoder = nn.ModuleList(nn.ModuleList((Attention(WINDOW * slots, width), SwiGLU(width)))
                                     for _ in range(encoder_blocks))
        self.seed = nn.ModuleDict({m: nn.Sequential(nn.RMSNorm(c['hidden']), nn.Linear(c['hidden'], width)) for m, c in configs.items()})
        self.latent = nn.Parameter(torch.randn(latent, width) * 0.02)
        # Each decoder block: self-attention over the last WINDOW target tokens, cross-attention to the last `cross`
        # source tokens, and an MLP. Factorized self-attention is cheaper at many slots: each slot attends to the
        # same slot of the last WINDOW tokens, then the slots of one token attend to each other.
        own = ((Attention(WINDOW, width), Attention(latent, width)) if factorized else (Attention(WINDOW * latent, width),))
        self.decoder = nn.ModuleList(nn.ModuleList((*own, Attention(cross * slots, width), SwiGLU(width)))
                                     for _ in range(decoder_blocks))
        self.norm = nn.RMSNorm(width)
        self.mix = nn.ParameterDict({m: nn.Parameter(torch.zeros(c['layers'], latent)) for m, c in configs.items()})
        self.film = nn.ParameterDict({m: nn.Parameter(torch.zeros(c['layers'], 2, width)) for m, c in configs.items()})
        # One output projection per model, or one per target layer for `layered` models (all start at zero).
        self.outputs = nn.ModuleDict({m: nn.Linear(width, c['hidden']) for m, c in configs.items() if m not in layered})
        for m in self.outputs:
            nn.init.zeros_(self.outputs[m].weight)
            nn.init.zeros_(self.outputs[m].bias)
        self.layer_outputs = nn.ParameterDict({m: nn.Parameter(torch.zeros(configs[m]['layers'], width, configs[m]['hidden']))
                                               for m in layered})
        self.layer_biases = nn.ParameterDict({m: nn.Parameter(torch.zeros(configs[m]['layers'], 1, configs[m]['hidden']))
                                              for m in layered})
        # `direct` models get pre-RoPE K/V straight from the decoder slots and seed: a rank-r linear map, then a
        # per-(layer, K/V, head) affine rescale around the native mean. {model: {'rank', 'heads', 'dim'}}.
        features = latent * width + width + 1
        self.direct_u = nn.ParameterDict({m: nn.Parameter(torch.zeros(features, d['rank'])) for m, d in self.shape['direct'].items()})
        self.direct_v = nn.ParameterDict({m: nn.Parameter(torch.zeros(d['rank'], configs[m]['layers'] * 2 * d['heads'] * d['dim']))
                                          for m, d in self.shape['direct'].items()})
        self.direct_mu = nn.ParameterDict({m: nn.Parameter(torch.zeros(configs[m]['layers'], 2, d['heads'], d['dim']))
                                           for m, d in self.shape['direct'].items()})
        self.direct_scale = nn.ParameterDict({m: nn.Parameter(torch.ones(configs[m]['layers'], 2, d['heads']))
                                              for m, d in self.shape['direct'].items()})

    def picks(self, count):
        """The source residual depths this hub reads, for a model with count layers."""
        return sampled_layers(count, self.shape['sampled'])

    def owned(self, name, model):
        """Whether parameter `name` belongs to `model` alone (its input, seed, mix, FiLM and output layers)."""
        return any(name.startswith(f'{part}.{model}.') or name == f'{part}.{model}'
                   for part in ('inputs', 'seed', 'mix', 'film', 'outputs', 'layer_outputs', 'layer_biases',
                                'direct_u', 'direct_v', 'direct_mu', 'direct_scale'))

    def onboard(self, state, new):
        """Load a trained hub without `new`, then train only `new`'s own layers: the rest stays bit-identical."""
        missing, unexpected = self.load_state_dict(state, strict=False)
        assert not unexpected and all(self.owned(n, new) for n in missing), (missing, unexpected)
        for n, p in self.named_parameters():
            p.requires_grad_(self.owned(n, new))

    @classmethod
    def load(cls, saved, device):
        hub = cls(saved['configs'], align=saved.get('align', False), **saved.get('shape', {})).to(device)
        hub.load_state_dict(saved['state'])
        return hub

    def memory(self, source, states, tile=None):
        """Source memory [S, slots, d] from sampled residual states [sampled, S, hidden], in tiles if given."""
        if tile and len(states[0]) > tile:
            parts = []
            for start in range(0, len(states[0]), tile):
                low = max(0, start - HALO)
                parts.append(self.memory(source, [s[low:start + tile] for s in states])[start - low:])
            return torch.cat(parts)
        dtype = self.latent.dtype
        x = torch.stack([f(s.to(dtype)) for f, s in zip(self.inputs[source], states)], 1)  # [S, 8, d]
        x = torch.einsum('ps,nsd->npd', self.pool.softmax(-1), x)
        index, mask = local_index(torch.arange(len(x), device=x.device), WINDOW, x.device)
        for attention, mlp in self.encoder:
            keys, keep = gather(x, index, mask)
            x = mlp(attention(x, keys, keep))
        return x

    def features(self, target, slots, embeddings):
        """Per-token features for a direct model: flattened decoder slots, its seed, and a bias column."""
        seed = self.seed[target](embeddings.to(self.latent.dtype))
        return torch.cat((slots.flatten(1), seed, torch.ones(len(seed), 1, device=seed.device, dtype=seed.dtype)), 1)

    def direct_kv(self, target, features, scale=None):
        """Pre-RoPE keys and values [layer, 2, N, heads, dim] for a direct model."""
        mu = self.direct_mu[target]
        layers, _, heads, dim = mu.shape
        y = (features @ self.direct_u[target]) @ self.direct_v[target]
        y = y.view(len(features), layers, 2, heads, dim).permute(1, 2, 0, 3, 4)
        scale = self.direct_scale[target] if scale is None else scale
        return mu[:, :, None] + scale[:, :, None, :, None] * (y - mu[:, :, None])

    def mixed(self, target, y):
        """Per-layer decoder features [layer, N, d] for the target, from normalized slots y [N, latent, d]."""
        mixed = torch.einsum('lk,nkd->lnd', self.mix[target].softmax(-1), y)
        scale, shift = self.film[target].unbind(1)
        return mixed * (1 + scale[:, None]) + shift[:, None]

    def forward(self, source, target, states, embeddings, last, zero_memory=False, features=None, dropout=0.0,
                slots_only=False, tile=None):
        """Per-layer residual inputs [layer, N, hidden] for target tokens; last[t] = latest source token for t.

        zero_memory replaces the source memory with zeros: what the target side alone predicts. tile runs the
        source and target in tiles of that many tokens, with the same result and bounded activation memory.
        """
        memory = self.memory(source, states, tile)
        if zero_memory:
            memory = torch.zeros_like(memory)
        e = embeddings.to(self.latent.dtype)
        if dropout and self.training:  # Hide some target tokens so the decoder must read the source memory.
            e = e * (torch.rand(len(e), 1, device=e.device) >= dropout)
        if tile and len(e) > tile:
            parts = []
            for start in range(0, len(e), tile):
                low, end = max(0, start - HALO), start + tile
                part = self.decode(target, memory, e[low:end], last[low:end],
                                   None if features is None else features[low:end], slots_only)
                parts.append(part[start - low:] if slots_only else part[:, start - low:])
            return torch.cat(parts, 0 if slots_only else 1)
        return self.decode(target, memory, e, last, features, slots_only)

    def decode(self, target, memory, e, last, features=None, slots_only=False):
        """Per-layer residual inputs for target embeddings e, reading the source memory through last."""
        y = self.seed[target](e)[:, None] + self.latent  # [N, latent, d]
        own, own_mask = local_index(torch.arange(len(y), device=y.device), WINDOW, y.device)
        cross, cross_mask = local_index(last, self.shape['cross'], y.device)
        extra = None
        if self.align is not None and features is not None:  # [N, W, 2] -> [N, H, W * slots]
            extra = self.align(features.to(y.dtype)).permute(0, 2, 1).repeat_interleave(self.slots, -1)
        n, slots, width = y.shape
        for *self_attention, cross_attention, mlp in self.decoder:
            if len(self_attention) == 2:  # Factorized: per slot across tokens, then across slots within a token.
                across, within = self_attention
                keys = y[own].permute(0, 2, 1, 3).reshape(n * slots, WINDOW, width)
                keep = own_mask[:, None].expand(n, slots, WINDOW).reshape(n * slots, WINDOW)
                y = across(y.reshape(n * slots, 1, width), keys, keep).view(n, slots, width)
                y = within(y, y, torch.ones(n, slots, dtype=torch.bool, device=y.device))
            else:
                keys, keep = gather(y, own, own_mask)
                y = self_attention[0](y, keys, keep)
            keys, keep = gather(memory, cross, cross_mask)
            y = mlp(cross_attention(y, keys, keep, extra))
        if slots_only:  # The normalized decoder slots [N, latent, d], before the per-model mix and projection.
            return self.norm(y)
        mixed = self.mixed(target, self.norm(y))
        if target in self.layer_outputs:
            return e[None] + torch.bmm(mixed, self.layer_outputs[target]) + self.layer_biases[target]
        return e[None] + self.outputs[target](mixed)  # Residual around the token embedding.

def layered(saved, models):
    """The saved hub with each model's shared output projection copied to every target layer: same outputs."""
    state, shape = dict(saved['state']), dict(saved.get('shape', {}))
    shape['layered'] = list(shape.get('layered', []))
    for m in models:
        if m in shape['layered']:
            continue
        weight, bias = state.pop(f'outputs.{m}.weight'), state.pop(f'outputs.{m}.bias')
        layers = saved['configs'][m]['layers']
        state[f'layer_outputs.{m}'] = weight.T[None].repeat(layers, 1, 1).contiguous()
        state[f'layer_biases.{m}'] = bias[None, None].repeat(layers, 1, 1).contiguous()
        shape['layered'].append(m)
    return {**saved, 'state': state, 'shape': shape}

def widen(state, hub, pad=-3.0):
    """A saved state reshaped for `hub`: wider cross-attention windows and per-layer projections.

    Shared output projections are copied to every target layer (same outputs). A cross-attention key bias trained on
    a narrower window is centred per head, and the new, older keys get bias `pad`, so most attention stays on the
    keys the hub was trained on while gradients still reach the new ones.
    """
    state = layered({'state': state, 'configs': {m: {'layers': len(hub.mix[m])} for m in hub.names}},
                    [m for m in hub.shape['layered'] if f'outputs.{m}.weight' in state])['state']
    for name, value in hub.state_dict().items():
        old = state.get(name)
        if name.endswith('.bias') and name.startswith('decoder.') and old is not None and old.shape != value.shape:
            old = old - old.mean(-1, keepdim=True)
            new = torch.full((old.shape[0], value.shape[1] - old.shape[1]), pad, dtype=old.dtype, device=old.device)
            state[name] = torch.cat((new, old), 1)  # Keys run oldest first: the old window is the newest part.
    return state


def latest_source(source_offsets, target_offsets):
    """For each target token, the index of the last source token starting before the target token ends."""
    starts = [s for s, _ in source_offsets]
    return [bisect.bisect_left(starts, end) - 1 if end > start else -1 for start, end in target_offsets]


def alignment(source_offsets, target_offsets, last, device, window=WINDOW):
    """[N, W, 2] per target token and window source token: character overlap share and centre offset / 16."""
    out = torch.zeros(len(target_offsets), window, 2)
    for t, ((ts, te), end) in enumerate(zip(target_offsets, last)):
        for w in range(window):
            i = end - (window - 1 - w)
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


def passages(count, seed=20261201, words=1500):
    """Training text: WikiText-103 openings (up to `words` words) and SQuAD / RACE train passages (no questions)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'kv_translation'))
    from data import wiki_cases
    from mcq import items
    texts = [c.prompt.split('\n\nQuestion: ')[0].removeprefix('Passage:\n') for c in wiki_cases(count // 2, words=words)]
    for task in ('squad-train', 'race-train'):
        texts += [c.prompt.split('\n\nQuestion: ')[0].removeprefix('Passage:\n') for c, _, _ in items(task, count // 4)]
    random.Random(seed).shuffle(texts)
    return texts


PAIR = ('qwen3', 'mistral')  # The original pair; a third model joins with --models and --new.


class Pair:
    """The frozen models and tokenizers on one GPU."""

    def __init__(self, names=PAIR):
        self.tokenizers, self.models = {}, {}
        for name in names:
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
    return project(model, layer, x, 'k').float(), project(model, layer, x, 'v').float()


def rope(model, layer, x, positions):
    """x [token, heads, dim] rotated as the model does, in x's dtype."""
    return rotate(model, layer, x, positions)[0].transpose(0, 1).to(x.dtype)


def queries(model, layer, x):
    """Pre-RoPE native queries [token, heads, dim] from residual inputs x (Qwen3 normalizes each query head)."""
    return project(model, layer, x, 'q').float()


def attention_error(q, k, v, nk, nv, picked):
    """Per-head normalized error of causal attention outputs at picked query positions, hub K/V vs native."""
    group = q.shape[1] // k.shape[1]
    k, v, nk, nv = (t.repeat_interleave(group, 1) for t in (k, v, nk, nv))
    q = q[picked]
    allowed = torch.arange(len(k), device=k.device)[None] <= picked[:, None]  # [P, N]
    outputs = []
    for keys, values in ((k, v), (nk, nv)):
        logits = torch.einsum('phd,nhd->hpn', q, keys) / math.sqrt(q.shape[-1])
        weights = logits.masked_fill(~allowed[None], float('-inf')).softmax(-1)
        outputs.append(torch.einsum('hpn,nhd->phd', weights, values))
    scale = outputs[1].pow(2).mean((0, 2), keepdim=True).clamp(min=1e-6)
    return ((outputs[0] - outputs[1]).pow(2) / scale).mean()


def stage1_loss(pair, hub, source, target, text, limit, zero_memory=False, dropout=0.0, sink=0, attention=0.0,
                probes=64):
    """Per-head normalized pre-RoPE K/V error; with attention > 0, blended with attention-output error at
    `probes` sampled native queries (the native K/V stand in at positions that stay native)."""
    tokens = {m: tokenize(pair.tokenizers[m], text, limit) for m in (source, target)}
    (s_ids, s_off), (t_ids, t_off) = tokens[source], tokens[target]
    source_states = pair.states(source, s_ids)
    target_states = pair.states(target, t_ids) if target != source else source_states
    picks = hub.picks(pair.models[source].config.num_hidden_layers)
    states = [source_states[i][0] for i in picks]
    model = pair.models[target]
    embeddings = target_states[0][0]
    last = latest_source(s_off, t_off)
    features = alignment(s_off, t_off, last, embeddings.device, hub.shape['cross']) if hub.align is not None else None
    predicted = hub(source, target, states, embeddings, last, zero_memory, features, dropout)
    keep = torch.tensor([o[1] > o[0] for o in t_off], device=embeddings.device)  # Skip BOS: it stays native.
    keep[:sink] = False  # And any native sink tokens.
    positions = torch.arange(len(t_ids), device=embeddings.device)
    candidates = positions[keep]
    picked = candidates[torch.randperm(len(candidates), device=candidates.device)[:probes]].sort().values
    total, probed = 0.0, 0.0
    for layer in range(model.config.num_hidden_layers):
        with torch.no_grad():
            k, v = pre_rope(model, layer, target_states[layer][0])
        pk, pv = pre_rope(model, layer, predicted[layer])
        for a, b in ((pk, k), (pv, v)):
            scale = b[keep].pow(2).mean((0, 2), keepdim=True).clamp(min=1e-6)  # Per head.
            total = total + ((a[keep] - b[keep]).pow(2) / scale).mean()
        if attention and len(picked):
            mask = keep[:, None, None]
            pk, pv = torch.where(mask, pk, k), torch.where(mask, pv, v)
            with torch.no_grad():
                q = rope(model, layer, queries(model, layer, target_states[layer][0]), positions)
                nk = rope(model, layer, k, positions)
            probed = probed + attention_error(q, rope(model, layer, pk, positions), pv, nk, v, picked)
    layers = model.config.num_hidden_layers
    if not attention:
        return total / (2 * layers)
    return (1 - attention) * total / (2 * layers) + attention * probed / layers


def train(args):
    pair = Pair(args.models)
    device = next(iter(pair.models.values())).device
    hub = Hub(pair.configs(), align=args.align, **shape(args)).to(device)
    resumed = torch.load(args.resume, map_location=device, weights_only=False) if args.resume else {}
    if args.new:  # Add a model to a trained hub: only its own layers learn.
        hub.onboard(resumed['state'], args.new)
    elif args.resume:  # Continue stage 1 from a saved hub with a fresh schedule, widened to this shape.
        missing, unexpected = hub.load_state_dict(widen(resumed['state'], hub), strict=False)
        assert not unexpected and all(n.startswith('align.') for n in missing), (missing, unexpected)
        if missing:  # A new alignment bias starts at zero, so the hub starts from the saved one's outputs.
            nn.init.zeros_(hub.align.weight)
            nn.init.zeros_(hub.align.bias)
    trainable = [p for p in hub.parameters() if p.requires_grad]
    print(f'hub parameters {sum(p.numel() for p in hub.parameters()) / 1e6:.1f}M, '
          f'trainable {sum(p.numel() for p in trainable) / 1e6:.1f}M', flush=True)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    total = args.steps
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda n: min(1.0, (n + 1) / args.warmup) * (
        args.floor + (1 - args.floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, n / total)))))
    texts = passages(args.texts, words=args.words)
    held, texts = texts[:args.held], texts[args.held:]
    names = list(pair.models)
    if args.new:  # Both ways between the new model and each trained one, plus its own reconstruction.
        old = [m for m in names if m != args.new]
        share = 0.9 / (2 * len(old))
        directions = [d for m in old for d in ((m, args.new, share), (args.new, m, share))] + [(args.new, args.new, 0.1)]
    else:
        directions = [(names[0], names[1], 0.375), (names[1], names[0], 0.375), (names[0], names[0], 0.125),
                      (names[1], names[1], 0.125)]
    choose, log, started = random.Random(20261201), (args.out / 'log.jsonl').open('a'), time.time()

    def evaluate(zero_memory=False):
        hub.eval()
        with torch.no_grad():
            torch.manual_seed(0)  # The same probe positions at every evaluation.
            return {f'{s}->{t}': sum(stage1_loss(pair, hub, s, t, x, args.limit, zero_memory, sink=args.sink,
                                                 attention=args.attention).item() for x in held) / len(held)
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
        loss = stage1_loss(pair, hub, s, t, texts[step % len(texts)], args.limit, dropout=args.dropout, sink=args.sink,
                           attention=args.attention)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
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
                        'align': args.align, 'dropout': args.dropout, 'shape': hub.shape, 'sink': args.sink,
                        **({'gains': resumed['gains']} if 'gains' in resumed else {})},
                       args.out / 'hub.pt')
    print('TRAIN DONE', flush=True)


@torch.no_grad()
def speed(args):
    pair = Pair(args.models)
    device = next(iter(pair.models.values())).device
    hub = Hub(pair.configs(), align=args.align, **shape(args)).to(device, torch.bfloat16).eval()
    text = ' '.join(passages(400))  # Long enough for any length.
    names = list(pair.models)
    directions = [tuple(p.split(':')) for p in args.pairs] if args.pairs else [(names[0], names[1]), (names[1], names[0])]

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

    for source, target, length in [(s, t, n) for s, t in directions for n in args.length]:
        model = pair.models[target]
        s_ids, s_off = tokenize(pair.tokenizers[source], text, length)
        t_ids, t_off = tokenize(pair.tokenizers[target], text, length)
        suffix = pair.tokenizers[target]('\nQuestion: What is this about?\nAnswer:', add_special_tokens=False).input_ids
        states = pair.states(source, s_ids)
        picks = [states[i][0].to(torch.bfloat16) for i in hub.picks(pair.models[source].config.num_hidden_layers)]
        features = alignment(s_off, t_off, latest_source(s_off, t_off), device, args.cross) if args.align else None
        lead = max(args.sink, round(args.lead * len(t_ids)), 1 if t_off[0] == (0, 0) else 0)
        last = latest_source(s_off, t_off)
        embeddings = model.model.embed_tokens(torch.tensor(t_ids, device=device))
        positions = torch.arange(len(t_ids), device=device)

        def native():
            model(input_ids=torch.tensor([t_ids + suffix], device=device), logits_to_keep=1)

        def hubbed():  # Native prefill of the lead tokens (if any), the hub for the rest.
            x = hub(source, target, picks, embeddings, last, features=features, tile=args.tile)
            native = pair.states(target, t_ids[:lead]) if lead else None
            cache = DynamicCache(config=model.config)
            for layer in range(model.config.num_hidden_layers):
                h = torch.cat((native[layer][0].to(x.dtype), x[layer][lead:])) if lead else x[layer]
                cache.update(*kv_from_hidden(model, layer, h, positions), layer)
            pos = torch.arange(len(t_ids), len(t_ids) + len(suffix), device=device)
            model(input_ids=torch.tensor([suffix], device=device), past_key_values=cache, cache_position=pos,
                  position_ids=pos[None], logits_to_keep=1)
        torch.cuda.reset_peak_memory_stats()
        n, h = timed(native), timed(hubbed)
        memory = torch.cuda.max_memory_allocated() / 2 ** 30
        print(json.dumps({'source': source, 'target': target, 'tokens': len(t_ids), 'lead': lead, 'native_ms': n, 'hub_ms': h,
                          'speedup': n / h, 'peak_gb': memory}), flush=True)


def shape(args):
    return {'width': args.width, 'sampled': args.sampled, 'slots': args.slots, 'latent': args.latent,
            'layered': args.layered, 'cross': args.cross, 'factorized': args.factorized}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('speed', 'train'))
    parser.add_argument('--models', nargs='+', default=list(PAIR), choices=list(MODELS))
    parser.add_argument('--new', help='With --resume: add this model, training only its own layers')
    parser.add_argument('--pairs', nargs='+', help='speed: source:target directions (default: the first two models)')
    parser.add_argument('--layered', nargs='*', default=[], help='Models with one output projection per target layer')
    parser.add_argument('--width', type=int, default=WIDTH)
    parser.add_argument('--sampled', type=int, default=SAMPLED, help='Source depths read')
    parser.add_argument('--slots', type=int, default=SLOTS, help='Memory slots per source token')
    parser.add_argument('--latent', type=int, default=LATENT, help='Decoder slots per target token')
    parser.add_argument('--cross', type=int, default=WINDOW, help='Source tokens each target token cross-attends to')
    parser.add_argument('--factorized', action='store_true', help='Decoder self-attention per slot, then across slots')
    parser.add_argument('--sink', type=int, default=0, help='Leading target tokens kept native (BOS always is)')
    parser.add_argument('--lead', type=float, default=0.0, help='speed: share of the passage kept native')
    parser.add_argument('--attention', type=float, default=0.0, help='Weight of the attention-output error (0: K/V only)')
    parser.add_argument('--words', type=int, default=1500, help='Longest WikiText opening, in words')
    parser.add_argument('--resume', type=Path, help='Start from this hub.pt')
    parser.add_argument('--dropout', type=float, default=0.0, help='Share of target token embeddings hidden in training')
    parser.add_argument('--align', action='store_true', help='Character alignment bias in cross-attention')
    parser.add_argument('--ablate', action='store_true', help='With --resume: held error with and without memory')
    parser.add_argument('--length', type=int, nargs='+', default=[8192])
    parser.add_argument('--tile', type=int, help='speed: run the hub in tiles of this many tokens')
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
