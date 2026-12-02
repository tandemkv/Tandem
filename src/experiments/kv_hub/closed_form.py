# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.9.1", "transformers==4.57.1", "accelerate==1.9.0", "safetensors==0.6.2", "huggingface-hub==0.36.0",
#   "sentencepiece==0.2.0", "protobuf==6.31.1", "pyarrow==21.0.0",
# ]
# ///
"""Add a model to a trained hub in closed form: forward passes only, no gradients.

With the shared hub frozen, each part of a new model's adapter is a linear map at the hub's edge, fit by ridge
regression against an anchor model already in the hub, at character-aligned tokens of unlabeled passages:
- seed: the new model's normalized token embeddings -> the anchor's decoder seeds;
- inputs: its normalized residual stream at each sampled depth -> the anchor's projected inputs at that depth;
- per-layer outputs: the frozen decoder's features (anchor as source, the anchor's depth mix resampled to the new
  model's layers) -> the new model's residual input at that layer minus its token embedding.
Two global log-gains for keys and values are then chosen from a grid by 4-choice KL against the native target on
reserved RACE train rows.

  closed_form.py --hub hub-1410.pt --new llama --anchor qwen3 --out hub-cf.pt
"""
import argparse
import itertools
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from hub import Hub, Pair, latest_source, passages, tokenize
from hub_kv import project
from hub_eval import hub_cache, letter_ids, native_cache, run_suffix
from stage2 import reserved


class Ridge:
    """Accumulates X^T X and X^T Y in float64 (with a bias column) and solves the ridge system."""

    def __init__(self, inputs, outputs, device):
        self.xtx = torch.zeros(inputs + 1, inputs + 1, dtype=torch.float64, device=device)
        self.xty = torch.zeros(inputs + 1, outputs, dtype=torch.float64, device=device)

    def add(self, x, y):
        x = torch.cat((x.double(), torch.ones(len(x), 1, dtype=torch.float64, device=x.device)), 1)
        self.xtx += x.T @ x
        self.xty += x.T @ y.double()

    def solve(self, ridge):
        size = len(self.xtx)
        lam = ridge * self.xtx.diagonal()[:-1].mean()
        solution = torch.linalg.solve(self.xtx + lam * torch.eye(size, dtype=torch.float64, device=self.xtx.device),
                                      self.xty)
        return solution[:-1].T.float(), solution[-1].float()  # Weight [out, in], bias [out].


def normed(x):
    return F.rms_norm(x.float(), (x.shape[-1],))


def kv_targets(model, states, keep):
    """Native pre-RoPE K/V of every layer, flattened per token as [layer, K/V, head, dim]."""
    return torch.cat([torch.cat((project(model, layer, states[layer][0], 'k').float().flatten(1),
                                 project(model, layer, states[layer][0], 'v').float().flatten(1)), 1)[keep]
                      for layer in range(model.config.num_hidden_layers)], 1)


@torch.no_grad()
def fit_direct(args, pair, hub, texts, aligned, anchor_picks, saved, configs, started):
    """Ridge from decoder slots + seed to every layer's pre-RoPE K/V at once, truncated to a rank, then per-head
    rescaling around the native mean by (native RMS / fitted RMS) ** gamma, with gamma for K and V chosen by the
    native model's own answer-token KL on reserved SQuAD train rows."""
    model, tokenizer = pair.models[args.new], pair.tokenizers[args.new]
    mu = hub.direct_mu[args.new]
    layers, _, heads, dim = mu.shape
    size = hub.direct_u[args.new].shape[0] - 1
    ridge = Ridge(size, layers * 2 * heads * dim, mu.device)
    total, squares, count = 0.0, 0.0, 0
    for text in texts:
        a_states, n_states, _, _, last, keep = aligned(text)
        slots = hub(args.anchor, args.new, [a_states[i][0] for i in anchor_picks], n_states[0][0].float(), last,
                    slots_only=True)
        z = hub.features(args.new, slots, n_states[0][0].float())[keep][:, :-1]
        y = kv_targets(model, n_states, keep)
        ridge.add(z, y)
        total, squares, count = total + y.double().sum(0), squares + y.double().pow(2).sum(0), count + len(y)
    weight, bias = ridge.solve(args.ridge)  # [out, in], [out]
    full = torch.cat((weight.T, bias[None]), 0)  # [in + 1, out]
    u, s, vh = torch.linalg.svd(full, full_matrices=False)
    hub.direct_u[args.new].copy_(u[:, :args.rank] * s[:args.rank])
    hub.direct_v[args.new].copy_(vh[:args.rank])
    mean = (total / count).float().view(layers, 2, heads, dim)
    mu.copy_(mean)
    native_rms = ((squares / count).float().view(layers, 2, heads, dim) - mean.pow(2)).clamp(min=0).mean(-1).sqrt()
    # The fitted map's own centered RMS per head, on a quarter of the passages.
    fit_sq, fit_count = 0.0, 0
    for text in texts[:max(1, len(texts) // 4)]:
        a_states, n_states, _, _, last, keep = aligned(text)
        slots = hub(args.anchor, args.new, [a_states[i][0] for i in anchor_picks], n_states[0][0].float(), last,
                    slots_only=True)
        y = hub.direct_kv(args.new, hub.features(args.new, slots, n_states[0][0].float())[keep],
                          torch.ones_like(hub.direct_scale[args.new]))  # [layer, 2, N, head, dim]
        fit_sq, fit_count = fit_sq + (y - mu[:, :, None]).pow(2).sum(2).double(), fit_count + y.shape[2]
    fitted_rms = (fit_sq / fit_count).float().mean(-1).sqrt()
    ratio = native_rms / fitted_rms.clamp(min=1e-6)
    fitted = (time.time() - started) / 60

    # Answer-token KL of the native model with the hub cache vs its own, on reserved SQuAD train rows.
    rows = []
    for case, _, _ in reserved('squad-short', args.rows):
        cut = case.prompt.rfind('\n\nQuestion: ')
        prefix, suffix = case.prompt[:cut], tokenizer(case.prompt[cut:], add_special_tokens=False).input_ids
        reply = run_suffix(model, native_cache(pair, args.new, prefix), suffix, True)
        if not reply:
            continue
        ids = suffix + reply[:-1]
        prefix_ids, _ = tokenize(tokenizer, prefix, 10 ** 6)
        teacher = model(input_ids=torch.tensor([prefix_ids + ids], device=model.device)).logits[0, len(prefix_ids):]
        rows.append((prefix, ids, len(suffix) - 1, teacher.float().log_softmax(-1)))
    grid = {}
    for gk, gv in itertools.product((0.0, 0.35, 0.6, 0.8, 1.0), repeat=2):
        hub.direct_scale[args.new].copy_(torch.stack((ratio[:, 0] ** gk, ratio[:, 1] ** gv), 1))
        kls = []
        for prefix, ids, start, teacher in rows:
            cache = hub_cache(pair, hub, args.anchor, args.new, prefix)
            length = cache.get_seq_length()
            pos = torch.arange(length, length + len(ids), device=model.device)
            student = model(input_ids=torch.tensor([ids], device=model.device), past_key_values=cache,
                            cache_position=pos, position_ids=pos[None]).logits[0].float().log_softmax(-1)
            kls.append((teacher.exp() * (teacher - student)).sum(-1)[start:].mean().item())
        grid[f'{gk},{gv}'] = sum(kls) / len(kls)
    best = min(grid, key=grid.get)
    gk, gv = map(float, best.split(','))
    hub.direct_scale[args.new].copy_(torch.stack((ratio[:, 0] ** gk, ratio[:, 1] ** gv), 1))
    record = {'fit_minutes': fitted, 'total_minutes': (time.time() - started) / 60, 'grid': grid, 'gamma': best,
              'rank': args.rank, 'kept_energy': float(s[:args.rank].pow(2).sum() / s.pow(2).sum()),
              'rms_ratio_mean': ratio.mean(dim=(0, 2)).tolist(), 'passages': args.passages, 'anchor': args.anchor}
    print(json.dumps(record), flush=True)
    gains = {m: g for m, g in saved['gains'].items()}
    torch.save({'state': hub.state_dict(), 'configs': configs, 'align': saved.get('align', False), 'shape': hub.shape,
                'gains': gains, 'sink': saved.get('sink', 0), 'closed_form': record}, args.out)
    print('CLOSED FORM DONE', flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hub', type=Path, required=True, help='Trained hub that already holds the anchor')
    parser.add_argument('--new', required=True)
    parser.add_argument('--anchor', default='qwen3')
    parser.add_argument('--passages', type=int, default=256)
    parser.add_argument('--limit', type=int, default=1024, help='Tokens per passage')
    parser.add_argument('--ridge', type=float, default=1e-3, help='Ridge strength, relative to the mean feature power')
    parser.add_argument('--rows', type=int, default=32, help='Reserved RACE train rows for the gain grid')
    parser.add_argument('--direct', action='store_true',
                        help='Fit pre-RoPE K/V directly (rank-limited) with per-head rescaling, not residual inputs')
    parser.add_argument('--rank', type=int, default=1024, help='Direct mode: rank of the K/V map')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    started = time.time()
    saved = torch.load(args.hub, map_location='cpu', weights_only=False)
    pair = Pair([args.anchor, args.new])
    device = next(iter(pair.models.values())).device
    configs = dict(saved['configs'], **{args.new: pair.configs()[args.new]})
    config = pair.models[args.new].config
    head_dim = getattr(config, 'head_dim', None) or config.hidden_size // config.num_attention_heads
    form = {'direct': {args.new: {'rank': args.rank, 'heads': config.num_key_value_heads, 'dim': head_dim}}} \
        if args.direct else {'layered': [args.new]}
    hub = Hub(configs, align=saved.get('align', False), **dict(saved.get('shape', {}), **form)).to(device)
    missing, unexpected = hub.load_state_dict(saved['state'], strict=False)
    assert not unexpected and all(hub.owned(n, args.new) for n in missing), (missing, unexpected)
    hub.eval()
    new, anchor = pair.models[args.new].config, pair.models[args.anchor].config
    width = hub.shape['width']
    new_picks, anchor_picks = hub.picks(new.num_hidden_layers), hub.picks(anchor.num_hidden_layers)
    texts = passages(4 * args.passages, seed=20261202)[:args.passages]

    def aligned(text):
        a_ids, a_off = tokenize(pair.tokenizers[args.anchor], text, args.limit)
        n_ids, n_off = tokenize(pair.tokenizers[args.new], text, args.limit)
        last = latest_source(a_off, n_off)
        keep = torch.tensor([i >= 0 and e > s for i, (s, e) in zip(last, n_off)], device=device)
        return pair.states(args.anchor, a_ids), pair.states(args.new, n_ids), a_off, n_off, last, keep

    # Pass 1: seed and input maps, against the anchor's own seed and input projections.
    seed = Ridge(new.hidden_size, width, device)
    inputs = [Ridge(new.hidden_size, width, device) for _ in new_picks]
    for text in texts:
        a_states, n_states, _, _, last, keep = aligned(text)
        index = torch.tensor(last, device=device).clamp(min=0)[keep]
        seed.add(normed(n_states[0][0][keep]), hub.seed[args.anchor](a_states[0][0].float())[index])
        for s, (n_layer, a_layer) in enumerate(zip(new_picks, anchor_picks)):
            target = hub.inputs[args.anchor][s](a_states[a_layer][0].float())[index]
            inputs[s].add(normed(n_states[n_layer][0][keep]), target)
    for module, ridge in [(hub.seed[args.new], seed)] + [(hub.inputs[args.new][s], r) for s, r in enumerate(inputs)]:
        weight, bias = ridge.solve(args.ridge)
        module[1].weight.copy_(weight)
        module[1].bias.copy_(bias)
    # The anchor's depth mix, resampled to the new model's layers; FiLM stays at identity (zero).
    ratio = (anchor.num_hidden_layers - 1) / max(1, new.num_hidden_layers - 1)
    hub.mix[args.new].copy_(hub.mix[args.anchor][[round(l * ratio) for l in range(new.num_hidden_layers)]])

    if args.direct:
        fit_direct(args, pair, hub, texts, aligned, anchor_picks, saved, configs, started)
        return

    # Pass 2: per-layer output maps from the frozen decoder's features, anchor as source.
    outputs = [Ridge(width, new.hidden_size, device) for _ in range(new.num_hidden_layers)]
    for text in texts:
        a_states, n_states, _, _, last, keep = aligned(text)
        picks = [a_states[i][0] for i in anchor_picks]
        embeddings = n_states[0][0].float()
        slots = hub(args.anchor, args.new, picks, embeddings, last, slots_only=True)
        mixed = hub.mixed(args.new, slots)
        for layer in range(new.num_hidden_layers):
            outputs[layer].add(mixed[layer][keep], (n_states[layer][0].float() - embeddings)[keep])
    for layer, ridge in enumerate(outputs):
        weight, bias = ridge.solve(args.ridge)
        hub.layer_outputs[args.new][layer].copy_(weight.T)
        hub.layer_biases[args.new][layer, 0].copy_(bias)
    fitted = (time.time() - started) / 60

    # Two global log-gains for keys and values: the grid point with the lowest choice KL into the new model.
    gains = {m: g.to(device) for m, g in saved['gains'].items()}
    gains[args.new] = torch.zeros(new.num_hidden_layers, 2, new.num_key_value_heads, device=device)
    rows = reserved('race', args.rows)
    tokenizer, model = pair.tokenizers[args.new], pair.models[args.new]
    references = []
    for case, labels, _ in rows:
        cut = case.prompt.rfind('\n\nQuestion: ')
        suffix = tokenizer(case.prompt[cut:], add_special_tokens=False).input_ids
        ids = letter_ids(tokenizer, len(labels))
        references.append((case.prompt[:cut], suffix, ids,
                           run_suffix(model, native_cache(pair, args.new, case.prompt[:cut]), suffix, False)[ids].log_softmax(-1)))
    grid = {}
    for gk, gv in itertools.product((1.0, 1.06, 1.12, 1.18, 1.25), repeat=2):
        gains[args.new][:, 0], gains[args.new][:, 1] = math.log(gk), math.log(gv)
        kls = []
        for prefix, suffix, ids, p in references:
            q = run_suffix(model, hub_cache(pair, hub, args.anchor, args.new, prefix, gains=gains), suffix, False)[ids]
            q = q.log_softmax(-1)
            kls.append((p.exp() * (p - q)).sum().item())
        grid[f'{gk},{gv}'] = sum(kls) / len(kls)
    best = min(grid, key=grid.get)
    gk, gv = map(float, best.split(','))
    gains[args.new][:, 0], gains[args.new][:, 1] = math.log(gk), math.log(gv)
    record = {'fit_minutes': fitted, 'total_minutes': (time.time() - started) / 60, 'grid': grid,
              'gain': best, 'passages': args.passages, 'anchor': args.anchor}
    print(json.dumps(record), flush=True)
    torch.save({'state': hub.state_dict(), 'configs': configs, 'align': saved.get('align', False), 'shape': hub.shape,
                'gains': {m: g.cpu() for m, g in gains.items()}, 'sink': saved.get('sink', 0), 'closed_form': record},
               args.out)
    print('CLOSED FORM DONE', flush=True)


if __name__ == '__main__':
    main()
