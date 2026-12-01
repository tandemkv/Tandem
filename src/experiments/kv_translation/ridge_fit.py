# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.9.1", "transformers==4.57.1", "accelerate==1.9.0", "bitsandbytes==0.50.2",
#   "safetensors==0.6.2", "huggingface-hub==0.36.0", "pyarrow==21.0.0",
# ]
# ///
"""Closed-form ridge map and normalization for the current model pair (TANDEM_PAIR), from captured prefixes.

Pass 1 takes per-(role, layer-head, dim) means and standard deviations of overlap-pooled source K/V and of
target K/V. Pass 2 accumulates float64 normal equations per role and target layer: each target layer reads
three source layers at the same relative depth, keys from keys and values from values, plus a bias. Every
(role, layer) picks its ridge strength from a grid by error on held-out prompts. Prompts mix full-context
HotpotQA with bridge and flipped bridge prompts.

  TANDEM_PAIR=large ridge_fit.py --prompts 4000 --out DIR   -> DIR/ridge.pt, DIR/normalization.pt
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch

import harness
from conditions import Prepared
from data import bridge_train_cases
from mapper import capture, pool
from run import git_commit
from train_keys import train_cases

ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)  # Ridge strength as a share of the mean diagonal of X'X.


def source_layers(source_count, target_count):
    """Three adjacent source layers centred on each target layer's relative depth: [target layer, 3]."""
    out = []
    for t in range(target_count):
        centre = round(t * (source_count - 1) / max(target_count - 1, 1))
        first = min(max(centre - 1, 0), source_count - 3)
        out.append([first, first + 1, first + 2])
    return torch.tensor(out)


def prompts(count, held, seed=20261130):
    """`count` fit prompts (60% full-context, 20% bridge, 20% flipped) and `held` held-out full-context prompts."""
    fit, validation = train_cases()
    streams = [iter(fit), iter(bridge_train_cases()), iter(bridge_train_cases(flipped=True))]
    choose = random.Random(seed)
    picks = [next(streams[0 if (u := choose.random()) < 0.6 else 1 if u < 0.8 else 2]) for _ in range(count)]
    return picks, validation[:held]


@torch.no_grad()
def features(h, case):
    """Overlap-pooled source K/V and target K/V, rows with source only: [token, role, layer-head, dim] each."""
    p = Prepared(h, case)
    source, alignment = pool(p.source, p.overlap)
    keep = torch.tensor([i >= 0 for i in alignment], device=h.device)
    return source[keep].double(), capture(h.qwen, p.target_ids)[keep].double()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--prompts', type=int, default=4000)
    parser.add_argument('--held', type=int, default=100)
    parser.add_argument('--stats', type=int, default=300, help='Prompts for the normalization statistics')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    h = harness.Harness('cuda')
    smol, qwen = h.smol.config, h.qwen.config
    heads = smol.num_key_value_heads
    layers = source_layers(smol.num_hidden_layers, qwen.num_hidden_layers).to(h.device)
    fit, held = prompts(args.prompts, args.held)

    def stream(cases):
        for case in cases:
            try:
                yield features(h, case)
            except ValueError as error:  # No clean shared split for both tokenizers.
                print(f'skip {case.id}: {error}', flush=True)

    sums = None
    for source, target in stream(fit[:args.stats]):
        part = [source.sum(0), (source ** 2).sum(0), target.sum(0), (target ** 2).sum(0), len(source)]
        sums = part if sums is None else [a + b for a, b in zip(sums, part)]
    count = sums[4]
    stats = {}
    for name, (s, q) in {'source': sums[0:2], 'target': sums[2:4]}.items():
        mean = s / count
        stats[f'{name}_mean'], stats[f'{name}_std'] = mean.float(), (q / count - mean ** 2).clamp(min=1e-12).sqrt().float()
    torch.save({'model': stats, 'pair': harness.MODELS, 'prompts': args.stats, 'commit': git_commit()},
               args.out / 'normalization.pt')
    print(f'normalization from {count} positions', flush=True)

    def inputs(source, target):
        x = (source - stats['source_mean'].double()) / stats['source_std'].double()
        x = x.unflatten(-2, (-1, heads)).flatten(-2)[:, :, layers].flatten(-2)  # [token, role, target layer, in]
        x = torch.cat((x, torch.ones_like(x[..., :1])), -1)
        y = ((target - stats['target_mean'].double()) / stats['target_std'].double())
        return x, y.reshape(len(y), 2, qwen.num_hidden_layers, -1)  # [token, role, target layer, out]

    def accumulate(cases, label):
        a = b = c = None
        positions, started = 0, time.time()
        for i, (source, target) in enumerate(stream(cases), 1):
            x, y = inputs(source, target)
            x, y = x.flatten(1, 2).transpose(0, 1), y.flatten(1, 2).transpose(0, 1)  # [role-layer, token, dim]
            if a is None:
                a = torch.zeros(x.shape[0], x.shape[-1], x.shape[-1], dtype=x.dtype, device=x.device)
                b = torch.zeros(x.shape[0], x.shape[-1], y.shape[-1], dtype=x.dtype, device=x.device)
                c = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
            a.baddbmm_(x.transpose(1, 2), x)  # In place: X'X is 17 GB in float64 for the large pair.
            b.baddbmm_(x.transpose(1, 2), y)
            c += (y ** 2).sum((1, 2))
            positions += x.shape[1]
            if i % 200 == 0:
                print(f'{label} {i}/{len(cases)} positions {positions} {time.time() - started:.0f}s', flush=True)
        return a, b, c, positions

    a, b, _, positions = accumulate(fit, 'fit')
    held_a, held_b, held_c, held_positions = accumulate(held, 'held')
    eye = torch.eye(a.shape[-1], dtype=a.dtype, device=a.device)
    weights, best, chosen = torch.empty_like(b), torch.empty_like(held_c), torch.empty_like(held_c)
    for k in range(len(a)):  # One role and target layer at a time keeps the solve's scratch small.
        scale = a[k].diagonal().mean()
        for alpha in ALPHAS:
            w = torch.linalg.solve(a[k] + alpha * scale * eye, b[k])
            error = ((w * (held_a[k] @ w)).sum() - 2 * (w * held_b[k]).sum() + held_c[k]) / held_c[k]
            if alpha == ALPHAS[0] or error < best[k]:  # Relative to predicting the target mean.
                weights[k], best[k], chosen[k] = w, error, alpha
    roles = 2
    weights = weights.unflatten(0, (roles, -1))
    best, chosen = best.view(roles, -1), chosen.view(roles, -1)
    print(f'held relative error K {best[0].mean():.4f} V {best[1].mean():.4f}; alphas {chosen.flatten().tolist()}',
          flush=True)
    torch.save({'weights': weights.float().cpu(), 'layers': layers.cpu(), 'pooling': 'overlap', 'prompts': args.prompts,
                'positions': positions, 'held_positions': held_positions, 'alphas': chosen.cpu(),
                'held_relative_error': best.float().cpu(), 'pair': harness.MODELS, 'commit': git_commit()},
               args.out / 'ridge.pt')
    (args.out / 'summary.json').write_text(json.dumps({
        'positions': positions, 'held_relative_error': {'keys': best[0].tolist(), 'values': best[1].tolist()},
        'alphas': chosen.tolist(), 'layers': layers.tolist()}, indent=2))


if __name__ == '__main__':
    main()
