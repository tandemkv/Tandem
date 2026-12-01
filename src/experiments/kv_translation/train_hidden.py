# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.9.1", "transformers==4.57.1", "accelerate==1.9.0", "bitsandbytes==0.50.2",
#   "safetensors==0.6.2", "huggingface-hub==0.36.0", "pyarrow==21.0.0",
# ]
# ///
"""Stage 1 for the hidden-state translator: fit Qwen's own per-layer residual inputs and K/V on the prefix.

No suffix pass: each prompt needs one native Qwen prefill. The loss on body tokens (after the header line) is
per-head RMS-normalized K/V MSE plus MSE between unit-RMS predicted and native layer inputs.

  train_hidden.py --steps 4000 --out DIR   -> DIR/hidden.pt, DIR/log.jsonl
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

import harness
from conditions import Prepared
from data import bridge_train_cases
from hidden import SOURCE_LAYERS, HiddenTranslator, keys_values, source_inputs
from mapper import target_embeddings
from refresh import body_tokens
from run import git_commit
from train_keys import VALIDATION, train_cases


class Example:
    """Source inputs, target embeddings, native layer inputs and K/V for one prompt's prefix."""

    @torch.no_grad()
    def __init__(self, h, case, device):
        p = Prepared(h, case)
        ids = torch.tensor([p.target_ids], device=h.device)
        states = h.qwen(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states[:-1]
        self.body = torch.tensor(body_tokens(h, p), dtype=torch.long)
        x = source_inputs(p.source, p.overlap, h.normalization, h.smol.config.num_key_value_heads)
        e = target_embeddings(h.qwen, p.target_ids).float()
        native = torch.cat(states)[:, self.body].float()
        self.tensors = [t.to(device) for t in (x, e, native, keys_values(h.qwen, torch.cat(states))[self.body].float())]


def unit(x):
    return x / x.pow(2).mean(-1, keepdim=True).sqrt()


def loss(h, example, module):
    x, e, native, kv = (t.to(h.device) for t in example.tensors)
    predicted = module(x, e)
    states = torch.cat((e[None], predicted))
    features = keys_values(h.qwen, states)[example.body.to(h.device)]
    heads = ((features - kv) ** 2).mean((0, 3)) / (kv ** 2).mean((0, 3))  # [role, layer-head]
    hidden = ((unit(predicted[:, example.body.to(h.device)]) - unit(native[1:])) ** 2).mean()
    return heads.mean() + hidden, heads.mean().item(), hidden.item()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--steps', type=int, default=4000, help='Training prompts')
    parser.add_argument('--accum', type=int, default=8, help='Prompts per optimizer step')
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--width', type=int, default=192)
    parser.add_argument('--resume', type=Path, help='Continue from this hidden.pt')
    parser.add_argument('--offset', type=int, default=0, help='Skip this many stream prompts, to continue a run')
    parser.add_argument('--cosine', type=float, default=0.0, help='Decay lr to this share of it over the run')
    parser.add_argument('--bridge', type=float, default=0.5, help='Share of prompts in the bridge format')
    parser.add_argument('--every', type=int, default=400)
    parser.add_argument('--validation', type=int, default=50)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    h = harness.Harness(args.device)
    for model in h.models.values():
        model.requires_grad_(False)
    config, smol = h.qwen.config, h.smol.config
    source_dim = 2 * len(SOURCE_LAYERS) * smol.num_key_value_heads * (smol.hidden_size // smol.num_attention_heads)
    module = HiddenTranslator(source_dim, config.num_hidden_layers, config.hidden_size, args.width).to(h.device)
    if args.resume:
        module.load_state_dict(torch.load(args.resume, map_location=h.device, weights_only=True)['state'])
    optimizer = torch.optim.AdamW(module.parameters(), lr=args.lr, weight_decay=0)
    total = max(args.steps // args.accum, 1)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda n: args.cosine + (1 - args.cosine) * 0.5 * (
        1 + math.cos(math.pi * min(1.0, n / total))) if args.cosine else 1.0)
    fit, held = train_cases()
    bridge, plain, choose = iter(bridge_train_cases()), iter(fit), random.Random(20261129)
    stream = [next(bridge) if choose.random() < args.bridge else next(plain) for _ in range(args.offset + args.steps)]
    stream = stream[args.offset:]
    held = [Example(h, case, 'cpu') for case in held[:args.validation]]
    log = (args.out / 'log.jsonl').open('a')

    def validate(step):
        with torch.no_grad():
            parts = [loss(h, e, module) for e in held]
        record = {'step': step, 'validation': sum(p[0].item() for p in parts) / len(parts),
                  'kv': sum(p[1] for p in parts) / len(parts), 'hidden': sum(p[2] for p in parts) / len(parts),
                  'time': time.time()}
        log.write(json.dumps(record) + '\n')
        log.flush()
        print(f"step {step} validation {record['validation']:.4f} kv {record['kv']:.4f} hidden {record['hidden']:.4f}",
              flush=True)
        return record['validation']

    best = validate(0)
    optimizer.zero_grad(set_to_none=True)
    for step, case in enumerate(stream, 1):
        try:
            example = Example(h, case, h.device)
        except ValueError as error:  # The prompt has no clean shared split for both tokenizers.
            print(f'skip {case.id}: {error}', flush=True)
            continue
        value, _, _ = loss(h, example, module)
        (value / args.accum).backward()
        if step % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
        if step % args.every == 0 or step == args.steps:
            current = validate(step)
            if current < best:
                best = current
                torch.save({'kind': 'hidden', 'state': {k: v.detach().cpu() for k, v in module.state_dict().items()},
                            'steps': step, 'offset': args.offset, 'resume': str(args.resume or ''), 'cosine': args.cosine, 'lr': args.lr, 'width': args.width, 'bridge': args.bridge,
                            'commit': git_commit(), 'validation': current}, args.out / 'hidden.pt')
    print(f'best validation {best:.4f}')


if __name__ == '__main__':
    main()
