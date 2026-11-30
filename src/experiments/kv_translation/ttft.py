# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.9.1", "transformers==4.57.1", "accelerate==1.9.0", "bitsandbytes==0.50.2",
#   "safetensors==0.6.2", "huggingface-hub==0.36.0", "pyarrow==21.0.0",
# ]
# ///
"""Time to first token for a passage of N Qwen tokens: native prefill against a translated cache with a native lead.

The SmolLM cache is assumed to exist already (that is the reuse case), so its prefill is reported but not counted.
A translated condition with lead share p costs: Qwen prefill of the first p of the passage, the map on the rest,
building the cache, and the question pass. Native (p = 1) is one Qwen prefill of passage and question. Each time
is the median of several CUDA-synchronized runs after warmup. Passages are RACE articles joined to length.

  ttft.py --out DIR   -> DIR/ttft-<time>.json
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download

import harness
from conditions import Prepared, translated
from data import Case
from mapper import capture
from mcq import TASKS


def passage(h, length):
    """RACE articles joined until the text has at least `length` Qwen tokens, then cut to about that many."""
    repo, revision, path = TASKS['race']
    texts, ids = [], []
    for row in pq.read_table(hf_hub_download(repo, path, repo_type='dataset', revision=revision)).to_pylist():
        texts.append(row['article'].strip())
        ids = h.tokenizers['qwen'].encode('\n\n'.join(texts), add_special_tokens=False)
        if len(ids) >= length:
            break
    return h.tokenizers['qwen'].decode(ids[:length])


def timed(fn, repeats):
    out = []
    for _ in range(repeats + 1):  # The first run is warmup.
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append(time.perf_counter() - start)
    return statistics.median(out[1:]) * 1000


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--lengths', type=int, nargs='+', default=[1024, 2048, 4096, 8000])
    parser.add_argument('--leads', type=float, nargs='+', default=[0.0, 0.25, 0.5])
    parser.add_argument('--checkpoint', default='output5c3')
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    h = harness.Harness('cuda', torch.bfloat16)
    for checkpoint in h.checkpoints.values():  # The maps were trained in float32; run them in bf16 like the models.
        for k, v in checkpoint.items():
            if torch.is_tensor(v) and v.is_floating_point():
                checkpoint[k] = v.to(torch.bfloat16)
    h.normalization = {k: v.to(torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() else v
                       for k, v in h.normalization.items()}
    build = translated(args.checkpoint)
    rows = []
    for length in args.lengths:
        text = f'Passage:\n{passage(h, length)}\n\nQuestion: What is the passage mainly about?\nAnswer:'
        p = Prepared(h, Case(f'ttft-{length}', text, 'What is the passage mainly about?'))
        ids, n = p.target_ids, len(p.target_ids)
        row = {'length': n, 'source_tokens': len(p.source_ids), 'suffix_tokens': len(p.suffix)}
        row['source_prefill_ms'] = timed(lambda: capture(h.smol, p.source_ids), args.repeats)
        row['native_ms'] = timed(lambda: h.forward(ids + p.suffix), args.repeats)
        for lead in args.leads:
            count = round(lead * n)

            def step():
                if count:
                    h.forward(ids[:count])
                h.forward(p.suffix, h.cache(build(h, p)))  # The map runs on the whole prefix: an upper bound.
            row[f'translated{round(lead * 100)}_ms'] = timed(step, args.repeats)
        row['map_ms'] = timed(lambda: build(h, p), args.repeats)
        print(json.dumps(row), flush=True)
        rows.append(row)
    out = args.out / f'ttft-{time.strftime("%Y%m%d-%H%M%S")}.json'
    out.write_text(json.dumps({'checkpoint': args.checkpoint, 'dtype': 'bfloat16', 'rows': rows}, indent=2))
    print(out)


if __name__ == '__main__':
    main()
