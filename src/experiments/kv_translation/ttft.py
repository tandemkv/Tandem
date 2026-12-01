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
building the cache, and the question pass. `translated` uses the float32 training map over the whole prefix;
`fused` uses fast.FastMap on the rest only, and the row reports its error and first-token KL against the reference. Native (p = 1) is one Qwen prefill of passage and question. Each time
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
import xattn
from data import Case
from fast import FastMap, fast_cache
from mapper import capture, target_embeddings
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
    parser.add_argument('--xattn', type=int, default=0,
                        help='Time a cross-attention residual of this width (xattn.Aligner, 4 blocks) on random weights')
    parser.add_argument('--random-mix', type=int, default=0,
                        help='Time the mixing residual of this width (with shared projection and embedding) on random '
                             'weights: speed does not depend on the weights')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    h = harness.Harness('cuda', torch.bfloat16)
    if args.random_mix:
        checkpoint, config, width = h.checkpoints[args.checkpoint], h.smol.config, args.random_mix
        read = torch.arange(3, config.num_hidden_layers, 4)
        per_layer = 2 * config.num_key_value_heads * (config.hidden_size // config.num_attention_heads)
        layers, out = h.qwen.config.num_hidden_layers, checkpoint['weights'].shape[-1] * 2
        g = torch.Generator().manual_seed(0)
        random = {'mix_layers': read, 'mix_proj': torch.randn(len(read), per_layer, width, generator=g) / per_layer ** 0.5,
                  'mix_down': torch.randn(layers, len(read) * width, width, generator=g) / (len(read) * width) ** 0.5,
                  'mix_conv': torch.randn(layers, width, 5, generator=g) * 0.1,
                  'mix_up': torch.randn(layers, width, out, generator=g) * 0.01,
                  'mix_emb': torch.randn(layers, h.qwen.config.hidden_size, width, generator=g) * 0.01}
        checkpoint |= {k: v.to(checkpoint['weights'].device) for k, v in random.items()}
    build = translated(args.checkpoint)
    fast_base = FastMap(h.checkpoints[args.checkpoint], h.normalization, h.smol.config.num_key_value_heads)
    fast = lambda source, plan, embeddings, rows=None: fast_base(source, plan, embeddings)  # noqa: E731
    if args.xattn:  # Base map plus the residual for the mapped tokens; its window gather is built per call.
        qwen, smol = h.qwen.config, h.smol.config
        module = xattn.Aligner(len(xattn.SOURCE_LAYERS) * 2 * smol.num_key_value_heads * (smol.hidden_size // smol.num_attention_heads),
                               qwen.hidden_size, 2, qwen.num_hidden_layers * qwen.num_key_value_heads,
                               qwen.hidden_size // qwen.num_attention_heads, args.xattn).to(h.device, torch.bfloat16).eval()

        windowed = {}  # Per (prefix, start): built once with the plan, like FastMap.plan.

        @torch.no_grad()
        def fast(source, plan, embeddings, rows=None):
            base = fast_base(source, plan, embeddings)
            rows = rows[len(rows) - len(base):]
            key = (id(rows[0]) if rows else 0, len(rows))
            if key not in windowed:
                windowed[key] = xattn.windows(rows, module.window, source.device)
            delta = module(source, rows, embeddings[len(embeddings) - len(base):], h.normalization,
                           smol.num_key_value_heads, windowed[key])
            return xattn.combine(base, delta.float(), module.gain.float(), h.normalization)
    rows = []
    for length in args.lengths:
        text = f'Passage:\n{passage(h, length)}\n\nQuestion: What is the passage mainly about?\nAnswer:'
        p = Prepared(h, Case(f'ttft-{length}', text, 'What is the passage mainly about?'))
        ids, n = p.target_ids, len(p.target_ids)
        embeddings = target_embeddings(h.qwen, ids)
        row = {'length': n, 'source_tokens': len(p.source_ids), 'suffix_tokens': len(p.suffix)}
        plans, started = {}, time.perf_counter()
        for lead in {0.0, *args.leads}:  # CPU alignment work, once per tokenized prefix; reported, not in the GPU times.
            plans[round(lead * n)] = FastMap.plan(p.overlap, h.device, round(lead * n))
        row['plan_ms'] = (time.perf_counter() - started) * 1000 / len(plans)
        row['source_prefill_ms'] = timed(lambda: capture(h.smol, p.source_ids), args.repeats)
        row['native_ms'] = timed(lambda: h.forward(ids + p.suffix), args.repeats)
        for lead in args.leads:
            count = round(lead * n)

            def reference():  # The training-time float32 map over the whole prefix: an upper bound with a lead.
                if count:
                    h.forward(ids[:count])
                h.forward(p.suffix, h.cache(build(h, p)))

            def fused():  # Native lead prefill, then the fused map on the rest only.
                cache = h.forward(ids[:count]).past_key_values if count else None
                h.forward(p.suffix, fast_cache(h.qwen, fast(p.source, plans[count], embeddings, p.overlap), cache))
            row[f'translated{round(lead * 100)}_ms'] = timed(reference, args.repeats)
            row[f'fused{round(lead * 100)}_ms'] = timed(fused, args.repeats)
        for lead in args.leads:  # Parts of the fused time: native lead prefill and the suffix forward on a ready cache.
            count = round(lead * n)
            if count:
                row[f'lead{round(lead * 100)}_ms'] = timed(lambda: h.forward(ids[:count]), args.repeats)
            ready = fast_cache(h.qwen, fast(p.source, plans[count], embeddings, p.overlap),
                               h.forward(ids[:count]).past_key_values if count else None)
            length = ready.get_seq_length()

            def suffix():  # The cache is cropped back after each run so every run sees the same prefix.
                h.forward(p.suffix, ready)
                ready.crop(length)
            row[f'suffix{round(lead * 100)}_ms'] = timed(suffix, args.repeats)
        row['map_ms'] = timed(lambda: build(h, p), args.repeats)
        row['fused_map_ms'] = timed(lambda: fast(p.source, plans[0], embeddings, p.overlap), args.repeats)
        reference_features, fused_features = build(h, p).float(), fast(p.source, plans[0], embeddings, p.overlap).float()
        row['fused_relative_error'] = ((fused_features - reference_features).norm() / reference_features.norm()).item()
        logits = [h.forward(p.suffix, c).logits[0, -1].float().log_softmax(-1) for c in
                  (h.cache(build(h, p)), fast_cache(h.qwen, fast(p.source, plans[0], embeddings, p.overlap)))]
        row['fused_kl'] = (logits[0].exp() * (logits[0] - logits[1])).sum().item()
        row['fused_same_top1'] = bool(logits[0].argmax() == logits[1].argmax())
        print(json.dumps(row), flush=True)
        rows.append(row)
    out = args.out / f'ttft-{time.strftime("%Y%m%d-%H%M%S")}.json'
    out.write_text(json.dumps({'checkpoint': args.checkpoint, 'dtype': 'bfloat16 models; reference map float32, fused map bfloat16', 'rows': rows}, indent=2))
    print(out)


if __name__ == '__main__':
    main()
