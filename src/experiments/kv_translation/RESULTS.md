# Tandem v1 results: SmolLM2 → Qwen2.5 cache translation

The primary metric is agreement with native Qwen on the same prompt. Gold-answer retention (translated score / native score) is secondary and is given for comparison with published work. Every comparison between maps is paired on the same items; brackets are 95% bootstrap intervals.

## Setup

- **Pairs.** SmolLM2-360M → Qwen2.5-0.5B (small) and SmolLM2-1.7B → Qwen2.5-1.5B (large, `TANDEM_PAIR=large`). Both models stay frozen.
- **Map.** Pre-RoPE K/V, overlap-pooled from SmolLM tokens onto Qwen tokens. Each Qwen layer reads three SmolLM layers through an affine map, initialised by closed-form ridge (`ridge_fit.py`) and refined end to end by Qwen's output KL (`train_output.py --skew`).
- **Native lead.** Qwen computes its own K/V for the header line plus the first 0, 25 or 50% of the body. Causality makes those positions exact.
- **Judge.** Qwen2.5-32B in NF4, with a strict prompt. On validation pairs with a known verdict it scores 98.8% on SAME pairs (n=500) and 97.0% on DIFFERENT pairs (n=233).

## Headline: large pair, `largemix` (pinned checkpoint)

`largemix` is the large-pair map continued on a multi-genre mix: HotpotQA 40%, SQuAD-train 20%, RACE-high-train 20%, WikiText-103 20%. It was picked at step 7500 by `pick.py`.

| Benchmark | Metric (agreement with native) | q-only | 0% lead | 25% lead | 50% lead |
| --- | --- | --- | --- | --- | --- |
| Flipped HotpotQA bridge (n=500) | strict judge | 33.0 | 72.8 | 79.8 | 84.4 |
| QuALITY, zero-shot (n=871, bf16) | choice agreement | 55.6 | 74.9 | | |
| DROP dev, zero-shot (n=1000) | token F1 vs native | 16.8 | 41.8 | | |
| SQuAD short-span (n=1000, in-domain) | token F1 vs native | 17.3 | 72.7 | | |

On the flipped bridge set, the answer is only in the translated passage. Gold retention at 0% lead is QuALITY 89.5%, DROP 83.2%, SQuAD 88.8%, and RACE 92.2% (`large1`).

## Findings

1. **A larger source with full multi-head attention helps.** Small → large pair at 0% lead:
   - Flipped facts kept: 53.5 → 69.3.
   - RACE choice agreement: 75.7 → 82.2.
   - SQuAD F1 vs native: 48.8 → 62.1.

   These pairs use different Qwen models, so the agreement numbers are each relative to their own native model.
2. **The linear map saturates.**
   - More HotpotQA prompts (`large1` → `large2`) moved flipped judge agreement by +0.0 [−2.6, +2.8].
   - Multi-genre data (`large2` → `largemix`) gained in-domain on the 900-row picker: SQuAD +7.5 [+4.3, +10.8], RACE +5.0 [+1.7, +8.7].
   - Zero-shot gains are small and not significant: QuALITY +1.3 [−1.0, +3.6], DROP +1.7 [−0.2, +3.7], flipped +0.4 [−2.4, +3.2].
   - A pooled convolutional residual (C3) tied the linear map at matched data and cost about 15% of the speedup.
3. **The native lead is the only large lever measured.** Keeping 25% of the passage native adds about 7 points of judge agreement, and 50% adds about 12.
4. **The cross-attention aligner (`xattn.py`) failed.** It is a 22M-parameter residual on the frozen `largemix` map that reads 8 unpooled source tokens at 6 SmolLM layers.
   - At 4000 prompts it lost to `largemix` on the picker by −1.5 [−2.7, −0.3].
   - Validation KL rose from 0.2315 to 0.2405.
   - On random weights it runs at only 1.28x native at 8k tokens.
   - Training a fresh module through the sparse answer-position KL alone, on top of a co-adapted linear map, did not work. Published translators fit K/V with a dense per-token loss first.

## Speed (Qwen2.5-1.5B on H100, HF eager, bf16)

Receiver-only time to first token is primary: it covers plan, native lead, map and suffix, and assumes the sender's cache already exists. Sender prefill is reported separately: 347 ms at 8k and about 1150 ms at 16k.

| Tokens | Native (ms) | Fused, 0% lead | Fused, 25% lead |
| --- | --- | --- | --- |
| 2k | 26.7 | 1.01x | 0.72x |
| 4k | 53.6 | 1.44x | 1.12x |
| 8k | 119.4 | 1.84x | 1.46x |
| 16k | 287.8 | 2.37x | 1.84x |

These are the best uncontended run, with `large1` weights. Speed does not depend on the weights. On shared GPUs, fused times vary by about 25% (8k: 1.4 to 1.7x) while native stays steady.

- An interleaved A/B on one GPU shows no cost from computing RoPE and pointwise adds in float32.
- The fused map matches the float32 map to 0.2 to 0.4% relative error, KL ≤ 0.03 at 8k to 16k, with the same top-1 token at every length.
- The crossover moved from about 4k tokens (0.5B) to about 2k (1.5B).

## Reproduce

~~~sh
export TANDEM_PAIR=large
uv run --locked --script pick.py --checkpoints A.pt B.pt --out pick.json            # judge-free checkpoint choice
uv run --locked --script mcq.py --task quality --dtype bfloat16 --count 1000 --conditions question_only native largemix --out DIR
uv run --locked --script run.py run flipped_largemix --count 500 --out DIR && uv run --locked --script run.py judge DIR/<run>
uv run --locked --script ttft.py --checkpoint largemix --out DIR
~~~

## Next milestone (proposed)

One larger pair with real prefill headroom (Qwen3-4B ↔ Llama-3.1-8B), translating through a shared bidirectional hidden-state hub. Training would first fit K/V with a dense per-token loss, then fine-tune on Qwen's output KL.
