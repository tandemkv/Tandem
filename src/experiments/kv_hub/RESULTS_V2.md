# Tandem v2 results: one hidden-state hub across model families

The primary metric is agreement with the receiving model's own answer when it reads the passage natively. Every model stays frozen. All final numbers use rows 100-299 of each evaluation sample (n=200 per cell), which checkpoint selection never touched. At n=200 a single cell has a 95% interval of about ±5 points, so differences under about 3 points are noise.

## Setup

- **Models.** Qwen3-4B (Q), Mistral-7B-Instruct-v0.3 (M), Llama-3.1-8B-Instruct (L), and OLMo-2-1124-7B-Instruct (O). Four tokenizers: Qwen BPE (151k), SentencePiece (32k), Llama BPE (128k), and OLMo BPE (100k). Revisions are pinned in `hub_kv.py`.
- **Cache rebuild.** The hub predicts each target layer's residual input. The target's own frozen layers turn that into K/V (input norm, `k_proj`/`v_proj`, Qwen3 and OLMo-2 key norms, RoPE as the model applies it). `hub_kv.py check` rebuilds each model's own cache from its hidden states with 0.0 error and identical next-token logits, for all four models.
- **Hub.** 58.9M parameters shared across models, plus a thin per-model adapter. It reads 8 evenly spaced source depths, pools them into 2 slots per source token, and runs 2 local encoder blocks. A decoder then builds 8 slots per target token from the target's token embedding, using local self-attention and cross-attention to the 8 most recent source tokens. Last comes a per-layer mix and a zero-initialized output projection onto the target width.
- **Training.**
  - Stage 1 fits per-head normalized pre-RoPE K/V by squared error.
  - Stage 2 fits the target's next-token distributions with skew KL: 0.3 forward + 0.7 reverse on the native greedy answer, weighted by how much each token depends on the passage, plus 0.25 forward on question tokens. It also learns a log-gain per target layer, role and KV head. The two targets' shared-weight gradients are balanced to equal norm.
- **Tests.** Prompts are raw `Passage: ... Question: ... Answer:` text with no chat template.
  - RACE-high and QuALITY are scored by agreement on the chosen answer letter. QuALITY is never trained on.
  - SQuAD short-span is scored by token F1 of the first sentence against the native greedy answer.
  - The floor is the question alone, with no passage.
- **Checkpoint selection.** Selection uses RACE-high and SQuAD train rows that training does not use, and whose passages no training row shares.

## Headline: Qwen3 ↔ Mistral (`hub-1410`)

| Native share kept | RACE Q→M / M→Q | SQuAD Q→M / M→Q | QuALITY Q→M / M→Q | Cross mean | 8k speedup into M / Q |
| --- | --- | --- | --- | --- | --- |
| question only (floor) | .515 / .610 | .204 / .204 | .550 / .520 | | |
| 0% (BOS only) | .785 / .885 | .767 / .775 | .760 / .785 | .793 | 3.09x / 2.29x |
| 15% | .820 / .920 | .781 / .798 | .775 / .815 | .818 | 2.24x / 1.87x |

The speedups are receiver-only time to first token (hub, cache rebuild and question suffix) against native prefill, measured on an H100 in bf16. The sender's hidden states are assumed to already exist. Keeping the first 16 tokens native costs little (2.86x / 2.14x), but it also gains little (+0.7). Keeping 25% native reaches .822 at 1.86x / 1.59x.

Over two earlier checkpoints, on rows 0-199, cross-family agreement came within 1 to 5 points of self-reconstruction (Q→Q, M→M). The learned gains stayed near 1 (range .77 to 1.19). The remaining loss is in reconstruction, not in crossing tokenizers.

## Adding a third model without touching the hub: Llama-3.1-8B

The trained hub and both existing adapters stay frozen. Only Llama's adapter and gains train (about 14M parameters): Stage 1 for 12k steps, then Stage 2 for 800 steps. Every `hub-1410` weight and the Qwen3 and Mistral gains are bit-identical afterwards, so Q↔M is unchanged by construction.

| Direction | RACE | SQuAD | QuALITY | 8k speedup |
| --- | --- | --- | --- | --- |
| Q→L | .790 | .704 | .750 | 2.29x |
| M→L | .785 | .720 | .770 | 2.68x |
| L→Q | .885 | .789 | .765 | |
| L→M | .785 | .774 | .815 | |
| floor (into L / Q / M) | .565 / .610 / .515 | .154 / .204 / .204 | .595 / .520 / .550 | |

Mean over the 12 cells: .778, against .793 for Q↔M. With 15% kept native, the mean is .809, against .818 for Q↔M. At 15%, RACE ranges from .810 to .905, SQuAD from .744 to .806, and QuALITY from .805 to .825. Before training, the fresh adapters scored below the question-only floor everywhere (50 rows; for example, RACE Q→L .30 against .56). The weakest cells are SQuAD into Llama.

## Two more families, and pairs never trained together

OLMo-2-7B (O) and GLM-4-9B (G) were added the same way, but each trained only against Q and M; neither ever saw Llama. Each architecture needed one fix to rebuild its cache exactly:

- OLMo-2 normalizes after attention rather than before it, and it rotates keys in float32.
- GLM rotates interleaved pairs over half of each head.

The cache rebuild now projects through each model's own layer and calls each architecture's own RoPE function. All five models reproduce their native cache with 0.0 error.

| New model | 12-cell mean, 0% native | 12-cell mean, 15% native | SQuAD into it | 8k speedup into it (from Q / M) |
| --- | --- | --- | --- | --- |
| Llama-3.1-8B | .778 | .809 | .704 / .720 | 2.29x / 2.68x |
| OLMo-2-7B | .754 | .780 | .670 / .674 | 3.71x / 3.67x |
| GLM-4-9B | .747 | .774 | .631 / .635 | 2.85x / 2.83x |

Translating out of each new model is strong: SQuAD .75 to .80, RACE .74 to .89. Translating into it is the weak direction.

**Fixing the weak direction.** A second adapter for each new model gives every target layer its own output projection (`--layered`) and trains Stage 2 with half the SQuAD rows packed into long passages (`--pack 0.5`). The frozen hub is the same, Stage 1 restarts from it, and Stage 2 runs 1200 to 1600 steps:

| New model | Packed words | 12-cell mean | SQuAD Q→new / M→new | RACE Q→new / M→new | Retention |
| --- | --- | --- | --- | --- | --- |
| GLM-4-9B | 1500-2700 | .747 → .782 | .631 / .635 → .713 / .698 | .780 / .785 → .810 / .820 | .949 |
| Llama-3.1-8B | 2500-4000 | .778 → .793 | .704 / .720 → .761 / .748 | .790 / .785 → .850 / .810 | .92 → .931 |
| OLMo-2-7B | 1800-2600 | .754 → .757 | .670 / .674 → .717 / .705 | .760 / .800 → .725 / .740 | .901 → .899 |

- **GLM:** all 12 cells improved, out of GLM as well as into it.
- **Llama:** with the second adapter, Llama matches Q↔M (.793).
- **OLMo:** the SQuAD gain into OLMo came at a cost to RACE into OLMo, and its mean did not move. Two differences may explain why:
  - Its 4k context caps the packed passages.
  - It is the only post-norm model of the five. Each per-layer projection writes straight into `k_proj` and `v_proj` with no input norm to absorb scale, while the pre-norm models pass it through RMSNorm first.

The five-model hub keeps the original OLMo adapter.

The three adapters merge into one five-model hub by a union of their weights. `merge.py` checks that every shared weight is identical across the inputs. On the merged hub, Q↔M reproduces `hub-1410` cell for cell. Pairs that never shared a training run still work. This hub uses the second Llama and GLM adapters and the original OLMo adapter:

| Never co-trained | RACE | SQuAD | QuALITY |
| --- | --- | --- | --- |
| L↔O | .770 / .815 | .662 / .699 | .730 / .760 |
| L↔G | .810 / .795 | .668 / .692 | .735 / .745 |
| O↔G | .820 / .750 | .654 / .648 | .725 / .755 |
| question-only floor | .55 to .61 | .15 to .19 | .41 to .64 |

Mean agreement is .735 and retention is .902, up from .718 and .884 with the first adapters. The trained Q↔M pair scores .793 and .94. The largest gain is SQuAD into GLM (.570 → .668 from Llama, .562 → .654 from OLMo).

## GLM's RoPE base was wrong

The Hugging Face conversion `zai-org/glm-4-9b-chat-hf` sets `rope_theta` to 10000, at our pinned revision and on main. The original `zai-org/glm-4-9b-chat` multiplies that base by `rope_ratio` 500, so the true base is 5,000,000. Every GLM number above used the wrong base. `hub_kv.load` now overrides it.

The wrong base barely shows on short passages and breaks long ones. Native GLM gold on 100 RACE questions, with the passage alone or hidden among other RACE passages:

| `rope_theta` | RACE | BoolQ | RACE in 16k tokens | RACE in 32k tokens |
| --- | --- | --- | --- | --- |
| 10,000 (HF config) | .850 | .930 | .360 (one letter 94%) | .340 (one letter 98%) |
| 5,000,000 (original) | .830 | .910 | .780 | .780 |

A third GLM adapter, trained from scratch against the corrected model with the same recipe as the second (Stage 2 packs 2500-4000 words; 3000-5500 ran out of memory), replaces it in the five-model hub (`hub-5fam-v3`). Agreement, second adapter → third:

| Cells | Before | After | Notes |
| --- | --- | --- | --- |
| Q/M ↔ G (12 cells) | .782 | .794 | RACE into G .810 / .820 → .850 / .845. Native GLM QuALITY .715 → .855. |
| Never co-trained (L↔O, L↔G, O↔G) | .735 | .744 | L→G SQuAD .668 → .705, QuALITY .735 → .780 |
| BoolQ, all 20 directions | .844 | .858 | Into G .780 → .83 to .87 |
| DROP into G (Q / M, n=100) | .413 / .416 | .272 / .263 | Native GLM DROP gold also fell, .370 → .315 |

Retention into GLM on QuALITY falls (.97 → .86) only because native GLM improved more than the hub: hub gold rose .69 → .735. DROP agreement into GLM fell, but hub gold into GLM held (.231 → .236 from Q, .289 → .276 from M). Native GLM itself answers DROP differently with the corrected base (gold .370 → .315), so the reference moved, not the hub.

## Agreement against retention, and the same-model reference

Retention is gold accuracy with the translated cache divided by gold accuracy with the native cache:

- **Q↔M:** .94 overall. RACE is .98 / .97, SQuAD .94 / 1.00, and QuALITY .85 / .90.
- **Llama:** .92 overall, with QuALITY at .83 to .90.

Long-passage QuALITY is where retention is lost.

Translating a model's own cache back into itself (Q→Q, M→M, L→L) averages .797 agreement, about the same as Q↔M cross-family (.793). Zero-shot DROP, which is never trained on, averages .434 F1 against the native answer over the six Q/M/L cross directions, with floors of .06 to .14.

## Yes/no questions, long passages and speed

All numbers in this section use `hub-5fam-v3`.

**BoolQ** (never trained on, scored on the label log-probabilities of " yes" and " no"). Over all 20 directions, agreement is .858 against a question-only floor of .723, and retention is .890. Q↔M reaches .890 / .948 (agreement / retention). Into GLM is the weakest target. With the corrected RoPE base, the hub's "yes" share into GLM fell from 95% to 85%, but it still says "yes" more often than native GLM does.

**Long passages.** A RACE passage is hidden among other RACE-train passages (n=100). The hub runs in 4096-token tiles with a 32-token overlap, which gives exactly the untiled output.

| Direction | 16k tokens | 32k tokens | Question-only floor |
| --- | --- | --- | --- |
| Q→L | .76 | .70 | .57 |
| L→Q | .85 | .78 | .61 |
| Q→G | .75 | .70 | .61 / .62 |
| G→Q | .81 | .76 | .61 |

Training passages never exceed about 6k tokens, so agreement decays gradually past that: .75 to .85 at 16k, .70 to .78 at 32k. The hub keeps 81% to 91% of native gold accuracy at both lengths: Q→L .84 / .81, L→Q .88 / .89, Q→G .91 / .86, G→Q .87 / .91 (16k / 32k).

**Speed** (receiver time to first token against native prefill, bf16, H100, 4096-token tiles):

| Direction | 8k | 16k | 32k |
| --- | --- | --- | --- |
| Q→L | 2.11x | 2.76x | 3.87x |
| M→L | | | 3.87x |
| L→M | | | 3.99x |
| Q→G | | | 4.99x |

## What the hub carries, and what it does not

Agreement counts questions the receiver can answer without the passage. Context-required recall (CRR) keeps only questions the native receiver gets right and the question-only receiver gets wrong, then asks whether the hub agrees with native. These are on 100 rows per cell over 12 directions:

- **SQuAD:** CRR recall .68.
- **DROP:** CRR recall .46. Answers copied from the passage score .48, computed answers .22.
- **BoolQ:** CRR recall .69 to .94, except into GLM. Into GLM it was .17 with the wrong RoPE base and is .42 / .58 (from Q / M) with the corrected one.

When the hub disagrees with native:

- **SQuAD:** 48% are paraphrases where the hub still matches gold, and 39% pick a different span from the passage.
- **DROP:** 39% give a number that is not in the passage, and 26% pick a different span.
- **Fallback to the receiver's own prior knowledge:** 1 to 5%.

By hand, through `play.py`:

- **Single facts:** 24 of 24 lookups right.
- **A passage with three similar bidders:**
  - Lookups were right but sometimes bound to the wrong entity.
  - Arithmetic over two facts was right 1 time in 3.
  - Two-sentence summaries reversed who won in 3 of 3.

The hub carries single-hop lookup and multiple-choice reading. It does not reliably carry which fact belongs to which entity, or arithmetic across facts.

## Adding a model without training

With the shared hub frozen, each part of a new model's adapter is a linear map at the hub's edge. `closed_form.py` fits these maps by ridge regression from forward passes on 256 unlabeled passages, against an anchor model already in the hub, in 1 to 2 minutes with no gradients.

- **As a source:** a closed-form model is close to a trained adapter. From Qwen3-14B (3.5x larger than Qwen3-4B, same tokenizer), into Q / M:
  - RACE .880 / .765
  - SQuAD .790 / .761
  - QuALITY .765 / .755
  - Retention .85 to .98

  For Llama as the source, SQuAD scores .763 / .765, against .789 / .774 trained.
- **As a target:** it fails. Into closed-form Llama, multiple choice holds (RACE .76 to .78, QuALITY .73 to .77), but SQuAD generation collapses to .36. Into Qwen3-14B, RACE sits at the floor and QuALITY falls below it.

  None of these fixed it:
  - A ridge fit straight to pre-RoPE K/V with per-head rescaling did worse (SQuAD .24 to .26).
  - A 150-step KL polish traded SQuAD (.60) for RACE (.69) and QuALITY (.60).

So a new model can hand its context to the others after a minute of forward passes. Receiving a cache still needs the roughly 2 GPU-hour adapter training. The speedup into Qwen3-14B at 8k is 3.34x.

## What did not help

- **More Stage 2 at the same size.** Three more hours on Q↔M gained about 1 point (picker plateau at .755 to .762).
- **A bigger hub.** Width 768 with 16 slots failed the speed floor (1.63x / 1.25x). The fastest larger hub that cleared it (512 wide, 16 depths, 4 source slots) lowered held-out Stage-1 error by only .007 to .009.
- **An attention-output Stage-1 loss** (0.5 K/V + 0.5 attention output at 64 sampled native queries). Stage-1 agreement fell from .548 to .296. Continuing a Stage-2 hub with reconstruction losses also hurt in an independent run: attention output .788 → .673, plain K/V .788 → .575.
- **Lead-aware Stage 2** (random native shares, 4k passages, first-sentence teacher). It came within noise of `hub-1410`: .799 against .793 at 0%, and .817 against .818 at 15%.

## Evaluation notes

- **Qwen3 runs on.** On raw prompts, Qwen3 states the answer span and keeps going on the same line, and Llama does the same. First-line F1 understates agreement. Qwen3's own gold F1 rises from .483 to .752 under the first-sentence cut, while Mistral stays at .787.
- **Selection overlap.** Earlier Stage-2 runs selected checkpoints on rows 0-99 of the same samples used for evaluation. Re-evaluating `hub-1410` on the disjoint rows 100-299 did not lower its numbers. Selection now uses reserved train rows.

## Related work

- **HeteroFold** (Yun et al., arXiv 2609.32259) and **SwaT** (Alabdulkareem et al., arXiv 2610.15095) transfer KV caches across families without receiver prefill.
- **Speculative Encoding** (Geist and Villeneuve, Base Labs, Nov 2026) is the closest design: one translator from hidden states to a target's KV cache across seven models. It reports retention (translated accuracy over native accuracy), not agreement with the native answer, so its numbers are not directly comparable to ours.
