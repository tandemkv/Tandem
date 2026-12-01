"""Bridge QA: the round-5 maps against output3, and the native header + first sentence hybrid.

output5a/b add overlap pooling, bridge-format prompts and accumulation (b with the skew loss); c2 adds the
8-layer K/V mixing residual and c3 the target token embedding. The hybrid prefills the header and first
sentence of passage 1 natively (one contiguous Qwen pass) and translates the rest. Cases and the
`passage1_needed` subset match `bridge`.
"""
from experiments.bridge import SUBSETS, cases  # noqa: F401

CONDITIONS = ['question_only', 'output3', 'output5a', 'output5b', 'output5c2', 'output5c3',
              'oracle_hsentence_output3', 'oracle_hsentence_output5c3']
