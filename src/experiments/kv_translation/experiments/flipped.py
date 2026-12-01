"""Answer-in-cache bridge QA: the passage holding the gold answer is translated, the bridge passage and question
stay native, so passage-2-only cannot know the answer and gold accuracy measures fact transfer through the cache.

Same questions and order as `bridge`, with the two passages swapped. The `passage1_needed` subset keeps cases where
dropping the translated passage changes native Qwen's answer.
"""
from data import bridge_cases
from experiments.bridge import SUBSETS  # noqa: F401

CONDITIONS = ['question_only', 'output3', 'output5c3', 'oracle_hsentence_output3']


def cases():
    return bridge_cases(flipped=True)
