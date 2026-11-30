"""Flipped bridge QA for the 1.7B to 1.5B scale check (run with TANDEM_PAIR=large). Same cases as `flipped`."""
from experiments.flipped import SUBSETS, cases  # noqa: F401

CONDITIONS = ['question_only', 'large_ridge', 'large1', 'oracle_hsnap25_large1', 'oracle_hsnap50_large1',
              'oracle_hsentence_large1']
