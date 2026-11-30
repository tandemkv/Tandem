"""Flipped bridge QA for the hidden-state map: alone and behind a native lead, against C3 behind the same leads.

Same cases and subsets as `flipped`.
"""
from experiments.flipped import SUBSETS, cases  # noqa: F401

CONDITIONS = ['question_only', 'hidden3', 'oracle_hsnap25_hidden3', 'oracle_hsnap50_hidden3', 'oracle_hsentence_hidden3',
              'oracle_hsnap25_output5c3', 'oracle_hsnap50_output5c3', 'oracle_hsentence_output5c3']
