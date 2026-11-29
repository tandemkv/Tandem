"""Bridge QA: native header values with scaled native header keys, and the native-lead budget curve.

sink{80,90,100}: header line values native, keys native times 0.8/0.9/1.0, the rest translated (output3 and
output5c3). oracle_hsnap{15,25,50}: header plus the first 15/25/50% of the body prefilled natively (cut at
punctuation within 5 points), the rest translated by output3. Cases and the subset match `bridge`.
"""
from experiments.bridge import SUBSETS, cases  # noqa: F401

CONDITIONS = (['question_only', 'output3', 'output5c3']
              + [f'sink{g}_{n}' for n in ('output3', 'output5c3') for g in (80, 90, 100)]
              + [f'oracle_hsnap{p}_output3' for p in (15, 25, 50)])
