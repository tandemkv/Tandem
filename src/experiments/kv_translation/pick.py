# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.9.1", "transformers==4.57.1", "accelerate==1.9.0", "bitsandbytes==0.50.2",
#   "safetensors==0.6.2", "huggingface-hub==0.36.0", "pyarrow==21.0.0",
# ]
# ///
"""Pick a map checkpoint by agreement with native Qwen on held-out train-split probes, judge-free.

Three probe sets, none used for updates: the last flipped HotpotQA bridge prompts (train_output's probes),
and the last rows of the shuffled SQuAD and RACE-high train splits (training draws from the front).
Flipped: (entity match + first-sentence token F1 with native) / 2. SQuAD, short-span cue: first-line token F1
with native. RACE: choice agreement with native. The score is their mean.

  TANDEM_PAIR=large pick.py --checkpoints DIR/output-1500.pt DIR/output-12000.pt --average -> table on stdout
"""
import argparse
import json
from pathlib import Path

import torch

import harness
from conditions import CONDITIONS, Prepared, translated
from data import bridge_train_cases
from mcq import choice, items, squad_scores
from metrics import entities, first_sentence, token_f1


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoints', type=Path, nargs='+', required=True)
    parser.add_argument('--average', action='store_true', help='Also score the mean of the first and last checkpoint')
    parser.add_argument('--count', type=int, default=300)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    h = harness.Harness('cuda')
    names = []
    for path in args.checkpoints:
        h.checkpoints[path.stem] = {k: v.to(h.device) if torch.is_tensor(v) else v
                                    for k, v in torch.load(path, map_location='cpu', weights_only=False).items()}
        names.append(path.stem)
    if args.average:
        first, last = h.checkpoints[names[0]], h.checkpoints[names[-1]]
        h.checkpoints['average'] = first | {k: (first[k] + last[k]) / 2 for k in first
                                            if torch.is_tensor(first[k]) and first[k].is_floating_point()}
        names.append('average')
    probes = {'flipped': bridge_train_cases(flipped=True)[-args.count:],
              'squad': [c for c, _, _ in items('squad-short-train', None)[-args.count:]],
              'race': [(c, labels) for c, labels, _ in items('race-train', None)[-args.count:]]}
    scores = {name: {task: [] for task in probes} for name in names}
    for task, cases in probes.items():
        for i, case in enumerate(cases, 1):
            case, labels = case if task == 'race' else (case, None)
            try:
                p = Prepared(h, case)
            except ValueError as error:  # No clean shared split for both tokenizers.
                print(f'skip {case.id}: {error}', flush=True)
                continue
            native = CONDITIONS['native'](h, p)
            if labels:
                reference, _ = choice(h, p, native, labels)
            else:
                reference = h.generate(p.suffix, h.cache(native))[0]['answer']
            for name in names:
                features = translated(name)(h, p)
                if labels:
                    value = float(choice(h, p, features, labels)[0] == reference)
                else:
                    answer = h.generate(p.suffix, h.cache(features))[0]['answer']
                    if task == 'squad':
                        value = squad_scores(answer, [reference.strip().split('\n')[0]])[1]
                    else:
                        value = (float(entities(answer) == entities(reference))
                                 + token_f1(answer, first_sentence(reference))) / 2
                scores[name][task].append(value)
            if i % 25 == 0:
                print(f'{task} {i}/{len(cases)}', flush=True)
    table = {name: {task: sum(v) / max(len(v), 1) for task, v in tasks.items()} for name, tasks in scores.items()}
    for row in table.values():
        row['mean'] = sum(row.values()) / len(row)
    for name, row in sorted(table.items(), key=lambda item: -item[1]['mean']):
        print(f"{name:16s} " + ' '.join(f'{k} {v:.3f}' for k, v in row.items()), flush=True)
    if args.out:
        args.out.write_text(json.dumps({'means': table, 'items': scores}, indent=2))  # Items allow paired diffs.


if __name__ == '__main__':
    main()
