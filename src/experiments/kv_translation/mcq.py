# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.9.1", "transformers==4.57.1", "accelerate==1.9.0", "bitsandbytes==0.50.2",
#   "safetensors==0.6.2", "huggingface-hub==0.36.0", "pyarrow==21.0.0",
# ]
# ///
"""Gold accuracy retention on multiple-choice reading, comparable to Speculative Encoding's headline metric.

The passage is the translated prefix; the question and options stay native. Each condition picks the option
label with the highest next-token log-probability after "Answer:". Retention is a condition's gold accuracy
divided by the native cache's, the ratio Base Labs / Ramp report. Passage-gain retention is the share of native's gain
over the question-only floor that a condition keeps. Agreement is how often it picks native's choice.

SQuAD is extractive: answers are generated greedily and scored by exact match and token F1.

  mcq.py --task race --count 200 --out DIR   -> DIR/<task>-<time>/rows.jsonl, summary.json
"""
import argparse
import ast
import json
import random
import string
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download

import harness
from conditions import CONDITIONS, Prepared
from data import Case
from run import git_commit

TASKS = {  # name: (dataset, revision, file)
    'race': ('ehovy/race', '2fec9fd81f1dc971569a9b729c43f2f0e6436637', 'high/test-00000-of-00001.parquet'),
    'boolq': ('google/boolq', '35b264d03638db9f4ce671b711558bf7ff0f80d5', 'data/validation-00000-of-00001.parquet'),
    'quality': ('emozilla/quality', '7142df0407e16a99e5cda9188edc7db01e8c151a',
                'data/validation-00000-of-00001-77baeb9538209706.parquet'),
    'squad': ('rajpurkar/squad', '7b6d24c440a36b6815f21b70d25016731768db1f', 'plain_text/validation-00000-of-00001.parquet'),
    'squad-short': ('rajpurkar/squad', '7b6d24c440a36b6815f21b70d25016731768db1f',
                    'plain_text/validation-00000-of-00001.parquet'),
    'drop': ('ucinlp/drop', '95cda593fae71b60b5b19f82de3fcf3298c1239c', 'data/validation-00000-of-00001.parquet'),
    # Train splits, for training prompts and held-out selection probes only.
    'squad-short-train': ('rajpurkar/squad', '7b6d24c440a36b6815f21b70d25016731768db1f',
                          'plain_text/train-00000-of-00001.parquet'),
    'race-train': ('ehovy/race', '2fec9fd81f1dc971569a9b729c43f2f0e6436637', 'high/train-00000-of-00001.parquet'),
    'squad-train': ('rajpurkar/squad', '7b6d24c440a36b6815f21b70d25016731768db1f', 'plain_text/train-00000-of-00001.parquet'),
    'drop-train': ('ucinlp/drop', '95cda593fae71b60b5b19f82de3fcf3298c1239c', 'data/train-00000-of-00001.parquet'),
}
LETTERS = 'ABCD'
QUALITY_WORDS = 4500
EXTRACTIVE = {  # Generated answers scored by token F1; the cue asks for a short answer.
    'squad': 'Answer with a short phrase from the passage.',
    'squad-short': 'Answer with only the exact short span from the passage, nothing else.',
    'drop': 'Answer with only a short span from the passage or a number, nothing else.',
}


def items(task, count, seed=20261129):
    """(case, labels, gold index) for a fixed random sample of the task."""
    repo, revision, path = TASKS[task]
    rows = pq.read_table(hf_hub_download(repo, path, repo_type='dataset', revision=revision)).to_pylist()
    random.Random(seed).shuffle(rows)
    if task == 'quality':  # Articles up to about 6k tokens, the long-context range we time.
        rows = [row for row in rows if len(row['article'].split()) <= QUALITY_WORDS]
    out, kind = [], task.removesuffix('-train')
    for i, row in enumerate(rows[:count]):
        if kind in EXTRACTIVE:  # Generated, scored by exact match and token F1 against the gold spans.
            passage = row['passage'] if kind == 'drop' else row['context']
            golds = list(row['answers_spans']['spans']) if kind == 'drop' else list(row['answers']['text'])
            prompt = (f"Passage:\n{passage.strip()}\n\nQuestion: {row['question'].strip()}\n"
                      f"{EXTRACTIVE[kind]}\nAnswer:")
            out.append((Case(f'{task}-{i}', prompt, row['question']), None, golds))
            continue
        if kind == 'boolq':
            passage, labels, gold = row['passage'], [' yes', ' no'], 0 if row['answer'] in (True, 'True') else 1
            choices = 'Answer yes or no.'
        else:
            options = ast.literal_eval(row['options']) if isinstance(row['options'], str) else row['options']
            passage, labels = row['article'], [f' {LETTERS[j]}' for j in range(len(options))]
            gold = LETTERS.index(row['answer']) if kind == 'race' else int(row['answer'])
            choices = '\n'.join(f'{LETTERS[j]}. {o}' for j, o in enumerate(options))
        prompt = f"Passage:\n{passage.strip()}\n\nQuestion: {row['question'].strip()}\n{choices}\nAnswer:"
        out.append((Case(f'{task}-{i}', prompt, row['question']), labels, gold))
    return out


@torch.no_grad()
def choice(h, prepared, features, labels):
    """Index of the label with the highest log-probability after the suffix, and the label log-probs."""
    logits = h.forward(prepared.suffix, h.cache(features)).logits[0, -1].float().log_softmax(-1)
    ids = [h.tokenizers['qwen'].encode(label, add_special_tokens=False)[0] for label in labels]
    scores = logits[ids]
    return int(scores.argmax()), scores.tolist()


def normalize(text):
    """SQuAD answer normalization: lowercase, drop punctuation and articles, collapse spaces."""
    text = ''.join(c for c in text.lower() if c not in set(string.punctuation))
    return ' '.join(w for w in text.split() if w not in ('a', 'an', 'the'))


def squad_scores(answer, golds):
    """Exact match and token F1 of the first line of an answer, best over the gold spans."""
    guess = normalize(answer.strip().split('\n')[0])
    em, f1 = 0.0, 0.0
    for gold in golds:
        gold = normalize(gold)
        em = max(em, float(guess == gold))
        common = Counter(guess.split()) & Counter(gold.split())
        overlap = sum(common.values())
        if overlap:
            precision, recall = overlap / len(guess.split()), overlap / len(gold.split())
            f1 = max(f1, 2 * precision * recall / (precision + recall))
    return em, f1


def bootstrap(values, rounds=2000, seed=0):
    rng, n = random.Random(seed), len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(rounds))
    return [means[int(0.025 * rounds)], means[int(0.975 * rounds)]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', choices=tuple(TASKS), required=True)
    parser.add_argument('--count', type=int, default=200)
    parser.add_argument('--conditions', nargs='+', default=['question_only', 'native', 'output3'])
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--dtype', choices=('float32', 'bfloat16'), default='float32',
                        help='Model dtype; bfloat16 fits long passages such as QuALITY on one GPU')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    directory = args.out / f'{args.task}-{time.strftime("%Y%m%d-%H%M%S")}'
    directory.mkdir(parents=True)
    h = harness.Harness(args.device, getattr(torch, args.dtype))
    (directory / 'config.json').write_text(json.dumps({'task': args.task, 'dataset': TASKS[args.task], 'count': args.count,
                                                       'conditions': args.conditions, 'dtype': args.dtype,
                                                       'commit': git_commit()}, indent=2))
    rows = []
    with (directory / 'rows.jsonl').open('x') as stream:
        for i, (case, labels, gold) in enumerate(items(args.task, args.count), 1):
            try:
                p = Prepared(h, case)
            except ValueError as error:  # No clean shared split for both tokenizers.
                print(f'skip {case.id}: {error}', flush=True)
                continue
            row = {'id': case.id, 'gold': gold, 'conditions': {}}
            for name in args.conditions:
                features = CONDITIONS[name](h, p)
                if labels is None:  # Extractive task: greedy answer, scored against the gold spans.
                    answer, _ = h.generate(p.suffix, h.cache(features))
                    em, f1 = squad_scores(answer['answer'], gold)
                    row['conditions'][name] = {'answer': answer['answer'], 'em': em, 'f1': f1}
                else:
                    pick, scores = choice(h, p, features, labels)
                    row['conditions'][name] = {'choice': pick, 'scores': scores}
            rows.append(row)
            stream.write(json.dumps(row) + '\n')
            stream.flush()
            print(f'{i}/{args.count} {case.id}', flush=True)
    summary = {'task': args.task, 'cases': len(rows)}
    if args.task in EXTRACTIVE:
        for name in args.conditions:
            summary[name] = {k: sum(r['conditions'][name][k] for r in rows) / len(rows) for k in ('em', 'f1')}
            if 'native' in args.conditions:  # Agreement with native: its first line as the only reference.
                pairs = [squad_scores(r['conditions'][name]['answer'],
                                      [r['conditions']['native']['answer'].strip().split('\n')[0]]) for r in rows]
                summary[name] |= {'em_vs_native': sum(e for e, _ in pairs) / len(rows),
                                  'f1_vs_native': sum(f for _, f in pairs) / len(rows)}
        base, floor = summary.get('native'), summary.get('question_only')
        for name in args.conditions:
            if base:
                summary[name]['f1_retention'] = summary[name]['f1'] / max(base['f1'], 1e-9)
                if floor and base['f1'] > floor['f1']:
                    summary[name]['f1_gain_retention'] = (summary[name]['f1'] - floor['f1']) / (base['f1'] - floor['f1'])
        (directory / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        return
    native = [float(r['conditions']['native']['choice'] == r['gold']) for r in rows] if 'native' in args.conditions else None
    floor = ([float(r['conditions']['question_only']['choice'] == r['gold']) for r in rows]
             if 'question_only' in args.conditions else None)
    for name in args.conditions:
        correct = [float(r['conditions'][name]['choice'] == r['gold']) for r in rows]
        entry = {'accuracy': sum(correct) / len(rows), 'accuracy_ci95': bootstrap(correct)}
        if native:
            entry['retention'] = entry['accuracy'] / max(sum(native) / len(rows), 1e-9)
            agree = [float(r['conditions'][name]['choice'] == r['conditions']['native']['choice']) for r in rows]
            entry['agreement_with_native'] = sum(agree) / len(rows)
            if floor:  # The share of the passage's gain over the no-passage floor that this condition keeps.
                gain = (sum(native) - sum(floor)) / len(rows)
                entry['passage_gain_retention'] = (entry['accuracy'] - sum(floor) / len(rows)) / gain if gain else None
        summary[name] = entry
    (directory / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
