# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.9.1", "transformers==4.57.1", "accelerate==1.9.0", "safetensors==0.6.2", "huggingface-hub==0.36.0",
#   "sentencepiece==0.2.0", "protobuf==6.31.1", "pyarrow==21.0.0",
# ]
# ///
"""Entity binding: 12 questions on one passage where three bidders each have their own city, price and schedule.

Each answer belongs to one entity and the passage names the other two in the same way, so picking the wrong
entity's fact counts as wrong. Scored by recall: the share of the gold answer's tokens in the first sentence of the
reply (Qwen3 often quotes the whole sentence that holds the fact), for the native and the hub cache. Agreement is
token F1 between the two replies.

  binding.py --hub hub.pt --pairs qwen3:mistral mistral:qwen3 --out DIR/binding.json
"""
import argparse
import json
from pathlib import Path

import torch

from hub import Hub, Pair
from hub_eval import first_sentence, hub_cache, native_cache, run_suffix
from mcq import normalize, squad_scores

PASSAGE = (
    'Three companies bid for the Larkspur rail contract in 2019. Mertens Group, based in Antwerp, offered to build '
    'the line for 2.3 billion euros in 41 months. Okafor Engineering, from Lagos, bid 1.9 billion euros but needed 56 '
    'months. Daichi Works of Osaka proposed 2.7 billion euros and the fastest schedule, 33 months. The selection '
    'panel, chaired by transport minister Lena Vogt, weighted cost at 60 percent and speed at 40 percent. Okafor '
    'Engineering won on points, but its chief executive, Samuel Okafor, resigned in 2021 after a dispute over steel '
    'prices, and Mertens Group took over the remaining work. The line finally opened in August 2024, 14 months later '
    'than Okafor\'s original schedule, at a final cost of 2.6 billion euros.')
QUESTIONS = [
    ('Which company won the contract?', 'Okafor Engineering'),
    ('How much did Mertens Group bid?', '2.3 billion euros'),
    ('How much did Okafor Engineering bid?', '1.9 billion euros'),
    ('How much did Daichi Works bid?', '2.7 billion euros'),
    ('Which company proposed the fastest schedule?', 'Daichi Works'),
    ('How many months did Okafor Engineering need?', '56 months'),
    ('How many months did Mertens Group need?', '41 months'),
    ('Where is Daichi Works based?', 'Osaka'),
    ('Where is Mertens Group based?', 'Antwerp'),
    ('Who chaired the selection panel?', 'Lena Vogt'),
    ('Who resigned in 2021?', 'Samuel Okafor'),
    ('Which company took over the remaining work?', 'Mertens Group'),
]
STRESS = [  # Informational, reported apart: arithmetic across entities and two facts in order.
    ('How much more did Daichi Works bid than Okafor Engineering?', '0.8 billion euros'),
    ('Which company originally won the contract, and which company later took over the work?',
     'Okafor Engineering, Mertens Group'),
]
CUE = 'Answer with only the exact short span from the passage, nothing else.'


def recall(answer, gold):
    """Share of the gold answer's tokens found in the answer."""
    have, want = normalize(answer).split(), normalize(gold).split()
    return sum(w in have for w in want) / len(want)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hub', type=Path, required=True)
    parser.add_argument('--pairs', nargs='+', required=True, help='source:target directions')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    saved = torch.load(args.hub, map_location='cpu', weights_only=False)
    directions = [tuple(p.split(':')) for p in args.pairs]
    pair = Pair([m for m in saved['configs'] if any(m in d for d in directions)])
    device = next(iter(pair.models.values())).device
    hub = Hub.load(saved, device).eval()
    gains = {m: g.to(device) for m, g in saved['gains'].items()}
    prefix = f'Passage:\n{PASSAGE}'
    results, rows = {}, []
    for source, target in directions:
        tokenizer, model = pair.tokenizers[target], pair.models[target]
        native = native_cache(pair, target, prefix)
        translated = hub_cache(pair, hub, source, target, prefix, gains=gains, sink=saved.get('sink', 0))
        scores = {'native': [], 'hub': [], 'agreement': [], 'stress_native': [], 'stress_hub': []}
        for question, gold in QUESTIONS + STRESS:
            stress = (question, gold) in STRESS
            suffix = tokenizer(f'\n\nQuestion: {question}\n{CUE}\nAnswer:', add_special_tokens=False).input_ids
            answers = [first_sentence(tokenizer.decode(run_suffix(model, cache, suffix, True)))
                       for cache in (native, translated)]
            if stress:
                scores['stress_native'].append(recall(answers[0], gold))
                scores['stress_hub'].append(recall(answers[1], gold))
            else:
                scores['native'].append(recall(answers[0], gold))
                scores['hub'].append(recall(answers[1], gold))
                scores['agreement'].append(squad_scores(answers[1], [answers[0]])[1])
            rows.append({'source': source, 'target': target, 'question': question, 'gold': gold,
                         'native': answers[0], 'hub': answers[1]})
        results[f'{source}->{target}'] = {k: sum(v) / len(v) for k, v in scores.items()}
        print(f'{source}->{target}', json.dumps(results[f'{source}->{target}']), flush=True)
    args.out.write_text(json.dumps({'results': results, 'rows': rows}, indent=1))


if __name__ == '__main__':
    main()
