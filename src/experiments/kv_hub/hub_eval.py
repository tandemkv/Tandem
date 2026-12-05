# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.9.1", "transformers==4.57.1", "accelerate==1.9.0", "safetensors==0.6.2", "huggingface-hub==0.36.0",
#   "sentencepiece==0.2.0", "protobuf==6.31.1", "pyarrow==21.0.0",
# ]
# ///
"""Agreement with the native target model when the passage cache comes through the v2 hub (gate V2-1).

For each direction source->target and task, the passage is translated through the hub (the target's BOS stays
native) and the target reads the question and options natively. RACE, QuALITY and BoolQ: the chosen label matches the
target's own choice with a native passage cache. SQuAD short-span: first-line token F1 with the target's own
greedy answer. Question-only (no passage) gives the floor. race-16k and race-32k hide the RACE passage among
RACE-train passages, about 15k and 30k tokens in all.

  hub_eval.py --hub DIR/hub.pt --count 200 --out DIR/eval.json
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

import torch
from transformers import DynamicCache

from hub import Hub, Pair, alignment, latest_source, tokenize
from hub_kv import kv_from_hidden, project, rotate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'kv_translation'))
from data import Case  # noqa: E402
from mcq import items, squad_scores  # noqa: E402

TASKS = {'race': None, 'squad-short': None, 'quality': None}
MAX_NEW = 24
LONG = {'race-16k': 11000, 'race-32k': 22000}  # Words in all: about 15k and 30k tokens.
# A sentence ends at a newline, or at a period before a space or the end, unless the period closes an initial or title.
SENTENCE_END = re.compile(r'\n|(?<!\b[A-Z])(?<!\bSt)(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bJr)(?<!\bSr)(?<!\bvs)(?<!\bMrs)\.(?=\s|$)')


def first_sentence(text):
    """Qwen3 states the span and keeps going on the same line, so SQuAD is also scored on the first sentence."""
    return SENTENCE_END.split(text.strip(), maxsplit=1)[0]


def label_ids(tokenizer, labels):
    """The token each model emits for each label (' A', ' B', ... or ' yes', ' no') right after 'Answer:'."""
    base = tokenizer('Answer:', add_special_tokens=False).input_ids
    return [tokenizer(f'Answer:{label}', add_special_tokens=False).input_ids[len(base)] for label in labels]


def long_race(words, count, offset, seed=20261203):
    """RACE-high test items whose passage hides at a random place among RACE-train passages, `words` words in all."""
    others = sorted({c.prompt[:c.prompt.rfind('\n\nQuestion: ')].removeprefix('Passage:\n')
                     for c, _, _ in items('race-train', 5000)})
    choose, out = random.Random(seed), []
    for case, labels, gold in items('race', offset + count)[offset:]:
        cut = case.prompt.rfind('\n\nQuestion: ')
        parts = [case.prompt[:cut].removeprefix('Passage:\n')]
        while sum(len(p.split()) for p in parts) < words:
            parts.append(choose.choice(others))
        choose.shuffle(parts)
        prompt = 'Passage:\n' + '\n\n'.join(parts) + case.prompt[cut:]
        out.append((Case(case.id, prompt, case.question), labels, gold))
    return out


@torch.no_grad()
def run_suffix(model, cache, suffix, generate):
    """Last-position log-probs after the suffix, or a greedy answer of up to MAX_NEW tokens."""
    start = cache.get_seq_length() if cache is not None else 0
    pos = torch.arange(start, start + len(suffix), device=model.device)
    out = model(input_ids=torch.tensor([suffix], device=model.device), past_key_values=cache, use_cache=True,
                cache_position=pos, position_ids=pos[None], logits_to_keep=1)
    if not generate:
        return out.logits[0, -1].float().log_softmax(-1)
    tokens, cache = [], out.past_key_values
    for _ in range(MAX_NEW):
        token = out.logits[0, -1].argmax().item()
        if token == model.config.eos_token_id or (isinstance(model.config.eos_token_id, list) and token in model.config.eos_token_id):
            break
        tokens.append(token)
        p = torch.tensor([cache.get_seq_length()], device=model.device)
        out = model(input_ids=torch.tensor([[token]], device=model.device), past_key_values=cache, use_cache=True,
                    cache_position=p, position_ids=p[None])
    return tokens


def native_count(offsets, sink=0, lead=0.0):
    """Leading target tokens kept native: a BOS, at least `sink` tokens, and at least a `lead` share."""
    return min(len(offsets), max(1 if offsets[0] == (0, 0) else 0, sink, round(lead * len(offsets))))


@torch.no_grad()
def hub_cache(pair, hub, source, target, prefix, zero_memory=False, gains=None, sink=0, lead=0.0, tile=None):
    """The target cache for prefix: the first native_count tokens native (exact, by causality), the rest from the hub."""
    model = pair.models[target]
    s_ids, s_off = tokenize(pair.tokenizers[source], prefix, 10 ** 6)
    t_ids, t_off = tokenize(pair.tokenizers[target], prefix, 10 ** 6)
    states = pair.states(source, s_ids)
    picks = [states[i][0] for i in hub.picks(pair.models[source].config.num_hidden_layers)]
    embeddings = model.model.embed_tokens(torch.tensor(t_ids, device=model.device))
    last = latest_source(s_off, t_off)
    features = alignment(s_off, t_off, last, model.device, hub.shape['cross']) if hub.align is not None else None
    x = None if target in hub.direct_u else hub(source, target, picks, embeddings, last, zero_memory, features, tile=tile)
    n = native_count(t_off, sink, lead)
    native = pair.states(target, t_ids[:n]) if n else None
    positions = torch.arange(len(t_ids), device=model.device)
    cache = DynamicCache(config=model.config)
    if target in hub.direct_u:  # K/V straight from the hub; native tokens keep their own.
        slots = hub(source, target, picks, embeddings, last, zero_memory, features, slots_only=True, tile=tile)
        kv = hub.direct_kv(target, hub.features(target, slots, embeddings))
        for layer in range(model.config.num_hidden_layers):
            k, v = kv[layer, 0], kv[layer, 1]
            if native is not None:
                h = native[layer][0]
                k = torch.cat((project(model, layer, h, 'k').float(), k[n:]))
                v = torch.cat((project(model, layer, h, 'v').float(), v[n:]))
            cache.update(rotate(model, layer, k.to(model.dtype), positions), v.to(model.dtype).transpose(0, 1)[None], layer)
        return cache
    for layer in range(model.config.num_hidden_layers):
        h = x[layer]
        if native is not None:
            h = torch.cat((native[layer][0].to(h), h[n:]))
        if gains is None:
            cache.update(*kv_from_hidden(model, layer, h, positions), layer)
        else:  # The gain applies to translated tokens only: native tokens keep their own K/V.
            k, v = kv_from_hidden(model, layer, h, positions, gains[target][layer])
            if native is not None:
                nk, nv = kv_from_hidden(model, layer, h[:n], positions[:n])
                k, v = torch.cat((nk, k[:, :, n:]), 2), torch.cat((nv, v[:, :, n:]), 2)
            cache.update(k, v, layer)
    return cache


@torch.no_grad()
def native_cache(pair, target, prefix):
    model = pair.models[target]
    ids, _ = tokenize(pair.tokenizers[target], prefix, 10 ** 6)
    return model(input_ids=torch.tensor([ids], device=model.device), use_cache=True).past_key_values


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hub', type=Path, required=True)
    parser.add_argument('--count', type=int, default=200)
    parser.add_argument('--tasks', nargs='+', default=list(TASKS))
    parser.add_argument('--sink', type=int, default=None, help='Leading tokens kept native (default: as trained)')
    parser.add_argument('--lead', type=float, default=0.0, help='Share of the passage kept native')
    parser.add_argument('--cross', action='store_true', help='Only cross-family directions')
    parser.add_argument('--pairs', nargs='+', help='Only these source:target directions')
    parser.add_argument('--offset', type=int, default=0,
                        help='Skip the first rows of each sample (stage 2 picks checkpoints on the first 100)')
    parser.add_argument('--tile', type=int, help='Run the hub in tiles of this many tokens (same result, less memory)')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--rows-out', type=Path, help='JSONL of generated answers (native, hub, bare, zeroed)')
    args = parser.parse_args()
    saved = torch.load(args.hub, map_location='cpu', weights_only=False)
    wanted = {m for p in args.pairs for m in p.split(':')} if args.pairs else set(saved['configs'])
    pair = Pair([m for m in saved['configs'] if m in wanted])  # Load only the models these directions need.
    device = next(iter(pair.models.values())).device
    hub = Hub.load(saved, device).eval()
    sink = saved.get('sink', 0) if args.sink is None else args.sink
    gains = {m: g.to(device) for m, g in saved['gains'].items()} if 'gains' in saved else None
    for m, model in pair.models.items():  # A model joined after those gains were learned starts at gain 1.
        if gains is not None and m not in gains:
            config = model.config
            gains[m] = torch.zeros(config.num_hidden_layers, 2, config.num_key_value_heads, device=device)
    names = list(pair.models)
    directions = [(a, b) for a in names for b in names if a != b or not args.cross]
    if args.pairs:
        directions = [tuple(p.split(':')) for p in args.pairs]
    results, rows = {}, []
    for task in args.tasks:
        cases = long_race(LONG[task], args.count, args.offset) if task in LONG else items(task, args.offset + args.count)[args.offset:]
        for source, target in directions:
            key, scores, floor, blind, kls = f'{task} {source}->{target}', [], [], [], []
            sentence, gold_line, gold_sentence, native_right, hub_right = [], [], [], [], []
            tokenizer, model = pair.tokenizers[target], pair.models[target]
            for case, labels, gold in cases:
                cut = case.prompt.rfind('\n\nQuestion: ')
                prefix, rest = case.prompt[:cut], case.prompt[cut:]
                suffix = tokenizer(rest, add_special_tokens=False).input_ids
                generate = labels is None
                reference = run_suffix(model, native_cache(pair, target, prefix), suffix, generate)
                translated = run_suffix(model, hub_cache(pair, hub, source, target, prefix, gains=gains, sink=sink,
                                                           lead=args.lead, tile=args.tile), suffix, generate)
                zeroed = run_suffix(model, hub_cache(pair, hub, source, target, prefix, True, gains, sink, args.lead,
                                                       args.tile), suffix, generate)
                bos, _ = tokenize(tokenizer, '', 1)
                bare = run_suffix(model, native_cache(pair, target, '') if bos else None, suffix, generate)
                if generate:
                    text = {k: tokenizer.decode(v) for k, v in (('ref', reference), ('hub', translated), ('bare', bare),
                                                                 ('zero', zeroed))}
                    first = [text['ref'].strip().split('\n')[0]]
                    scores.append(squad_scores(text['hub'], first)[1])
                    rows.append({'task': task, 'source': source, 'target': target, 'gold': gold, **text})
                    floor.append(squad_scores(text['bare'], first)[1])
                    blind.append(squad_scores(text['zero'], first)[1])
                    sentence.append(squad_scores(first_sentence(text['hub']), [first_sentence(text['ref'])])[1])
                    gold_line.append(squad_scores(text['ref'], gold)[1])
                    gold_sentence.append(squad_scores(first_sentence(text['ref']), gold)[1])
                    native_right.append(gold_sentence[-1])
                    hub_right.append(squad_scores(first_sentence(text['hub']), gold)[1])
                else:
                    ids = label_ids(tokenizer, labels)
                    pick = lambda logp: int(logp[ids].argmax())  # noqa: E731
                    scores.append(float(pick(translated) == pick(reference)))
                    floor.append(float(pick(bare) == pick(reference)))
                    native_right.append(float(pick(reference) == gold))
                    hub_right.append(float(pick(translated) == gold))
                    blind.append(float(pick(zeroed) == pick(reference)))
                    p, q = reference[ids].log_softmax(-1), translated[ids].log_softmax(-1)
                    kls.append((p.exp() * (p - q)).sum().item())
                    rows.append({'task': task, 'source': source, 'target': target, 'gold': gold, 'ids': ids,
                                 **{k: [round(x, 3) for x in v[ids].tolist()] for k, v in
                                    (('ref', reference), ('hub', translated), ('bare', bare), ('zero', zeroed))}})
            results[key] = {'agreement': sum(scores) / len(scores), 'question_only': sum(floor) / len(floor),
                            'zero_memory': sum(blind) / len(blind), 'cases': len(scores)}
            if sentence:
                results[key] |= {'agreement_sentence': sum(sentence) / len(sentence),
                                 'native_gold_f1': sum(gold_line) / len(gold_line),
                                 'native_gold_f1_sentence': sum(gold_sentence) / len(gold_sentence)}
            if kls:
                results[key]['choice_kl'] = sum(kls) / len(kls)
            # Gold accuracy (MCQ) or first-sentence gold F1 (SQuAD), and retention = translated / native.
            native_gold, hub_gold = sum(native_right) / len(native_right), sum(hub_right) / len(hub_right)
            results[key] |= {'native_gold': native_gold, 'hub_gold': hub_gold,
                             'retention': hub_gold / native_gold if native_gold else None}
            print(key, json.dumps(results[key]), flush=True)
    args.out.write_text(json.dumps(results, indent=2))
    if args.rows_out:  # Generated answers, for reading disagreements.
        args.rows_out.write_text(''.join(json.dumps(row) + '\n' for row in rows))


if __name__ == '__main__':
    main()
