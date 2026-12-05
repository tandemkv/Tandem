# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.9.1", "transformers==4.57.1", "accelerate==1.9.0", "safetensors==0.6.2", "huggingface-hub==0.36.0",
#   "sentencepiece==0.2.0", "protobuf==6.31.1", "pyarrow==21.0.0",
# ]
# ///
"""Tandem v2 stage 2: fit the hub to the frozen target's next-token distributions.

The passage goes through the hub; the target reads the rest natively. QA prompts (HotpotQA flipped / bridge / full,
SQuAD-train, RACE-train) use v1's skew KL against the native target's greedy answer: 0.3 forward + 0.7 reverse
on answer positions, weighted by 1 + 4 JSD(native with the passage || without it), plus 0.25 forward on the
question. WikiText prompts put the first 75% through the hub and fit the next 64 tokens with forward KL.
A learned log-gain per target layer, role and KV head rescales the predicted K/V before RoPE. Each optimizer
step runs four prompts into each target (three cross-family, one self) and balances the shared hub gradients of
the two targets to equal norm. Both language models stay frozen.

  stage2.py --hub DIR/hub.pt --minutes 90 --out DIR2   -> DIR2/hub.pt (with gains), DIR2/log.jsonl
"""
import argparse
import functools
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from transformers import DynamicCache

from hub import Hub, Pair, alignment, latest_source, pre_rope, tokenize
from hub_eval import SENTENCE_END, first_sentence, hub_cache, label_ids, native_cache, native_count, run_suffix
from hub_kv import rotate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'kv_translation'))
from data import bridge_train_cases, wiki_cases  # noqa: E402
from mcq import items, squad_scores  # noqa: E402
from train_keys import train_cases  # noqa: E402

OWN = ('inputs.', 'seed.', 'mix.', 'film.', 'outputs.', 'layer_outputs.', 'layer_biases.')  # Per-model; the rest is shared.
PREFIX, CONTINUATION, ANSWER = 1536, 64, 24
TRAINED_ROWS = 30000  # prompts() trains on the first rows of each train split; the picker reads past them.


def packed(prompt, contexts, choose, words=(2500, 4000)):
    """A SQuAD prompt whose passage hides among other SQuAD-train passages, `words` words in all."""
    cut = prompt.rfind('\n\nQuestion: ')
    gold = prompt[:cut].removeprefix('Passage:\n')
    parts, target = [gold], choose.randint(*words)
    while sum(len(p.split()) for p in parts) < target:
        other = choose.choice(contexts)
        if other != gold:
            parts.append(other)
    choose.shuffle(parts)
    return 'Passage:\n' + '\n\n'.join(parts) + prompt[cut:]


MIX = {'hotpot': .35, 'squad': .25, 'race': .20, 'wiki': .20, 'drop': 0.0}


def prompts(seed=20261201, words=1500, pack=0.0, pack_words=(2500, 4000), mix=None):
    """An endless mix of (kind, prefix text, native text), drawn by the shares in `mix` (default MIX)."""
    mix = mix or MIX
    fit, _ = train_cases()
    hotpot = [(c.prompt, c.split_at) for c in fit] + \
             [(c.prompt, c.split_at) for c in bridge_train_cases()[:-300]] + \
             [(c.prompt, c.split_at) for c in bridge_train_cases(flipped=True)[:-300]]
    squad = [(c.prompt, '\n\nQuestion: ') for c, _, _ in items('squad-train', 30000)]
    contexts = sorted({p[:p.rfind('\n\nQuestion: ')].removeprefix('Passage:\n') for p, _ in squad})
    race = [(c.prompt, '\n\nQuestion: ') for c, _, _ in items('race-train', 30000)]
    drop = [(c.prompt, '\n\nQuestion: ') for c, _, _ in items('drop-train', 80000)] if mix.get('drop') else []
    wiki = [c.prompt.split('\n\nQuestion: ')[0].removeprefix('Passage:\n') for c in wiki_cases(8000, words=words)]
    choose = random.Random(seed)
    for pool in (hotpot, squad, race, wiki, drop):
        choose.shuffle(pool)
    streams = {'hotpot': iter(hotpot), 'squad': iter(squad), 'race': iter(race), 'wiki': iter(wiki), 'drop': iter(drop)}
    kinds = [k for k, share in mix.items() if share]
    while True:
        kind = choose.choices(kinds, [mix[k] for k in kinds])[0]
        item = next(streams[kind])
        if kind == 'squad' and choose.random() < pack:  # Long-passage retrieval: the answer is in one of many.
            item = (packed(item[0], contexts, choose, pack_words), item[1])
        if kind == 'wiki':
            cut = int(len(item) * 0.75)
            yield kind, item[:cut], item[cut:]
        else:
            prompt, marker = item
            cut = prompt.rfind(marker)
            yield kind, prompt[:cut], prompt[cut:]


def trainable_cache(pair, hub, gains, source, target, prefix, sink=0, lead=0.0):
    """The hub's cache for the prefix with gradients to the hub and gains; a BOS and `sink` tokens stay native."""
    model = pair.models[target]
    s_ids, s_off = tokenize(pair.tokenizers[source], prefix, 10 ** 6)
    t_ids, t_off = tokenize(pair.tokenizers[target], prefix, 10 ** 6)
    states = pair.states(source, s_ids)
    picks = [states[i][0] for i in hub.picks(pair.models[source].config.num_hidden_layers)]
    embeddings = model.model.embed_tokens(torch.tensor(t_ids, device=model.device))
    last = latest_source(s_off, t_off)
    features = alignment(s_off, t_off, last, model.device, hub.shape['cross']) if hub.align is not None else None
    x = hub(source, target, picks, embeddings, last, features=features)
    n = native_count(t_off, sink, lead)
    native = pair.states(target, t_ids[:n]) if n else None
    positions = torch.arange(len(t_ids), device=model.device)
    cache = DynamicCache(config=model.config)
    for layer in range(model.config.num_hidden_layers):
        k, v = pre_rope(model, layer, x[layer])
        k, v = k * gains[target][layer, 0].exp()[:, None], v * gains[target][layer, 1].exp()[:, None]
        if n:
            with torch.no_grad():
                nk, nv = pre_rope(model, layer, native[layer][0])
            k, v = torch.cat((nk, k[n:])), torch.cat((nv, v[n:]))
        cache.update(rotate(model, layer, k.to(model.dtype), positions), v.to(model.dtype).transpose(0, 1)[None], layer)
    return cache, len(t_ids)


def trim(tokenizer, text, limit):
    """The text cut so it tokenizes to at most `limit` tokens (with any BOS)."""
    _, offsets = tokenize(tokenizer, text, limit)
    return text[:offsets[-1][1]] if offsets and offsets[-1][1] else text


def sentence_reply(tokenizer, reply):
    """The greedy answer up to the end of its first sentence (Qwen3 states the span, then runs on)."""
    for i in range(len(reply)):  # Look one token ahead, so '3' '.' '14' is not cut at the period.
        text = tokenizer.decode(reply[:i + 1]).lstrip()
        ahead = tokenizer.decode(reply[:i + 2]).lstrip() if i + 1 < len(reply) else text + ' '
        end = SENTENCE_END.search(ahead)
        if end and end.start() < len(text) and first_sentence(ahead):
            return reply[:i + 1]
    return reply


def loss_for(pair, hub, gains, source, target, kind, prefix, rest, limit=PREFIX, sink=0, sentence=False, lead=0.0):
    model, tokenizer = pair.models[target], pair.tokenizers[target]
    prefix = trim(pair.tokenizers[source], trim(tokenizer, prefix, limit), limit)
    suffix = tokenizer(rest, add_special_tokens=False).input_ids
    with torch.no_grad():
        if kind == 'wiki':
            ids, answer = suffix[:CONTINUATION], None
        else:
            reply = run_suffix(model, native_cache(pair, target, prefix), suffix, True)
            if sentence:
                reply = sentence_reply(tokenizer, reply)
            if not reply:
                return None
            ids, answer = suffix + reply[:-1], len(suffix) - 1
        prefix_ids, _ = tokenize(tokenizer, prefix, 10 ** 6)
        full = model(input_ids=torch.tensor([prefix_ids + ids], device=model.device)).logits[0, len(prefix_ids):]
        teacher = full.float().log_softmax(-1)
        weights = None
        if answer is not None:  # How much each answer position depends on the passage, under the native target.
            bos, _ = tokenize(tokenizer, '', 1)
            base = model(input_ids=torch.tensor([bos + ids], device=model.device)).logits[0, len(bos):]
            base, t = base.float().log_softmax(-1)[answer:], teacher[answer:]
            middle = torch.logaddexp(t, base) - math.log(2)
            jsd = 0.5 * ((t.exp() * (t - middle)).sum(-1) + (base.exp() * (base - middle)).sum(-1))
            weights = 1 + 4 * jsd
    cache, length = trainable_cache(pair, hub, gains, source, target, prefix, sink, lead)
    pos = torch.arange(length, length + len(ids), device=model.device)
    student = model(input_ids=torch.tensor([ids], device=model.device), past_key_values=cache, cache_position=pos,
                    position_ids=pos[None]).logits[0].float().log_softmax(-1)
    forward = (teacher.exp() * (teacher - student)).sum(-1)
    if answer is None:
        return forward.mean()
    reverse = (student.exp() * (student - teacher)).sum(-1)[answer:]
    head = 0.25 * forward[:answer].mean() if answer else 0.0
    return head + (weights * (0.3 * forward[answer:] + 0.7 * reverse)).sum() / weights.sum()


def layered(saved, models):
    """The saved hub with each model's shared output projection copied to every target layer: same outputs."""
    state, shape = dict(saved['state']), dict(saved.get('shape', {}))
    shape['layered'] = list(shape.get('layered', []))
    for m in models:
        if m in shape['layered']:
            continue
        weight, bias = state.pop(f'outputs.{m}.weight'), state.pop(f'outputs.{m}.bias')
        layers = saved['configs'][m]['layers']
        state[f'layer_outputs.{m}'] = weight.T[None].repeat(layers, 1, 1).contiguous()
        state[f'layer_biases.{m}'] = bias[None, None].repeat(layers, 1, 1).contiguous()
        shape['layered'].append(m)
    return {**saved, 'state': state, 'shape': shape}


@torch.no_grad()
def calibrate(pair, hub, gains, stream, count):
    """Set each key log-gain so the hub's pre-RoPE key RMS per layer and head matches native (cross-family)."""
    names = list(pair.models)
    for source, target in ((names[0], names[1]), (names[1], names[0])):
        model = pair.models[target]
        sums = torch.zeros(2, *gains[target].shape, device=gains[target].device)  # [native or hub, layer, K/V, head]
        done = 0
        while done < count:
            _, prefix, _ = next(stream)
            prefix = trim(pair.tokenizers[source], trim(pair.tokenizers[target], prefix, PREFIX), PREFIX)
            s_ids, s_off = tokenize(pair.tokenizers[source], prefix, 10 ** 6)
            t_ids, t_off = tokenize(pair.tokenizers[target], prefix, 10 ** 6)
            states, native = pair.states(source, s_ids), pair.states(target, t_ids)
            picks = [states[i][0] for i in hub.picks(pair.models[source].config.num_hidden_layers)]
            last = latest_source(s_off, t_off)
            features = alignment(s_off, t_off, last, model.device, hub.shape['cross']) if hub.align is not None else None
            x = hub(source, target, picks, native[0][0], last, features=features)
            keep = torch.tensor([o[1] > o[0] for o in t_off], device=model.device)
            for layer in range(model.config.num_hidden_layers):
                for row, h in enumerate((native[layer][0], x[layer])):
                    k, v = pre_rope(model, layer, h)
                    sums[row, layer, 0] += k[keep].pow(2).mean((0, 2))
                    sums[row, layer, 1] += v[keep].pow(2).mean((0, 2))
            done += 1
        # Keys only: restoring key RMS restores attention temperature, but inflating values that stage 1 shrank
        # toward their mean amplifies their error (a 3-row check: M->Q RACE KL .19 -> 2.41 with values scaled).
        gains[target].data[:, 0] = 0.5 * torch.log(sums[0, :, 0] / sums[1, :, 0].clamp(min=1e-12))
        print(f'calibrated {target}: mean log-gain K {gains[target][:, 0].mean():.3f} V {gains[target][:, 1].mean():.3f}',
              flush=True)


def passage(case):
    return case.prompt[:case.prompt.rfind('\n\nQuestion: ')]


@functools.lru_cache
def reserved(task, count):
    """Picker cases from train rows that no training prompt uses and whose passages no trained row shares,
    so checkpoint choice never touches the evaluation samples or the training passages."""
    rows = items(f'{task}-train', TRAINED_ROWS + 20 * count)
    seen = {passage(case) for case, _, _ in rows[:TRAINED_ROWS]}
    out = [row for row in rows[TRAINED_ROWS:] if passage(row[0]) not in seen][:count]
    assert len(out) == count, (task, len(out))
    return out


@torch.no_grad()
def picker(pair, hub, gains, count, sink=0, directions=None):
    """Cross-family agreement with the native target on reserved train rows: RACE choice (and 4-choice KL),
    SQuAD-short first-sentence F1."""
    names, out = list(pair.models), {}
    for source, target in directions or ((names[0], names[1]), (names[1], names[0])):
        model, tokenizer = pair.models[target], pair.tokenizers[target]
        for task in ('race', 'squad-short'):
            scores, kls = [], []
            for case, labels, _ in reserved(task, count):
                cut = case.prompt.rfind('\n\nQuestion: ')
                prefix, suffix = case.prompt[:cut], tokenizer(case.prompt[cut:], add_special_tokens=False).input_ids
                generate = labels is None
                ref = run_suffix(model, native_cache(pair, target, prefix), suffix, generate)
                got = run_suffix(model, hub_cache(pair, hub, source, target, prefix, gains=gains, sink=sink), suffix, generate)
                if generate:
                    first = [first_sentence(tokenizer.decode(ref))]
                    scores.append(squad_scores(first_sentence(tokenizer.decode(got)), first)[1])
                else:
                    ids = label_ids(tokenizer, labels)
                    p, q = ref[ids].log_softmax(-1), got[ids].log_softmax(-1)
                    scores.append(float(p.argmax() == q.argmax()))
                    kls.append((p.exp() * (p - q)).sum().item())
            out[f'{task} {source}->{target}'] = sum(scores) / len(scores)
            if kls:
                out[f'race_kl {source}->{target}'] = sum(kls) / len(kls)
    agreement = [v for k, v in out.items() if not k.startswith('race_kl')]
    out['mean'] = sum(agreement) / len(agreement)
    kls = [v for k, v in out.items() if k.startswith('race_kl ')]
    out['race_kl'] = sum(kls) / len(kls)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hub', type=Path, required=True, help='Stage-1 hub.pt, or a stage-2 hub-N.pt to continue')
    parser.add_argument('--lr', type=float, default=4e-5)
    parser.add_argument('--gain-lr', type=float, default=2e-3)
    parser.add_argument('--calibrate', type=int, default=0, help='Passages for an RMS init of the key gains (0: none)')
    parser.add_argument('--steps', type=int, default=3000, help='Optimizer steps (8 prompts each)')
    parser.add_argument('--minutes', type=float, default=90)
    parser.add_argument('--warmup', type=int, default=50)
    parser.add_argument('--picks', type=int, default=3, help='Picker runs during training, evenly spaced in time')
    parser.add_argument('--count', type=int, default=100, help='Picker rows per task and direction')
    parser.add_argument('--stop-pick', type=int, default=1, help='Picker run that may early-stop a flat run')
    parser.add_argument('--stop-gain', type=float, default=0.015, help='Minimum picker gain over step 0 by then')
    parser.add_argument('--collapse', type=float, default=0.0, help='Stop at any picker run below this mean')
    parser.add_argument('--prefix', type=int, default=PREFIX, help='Longest passage, in tokens')
    parser.add_argument('--words', type=int, default=1500, help='Longest WikiText opening, in words')
    parser.add_argument('--sentence', action='store_true', help='Fit teacher answers only to their first sentence')
    parser.add_argument('--pack', type=float, default=0.0, help='Share of SQuAD prompts packed among other passages')
    parser.add_argument('--pack-words', type=int, nargs=2, default=[2500, 4000], help='Packed prompt length range')
    parser.add_argument('--leads', type=float, nargs='+', default=[0.0],
                        help='Native-lead shares, one drawn per prompt (e.g. 0 0 .15 .25)')
    parser.add_argument('--mix', type=float, nargs=5, metavar=('HOTPOT', 'SQUAD', 'RACE', 'WIKI', 'DROP'),
                        help=f'Training prompt shares (default {list(MIX.values())})')
    parser.add_argument('--layered', nargs='*', default=[],
                        help='Give these models one output projection per target layer, copied from the shared one')
    parser.add_argument('--new', help='Train only this model\'s own hub layers and gains (stage 2 after onboarding)')
    parser.add_argument('--seed', type=int, default=20261201, help='Prompt stream order (change it when resuming)')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    saved = torch.load(args.hub, map_location='cpu', weights_only=False)
    pair = Pair(list(saved['configs']))
    device = next(iter(pair.models.values())).device
    if args.layered:
        saved = layered(saved, args.layered)
    hub = Hub.load(saved, device)
    sink = saved.get('sink', 0)
    names = list(pair.models)
    if args.new:
        for n, p in hub.named_parameters():
            p.requires_grad_(hub.owned(n, args.new))
    gains = {m: torch.zeros(c.config.num_hidden_layers, 2, c.config.num_key_value_heads, device=device,
                            requires_grad=not args.new or m == args.new) for m, c in pair.models.items()}
    with torch.no_grad():  # Continue from a stage-2 checkpoint's gains (the optimizer state starts fresh).
        for m, g in saved.get('gains', {}).items():
            gains[m].copy_(g)
    shared = [p for n, p in hub.named_parameters() if p.requires_grad and (args.new or not n.startswith(OWN))]
    own = [p for n, p in hub.named_parameters() if p.requires_grad and not args.new and n.startswith(OWN)]
    optimizer = torch.optim.AdamW([{'params': shared + own, 'lr': args.lr, 'weight_decay': 0.01},
                                   {'params': [g for g in gains.values() if g.requires_grad], 'lr': args.gain_lr,
                                    'weight_decay': 0.0}])
    clock = {'start': None}

    def progress(n):  # By steps or by wall time, whichever is further along: the run stops at either cap.
        elapsed = (time.time() - clock['start']) / (args.minutes * 60) if clock['start'] else 0.0
        return min(1.0, max(n / args.steps, elapsed))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda n: min(1.0, (n + 1) / args.warmup) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress(n)))))
    if args.new:  # Into the new model from each trained one and itself; out of it into each trained one.
        old = [m for m in names if m != args.new]
        plan = {args.new: [(m, args.new) for m in old] + [(args.new, args.new)], **{m: [(args.new, m)] for m in old}}
        directions = [d for m in old for d in ((m, args.new), (args.new, m))]
    else:
        plan = {names[1]: [(names[0], names[1])] * 3 + [(names[1], names[1])],
                names[0]: [(names[1], names[0])] * 3 + [(names[0], names[0])]}
        directions = None
    draw = random.Random(args.seed + 1)
    mix = dict(zip(MIX, args.mix)) if args.mix else None
    stream, log = prompts(args.seed, args.words, args.pack, args.pack_words, mix), (args.out / 'log.jsonl').open('a')

    def save(step, record):
        log.write(json.dumps(record) + '\n')
        log.flush()
        print(json.dumps(record), flush=True)
        torch.save({'state': hub.state_dict(), 'configs': saved['configs'], 'align': saved.get('align', False),
                    'shape': hub.shape, 'sink': sink,
                    'gains': {m: g.detach().cpu() for m, g in gains.items()}, 'step': step, 'stage': 2,
                    'picker': record.get('picker')}, args.out / f'hub-{step}.pt')

    hub.eval()
    base = picker(pair, hub, gains, args.count, sink, directions)  # Uncalibrated: the early stop compares against this.
    record = {'step': 0, 'picker': base}
    if args.calibrate:
        calibrate(pair, hub, gains, stream, args.calibrate)
        record['calibrated'] = picker(pair, hub, gains, args.count, sink, directions)
    save(0, record)
    started, step, running, next_pick = time.time(), 0, [], 1
    clock['start'] = started
    while step < args.steps and time.time() - started < args.minutes * 60:
        hub.train()
        norms = {}
        for target, pairs in plan.items():  # Gradients per target, then balance the shared part.
            for source, tgt in pairs:
                kind, prefix, rest = next(stream)
                lead = draw.choice(args.leads)
                try:
                    loss = loss_for(pair, hub, gains, source, tgt, kind, prefix, rest, args.prefix, sink, args.sentence,
                                    lead)
                except ValueError:  # No clean split for a tokenizer.
                    continue
                if loss is None:
                    continue
                (loss / len(pairs)).backward()
                running.append(loss.item())
            norms[target] = [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in shared]
            for p in shared:
                p.grad = None
        sizes = {t: torch.sqrt(sum((g ** 2).sum() for g in grads)) for t, grads in norms.items()}
        nu = sum(sizes.values()) / len(sizes)
        for i, p in enumerate(shared):
            p.grad = sum(norms[t][i] * nu / (sizes[t] + 1e-6) for t in norms) / len(norms)
        torch.nn.utils.clip_grad_norm_(shared, 1.0)
        if own:
            torch.nn.utils.clip_grad_norm_(own, 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        for g in gains.values():
            g.grad = None
        step += 1
        if step % 25 == 0:
            print(json.dumps({'step': step, 'train': sum(running) / max(len(running), 1),
                              'minutes': (time.time() - started) / 60}), flush=True)
            running.clear()
        if time.time() - started >= next_pick * args.minutes * 60 / args.picks:
            next_pick += 1
            hub.eval()
            record = {'step': step, 'picker': picker(pair, hub, gains, args.count, sink, directions),
                      'minutes': (time.time() - started) / 60}
            save(step, record)
            gain = record['picker']['mean'] - base['mean']
            if next_pick == args.stop_pick + 1 and gain < args.stop_gain and record['picker']['race_kl'] >= base['race_kl']:
                print(f'EARLY STOP: picker {gain:+.3f} and RACE KL not better', flush=True)
                break
            if record['picker']['mean'] < args.collapse:
                print(f"EARLY STOP: picker {record['picker']['mean']:.3f} below {args.collapse}", flush=True)
                break
    hub.eval()
    save(step, {'step': step, 'picker': picker(pair, hub, gains, args.count, sink, directions), 'minutes': (time.time() - started) / 60})
    print('STAGE2 DONE', flush=True)


if __name__ == '__main__':
    main()
