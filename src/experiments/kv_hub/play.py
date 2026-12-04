# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.9.1", "transformers==4.57.1", "accelerate==1.9.0", "safetensors==0.6.2", "huggingface-hub==0.36.0",
#   "sentencepiece==0.2.0", "protobuf==6.31.1", "pyarrow==21.0.0", "gradio==5.9.1",
# ]
# ///
"""A web page for trying the hub by hand: pick a sender and a receiver, give a passage and a question.

The receiver answers three ways: reading the passage itself (native), reading the passage cache translated from
the sender's hidden states (hub), and with no passage (question only). Models load on first use; at most
--keep stay on the GPU. The page listens on 127.0.0.1 only; reach it through an SSH tunnel.

  play.py --hub hub-5fam-v2.pt --port 7860
"""
import argparse
import copy
import random
import time
from pathlib import Path

import gradio as gr
import torch

import hub_eval
from transformers import DynamicCache

from hub import Hub, Pair, latest_source
from hub_eval import hub_cache, native_cache, native_count, run_suffix, tokenize
from hub_kv import kv_from_hidden, load
from mcq import items


BRIDGE = (
    'The Halvorsen Bridge opened on 14 March 1987 after six years of construction. It spans 1,284 metres across the '
    'Vestre Fjord and cost 412 million kroner, nearly double the original estimate of 230 million. The chief engineer, '
    'Ingrid Solberg, later wrote that the delays came from two collapses of the temporary scaffolding in 1983 and '
    '1985. Traffic averaged 9,400 vehicles a day in its first year and passed 21,000 by 2010. A toll of 35 kroner per '
    'car was charged until 2004, when the regional government paid off the remaining debt.')
BIDDERS = (
    'Three companies bid for the Larkspur rail contract in 2019. Mertens Group, based in Antwerp, offered to build '
    'the line for 2.3 billion euros in 41 months. Okafor Engineering, from Lagos, bid 1.9 billion euros but needed 56 '
    'months. Daichi Works of Osaka proposed 2.7 billion euros and the fastest schedule, 33 months. The selection '
    'panel, chaired by transport minister Lena Vogt, weighted cost at 60 percent and speed at 40 percent. Okafor '
    'Engineering won on points, but its chief executive, Samuel Okafor, resigned in 2021 after a dispute over steel '
    'prices, and Mertens Group took over the remaining work. The line finally opened in August 2024, 14 months later '
    'than Okafor\'s original schedule, at a final cost of 2.6 billion euros.')


class Models(Pair):
    """Pair that loads models on first use and drops the least recently used past `keep`."""

    def __init__(self, keep):
        self.tokenizers, self.models, self.keep = {}, {}, keep

    def need(self, *names):
        for name in names:
            if name in self.models:
                self.models[name] = self.models.pop(name)  # Most recent last.
                continue
            while len(self.models) >= self.keep:
                old = next(n for n in self.models if n not in names)
                del self.models[old]
                torch.cuda.empty_cache()
            self.tokenizers[name], self.models[name] = load(name)
            self.models[name].requires_grad_(False)


def timed(fn, repeats=3):
    """Median milliseconds over repeats, after one warm-up call."""
    fn()
    values = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        values.append((time.perf_counter() - start) * 1000)
    return sorted(values)[len(values) // 2]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hub', type=Path, required=True)
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--keep', type=int, default=2, help='Models kept on the GPU at once')
    args = parser.parse_args()
    saved = torch.load(args.hub, map_location='cpu', weights_only=False)
    names = list(saved['configs'])
    hub = Hub.load(saved, 'cuda').eval()
    fast = copy.deepcopy(hub).to(torch.bfloat16)  # Timed in bf16, as hub.py speed measures it.
    gains = {m: g.cuda() for m, g in saved['gains'].items()}
    sink = saved.get('sink', 0)
    models = Models(args.keep)
    squad = items('squad', 500)
    contexts = sorted({c.prompt[:c.prompt.rfind('\n\nQuestion: ')].removeprefix('Passage:\n') for c, _, _ in squad})

    def trim(text):
        """Cut a raw-prompt run-on: a new question or passage, a repeated "Answer:", or a "(Note" aside."""
        for stop in ('\nQuestion:', '\nPassage:', 'Question:', 'Answer:', '(Note'):
            if stop in text:
                text = text[:text.index(stop)]
        return text.strip()

    @torch.no_grad()
    def answer(source, target, passage, question, lead, max_new, raw):
        models.need(source, target)
        hub_eval.MAX_NEW = int(max_new)
        tokenizer, model = models.tokenizers[target], models.models[target]
        prefix = f'Passage:\n{passage.strip()}'
        suffix = tokenizer(f'\n\nQuestion: {question.strip()}\nAnswer:', add_special_tokens=False).input_ids
        decode = lambda ids: tokenizer.decode(ids).strip()  # noqa: E731
        native = native_cache(models, target, prefix)
        translated = hub_cache(models, hub, source, target, prefix, gains=gains, sink=sink, lead=lead / 100, tile=4096)
        bos, _ = tokenize(tokenizer, '', 1)
        bare = native_cache(models, target, '') if bos else None
        texts = [decode(run_suffix(model, cache, suffix, True)) for cache in (native, translated, bare)]
        if not raw:
            texts = [trim(t) for t in texts]
        native_ms, receiver_ms, sender_ms = speed(source, target, prefix, suffix, lead / 100)
        tokens = len(tokenize(tokenizer, prefix, 10 ** 6)[0])
        stats = (f'{tokens} passage tokens in {target}. Receiver prefill: native {native_ms:.0f} ms, '
                 f'hub {receiver_ms:.0f} ms (**{native_ms / receiver_ms:.1f}x**; bf16, median of 3). Sender ({source}) prefill: '
                 f'{sender_ms:.0f} ms, which the sender pays anyway. Models on GPU: {", ".join(models.models)}.')
        if tokens < 2048:
            stats += ('\n\n*Short passage: below about 2k tokens the hub\'s fixed cost outweighs native prefill, so it '
                      'can be slower. The speedup grows with length (about 2-3x at 8k, 4-5x at 32k). In serving, '
                      'short passages would just be prefilled natively.*')
        return *texts, stats

    @torch.no_grad()
    def speed(source, target, prefix, suffix, lead):
        """Receiver time to first token: native prefill against the bf16 hub, cache rebuild and suffix."""
        model = models.models[target]
        s_ids, s_off = tokenize(models.tokenizers[source], prefix, 10 ** 6)
        t_ids, t_off = tokenize(models.tokenizers[target], prefix, 10 ** 6)
        states = models.states(source, s_ids)
        picks = [states[i][0].to(torch.bfloat16) for i in fast.picks(models.models[source].config.num_hidden_layers)]
        last, n = latest_source(s_off, t_off), native_count(t_off, sink, lead)
        positions = torch.arange(len(t_ids), device=model.device)
        end = torch.arange(len(t_ids), len(t_ids) + len(suffix), device=model.device)

        def native():
            model(input_ids=torch.tensor([t_ids + suffix], device=model.device), logits_to_keep=1)

        def hubbed():
            embeddings = model.model.embed_tokens(torch.tensor(t_ids, device=model.device))
            x = fast(source, target, picks, embeddings, last, tile=4096)
            kept = models.states(target, t_ids[:n]) if n else None
            cache = DynamicCache(config=model.config)
            for layer in range(model.config.num_hidden_layers):
                h = torch.cat((kept[layer][0].to(x.dtype), x[layer][n:])) if n else x[layer]
                cache.update(*kv_from_hidden(model, layer, h, positions, gains[target][layer]), layer)
            model(input_ids=torch.tensor([suffix], device=model.device), past_key_values=cache, cache_position=end,
                  position_ids=end[None], logits_to_keep=1)
        return timed(native), timed(hubbed), timed(lambda: models.states(source, s_ids))

    def example():
        case, _, golds = random.choice(squad)
        cut = case.prompt.rfind('\n\nQuestion: ')
        return case.prompt[:cut].removeprefix('Passage:\n'), case.question, ' | '.join(golds)

    def long_example(words=3500):
        """A SQuAD question whose passage hides among other SQuAD passages, about 4.5k tokens in all."""
        case, _, golds = random.choice(squad)
        cut = case.prompt.rfind('\n\nQuestion: ')
        parts = [case.prompt[:cut].removeprefix('Passage:\n')]
        while sum(len(p.split()) for p in parts) < words:
            parts.append(random.choice(contexts))
        random.shuffle(parts)
        return '\n\n'.join(parts), case.question, ' | '.join(golds)

    presets = {
        'Long passage (about 4.5k tokens, shows the speedup)': long_example,
        'Single facts (works well)': lambda: (BRIDGE, 'How much did the bridge cost?', '412 million kroner'),
        'Stress test: three bidders (known weak spot)': lambda: (
            BIDDERS, 'Summarize what happened to the contract in two sentences.',
            'Okafor Engineering won; its CEO resigned in 2021 and Mertens Group took over'),
    }

    with gr.Blocks(title='Tandem hub') as page:
        gr.Markdown('**Tandem hub.** The receiver reads a passage cache translated from the sender. '
                    'Compare with the receiver reading the passage itself. It does single-fact lookup well; it mixes '
                    'up facts across similar entities, arithmetic and summaries (try the stress test).')
        with gr.Row():
            source = gr.Dropdown(names, value=names[0], label='Sender (encodes the passage)')
            target = gr.Dropdown(names, value=names[1], label='Receiver (answers)')
            lead = gr.Slider(0, 50, value=0, step=5, label='Passage kept native (%)')
            max_new = gr.Slider(8, 128, value=48, step=8, label='Max answer tokens')
        with gr.Row():
            preset = gr.Dropdown(list(presets), value=None, label='Load an example')
            sample = gr.Button('Random SQuAD example')
        passage = gr.Textbox(lines=10, label='Passage')
        question = gr.Textbox(label='Question')
        gold = gr.Textbox(label='Gold answer (examples only)', interactive=False)
        with gr.Row():
            run = gr.Button('Answer', variant='primary')
            raw = gr.Checkbox(False, label='Show raw output (no trimming of run-ons)')
        with gr.Row():
            outputs = [gr.Textbox(label='Native (reads the passage)'), gr.Textbox(label='Hub (translated cache)'),
                       gr.Textbox(label='Question only')]
        stats = gr.Markdown()
        run.click(answer, [source, target, passage, question, lead, max_new, raw], [*outputs, stats])
        sample.click(example, [], [passage, question, gold])
        preset.change(lambda name: presets[name]() if name else (gr.update(),) * 3, [preset], [passage, question, gold])
    page.queue(default_concurrency_limit=1).launch(server_name='127.0.0.1', server_port=args.port)


if __name__ == '__main__':
    main()
