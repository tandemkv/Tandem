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
import random
import time
from pathlib import Path

import gradio as gr
import torch

import hub_eval
from hub import Hub, Pair
from hub_eval import hub_cache, native_cache, run_suffix, tokenize
from hub_kv import load
from mcq import items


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


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, (time.perf_counter() - start) * 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hub', type=Path, required=True)
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--keep', type=int, default=3, help='Models kept on the GPU at once')
    args = parser.parse_args()
    saved = torch.load(args.hub, map_location='cpu', weights_only=False)
    names = list(saved['configs'])
    hub = Hub.load(saved, 'cuda').eval()
    gains = {m: g.cuda() for m, g in saved['gains'].items()}
    sink = saved.get('sink', 0)
    models = Models(args.keep)
    squad = items('squad', 500)

    @torch.no_grad()
    def answer(source, target, passage, question, lead, max_new):
        models.need(source, target)
        hub_eval.MAX_NEW = int(max_new)
        tokenizer, model = models.tokenizers[target], models.models[target]
        prefix = f'Passage:\n{passage.strip()}'
        suffix = tokenizer(f'\n\nQuestion: {question.strip()}\nAnswer:', add_special_tokens=False).input_ids
        decode = lambda ids: tokenizer.decode(ids).strip()  # noqa: E731
        native, native_ms = timed(lambda: native_cache(models, target, prefix))
        (_, sender_ms) = timed(lambda: models.states(source, tokenize(models.tokenizers[source], prefix, 10 ** 6)[0]))
        translated, hub_ms = timed(lambda: hub_cache(models, hub, source, target, prefix, gains=gains, sink=sink,
                                                     lead=lead / 100, tile=4096))
        bos, _ = tokenize(tokenizer, '', 1)
        bare = native_cache(models, target, '') if bos else None
        texts = [decode(run_suffix(model, cache, suffix, True)) for cache in (native, translated, bare)]
        tokens = len(tokenize(tokenizer, prefix, 10 ** 6)[0])
        receiver_ms = max(hub_ms - sender_ms, 1e-3)  # hub_cache also runs the sender; take that part out.
        stats = (f'{tokens} passage tokens in {target}. Receiver prefill: native {native_ms:.0f} ms, '
                 f'hub about {receiver_ms:.0f} ms ({native_ms / receiver_ms:.1f}x). Sender ({source}) prefill: '
                 f'{sender_ms:.0f} ms, which the sender pays anyway. Single runs: the first call after loading is slow. '
                 f'Models on GPU: {", ".join(models.models)}.')
        return *texts, stats

    def example():
        case, _, golds = random.choice(squad)
        cut = case.prompt.rfind('\n\nQuestion: ')
        return case.prompt[:cut].removeprefix('Passage:\n'), case.question, ' | '.join(golds)

    with gr.Blocks(title='Tandem hub') as page:
        gr.Markdown('**Tandem hub.** The receiver reads a passage cache translated from the sender. '
                    'Compare with the receiver reading the passage itself.')
        with gr.Row():
            source = gr.Dropdown(names, value=names[0], label='Sender (encodes the passage)')
            target = gr.Dropdown(names, value=names[1], label='Receiver (answers)')
            lead = gr.Slider(0, 50, value=0, step=5, label='Passage kept native (%)')
            max_new = gr.Slider(8, 128, value=48, step=8, label='Max answer tokens')
        passage = gr.Textbox(lines=10, label='Passage')
        question = gr.Textbox(label='Question')
        gold = gr.Textbox(label='Gold answers (examples only)', interactive=False)
        with gr.Row():
            run = gr.Button('Answer', variant='primary')
            sample = gr.Button('Random SQuAD example')
        with gr.Row():
            outputs = [gr.Textbox(label='Native (reads the passage)'), gr.Textbox(label='Hub (translated cache)'),
                       gr.Textbox(label='Question only')]
        stats = gr.Markdown()
        run.click(answer, [source, target, passage, question, lead, max_new], [*outputs, stats])
        sample.click(example, [], [passage, question, gold])
    page.queue(default_concurrency_limit=1).launch(server_name='127.0.0.1', server_port=args.port)


if __name__ == '__main__':
    main()
