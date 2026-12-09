"""Chat interactively or route independent prompts in batch mode."""
import argparse
import math
import statistics
import time

from src.translation_layer.conversation_manager import ConversationManager
from .demo_setup import build_demo_classifier, build_demo_runner


def interactive_prompts():
    print("Enter a prompt, or type /quit to end the session.")
    while True:
        try:
            prompt = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if prompt == "/quit":
            return
        if prompt:
            yield prompt


def format_metrics(metrics):
    """One line of timings for the last turn, or empty if none were recorded."""
    if not metrics:
        return ""
    parts = [f"Path: {metrics['path']}", f"route {metrics['route_ms']:.0f} ms"]
    if metrics["translate_ms"]:
        parts.append(f"translate {metrics['translate_ms']:.0f} ms")
    if metrics["ttft_ms"] is not None:
        parts += [f"TTFT {metrics['ttft_ms']:.0f} ms",
                  f"output {metrics['output_ms']:.0f} ms",
                  f"{metrics['prompt_tokens']} prompt + {metrics['cached_tokens']} cached tokens",
                  f"{metrics['output_tokens']} output tokens",
                  f"{metrics['tokens_per_s']:.1f} tok/s end-to-end"]
        if metrics["decode_tokens_per_s"] is not None:
            parts.append(f"{metrics['decode_tokens_per_s']:.1f} tok/s decode")
    parts.append(f"total {metrics['total_ms']:.0f} ms")
    return " | ".join(parts)


def summarize(runs, elapsed_s):
    """Batch summary: completed requests per second and median/p95 TTFT."""
    ttfts = sorted(m["ttft_ms"] for m in runs if m and m["ttft_ms"] is not None)
    line = f"{len(runs)} requests in {elapsed_s:.2f} s ({len(runs) / elapsed_s:.2f} req/s)"
    if ttfts:
        p95 = ttfts[math.ceil(0.95 * len(ttfts)) - 1]  # nearest rank
        line += f" | median TTFT {statistics.median(ttfts):.0f} ms | p95 TTFT {p95:.0f} ms"
    return line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", nargs="*", help="prompts to run in batch mode")
    args = parser.parse_args()
    if any(not prompt.strip() for prompt in args.prompts):
        parser.error("each prompt must contain text")

    try:
        classifier = build_demo_classifier()

        def show_task(prompt):
            result = classifier(prompt)
            print(f"Task: {result['task']}")
            return result

        runner = build_demo_runner(classifier=show_task)
    except (ImportError, OSError) as error:
        parser.exit(1, f"Could not load demo dependencies or checkpoints: {error}\n")

    if not args.prompts:
        conversation = ConversationManager(runner)
        for prompt in interactive_prompts():
            try:
                answer = conversation.send(prompt, max_new_tokens=128)
            except ValueError as error:
                print(f"Could not complete turn: {error}")
                continue
            print(f"Model: {runner.model_names[conversation.current_model]}\nAnswer: {answer}")
            print(format_metrics(runner.last_metrics))
        return

    runs = []
    started = time.perf_counter()
    for prompt in args.prompts:
        print(f"\nPrompt: {prompt}")
        # A fresh conversation per prompt frames it as a ChatML turn.
        conversation = ConversationManager(runner)
        answer = conversation.send(prompt, max_new_tokens=128)
        print(f"Model: {runner.model_names[conversation.current_model]}\nAnswer: {answer}")
        print(format_metrics(runner.last_metrics))
        runs.append(runner.last_metrics)
    print(f"\n{summarize(runs, time.perf_counter() - started)}")


if __name__ == "__main__":
    main()
