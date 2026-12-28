# Tandem routing demo

From the repository root, use [uv](../../CONTRIBUTING.md#python-checks) to run the demo with its locked dependencies. Your Hugging Face account needs read access to `tandemkv/paired-kv-qwen-smollm`.

```sh
uv run --locked --no-dev --group demo hf auth login
uv run --locked --no-dev --group demo python -m src.demo
```

Run once with internet access to cache the classifier, tokenizer files,
both answer models and the cache mapper's checkpoint. With the files cached, set `HF_HUB_OFFLINE=1` to
rehearse offline.

At `You>`, enter a prompt and press Return. The demo prints the task, model,
and answer, then waits for another prompt. Type `/quit` or press Ctrl-D to exit.
Try these prompts in sequence to exercise same-model context reuse:

- Write a one-line Python function that squares a number. Return only the code.
- What about in C++?

For a scripted run with independent prompts, pass each prompt as a quoted
command-line argument. Interactive turns share a conversation. Switching from
SmolLM to Qwen translates the cache; Qwen to SmolLM reruns the conversation
natively until its checkpoint exists (#74).
