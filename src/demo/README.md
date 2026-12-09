# Tandem routing demo

From the repository root, set up the experiment environment and start the interactive session:

```sh
uv venv src/venv
uv pip install --python src/venv/bin/python torch transformers==5.20.1 huggingface-hub safetensors sentencepiece protobuf
src/venv/bin/hf auth login   # needs read access to tandemkv/paired-kv-qwen-smollm
src/venv/bin/python -m src.demo
```

Reuse an existing experiment environment by skipping the environment creation
step. Run once with internet access to cache the classifier, tokenizer files,
both answer models and the cache mapper's checkpoint. With the files cached, set `HF_HUB_OFFLINE=1` to
rehearse offline.

At `You>`, enter a prompt and press Return. The demo prints the task, model,
answer and a metrics line, then waits for another prompt. The metrics line gives
the execution path (native, cache reuse, translated cache or native rerun),
routing and translation time, time to first token (TTFT, measured from request
arrival), output time after the first token, token counts and tokens per
second. Batch mode ends with requests per second and median/p95 TTFT. The first
turn on each model includes warm-up, so run a few untimed prompts before
comparing numbers. Type `/quit` or press Ctrl-D to exit.
Try these prompts in sequence to exercise same-model context reuse:

- Write a one-line Python function that squares a number. Return only the code.
- What about in C++?

For a scripted run with independent prompts, pass each prompt as a quoted
command-line argument. Interactive turns share a conversation. Switching from
SmolLM to Qwen translates the cache; Qwen to SmolLM reruns the conversation
natively until its checkpoint exists (#74).
