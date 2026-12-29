# Set up Tandem

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) once. On macOS with Homebrew, run `brew install uv`. Check the installation with `uv --version`. CI uses uv 0.14.0.

## Development environment

From the repository root, run `uv sync --locked`. Run it again after pulling dependency changes. uv uses Python 3.14 from `.python-version` and creates `.venv` using the versions in `uv.lock`.

Run project commands with `uv run --locked` from the repository root. No manual activation is required. If you previously used `src/venv`, select `.venv/bin/python` in your editor on macOS or Linux, or `.venv\Scripts\python.exe` on Windows. You can leave the old environment in place.

See the [quick start](README.md#quick-start) for the test and demo commands and [contributor checks](CONTRIBUTING.md#python-checks) for linting, formatting, type checking, and lockfile updates.

## Choose dependencies

| Task | Command |
| --- | --- |
| Run the routing tests with only the standard library | `uv run --locked --no-dev python -m unittest discover -s test -p 'test_routing.py' -v` |
| Start Python with model dependencies | `uv run --locked --no-dev --group models python` |
| Run the [demo](src/demo/README.md) with its tokenizer dependencies | `uv run --locked --no-dev --group demo python -m src.demo` |
| Run the full suite with real model weights on macOS or Linux | `TANDEM_REAL_MODEL_TEST=1 uv run --locked python -m unittest discover -s test -v` |

The default `dev` group includes the model dependencies, Ruff, and mypy. The `demo` group includes the model dependencies, SentencePiece, and protobuf. Linux uses CPU PyTorch wheels. Real-model tests can download weights on the first run.

## Remove the environment

Close processes using the environment and delete the repository's `.venv` directory. This leaves the source files and shared Hugging Face model cache intact.
