# Tandem

Tandem routes prompts between two language models. When a conversation switches models, Tandem can translate the cached conversation prefix for supported model pairs or replay the conversation on the new model.

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these commands from the repository root to set up the development environment and run the tests. The default tests require no model downloads or Hugging Face account.

```sh
uv sync --locked
uv run --locked python -m unittest discover -s test -v
```

To run the interactive demo, follow the [Hugging Face login instructions](src/demo/README.md) first. The demo requires access to the cache mapper checkpoint.

```sh
uv run --locked --no-dev --group demo python -m src.demo
```

## Guides

- [Installation](INSTALL.md) covers Python versions, dependency groups, and switching from `src/venv`.
- [Contributing](CONTRIBUTING.md#python-checks) lists the checks run in CI and explains how to update dependencies.
- [Source overview](src/README.md) links to the routing, model adapter, and cache translation guides.
- [Project documents](docs/) and [references](refs/) cover the design and supporting research.

## Team

Justin Kwinecki, Zayed Umer, William Pol, Manav Patel and Musab Mondal

Project started September 21, 2026.
