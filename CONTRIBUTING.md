# Contributing to claudemnesia

Thanks for your interest! Bug reports, ideas, and pull requests are all welcome.

## Getting started

```sh
git clone https://github.com/darki73/claudemnesia
cd claudemnesia
uv sync                     # runtime deps + the dev group (pytest, ruff, pre-commit)
uv run pre-commit install   # auto-run ruff check --fix + ruff format on each commit
```

See [docs/development.md](docs/development.md) for the full development and release flow.

## Before you open a PR

Make sure the same checks CI runs pass locally:

```sh
uv run ruff check           # lint
uv run ruff format --check  # formatting
uv run pytest               # tests
```

- **Branch from `main`** and open the PR against `main`. CI must be green.
- **Add or update tests** for behavior changes — the suite is fast and pure (no model
  or filesystem needed); see `tests/` and `tests/builders.py`.
- **Update [CHANGELOG.md](CHANGELOG.md)** under `## [Unreleased]`.
- Keep the change focused; describe the *why* in the PR.

## Code style & architecture

- Lint/format is **ruff** (config in [`ruff.toml`](ruff.toml)); pre-commit applies it
  automatically. No need to argue formatting — let the tool decide.
- The project is **hexagonal** (ports & adapters). Keep `domain/` pure — no I/O, no
  framework imports; put I/O and framework glue in `adapters/`. See
  [docs/architecture.md](docs/architecture.md).
- Docstrings explain *what* and *why*, not the order things were built.

## Reporting issues

Open an issue with steps to reproduce. **Never paste a real transcript** or its
contents — they contain your private conversation data. A redacted snippet or the
observed vs. expected behavior is plenty.

## License

By contributing, you agree that your contributions are licensed under the
[MIT License](LICENSE).
