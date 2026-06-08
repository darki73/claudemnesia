# Development & releasing

## Setup

```sh
uv sync                 # install runtime deps + the dev group (pytest, ruff, pre-commit)
uv run pre-commit install   # optional: run ruff check --fix + ruff format on every commit
```

## Tests, lint, format

```sh
uv run pytest                 # the suite (~50 tests, no model/filesystem; runs in <1s)
uv run ruff check             # lint
uv run ruff format            # format (uv run ruff format --check to verify only)
```

CI (`.github/workflows/tests.yml`) runs `ruff check`, `ruff format --check`, and
`pytest` on every push to `main` and every PR, across Linux / Windows / macOS on
Python 3.13. Ruff is configured in [`ruff.toml`](../ruff.toml); pre-commit hooks in
[`.pre-commit-config.yaml`](../.pre-commit-config.yaml).

## Releasing to PyPI

Publishing uses **PyPI trusted publishing (OIDC)** — no API token is stored. The
[`release.yml`](../.github/workflows/release.yml) workflow builds an sdist + universal
wheel with `uv build` and, on a `v*` tag, publishes them.

**One-time setup:**

1. On PyPI, add a *trusted publisher* (or create a *pending* publisher) for the project:
   - Owner: `darki73` · Repository: `claudemnesia`
   - Workflow: `release.yml` · Environment: `pypi`
2. In the GitHub repo, create an environment named `pypi` (Settings → Environments).

**Each release:**

1. Bump `version` in `pyproject.toml`.
2. Commit, then tag and push:
   ```sh
   git tag v0.2.0
   git push origin v0.2.0
   ```
3. The `Release` workflow builds and publishes to PyPI. (`workflow_dispatch` builds the
   artifacts without publishing — useful for a dry run.)

Dependabot ([`.github/dependabot.yml`](../.github/dependabot.yml)) opens weekly PRs for
Python and GitHub Actions updates.
