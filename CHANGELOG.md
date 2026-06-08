# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-06-08

Initial public release.

### Added

- **Extraction** — recover the real user↔Claude exchange from Claude Code `.jsonl`
  transcripts: drop tool noise, set compaction summaries aside as markers, and collapse
  large machine "dumps" non-destructively (~98% smaller on real data).
- **Recall / search** — per-turn ranking with BM25, semantic (fastembed, no torch), and
  hybrid (Reciprocal Rank Fusion) modes; a staleness-aware embedding cache (numpy, no
  vector DB); cross-conversation recall (`recall_across` / `find_across`).
- **MCP server** — recall tools that let a running Claude search and recall its own
  un-compacted conversation, defaulting to the current session via
  `CLAUDE_CODE_SESSION_ID`.
- **CLI** — extract plus navigate/inspect verbs: `--recent`, `--outline`,
  `--since-compact`, `--find`, `--turn`, `--dump`, `--files`, `--actions`, `--across`,
  `--find-across`.
- **Actions projection** — `list_files` / `list_actions`: what a session *changed* (file
  writes, shell commands), each cited to the turn that issued it.
- Test suite, ruff lint/format + pre-commit, and GitHub Actions CI + PyPI release
  (trusted publishing).

[Unreleased]: https://github.com/darki73/claudemnesia/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/darki73/claudemnesia/releases/tag/v0.2.0
