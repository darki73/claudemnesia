# CLI

`claudemnesia` is a terminal front-end over the same core the [MCP server](mcp.md) uses.
You pick **one** action verb (the default is `extract`); everything operates on a
conversation resolved from the current project, a `--latest` shortcut, or an explicit
path.

```sh
claudemnesia --help
```

Stats and progress go to **stderr**, so stdout stays clean for piping.

## Choosing a conversation

Transcripts live under `~/.claude/projects/<slug>/<session>.jsonl` (`$CLAUDE_CONFIG_DIR`
is honored). With no path, claudemnesia maps your **current directory** to its project
automatically — matching the recorded `cwd`, walking up parents — and then either
auto-picks the only conversation or lets you choose.

```sh
claudemnesia                      # auto-detect project, pick a conversation interactively
claudemnesia --latest             # the most recent conversation, no prompt
claudemnesia --pick               # always show the project picker
claudemnesia --cwd /some/dir      # map a different directory to a project
claudemnesia path/to/transcript.jsonl   # operate on a specific file
```

| Flag | Effect |
|---|---|
| `--latest` | auto-select the most recent conversation (no prompt) |
| `-p, --pick` | always show the project picker |
| `--cwd PATH` | directory to map to a project (default: current dir) |
| `--projects-dir PATH` | override the projects dir (`$CLAUDE_CONFIG_DIR/projects` or `~/.claude/projects`) |

## Extract (default action)

Extract the real user↔Claude exchange — dropping tool noise, setting compaction
summaries aside, and collapsing pasted log/code dumps (see
[Architecture](architecture.md) for what's kept vs. dropped).

```sh
# A specific transcript, as Markdown, to a file:
claudemnesia path/to/transcript.jsonl -f md -o out.md

# The latest conversation as JSON to stdout:
claudemnesia --latest -f json
```

| Flag | Effect |
|---|---|
| `-f, --format json\|md\|txt` | output format (default: `json`) |
| `-o, --output PATH` | write here (default: stdout for a direct path; auto-named file interactively) |
| `--collapse-dumps` | replace large dumps with a placeholder in JSON too (md/txt already do) |
| `--compact` | single-line JSON instead of indented |
| `--include-thinking` | keep Claude's internal `thinking` blocks |
| `--include-sidechains` | keep subagent (sidechain) conversations |
| `--include-summaries` | keep compaction summaries inline (default: set aside as markers) |

## Recall (search)

`--search QUERY` ranks the conversation's **turns** (not the whole blob) and prints the
top hits with role, turn number, timestamp, score, and a query-centered snippet:

```
3 hits for "rust vs python"  —  Extract user and Claude messages…
1. [Claude · turn #37 · score 7.06] 2026-06-07T19:39:20Z
   …## 1. Language: Python, not Rust. Honest engineering call: stay in Python…
```

```sh
claudemnesia --latest -s "how did we decide to detect logs"   # hybrid (auto)
claudemnesia --latest -s "the auth bug" --embedder openai     # hybrid via OpenAI
claudemnesia --latest -s "exact phrase here" --lexical        # BM25 only, instant
```

Search is **hybrid by default** and sub-second over thousands of turns, with no vector
DB. See **[Recall & search](search.md)** for modes, embedders, the embedding cache, and
cross-conversation recall.

| Flag | Effect |
|---|---|
| `-s, --search QUERY` | recall: rank turns against QUERY, print cited hits |
| `-k, --top N` | number of hits to show for search/find/across (default: 10) |
| `--lexical` / `--semantic` / `--hybrid` | force a search mode (default: auto — hybrid if a semantic backend is installed, else BM25) |
| `--embedder local\|openai\|torch` | semantic embedding backend (default: local; openai/torch need extras) |
| `--reindex` | rebuild the embedding cache from scratch |

## Navigate & inspect

The CLI mirrors the MCP recall surface — so a terminal session can orient itself the
same way Claude does after a `/compact`. Pick one verb:

| Verb | Effect |
|---|---|
| `--recent [N]` | the last *N* turns (default 8), full text — the post-`/compact` tail |
| `--outline` | one-line preview of each turn (`--role user\|assistant\|all`, default user) |
| `--since-compact` | turns recorded after the last compaction summary |
| `--find TEXT` | exact substring (instant, sees inside collapsed dumps; reports `dump#i@offset`) |
| `--turn N` | read turn N + `--context` neighbors (full text, dumps collapsed) |
| `--dump TURN` | full text of a collapsed dump (`--dump-index i` to pick which) |
| `--files` | files this conversation wrote/edited (counts + first/last turn) |
| `--actions` | the write/edit/command log, turn-cited (`--kind write\|edit\|command`) |
| `--across QUERY` | ranked recall across the project's conversations (`--scope all` for every project) |
| `--find-across TEXT` | exact substring across the project's conversations |

```sh
claudemnesia --latest --recent 8                 # the last 8 turns (post-/compact tail)
claudemnesia --latest --outline                  # one-line preview of each user turn
claudemnesia --latest --since-compact            # turns since the last compaction
claudemnesia --latest --find "_scan_meta"        # exact substring (sees inside dumps)
claudemnesia --latest --turn 75 --context 1      # read a turn + neighbors
claudemnesia --latest --dump 33                  # full text of a collapsed dump
claudemnesia --latest --files                    # files this conversation wrote/edited
claudemnesia --latest --actions --kind command   # the command log, each cited to its turn
claudemnesia --across "the deadlock fix"         # recall across the whole project
claudemnesia --find-across "TODO_MARKER"         # exact search across the project
```

The `--across` / `--find-across` verbs operate over the **project**, not a single
conversation, so they ignore `--latest`/a path; use `--cwd` / `--scope all` to widen.
