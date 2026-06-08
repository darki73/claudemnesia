# MCP server — recall for Claude

Expose claudemnesia's recall to Claude *itself* over the Model Context Protocol, so a
running Claude can search and recall its own un-compacted conversation — the
*claude-in-claude* idea. Right after a `/compact`, Claude can recover exactly what the
summary dropped.

## Setup

```sh
uv tool install .
claude mcp add --transport stdio claudemnesia -- claudemnesia-mcp
```

Or via a project-scoped `.mcp.json`:

```json
{
  "mcpServers": {
    "claudemnesia": { "type": "stdio", "command": "claudemnesia-mcp" }
  }
}
```

The `claudemnesia-mcp` binary needs no absolute paths or arguments. `.mcp.json` is
per-machine (and git-ignored) — keep your local one out of version control.

## Tools

Everything defaults to the **current** conversation, so most calls take no arguments.

| Tool | Purpose |
|---|---|
| `recall(query, k=8, …, role="", after=-1, before=-1, since_compact=False)` | top matching turns, cited by turn number; scope by role / turn-range / since-last-compaction |
| `get_turn(turn, context=2, max_chars=4000, offset=0, …)` | a turn + neighbors, windowed (dumps collapsed); meta advertises `has_more`/`next_offset`, page via `offset` |
| `get_dump(turn, idx=0, offset=0, chars=2000, …)` | read a collapsed **dump**'s full text, windowed — the data `get_turn` hides behind a placeholder |
| `recent(n=8, max_chars=2000, …)` | the last *n* turns — the natural **first call after a /compact** |
| `outline(role="user", …)` | each turn as a one-line preview (default: the user asks) — the cheap table-of-contents |
| `since_last_compact(…)` | the turns recorded *after* the last compaction summary — "what changed since amnesia" |
| `find_literal(text, k=10, …)` | exact substring search (instant, no model) that **sees inside collapsed dumps** — reports `dump_index`+`offset` to feed `get_dump` |
| `recall_across(query, k=8, scope="project", …)` | ranked recall across **many** conversations (the project, or `scope="all"`) — "have I worked on this before?", cited by (session, turn) |
| `find_across(text, k=10, scope="project", …)` | exact substring across **many** conversations — the idf-immune marker/identifier finder, cited by (session, turn) |
| `list_files(k=0, …)` | files this conversation **wrote/edited** (counts + first/last turn) — operational memory; `recall` is conversational |
| `list_actions(kind="", k=50, …)` | the chronological **write/edit/command** log, each cited to the turn that issued it |
| `current_conversation()` | which session/project the defaults resolve to, and how it was detected |
| `conversation_info(session="", project="")` | title, dates, counts (incl. compaction markers) |
| `list_projects()` / `list_conversations(project="")` | discovery (recall a *different* conversation) |

## Defaulting to the current conversation

Everything targets the conversation named by `CLAUDE_CODE_SESSION_ID` (which Claude Code
sets in the server's environment), falling back to the most-recently-active transcript
in `CLAUDE_PROJECT_DIR`. So right after a `/compact`, `recall("what did we decide about
X")` runs against the *same* session's full, un-compacted transcript. Pass
`session=`/`project=` to target a *different* conversation.

## The post-`/compact` wake-up flow

1. `current_conversation()` — confirm the pin (session/project, and how it was detected).
2. `recent()` — the immediate tail you just lost.
3. `outline()` — the whole arc of asks, cheaply.
4. `recall()` / `find_literal()` to a citation → `get_turn()` to read the real exchange.

`since_last_compact()` scopes any of this to just what's new since the last summary. See
**[Recall & search](search.md)** for `recall_across` vs `find_across` across sessions.

## Environment variables

| Variable | Effect |
|---|---|
| `CLAUDEMNESIA_MODE` | `auto` (default) / `lexical` / `semantic` / `hybrid` |
| `CLAUDEMNESIA_EMBEDDER` | `local` (default) / `openai` / `torch` |
| `CLAUDEMNESIA_MODEL` | override the embedding model name |
| `CLAUDEMNESIA_LOG` | a file path — **logging is off by default**; set a *unique* path per process to enable it |

The embedding model is built once at startup (in the main thread, to avoid a
worker-thread import deadlock) and reused across calls.
