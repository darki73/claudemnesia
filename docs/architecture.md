# Architecture & internals

## What counts as signal vs. noise

**Kept:** `user` / `assistant` **text**. **Dropped:** `tool_use` / `tool_result`,
file-history snapshots, mode/permission records, attachments, titles.

But "noise" is *per question*. A dropped `tool_use` is noise to the *dialogue* and
signal when you ask *"what did we change?"*. So there's a second **actions projection**
over the same records (`list_files` / `list_actions`): file writes and shell commands,
each linked to the turn that issued it — kept in its own channel, never mixed back into
`recall`.

## Classifying each kept span

Every kept span of text is classified, and renderers treat each kind differently:

- **prose** — natural language, the conversation's vibe. Always inline.
- **snippet** — a small fenced code/json/log block. Inline (your short ``` stays).
- **dump** — a large machine block (log / trace / diff / data / code). **Collapsed**
  non-destructively: the full text is preserved, shown as a placeholder (and reachable
  via `get_dump` / `--dump`).
- **summary** — a compaction summary (`isCompactSummary`). Set aside as a marker, not
  inline.

Dump detection is **size-floor + structural type**, validated against real data: short
pastes are never collapsed, and dialogue prose is never machine-typed, so the vibe is
safe by construction. Tune it in `src/claudemnesia/domain/policy.py`.

On a real 352 MB transcript this yields **352 MB → ~7 MB (98% smaller)** — 4,176
messages, 243 dumps classified, 24 compaction markers found.

## Hexagonal layout (ports & adapters)

```
src/claudemnesia/
  domain/        pure core: models, ExtractionPolicy, classify, segment, extraction,
                 search, navigate (orientation primitives), actions (the actions projection)
  ports/         TranscriptSource · Renderer · OutputSink · ConversationSelector ·
                 Retriever · Embedder · IndexStore
  adapters/
    claude_code/ TranscriptSource over the ~/.claude store
    renderers/   json · markdown · text  (registry, pluggable)
    retrievers/  bm25 (lexical) · semantic · hybrid (RRF) — same Retriever port
    embedders/   fastembed (default) · openai · sentence-transformers
    index_store  numpy .npz embedding cache (staleness-aware)
    sinks/       stdout · file
    cli/         argparse app + interactive selector       ← driving adapter
    mcp/         FastMCP server: recall tools for Claude    ← driving adapter
  application/   ExtractionService · QueryService
  composition.py wires ports to adapters
```

The CLI and the MCP server both call the same `ExtractionService` / `QueryService`;
neither touches parsing or filesystem details. New backends (a different embedder, a
vector store, another transcript source) implement a port without changing callers.

## Using it as a library

```python
from claudemnesia.composition import build_service
from claudemnesia.domain import ConversationRef, ExtractionPolicy

service = build_service()
conv = service.extract(ConversationRef.from_path("transcript.jsonl"), ExtractionPolicy())
for m in conv.messages:
    print(m.role.value, m.text[:80])
```

Core extraction is pure-Python; search and the MCP server add `numpy` + `fastembed`
(and `mcp`), all declared in `pyproject.toml`.

## Tests

```sh
uv run pytest
```

The suite covers the domain core — classification, the prose-never-collapsed gate, turn
merge/re-index, the `navigate` primitives (incl. grep-inside-dumps), the actions
projection, BM25 ranking and its corpus-relativity, and QueryService scoping.
