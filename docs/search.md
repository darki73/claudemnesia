# Recall & search

The unit of retrieval is a **turn** (one merged user or assistant message), so every
hit is citable by turn number. Ranking runs in-process, sub-second over thousands of
turns, with **no vector database**. The same `QueryService` backs both the
[CLI](cli.md) `--search`/`--find`/`--across` verbs and the [MCP](mcp.md) recall tools.

## Modes

| Mode | What it does |
|---|---|
| `lexical` | BM25 over tokenized turns. Instant, no model load. Best for exact terms. |
| `semantic` | Embeds each turn, brute-force cosine against the query embedding. Meaning, not words. |
| `hybrid` | Fuses lexical + semantic rankings with Reciprocal Rank Fusion (RRF). The best general default. |
| `auto` | Hybrid **if** a semantic backend is installed, else BM25 silently. The default. |

Force a mode with `--lexical` / `--semantic` / `--hybrid` (CLI) or the `mode` argument /
`CLAUDEMNESIA_MODE` (MCP). RRF combines *ranks*, not raw scores, so BM25 and cosine
magnitudes never need reconciling.

Dump heads are indexed (capped to ~200 chars), so ranked search can find content inside
a collapsed log. For an exact string anywhere — including the **full** body of a
collapsed dump — use `--find` / `find_literal`, which greps the whole dump text and
reports the `dump_index` + offset so you can read exactly there.

## The embedding cache

The semantic half embeds each turn **once** and caches the vectors as a compressed numpy
`.npz` file under your OS cache dir (`$CLAUDEMNESIA_CACHE`, else `%LOCALAPPDATA%` /
`$XDG_CACHE_HOME` / `~/.cache` — never in `~/.claude`). Then it's brute-force cosine,
still no vector DB.

The cache is **staleness-aware**: each turn is keyed by a hash of its text, so appended
or edited turns re-embed *incrementally* and a model change rebuilds automatically.
`--reindex` (CLI) forces a full rebuild.

## Embedders

| Backend | How to select | Notes |
|---|---|---|
| **fastembed** (default) | `--embedder local` | ONNX, **no PyTorch**; loads in ~1–2s. Model `all-MiniLM-L6-v2` (384-dim); override with `$CLAUDEMNESIA_MODEL`. Base dependency. |
| **OpenAI** | `--embedder openai` (`.[semantic-openai]`) | External API; reads `OPENAI_API_KEY` from the environment. |
| **sentence-transformers** | `--embedder torch` (`.[semantic-torch]`) | Torch-based; heavier load. |

Anthropic has no embeddings endpoint, hence the local/external split. fastembed being a
base dependency means the default install already has working hybrid search.

## Across conversations

`recall_across` / `find_across` (MCP) and `--across` / `--find-across` (CLI) widen the
search beyond the current conversation — *"have I solved this before, in another
session?"*. Default scope is the current **project**; `scope="all"` (MCP) / `--scope all`
(CLI) searches every project (heavier — it extracts each transcript). Each hit is cited
by `(session, turn)`, so you can follow up with `get_turn(turn, session=…)`.

**Which to use:** prefer **`find_across`** for an exact identifier, error, or marker.
Ranked recall scores are *corpus-relative* — BM25 gives a short conversation a
systematically lower score, so a tiny session can get buried under a larger one's hits.
`find_across` ranks by raw match count (no idf), so it's immune. Use **`recall_across`**
for a fuzzy, by-meaning memory where you don't have an exact string.
