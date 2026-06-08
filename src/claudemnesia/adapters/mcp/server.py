"""MCP server — exposes claudemnesia recall over the Model Context Protocol.

A driving adapter: it builds the same ExtractionService / QueryService the CLI uses
and surfaces them as MCP tools, so Claude in another session can search and recall its
own un-compacted conversation.

Design: the tool *logic* lives in plain `do_*` functions (testable without the MCP
SDK installed); the `@mcp.tool()` wrappers are thin bindings. stdio transport
reserves STDOUT for JSON-RPC, so this module writes NOTHING to stdout — all diagnostics
go to a rotating-ish log file (claudemnesia-mcp.log, or $CLAUDEMNESIA_LOG).
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import threading
import time
import warnings
from pathlib import Path

from ...application.query_service import QueryService
from ...composition import build_retriever, build_service, build_source
from ...domain import navigate
from ...domain.actions import files_touched
from ...domain.models import ConversationRef, Message, Role, SegmentKind
from ...domain.policy import ExtractionPolicy

# --- logging: OFF by default. Multiple server processes would clobber one shared file,
# and a stray log line on a std stream can corrupt the JSON-RPC channel. Opt in by setting
# CLAUDEMNESIA_LOG to a file path (use a unique path per process). ---
log = logging.getLogger("claudemnesia")
_LOG_PATH = os.environ.get("CLAUDEMNESIA_LOG")
if _LOG_PATH:
    logging.basicConfig(
        level=logging.INFO,
        handlers=[logging.FileHandler(_LOG_PATH, mode="a", encoding="utf-8")],
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        force=True,
    )
    log.info("=== MCP server start; cwd=%s pid=%s ===", Path.cwd(), os.getpid())
else:
    logging.disable(logging.CRITICAL)  # no logging output anywhere (incl. library logs)
    logging.lastResort = None  # remove the default WARNING->stderr fallback

# Keep ML libraries quiet so nothing leaks onto stdout (the JSON-RPC channel).
for _k, _v in {
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTHONWARNINGS": "ignore",
}.items():
    os.environ.setdefault(_k, _v)

# Belt-and-suspenders: a stray warning printed to a std stream can corrupt the stdio
# JSON-RPC frames and kill the connection. Silence ALL warnings, and route any that
# slip through into the log file instead of stderr/stdout.
warnings.filterwarnings("ignore")
logging.captureWarnings(True)

# Built once at import (cheap); the retriever (which loads an embedding model) is built
# lazily on first recall and reused — a long-running server amortizes it.
_source = build_source()
_service = build_service(_source)
_queries: dict[str, QueryService] = {}  # one QueryService per retrieval mode (cached)
_build_lock = threading.Lock()  # guard concurrent first-build


def _warn(message: str) -> None:
    log.warning(message)


@contextlib.contextmanager
def _silence_streams():
    """Redirect BOTH stdout and stderr to os.devnull during noisy operations (model
    download / load / embed), so no library print or warning can corrupt the stdio
    JSON-RPC stream. Logging uses a FileHandler and the transport holds its own stdout
    buffer, so both keep working."""
    saved_out, saved_err = sys.stdout, sys.stderr
    with Path(os.devnull).open("w", encoding="utf-8") as devnull:
        sys.stdout = sys.stderr = devnull
        try:
            yield
        finally:
            sys.stdout, sys.stderr = saved_out, saved_err


def _query_service(mode: str = "") -> QueryService:
    # Auto by default (hybrid when a semantic backend is available, else BM25). Retrievers are cached so the embedding model loads at most once;
    # the load is silenced so its output can't hit stdout.
    mode = mode or os.environ.get("CLAUDEMNESIA_MODE", "auto")
    if mode not in _queries:
        with _build_lock:
            if mode not in _queries:
                embedder = os.environ.get("CLAUDEMNESIA_EMBEDDER", "local")
                log.info("building retriever: mode=%s embedder=%s", mode, embedder)
                t = time.perf_counter()
                with _silence_streams():
                    _queries[mode] = QueryService(_service, build_retriever(mode=mode, embedder=embedder, warn=_warn))
                log.info("retriever built in %.1fs", time.perf_counter() - t)
    return _queries[mode]


def _norm(p: str) -> str:
    return os.path.normcase(os.path.normpath(str(p)))


def _env_session() -> str:
    # Claude Code sets CLAUDE_CODE_SESSION_ID for spawned MCP servers.
    return os.environ.get("CLAUDE_CODE_SESSION_ID") or os.environ.get("CLAUDE_SESSION_ID", "")


def _env_project() -> str:
    return os.environ.get("CLAUDE_PROJECT_DIR", "")


def _resolve_project(project: str = ""):
    project = project or _env_project()
    projects = _source.list_projects()
    if project:
        hit = next((p for p in projects if project in (p.id, p.label) or _norm(project) == _norm(p.label)), None)
        return hit or _source.find_project_for_cwd(project)
    return _source.find_project_for_cwd(Path.cwd()) or (projects[0] if projects else None)


def _resolve_ref(session: str = "", project: str = "") -> ConversationRef:
    """Resolve a conversation. With no args this is THIS conversation: the session
    Claude Code names in CLAUDE_CODE_SESSION_ID, else the most recent in the project."""
    sid = session or _env_session()
    if sid:
        ref = _source.find_by_session(sid, project or _env_project() or None)
        if ref:
            return ref
        if session:  # caller asked for a specific one that's missing
            raise ValueError(f"conversation session '{session}' not found")
        # env session not on disk yet -> fall through to the project heuristic

    proj = _resolve_project(project)
    if proj is None:
        raise ValueError("no project found (pass project= or session=)")
    convs = _source.list_conversations(proj)
    if not convs:
        raise ValueError(f"no conversations in project {proj.label}")
    return convs[0]  # most recent = the active session


def _turn_text(message: Message) -> str:
    """Full text of a turn, dumps collapsed to a placeholder (keeps responses small)."""
    parts = []
    for s in message.segments:
        if s.kind is SegmentKind.THINKING:
            continue
        parts.append(f"[{s.subtype} dump · {s.char_len:,} chars]" if s.is_dump else s.text)
    return "\n\n".join(parts)


def _preview(message: Message, width: int = 200) -> str:
    """A one-line gloss of a turn for outlines/orientation (dumps collapsed, whitespace
    flattened, capped) — enough to recognize it, cheap enough to list many."""
    text = " ".join(_turn_text(message).split())
    return text[:width] + ("…" if len(text) > width else "")


def _shorten(text: str, width: int = 120) -> str:
    """First line of a value, whitespace-flattened and capped — for listing commands."""
    flat = " ".join(text.split())
    return flat[:width] + ("…" if len(flat) > width else "")


def _window(text: str, offset: int = 0, limit: int = 0) -> tuple[str, dict]:
    """Slice text[offset : offset+limit] (limit<=0 => to end) and describe the slice, so
    every text tool chunks identically and advertises what's left in its own response meta
    (has_more / next_offset) — the consumer's context budget is the scarce resource."""
    total = len(text)
    offset = max(0, min(offset, total))
    end = total if limit <= 0 else min(total, offset + limit)
    chunk = text[offset:end]
    return chunk, {
        "chars": total,
        "offset": offset,
        "returned_chars": len(chunk),
        "has_more": end < total,
        "next_offset": end if end < total else None,
    }


# --------------------------------------------------------------------------- #
# Tool logic (plain functions — no MCP SDK needed; unit-testable)
# --------------------------------------------------------------------------- #


def do_list_projects() -> list[dict]:
    return [{"id": p.id, "path": p.label, "conversations": p.conversation_count} for p in _source.list_projects()]


def do_list_conversations(project: str = "") -> list[dict]:
    proj = _resolve_project(project)
    if proj is None:
        return []
    return [
        {
            "session": c.session_id,
            "title": c.title,
            "last_prompt": c.last_prompt,
            "last_ts": c.last_ts,
            "messages": c.msg_count,
            "bytes": c.size_bytes,
        }
        for c in _source.list_conversations(proj)
    ]


def do_recall(
    query: str,
    k: int = 8,
    session: str = "",
    project: str = "",
    mode: str = "",
    role: str = "",
    after: int = -1,
    before: int = -1,
    since_compact: bool = False,
) -> list[dict]:
    ref = _resolve_ref(session, project)
    eff = mode or os.environ.get("CLAUDEMNESIA_MODE", "auto")
    selected = None if role in ("", "all") else Role(role)
    log.info(
        "recall: mode=%s session=%s k=%d role=%s since_compact=%s q=%r",
        eff,
        ref.session_id,
        k,
        role or "all",
        since_compact,
        query,
    )
    t0 = time.perf_counter()
    with _silence_streams():
        service = _query_service(mode)
        log.info("recall: retriever ready (%.1fs); searching...", time.perf_counter() - t0)
        hits = service.search(
            ref,
            query,
            k=k,
            policy=ExtractionPolicy(),
            role=selected,
            after=after,
            before=before,
            since_compact=since_compact,
        )
    log.info("recall: done %d hits in %.1fs", len(hits), time.perf_counter() - t0)
    return [
        {
            "turn": h.message.index,
            "role": h.message.role.value,
            "timestamp": h.message.timestamp,
            "score": h.score,
            "snippet": h.snippet,
        }
        for h in hits
    ]


def do_get_turn(
    turn: int, context: int = 2, max_chars: int = 4000, offset: int = 0, session: str = "", project: str = ""
) -> list[dict]:
    ref = _resolve_ref(session, project)
    conversation = _service.extract(ref, ExtractionPolicy())
    n = len(conversation.messages)
    if not 0 <= turn < n:
        raise ValueError(f"turn {turn} out of range (0..{n - 1})")
    # offset > 0 == paging the target turn: return just it, windowed. Else target+neighbors.
    lo, hi = (turn, turn + 1) if offset > 0 else (max(0, turn - context), min(n, turn + context + 1))
    out = []
    for m in conversation.messages[lo:hi]:
        chunk, meta = _window(_turn_text(m), offset if m.index == turn else 0, max_chars)
        out.append({"turn": m.index, "role": m.role.value, "timestamp": m.timestamp, "text": chunk, **meta})
    return out


def do_get_dump(
    turn: int, idx: int = 0, offset: int = 0, chars: int = 2000, session: str = "", project: str = ""
) -> dict:
    ref = _resolve_ref(session, project)
    conversation = _service.extract(ref, ExtractionPolicy())
    n = len(conversation.messages)
    if not 0 <= turn < n:
        raise ValueError(f"turn {turn} out of range (0..{n - 1})")
    dumps = navigate.dump_segments(conversation.messages[turn])
    if not dumps:
        return {
            "turn": turn,
            "dumps_in_turn": 0,
            "note": f"turn {turn} has no collapsed dumps — get_turn() already shows it in full.",
        }
    if not 0 <= idx < len(dumps):
        raise ValueError(f"dump index {idx} out of range (turn {turn} has {len(dumps)} dump(s): 0..{len(dumps) - 1})")
    seg = dumps[idx]
    chunk, meta = _window(seg.text, offset, chars)
    return {"turn": turn, "dump_index": idx, "dumps_in_turn": len(dumps), "subtype": seg.subtype, "text": chunk, **meta}


def do_conversation_info(session: str = "", project: str = "") -> dict:
    ref = _resolve_ref(session, project)
    conversation = _service.extract(ref, ExtractionPolicy())
    return {
        "session": conversation.session_id,
        "title": conversation.title,
        "cwd": conversation.cwd,
        "first_ts": conversation.first_ts,
        "last_ts": conversation.last_ts,
        **conversation.counts(),
    }


def do_current_conversation() -> dict:
    """Which conversation 'no args' resolves to, and how it was detected."""
    ref = _resolve_ref()
    via = "CLAUDE_CODE_SESSION_ID" if _env_session() and ref.session_id == _env_session() else "most-recent-in-project"
    return {
        "session": ref.session_id,
        "project": ref.cwd or _env_project() or None,
        "title": ref.title,
        "last_ts": ref.last_ts,
        "messages": ref.msg_count,
        "detected_via": via,
    }


def do_recent(n: int = 8, max_chars: int = 2000, session: str = "", project: str = "") -> list[dict]:
    ref = _resolve_ref(session, project)
    conversation = _service.extract(ref, ExtractionPolicy())
    out = []
    for m in navigate.recent(conversation, n):
        chunk, meta = _window(_turn_text(m), 0, max_chars)
        out.append({"turn": m.index, "role": m.role.value, "timestamp": m.timestamp, "text": chunk, **meta})
    return out


def do_outline(role: str = "user", session: str = "", project: str = "") -> list[dict]:
    ref = _resolve_ref(session, project)
    conversation = _service.extract(ref, ExtractionPolicy())
    selected = None if role in ("", "all") else Role(role)
    return [
        {"turn": m.index, "role": m.role.value, "timestamp": m.timestamp, "preview": _preview(m)}
        for m in navigate.outline(conversation, role=selected)
    ]


def do_since_last_compact(session: str = "", project: str = "") -> dict:
    ref = _resolve_ref(session, project)
    conversation = _service.extract(ref, ExtractionPolicy())
    marker, turns = navigate.since_last_compact(conversation)
    if marker is None:
        return {
            "compactions": 0,
            "boundary_ts": None,
            "turns": [],
            "note": "No compaction summary recorded — this conversation is fully "
            "un-compacted. Use outline() for the whole arc or recent() for the tail.",
        }
    return {
        "compactions": len(conversation.markers),
        "boundary_ts": marker.timestamp,
        "turns": [
            {"turn": m.index, "role": m.role.value, "timestamp": m.timestamp, "preview": _preview(m)} for m in turns
        ],
    }


def do_find_literal(text: str, k: int = 10, session: str = "", project: str = "") -> list[dict]:
    ref = _resolve_ref(session, project)
    conversation = _service.extract(ref, ExtractionPolicy())
    return [
        {
            "turn": h.message.index,
            "role": h.message.role.value,
            "timestamp": h.message.timestamp,
            "matches": h.count,
            "in_dump": h.dump_index is not None,
            "dump_index": h.dump_index,
            "offset": h.offset,
            "snippet": h.snippet,
        }
        for h in navigate.grep(conversation, text, k=k)
    ]


def do_recall_across(query: str, k: int = 8, scope: str = "project", project: str = "", mode: str = "") -> list[dict]:
    eff = mode or os.environ.get("CLAUDEMNESIA_MODE", "auto")
    refs = _across_refs(scope, project)
    log.info("recall_across: scope=%s convs=%d mode=%s k=%d q=%r", scope, len(refs), eff, k, query)
    t0 = time.perf_counter()
    with _silence_streams():
        service = _query_service(mode)
        results = service.search_across(refs, query, k=k, policy=ExtractionPolicy())
    log.info("recall_across: %d hits across %d convs in %.1fs", len(results), len(refs), time.perf_counter() - t0)
    return [
        {
            "session": ref.session_id,
            "title": ref.title,
            "turn": h.message.index,
            "role": h.message.role.value,
            "score": h.score,
            "snippet": h.snippet,
            "last_ts": ref.last_ts,
        }
        for ref, h in results
    ]


def _across_refs(scope: str, project: str) -> list[ConversationRef]:
    if scope == "all":
        return [c for p in _source.list_projects() for c in _source.list_conversations(p)]
    proj = _resolve_project(project)
    return _source.list_conversations(proj) if proj else []


def do_find_across(text: str, k: int = 10, scope: str = "project", project: str = "") -> list[dict]:
    refs = _across_refs(scope, project)
    log.info("find_across: scope=%s convs=%d k=%d q=%r", scope, len(refs), k, text)
    hits: list[tuple[ConversationRef, object]] = []
    for ref in refs:
        try:
            conversation = _service.extract(ref, ExtractionPolicy())
        except Exception:
            continue
        hits.extend((ref, h) for h in navigate.grep(conversation, text, k=k))
    hits.sort(key=lambda rh: rh[1].count, reverse=True)
    return [
        {
            "session": ref.session_id,
            "title": ref.title,
            "turn": h.message.index,
            "role": h.message.role.value,
            "matches": h.count,
            "in_dump": h.dump_index is not None,
            "dump_index": h.dump_index,
            "offset": h.offset,
            "snippet": h.snippet,
        }
        for ref, h in hits[:k]
    ]


def do_list_files(k: int = 0, session: str = "", project: str = "") -> list[dict]:
    ref = _resolve_ref(session, project)
    files = files_touched(_service.actions(ref))
    rows = [
        {
            "path": f.path,
            "edits": f.edits,
            "writes": f.writes,
            "total": f.total,
            "first_turn": f.first_turn,
            "last_turn": f.last_turn,
            "last_ts": f.last_ts,
        }
        for f in files
    ]
    return rows[:k] if k > 0 else rows


def do_list_actions(kind: str = "", k: int = 50, session: str = "", project: str = "") -> list[dict]:
    ref = _resolve_ref(session, project)
    acts = _service.actions(ref)
    if kind:
        acts = [a for a in acts if a.kind == kind]
    rows = [
        {"turn": a.turn, "kind": a.kind, "tool": a.tool, "target": _shorten(a.target), "timestamp": a.timestamp}
        for a in acts
    ]
    return rows[-k:] if k > 0 else rows  # most recent k, in order


# --------------------------------------------------------------------------- #
# MCP bindings (thin; only when the SDK is installed)
# --------------------------------------------------------------------------- #

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:  # optional dependency
    FastMCP = None


if FastMCP is not None:
    mcp = FastMCP("claudemnesia")

    @mcp.tool()
    def list_projects() -> list[dict]:
        """List Claude Code projects that have transcripts, most-recently-active first."""
        return do_list_projects()

    @mcp.tool()
    def list_conversations(project: str = "") -> list[dict]:
        """List a project's conversations (newest first). `project` is a cwd/path/slug;
        defaults to the current working directory's project."""
        return do_list_conversations(project)

    @mcp.tool()
    def recall(
        query: str,
        k: int = 8,
        session: str = "",
        project: str = "",
        mode: str = "",
        role: str = "",
        after: int = -1,
        before: int = -1,
        since_compact: bool = False,
    ) -> list[dict]:
        """Search THIS conversation's turns for `query`; return the most relevant ones,
        cited by turn number. Defaults to the current conversation (the one you're in)
        — ideal for recovering detail lost to a /compact. Follow up with get_turn() to
        read the exchange around a hit. Pass session=/project= to recall a DIFFERENT
        conversation.

        Args:
            query: what to recall (natural language or keywords).
            k: number of hits to return (default 8).
            session: a specific conversation id, to recall a different conversation.
            project: a cwd/path/slug, to recall from a different project.
            mode: '' = server default ('auto': hybrid when a semantic backend is
                  installed, else BM25). 'lexical' = instant BM25. 'semantic'/'hybrid'
                  force embeddings (the first such call loads the model once).
            role: scope to 'user' or 'assistant' turns only ('' = both).
            after / before: scope to turns with index > after / < before (-1 = no bound).
            since_compact: scope to turns recorded after the last compaction summary —
                  i.e. 'search only what's new since I was compacted'.
        """
        return do_recall(query, k, session, project, mode, role, after, before, since_compact)

    @mcp.tool()
    def get_turn(
        turn: int, context: int = 2, max_chars: int = 4000, offset: int = 0, session: str = "", project: str = ""
    ) -> list[dict]:
        """Read turn number `turn` plus `context` turns on each side (dumps collapsed to
        placeholders). Use after recall() to expand a hit into its surrounding exchange.

        Each returned turn is windowed and carries its own meta — `chars` (full length),
        `returned_chars`, `has_more`, `next_offset` — so long turns never silently blow
        your context budget; page the rest with `offset`.

        Args:
            turn: the turn number from a recall() hit.
            context: turns of context on each side (default 2). Ignored when offset > 0.
            max_chars: per-turn cap (default 4000; 0 = whole turn).
            offset: char offset to start the TARGET turn at — page a long turn by passing
                  the previous response's `next_offset`. offset>0 returns just that turn.
            session: conversation id; default = current conversation.
            project: a cwd/path/slug; default = current working directory's project.
        """
        return do_get_turn(turn, context, max_chars, offset, session, project)

    @mcp.tool()
    def get_dump(
        turn: int, idx: int = 0, offset: int = 0, chars: int = 2000, session: str = "", project: str = ""
    ) -> dict:
        """Read the full text of a collapsed DUMP that get_turn() hides behind a
        `[log dump · N chars]` placeholder — the non-destructively-preserved data made
        reachable, windowed so it can't blow your context budget. Pair with find_literal(),
        which reports the `dump_index` and `offset` of a match inside a dump.

        Returns the slice plus meta (`chars`, `returned_chars`, `has_more`, `next_offset`);
        page a big dump by passing the previous `next_offset`.

        Args:
            turn: the turn number holding the dump.
            idx: which dump within the turn (0-based; `dumps_in_turn` reports how many).
            offset: char offset to start at (default 0).
            chars: how many chars to return (default 2000).
            session: conversation id; default = current conversation.
            project: a cwd/path/slug; default = current working directory's project.
        """
        return do_get_dump(turn, idx, offset, chars, session, project)

    @mcp.tool()
    def conversation_info(session: str = "", project: str = "") -> dict:
        """Title, working dir, date range, and counts (incl. compaction markers) for a
        conversation. Defaults to the current conversation."""
        return do_conversation_info(session, project)

    @mcp.tool()
    def current_conversation() -> dict:
        """Identify THIS conversation — the session id, project, and title that recall()
        and get_turn() target by default — and how it was detected. Call this to confirm
        you're recalling from the right (current) conversation, e.g. after a /compact."""
        return do_current_conversation()

    @mcp.tool()
    def recent(n: int = 8, max_chars: int = 2000, session: str = "", project: str = "") -> list[dict]:
        """The last `n` turns of THIS conversation, in order (dumps collapsed). The natural
        FIRST call right after a /compact — 'what were we just doing' — when you have no
        turn number to seed get_turn() and no query to seed recall() yet.

        Each turn is capped at `max_chars` and carries meta (`chars`, `has_more`,
        `next_offset`); read a truncated turn in full with get_turn(turn, max_chars=0).

        Args:
            n: how many trailing turns to return (default 8).
            max_chars: per-turn cap for this skim (default 2000; 0 = whole turns).
            session: conversation id; default = current conversation.
            project: a cwd/path/slug; default = current working directory's project.
        """
        return do_recent(n, max_chars, session, project)

    @mcp.tool()
    def outline(role: str = "user", session: str = "", project: str = "") -> list[dict]:
        """The conversation's spine: each turn as a one-line preview, cited by turn number.
        Defaults to the USER turns — the asks/decisions — which is the cheapest faithful
        table-of-contents for reconstructing the whole arc after a /compact. Then drill in
        with get_turn(). Pass role='assistant' or role='all'.

        Args:
            role: 'user' (default), 'assistant', or 'all'.
            session: conversation id; default = current conversation.
            project: a cwd/path/slug; default = current working directory's project.
        """
        return do_outline(role, session, project)

    @mcp.tool()
    def since_last_compact(session: str = "", project: str = "") -> dict:
        """The turns recorded AFTER the most recent compaction summary — everything since
        the last 'amnesia event' — as one-line previews. Answers 'what changed since I was
        compacted'. If the conversation has no compaction summary, says so.

        Args:
            session: conversation id; default = current conversation.
            project: a cwd/path/slug; default = current working directory's project.
        """
        return do_since_last_compact(session, project)

    @mcp.tool()
    def find_literal(text: str, k: int = 10, session: str = "", project: str = "") -> list[dict]:
        """Exact, case-insensitive SUBSTRING search over THIS conversation's turns —
        instant, no model. Use for identifiers, error strings, or exact phrases where
        ranked recall() is the wrong instrument (e.g. find where `_scan_meta` was written).

        Crucially it SEES INSIDE collapsed dumps: recall() only indexes a dump's 200-char
        head, but this scans the full dump text. When a match is in a dump the hit reports
        `in_dump: true`, the `dump_index`, and the `offset` — feed those straight into
        get_dump(turn, dump_index, offset) to read exactly there. Ranked by match count.

        Args:
            text: the exact substring to find.
            k: max hits to return (default 10).
            session: conversation id; default = current conversation.
            project: a cwd/path/slug; default = current working directory's project.
        """
        return do_find_literal(text, k, session, project)

    @mcp.tool()
    def recall_across(query: str, k: int = 8, scope: str = "project", project: str = "", mode: str = "") -> list[dict]:
        """Search across MANY conversations, not just the current one — 'have I worked on,
        decided, or hit this before, in another session?'. Returns the global top turns,
        each cited by (session, title, turn) so you can follow up with
        get_turn(turn, session=…) to read the real exchange in that other conversation.

        Args:
            query: what to recall across your history.
            k: number of hits to return (default 8).
            scope: 'project' (default) = every conversation in the current project;
                   'all' = every project's conversations (heavy — extracts each transcript).
            project: a cwd/path/slug to scope to a different project (with scope='project').
            mode: '' = server default. 'lexical' is instant (no per-conversation model load)
                  and ideal for exact text; 'semantic'/'hybrid' compare meaning across
                  sessions. Cross-conversation scores are approximate — read and judge.
        """
        return do_recall_across(query, k, scope, project, mode)

    @mcp.tool()
    def find_across(text: str, k: int = 10, scope: str = "project", project: str = "") -> list[dict]:
        """Exact substring search across MANY conversations — the cross-session twin of
        find_literal, and the right tool for finding an identifier, error, or marker in
        *some other session* ('which conversation did I see that token in?'). Instant, no
        model, and — unlike recall_across — immune to BM25's corpus-relative scoring (which
        gives a short session a lower score and buries it), since it ranks by raw match
        count. Sees inside dumps too.

        Each hit is cited by (session, title, turn); follow with get_turn(turn, session=…).

        Args:
            text: the exact substring to find.
            k: max hits to return (default 10).
            scope: 'project' (default) = the current project's conversations;
                   'all' = every project's conversations (heavy — extracts each transcript).
            project: a cwd/path/slug to scope to a different project.
        """
        return do_find_across(text, k, scope, project)

    @mcp.tool()
    def list_files(k: int = 0, session: str = "", project: str = "") -> list[dict]:
        """Files this conversation WROTE or EDITED — the operational memory recall() can't
        give you (it's in the tool_use records the dialogue projection drops). Per file:
        edit/write counts and the first/last turn that touched it, most-touched first. Use
        get_turn(last_turn) to see *why* a file changed. A different question than recall:
        'what did we say' vs 'what did we change'.

        Args:
            k: cap to the top-k files (0 = all).
            session: conversation id; default = current conversation.
            project: a cwd/path/slug; default = current working directory's project.
        """
        return do_list_files(k, session, project)

    @mcp.tool()
    def list_actions(kind: str = "", k: int = 50, session: str = "", project: str = "") -> list[dict]:
        """The chronological action log — file writes/edits and shell commands — each cited
        to the turn that issued it, so you can get_turn() the reasoning behind any action.

        Args:
            kind: filter to 'write', 'edit', or 'command' ('' = all).
            k: return the most recent k actions, in order (0 = all).
            session: conversation id; default = current conversation.
            project: a cwd/path/slug; default = current working directory's project.
        """
        return do_list_actions(kind, k, session, project)

    def main() -> None:
        # Build the default retriever HERE — in the main thread, BEFORE mcp.run() starts
        # the asyncio event loop. Importing onnxruntime-backed libs (fastembed) inside
        # FastMCP's worker thread *while the event loop runs* deadlocks on Windows (it only
        # unblocks on an interrupt). Doing it up front sidesteps that entirely: the import
        # lands in sys.modules so later builds in any thread are instant, and the model is
        # pre-warmed so the first recall is fast. With fastembed this is ~0.6s, so it does
        # not meaningfully delay the handshake (unlike torch, which would).
        t = time.perf_counter()
        log.info("pre-building default retriever in main thread...")
        try:
            with _silence_streams():
                _query_service()
            log.info("default retriever ready in %.1fs", time.perf_counter() - t)
        except Exception as exc:
            log.warning("retriever pre-build skipped (%s); will retry lazily", exc)
        log.info("claudemnesia MCP server ready (stdio)")
        mcp.run()

else:

    def main() -> None:
        print(
            "MCP SDK not installed. Install it with: uv pip install mcp  (it is a base dependency of claudemnesia).",
            file=sys.stderr,
        )
        raise SystemExit(2)


if __name__ == "__main__":
    main()
