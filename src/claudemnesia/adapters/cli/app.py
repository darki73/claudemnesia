"""CLI entry point: parse args, compose the object graph, run the use-case.

A driving adapter over the same domain core the MCP server uses — extraction, the
`navigate` primitives (recent/outline/since-compact/grep/dumps), the actions projection,
and QueryService (recall, cross-conversation). Each `--verb` dispatches to a small runner.
"""

from __future__ import annotations

import argparse
import contextlib
import re
import sys
from pathlib import Path

from ...application.query_service import QueryService
from ...application.service import ExtractionService
from ...domain import navigate
from ...domain.actions import files_touched
from ...domain.models import ConversationRef, Role, SegmentKind
from ...domain.policy import ExtractionPolicy
from ..claude_code import ClaudeCodeSource
from ..renderers import JsonRenderer, MarkdownRenderer, TextRenderer
from ..sinks import FileSink, StdoutSink
from .interactive import InteractiveSelector

_ALIASES = {"md": "markdown", "txt": "text", "plain": "text"}
_EXT = {"json": "json", "markdown": "md", "text": "txt"}


def _safe_filename(text: str) -> str:
    name = re.sub(r"[^\w.-]+", "-", text.strip()).strip("-")
    return name[:60] or "conversation"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="claudemnesia",
        description="Extract and recall the real user<->Claude exchange from a Claude Code "
        "transcript. With no path, auto-detects the current project and lets you "
        "pick a conversation. Pick ONE action verb (default: extract).",
    )
    p.add_argument("input", type=Path, nargs="?", help="path to a transcript .jsonl (omit to choose interactively)")

    act = p.add_argument_group("actions (choose one; default = extract)")
    g = act.add_mutually_exclusive_group()
    g.add_argument("-s", "--search", metavar="QUERY", help="recall: rank this conversation's turns against QUERY")
    g.add_argument(
        "--recent",
        nargs="?",
        const=8,
        type=int,
        metavar="N",
        help="show the last N turns (default 8) — the post-/compact tail",
    )
    g.add_argument(
        "--outline", action="store_true", help="one-line preview of each turn (see --role; default user turns)"
    )
    g.add_argument(
        "--since-compact",
        dest="since_compact",
        action="store_true",
        help="turns recorded after the last compaction summary",
    )
    g.add_argument("--find", metavar="TEXT", help="exact substring search — instant, and sees inside collapsed dumps")
    g.add_argument("--turn", type=int, metavar="N", help="print turn N plus --context neighbors (full text)")
    g.add_argument(
        "--dump", type=int, metavar="TURN", help="print the full text of a collapsed dump in TURN (see --dump-index)"
    )
    g.add_argument("--files", action="store_true", help="files this conversation wrote/edited (operational memory)")
    g.add_argument(
        "--actions", action="store_true", help="chronological write/edit/command log, each cited to its turn"
    )
    g.add_argument("--across", metavar="QUERY", help="recall across the whole project's conversations (see --scope)")
    g.add_argument(
        "--find-across",
        dest="find_across",
        metavar="TEXT",
        help="exact substring across the whole project's conversations",
    )

    mod = p.add_argument_group("action modifiers")
    mod.add_argument("-k", "--top", type=int, default=10, help="hits to show for search/find/across (default: 10)")
    mod.add_argument(
        "--role",
        choices=["user", "assistant", "all"],
        default="user",
        help="for --outline: which turns (default: user)",
    )
    mod.add_argument("--context", type=int, default=2, help="for --turn: neighbor turns on each side (default: 2)")
    mod.add_argument(
        "--dump-index",
        dest="dump_index",
        type=int,
        default=0,
        help="for --dump: which dump within the turn (default: 0)",
    )
    mod.add_argument(
        "--kind", choices=["write", "edit", "command"], default=None, help="for --actions: filter by action kind"
    )
    mod.add_argument(
        "--scope",
        choices=["project", "all"],
        default="project",
        help="for --across/--find-across: search scope (default: project)",
    )

    s = p.add_argument_group("search backend")
    mode = s.add_mutually_exclusive_group()
    mode.add_argument("--hybrid", action="store_true", help="force hybrid (BM25 + semantic)")
    mode.add_argument("--semantic", action="store_true", help="force semantic-only")
    mode.add_argument("--lexical", action="store_true", help="force BM25-only (no model load)")
    s.add_argument(
        "--embedder",
        choices=["local", "openai", "torch"],
        default="local",
        help="semantic embedding backend (default: local; openai/torch need extras)",
    )
    s.add_argument("--reindex", action="store_true", help="rebuild the embedding cache")

    o = p.add_argument_group("extract output")
    o.add_argument(
        "-o",
        "--output",
        type=Path,
        help="write here (default: stdout for a direct path, auto-named file interactively)",
    )
    o.add_argument(
        "-f", "--format", default="json", help="output format: json | markdown(md) | text(txt)  [default: json]"
    )
    o.add_argument(
        "--collapse-dumps",
        action="store_true",
        help="replace large dumps with a placeholder in JSON too (md/text already do)",
    )
    o.add_argument("--compact", action="store_true", help="single-line JSON instead of indented")

    sel = p.add_argument_group("conversation selection")
    sel.add_argument("--cwd", type=Path, default=None, help="directory to map to a project (default: current dir)")
    sel.add_argument(
        "-p", "--pick", action="store_true", help="always show the project picker, even inside a known project"
    )
    sel.add_argument("--latest", action="store_true", help="auto-select the most recent conversation (no prompt)")
    sel.add_argument(
        "--projects-dir",
        type=Path,
        default=None,
        help="override the projects dir ($CLAUDE_CONFIG_DIR/projects or ~/.claude/projects)",
    )
    sel.add_argument("--include-thinking", action="store_true", help="keep Claude's internal 'thinking' blocks")
    sel.add_argument("--include-sidechains", action="store_true", help="keep subagent (sidechain) conversations too")
    sel.add_argument(
        "--include-summaries",
        action="store_true",
        help="keep compaction summaries inline (default: set aside as markers)",
    )
    return p


def _policy(args: argparse.Namespace) -> ExtractionPolicy:
    return ExtractionPolicy(
        include_thinking=args.include_thinking,
        include_sidechains=args.include_sidechains,
        include_compaction_summaries=args.include_summaries,
    )


def _mode(args: argparse.Namespace) -> str:
    return "lexical" if args.lexical else "semantic" if args.semantic else "hybrid" if args.hybrid else "auto"


def _renderer(fmt: str, args: argparse.Namespace):
    if fmt == "json":
        return JsonRenderer(collapse_dumps=args.collapse_dumps, pretty=not args.compact)
    if fmt == "markdown":
        return MarkdownRenderer()
    return TextRenderer()


def _resolve_ref(args: argparse.Namespace, source: ClaudeCodeSource) -> ConversationRef:
    if args.input is None:
        return InteractiveSelector().select(source, cwd=args.cwd, latest=args.latest, pick=args.pick)
    if not args.input.is_file():
        print(f"error: no such file: {args.input}", file=sys.stderr)
        raise SystemExit(2)
    return ConversationRef.from_path(args.input)


def _across_refs(args: argparse.Namespace, source: ClaudeCodeSource) -> list[ConversationRef]:
    if args.scope == "all":
        return [c for p in source.list_projects() for c in source.list_conversations(p)]
    proj = source.find_project_for_cwd(args.cwd or Path.cwd())
    return source.list_conversations(proj) if proj else []


# --- formatting helpers (presentation only) ---


def _who(message) -> str:
    return "User" if message.role is Role.USER else "Claude"


def _turn_body(message) -> str:
    """Full turn text with dumps collapsed to a placeholder that points at --dump."""
    parts = []
    for s in message.segments:
        if s.kind is SegmentKind.THINKING:
            continue
        if s.is_dump:
            parts.append(f"[{s.subtype} dump · {s.char_len:,} chars — use --dump {message.index}]")
        else:
            parts.append(s.text)
    return "\n\n".join(parts)


def _preview(message, width: int = 200) -> str:
    text = " ".join(_turn_body(message).split())
    return text[:width] + ("…" if len(text) > width else "")


def _print_turns(messages, where: str, header: str) -> None:
    if not messages:
        print(f"{header}: nothing to show — {where}", file=sys.stderr)
        return
    print(f"{header}  —  {where}\n")
    for m in messages:
        print(f"[{_who(m)} · turn #{m.index}] {m.timestamp or ''}")
        print(_turn_body(m) + "\n")


def _print_outline(messages, where: str) -> None:
    if not messages:
        print(f"outline: nothing to show — {where}", file=sys.stderr)
        return
    print(f"outline ({len(messages)} turns)  —  {where}\n")
    for m in messages:
        print(f"#{m.index:>4} {_who(m):<6} {_preview(m)}")


def _print_grep(pairs, query: str, *, cross: bool) -> None:
    if not pairs:
        print(f'no matches for "{query}"', file=sys.stderr)
        return
    print(f'{len(pairs)} matches for "{query}"\n')
    for ref, h in pairs:
        loc = f"dump#{h.dump_index}@{h.offset}" if h.dump_index is not None else "prose"
        sess = f"{ref.session_id[:8]} · " if cross else ""
        print(f"[{sess}{_who(h.message)} · turn #{h.message.index} · {loc} · x{h.count}]")
        print(f"   {h.snippet}\n")


def _print_across_hits(results, query: str) -> None:
    if not results:
        print(f'no matches for "{query}" across conversations', file=sys.stderr)
        return
    print(f'{len(results)} hits for "{query}" across conversations\n')
    for ref, h in results:
        print(
            f"[{ref.session_id[:8]} · {_who(h.message)} · turn #{h.message.index} · score {h.score}] {ref.title or ''}"
        )
        print(f"   {h.snippet}\n")


def _force_utf8() -> None:
    """Transcripts are UTF-8; the Windows console defaults to cp1252. Reconfigure
    so emoji / box-drawing in messages don't crash output."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]


# --- action runners ---


def _run_search(args, source, ref, policy) -> int:
    from ...composition import build_retriever

    try:
        retriever = build_retriever(
            mode=_mode(args),
            embedder=args.embedder,
            reindex=args.reindex,
            warn=lambda m: print(f"note: {m}", file=sys.stderr),
        )
    except (ImportError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    hits = QueryService(ExtractionService(source), retriever).search(ref, args.search, k=args.top, policy=policy)
    where = ref.title or ref.session_id
    if not hits:
        print(f'no matches for "{args.search}" in {where}', file=sys.stderr)
        return 0
    print(f'{len(hits)} hits for "{args.search}"  —  {where}\n')
    for rank, h in enumerate(hits, 1):
        print(f"{rank}. [{_who(h.message)} · turn #{h.message.index} · score {h.score}] {h.message.timestamp or ''}")
        print(f"   {h.snippet}\n")
    return 0


def _run_recent(args, service, ref, policy) -> int:
    conv = service.extract(ref, policy)
    msgs = navigate.recent(conv, args.recent)
    _print_turns(msgs, ref.title or ref.session_id, f"recent {len(msgs)} turns")
    return 0


def _run_outline(args, service, ref, policy) -> int:
    conv = service.extract(ref, policy)
    role = None if args.role == "all" else Role(args.role)
    _print_outline(navigate.outline(conv, role=role), ref.title or ref.session_id)
    return 0


def _run_since_compact(args, service, ref, policy) -> int:
    conv = service.extract(ref, policy)
    marker, msgs = navigate.since_last_compact(conv)
    if marker is None:
        print(
            "no compaction summary in this conversation — it's fully un-compacted (try --outline or --recent)",
            file=sys.stderr,
        )
        return 0
    _print_turns(msgs, ref.title or ref.session_id, f"{len(msgs)} turns since the last compaction ({marker.timestamp})")
    return 0


def _run_find(args, service, ref, policy) -> int:
    conv = service.extract(ref, policy)
    hits = navigate.grep(conv, args.find, k=args.top)
    _print_grep([(ref, h) for h in hits], args.find, cross=False)
    return 0


def _run_turn(args, service, ref, policy) -> int:
    conv = service.extract(ref, policy)
    n = len(conv.messages)
    if not 0 <= args.turn < n:
        print(f"error: turn {args.turn} out of range (0..{n - 1})", file=sys.stderr)
        return 2
    lo, hi = max(0, args.turn - args.context), min(n, args.turn + args.context + 1)
    _print_turns(conv.messages[lo:hi], ref.title or ref.session_id, f"turn #{args.turn} ±{args.context}")
    return 0


def _run_dump(args, service, ref, policy) -> int:
    conv = service.extract(ref, policy)
    n = len(conv.messages)
    if not 0 <= args.dump < n:
        print(f"error: turn {args.dump} out of range (0..{n - 1})", file=sys.stderr)
        return 2
    dumps = navigate.dump_segments(conv.messages[args.dump])
    if not dumps:
        print(f"turn {args.dump} has no collapsed dumps (use --turn to see it in full)", file=sys.stderr)
        return 0
    if not 0 <= args.dump_index < len(dumps):
        print(
            f"error: dump index {args.dump_index} out of range "
            f"(turn {args.dump} has {len(dumps)} dump(s): 0..{len(dumps) - 1})",
            file=sys.stderr,
        )
        return 2
    seg = dumps[args.dump_index]
    print(f"# dump {args.dump_index} of turn #{args.dump} — {seg.subtype}, {len(seg.text):,} chars\n")
    print(seg.text)
    return 0


def _run_files(args, service, ref, policy) -> int:
    files = files_touched(service.actions(ref, policy))
    where = ref.title or ref.session_id
    if not files:
        print(f"no files written/edited — {where}", file=sys.stderr)
        return 0
    print(f"{len(files)} files touched  —  {where}\n")
    for f in files:
        print(f"  x{f.total:>3} (edit {f.edits} / write {f.writes})  turns {f.first_turn}..{f.last_turn}  {f.path}")
    return 0


def _run_actions(args, service, ref, policy) -> int:
    acts = service.actions(ref, policy)
    if args.kind:
        acts = [a for a in acts if a.kind == args.kind]
    where = ref.title or ref.session_id
    if not acts:
        print(f"no actions — {where}", file=sys.stderr)
        return 0
    print(f"{len(acts)} actions  —  {where}\n")
    for a in acts:
        target = " ".join(a.target.split())[:100]
        print(f"  turn #{a.turn:>4}  {a.kind:<7} {a.tool:<6} {target}")
    return 0


def _run_recall_across(args, source, policy) -> int:
    refs = _across_refs(args, source)
    if not refs:
        print("no conversations found for cross-conversation search", file=sys.stderr)
        return 2
    from ...composition import build_retriever

    try:
        retriever = build_retriever(
            mode=_mode(args),
            embedder=args.embedder,
            reindex=args.reindex,
            warn=lambda m: print(f"note: {m}", file=sys.stderr),
        )
    except (ImportError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    results = QueryService(ExtractionService(source), retriever).search_across(
        refs, args.across, k=args.top, policy=policy
    )
    _print_across_hits(results, args.across)
    return 0


def _run_find_across(args, source, policy) -> int:
    refs = _across_refs(args, source)
    if not refs:
        print("no conversations found for cross-conversation search", file=sys.stderr)
        return 2
    service = ExtractionService(source)
    pairs = []
    for ref in refs:
        try:
            conv = service.extract(ref, policy)
        except Exception:
            continue
        pairs.extend((ref, h) for h in navigate.grep(conv, args.find_across, k=args.top))
    pairs.sort(key=lambda rh: rh[1].count, reverse=True)
    _print_grep(pairs[: args.top], args.find_across, cross=True)
    return 0


def _run_extract(args, source, ref, policy) -> int:
    fmt = _ALIASES.get(args.format, args.format)
    if fmt not in _EXT:
        print(f"error: unknown format {args.format!r}; choose json | markdown | text", file=sys.stderr)
        return 2

    interactive = args.input is None
    conversation = ExtractionService(source).extract(ref, policy)
    rendered = _renderer(fmt, args).render(conversation, policy)

    if args.output is not None:
        sink = FileSink(args.output)
    elif interactive:
        stem = _safe_filename(conversation.title) if conversation.title else ref.session_id[:8]
        sink = FileSink(Path.cwd() / f"{stem}.{_EXT[fmt]}")
    else:
        sink = StdoutSink()
    destination = sink.emit(rendered)

    counts = conversation.counts()
    out_bytes = len(rendered.encode("utf-8"))
    raw_bytes = ref.path.stat().st_size if ref.path.exists() else 0
    pct = (1 - out_bytes / raw_bytes) * 100 if raw_bytes else 0.0
    saved = f" -> {destination}" if destination else ""
    print(
        f"extracted {counts['messages']} messages "
        f"({counts['user']} user, {counts['assistant']} claude, "
        f"{counts['dumps']} dumps, {counts['compactions']} compactions) | "
        f"{raw_bytes:,} -> {out_bytes:,} bytes ({pct:.1f}% smaller){saved}",
        file=sys.stderr,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    _force_utf8()
    args = build_parser().parse_args(argv)
    source = ClaudeCodeSource(args.projects_dir)
    policy = _policy(args)

    # Cross-conversation actions operate over a project, not a single resolved ref.
    if args.across is not None:
        return _run_recall_across(args, source, policy)
    if args.find_across is not None:
        return _run_find_across(args, source, policy)

    ref = _resolve_ref(args, source)
    service = ExtractionService(source)

    if args.search:
        return _run_search(args, source, ref, policy)
    if args.find is not None:
        return _run_find(args, service, ref, policy)
    if args.recent is not None:
        return _run_recent(args, service, ref, policy)
    if args.outline:
        return _run_outline(args, service, ref, policy)
    if args.since_compact:
        return _run_since_compact(args, service, ref, policy)
    if args.turn is not None:
        return _run_turn(args, service, ref, policy)
    if args.dump is not None:
        return _run_dump(args, service, ref, policy)
    if args.files:
        return _run_files(args, service, ref, policy)
    if args.actions:
        return _run_actions(args, service, ref, policy)

    return _run_extract(args, source, ref, policy)


if __name__ == "__main__":
    raise SystemExit(main())
