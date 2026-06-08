"""Tunable extraction policy. Defaults validated against a 352 MB real transcript."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ExtractionPolicy:
    # What to include in the exchange.
    include_thinking: bool = False
    include_sidechains: bool = False
    include_compaction_summaries: bool = False  # excluded from exchange; always kept as markers

    # Segment classification: size-floor + structural type. Collapse is non-destructive
    # (full text is preserved; renderers may show a placeholder), and only ever targets
    # fenced blocks / fence-less huge pastes — never normal dialogue prose.
    dump_char_floor: int = 1500  # below this => always keep inline, any type
    dump_line_floor: int = 20  #   (char OR line floor — whichever is larger wins)
    dump_hard_cap: int = 4000  # above this => collapse regardless of type
    collapse_subtypes: frozenset[str] = frozenset({"log", "trace", "diff", "data"})
    dump_preview_chars: int = 200
