"""JSON renderer — the processing/LLM-friendly view. Lossless by default."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from ...domain.models import Conversation, SegmentKind
from ...ports.renderer import Renderer

if TYPE_CHECKING:
    from ...domain.policy import ExtractionPolicy


class JsonRenderer(Renderer):
    name = "json"

    def __init__(self, *, collapse_dumps: bool = False, pretty: bool = True):
        self.collapse_dumps = collapse_dumps
        self.pretty = pretty

    def render(self, conversation: Conversation, policy: ExtractionPolicy) -> str:
        out = []
        for m in conversation.messages:
            parts = []
            for s in m.segments:
                if s.is_dump and self.collapse_dumps:
                    parts.append(f"[dump:{s.subtype} · {s.char_len:,} chars · {s.line_len} lines]")
                else:
                    parts.append(s.text)
            d: dict = {"role": m.role.value, "content": "\n\n".join(parts)}
            if m.timestamp:
                d["timestamp"] = m.timestamp
            if any(s.kind is SegmentKind.THINKING for s in m.segments):
                d["has_thinking"] = True
            out.append(d)
        return json.dumps(out, indent=2 if self.pretty else None, ensure_ascii=False)
