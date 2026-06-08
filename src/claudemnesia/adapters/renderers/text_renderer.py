"""Plain-text renderer — minimal 'User:' / 'Claude:' view. Collapses dumps."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...domain.models import Conversation, Role, SegmentKind
from ...ports.renderer import Renderer

if TYPE_CHECKING:
    from ...domain.policy import ExtractionPolicy


class TextRenderer(Renderer):
    name = "text"

    def __init__(self, *, collapse_dumps: bool = True):
        self.collapse_dumps = collapse_dumps

    def render(self, conversation: Conversation, policy: ExtractionPolicy) -> str:
        blocks: list[str] = []
        for m in conversation.messages:
            who = "User" if m.role is Role.USER else "Claude"
            parts = []
            for s in m.segments:
                if s.kind is SegmentKind.THINKING:
                    parts.append(f"(thinking) {s.text}")
                elif s.is_dump and self.collapse_dumps:
                    parts.append(f"[{s.subtype} dump · {s.char_len:,} chars · {s.line_len} lines]")
                else:
                    parts.append(s.text)
            blocks.append(f"{who}: " + "\n\n".join(parts))
        return "\n\n".join(blocks) + "\n"
