"""Markdown renderer — the human-readable view. Collapses dumps by default."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...domain.models import Conversation, Role, SegmentKind
from ...ports.renderer import Renderer

if TYPE_CHECKING:
    from ...domain.policy import ExtractionPolicy


class MarkdownRenderer(Renderer):
    name = "markdown"

    def __init__(self, *, collapse_dumps: bool = True):
        self.collapse_dumps = collapse_dumps

    def render(self, conversation: Conversation, policy: ExtractionPolicy) -> str:
        lines: list[str] = []
        if conversation.title:
            lines.append(f"# {conversation.title}\n")
        for m in conversation.messages:
            who = "User" if m.role is Role.USER else "Claude"
            lines.append(f"## {who}")
            lines.append("")
            for s in m.segments:
                lines.append(self._segment(s))
                lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def _segment(self, s) -> str:
        if s.kind is SegmentKind.THINKING:
            return "\n".join(f"> _{line}_" for line in s.text.splitlines())
        if s.is_dump and self.collapse_dumps:
            return (
                f"<details><summary>📄 {s.subtype} dump · {s.char_len:,} chars · "
                f"{s.line_len} lines</summary>\n\n{s.text}\n\n</details>"
            )
        return s.text
