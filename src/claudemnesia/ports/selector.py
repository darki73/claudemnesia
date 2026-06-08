"""Port: how a single conversation gets chosen (interactive menu / latest / explicit)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..domain.models import ConversationRef
    from .source import TranscriptSource


class ConversationSelector(ABC):
    @abstractmethod
    def select(
        self, source: TranscriptSource, *, cwd=None, latest: bool = False, pick: bool = False
    ) -> ConversationRef:
        """Resolve to one ConversationRef, possibly by prompting the user."""
