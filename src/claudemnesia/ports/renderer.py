"""Port: how a Conversation is serialized to text (json / markdown / plain / ...)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..domain.models import Conversation
    from ..domain.policy import ExtractionPolicy


class Renderer(ABC):
    name: str = "?"

    @abstractmethod
    def render(self, conversation: Conversation, policy: ExtractionPolicy) -> str: ...
