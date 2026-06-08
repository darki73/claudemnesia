"""Port: where rendered output goes (stdout / file / ...)."""

from __future__ import annotations

from abc import ABC, abstractmethod


class OutputSink(ABC):
    @abstractmethod
    def emit(self, text: str) -> str | None:
        """Write the text. Return a human-readable destination, or None for stdout."""
