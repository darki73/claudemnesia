"""Output sinks: where rendered text lands."""

from __future__ import annotations

from pathlib import Path

from ...ports.sink import OutputSink


class StdoutSink(OutputSink):
    def emit(self, text: str) -> str | None:
        print(text)
        return None


class FileSink(OutputSink):
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def emit(self, text: str) -> str | None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(text + "\n", encoding="utf-8")
        return str(self.path)


__all__ = ["FileSink", "StdoutSink"]
