"""Renderer registry — name -> Renderer. The pluggability seam for output formats."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .json_renderer import JsonRenderer
from .markdown_renderer import MarkdownRenderer
from .text_renderer import TextRenderer

if TYPE_CHECKING:
    from ...ports.renderer import Renderer


def default_renderers() -> dict[str, Renderer]:
    return {
        "json": JsonRenderer(),
        "markdown": MarkdownRenderer(),
        "text": TextRenderer(),
    }


_ALIASES = {"md": "markdown", "txt": "text", "plain": "text"}


def get_renderer(name: str, registry: dict[str, Renderer] | None = None) -> Renderer:
    registry = registry or default_renderers()
    key = _ALIASES.get(name, name)
    if key not in registry:
        raise KeyError(f"unknown format {name!r}; choose from {sorted(registry) + sorted(_ALIASES)}")
    return registry[key]
