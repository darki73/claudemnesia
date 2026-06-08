"""MCP server driving adapter (optional; needs the `mcp` extra).

Same core, different door: it builds the same ExtractionService / QueryService the
CLI uses and exposes recall over the Model Context Protocol, so Claude in another
session can search and recall its own un-compacted conversation.
"""

from .server import main

__all__ = ["main"]
