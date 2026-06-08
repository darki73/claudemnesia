"""claudemnesia — give Claude total recall of its own un-compacted conversation.

Compaction summarizes a Claude Code conversation to save context, but that's lossy.
The full transcript still lives on disk. claudemnesia extracts the real exchange
(dropping tool noise), classifies pasted dumps so the vibe survives, and — via a
future MCP server — lets Claude search and recall the original.

Hexagonal: a pure `domain` core, abstract `ports`, and `adapters` (a CLI now, an
MCP server later) wired together in `composition`.
"""

__version__ = "0.2.0"
