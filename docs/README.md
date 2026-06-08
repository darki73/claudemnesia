# claudemnesia documentation

Detailed docs for [claudemnesia](../README.md) — *claude-in-claude*, the cure for
Claude's amnesia.

- **[CLI](cli.md)** — extract conversations, the navigate/inspect verbs, every option, output formats.
- **[MCP server](mcp.md)** — give a running Claude recall of its own conversation: setup, the recall tools, the post-`/compact` wake-up flow, environment variables.
- **[Recall & search](search.md)** — how ranking works: lexical / semantic / hybrid, the staleness-aware embedding cache, and cross-conversation recall.
- **[Architecture & internals](architecture.md)** — what counts as signal vs. noise, the classification model, the hexagonal layout, and using claudemnesia as a library.
- **[Development & releasing](development.md)** — setup, tests, lint/format, CI, and the PyPI release flow.

New here? Start with the [project README](../README.md), then the [CLI](cli.md) or
[MCP server](mcp.md) page depending on whether you're driving from a terminal or from
inside Claude.
