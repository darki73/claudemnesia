"""Text hygiene for transcript content: strip harness-injected wrappers/markers."""

from __future__ import annotations

import re

# Harness-injected wrappers that appear inside user message text — not what the
# human actually typed, so they're stripped before the text is kept.
_NOISE_TAGS = (
    "system-reminder",
    "command-name",
    "command-message",
    "command-args",
    "command-contents",
    "local-command-stdout",
)
_TAG_RE = re.compile(r"<(" + "|".join(_NOISE_TAGS) + r")>.*?</\1>", re.DOTALL)

# Standalone harness markers, e.g. "[Request interrupted by user for tool use]".
_MARKER_RE = re.compile(r"^\[Request interrupted[^\]]*\]$")


def clean_text(text: str) -> str:
    """Strip harness-injected tags and surrounding whitespace."""
    return _TAG_RE.sub("", text).strip()


def is_marker(text: str) -> bool:
    """True if the text is just a harness marker (no real content)."""
    return bool(_MARKER_RE.match(text.strip()))
