"""Block classification: is a span human prose, or a machine dump (log/trace/diff/data/code)?

Tiered and explainable: high-precision structural detectors first, a statistical
prose-vs-machine fallback second. Implements the BlockClassifier port so an
embedding/LLM classifier can be swapped in later without touching callers.
"""

from __future__ import annotations

import re
import statistics
import zlib
from collections import Counter
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

_STOP = set(
    "the a an is are was were be been being to of and or in on for with that this it "
    "as by from at we you i he she they them our your my me do does did have has had "
    "not no so if but then than can could should would will what which who when where "
    "why how about into over under out up down this these those there here".split()
)

_TS = re.compile(
    r"^\s*[\[\(]?(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}"
    r"|\d{2}:\d{2}:\d{2}[.,]?\d*"
    r"|[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})"
)
_LEVEL = re.compile(r"\b(TRACE|DEBUG|INFO|WARN(?:ING)?|ERROR|FATAL|CRITICAL|NOTICE)\b")
_TRACE = re.compile(r"Traceback \(most recent call last\)|^\s+at [\w.$]+\(|File \".*\", line \d+", re.M)


@dataclass(frozen=True)
class Classification:
    subtype: str  # prose | log | trace | diff | data | code
    is_machine: bool


@runtime_checkable
class BlockClassifier(Protocol):
    def classify(self, text: str) -> Classification: ...


def redundancy(text: str) -> tuple[float, float]:
    """(gzip_ratio, unique_line_ratio) — cheap density signals for ranking/inspection."""
    raw = text.encode("utf-8", "ignore")
    gz = len(raw) / max(len(zlib.compress(raw, 6)), 1) if raw else 1.0
    ne = [ln.strip() for ln in text.splitlines() if ln.strip()]
    uniq = len(set(ne)) / max(len(ne), 1)
    return round(gz, 2), round(uniq, 2)


class HeuristicClassifier:
    """Rule-based classifier. No dependencies, fully explainable."""

    def classify(self, text: str) -> Classification:
        lines = text.splitlines()
        ne = [ln for ln in lines if ln.strip()]
        nn = max(len(ne), 1)
        stripped = text.strip()

        # --- Tier 1: high-precision structural detectors ---
        if _TRACE.search(text):
            return Classification("trace", True)
        if stripped.startswith("diff --git") or (sum(ln[:1] in "+-" for ln in ne) / nn) > 0.5:
            return Classification("diff", True)
        if (sum(bool(_TS.match(ln)) for ln in ne) / nn) >= 0.30 or (
            sum(bool(_LEVEL.search(ln)) for ln in ne) / nn
        ) >= 0.40:
            return Classification("log", True)
        if stripped[:1] in "{[" and stripped[-1:] in "}]" and len(stripped) > 120:
            return Classification("data", True)

        # --- Tier 2: statistical prose-vs-machine ---
        words = re.findall(r"[A-Za-z']+", text)
        stop_frac = sum(w.lower() in _STOP for w in words) / max(len(words), 1)
        sent_per_line = sum(text.count(c) for c in ".?!") / nn
        symbol_frac = sum((not c.isalnum()) and (not c.isspace()) for c in text) / max(len(text), 1)
        digit_frac = sum(c.isdigit() for c in text) / max(len(text), 1)
        prefix_rep = (max(Counter(ln[:12] for ln in ne).values()) / nn) if ne else 0.0
        avg_len = statistics.mean(len(ln) for ln in ne) if ne else 0.0

        machine_score = sum(
            [
                stop_frac < 0.12,  # little natural language
                sent_per_line < 0.20,  # few real sentences
                symbol_frac > 0.18,  # punctuation / bracket heavy
                digit_frac > 0.12,  # digit heavy
                prefix_rep > 0.40,  # repetitive line shapes
                avg_len > 200,  # very long lines (tables / minified)
            ]
        )
        if machine_score >= 3:
            return Classification("code", True)
        return Classification("prose", False)
