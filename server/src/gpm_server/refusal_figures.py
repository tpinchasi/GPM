"""An engine's memory figures, as the request log keeps them (D261) — written by the router,
read back by the supervisor when it makes room on a machine (D273). One list, so the two never
disagree about the words."""

from __future__ import annotations

import re
from typing import Any, Optional

#: Each figure an engine may give with a refusal for memory, and the words the log writes it as.
MEMORY_FIGURES = (("need_bytes", "needs"), ("available_bytes", "available"), ("reserve_bytes", "reserved"),
                  ("kept_bytes", "kept for other requests"), ("budget_bytes", "budget"),
                  ("counted_bytes", "counted for loaded builds"),
                  ("yielding_bytes", "of which idle builds could yield"))

_PART = re.compile(r"^(?P<words>[a-z ]+) (?P<gb>\d+(\.\d+)?) GB$")


def written(memory: Any) -> Optional[str]:
    """The figures of an engine's `error.memory`, as the log's `detail` — from numbers alone."""
    if not isinstance(memory, dict):
        return None
    parts = [f"{words} {memory[key] / 1e9:.2f} GB" for key, words in MEMORY_FIGURES
             if type(memory.get(key)) is int and 0 <= memory[key] < 1 << 50]
    return "; ".join(parts) or None


def read(detail: Any) -> dict[str, int]:
    """The figures a log's `detail` holds, by their names in `error.memory`, in bytes (to the
    hundredth of a gigabyte the log keeps). A part it does not know is left out."""
    if not isinstance(detail, str) or len(detail) > 1000:
        return {}
    named = {words: key for key, words in MEMORY_FIGURES}
    found: dict[str, int] = {}
    for part in detail.split(";"):
        match = _PART.match(part.strip())
        if match and match["words"] in named:
            found[named[match["words"]]] = int(round(float(match["gb"]) * 1e9))
    return found


def shortfall(figures: dict[str, int]) -> Optional[int]:
    """How much more the machine must have available for the refused request to fit (D273): what
    it needs, less what is available beyond the reserve and what other requests keep, and less
    what the engine's own idle builds would give back once gone (`yielding_bytes`, D2jj: each its
    figure — what it holds, to what is available, and its requests' share, from what is kept; an
    engine that does not say is taken to have none), which it unloads itself once the rest is
    there. None where the figures do not say; 0 where memory was not what refused it — the engine's
    own budget, which no other engine's memory counts in, would not have it even with those builds
    gone — or where those builds would cover it."""
    if not {"need_bytes", "available_bytes"} <= figures.keys():
        return None
    need = figures["need_bytes"]
    reserve = figures.get("reserve_bytes", 0)
    yielding = figures.get("yielding_bytes", 0)
    if "budget_bytes" in figures and "counted_bytes" in figures:
        left = figures["budget_bytes"] - reserve - (figures["counted_bytes"] - yielding)
        if need > left:
            return 0
    room = figures["available_bytes"] - reserve - figures.get("kept_bytes", 0) + yielding
    return max(need - room, 0)
