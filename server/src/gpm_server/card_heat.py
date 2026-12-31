"""A card that has slowed itself down (D396): what a machine's agent says of its cards' heat and
clock, checked, and whether a card has been held far below its clock long enough to matter.

Pure functions, each saying why: nothing here reads a host, a clock or a database. The figures come
from a machine the pool does not trust, so each is bounded and checked before it is used; one that
is missing, or is not a figure a card can have, is taken for not said — never for zero.
"""

from __future__ import annotations

import dataclasses
import re
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from .config import SlowedCardsConfig

#: The most cards of one machine that are read; no machine the pool knows of holds as many.
MOST_CARDS = 64
_NAME_LENGTH = 100
_PCI_ADDRESS = re.compile(r"[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")

#: What may hold a clock down because the card is too hot, and because its hardware slowed it: the
#: agent's words (docs/spec/host-agent.md §3). Any other — idle, a power cap, a clock an operator
#: set — is a card doing as it was told.
HELD_BY_HEAT = ("software_thermal_slowdown", "hardware_thermal_slowdown")
HELD_BY_HARDWARE = ("hardware_slowdown", "hardware_power_brake")
HELD_BY = (*HELD_BY_HEAT, *HELD_BY_HARDWARE, "idle", "application_clocks", "power_cap", "sync_boost",
           "display_clock", "other")

#: The most one look counts for: after a longer gap — an agent that did not answer — nobody saw what
#: the card did in between.
MOST_BETWEEN_LOOKS_S = 60.0

SLOWED, NOT_SLOWED, NOT_JUDGED = "slowed", "not_slowed", "not_judged"


@dataclasses.dataclass(frozen=True)
class Card:
    """One card as one look at it found it. None: not said."""

    #: Which of the machine's cards it is, look after look.
    key: str
    name: str
    temperature_c: Optional[float] = None
    #: Its hottest point's, from a card that gives no other: shown, never judged by — it runs far hotter.
    junction_temperature_c: Optional[float] = None
    core_clock_mhz: Optional[float] = None
    core_clock_max_mhz: Optional[float] = None
    busy_percent: Optional[float] = None
    #: What holds its clock down, empty where nothing does; None where the maker's tool does not say.
    held_by: Optional[tuple[str, ...]] = None

    @property
    def says_anything(self) -> bool:
        return any(v is not None for v in (self.temperature_c, self.junction_temperature_c, self.core_clock_mhz,
                                                 self.busy_percent))

    def figures(self) -> dict[str, Any]:
        return {"card": self.name, "temperature_c": self.temperature_c,
                "junction_temperature_c": self.junction_temperature_c, "core_clock_mhz": self.core_clock_mhz,
                "core_clock_max_mhz": self.core_clock_max_mhz, "busy_percent": self.busy_percent,
                "held_by": None if self.held_by is None else list(self.held_by)}


def _figure(value: Any, least: float, most: float) -> Optional[float]:
    """A number between the two, or None — for text, a truth value, not-a-number and the rest."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not least <= value <= most:
        return None
    return value


def cards_of(facts: Any) -> list[Card]:
    """The cards an agent's facts give a heat or a clock for — none for an agent from before it said
    them, for a machine whose cards do not (Apple's), and for an answer of any other shape."""
    listed = facts.get("accelerators") if isinstance(facts, dict) else None
    found: list[Card] = []
    if not isinstance(listed, list):
        return found
    for number, said in enumerate(listed[:MOST_CARDS]):
        if not isinstance(said, dict):
            continue
        name = said.get("name")
        name = "".join(c for c in name[:_NAME_LENGTH] if c.isprintable()).strip() if isinstance(name, str) else ""
        address = said.get("pci_address")
        held = said.get("clock_held_by")
        card = Card(
            key=address if isinstance(address, str) and _PCI_ADDRESS.fullmatch(address) else f"{number}:{name}",
            name=f"card {number} ({name})" if name else f"card {number}",
            temperature_c=_figure(said.get("temperature_c"), 1, 200),
            junction_temperature_c=_figure(said.get("junction_temperature_c"), 1, 200),
            core_clock_mhz=_figure(said.get("core_clock_mhz"), 1, 20_000),
            core_clock_max_mhz=_figure(said.get("core_clock_max_mhz"), 1, 20_000),
            busy_percent=_figure(said.get("busy_percent"), 0, 100),
            held_by=tuple(word for word in HELD_BY if word in held[:len(HELD_BY) * 2]) if isinstance(held, list) else None,
        )
        if card.says_anything:
            found.append(card)
    return found


def look_age_s(facts: Any) -> float:
    """How long before the answer its cards were looked at (`cards_read_age_s`, D330); 0 unsaid."""
    said = facts.get("cards_read_age_s") if isinstance(facts, dict) else None
    return _figure(said, 0, 86_400) or 0.0


@dataclasses.dataclass(frozen=True)
class Judgement:
    state: str
    reasons: tuple[str, ...]


def judge(card: Card, cfg: "SlowedCardsConfig") -> Judgement:
    """One look at one card: slowed, not slowed, or not to be judged — and why.

    Slowed is all of: busy, its core clock below the share of its maximum, and held there by heat or
    a hardware slowdown. Where the maker's tool does not say what holds it, its temperature stands in
    for that. A card with nothing to do lowers its clock by design and says nothing either way."""
    if card.busy_percent is None or card.core_clock_mhz is None or card.core_clock_max_mhz is None:
        return Judgement(NOT_JUDGED, ("how busy it is, its clock or its highest clock is not said",))
    if card.busy_percent < cfg.busy_percent:
        return Judgement(NOT_JUDGED, (f"{card.busy_percent:g}% busy, below {cfg.busy_percent:g}%: "
                                      "a card with little to do lowers its clock by design",))
    share = card.core_clock_mhz / card.core_clock_max_mhz
    runs = f"{card.core_clock_mhz:g} of {card.core_clock_max_mhz:g} MHz ({share:.0%}) at {card.busy_percent:g}% busy"
    if card.temperature_c is not None:
        runs += f" and {card.temperature_c:g} °C"
    if share >= cfg.clock_below:
        return Judgement(NOT_SLOWED, (runs, f"not below {cfg.clock_below:.0%} of its highest clock"))
    if card.held_by is not None:
        cause = [word for word in card.held_by if word in HELD_BY_HEAT or word in HELD_BY_HARDWARE]
        if cause:
            return Judgement(SLOWED, (runs, f"held there by {_words(cause)}"))
        return Judgement(NOT_SLOWED, (runs, f"held there by {_words(card.held_by)}, not by heat or its hardware"
                                        if card.held_by else "nothing is said to hold it there"))
    if card.temperature_c is None:
        return Judgement(NOT_JUDGED, (runs, "neither what holds it there nor its temperature is said"))
    if card.temperature_c >= cfg.hot_c:
        return Judgement(SLOWED, (runs, f"what holds it there is not said; taken for heat, at {cfg.hot_c:g} °C or more"))
    return Judgement(NOT_SLOWED, (runs, f"what holds it there is not said, and it is below {cfg.hot_c:g} °C"))


def _words(held: Any) -> str:
    return ", ".join(word.replace("_", " ") for word in held)


@dataclasses.dataclass(frozen=True)
class Track:
    """One card over the looks at it."""

    #: Whether it counts as slowed.
    slowed: bool = False
    #: Seconds of work found slowed, less those found not, never below 0 nor above what it takes to
    #: count: at the top the card counts as slowed, and back at 0 it no longer does.
    level_s: float = 0.0
    #: The last look, what it found, and when a look last judged the card.
    looked_at: Optional[float] = None
    judgement: Judgement = Judgement(NOT_JUDGED, ("not looked at yet",))
    judged_at: Optional[float] = None
    #: The card as it was last found slowed, and why.
    slowest: Optional[Card] = None
    why: tuple[str, ...] = ()


def taken_over(at: float, cfg: "SlowedCardsConfig") -> Track:
    """The track of a card a supervisor before this one said was slowed, and did not see recover."""
    return Track(slowed=True, level_s=cfg.for_minutes * 60, looked_at=at, judged_at=at)


def follow(track: Track, card: Card, at: float, cfg: "SlowedCardsConfig") -> Track:
    """The card's track with one more look, made `at` (seconds, only ever growing).

    A look that finds the card slowed adds the time since the look before it, one that finds it
    working and not slowed takes the same away, and one that cannot judge it — idle between two pieces
    of work — changes nothing: a card slowed for most of its work is noticed, however its looks are
    mixed, and one that is hot for moments is not. Once no look has judged it for longer than it takes
    to count, what was counted towards noticing it is forgotten: work that ended long ago says nothing
    of work now. An episode under way keeps its level through any rest: only healthy work ends it, and
    pieces of that add up however far apart. The same look answered twice is not two."""
    if track.looked_at is not None and at - track.looked_at < 0.5:
        return track
    found, needed = judge(card, cfg), cfg.for_minutes * 60
    level, judged_at, slowed = min(track.level_s, needed), track.judged_at, track.slowed
    if not slowed and judged_at is not None and at - judged_at > needed + MOST_BETWEEN_LOOKS_S:
        level = 0.0
    if found.state != NOT_JUDGED:
        step = 0.0 if track.looked_at is None else min(at - track.looked_at, MOST_BETWEEN_LOOKS_S)
        level = min(needed, level + step) if found.state == SLOWED else max(0.0, level - step)
        slowed = level >= needed or (slowed and level > 0)
        judged_at = at
    is_slowed = found.state == SLOWED
    return Track(slowed=slowed, level_s=level, looked_at=at, judgement=found, judged_at=judged_at,
                 slowest=card if is_slowed else track.slowest, why=found.reasons if is_slowed else track.why)
