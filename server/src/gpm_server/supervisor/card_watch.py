"""Watching the machines' cards for one that has slowed itself down (D396).

Every pass already asks each machine's agent for its facts; what those say of the cards' heat and
clock is judged here (`card_heat`), and an episode — from when a card counts as slowed until none
of the machine's does — is said once in the event log, with its figures,
and once more when it is over. Nothing here asks a machine anything, and nothing here gives one up:
what follows for renting is the supervisor's (`Supervisor._look_at_cards`).
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any, Callable, Iterable, Optional

from .. import card_heat
from ..config import SlowedCardsConfig
from ..ledger import EventLog

BEGAN, ENDED = "card_slowed", "card_slowed_over"
#: How long a card no answer names any more is remembered.
GONE_AFTER_S = 3600.0


@dataclasses.dataclass
class Machine:
    """What is known of one host's cards."""

    tracks: dict[str, card_heat.Track] = dataclasses.field(default_factory=dict)
    #: The cards as last looked at, None while nothing is said of them.
    cards: Optional[list[card_heat.Card]] = None
    #: When the episode under way was noticed (Unix time), and why; None: none is.
    since: Optional[float] = None
    why: str = ""
    #: Whether this host's was the event that said so: hosts of one machine say it once.
    said: bool = False
    shares: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class Episode:
    """An episode that has just begun, for the caller to act on and say."""

    host_id: str
    why: str
    numbers: dict[str, Any]


class CardWatch:
    def __init__(self, events: EventLog, settings: Callable[[], SlowedCardsConfig],
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.events, self.settings, self.clock = events, settings, clock
        self.machines: dict[str, Machine] = {}

    def slowed(self, host_id: str) -> Optional[str]:
        """Why this host's machine counts as slowed now, or None."""
        machine = self.machines.get(host_id)
        return machine.why if machine is not None and machine.since is not None else None

    def keep(self, host_ids: Iterable[str]) -> None:
        """Forget the hosts that are gone."""
        present = set(host_ids)
        for host_id in [h for h in self.machines if h not in present]:
            del self.machines[host_id]

    def _known(self, host_id: str, at: float, cfg: SlowedCardsConfig) -> Machine:
        """This host's record — on the first look, with the episode a supervisor before this one said
        and did not see the end of, its cards still counted as slowed: a restart neither says it again
        nor ends it before they are seen to run without it."""
        machine = self.machines.get(host_id)
        if machine is None:
            machine = self.machines[host_id] = Machine()
            began = self.events.recent(1, kind=BEGAN, host_id=host_id)
            ended = self.events.recent(1, kind=ENDED, host_id=host_id)
            if began and not (ended and ended[0]["id"] > began[0]["id"]):
                machine.since, machine.said = began[0]["ts"], True
                numbers = began[0]["numbers"] or {}
                machine.why = str(numbers.get("why") or "its card had slowed itself down")
                machine.tracks = {str(key): card_heat.taken_over(at, cfg) for key in numbers.get("card_keys") or ()}
        return machine

    def look(self, host_id: str, facts: Optional[dict[str, Any]], shares: Optional[str] = None) -> Optional[Episode]:
        """Take in one answer of a host's agent — None where it did not answer — and return the
        episode it begins, if it does. `shares`: what hosts of the operator's on one machine have in
        common (the machine's identity in the facts, D273), so that its cards are said once."""
        cfg = self.settings()
        cards = card_heat.cards_of(facts) if facts is not None else []
        if not cfg.enabled or not cards:
            if not cfg.enabled:
                self.machines.pop(host_id, None)
            elif host_id in self.machines:
                self.machines[host_id].cards = None
            return None
        at = self.clock() - card_heat.look_age_s(facts)
        machine = self._known(host_id, at, cfg)
        machine.shares = shares
        machine.cards = cards
        # A card that is not in this answer keeps its track: a look may miss one and find it again.
        for card in cards:
            machine.tracks[card.key] = card_heat.follow(machine.tracks.get(card.key, card_heat.Track()), card, at, cfg)
        present, many = {card.key for card in cards}, len(machine.tracks) > 2 * card_heat.MOST_CARDS
        machine.tracks = {key: track for key, track in machine.tracks.items()
                          if key in present or (not many and at - (track.looked_at or 0.0) < GONE_AFTER_S)}
        now_slowed = {key: track for key, track in machine.tracks.items() if track.slowed}
        if now_slowed and machine.since is None:
            return self._begin(host_id, machine, now_slowed, cfg)
        if machine.since is not None and not now_slowed:
            since, said = machine.since, machine.said
            machine.since, machine.why, machine.said = None, "", False
            if said:
                self.events.record(
                    ENDED, f"{host_id}: no card of its machine is held down by heat or its hardware any more",
                    numbers={"minutes": round((time.time() - since) / 60, 1)}, host_id=host_id)
        return None

    def _begin(self, host_id: str, machine: Machine, slowed: dict[str, card_heat.Track],
               cfg: SlowedCardsConfig) -> Optional[Episode]:
        worst = min(slowed.values(), key=lambda t: t.slowest.core_clock_mhz / t.slowest.core_clock_max_mhz)
        machine.since, machine.why = time.time(), "; ".join(worst.why)
        machine.said = not (machine.shares is not None and any(
            other is not machine and other.shares == machine.shares and other.since is not None
            for other in self.machines.values()))
        if not machine.said:
            return None  # another host on the same machine has said it
        return Episode(host_id, f"{worst.slowest.name} has slowed itself down: {machine.why}, counted over at "
                                f"least {cfg.for_minutes:g} minutes of work",
                       {**worst.slowest.figures(), "cards_slowed": len(slowed), "card_keys": sorted(slowed),
                        "why": machine.why})

    def view(self, host_id: str) -> Optional[dict[str, Any]]:
        """A host's cards for the control API: each one's figures as last said and what they were
        judged to be, and the machine's episode. None where its agent says nothing of them."""
        machine = self.machines.get(host_id)
        if machine is None or (machine.cards is None and machine.since is None):
            return None
        cards = []
        for card in machine.cards or []:
            track = machine.tracks.get(card.key, card_heat.Track())
            cards.append({**card.figures(), "judged": track.judgement.state, "reasons": list(track.judgement.reasons),
                          "slowed_count_s": round(track.level_s, 1)})
        return {"slowed": machine.since is not None, "slowed_since": machine.since,
                "slowed_why": machine.why or None, "cards": cards}
