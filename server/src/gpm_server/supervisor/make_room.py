"""Room made across the engines of one machine (D273).

Several hosts may share one machine — on a Mac, Ollama, whisper.cpp and the `pytorch` engine,
each with its own agent — and each engine unloads only its own models. A request one engine
refuses `does_not_fit` while another engine holds an idle model would stay refused for as long
as that model stays loaded. This is the supervisor's answer: it reads the refusals the router
keeps in the request log with their figures (D261), finds the other hosts on the refusing host's
machine by the identity their agents report, and asks those agents to unload idle `on_demand`
models — least recently used first — until the refused request's shortfall is covered.

Never the router (nothing slow on the request path, and the two never call each other); never a
pinned model, one serving a request, one loaded in the last `recently_loaded_s`, or one the pool
did not name for that host; at most one round per refusal, and one per machine per `cooldown_s`.
Nothing is deleted from disk: an unloaded model is loaded again by its engine on its next request.
"""

from __future__ import annotations

import dataclasses
import logging
import re
import time
from typing import Any, Awaitable, Callable, Iterable, Optional

from .. import refusal_figures

log = logging.getLogger("gpm.supervisor.make_room")

#: What an agent reports as its machine's identity: a hash, never the machine's own id.
MACHINE_ID = re.compile(r"^[0-9a-f]{16,64}$")
#: How far back the request log is read for when a model was last used.
LAST_USE_LOOKBACK_S = 7 * 86400.0
#: How many of the log's last rows the first look reads back over for a refusal before the start.
FIRST_LOOK_ROWS = 10_000
#: The most refusals one look reads; any more are read at the next.
REFUSALS_PER_LOOK = 50
#: A figure an unload's answer may say it counted instead of its engine's own (an Ollama agent,
#: D288), as the event says it.
COUNTED_FROM = {
    "footprint": "its runner's physical footprint",
    "disk": "its size on disk: its engine said less",
}


@dataclasses.dataclass(frozen=True)
class Refusal:
    """One `does_not_fit` refusal, as the request log keeps it."""

    row_id: int
    ts: float
    host_id: str
    tag: Optional[str]
    figures: dict[str, int]

    @property
    def shortfall(self) -> Optional[int]:
        return refusal_figures.shortfall(self.figures)


@dataclasses.dataclass(frozen=True)
class Candidate:
    """A model another host on the machine holds loaded, which may be asked to yield."""

    host_id: str
    tag: str
    #: What it holds in memory, as its engine last said; None where it did not.
    size_bytes: Optional[int]
    #: When it was last used — its last request through the pool, or its load where later.
    last_used: float


def ordered(candidates: Iterable[Candidate]) -> list[Candidate]:
    """Least recently used first; ties by host and tag, so the order is the same every time."""
    return sorted(candidates, key=lambda c: (c.last_used, c.host_id, c.tag))


def machine_of(host: Any) -> Optional[str]:
    """The identity a host's agent reports for its machine, where it reports one that reads as
    one and the machine's accelerator memory is one pool (unified memory, as on Apple silicon).
    None otherwise: such a host is never treated as sharing memory with another. On a machine
    with discrete cards, one engine on each, the same machine is not the same memory: unloading
    one card's models frees nothing on the other."""
    view = getattr(host, "agent", None)
    if view is None or not view.reachable or not isinstance(view.facts, dict):
        return None
    said = view.facts.get("machine_id")
    if not (isinstance(said, str) and MACHINE_ID.fullmatch(said)):
        return None
    cards = view.facts.get("accelerators")
    unified = isinstance(cards, list) and bool(cards) and all(
        isinstance(card, dict) and card.get("unified") is True for card in cards)
    return said if unified else None


def loaded_sizes(host: Any) -> dict[str, int]:
    """What each loaded model holds, as the host's engine said in its last facts."""
    engine = ((host.agent.facts or {}).get("engine") or {}) if host.agent is not None else {}
    found: dict[str, int] = {}
    for row in engine.get("models_loaded_sizes") or [] if isinstance(engine, dict) else []:
        if isinstance(row, dict) and isinstance(row.get("tag"), str):
            size = row.get("size_bytes")
            if type(size) is int and size > 0:
                found[row["tag"]] = size
    return found


def loaded_tags(host: Any) -> set[str]:
    """The models of the pool's set its agent says are loaded now."""
    report = (host.agent.models if host.agent is not None and host.agent.reachable else None) or {}
    return {m["tag"] for m in report.get("models") or []
            if isinstance(m, dict) and isinstance(m.get("tag"), str) and m.get("loaded") is True}


def _gb(amount: Optional[int]) -> str:
    return "an unknown amount" if amount is None else f"{amount / 1e9:.1f} GB"


def _ago(seconds: float) -> str:
    if seconds >= 5400:
        return f"{seconds / 3600:.1f} h"
    if seconds >= 90:
        return f"{seconds / 60:.0f} min"
    return f"{max(seconds, 0):.0f} s"


class RoomMaker:
    """The supervisor's rounds of making room. `hosts()` gives the configured hosts as the last
    pass left them; `unload(host, tag)` asks a host's agent and gives (status, answer)."""

    def __init__(
        self,
        *,
        db: Any,
        events: Any,
        settings: Callable[[], Any],
        hosts: Callable[[], dict[str, Any]],
        busy: Callable[[], dict[str, int]],
        unload: Callable[[Any, str], Awaitable[tuple[int, dict[str, Any]]]],
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.db, self.events, self.settings = db, events, settings
        self.hosts, self.busy, self.unload, self.clock = hosts, busy, unload, clock
        #: The last request-log row read; None until the first look.
        self.last_id: Optional[int] = None
        #: When the last round on each machine began.
        self.rounds_at: dict[str, float] = {}
        #: When each loaded model was first seen loaded, by host and tag (wall time).
        self.loaded_since: dict[tuple[str, str], float] = {}

    # --- what each pass tells it ---

    def note_loaded(self) -> None:
        """After each pass has asked the agents: when each model was first seen loaded, so one
        loaded a moment ago is never taken away again (a supervisor that has just started has
        seen everything loaded just now, which errs toward unloading nothing)."""
        now = self.clock()
        seen: dict[tuple[str, str], float] = {}
        for host_id, host in self.hosts().items():
            for tag in loaded_tags(host):
                seen[(host_id, tag)] = self.loaded_since.get((host_id, tag), now)
        self.loaded_since = seen

    # --- the refusals ---

    def new_refusals(self) -> list[Refusal]:
        """The `does_not_fit` refusals logged since the last look, oldest first. Each look reads only
        the rows written since the one before, by id — the log's own key — so it costs the same on
        a log of a million rows as on one of a hundred; the first reads back over the last
        `FIRST_LOOK_ROWS` alone, for a refusal of the moments before a start."""
        rows = self.db.query("SELECT MAX(id) AS last FROM request_log")
        top = int(rows[0]["last"] or 0) if rows else 0
        if self.last_id is None:
            since = self.clock() - self.settings().refusal_max_age_s
            found = self.db.query(
                "SELECT id, ts, host_id, model_served, detail FROM request_log "
                "WHERE id > ? AND id <= ? AND reason = 'does_not_fit' AND ts >= ? ORDER BY id LIMIT ?",
                (max(top - FIRST_LOOK_ROWS, 0), top, since, REFUSALS_PER_LOOK))
        else:
            found = self.db.query(
                "SELECT id, ts, host_id, model_served, detail FROM request_log "
                "WHERE id > ? AND id <= ? AND reason = 'does_not_fit' ORDER BY id LIMIT ?",
                (self.last_id, top, REFUSALS_PER_LOOK))
        # Up to the newest row read — or, where more refusals than one look takes were found, up to
        # the last of them, so the rest are read at the next look.
        self.last_id = int(found[-1]["id"]) if len(found) == REFUSALS_PER_LOOK else top
        return [Refusal(int(r["id"]), float(r["ts"]), r["host_id"], r["model_served"],
                        refusal_figures.read(r["detail"]))
                for r in found if r["host_id"]]

    async def look(self) -> list[dict[str, Any]]:
        """Read the new refusals and make room for each, as far as the limits allow. What was
        unloaded, as one record per model."""
        settings = self.settings()
        refusals = self.new_refusals()
        if not settings.enabled:
            return []
        unloaded: list[dict[str, Any]] = []
        for refusal in refusals:
            try:
                unloaded += await self.round(refusal)
            except Exception:  # noqa: BLE001 - one refusal's round must never stop the next
                log.exception("making room for the refusal in request %s failed", refusal.row_id)
        return unloaded

    # --- one round ---

    async def round(self, refusal: Refusal) -> list[dict[str, Any]]:
        settings, now = self.settings(), self.clock()
        if now - refusal.ts > settings.refusal_max_age_s:
            return []
        hosts = self.hosts()
        refused = hosts.get(refusal.host_id)
        machine = machine_of(refused) if refused is not None else None
        if machine is None:
            return []  # a host the pool rented, or whose agent names no machine: never shared
        shortfall = refusal.shortfall
        if shortfall is None:
            log.info("no room made for %s's refusal (request %s): it carries no memory figures",
                     refusal.host_id, refusal.row_id)
            return []
        if shortfall <= 0:
            log.info("no room made for %s's refusal (request %s): it was refused for its engine's own budget, "
                     "which no other engine's memory counts in, or its engine's own idle builds would make the room",
                     refusal.host_id, refusal.row_id)
            return []
        began = self.rounds_at.get(machine)
        if began is not None and now - began < settings.cooldown_s:
            log.info("no room made for %s's refusal (request %s): a round on its machine began %s ago, "
                     "within the %gs cool-down", refusal.host_id, refusal.row_id, _ago(now - began), settings.cooldown_s)
            return []
        # A host out of service among them (D306): what it still holds counts until its agent has
        # unloaded it, and nothing after — its agent's answers are read every pass, as any host's.
        siblings = {host_id: host for host_id, host in hosts.items()
                    if host_id != refusal.host_id and machine_of(host) == machine
                    and host.config.agent is not None and host.config.agent.manage_models
                    and not (host.config.disabled and not loaded_tags(host))}
        if not siblings:
            return []
        self.rounds_at[machine] = now
        candidates, skipped = self._candidates(siblings, now)
        when = time.strftime("%H:%M:%S", time.localtime(refusal.ts))
        why = (f"to make room on its machine for a request {refusal.host_id} refused at {when}"
               + (f" for {refusal.tag}" if refusal.tag else "") + f", {_gb(shortfall)} short")
        freed, unloaded = 0, []
        for candidate in candidates:
            if freed >= shortfall or len(unloaded) >= settings.max_unloads:
                break
            if self.busy().get(candidate.host_id, 0) > 0:
                # A request reached it since the candidates were chosen: an Ollama agent cannot see
                # the requests in a model, so the pool's own count is asked again before each.
                skipped.append(f"{candidate.tag} on {candidate.host_id} (its host began serving a request)")
                continue
            status, answer = await self.unload(siblings[candidate.host_id], candidate.tag)
            if status != 200:
                error = str(answer.get("error") or status)[:40]
                log.info("host %s did not unload %s %s: %s %s", candidate.host_id, candidate.tag, why, status, error)
                # Said with what was left loaded: an engine that cannot unload one model alone, say.
                skipped.append(f"{candidate.tag} on {candidate.host_id} (its agent refused: {error})")
                continue
            if answer.get("unloaded") is not True:
                continue  # no longer loaded: nothing given back
            given = answer.get("freed_bytes")
            amount = given if type(given) is int and given >= 0 else candidate.size_bytes
            freed += amount or 0
            # Which figure that is, where not its engine's own (an Ollama agent, D288).
            source = answer.get("freed_from") if type(given) is int else None
            source = source if isinstance(source, str) and source in COUNTED_FROM else None
            record = {"host_id": candidate.host_id, "tag": candidate.tag, "freed_bytes": amount,
                      **({"freed_from": source} if source else {}),
                      "refusal": refusal.row_id, "refused_host": refusal.host_id}
            unloaded.append(record)
            counted = f"{_gb(amount)}, {COUNTED_FROM[source]}" if source else _gb(amount)
            summary = (f"host {candidate.host_id}: unloaded {candidate.tag} ({counted}, last used "
                       f"{_ago(now - candidate.last_used)} ago) {why}")
            log.info(summary)
            self.events.record("model_unloaded_for_room", summary, host_id=candidate.host_id,
                               numbers={**record, "shortfall_bytes": shortfall})
        if freed < shortfall:
            left = f"; left loaded: {'; '.join(skipped)}" if skipped else ""
            summary = (f"host {refusal.host_id}: room not made on its machine for its refusal at {when}: "
                       f"{_gb(freed)} given back of {_gb(shortfall)} short{left}")
            log.info(summary)
            self.events.record("room_not_made", summary, host_id=refusal.host_id,
                               numbers={"refusal": refusal.row_id, "freed_bytes": freed, "shortfall_bytes": shortfall})
        return unloaded

    def _candidates(self, siblings: dict[str, Any], now: float) -> tuple[list[Candidate], list[str]]:
        """Each loaded on-demand model of the pool's on the machine's other hosts that may yield,
        least recently used first; and why each other loaded model may not, in words."""
        busy = self.busy()
        last_used = self._last_used(siblings)
        recent = self.settings().recently_loaded_s
        found, skipped = [], []
        for host_id, host in sorted(siblings.items()):
            sizes = loaded_sizes(host)
            for tag in sorted(loaded_tags(host)):
                if host.residency_of(tag) != "on_demand":
                    out = "; its host is out of service, whose agent gives back what it can unload" if host.config.disabled else ""
                    skipped.append(f"{tag} on {host_id} (pinned{out})")
                    continue
                if busy.get(host_id, 0) > 0:
                    skipped.append(f"{tag} on {host_id} (its host is serving a request)")
                    continue
                since = self.loaded_since.get((host_id, tag), now)
                if now - since < recent:
                    skipped.append(f"{tag} on {host_id} (loaded {_ago(now - since)} ago)")
                    continue
                found.append(Candidate(host_id, tag, sizes.get(tag), max(last_used.get((host_id, tag), 0.0), since)))
        return ordered(found), skipped

    def _last_used(self, siblings: dict[str, Any]) -> dict[tuple[str, str], float]:
        """When each model of these hosts last served a request through the pool."""
        marks = ", ".join("?" for _ in siblings)
        rows = self.db.query(
            f"SELECT host_id, model_served, MAX(ts) AS last FROM request_log WHERE host_id IN ({marks}) "
            "AND ts >= ? AND model_served IS NOT NULL GROUP BY host_id, model_served",
            (*sorted(siblings), self.clock() - LAST_USE_LOOKBACK_S))
        return {(r["host_id"], r["model_served"]): float(r["last"]) for r in rows}
