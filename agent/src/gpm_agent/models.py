"""Making this machine hold the pool's model set (docs/spec/host-agent.md §4).

Level-triggered: the pool sends the whole desired state every pass, and this module works
toward it in the background — one pull at a time — and answers at once with where things
stand. Nothing here remembers the pool's set between restarts; the next pass says it all again.
What it remembers is its own doing: the pins it set and the models it fetched — and whether the
pool took this host out of service, so that neither a restart of the agent nor its own keeper
starts an engine with a model before the pool says it is back (D306).

What it will not do is as much the design as what it will: pull anything but a syntactically
plain tag, pull past the owner's free-disk floor, delete what the pool still requires, delete
on its own anything but a model it fetched itself (D289), or delete at all where the machine's
owner said no. Out of service it fetches, loads and deletes nothing: it gives back the memory of
every model of the set, and keeps each on disk.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

import httpx

from . import modelhub
from .engines import SIZE_FROM as FREED_FROM
from .engines import EngineBusy, EngineRefused, OllamaFacts, UnloadRefused, cloud_tag

log = logging.getLogger("gpm_agent")

#: A model tag: a name, optionally namespaced, optionally versioned. Never a URL, a path with
#: dots leading out of anywhere, or anything with a scheme — those are refused before the
#: engine ever sees them.
_TAG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)*(:[A-Za-z0-9][A-Za-z0-9._-]*)?$")
#: How long a model that failed — to be fetched, held, or started — is left before another
#: attempt: half a minute, then twice as long after each failure in a row, up to ten minutes, for
#: as long as the pool asks for it. A cause put right meanwhile — a folder's permissions repaired,
#: disk freed, the network back — is found at the next attempt, with no restart of anything.
RETRY_FIRST_S = 30.0
RETRY_MOST_S = 600.0
#: How long a model this agent fetched must have been out of every set the pool sent before it is
#: deleted (D289): a set that shrinks for a while by no one's choice — a probe of the cards that
#: failed during a driver fault, so a build for them was resolved away, or a change undone — deletes
#: nothing. Counted afresh from each start of the agent, which only ever waits longer.
DELETE_AFTER_S = 600.0


@dataclasses.dataclass
class Failure:
    """A model's failures in a row: when the last was, what it said, how many, and the wait."""

    at: float
    why: str
    attempts: int
    wait_s: float


class Refused(Exception):
    def __init__(self, status: int, error: str, detail: str):
        super().__init__(detail)
        self.status, self.error, self.detail = status, error, detail


def valid_tag(tag: Any) -> bool:
    return isinstance(tag, str) and len(tag) <= 200 and ".." not in tag and bool(_TAG.match(tag))


@dataclasses.dataclass
class Desired:
    tags: tuple[str, ...] = ()
    residency: str = "on_demand"
    #: The builds held otherwise than `residency` says, by tag (D272).
    residency_of: dict[str, str] = dataclasses.field(default_factory=dict)

    def pinned(self, tag: str) -> bool:
        """Whether the pool holds this build pinned: as its own residency says, else the set's."""
        return self.residency_of.get(tag, self.residency) == "pinned"


class ModelWork:
    def __init__(
        self,
        engine: OllamaFacts,
        client: httpx.AsyncClient,
        *,
        free_disk_bytes: Callable[[], Optional[int]],
        min_free_disk_gb: float,
        allow_delete: bool,
        state_path: Optional[Path] = None,
        before_pass: Optional[Callable[[], Awaitable[None]]] = None,
        clock: Callable[[], float] = time.monotonic,
        pull_lock: Optional[asyncio.Lock] = None,
        models_path: Optional[str] = None,
        on_return: Optional[Callable[[], None]] = None,
        before_return: Optional[Callable[[], Awaitable[None]]] = None,
    ):
        self.engine, self.client = engine, client
        #: Called when the pool returns this host to service (D306): for an engine this agent runs,
        #: its server is then started at once, whatever wait an earlier failed start left.
        self.on_return = on_return
        #: Run as a return begins, in place of `before_pass`: the keeper's look, begun afresh once any
        #: look in flight has ended — that one decided on the host as it was out of service.
        self.before_return = before_return
        #: Where this engine's models are kept, as its settings say it: written into the state file
        #: with what it holds, so a later start can tell an engine whose models were kept elsewhere
        #: (`engine_state.refuse_a_moved_store`, D298).
        self.models_path = models_path
        #: Held through each pull, from its look at the disk floor to its end: the machine's, shared
        #: by every engine this agent runs, so one pull runs at a time on the machine and each finds
        #: the floor as the one before left it (D214 (5)). Its own where nothing shares one.
        self.pull_lock = pull_lock if pull_lock is not None else asyncio.Lock()
        #: When failures happened and their waits end — a test's own clock, never the loop's.
        self.clock = clock
        #: Run at the start of every pass: for an engine this agent runs itself (D150), starting
        #: its server again if it has stopped, so the pass finds an engine to work with.
        self.before_pass = before_pass
        self.free_disk_bytes = free_disk_bytes
        self.floor_bytes = int(min_free_disk_gb * 1e9)
        self.allow_delete = allow_delete
        self.desired = Desired()
        self.pulling: Optional[dict[str, Any]] = None
        self.errors: dict[str, Failure] = {}
        #: The builds on disk the engine holds back while it moves to a version that serves them, as
        #: the pass last read it (`models_waiting`, D367): not loaded meanwhile.
        self.waiting: frozenset[str] = frozenset()
        #: Tags this process pinned. Only these are ever released: a model the machine's owner
        #: pinned for their own reasons is not the pool's to unpin.
        #: Remembered across the agent's own restarts, in a file beside its settings — or the
        #: agent would forget what it pinned and never release it.
        self.state_path = state_path
        remembered = self._read_state()
        self.pinned_by_agent: set[str] = remembered.get("pinned_by_agent", set())
        #: Tags this agent fetched onto this machine itself — pulled, or received from the pool —
        #: for an engine that keeps the record (`records_what_it_fetched`, D289). Only these are
        #: ever deleted without an operator asking, once the pool's set no longer names them: a
        #: model already on disk when the pool first named it, or one the machine's owner fetched
        #: by hand, is never in it. Remembered in the same file, so a restart forgets nothing; a
        #: model fetched before this record existed (gpm-agent 0.50.0) is not in it either.
        self.fetched_by_agent: set[str] = remembered.get("fetched_by_agent", set())
        #: Whether this agent has read NVIDIA cards on this machine (D289 (7)): a look that finds the
        #: driver and cannot read them is then a fault, said as `cards_unread` — not a machine with no
        #: card, as one with the driver installed and no card ever read may be. Remembered too.
        self.cards_read: bool = remembered.get("cards_read") is True
        #: The same of AMD cards (D302), remembered apart: a machine may hold cards of both makes,
        #: and one make's driver with no card of it ever read here is no fault.
        self.amd_cards_read: bool = remembered.get("amd_cards_read") is True
        #: Why the last automatic deletion of a model failed, by tag: shown with it, and logged
        #: once rather than on every pass that tries again.
        self.delete_errors: dict[str, str] = {}
        #: Since when each fetched model has been out of every set the pool sent, by this clock:
        #: deleted only `DELETE_AFTER_S` later. Kept in memory alone — a restart starts the wait again.
        self._out_of_set_since: dict[str, float] = {}
        #: Whether the pool took this host out of service (D306): every model of its set is then
        #: unloaded and kept on disk, nothing is fetched, loaded or deleted, and the engine's keeper
        #: starts no server with a model. Remembered in the state file — an agent restarted meanwhile
        #: starts no engine with a model before the pool says the host is back.
        self.out_of_service: bool = remembered.get("out_of_service") is True
        #: Why each model of the set still loaded could not be unloaded, while out of service: held
        #: for ever by the machine's owner, an engine its owner runs, a failure.
        self.left_loaded: dict[str, str] = {}
        #: Why the last give-back found nothing to stop, where its engine said: a container with no
        #: Docker running here (D308).
        self.nothing_to_stop: Optional[str] = None
        #: Whether a give-back has run to its end since the host was taken out of service: until it
        #: has, nothing loaded is not memory given back — a server still starting holds the card
        #: before it says it serves anything.
        self._given_back = False
        #: Why the state file does not say what this agent holds now — out of service or not — where
        #: it could not be written (a full disk): the change is taken all the same, and said until a
        #: write succeeds (D306).
        self.state_not_written: Optional[str] = None
        told = getattr(engine, "set_out_of_service", None)
        if told is not None:
            told(self.out_of_service)
        self._task: Optional[asyncio.Task[None]] = None
        #: The one load allowed in flight, running beside the next download (D83).
        self._loading: Optional[asyncio.Task[None]] = None
        #: Giving the memory back, out of service: beside a download in flight, never behind it.
        self._giving_back: Optional[asyncio.Task[None]] = None
        #: Taking it again, returned to service: beside a download in flight, never behind it.
        self._returning: Optional[asyncio.Task[None]] = None

    def _read_state(self) -> dict[str, Any]:
        """The pins this agent set, the models it fetched and whether it has read NVIDIA cards here,
        and AMD cards, as last written. Unreadable, or of the wrong shape: forgotten — which errs toward leaving
        models loaded, and on disk."""
        if self.state_path is None:
            return {}
        try:
            said = json.loads(self.state_path.read_text())
        except (OSError, ValueError):
            return {}
        valid = getattr(self.engine, "valid_tag", None) or valid_tag
        found: dict[str, Any] = {}
        for key in ("pinned_by_agent", "fetched_by_agent"):
            tags = said.get(key) if isinstance(said, dict) else None
            found[key] = {tag for tag in tags if valid(tag)} if isinstance(tags, list) else set()
        found["cards_read"] = isinstance(said, dict) and said.get("cards_read") is True
        found["amd_cards_read"] = isinstance(said, dict) and said.get("amd_cards_read") is True
        found["out_of_service"] = isinstance(said, dict) and said.get("out_of_service") is True
        return found

    def _remember(self) -> None:
        """Write the state file — and where it cannot be written (a full disk), go on all the same:
        what changed is taken, and said in `state_not_written` until a write succeeds (D306). An agent
        restarted before then reads the file's older word, which the pool's next set corrects; a pin or
        a fetch it forgets errs toward leaving a model loaded, and on disk."""
        try:
            self._write_state()
        except OSError as exc:
            why = str(exc) or type(exc).__name__
            if why != self.state_not_written:
                log.warning("could not write the state file; what changed is taken all the same, and written once "
                            "it can be: %s", why)
            self.state_not_written = why

    def _write_state(self) -> None:
        if self.state_path is None:
            return
        draft = self.state_path.with_name(self.state_path.name + ".new")
        descriptor = os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        body: dict[str, Any] = {"pinned_by_agent": sorted(self.pinned_by_agent),
                                "fetched_by_agent": sorted(self.fetched_by_agent),
                                "cards_read": self.cards_read, "amd_cards_read": self.amd_cards_read}
        if self.models_path is not None:
            body["models_path"] = self.models_path
        if self.out_of_service:
            # Said only while it is so: a file of a host in service reads as it always did.
            body["out_of_service"] = True
        with os.fdopen(descriptor, "w") as handle:
            json.dump(body, handle)
        os.replace(draft, self.state_path)
        self.state_not_written = None

    def note_cards_read(self) -> None:
        """This agent has read NVIDIA cards on this machine: remembered, once (D289 (7))."""
        if not self.cards_read:
            self.cards_read = True
            self._remember()

    def note_amd_cards_read(self) -> None:
        """This agent has read AMD cards on this machine: remembered, once (D302)."""
        if not self.amd_cards_read:
            self.amd_cards_read = True
            self._remember()

    def _keeps_record(self) -> bool:
        """Whether this engine's models are recorded as fetched, and deleted from that record."""
        return bool(getattr(self.engine, "records_what_it_fetched", False))

    def _fetched(self, tag: str) -> Optional[bool]:
        """Whether this agent fetched `tag` itself: by its record, or by the engine's own mark
        (`made_here`: the `pytorch` engine's marker file, D216 (2)) — None for an engine that keeps
        neither."""
        if self._keeps_record():
            return tag in self.fetched_by_agent
        made_here = getattr(self.engine, "made_here", None)
        return bool(made_here(tag)) if made_here is not None else None

    def _deletes_what_it_fetched(self) -> bool:
        """Whether a model this agent fetched is deleted once the pool's set no longer names it:
        by this module from its record, or by the engine itself (`pytorch`, D216 (2)) — never where
        the machine's owner set `allow_delete: false`."""
        return self.allow_delete and (self._keeps_record() or bool(getattr(self.engine, "removes_its_own", False)))

    def note_received(self, tag: str) -> None:
        """A file the pool sent this agent (D182), kept as `tag`: fetched by this agent, as a pull is."""
        if self._keeps_record() and tag not in self.fetched_by_agent:
            self.fetched_by_agent.add(tag)
            self._remember()
            self._note_out_of_set()

    def _note_out_of_set(self) -> None:
        """Start the wait of each fetched model the set leaves out, and end it for each the set names
        again — at every set the pool sends, so one that comes back between two passes is seen.
        Out of service (D306) nothing is deleted, and no wait runs: one the set leaves out meanwhile
        begins its wait when the host returns, as it did when such a host was sent no set."""
        if self.out_of_service:
            self._out_of_set_since.clear()
            return
        now, wanted = self.clock(), set(self.desired.tags)
        for tag in [t for t in self._out_of_set_since if t in wanted or t not in self.fetched_by_agent]:
            del self._out_of_set_since[tag]
        for tag in self.fetched_by_agent - wanted:
            self._out_of_set_since.setdefault(tag, now)

    def _delete_in(self, tag: str) -> Optional[int]:
        """Seconds until a fetched model out of the set may be deleted — 0 once its wait is over."""
        since = self._out_of_set_since.get(tag)
        return None if since is None else max(0, int(since + DELETE_AFTER_S - self.clock()))

    # --- what the pool asks ---

    async def apply(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise Refused(400, "bad_request", "the desired state must be an object")
        tags, residency = body.get("tags"), body.get("residency")
        valid = getattr(self.engine, "valid_tag", None) or valid_tag
        if not isinstance(tags, list) or not all(valid(tag) for tag in tags):
            raise Refused(400, "bad_tag", "every tag must be a plain model tag: no URL, no path, no scheme")
        cloud = sorted({tag for tag in tags if cloud_tag(tag)})
        if cloud:
            # Ollama's cloud bills the account this machine's Ollama may be signed in to, which no
            # budget of the pool's counts; the pool reaches it as a hosted API instead (D168).
            raise Refused(400, "cloud_tag", f"{', '.join(cloud)} would be served by Ollama's cloud, not this "
                          "machine; this agent holds only models on its own disk")
        if residency not in ("pinned", "on_demand"):
            raise Refused(400, "bad_residency", "residency must be pinned or on_demand")
        out_of_service = body.get("out_of_service", False)
        if not isinstance(out_of_service, bool):
            raise Refused(400, "bad_request", "out_of_service is true or false")
        residency_of = body.get("residency_of") or {}
        if not isinstance(residency_of, dict) or not all(
                tag in tags and said in ("pinned", "on_demand") for tag, said in residency_of.items()):
            raise Refused(400, "bad_residency", "residency_of names builds of the desired set, each pinned or on_demand")
        if getattr(self.engine, "serves_one_model", False) and len(set(tags)) > 1:
            # Holding each in turn would restart its server on every pass, serving none for long.
            raise Refused(
                400, "one_model_only",
                f"{self.engine.name} serves one model at a time, and the desired set names "
                f"{len(set(tags))}: {', '.join(sorted(set(tags)))}",
            )
        specs = body.get("specs") or {}
        if not isinstance(specs, dict):
            raise Refused(400, "bad_specs", "specs are an object of each build's tag to its declarations")
        checker = getattr(self.engine, "checked_spec", None)
        if specs and checker is None:
            raise Refused(400, "bad_specs", f"{self.engine.name} takes no declarations for its builds")
        unknown = sorted(set(specs) - set(tags))
        if unknown:
            raise Refused(400, "bad_specs", f"declarations for builds not in the desired set: {', '.join(unknown[:5])}")
        if checker is not None:
            # A trained model's declarations (D179): data the engine checks — never a path, URL or command.
            try:
                self.engine.set_specs({tag: checker(tag, said) for tag, said in specs.items()})
            except ValueError as exc:
                raise Refused(400, "bad_specs", str(exc)) from exc
        self.desired = Desired(tuple(sorted(set(tags))), residency,
                               {tag: said for tag, said in residency_of.items() if said != residency})
        returned = False
        flipped = out_of_service != self.out_of_service
        if flipped:
            self.out_of_service = out_of_service
            log.info("the pool %s", "took this host out of service: every model of its set is unloaded and kept on "
                     "disk until it returns" if out_of_service else "returned this host to service")
            self.left_loaded = {}
            self.nothing_to_stop = None
            self._given_back = False
            returned = not out_of_service
            if not out_of_service:
                # Returned: an operator's act, so the set is held again at once — every wait an
                # earlier failure left starts afresh, and the engine's server, stopped or gone for
                # whatever reason, is started by this pass rather than after it.
                self.errors.clear()
                if self.on_return is not None:
                    self.on_return()
        if flipped or self.state_not_written is not None:
            # Taken whether or not it is written: a full disk must not keep a host out of service, nor
            # in it. Tried again at every set until it is; an agent restarted meanwhile reads the
            # file's older word, which the pool's next set — the word sent at every pass — corrects.
            self._remember()
        told_out = getattr(self.engine, "set_out_of_service", None)
        if told_out is not None:
            told_out(out_of_service)
        self._note_out_of_set()
        told = getattr(self.engine, "set_residency", None)
        if told is not None:
            # An engine whose server loads on request serves under either (D216), each build as
            # its own residency says (D272).
            told(residency, dict(self.desired.residency_of))
        if out_of_service:
            # The memory back at once — beside a download in flight, which is left to finish.
            if self._giving_back is None or self._giving_back.done():
                self._giving_back = asyncio.create_task(self._give_back(self._returning),
                                                        name="gpm-agent:out-of-service")
        else:
            if returned:
                # The engine and what is on disk taken again at once — beside a pass of before
                # still fetching, which may take hours, never behind it (D306).
                self._returning = asyncio.create_task(self._bring_back(self._giving_back, self._returning),
                                                      name="gpm-agent:return")
            if self._task is None or self._task.done():
                self._task = asyncio.create_task(self._work(), name="gpm-agent:models")
        return await self.snapshot()

    async def delete(self, body: Any) -> dict[str, Any]:
        tag = body.get("tag") if isinstance(body, dict) else None
        if not (getattr(self.engine, "valid_tag", None) or valid_tag)(tag):
            raise Refused(400, "bad_tag", "name one plain model tag to delete")
        if not self.allow_delete:
            raise Refused(403, "owner_forbids_delete", "this machine's owner has set allow_delete: false; the pool cannot change that")
        if tag in self.desired.tags:
            raise Refused(409, "model_required", f"{tag} is in the model set the pool requires here; remove it from the pool first")
        if self.pulling and self.pulling["tag"] == tag:
            raise Refused(409, "model_busy", f"{tag} is being pulled right now")
        state = await self.engine.describe(self.client)
        if tag not in {m["tag"] for m in state.get("models_on_disk", [])}:
            raise Refused(404, "not_on_disk", f"{tag} is not on this machine")
        try:
            await self.engine.delete(self.client, tag)
        except (EngineRefused, httpx.HTTPError) as exc:
            raise Refused(502, "engine_refused", str(exc)) from exc
        self.pinned_by_agent.discard(tag)
        self.fetched_by_agent.discard(tag)
        self.delete_errors.pop(tag, None)
        self._remember()
        return await self.snapshot()

    async def unload(self, body: Any) -> dict[str, Any]:
        """Unload one idle model, to give its memory back to the machine (D274): only a build the
        pool named for this machine, held on demand, serving no request — and nothing deleted from
        disk. Its engine loads it again on its next request, as it would after its own eviction."""
        tag = body.get("tag") if isinstance(body, dict) else None
        if not isinstance(body, dict) or set(body) != {"tag"} or not (
                getattr(self.engine, "valid_tag", None) or valid_tag)(tag):
            raise Refused(400, "bad_tag", "name one plain model tag to unload, and nothing else")
        if tag not in self.desired.tags:
            raise Refused(404, "not_in_set", f"{tag} is not in the model set the pool asked this machine to hold; "
                          "only those are the pool's to unload")
        unloader = getattr(self.engine, "unload", None)
        if unloader is None:
            raise Refused(409, "cannot_unload_alone", getattr(
                self.engine, "unload_refusal", f"{self.engine.name} cannot unload one model on its own"))
        if self.desired.pinned(tag) or tag in self.pinned_by_agent:
            raise Refused(409, "model_pinned", f"{tag} is held pinned here; only a model held on demand is unloaded")
        if (self.pulling and self.pulling["tag"] == tag) or (self._loading is not None and not self._loading.done()):
            raise Refused(409, "model_busy", f"{tag} cannot be unloaded while this agent fetches or loads a model")
        try:
            done = await unloader(self.client, tag)
        except UnloadRefused as no:
            raise Refused(409, no.error, str(no)) from no
        except (EngineRefused, httpx.HTTPError) as exc:
            raise Refused(502, "engine_refused", str(exc) or type(exc).__name__) from exc
        return {"tag": tag, "unloaded": bool(done.get("unloaded")), "freed_bytes": done.get("freed_bytes"),
                # Which figure that is, where the engine's own may be short (Ollama, D288).
                **({"freed_from": done["freed_from"]} if done.get("freed_from") in FREED_FROM else {}),
                **({"detail": str(done["detail"])[:300]} if done.get("detail") else {})}

    async def snapshot(self) -> dict[str, Any]:
        state = await self.engine.describe(self.client)
        on_disk = {m["tag"]: m.get("size_bytes") for m in state.get("models_on_disk", [])}
        # What a build takes besides text, where its engine says from its files (D143, D282) — and,
        # beside it, that it draws without guidance (D326).
        takes = {m["tag"]: list(m["inputs"]) for m in state.get("models_on_disk", []) if isinstance(m.get("inputs"), list)}
        unguided = {m["tag"] for m in state.get("models_on_disk", [])
                    if m.get("unguided") is True and m["tag"] in takes}
        # And, loaded, whether a clip's build decodes in tiles (D377).
        tiles = {m["tag"]: m["decode_in_tiles"] for m in state.get("models_on_disk", [])
                 if isinstance(m.get("decode_in_tiles"), bool) and m["tag"] in takes}
        loaded = set(state.get("models_loaded", []))
        failed = state.get("models_failed") or {}
        # On disk and held back while the engine moves to a version that serves it
        # (D367): reported not on disk, so no pool — an older one too — routes to it.
        waiting = {tag: str(words)[:500] for tag, words in (state.get("models_waiting") or {}).items()
                   if isinstance(tag, str)} if isinstance(state.get("models_waiting"), dict) else {}
        # Started and still on its way (vLLM's start takes minutes): not waiting for a start.
        loading = set(state.get("models_loading") or [])
        restarts = bool(getattr(self.engine, "loads_by_restart", False))

        def fetched(tag: str) -> dict[str, Any]:
            known = self._fetched(tag)
            return {} if known is None else {"fetched_by_agent": known}

        return {
            "engine_answers": bool(state.get("answers")),
            # Said back, so the pool tells an agent that gives memory back out of service (D306) from
            # one older, which keeps its models loaded.
            "out_of_service": self.out_of_service,
            # Why the state file does not say what it holds now, where it could not be written.
            **({"state_not_written": self.state_not_written} if self.state_not_written else {}),
            # Out of service, whether its memory has been given back once since: until then, a model
            # not loaded may be one whose server is still starting.
            **({"given_back": self._given_back} if self.out_of_service else {}),
            # Why a model of the set is still loaded out of service, where it could not be unloaded.
            **({"left_loaded": dict(self.left_loaded)} if self.out_of_service and self.left_loaded else {}),
            # Why nothing was there to stop, where the engine said: Docker not running here.
            **({"nothing_to_stop": self.nothing_to_stop} if self.out_of_service and self.nothing_to_stop else {}),
            # An engine that serves only what it was started with picks up a downloaded model
            # when it is started again (D97). The pool reads this and asks for the restart.
            "loads_by_restart": restarts,
            # Whether a model this agent fetched itself is deleted once the pool's set no longer
            # names it (D289) — false where the machine's owner set `allow_delete: false`, or for an
            # engine whose agent does not (a container build). A model it did not fetch never is.
            "deletes_what_it_fetched": self._deletes_what_it_fetched(),
            # How long such a model is out of every set before it is deleted: 0 where its engine
            # removes its own at once (`pytorch`, D216 (2)).
            "deletes_after_s": DELETE_AFTER_S if self._keeps_record() else 0,
            "residency": self.desired.residency,
            "residency_of": dict(self.desired.residency_of),
            "busy": any(
                task is not None and not task.done()
                for task in (self._task, self._loading, self._giving_back, self._returning)
            ),
            "free_disk_bytes": self.free_disk_bytes(),
            "min_free_disk_bytes": self.floor_bytes,
            "models": [
                {
                    "tag": tag,
                    "on_disk": tag in on_disk and tag not in waiting,
                    "size_bytes": on_disk.get(tag),
                    "loaded": tag in loaded,
                    "residency": "pinned" if self.desired.pinned(tag) else "on_demand",
                    "pinned_by_agent": tag in self.pinned_by_agent,
                    # `hub_busy`: waiting out the hub's rate limit, not a slow download (D395).
                    "pulling": ({**self.pulling, **({"hub_busy": True} if modelhub.hub_busy() else {})}
                                if self.pulling and self.pulling["tag"] == tag else None),
                    # Downloaded, and waiting for the engine to be started with it — the normal
                    # state of such an engine between its fetch and its restart, not a failure.
                    "awaiting_restart": (
                        restarts and tag in on_disk and tag not in loaded and tag not in failed and tag not in loading
                    ),
                    "error": self.errors[tag].why if tag in self.errors else failed.get(tag),
                    # How many attempts in a row have failed, and when the next is — so a failure
                    # being tried again is told from one given up on.
                    "attempts": self.errors[tag].attempts if tag in self.errors else 0,
                    "retry_in_s": self._retry_in(tag),
                    # Why it is held back, and that it ends by itself: the engine is moving to a
                    # version that serves it (D367).
                    **({"waiting": waiting[tag]} if tag in waiting else {}),
                    **({"inputs": takes[tag]} if tag in takes else {}),
                    **({"unguided": True} if tag in unguided else {}),
                    **({"decode_in_tiles": tiles[tag]} if tag in tiles else {}),
                    # Whether this agent fetched it itself: deleted once the pool's set no longer
                    # names it, where `deletes_what_it_fetched` (D289).
                    **fetched(tag),
                }
                for tag in self.desired.tags
            ],
            # On disk, named by no pool configuration this agent has been sent. One this agent
            # fetched itself is deleted once nothing holds it loaded (D289); any other is listed and
            # never touched — deleting one is an operator's explicit act (D40).
            "surplus": [
                {"tag": tag, "size_bytes": size, "loaded": tag in loaded, **fetched(tag),
                 # Seconds until it may be deleted, while it waits out its time out of the set.
                 **({"delete_in_s": self._delete_in(tag)}
                    if self._deletes_what_it_fetched() and self._delete_in(tag) is not None else {}),
                 **({"delete_error": self.delete_errors[tag]} if tag in self.delete_errors else {})}
                for tag, size in sorted(on_disk.items())
                if tag not in self.desired.tags
            ],
        }

    # --- working toward it ---

    async def _work(self) -> None:
        if self._giving_back is not None and not self._giving_back.done():
            # Returned to service while its memory was still being given back: that ends first, so
            # nothing it stops is what this pass starts. A return's own loads run beside this pass,
            # one at a time with its own (`_load`), so its downloads do not wait for them (D83).
            with contextlib.suppress(Exception):
                await asyncio.shield(self._giving_back)
        if self.before_pass is not None:
            await self.before_pass()
        state = await self.engine.describe(self.client)
        fetches_alone = bool(getattr(self.engine, "fetches_without_engine", False))
        if not state.get("answers") and not fetches_alone:
            return
        on_disk = {m["tag"] for m in state.get("models_on_disk", [])}
        loaded = set(state.get("models_loaded", []))
        said_waiting = state.get("models_waiting")
        self.waiting = frozenset(said_waiting) if isinstance(said_waiting, dict) else frozenset()
        for tag in self.waiting:
            # A failure from before it was held back — its load on the set without its package — no
            # longer says why it is not served, and is not waited out once the set that pins it runs.
            self.errors.pop(tag, None)
        # First, so a model that left the set gives its disk back before the next is fetched.
        await self._delete_what_left(state)

        if getattr(self.engine, "loads_by_restart", False):
            # Fetch, and nothing more (D97). Such an engine cannot be asked to load a model while
            # it runs — it serves what it was started with — so "holding" is not something this
            # agent does to it. Trying would only record a refusal the pool would read as a
            # failed host, which is how a machine with every model safely downloaded used to be
            # destroyed. The pool sees what is on disk and asks for the engine to be restarted.
            for tag in self.desired.tags:
                if self.out_of_service:
                    return  # taken out of service meanwhile (D306): nothing more is fetched
                if tag not in on_disk and self._may_retry(tag):
                    await self._pull(tag)
            return

        def wants_loading(tag: str) -> bool:
            return self._wants_loading(tag, on_disk, loaded)

        # Loaded the moment its own download finishes, **while the next one downloads** (D57,
        # completed by D83). Awaiting the load inline was the half that was missing: the
        # accelerator stopped idling through the last phase, but the network then idled through
        # every load instead — about a minute per large model, on a host that is billing.
        #
        # One load at a time. Two large models loading together contend for accelerator memory,
        # which is the one way this could cost more than it saves; the download it overlaps
        # costs nothing but disk.
        sent_by_pool = getattr(self.engine, "sent_by_pool", lambda tag: False)
        for tag in self.desired.tags:
            if self.out_of_service:
                break  # taken out of service meanwhile (D306): nothing more is fetched or loaded
            if tag not in on_disk and sent_by_pool(tag):
                continue  # the pool sends it (D182): waited for, never fetched, never a failure
            if tag not in on_disk and self._may_retry(tag):
                if not await self._pull(tag):
                    continue
                on_disk.add(tag)
            if wants_loading(tag) and (self._loading is None or self._loading.done()):
                self._loading = asyncio.create_task(
                    self._hold(tag, pinned=True), name=f"gpm-agent:load:{tag}"
                )

        # The downloads are done; finish the loads here rather than leave them to later passes.
        # A pass that ended with models still to load would need one poll per model — fifteen
        # seconds each in a live pool — and preparation would come out *slower* than the
        # sequential version this replaces.
        if self._loading is not None and not self._loading.done():
            await self._loading
        for tag in self.desired.tags:
            if wants_loading(tag) and tag not in self.pinned_by_agent:
                await self._load(tag)
        if self.out_of_service:
            return  # what is loaded is given back by `_give_back`, beside this (D306)
        # What is loaded now, not at the start of the pass: the loads above changed it, and the
        # set may have changed while they waited — a tag pinned meanwhile and already gone from
        # the set must be released below, not dropped as stale.
        state = await self.engine.describe(self.client)
        if not state.get("answers") and not fetches_alone:
            return  # an engine gone quiet says nothing about what it holds: left for the next pass
        loaded = set(state.get("models_loaded", []))
        # Where one server per card holds the models (D192), a model is loaded only once every one
        # holds it — but any one that holds it is holding a pin of this agent's, and releasing goes
        # by those.
        held_anywhere = loaded | set(state.get("models_loaded_anywhere") or [])
        # A pin does not outlive the engine: a remembered tag that is no longer loaded was
        # unpinned by an engine restart, and is not this agent's to release any more.
        stale = {tag for tag in self.pinned_by_agent if tag not in held_anywhere and tag not in self.desired.tags}
        if stale:
            self.pinned_by_agent -= stale
            self._remember()
        # Release what this agent pinned and should no longer hold: every build held on demand
        # (D272), and anything that left the set. Only if loaded — releasing loads.
        for tag in sorted(self.pinned_by_agent):
            if self.out_of_service:
                return  # taken out of service meanwhile: `_give_back` has it
            if not self.desired.pinned(tag) or tag not in self.desired.tags:
                if tag in held_anywhere:
                    await self._hold(tag, pinned=False)
                self.pinned_by_agent.discard(tag)
                self._remember()
        await self._keep_only_the_set()
        # Again, now that what left the set was released and its server stopped: what is no longer
        # loaded goes in this pass rather than the next.
        await self._delete_what_left()

    def _wants_loading(self, tag: str, on_disk: set[str], loaded: set[str]) -> bool:
        """Whether `tag` is to be loaded now: held pinned, on disk, not held back by its engine
        (D367), not loaded under this agent's pin, not waiting out a failure — and never
        out of service (D306)."""
        return (
            not self.out_of_service
            and self.desired.pinned(tag)
            and tag in on_disk
            and tag not in self.waiting
            and not (tag in loaded and tag in self.pinned_by_agent)
            and self._may_retry(tag)
        )

    async def _keep_only_the_set(self) -> None:
        """An engine whose server this agent starts (D148) is held to the set by what it runs, not
        by this agent's pins: a server still starting, or left running silent, is pinned by no one,
        and would otherwise keep running once its model left the set."""
        keep_only = getattr(self.engine, "keep_only", None)
        if keep_only is None or self.out_of_service:
            return  # out of service, `_give_back` holds it to none
        # One whose server loads a model on its first request (`loads_on_request`, D216) keeps
        # serving the set under `on_demand` too; any other serves nothing it was not told to hold.
        serves_on_request = bool(getattr(self.engine, "loads_on_request", False))
        try:
            await keep_only(self.client, tuple(tag for tag in self.desired.tags
                                               if serves_on_request or self.desired.pinned(tag)))
        except (EngineRefused, httpx.HTTPError, OSError):
            pass  # still running, and listed as surplus and loaded; tried again next pass

    async def _load(self, tag: str) -> None:
        """Hold `tag` pinned as the one load in flight (D83), after the one before it — so a give-back
        waits for it, and none starts once the host is out of service (D306)."""
        pinned_before = tag in self.pinned_by_agent
        while self._loading is not None and not self._loading.done():
            with contextlib.suppress(Exception):
                await asyncio.shield(self._loading)
        if self.out_of_service or (tag in self.pinned_by_agent and not pinned_before):
            return  # out of service meanwhile; or loaded meanwhile by the load it waited for
        self._loading = asyncio.create_task(self._hold(tag, pinned=True), name=f"gpm-agent:load:{tag}")
        await self._loading

    async def _bring_back(self, after: Optional[asyncio.Task[None]], previous: Optional[asyncio.Task[None]]) -> None:
        """Returned to service (D306): the engine's server started again by its keeper, and each build
        held pinned that is on disk loaded again, at once — beside a pass of before still fetching,
        never behind it: a download may take hours, and the host serves what it has meanwhile. What
        is still to fetch is that pass's, or the next one's, as ever."""
        if previous is not None and not previous.done():
            # An earlier return still at work — out and back again meanwhile — ends first: one at a
            # time. Not shielded, so closing this one ends that one too.
            with contextlib.suppress(Exception):
                await previous
        if after is not None and not after.done():
            # What the give-back stops is not what this starts.
            with contextlib.suppress(Exception):
                await asyncio.shield(after)
        if self.out_of_service:
            return
        try:
            # Its keeper: the server started, whatever stopped it — by a look begun now, not one begun
            # while out, which decided on what was so then.
            look = self.before_return or self.before_pass
            if look is not None:
                await look()
            state = await self.engine.describe(self.client)
            if getattr(self.engine, "loads_by_restart", False) or not (
                    state.get("answers") or getattr(self.engine, "fetches_without_engine", False)):
                return  # started by its keeper with the set on disk (D97); or no engine to hold with yet
            on_disk = {m["tag"] for m in state.get("models_on_disk", [])}
            loaded = set(state.get("models_loaded", []))
            for tag in self.desired.tags:
                if self._wants_loading(tag, on_disk, loaded):
                    await self._load(tag)
            await self._keep_only_the_set()
        except (EngineRefused, httpx.HTTPError, OSError) as exc:
            log.warning("could not take this host's models again on its return to service; the pool's next pass "
                        "does: %s", str(exc) or type(exc).__name__)

    async def _give_back(self, after: Optional[asyncio.Task[None]] = None) -> None:
        """Out of service (D306): give back the memory every model the pool put here holds — each of
        its set, and each this agent pinned or fetched that has left it since — and keep each on disk. Run at every set the pool sends while the host is out — level-triggered,
        as holding is — so a model loaded again meanwhile, or one whose engine was busy, goes at the
        next.

        Each engine gives it back its own way, through what it already does when a model leaves
        what it holds: an engine whose server this agent starts with what it holds (`keep_only`:
        whisper.cpp, a container, ONNX, `pytorch`, and vLLM where this agent runs it) is told to
        hold none, which stops its server — and, the agent's own record of what it served being
        gone, its keeper does not start it again; one that finds nothing running to stop says why
        (`nothing_to_stop`: a container with no Docker running here); Ollama, which loads and
        unloads one model at a time, has each loaded model of the set released from this agent's
        pin and unloaded now (`keep_alive: 0`, D274). Never a model the machine's owner holds for ever (Ollama's
        `keep_alive: -1`), said with why in `left_loaded`, nor one of the owner's own. Nothing
        is deleted, and the pool's set is unchanged, so no model is taken for one that left it
        (D289)."""
        if after is not None and not after.done():
            # A return still taking the set again stops at the word, and ends first.
            with contextlib.suppress(Exception):
                await asyncio.shield(after)
        if self._loading is not None and not self._loading.done():
            # A load this agent began finishes first, and is given back with the rest — none starts
            # after the word (`_load`, `_wants_loading`).
            with contextlib.suppress(Exception):
                await asyncio.shield(self._loading)
        if not self.out_of_service:
            return
        why: dict[str, str] = {}
        # Whether an engine refused only for now — a server still starting — so the give-back has not run.
        not_yet = False
        # Why the engine had nothing to stop, where it says: a container with no Docker running here.
        nothing_to_stop: Optional[str] = None
        # The pool's: its set, and what this agent pinned or fetched for it (D289) — never the owner's own.
        ours = set(self.desired.tags) | self.pinned_by_agent | self.fetched_by_agent
        keep_only = getattr(self.engine, "keep_only", None)
        unloader = getattr(self.engine, "unload", None)
        try:
            if keep_only is not None:
                try:
                    said = await keep_only(self.client, ())
                except (EngineRefused, httpx.HTTPError, OSError) as exc:
                    stopped = str(exc) or type(exc).__name__
                    why.update({tag: stopped for tag in self.desired.tags})
                    not_yet = isinstance(exc, EngineBusy)
                else:
                    nothing_to_stop = said if isinstance(said, str) and said else None
                    if self.pinned_by_agent:
                        # Every server that held them stopped: no pin of this agent's outlives it.
                        self.pinned_by_agent.clear()
                        self._remember()
            else:
                state = await self.engine.describe(self.client)
                held = set(state.get("models_loaded") or []) | set(state.get("models_loaded_anywhere") or [])
                for tag in sorted(self.pinned_by_agent):
                    if not self.out_of_service:
                        return  # returned meanwhile: the next pass holds the set again
                    if tag in held:
                        try:
                            # Its lifetime handed back to the engine first: the unload refuses a model
                            # held for ever, which this agent's own pin is.
                            await self.engine.hold(self.client, tag, pinned=False)
                        except (EngineRefused, httpx.HTTPError, OSError) as exc:
                            why[tag] = f"its pin could not be released: {str(exc) or type(exc).__name__}"
                            continue
                    self.pinned_by_agent.discard(tag)
                    self._remember()
                for tag in sorted(held & ours):
                    if not self.out_of_service:
                        return
                    if tag in why or unloader is None:
                        why.setdefault(tag, getattr(self.engine, "unload_refusal", f"{self.engine.name} cannot unload it"))
                        continue
                    try:
                        await unloader(self.client, tag)
                    except UnloadRefused as no:
                        why[tag] = str(no)
                    except (EngineRefused, httpx.HTTPError, OSError) as exc:
                        why[tag] = str(exc) or type(exc).__name__
            # What is still loaded, and why — a model unloaded is not said.
            state = await self.engine.describe(self.client)
        except (EngineRefused, httpx.HTTPError, OSError) as exc:
            log.warning("could not give back the memory of the models held here out of service; tried again at the "
                        "pool's next pass: %s", str(exc) or type(exc).__name__)
            return
        still = set(state.get("models_loaded") or []) | set(state.get("models_loaded_anywhere") or [])
        if self.out_of_service:
            # One whose engine could not be stopped is said too, loaded or not yet: a server still
            # starting holds the card before it says it serves.
            self.left_loaded = {tag: why.get(tag) or "still loaded" for tag in sorted((still & ours) | set(why))}
            self.nothing_to_stop = nothing_to_stop
            # One refused only for now is tried again at the pool's next set: not given back yet.
            self._given_back = not not_yet

    async def _delete_what_left(self, state: Optional[dict[str, Any]] = None) -> None:
        """Delete each model this agent fetched itself that the pool's set no longer names (D289).

        Never a model it did not fetch — one on disk before the pool named it, or one the machine's
        owner fetched by hand: those are listed as surplus for an operator to delete (D40). Never
        before the pool has said its set: this runs only in a pass the pool's set started. Never
        before it has been out of every set the pool sent for `DELETE_AFTER_S`. Never one loaded —
        serving a request, held by this agent, or held for ever by the machine's owner (Ollama's
        `keep_alive: -1`) — on any of its servers, and nothing while one of those does not say what
        it holds; nor one starting or being pulled. Never where the machine's owner set
        `allow_delete: false`. Never while the host is out of service (D306). Through the engine's own
        delete, as the operator's is: Ollama's keeps the blobs another model still uses."""
        if self.out_of_service or not self._keeps_record() or not self.fetched_by_agent - set(self.desired.tags):
            return
        if state is None:
            state = await self.engine.describe(self.client)
        if not state.get("answers") and not getattr(self.engine, "fetches_without_engine", False):
            return  # an engine that does not answer says nothing of what is on its disk
        on_disk = {m["tag"] for m in state.get("models_on_disk", []) if isinstance(m, dict)}
        # One whose delete failed is kept for one more: a removal stopped halfway leaves files that
        # no listing shows (an engine lists only a model all there), and the next try removes them.
        gone = {tag for tag in self.fetched_by_agent - on_disk if tag not in self.delete_errors}
        if gone:
            # Gone already — deleted by hand, or from the console: forgotten, so a copy the machine's
            # owner fetches again later is theirs, not this agent's.
            self.fetched_by_agent -= gone
            for tag in gone:
                self.delete_errors.pop(tag, None)
            self._remember()
        self._note_out_of_set()  # a model recorded in this pass, out of the set already, starts its wait
        if not self.allow_delete:
            return
        if any(isinstance(copy, dict) and copy.get("answers") is False for copy in state.get("copies") or []):
            # One of the servers per card (D192) did not say what it holds: it may hold one of these.
            return
        busy = (set(state.get("models_loaded") or []) | set(state.get("models_loaded_anywhere") or [])
                | set(state.get("models_loading") or []))
        for tag in sorted(self.fetched_by_agent - set(self.desired.tags)):
            # Each asked again just before its delete: the pool's next set may name it again meanwhile.
            if (tag in self.desired.tags or tag in busy or tag in self.pinned_by_agent
                    or (self.pulling is not None and self.pulling["tag"] == tag) or self._delete_in(tag) != 0):
                continue
            try:
                await self.engine.delete(self.client, tag)
            except (EngineRefused, httpx.HTTPError, OSError) as exc:
                why = str(exc) or type(exc).__name__
                if tag not in on_disk:
                    # Failed again on what is no longer listed: forgotten, and said once.
                    log.warning("could not finish deleting %s, which this machine no longer lists; forgotten — "
                                "anything left of it is for its owner to remove by hand: %s", tag, why)
                    self.fetched_by_agent.discard(tag)
                    self.delete_errors.pop(tag, None)
                    self._out_of_set_since.pop(tag, None)
                    self._remember()
                    continue
                if self.delete_errors.get(tag) != why:
                    log.warning("could not delete %s, which the pool no longer names here: %s", tag, why)
                self.delete_errors[tag] = why
                continue
            log.info("deleted %s: this agent fetched it, and the pool no longer names it here", tag)
            self.fetched_by_agent.discard(tag)
            self.delete_errors.pop(tag, None)
            self._out_of_set_since.pop(tag, None)
            self._remember()

    def _may_retry(self, tag: str) -> bool:
        failed = self.errors.get(tag)
        return failed is None or self.clock() - failed.at >= failed.wait_s

    def _retry_in(self, tag: str) -> Optional[int]:
        failed = self.errors.get(tag)
        if failed is None:
            return None
        return max(0, int(failed.at + failed.wait_s - self.clock()))

    def _fail(self, tag: str, why: str) -> None:
        before = self.errors.get(tag)
        attempts = (before.attempts if before else 0) + 1
        wait_s = min(RETRY_FIRST_S * 2 ** (attempts - 1), RETRY_MOST_S)
        self.errors[tag] = Failure(at=self.clock(), why=why, attempts=attempts, wait_s=wait_s)

    async def _pull(self, tag: str) -> bool:
        async with self.pull_lock:
            if tag not in self.desired.tags or self.out_of_service:
                # Dropped from the pool's set while this pull waited its turn behind another
                # engine's — or earlier in this pass — or the host taken out of service meanwhile
                # (D306): not fetched, and not a failure.
                return False
            return await self._pull_now(tag)

    async def _pull_now(self, tag: str) -> bool:
        free = self.free_disk_bytes()
        if free is not None and free < self.floor_bytes:
            self._fail(tag, f"not pulled: {free / 1e9:.1f} GB free is already under this machine's {self.floor_bytes / 1e9:.0f} GB floor")
            return False
        if self._keeps_record() and await self._on_disk_now(tag):
            # Arrived since the pass began — the machine's owner fetched it meanwhile: it is theirs,
            # not recorded as this agent's (D289), and nothing is pulled.
            self.errors.pop(tag, None)
            return True
        self.pulling = {"tag": tag, "completed_bytes": 0, "total_bytes": None}
        try:
            async for completed, total in self.engine.pull(self.client, tag):
                self.pulling.update(completed_bytes=completed, total_bytes=total)
                free = self.free_disk_bytes()
                if free is not None and free - (total - completed) < self.floor_bytes:
                    # Leaving the stream cancels the pull; nothing is half-installed as a model.
                    raise EngineRefused(
                        f"stopped: finishing this {total / 1e9:.1f} GB pull would leave less than "
                        f"this machine's {self.floor_bytes / 1e9:.0f} GB free-disk floor"
                    )
        except (EngineRefused, httpx.HTTPError, ValueError) as exc:
            self._fail(tag, str(exc) or type(exc).__name__)
            return False
        finally:
            self.pulling = None
        self.errors.pop(tag, None)
        if self._keeps_record() and tag not in self.fetched_by_agent:
            # Fetched by this agent: once the pool's set no longer names it, deleted (D289). Only a
            # pull that finished — one stopped partway installed nothing.
            self.fetched_by_agent.add(tag)
            self._remember()
        return True

    async def _on_disk_now(self, tag: str) -> bool:
        """Whether `tag` is on disk now, as the engine says — False where it cannot say."""
        try:
            state = await self.engine.describe(self.client)
        except (EngineRefused, httpx.HTTPError, OSError):
            return False
        if not state.get("answers") and not getattr(self.engine, "fetches_without_engine", False):
            return False
        return any(isinstance(m, dict) and m.get("tag") == tag for m in state.get("models_on_disk", []))

    async def _hold(self, tag: str, *, pinned: bool) -> None:
        try:
            await self.engine.hold(self.client, tag, pinned=pinned)
        except EngineBusy:
            # A refusal that ends by itself — a build held back while its engine moves to a version
            # that serves it (D367), found so between the engine's look and this hold:
            # never waited out as a failure, so it loads at the first pass after the switch.
            self.errors.pop(tag, None)
            return
        except (EngineRefused, httpx.HTTPError, OSError) as exc:
            # An error from the system — a directory it may not write, a process it may not
            # signal — is a refusal like any other: reported, and not tried again at once.
            self._fail(tag, str(exc) or type(exc).__name__)
            return
        self.errors.pop(tag, None)
        if pinned:
            self.pinned_by_agent.add(tag)
            self._remember()

    async def aclose(self) -> None:
        for task in (self._loading, self._task, self._giving_back, self._returning):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
