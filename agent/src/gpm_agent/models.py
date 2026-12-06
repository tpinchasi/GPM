"""Making this machine hold the pool's model set (docs/spec/host-agent.md §4).

Level-triggered: the pool sends the whole desired state every pass, and this module works
toward it in the background — one pull at a time — and answers at once with where things
stand. Nothing here remembers the pool between restarts; the next pass says it all again.

What it will not do is as much the design as what it will: pull anything but a syntactically
plain tag, pull past the owner's free-disk floor, delete what the pool still requires, or
delete at all where the machine's owner said no.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

import httpx

from .engines import EngineRefused, OllamaFacts, UnloadRefused, cloud_tag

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
    ):
        self.engine, self.client = engine, client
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
        #: Tags this process pinned. Only these are ever released: a model the machine's owner
        #: pinned for their own reasons is not the pool's to unpin.
        #: Remembered across the agent's own restarts, in a file beside its settings — or the
        #: agent would forget what it pinned and never release it. It is the one thing about a
        #: pool this agent keeps; everything else is said again on the next pass.
        self.state_path = state_path
        self.pinned_by_agent: set[str] = self._remembered()
        self._task: Optional[asyncio.Task[None]] = None
        #: The one load allowed in flight, running beside the next download (D83).
        self._loading: Optional[asyncio.Task[None]] = None

    def _remembered(self) -> set[str]:
        if self.state_path is None:
            return set()
        try:
            pins = json.loads(self.state_path.read_text()).get("pinned_by_agent", [])
        except (OSError, ValueError, AttributeError):
            return set()  # unreadable: forget, and err toward leaving models loaded
        return {tag for tag in pins if (getattr(self.engine, "valid_tag", None) or valid_tag)(tag)}

    def _remember(self) -> None:
        if self.state_path is None:
            return
        draft = self.state_path.with_name(self.state_path.name + ".new")
        descriptor = os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w") as handle:
            json.dump({"pinned_by_agent": sorted(self.pinned_by_agent)}, handle)
        os.replace(draft, self.state_path)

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
        told = getattr(self.engine, "set_residency", None)
        if told is not None:
            # An engine whose server loads on request serves under either (D216), each build as
            # its own residency says (D272).
            told(residency, dict(self.desired.residency_of))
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
                **({"detail": str(done["detail"])[:300]} if done.get("detail") else {})}

    async def snapshot(self) -> dict[str, Any]:
        state = await self.engine.describe(self.client)
        on_disk = {m["tag"]: m.get("size_bytes") for m in state.get("models_on_disk", [])}
        # What a build takes besides text, where its engine says from its files (D143, D282).
        takes = {m["tag"]: list(m["inputs"]) for m in state.get("models_on_disk", []) if isinstance(m.get("inputs"), list)}
        loaded = set(state.get("models_loaded", []))
        failed = state.get("models_failed") or {}
        # Started and still on its way (vLLM's start takes minutes): not waiting for a start.
        loading = set(state.get("models_loading") or [])
        restarts = bool(getattr(self.engine, "loads_by_restart", False))
        return {
            "engine_answers": bool(state.get("answers")),
            # An engine that serves only what it was started with picks up a downloaded model
            # when it is started again (D97). The pool reads this and asks for the restart.
            "loads_by_restart": restarts,
            "residency": self.desired.residency,
            "residency_of": dict(self.desired.residency_of),
            "busy": any(
                task is not None and not task.done() for task in (self._task, self._loading)
            ),
            "free_disk_bytes": self.free_disk_bytes(),
            "min_free_disk_bytes": self.floor_bytes,
            "models": [
                {
                    "tag": tag,
                    "on_disk": tag in on_disk,
                    "size_bytes": on_disk.get(tag),
                    "loaded": tag in loaded,
                    "residency": "pinned" if self.desired.pinned(tag) else "on_demand",
                    "pinned_by_agent": tag in self.pinned_by_agent,
                    "pulling": dict(self.pulling) if self.pulling and self.pulling["tag"] == tag else None,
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
                    **({"inputs": takes[tag]} if tag in takes else {}),
                }
                for tag in self.desired.tags
            ],
            # On disk, named by no pool configuration this agent has been sent. Listed, never
            # touched: deleting one is an operator's explicit act.
            "surplus": [
                {"tag": tag, "size_bytes": size, "loaded": tag in loaded}
                for tag, size in sorted(on_disk.items())
                if tag not in self.desired.tags
            ],
        }

    # --- working toward it ---

    async def _work(self) -> None:
        if self.before_pass is not None:
            await self.before_pass()
        state = await self.engine.describe(self.client)
        fetches_alone = bool(getattr(self.engine, "fetches_without_engine", False))
        if not state.get("answers") and not fetches_alone:
            return
        on_disk = {m["tag"] for m in state.get("models_on_disk", [])}
        loaded = set(state.get("models_loaded", []))

        if getattr(self.engine, "loads_by_restart", False):
            # Fetch, and nothing more (D97). Such an engine cannot be asked to load a model while
            # it runs — it serves what it was started with — so "holding" is not something this
            # agent does to it. Trying would only record a refusal the pool would read as a
            # failed host, which is how a machine with every model safely downloaded used to be
            # destroyed. The pool sees what is on disk and asks for the engine to be restarted.
            for tag in self.desired.tags:
                if tag not in on_disk and self._may_retry(tag):
                    await self._pull(tag)
            return

        def wants_loading(tag: str) -> bool:
            return (
                self.desired.pinned(tag)
                and tag in on_disk
                and not (tag in loaded and tag in self.pinned_by_agent)
                and self._may_retry(tag)
            )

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
                await self._hold(tag, pinned=True)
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
            if not self.desired.pinned(tag) or tag not in self.desired.tags:
                if tag in held_anywhere:
                    await self._hold(tag, pinned=False)
                self.pinned_by_agent.discard(tag)
                self._remember()
        # An engine whose server this agent starts (D148) is held to the set by what it runs,
        # not by the pins above: a server still starting, or left running silent, is pinned by
        # no one, and would otherwise keep running once its model left the set.
        keep_only = getattr(self.engine, "keep_only", None)
        if keep_only is not None:
            # One whose server loads a model on its first request (`loads_on_request`, D216) keeps
            # serving the set under `on_demand` too; any other serves nothing it was not told to hold.
            serves_on_request = bool(getattr(self.engine, "loads_on_request", False))
            try:
                await keep_only(self.client, tuple(tag for tag in self.desired.tags
                                                   if serves_on_request or self.desired.pinned(tag)))
            except (EngineRefused, httpx.HTTPError, OSError):
                pass  # still running, and listed as surplus and loaded; tried again next pass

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
        free = self.free_disk_bytes()
        if free is not None and free < self.floor_bytes:
            self._fail(tag, f"not pulled: {free / 1e9:.1f} GB free is already under this machine's {self.floor_bytes / 1e9:.0f} GB floor")
            return False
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
        return True

    async def _hold(self, tag: str, *, pinned: bool) -> None:
        try:
            await self.engine.hold(self.client, tag, pinned=pinned)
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
        if self._loading is not None and not self._loading.done():
            self._loading.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._loading
        if self._task is not None and not self._task.done():
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
