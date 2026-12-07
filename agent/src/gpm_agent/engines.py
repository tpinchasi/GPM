"""What the engine on this machine holds — asked of the engine itself.

Kept separate from the pool's engine adapters on purpose: the agent must install on a host
without the pool's server package, so it carries the little it needs. One class per engine;
the agent's settings name which.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from pathlib import Path
from typing import Any, AsyncIterator, Optional
from urllib.parse import urlsplit

import httpx

from . import facts as machine_facts
from . import modelhub, ollama_cards, runner_memory, vllm_state
from . import volume as model_volume
from .whisper_cpp import WhisperCppFacts


def _sources_fact(sources: dict[str, tuple[Any, float]]) -> dict[str, dict[str, Any]]:
    """What each model's fetch took from where, read now — a fill behind the host still moves."""
    return {tag: {**report.as_fact(), "seconds": seconds} for tag, (report, seconds) in sources.items()}



def cloud_tag(tag: Any) -> bool:
    """A tag Ollama serves from its cloud, not this machine — `glm-4.6:cloud`, `gpt-oss:120b-cloud`
    — billed to the account it is signed in to (D168). A model-hub repository has no tag part."""
    if not isinstance(tag, str) or ":" not in tag:
        return False
    part = tag.rsplit(":", 1)[1].strip().lower()
    return part == "cloud" or part.endswith("-cloud")


def _from_the_cloud(entry: Any) -> bool:
    """An entry Ollama serves from its cloud, not this machine (D168): its own mark
    (`remote_host`, `remote_model`), or a cloud tag."""
    if not isinstance(entry, dict):
        return True
    if entry.get("remote_host") or entry.get("remote_model"):
        return True
    return cloud_tag(entry.get("name") or entry.get("model"))


def sizes_on_disk(on_disk: Any) -> dict[str, int]:
    """Each model's size on disk as Ollama's `/api/tags` says it, by name and by digest."""
    found: dict[str, int] = {}
    for entry in on_disk if isinstance(on_disk, list) else []:
        size = entry.get("size") if isinstance(entry, dict) else None
        if type(size) is int and size > 0:
            for key in (entry.get("name"), entry.get("digest")):
                if isinstance(key, str) and key:
                    found.setdefault(key, size)
    return found


#: Below this share of a model's size on disk, Ollama's figure for it is taken to leave its weights
#: out (D288). Seen under 0.40.21: its `llama-server` runner said 6% and 12% of two builds' files;
#: its own runner said 60% of a file it does not hold whole, and was right.
OLLAMA_SHORT_SHARE = 0.5
#: The figures a loaded model is counted from (D288), furthest from the engine's own first.
SIZE_FROM = ("footprint", "disk", "engine")


def counted_size(
    entry: dict[str, Any], on_disk: dict[str, int], footprint: Optional[int] = None, *, floor: bool = True,
) -> tuple[Optional[int], str]:
    """What one loaded model is counted as holding, and which figure that is (D288):

    - `footprint` — its runner's physical footprint, read from the system where one was (a Mac);
    - `disk` — its size on disk (`/api/tags`), where `floor` allows it and Ollama's own figure is
      under half of that or absent: Ollama's `llama-server` runner leaves the weights out of its
      figure for some builds, and where a card has memory of its own a model holding its weights
      holds about its files;
    - `engine` — Ollama's own (`/api/ps` `size`), otherwise; or nothing.

    No floor on a Mac (`floor` false there): its weights are mapped from the file and given back to
    whoever needs memory, so the files overcount what unloading it frees; without a footprint read,
    Ollama's figure is taken as said. A figure of half the files or more is taken as said anywhere:
    a runner may rightly hold less than a file it does not load whole. A raised figure is still short
    of the memory its context takes beyond the weights."""
    if type(footprint) is int and footprint > 0:
        return footprint, "footprint"
    reported = entry.get("size")
    reported = reported if type(reported) is int and reported > 0 else None
    disk = next((on_disk[key] for key in (entry.get("name"), entry.get("digest"))
                 if isinstance(key, str) and key in on_disk), None)
    if floor and disk is not None and (reported is None or reported < disk * OLLAMA_SHORT_SHARE):
        return disk, "disk"
    return reported, "engine"


class OllamaFacts:
    name = "ollama"
    #: This engine fetches through its own API, so there is nothing to fetch with until it runs.
    fetches_without_engine = False
    #: A model is loaded by asking the running engine to load it.
    loads_by_restart = False
    #: Ollama places a model on the machine's cards itself; it cannot be told to split one (D114).
    splits_across_cards = False
    #: A model this agent pulled is recorded, and deleted through Ollama's own delete once the
    #: pool's set no longer names it (D289) — never one the machine's owner pulled into the same
    #: store, which the record does not hold.
    records_what_it_fetched = True

    def __init__(self, settings: Any = None) -> None:
        #: The engine answers every question about itself over its own API; the settings say where
        #: its models are and its port, by which the servers it runs one per card are found (D190).
        self.settings = settings
        #: Where each tag's blobs came from on this host, by tag (D139), as for vLLM.
        self.sources: dict[str, tuple[model_volume.Report, float]] = {}
        #: Where a loaded model's runner is read for what it holds — the system's answers on a Mac
        #: (D288) — or None, where Ollama's figure and the size on disk are all there is.
        self.runners: Optional[runner_memory.Runners] = runner_memory.for_this_system()
        #: The server this agent runs, where it runs one: its process is the runners' parent.
        self.server: Any = None

    def use_installer(self, installer: Any) -> None:
        """Know the server `installer` runs (D288): its runners are looked for among its children."""
        self.server = getattr(installer, "server", None)

    def _footprints(self, tags: list[str]) -> dict[str, int]:
        """By tag, what the one runner holding each of `tags` holds, read from the system (D288) —
        none where nothing is read here (not a Mac), or the store or the runner is not found. A read
        that fails in any way finds none: the facts and an unload go on with Ollama's figures."""
        models = getattr(self.settings, "models_path", None)
        if self.runners is None or not isinstance(models, str) or not models or not tags:
            return {}
        try:
            blobs = {tag: path for tag in tags if (path := ollama_cards.model_file(models, tag)) is not None}
            pid = getattr(self.server, "pid", None)
            parent = pid() if callable(pid) else None
            return runner_memory.footprints(self.runners, blobs, parent=parent)
        except Exception:  # noqa: BLE001 - never more than a figure not read
            return {}

    def copies(self) -> list[str]:
        """The servers this machine runs one per card, by URL — the first is pulled through, each
        holds every model (D190, D192) — or none, where one server is the engine URL's, or where
        the router in front of them is not running: a record that outlived them is never dialled."""
        layout = self.layout()
        return [entry["url"] for entry in layout["servers"]] if layout and layout.get("running") else []

    def layout(self) -> Optional[dict[str, Any]]:
        """What whoever runs this machine's Ollama recorded: the cards, a server on each, and why."""
        models = getattr(self.settings, "models_path", None)
        try:
            port = urlsplit(getattr(self.settings, "engine_url", "") or "").port
        except ValueError:
            return None
        if not isinstance(models, str) or not models or port is None:
            return None
        return ollama_cards.read_layout(models, port)

    async def describe(self, client: httpx.AsyncClient) -> dict[str, Any]:
        """Version, models on disk with sizes, models loaded. An engine that does not answer
        is reported as not answering — with nothing else claimed about it.

        With a server per card (D190) the engine URL is the router, which answers for the machine:
        a model is loaded only once every server holds it (D192). Beside it, what each server
        holds, and every model any of them holds — what this agent releases from."""
        per_card = await self._per_card(client)
        try:
            version = (await client.get("/api/version")).raise_for_status().json().get("version")
            on_disk = (await client.get("/api/tags")).raise_for_status().json().get("models", [])
            loaded = (await client.get("/api/ps")).raise_for_status().json().get("models", [])
        except (httpx.HTTPError, ValueError) as exc:
            return {"name": self.name, "answers": False, "detail": str(exc) or type(exc).__name__, **per_card}
        # Never one of Ollama's cloud (D168): an Ollama the owner runs signed in lists them beside
        # its own, and none is on this machine.
        on_disk = [m for m in on_disk if not _from_the_cloud(m)]
        loaded = [m for m in loaded if not _from_the_cloud(m)]
        disk_sizes = sizes_on_disk(on_disk)
        held = sorted({m["name"] for m in loaded if isinstance(m.get("name"), str) and m["name"]})
        footprints = await asyncio.to_thread(self._footprints, held) if self.runners is not None else {}
        return {
            "name": self.name,
            "answers": True,
            "version": version,
            "models_on_disk": sorted(
                ({"tag": m.get("name"), "size_bytes": m.get("size"), "digest": m.get("digest")}
                 for m in on_disk if m.get("name")),
                key=lambda m: m["tag"],
            ),
            "models_loaded": sorted(m.get("name") for m in loaded if m.get("name")),
            # What each loaded model takes in memory — weights, cache and working space at the
            # context it was loaded with — and which figure that is (D288): its runner's physical
            # footprint on a Mac, else the engine's own, raised to its size on disk where the engine
            # says under half of that. `reported_bytes` is the engine's own figure, which the pool
            # keeps by digest and sizes the next machine for that build from (D207).
            "models_loaded_sizes": sorted(
                (self._loaded_size(m, disk_sizes, footprints.get(m["name"])) for m in loaded if m.get("name")),
                key=lambda m: m["tag"],
            ),
            **({"model_sources": _sources_fact(self.sources)} if self.sources else {}),
            **per_card,
        }

    def _loaded_size(self, entry: dict[str, Any], disk_sizes: dict[str, int], footprint: Optional[int]) -> dict[str, Any]:
        size, source = counted_size(entry, disk_sizes, footprint, floor=self.runners is None)
        return {"tag": entry.get("name"), "digest": entry.get("digest"), "size_bytes": size, "size_from": source,
                "reported_bytes": entry.get("size"), "vram_bytes": entry.get("size_vram"),
                "context": entry.get("context_length")}

    async def _per_card(self, client: httpx.AsyncClient) -> dict[str, Any]:
        """`layout` — the cards, how many servers, and why — and `copies`, what each server holds,
        where this machine's Ollama runs one per card or chose not to; nothing otherwise."""
        layout = self.layout()
        if layout is None:
            return {}
        # `running`: whether the router in front of servers per card is running now — false where
        # the record outlived them, or the router died; the pool asks the engine started again.
        said: dict[str, Any] = {"layout": {"cards": layout["cards"], "servers": len(layout["servers"]),
                                           "why": layout["why"], "running": bool(layout.get("running"))}}
        if not layout["servers"] or not layout.get("running"):
            return said
        copies, anywhere = [], set()
        for entry in layout["servers"]:
            try:
                listed = (await client.get(f"{entry['url']}/api/ps", timeout=COPY_LOOK_S)).raise_for_status().json()
                names = sorted(m.get("name") for m in listed.get("models", [])
                               if not _from_the_cloud(m) and isinstance(m.get("name"), str))
            except (httpx.HTTPError, ValueError, AttributeError):
                copies.append({"card": entry["card"], "answers": False})
                continue
            anywhere.update(names)
            copies.append({"card": entry["card"], "answers": True, "models_loaded": names})
        said["copies"] = copies
        said["models_loaded_anywhere"] = sorted(anywhere)
        return said

    def launch_environment(
        self, workers: int, models_held: int, context: Optional[int] = None, cards_per_copy: int = 1
    ) -> dict[str, str]:
        """The engine's own names for the pool's numbers. Built here, from integers — the pool
        never sends a variable name or a value as text."""
        # `cards_per_copy` is never more than one here: the agent refuses it first (D114).
        environment = {"OLLAMA_NUM_PARALLEL": str(workers), "OLLAMA_MAX_LOADED_MODELS": str(models_held)}
        if context is not None:
            environment["OLLAMA_CONTEXT_LENGTH"] = str(context)
        return environment

    def settings_from_environment(self, environment: Optional[dict[str, str]]) -> Optional[dict[str, Optional[int]]]:
        """The same numbers read back, so the pool compares like with like and never has to
        know this engine's variable names."""
        if not environment:
            return None

        def number(name: str) -> Optional[int]:
            value = environment.get(name, "")
            return int(value) if value.isdigit() else None

        return {
            "workers": number("OLLAMA_NUM_PARALLEL"),
            "models_held": number("OLLAMA_MAX_LOADED_MODELS"),
            "context": number("OLLAMA_CONTEXT_LENGTH"),
        }

    # --- the three things the agent may do to a model (docs/spec/host-agent.md §4) ---

    async def pull(self, client: httpx.AsyncClient, tag: str) -> AsyncIterator[tuple[int, int]]:
        """Fetch one tag, yielding (bytes completed, bytes total) as layers arrive. Raises
        `EngineRefused` with the engine's own words if it will not.

        With a model volume mounted at one of the agent's own paths (D139): before the engine's
        pull, the tag's blobs — by the registry's manifest — are copied from the volume into the
        engine's store, each kept only if it hashes to its name; after it, they are copied up."""
        reading, filling = model_volume.READ_PATH.is_dir(), model_volume.FILL_PATH.is_dir()
        if not (reading or filling):
            async for progress in self._pull(client, tag):
                yield progress
            return
        report, started = model_volume.Report(), time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as registry:
                blobs = await model_volume.ollama_blobs(tag, registry)
            if blobs is None:
                report.fill = "not used: the registry did not list this tag's blobs"
            elif reading:
                await model_volume.read_blobs(model_volume.READ_PATH, blobs, model_volume.ollama_blobs_dir(), report)
            async for progress in self._pull(client, tag):
                yield progress
            if blobs is not None and filling:
                model_volume.in_background(model_volume.fill_blobs(model_volume.FILL_PATH, blobs, report), report)
        finally:
            self.sources[tag] = (report, round(time.monotonic() - started, 1))

    async def _pull(self, client: httpx.AsyncClient, tag: str) -> AsyncIterator[tuple[int, int]]:
        layers: dict[str, tuple[int, int]] = {}
        # With a server per card, through the first: they share one store, so a model is fetched
        # once (D190) — and the router in front of them forwards no pull.
        first = (self.copies() or [""])[0]

        loop = asyncio.get_running_loop()
        # No limit on the whole pull, which may take hours: a limit on how long it may go without
        # moving. Ollama sends a line every 60 ms while it downloads, whether bytes come or not, so
        # a line is no sign of life; a new status, or more bytes, is (`OLLAMA_PULL_STALL_S`).
        request = client.build_request("POST", f"{first}/api/pull", json={"model": tag, "stream": True}, timeout=None)
        try:
            # Its answer is waited for no longer than any step: an Ollama that takes the pull and
            # never answers would hold the machine's turn for ever.
            async with asyncio.timeout(OLLAMA_PULL_STALL_S):
                response = await client.send(request, stream=True)
        except TimeoutError:
            raise EngineRefused(
                f"Ollama did not answer the pull of {tag} within {OLLAMA_PULL_STALL_S:.0f} s, so it was stopped; it is "
                "tried again later"
            ) from None
        async with contextlib.aclosing(response):
            if response.status_code != 200:
                raise EngineRefused(f"pull returned {response.status_code}")
            lines = response.aiter_lines()
            allowed = OLLAMA_PULL_STALL_S
            deadline = loop.time() + allowed
            seen: Optional[tuple[str, int]] = None
            while True:
                try:
                    async with asyncio.timeout_at(deadline):  # never across the `yield` below
                        line = await lines.__anext__()
                except StopAsyncIteration:
                    return
                except TimeoutError:
                    raise EngineRefused(
                        f"Ollama's pull of {tag} moved no further for {allowed:.0f} s, so it was stopped; it is "
                        "tried again later"
                    ) from None
                if not line.strip():
                    continue
                frame = json.loads(line)
                if frame.get("error"):
                    raise EngineRefused(str(frame["error"]))
                if frame.get("total"):
                    layers[frame.get("digest") or frame.get("status", "")] = (
                        int(frame.get("completed") or 0), int(frame["total"]),
                    )
                done, size = sum(done for done, _ in layers.values()), sum(size for _, size in layers.values())
                status = str(frame.get("status") or "")
                if (status, done) != seen:
                    seen = (status, done)
                    allowed = OLLAMA_PULL_STALL_S
                    if status == OLLAMA_VERIFYING:
                        # It reads every byte of the model back, saying nothing until it is done.
                        allowed += OLLAMA_VERIFY_S_PER_GB * size / 1e9
                    deadline = loop.time() + allowed
                if frame.get("total"):
                    yield done, size

    async def hold(self, client: httpx.AsyncClient, tag: str, *, pinned: bool) -> None:
        """Pinned: load it and keep it loaded. Not pinned: hand its lifetime back to the engine.
        Either form *loads* the model if it is not loaded, so the caller releases only what is
        loaded now — releasing a cold model would do the opposite of what was meant.

        With a server per card, on each (D192): pinned on every one, so the machine holds it only
        once all do; released only on those that hold it now."""
        copies = self.copies()
        if not copies:
            await self._hold_on(client, "", tag, pinned=pinned)
            return
        for url in copies:
            if not pinned and not await self._loaded_on(client, url, tag):
                continue
            await self._hold_on(client, url, tag, pinned=pinned)

    async def _loaded_on(self, client: httpx.AsyncClient, url: str, tag: str) -> bool:
        """Whether the server at `url` holds `tag` now — True where it cannot say, so a release is
        tried rather than a pin left behind."""
        try:
            listed = (await client.get(f"{url}/api/ps", timeout=COPY_LOOK_S)).raise_for_status().json()
        except (httpx.HTTPError, ValueError):
            return True
        return any(isinstance(m, dict) and m.get("name") == tag for m in listed.get("models", []))

    async def _hold_on(self, client: httpx.AsyncClient, url: str, tag: str, *, pinned: bool) -> None:
        keep_alive: Any = -1 if pinned else "5m"
        body = {"model": tag, "keep_alive": keep_alive}
        # An embedding model refuses `generate` with a 400, so it is held through the endpoint
        # it does serve. Asking the engine which kind a tag is, is an **optimisation, never a
        # requirement** (D84): an engine busy downloading the next model may take its time over
        # a metadata call, and a host must not be condemned for that. Found live — this call
        # inherited the client's ten-second default, timed out while an 18.6GB download ran
        # beside it, and the pool destroyed a healthy host for "could not hold the model set".
        for path in self._paths_to_try(await self._kind_of(client, tag, url)):
            # A **deadline**, not `timeout=None`. Seen live: a machine whose engine had fallen
            # back to the processor took a 26B model past sixteen minutes, the agent waited in
            # this call the whole time, and because the loop is one tag after another the rest
            # of the model set never started. It answered every poll cheerfully while nothing
            # moved. A load that outlasts this is reported as an error the pool can act on.
            response = await client.post(f"{url}{path}", json=body, timeout=LOAD_TIMEOUT_S)
            if response.status_code == 200:
                return
            # 400 is this engine's way of saying "wrong endpoint for this kind of model"; any
            # other refusal is about the model itself and trying elsewhere would only hide it.
            if response.status_code != 400:
                break
        where = f" on its server at {url}" if url else ""
        raise EngineRefused(
            f"the engine would not {'pin' if pinned else 'release'} {tag}{where}: {response.status_code}"
        )

    async def _kind_of(self, client: httpx.AsyncClient, tag: str, url: str = "") -> Optional[str]:
        """"embedding", "completion", or **None when the engine did not say in time**.

        Never fatal: the caller tries both endpoints when it does not know (D84).
        """
        try:
            shown = await client.post(f"{url}/api/show", json={"model": tag}, timeout=SHOW_TIMEOUT_S)
        except httpx.HTTPError:
            return None
        if shown.status_code != 200:
            return None
        try:
            capabilities = shown.json().get("capabilities") or []
        except ValueError:
            return None
        return "embedding" if "embedding" in capabilities else "completion"

    @staticmethod
    def _paths_to_try(kind: Optional[str]) -> tuple[str, ...]:
        """What to load through, most likely first. Unknown means try both rather than guess."""
        if kind == "embedding":
            return ("/api/embed",)
        if kind == "completion":
            return ("/api/generate",)
        return ("/api/generate", "/api/embed")

    async def delete(self, client: httpx.AsyncClient, tag: str) -> None:
        # Through the first server per card, where there are several: the store is theirs together.
        first = (self.copies() or [""])[0]
        response = await client.request("DELETE", f"{first}/api/delete", json={"model": tag})
        if response.status_code != 200:
            raise EngineRefused(f"the engine would not delete {tag}: {response.status_code}")

    async def unload(self, client: httpx.AsyncClient, tag: str) -> dict[str, Any]:
        """Unload one model now (D274), through the engine's own `keep_alive: 0` — on every server
        that holds it, where one runs per card (D192). Refused where Ollama holds it for ever
        (`keep_alive: -1`: this agent's pin, or the machine owner's). Ollama says nothing of the
        requests running in a model; it is taken to finish them before it unloads (unverified,
        D215 (3)), and the pool asks only of a host it has no request on. Nothing leaves the disk."""
        held: list[tuple[str, dict[str, Any]]] = []
        for url in self.copies() or [""]:
            listed = (await client.get(f"{url}/api/ps", timeout=COPY_LOOK_S)).raise_for_status().json()
            for entry in listed.get("models") or []:
                if isinstance(entry, dict) and entry.get("name") == tag:
                    held.append((url, entry))
        if not held:
            return {"unloaded": False, "detail": f"{tag} is not loaded"}
        for _, entry in held:
            expires = str(entry.get("expires_at") or "")
            if expires[:4].isdigit() and int(expires[:4]) >= OLLAMA_FOR_EVER_YEAR:
                raise UnloadRefused("model_pinned", f"Ollama holds {tag} loaded for ever (keep_alive -1); "
                                    "this agent unloads only what is held on demand")
        # Each server's copy counted as the facts count it (D288), and said which figure that is:
        # its runner read before it is let go, while it still runs. The one runner found is a
        # copy's only where one server holds it. The files' sizes are asked only where they count.
        disk_sizes = await self._sizes_on_disk(client) if self.runners is None else {}
        found = await asyncio.to_thread(self._footprints, [tag]) if self.runners is not None and len(held) == 1 else {}
        freed, sources = 0, set()
        for url, entry in held:
            await self._release_now(client, url, tag)
            size, source = counted_size(entry, disk_sizes, found.get(tag), floor=self.runners is None)
            freed += size or 0
            if size is not None:
                sources.add(source)
        # Where copies were counted from different figures, the one furthest from Ollama's own.
        said = next((source for source in SIZE_FROM if source in sources), None)
        return {"unloaded": True, "freed_bytes": freed or None, **({"freed_from": said} if freed and said else {})}

    async def _sizes_on_disk(self, client: httpx.AsyncClient) -> dict[str, int]:
        """Each model's size on disk, from the first server where there are several (they share one
        store); none where the engine does not say in time — the unload goes ahead on its own figures."""
        first = (self.copies() or [""])[0]
        try:
            listed = (await client.get(f"{first}/api/tags", timeout=COPY_LOOK_S)).raise_for_status().json()
            return sizes_on_disk(listed.get("models"))
        except (httpx.HTTPError, ValueError, AttributeError):
            return {}

    async def _release_now(self, client: httpx.AsyncClient, url: str, tag: str) -> None:
        body = {"model": tag, "keep_alive": 0}
        # Both endpoints, generate first, without asking which kind it is: that question may take
        # minutes on a busy engine (D84), and an embedding model's 400 says it at once.
        for path in self._paths_to_try(None):
            response = await client.post(f"{url}{path}", json=body, timeout=UNLOAD_TIMEOUT_S)
            if response.status_code == 200:
                return
            if response.status_code != 400:
                break
        where = f" on its server at {url}" if url else ""
        raise EngineRefused(f"the engine would not unload {tag}{where}: {response.status_code}")


#: One look at one server's loaded models, of several per card (D192): short, as the facts' are.
COPY_LOOK_S = 3.0
#: How long Ollama's pull may go without moving — no more bytes, no new status — before it is given
#: up as stalled: a laptop that slept, a network or a proxy that hangs. Ollama itself tries a stalled
#: part again for as long as it takes, still sending a line every 60 ms; without a limit the pull
#: waits for ever, and so does every engine's next pull, which takes its turn after it (D214 (5)).
#: Five minutes, as the hub's (`modelhub.HUB_STALL_S`).
OLLAMA_PULL_STALL_S = 300.0
#: The status Ollama says once every byte is here, before it reads the whole model back to check its
#: digest — saying nothing more until that is done, minutes for a large model.
OLLAMA_VERIFYING = "verifying sha256 digest"
#: What the check of the digest may take, per gigabyte of the model, beyond `OLLAMA_PULL_STALL_S`:
#: 30 s, a read of about 33 MB/s — well below a spinning disk's, and Ollama's SHA-256 without a
#: processor's help, so only a disk that has stopped answering outlasts it. Generous on purpose: a
#: pull stopped mid-check is not stopped in Ollama, which may finish it and keep the model as one
#: this agent never recorded fetching (D289), so never deletes.
OLLAMA_VERIFY_S_PER_GB = 30.0
#: Unloading one model (D274): Ollama answers once it has let it go, in a second or two.
UNLOAD_TIMEOUT_S = 20.0

#: The longest a single model may take to load before it is called a failure. Generous — a
#: large model on a healthy accelerator is a matter of a minute or two — and finite, which is
#: the point: without it one stuck load stalls a host's whole preparation silently.
LOAD_TIMEOUT_S = 600.0

#: Asking what kind a model is. Generous, because the engine may be saturated downloading the
#: next model at the time (D83 put a load beside a download); and not fatal when it expires.
SHOW_TIMEOUT_S = 120.0

#: vLLM's batch, from the pool's worker count: the same two numbers the pool's own start
#: command uses, kept here in the same words because the restart the pool asks for writes them
#: from here. Below the engine's own default the pool's figure could only ever hurt (found
#: live: 1,536 tokens for six workers, and a multimodal model that refused to start on it).
TOKENS_PER_SEQUENCE = 256
MIN_BATCHED_TOKENS = 8192


class EngineRefused(Exception):
    """The engine said no. The message is the engine's, passed on to the operator."""


class EngineBusy(EngineRefused):
    """A refusal that ends by itself — a server still being started or switched — said as any, and
    asked again at the next pass rather than taken for one that stands."""


class UnloadRefused(EngineRefused):
    """An unload the engine will not make (D274), by its code — `model_pinned`, `model_busy` —
    and its words."""

    def __init__(self, error: str, detail: str) -> None:
        super().__init__(detail)
        self.error = error


#: A model Ollama holds for ever (`keep_alive: -1`) is said to expire centuries from now; a year
#: past this is taken for one held so — by this agent or by the machine's owner.
OLLAMA_FOR_EVER_YEAR = 2200


#: The command the launcher runs vLLM as, found on the same PATH — the restart command runs with
#: the agent's environment. A literal here: the agent never imports the launcher (D63).
VLLM_COMMAND = "vllm"

#: What the image is said to carry when the `vllm` command's interpreter imports vLLM's audio
#: extra — the name `rented.images[].capabilities` uses (D146).
AUDIO_DECODING = "audio-decoding"


def complete_tags(models_dir: str | Path) -> set[str]:
    """The models in `models_dir` whose every file has landed, by tag — what the launcher would
    start now (its `complete_models`, read here: the agent never imports the launcher, D63).
    Cheap, unlike the facts' list: no sizes are added up."""
    root = Path(models_dir).expanduser()
    if not root.is_dir():
        return set()
    return {
        directory.name.replace("__", "/", 1)
        for directory in root.iterdir()
        if directory.is_dir() and not directory.name.startswith(".") and modelhub.is_complete(directory)
    }


class VllmFacts:
    """vLLM, which differs from the first engine in three ways the agent has to know about.

    **Weights do not arrive through the engine.** There is no pull endpoint; the engine is
    started with a directory and serves what is in it. So a fetch here is an HTTP transfer from
    a model hub into the machine's models directory, which is what `modelhub` does.

    **A model becomes servable only when the engine restarts.** Downloading is not loading.
    `hold` therefore reports honestly whether the engine is serving the tag, and says what is
    missing when it is not, rather than pretending a fetched model is a held one.

    **The pool's text never reaches the start command.** The engine needs to know which model to
    serve, and that name came from the pool — so it is never written into the engine's
    environment. The host's own start command reads the models directory instead and serves
    what it finds, taking the served name from the directory the agent created (D41 stands:
    the pool sends numbers, the owner's command supplies everything else).

    Beside the three, one fact the pool relied on before renting, which the host must bear out:
    whether the image carries vLLM's audio extra (D146). The agent asks the `vllm` command's own
    interpreter rather than taking the image's word for it.
    """

    name = "vllm"
    #: Why it unloads nothing for room (D274): each model is a process started with it, holding
    #: its card's memory for its whole life.
    unload_refusal = "vLLM holds each model for the life of the process started with it; it cannot unload one"
    #: Weights come from a hub, not through the engine — and the engine cannot run until they
    #: are here. An agent that waited for this engine to answer before fetching would wait
    #: forever on a machine that has just booted (D97).
    fetches_without_engine = True
    #: A model is "loaded" by starting the engine again with it on disk. The agent fetches and
    #: reports; the pool, seeing a model downloaded and not yet served, asks for the restart — or,
    #: where the agent runs vLLM itself, the agent starts it once every model it holds is on disk
    #: (`vllm_server`, D159).
    loads_by_restart = True
    #: A model may be split across a group of cards (tensor parallelism, D114); the launcher
    #: reads how many from the environment written here.
    splits_across_cards = True
    #: A model this agent fetched is recorded, and its directory removed once the pool's set no
    #: longer names it and no process serves it (D289) — a start of the engine would otherwise serve
    #: what is left on disk.
    records_what_it_fetched = True

    def __init__(self, settings: Any = None) -> None:
        self.settings = settings
        #: Where each model's files came from on this host — the model volume, the hub — and how
        #: long it took, by tag (D139). Reported in the facts so the pool's history can say
        #: whether a volume pays; a fill still running behind the host says so as it goes.
        self.sources: dict[str, tuple[model_volume.Report, float]] = {}
        #: The command whose interpreter is asked about the audio extra: the one the launcher runs.
        self.vllm_command = VLLM_COMMAND
        #: Where this agent installs vLLM itself (D157): the installer, whose running version's
        #: program is the one the launcher runs instead.
        self.installer: Any = None
        #: Whether the image carries vLLM's audio extra (D146): asked once, in the background, and
        #: kept for the life of this process — the image does not change under it. Where the agent
        #: installs vLLM, asked again of each version it runs.
        self._audio_check: Optional[asyncio.Task[Optional[tuple[bool, Optional[str]]]]] = None
        self._audio_checked: Optional[str] = None

    def use_installer(self, installer: Any) -> None:
        """Take the `vllm` program from `installer`'s running version from now on (D159)."""
        self.installer = installer

    def _command(self) -> Optional[str]:
        """The `vllm` the launcher runs here: the installed version's program where this agent
        installs vLLM — none until one is — and otherwise the one on the PATH."""
        installer = self.installer
        if installer is None:
            return self.vllm_command
        running = installer.record.running
        return str(installer.program(running)) if running else None

    @property
    def _models_dir(self) -> str:
        return getattr(self.settings, "models_path", None) or "~/gpm-models"

    def _carries(self) -> dict[str, Any]:
        """What the image carries beyond the engine, as far as is known yet (D146).

        The check starts on the first facts and never holds them up: the pool asks for facts on a
        short timeout, and importing scipy and PyAV from a cold disk can take longer than that. Until
        it has answered — or where it could not run — nothing is said, which the pool reads as
        "not known", never as "missing".
        """
        check = self._audio_check_started()
        if check is None or not check.done() or check.cancelled() or check.exception():
            return {}
        found = check.result()
        if found is None:
            return {}
        imports, detail = found
        if imports:
            return {"carries": [AUDIO_DECODING]}
        return {"carries": [], "carries_detail": detail}

    def _audio_check_started(self) -> Optional[asyncio.Task[Optional[tuple[bool, Optional[str]]]]]:
        """The check of the program the launcher runs now — started afresh when that changes (a
        version this agent switched to), and none while there is no such program yet."""
        command = self._command()
        if command is None:
            return None
        if self._audio_check is None or self._audio_checked != command:
            # In a thread: the import takes seconds, and the event loop answers the pool meanwhile.
            self._audio_checked = command
            self._audio_check = asyncio.ensure_future(asyncio.to_thread(machine_facts.audio_extra, command))
        return self._audio_check

    async def carries(self) -> dict[str, Any]:
        """The same, once the check has answered — waiting for it, as `describe` never does."""
        check = self._audio_check_started()
        if check is not None:
            await asyncio.wait({check})
        return self._carries()

    async def describe(self, client: httpx.AsyncClient) -> dict[str, Any]:
        """What this engine is serving, and what is on disk waiting for a restart.

        The two are different sets here, and reporting them as one would hide the state a vLLM
        host spends its whole preparation in: weights present, engine not yet serving them.
        """
        # What is on disk is known whether or not the engine runs — and on a machine that has
        # just booted it does not, because it has nothing to serve yet. Reporting nothing then
        # would hide the one fact that decides what happens next.
        on_disk = self._on_disk()
        # Known whether or not the engine runs, and wanted before it first does (D146): what the
        # image carries, and each model started shorter than the pool asked because it goes no
        # further.
        capped = vllm_state.capped_lengths(Path(self._models_dir).expanduser())
        known = {**self._carries(), **({"max_model_len_capped": capped} if capped else {})}
        try:
            version = (await client.get("/version")).json().get("version")
        except (httpx.HTTPError, ValueError):
            version = None
        try:
            served = (await client.get("/v1/models")).raise_for_status().json().get("data", [])
        except (httpx.HTTPError, ValueError) as exc:
            return {
                "name": self.name, "answers": False, "detail": str(exc) or type(exc).__name__,
                "models_on_disk": on_disk, "models_loaded": [], "models_failed": self._failed([]),
                "models_loading": self._loading([]),
                **known,
            }
        loaded = sorted(entry["id"] for entry in served if isinstance(entry, dict) and entry.get("id"))
        return {
            "name": self.name,
            "answers": True,
            "version": version,
            "models_on_disk": on_disk,
            "models_loaded": loaded,
            # A process the launcher started that has since exited without serving its model
            # is a failure, not a model still loading — with the reason from its own log.
            "models_failed": self._failed(loaded),
            # One whose process is still starting — or that waits its turn on its card while what
            # starts it runs (D155) — is loading: on disk and not served, and yet not waiting for a
            # start, which would only begin a start of minutes again.
            "models_loading": self._loading(loaded),
            **({"model_sources": _sources_fact(self.sources)} if self.sources else {}),
            **known,
        }

    def _failed(self, loaded: list[str]) -> dict[str, str]:
        # Where this agent runs vLLM, it knows which models its start served: one of those whose
        # process is gone exited after serving, which is said so (a crash, not a model too large).
        server = getattr(self.installer, "server", None)
        served_before = server.served_when_started() if hasattr(server, "served_when_started") else []
        return vllm_state.failed_engines(Path(self._models_dir).expanduser(), loaded, served_before=served_before)

    def _loading(self, loaded: list[str]) -> list[str]:
        return sorted(vllm_state.loading_engines(Path(self._models_dir).expanduser(), loaded))

    def _on_disk(self) -> list[dict[str, Any]]:
        root = Path(self._models_dir).expanduser()
        found = []
        if not root.is_dir():
            return found
        for directory in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
            if not modelhub.is_complete(directory):
                continue  # a download (or a copy) in progress is not a model on disk
            # The model's own files; the fetch's bookkeeping is not part of what was downloaded.
            size = sum(
                f.stat().st_size for f in directory.rglob("*")
                if f.is_file() and not f.name.startswith(".")
            )
            found.append({"tag": directory.name.replace("__", "/", 1), "size_bytes": size})
        return found

    async def pull(self, client: httpx.AsyncClient, tag: str) -> AsyncIterator[tuple[int, int]]:
        """Fetch from the model hub, not from the engine — so the engine's client is unused.
        With a model volume mounted at one of the agent's own paths, from the volume first, or
        into it after (D139)."""
        report = model_volume.Report()
        started = time.monotonic()
        try:
            async for completed, total in modelhub.fetch(
                tag, self._models_dir, report=report,
                volume_read=model_volume.READ_PATH if model_volume.READ_PATH.is_dir() else None,
                volume_fill=model_volume.FILL_PATH if model_volume.FILL_PATH.is_dir() else None,
            ):
                yield completed, total
        except modelhub.HubRefused as no:
            raise EngineRefused(str(no)) from no
        finally:
            if model_volume.READ_PATH.is_dir() or model_volume.FILL_PATH.is_dir():
                self.sources[tag] = (report, round(time.monotonic() - started, 1))

    async def keep_only(self, client: httpx.AsyncClient, tags: Any) -> None:
        """Hold none of the models — a host out of service (D2ii), the only time the model work asks
        this of vLLM: each model is a process started with it, so holding none is stopping it. Where
        this agent runs vLLM (D157) it is stopped, and its keeper starts none while the pool holds
        none here (`VllmServer.to_start`). Where the machine's owner runs it, this agent
        cannot stop it: said, as an engine's refusal. With models named it does nothing: what vLLM
        runs follows the set by a restart (D159)."""
        if tags:
            return
        if self.installer is None:
            raise EngineRefused("the machine's owner runs vLLM here with their own command, which this agent "
                                "cannot stop: it keeps its card until its owner stops it")
        from .models import Refused  # the model work imports this module

        try:
            await self.installer.stop()
        except Refused as no:
            raise (EngineBusy if no.error == "busy" else EngineRefused)(no.detail) from no

    async def hold(self, client: httpx.AsyncClient, tag: str, *, pinned: bool) -> None:
        """Serving a model here is a property of how the engine was started, not something that
        can be asked of it while it runs. So this reports rather than acts: a tag the engine
        serves is held — permanently, by construction, which is what the pool wanted — and a
        tag it does not serve needs the engine restarted, which only an operator causes (D41).
        """
        if not pinned:
            # Nothing to release: this engine holds one model for the life of the process, and
            # handing its lifetime back is not something it offers.
            return
        try:
            served = (await client.get("/v1/models")).raise_for_status().json().get("data", [])
        except (httpx.HTTPError, ValueError) as exc:
            raise EngineRefused(f"the engine did not say what it serves: {exc}") from exc
        if tag in {e.get("id") for e in served if isinstance(e, dict)}:
            return
        on_disk = {m["tag"] for m in self._on_disk()}
        raise EngineRefused(
            f"the engine is not serving {tag}: it serves "
            f"{sorted(e.get('id') for e in served if isinstance(e, dict)) or 'nothing'}. "
            + (
                "The weights are on disk; this engine picks up a model only when it is restarted."
                if tag in on_disk
                else "The weights are not on disk either."
            )
        )

    async def delete(self, client: httpx.AsyncClient, tag: str) -> None:
        """Remove the weights from disk. The engine is not asked: it has no delete, and a model
        it is currently serving is held open by the process until that process restarts."""
        try:
            directory = modelhub.directory_for(self._models_dir, tag)
        except modelhub.HubRefused as no:
            raise EngineRefused(str(no)) from no
        if not directory.is_dir():
            return
        try:
            modelhub.remove(directory)
        except OSError as exc:
            raise EngineRefused(f"could not remove {tag} from disk: {exc}") from exc

    def launch_environment(
        self, workers: int, models_held: int, context: Optional[int] = None, cards_per_copy: int = 1
    ) -> dict[str, str]:
        """The pool's numbers under this engine's names — numbers only, as always.

        `models_held` is deliberately not passed on: one process serves one model here, so a
        count of the pool's whole set is a number this engine could not honour.
        """
        environment = {
            "GPM_VLLM_MAX_NUM_SEQS": str(workers),
            # Never below the engine's own default. The pool's start command has had this floor
            # since a multimodal model refused to start on six workers' 1,536 tokens — but the
            # restart the pool asks for once the weights have landed writes *these* numbers,
            # and without the same floor here it undid the fix (found live: the same refusal,
            # "max_tokens_per_mm_item (2496) is larger than max_num_batched_tokens (1536)",
            # on the next host). The engine's own floor is `max_num_seqs`, which is lower.
            "GPM_VLLM_MAX_NUM_BATCHED_TOKENS": str(max(MIN_BATCHED_TOKENS, workers * TOKENS_PER_SEQUENCE)),
        }
        if context is not None:
            environment["GPM_VLLM_MAX_MODEL_LEN"] = str(context)
        if cards_per_copy > 1:
            # Written only when a model is split, so a host that splits nothing keeps exactly the
            # file it had (D107 is the case of one card per copy).
            environment["GPM_VLLM_CARDS_PER_COPY"] = str(cards_per_copy)
        return environment

    def settings_from_environment(
        self, environment: Optional[dict[str, str]]
    ) -> Optional[dict[str, Optional[int]]]:
        if not environment:
            return None

        def number(name: str) -> Optional[int]:
            value = environment.get(name, "")
            return int(value) if value.isdigit() else None

        applied = {
            "workers": number("GPM_VLLM_MAX_NUM_SEQS"),
            # Always one, and said rather than left blank: the pool compares what it asked for
            # with what was applied, and a missing number reads as "not applied yet".
            "models_held": 1,
            "context": number("GPM_VLLM_MAX_MODEL_LEN"),
        }
        split = number("GPM_VLLM_CARDS_PER_COPY")
        if split and split > 1:
            # Only where written, as the pool only asks for it then (D114).
            applied["cards_per_copy"] = split
        return applied


_ENGINES = {"ollama": OllamaFacts, "vllm": VllmFacts, "whisper-cpp": WhisperCppFacts}


def engine_facts(name: str, settings: Any = None) -> Optional[Any]:
    if name == "onnx":
        # Imported here: it builds on whisper.cpp's module, which imports this one (S15, D179).
        from .onnx_engine import OnnxFacts

        return OnnxFacts(settings)
    if name == "pytorch":
        from .pytorch_engine import PytorchFacts

        return PytorchFacts(settings)
    if name == "container":
        from .container_engine import ContainerFacts

        return ContainerFacts(settings)
    factory = _ENGINES.get(name)
    return factory(settings) if factory else None
