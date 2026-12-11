"""The engine images rented hosts start from, kept current (D177), each platform's apart (D316).

A pool that names no image — or `rented.image: latest` — rents each new host from the **newest
stable release of its engine's official image**, found in the registry by the supervisor, off
every request path, every `REFRESH_S`. Only the engine's own repository, by a table here; only
release tags (digits and dots, as each engine writes them): never a nightly, a release candidate,
another accelerator's build or a floating tag. What is chosen is a version tag, the same pinned
form an operator writes (threat model T10), recorded with the digest the registry gave for it.

An engine whose machines may be of another platform, whose image it publishes apart (Ollama's AMD
cards, `0.40.15-rocm`, D309), follows that image as a line of its own wherever a search may rent
such a machine (D316): the newest release whose image for the platform is listed for x86-64. Each
platform's line is judged by its own machines alone, so the two makers' machines may run
different releases; neither line waits on, nor is moved by, the other. An engine that publishes
that image in a repository of its own (vLLM's `vllm/vllm-openai-rocm`, D332) has a line
here for it, for that platform alone (`Track.platform`), followed, judged and dropped the same way.

A new version must prove itself, on each platform apart. Until a host of the platform started from
it has served, it is on trial there: a host from it whose engine never answers counts against it,
and after `FAILURES_TO_DROP` such hosts it is dropped for that platform — its machines go back to
the version before on that platform, or to the engine's shipped version where there was none, and
never take the dropped one again on their own, saying so. Hosts already running keep their image;
rented hosts are short-lived, so the pool turns over by itself.

A line the engine no longer publishes releases of is **pinned** (`PINNED`, D-CU129-PINNED): its
last release, named by its digest, after the followed lines and matched to a machine's driver as
they are — never asked about, never on trial, never dropped, never moved to a newer release.
vLLM's CUDA 12.9 build (`-cu129`) is one: a machine whose driver is below the plain line's floor
but at or above its own starts from `v0.32.0-cu129`, and what vLLM 0.32 cannot serve it does not.

A pool that names an image (`rented.image`, `rented.images`) is held to it: nothing here runs.
"""

from __future__ import annotations

import dataclasses
import json
import re
import time
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

import httpx

#: How often the registry is asked; and how long after a failed ask it is asked again.
REFRESH_S = 6 * 3600.0
RETRY_S = 15 * 60.0
#: Hosts from a version on trial whose engine never answered, before the version is dropped. Two,
#: so one bad machine — a dead card, a provider's hiccup — does not drop a good release.
FAILURES_TO_DROP = 2
#: A registry answer is a few hundred kilobytes; anything past this is not one.
MAX_ANSWER_BYTES = 4 * 1024 * 1024
#: Where tags are listed. Docker Hub's public API needs no account.
REGISTRY = "https://hub.docker.com/v2/repositories/{repo}/tags?page_size=100&ordering=last_updated"
#: The key the tracker's state is kept under in `pool_meta`.
META_KEY = "engine_images"


@dataclasses.dataclass(frozen=True)
class Track:
    """One image line of an engine: its official repository, which of its tags are releases,
    and the accelerator driver a build of that line needs (None: the offer policy's floor)."""

    key: str
    repo: str
    #: Release tags of this line, the version's numbers as groups.
    pattern: str
    min_driver: Optional[str] = None
    note: str = ""
    #: The platform whose machines alone start from this line, where it is not the engine's first
    #: (`accelerators`): an image the engine publishes in a repository of its own for it
    #: (`image_repository`, D332). Followed only where a search may rent such a machine, never
    #: matched to a driver — `min_driver` is NVIDIA's numbering — and judged by those machines alone.
    platform: Optional[str] = None


#: The official image lines of each engine that are followed. Newest driver line first: a machine
#: of the engine's first platform gets the first whose driver floor it meets (D92); a line for
#: another platform after them. A line no longer published is pinned instead (`PINNED`).
TRACKS: dict[str, tuple[Track, ...]] = {
    "ollama": (
        Track("ollama", "ollama/ollama", r"^(\d+)\.(\d+)\.(\d+)$", note="Ollama's own image"),
    ),
    "vllm": (
        Track("vllm", "vllm/vllm-openai", r"^v(\d+)\.(\d+)\.(\d+)$", min_driver="580",
              note="vLLM's own image, CUDA 13"),
        # vLLM's ROCm build: its own repository, the same release tags; `vX.Y.Z` is its default ROCm
        # (also tagged `vX.Y.Z-rocm<N>`), x86-64 alone (D332).
        Track("vllm-rocm", "vllm/vllm-openai-rocm", r"^v(\d+)\.(\d+)\.(\d+)$",
              note="vLLM's own ROCm image", platform="rocm"),
    ),
}


@dataclasses.dataclass(frozen=True)
class Pinned:
    """An image line of an engine's first platform that is no longer followed (D-CU129-PINNED):
    the engine publishes no newer release of it, so its last release is used as it is — named by
    its digest, never asked about, never on trial, never dropped. Matched to a machine's driver
    after the followed lines: its floor is below each of theirs."""

    key: str
    repo: str
    #: The release as the engine published it, kept in the name so every reason says which it is.
    tag: str
    #: The digest Docker Hub's public API gave for the tag (its multi-platform index): what a
    #: machine pulls, the tag beside it not read.
    digest: str
    min_driver: str
    note: str = ""

    @property
    def image(self) -> str:
        return f"{self.repo}:{self.tag}@{self.digest}"


#: The pinned lines of each engine's first platform, newest driver first.
PINNED: dict[str, tuple[Pinned, ...]] = {
    "vllm": (
        # vLLM's CUDA 12.9 build, for drivers below the plain line's 580: vLLM published no `-cu129`
        # release after v0.32.0 (2026-10-18), so it is held there; no later vLLM's feature is
        # brought to it (owner, 2026-12-11).
        Pinned("vllm-cu129", "vllm/vllm-openai", "v0.32.0-cu129",
               "sha256:bc0445dac61accbf1c3b17fbb524a71eee0b1b32f55ba45952095e3be8991c3f", min_driver="550",
               note="vLLM 0.32.0's own image, CUDA 12.9, for older drivers — pinned: vLLM publishes no newer "
                    "CUDA 12.9 release, so what vLLM 0.32 cannot serve, these machines do not"),
    ),
}


def pinned(engine: str) -> tuple[Pinned, ...]:
    return PINNED.get(engine, ())


def tracked(engine: str) -> tuple[Track, ...]:
    return TRACKS.get(engine, ())


def first_platform_tracks(engine: str) -> tuple[Track, ...]:
    """The engine's lines for its first platform: those a machine is matched to by driver (D92)."""
    return tuple(t for t in tracked(engine) if t.platform is None)


def platform_track(engine: str, platform: str) -> Optional[Track]:
    """The engine's line for another platform's own repository (D332), or None."""
    return next((t for t in tracked(engine) if t.platform == platform), None)


def _followed(engine: str, platforms: Optional[Mapping[str, Sequence[str]]]) -> tuple[Track, ...]:
    """The engine's lines followed now: its first platform's, and another platform's own only where
    a search may rent its machines on that platform (`platforms`, by engine)."""
    wanted = set((platforms or {}).get(engine, ()))
    return tuple(t for t in tracked(engine) if t.platform is None or t.platform in wanted)


def _for_x86(tag: dict[str, Any]) -> bool:
    """Whether a listed tag has an image for x86-64 — or does not say which it has."""
    images = tag.get("images")
    return not (isinstance(images, list) and images and not any(
        isinstance(i, dict) and i.get("architecture") == "amd64" for i in images))


def newest(tags: Any, track: Track, dropped: set[str] = frozenset(), suffix: str = "") -> Optional[tuple[str, str]]:
    """The newest release of this line whose image the registry lists for x86-64 — with `suffix`,
    the same release's image for another of the engine's platforms (Ollama's `-rocm`, D309) — and
    that image's digest; never a release dropped. Versions compare by their numbers, never by date
    or by the order listed. The release is returned as the line writes it (`0.40.15`), without the
    suffix."""
    pattern = re.compile(track.pattern)
    best: Optional[tuple[tuple[int, ...], str, str]] = None
    for tag in tags if isinstance(tags, list) else []:
        if not isinstance(tag, dict) or not isinstance(tag.get("name"), str):
            continue
        name = tag["name"]
        if len(name) > 128 or not name.endswith(suffix):
            continue
        release = name[: len(name) - len(suffix)]
        match = pattern.match(release)
        if not match or release in dropped or not _for_x86(tag):
            continue
        version = tuple(int(n) for n in match.groups())
        digest = tag.get("digest") if isinstance(tag.get("digest"), str) else ""
        if best is None or version > best[0]:
            best = (version, release, digest)
    return (best[1], best[2]) if best else None


async def _fetch(url: str) -> bytes:
    async with httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=10.0), follow_redirects=False) as client:
        async with client.stream("GET", url) as response:
            response.raise_for_status()
            chunks, size = [], 0
            async for chunk in response.aiter_bytes():
                size += len(chunk)
                if size > MAX_ANSWER_BYTES:
                    raise ValueError("the registry's answer is larger than any list of tags")
                chunks.append(chunk)
            return b"".join(chunks)


def _fresh() -> dict[str, Any]:
    """One platform's line: the release its machines start from, the one before, whether it has
    served, what was dropped, and `last_proven` — the last release that served on these machines,
    what a drop goes back to."""
    return {"tag": None, "digest": "", "previous": None, "last_proven": None, "proven": False,
            "failures": 0, "dropped": [], "changed_at": None}


def _upgraded(state: dict[str, Any]) -> dict[str, Any]:
    """A line's state as this version keeps it. State saved before D316 held one line for every
    platform, with `with`: the suffixes of its release's images for other platforms seen listed,
    which those machines started from. Each becomes that platform's own line at the same release —
    no machine's version changes with the upgrade — on trial, since a release was never judged on
    another platform's machines, and with what was dropped, which no machine took then. A line
    that does not say which release last served takes its own if it served, else the release
    before, as a line going back took it to have."""
    state.setdefault("asked_with", [])
    state.setdefault("last_proven", state.get("tag") if state.get("proven") else state.get("previous"))
    platforms = state.setdefault("platforms", {})
    for suffix in state.pop("with", None) or []:
        if isinstance(suffix, str) and suffix and state.get("tag") and suffix not in platforms:
            platforms[suffix] = {**_fresh(), "tag": state["tag"], "changed_at": state.get("changed_at"),
                                 "dropped": list(state.get("dropped") or [])}
    for line in platforms.values():
        for key, value in _fresh().items():
            line.setdefault(key, value)
    return state


class ImageTracker:
    """Which image each tracked line rents from now, for each platform, and why; kept in the
    database so a restart neither forgets a dropped version nor asks the registry again at once."""

    def __init__(self, db: Any, events: Any, fetch: Optional[Callable[[str], Awaitable[bytes]]] = None):
        self.db = db
        self.events = events
        self.fetch = fetch or _fetch
        self.state: dict[str, dict[str, Any]] = self._load()
        #: Why the registry could not be asked, the last time it could not; None when it could.
        self.problem: Optional[str] = None
        self._next_try = 0.0
        self._engines: dict[str, Any] = {}

    # --- state ---

    def _load(self) -> dict[str, dict[str, Any]]:
        try:
            rows = self.db.query("SELECT value FROM pool_meta WHERE key = ?", (META_KEY,))
            data = json.loads(rows[0]["value"]) if rows else {}
            if not isinstance(data, dict):
                return {}
            # A line no longer followed (`vllm-cu129`, pinned since D-CU129-PINNED) is let go.
            followed = {track.key for tracks in TRACKS.values() for track in tracks}
            return {key: _upgraded(line) for key, line in data.items()
                    if isinstance(line, dict) and key in followed}
        except Exception:  # noqa: BLE001 - a state that cannot be read is started afresh
            return {}

    def _save(self) -> None:
        self.db.execute("INSERT OR REPLACE INTO pool_meta (key, value) VALUES (?, ?)",
                        (META_KEY, json.dumps(self.state, sort_keys=True)))

    def line(self, track: Track) -> dict[str, Any]:
        """The line's state: its engine's first platform's at the top; each other platform's under
        `platforms`, by the suffix its image tag adds (D316); `asked_with`, the suffixes the
        registry was last asked about."""
        return self.state.setdefault(track.key, {"repo": track.repo, **_fresh(), "checked_at": None,
                                                  "asked_with": [], "platforms": {}})

    @staticmethod
    def _of(state: dict[str, Any], suffix: str) -> dict[str, Any]:
        return state if not suffix else state["platforms"].setdefault(suffix, _fresh())

    def _platform(self, engine: str, suffix: str) -> str:
        """The platform whose machines an image with this suffix is for, as the engine says it
        (`image_tag_suffix`: `rocm`); its first (`accelerators`: `cuda`) for none."""
        from .config import engine_accelerators

        found = self._engine_class(engine)
        if not suffix:
            return (engine_accelerators(found) if found is not None else ("cuda",))[0]
        said = getattr(found, "image_tag_suffix", None) or {}
        return next((p for p, s in said.items() if s == suffix), suffix.lstrip("-") or suffix)

    def _platform_of(self, engine: str, track: Track, suffix: str) -> str:
        """The platform whose machines this line's image (with `suffix`) is for: a line for another
        platform's own repository says it (D332); else as the engine names the suffix."""
        return track.platform or self._platform(engine, suffix)

    def _elsewhere(self, engine: str, track: Track, state: dict[str, Any], suffix: str) -> str:
        """What the engine's other platforms' machines start from, where it is another release
        than this platform's: the two makers' machines may run different versions (D316), and the
        event says so — from a line of another platform's own repository, the first platform's
        first line; from that line, each other platform's line followed (D332)."""
        tag = self._of(state, suffix)["tag"]
        said = []
        for other in ("", *sorted(state.get("asked_with") or [])):
            theirs = self._of(state, other)["tag"]
            if other != suffix and theirs != tag:
                said.append(f"; {self._platform(engine, other)} hosts start from "
                            + (f"{track.repo}:{theirs}{other}" if theirs else "the shipped version's image"))
        first = first_platform_tracks(engine)[:1]
        if track.platform is not None:
            others = first
        elif first and track.key == first[0].key and not suffix:
            others = tuple(t for t in tracked(engine) if t.platform is not None
                           and (self.state.get(t.key) or {}).get("followed"))
        else:
            others = ()
        for other_track in others:
            theirs = (self.state.get(other_track.key) or {}).get("tag")
            if theirs != tag:
                said.append(f"; {self._platform_of(engine, other_track, '')} hosts start from "
                            + (f"{other_track.repo}:{theirs}" if theirs else "the shipped version's image"))
        return "".join(said)

    # --- asking the registry ---

    def due(self, engines: list[str], also: Optional[Mapping[str, Sequence[str]]] = None,
            platforms: Optional[Mapping[str, Sequence[str]]] = None) -> bool:
        """Whether the registry is to be asked: `REFRESH_S` after it last was — or at once where a
        line is now to be followed for another platform it was not asked about (`also`, by engine:
        a search for AMD's cards put in the file, D309; `platforms`, by engine: the same for a line
        of another platform's own repository, D332, never asked before)."""
        now = time.time()
        if now < self._next_try:
            return False
        lines = [(e, t, self.line(t)) for e in engines for t in _followed(e, platforms)]
        if any(set((also or {}).get(e, ())) - set(line.get("asked_with") or [])
               for e, t, line in lines if t.platform is None):
            return True
        if any(t.platform is not None and not line.get("followed") for _, t, line in lines):
            return True
        return any(now - (line.get("checked_at") or 0) >= REFRESH_S for _, _, line in lines)

    async def refresh(self, engines: list[str], also: Optional[Mapping[str, Sequence[str]]] = None,
                      platforms: Optional[Mapping[str, Sequence[str]]] = None) -> None:
        """Ask the registry for each line's newest release and take it where it is new. A failure
        keeps what each line has, and is asked again after `RETRY_S`. `also`, by engine: the
        suffixes of the images for the other platforms a search may rent its machines on
        (`PoolConfig.rented_image_suffixes`, D309) — each followed as a line of its own (D316), a
        release taken for it only where its image for it is listed for x86-64. `platforms`, by
        engine: those platforms (`PoolConfig.rented_platforms_apart`) — a line of a platform's own
        repository (D332) is asked about only where its platform is among them, and one no
        longer among them is kept, unasked and unshown, until it is again. No platform's line
        waits on another's: each repository is asked on its own, and one that cannot be asked
        leaves its own lines as they are, the others taking what theirs answered."""
        listings: dict[str, Any] = {}
        failed: dict[str, str] = {}
        for engine in engines:
            for track in _followed(engine, platforms):
                if track.repo in listings or track.repo in failed:
                    continue
                try:
                    body = json.loads(await self.fetch(REGISTRY.format(repo=track.repo)))
                except Exception as exc:  # noqa: BLE001 - the registry being away changes nothing
                    failed[track.repo] = type(exc).__name__
                    continue
                listings[track.repo] = body.get("results") if isinstance(body, dict) else None
        if failed:
            said = ", ".join(f"{repo} ({kind})" for repo, kind in sorted(failed.items()))
            self.problem = f"the registry could not be asked about {said}; the images in use are kept"
            self._next_try = time.time() + RETRY_S
        else:
            self.problem = None
        if not listings:
            return
        now = time.time()
        for engine in engines:
            suffixes = tuple(sorted(set((also or {}).get(engine, ()))))
            followed = _followed(engine, platforms)
            for track in tracked(engine):
                if track.platform is not None and track not in followed and track.key in self.state:
                    self.state[track.key]["followed"] = False  # kept for when a search rents it again
            taken = []
            for track in followed:
                if track.repo not in listings:
                    continue  # its repository could not be asked: kept as it is, asked again later
                state = self.line(track)
                state["checked_at"] = now
                # A line of another platform's own repository has no images apart of its own.
                state["asked_with"] = [] if track.platform is not None else list(suffixes)
                if track.platform is not None:
                    state["followed"] = True
                for suffix in ("", *state["asked_with"]):
                    line = self._of(state, suffix)
                    found = newest(listings.get(track.repo), track, set(line["dropped"]), suffix)
                    if found is None or found[0] == line["tag"]:
                        continue  # an answer that names no release of the line says nothing of it
                    taken.append((track, suffix, line["tag"]))
                    line.update({"previous": line["tag"], "tag": found[0], "digest": found[1], "proven": False,
                                 "failures": 0, "changed_at": now})
            for track, suffix, was in taken:  # said once every platform's line has moved
                state = self.line(track)
                line = self._of(state, suffix)
                platform = self._platform_of(engine, track, suffix)
                image = f"{track.repo}:{line['tag']}{suffix}"
                self.events.record(
                    "engine_image_new",
                    f"rented {platform} hosts of {engine} now start from {image}"
                    + (f" (was {was}{suffix})" if was else "")
                    + f"; on trial until a {platform} host started from it serves"
                    + self._elsewhere(engine, track, state, suffix),
                    numbers={"engine": engine, "line": track.key, "platform": platform, "image": image,
                             "digest": line["digest"], "previous": f"{was}{suffix}" if was else None})
        self._save()

    # --- what is rented from ---

    def images(self, engine: str, fallback: list[tuple[str, Optional[str], str]]) -> list[tuple[str, Optional[str], str]]:
        """(image, min_driver, note) for each line with a version, newest driver first, for the
        engine's first platform; `fallback` — the engine's shipped images — for a pool whose
        registry has never answered. Then each pinned line (D-CU129-PINNED), whose floor is below
        every followed line's: a machine that meets a followed line's floor gets that line."""
        out = []
        for track in first_platform_tracks(engine):
            state = self.line(track)
            if state["tag"]:
                out.append((f"{track.repo}:{state['tag']}", track.min_driver,
                            track.note + ("" if state["proven"] else " — new, on trial")))
        return (out or fallback) + [(p.image, p.min_driver, p.note) for p in pinned(engine)]

    def platform_image(self, engine: str, suffix: str, platform: Optional[str] = None) -> Optional[tuple[str, str]]:
        """The image a machine of another of the engine's platforms starts from (D309, D316): that
        platform's own followed release with the suffix added — `ollama/ollama:0.40.15-rocm` — or,
        where the engine publishes it in a repository of its own, that repository's line's release
        (`vllm/vllm-openai-rocm:v0.35.0`, D332); with its note. None where the platform's line
        holds none (the shipped version's is used)."""
        own = platform_track(engine, platform) if platform is not None else None
        if own is not None:
            line = self.state.get(own.key)
            if line and line["tag"]:
                return (f"{own.repo}:{line['tag']}", own.note + ("" if line["proven"] else " — new, on trial"))
            return None
        if not suffix:
            return None
        for track in first_platform_tracks(engine):
            line = self.line(track)["platforms"].get(suffix)
            if line and line["tag"]:
                return (f"{track.repo}:{line['tag']}{suffix}",
                        track.note + ("" if line["proven"] else " — new, on trial"))
        return None

    def outcome(self, image: Optional[str], served: bool) -> None:
        """A host started from `image` served, or its engine never answered. Only a version on
        trial is judged by it, and only for the platform the image is for (D316): a host from
        `0.40.15-rocm` proves, or counts against, `0.40.15` on AMD's machines alone, NVIDIA's line
        untouched, and the reverse — a fault of one maker's machines never drops a release for the
        other's, nor does a release serving on one prove it on the other."""
        if not image:
            return
        for engine, tracks in TRACKS.items():
            for track in tracks:
                state = self.state.get(track.key)
                if not state:
                    continue
                for suffix in ("", *sorted(state.get("platforms") or {})):
                    line = self._of(state, suffix)
                    if not line["tag"] or image != f"{track.repo}:{line['tag']}{suffix}":
                        continue
                    if not line["proven"]:
                        self._judge(engine, track, state, suffix, served)
                        self._save()
                    return

    def _judge(self, engine: str, track: Track, state: dict[str, Any], suffix: str, served: bool) -> None:
        line = self._of(state, suffix)
        platform = self._platform_of(engine, track, suffix)
        image = f"{track.repo}:{line['tag']}{suffix}"
        if served:
            line.update({"proven": True, "last_proven": line["tag"]})
            self.events.record("engine_image_proven",
                               f"{image} served on a rented {platform} host; no longer on trial for {platform} hosts",
                               numbers={"engine": engine, "platform": platform, "image": image})
            return
        line["failures"] += 1
        if line["failures"] < FAILURES_TO_DROP:
            return
        dropped = line["tag"]
        line["dropped"] = sorted(set(line["dropped"]) | {dropped})
        # Back to the last release that served on these machines; where none has, the one before,
        # still on trial; where there is none, the shipped version's — and the registry is asked
        # again at once for the newest release not dropped, since the shipped one may be the one
        # dropped.
        good = line["last_proven"] if line["last_proven"] not in (None, *line["dropped"]) else None
        back = good or line["previous"]
        line.update({"tag": back, "previous": None, "proven": back is not None and back == good,
                     "failures": 0, "digest": "", "changed_at": time.time()})
        if back is None:
            state["checked_at"] = 0
        self.events.record(
            "engine_image_dropped",
            f"{image}: {FAILURES_TO_DROP} {platform} hosts started from it never answered, so rented {platform} hosts "
            + (f"go back to {track.repo}:{back}{suffix}" if back else "go back to the engine's shipped version's image")
            + "; it is not taken again for them on its own" + self._elsewhere(engine, track, state, suffix),
            numbers={"engine": engine, "platform": platform, "image": image,
                     "back_to": f"{back}{suffix}" if back else None})

    def view(self, engine: str, also: Sequence[str] = (), shipped: Optional[str] = None,
             platforms: Sequence[str] = ()) -> list[dict[str, Any]]:
        """What the console and the status show: each line's image for the engine's first platform
        (`platform`), the one before, and since when; and `platforms`, the same for each other
        platform a search may rent its machines on (`also`: their images' suffixes, D316; under the
        engine's first line, a platform's own repository's line, for each of `platforms` that has
        one, D332) — `image` None where its machines start from the shipped version's
        (`shipped`; each platform's own `shipped`), and `same_release` false where they run another
        release than the first platform's. `platform_images`: those platforms' images followed."""
        shipped_tag = shipped.rsplit(":", 1)[1] if shipped and ":" in shipped.rsplit("/", 1)[-1] else None
        firsts = first_platform_tracks(engine)
        own_lines = [o for o in tracked(engine) if o.platform is not None and o.platform in set(platforms)]
        out = []
        for t in firsts:
            s = self.line(t)
            others: list[tuple[str, str, Optional[Track], dict[str, Any]]] = [
                (self._platform(engine, x), x, None, s["platforms"].get(x) or _fresh()) for x in sorted(set(also))]
            if t is firsts[0]:
                others += [(o.platform or "", "", o, self.state.get(o.key) or _fresh()) for o in own_lines]
            listed = []
            for platform, x, own, p in others:
                repo = own.repo if own is not None else t.repo
                listed.append({
                    "platform": platform, "suffix": x, "repo": repo,
                    "image": f"{repo}:{p['tag']}{x}" if p["tag"] else None, "digest": p["digest"],
                    "previous": f"{repo}:{p['previous']}{x}" if p["previous"] else None,
                    "on_trial": bool(p["tag"]) and not p["proven"], "dropped": [f"{d}{x}" for d in p["dropped"]],
                    "changed_at": p["changed_at"],
                    "same_release": (p["tag"] or shipped_tag) == (s["tag"] or shipped_tag),
                    # What its machines start from while the line holds no release: the shipped
                    # version's image for the platform.
                    "shipped": self._shipped_for(engine, shipped, platform)})
            out.append({"line": t.key, "repo": t.repo, "platform": self._platform(engine, ""),
                        "image": f"{t.repo}:{s['tag']}" if s["tag"] else None,
                        "digest": s["digest"], "previous": f"{t.repo}:{s['previous']}" if s["previous"] else None,
                        "on_trial": bool(s["tag"]) and not s["proven"], "dropped": s["dropped"],
                        "changed_at": s["changed_at"], "checked_at": s["checked_at"], "min_driver": t.min_driver,
                        "note": t.note, "platforms": listed,
                        "platform_images": [p["image"] for p in listed if p["image"]]})
        return out

    def _shipped_for(self, engine: str, shipped: Optional[str], platform: str) -> Optional[str]:
        """The engine's shipped image for a machine of `platform` (`config.engine_platform_image`):
        `ollama/ollama:0.40.15-rocm`, `vllm/vllm-openai-rocm:v0.33.0` — None where it cannot be said."""
        from .config import engine_platform_image

        found = self._engine_class(engine)
        if not shipped or found is None:
            return None
        return engine_platform_image(found, shipped, platform)

    def _engine_class(self, engine: str) -> Any:
        """The engine's plug-in, or None where it is not installed — read once."""
        from .engines.base import available_engines

        if engine not in self._engines:
            try:
                self._engines[engine] = available_engines()[engine].load()
            except Exception:  # noqa: BLE001 - an engine not installed is named by its suffix
                self._engines[engine] = None
        return self._engines[engine]
