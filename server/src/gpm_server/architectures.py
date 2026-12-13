"""Whether a rented machine's engine image can load the architecture its builds need — known
before money is spent on the machine (DPH-PROFILE-IMAGE).

Two facts, each read off every request path and kept:

- **What a build needs**: the architectures its hub repository's configuration names (the hub's
  reading of its `config.json`, `architectures`), asked of the hub as every other build lookup is —
  no credential, at the pool's pace — and kept by repository.
- **What an image loads**: for an image whose tag names an engine release (`vX.Y.Z`, with the
  suffixes the engine's own builds carry), the architectures the engine's model registry lists at
  that release's tag — read as text, never run: only the keys of the registry's tables, by a strict
  pattern, within a size limit. A release's file never changes, so it is read once.

Anything not read — a gated or absent repository, a hub or a registry away, an answer that is not
one, a tag that names no release (an operator's own image, pinned by digest) — is **unknown**, and
unknown never refuses anything: an operator's pin is trusted, and an air-gapped pool rents as it
did. Only both sides known, and the image's list lacking a build's architecture, refuses.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any, Awaitable, Callable, Iterable, Optional, Sequence

import httpx

#: Where vLLM's model registry is read, by release (`{version}`: `0.35.0`). A module constant, so a
#: test points it elsewhere; the tests hand every read a fake transport besides.
REGISTRY_URL = "https://raw.githubusercontent.com/vllm-project/vllm/v{version}/vllm/model_executor/models/registry.py"
#: The engines whose images are checked, and how a release is read off an image's name: its
#: official repositories (the CUDA one and its ROCm one, D332) and release tags with the suffixes
#: its own builds carry (`-cu129`, D341; `-rocm…`). Any other name — another repository, a nightly,
#: a release candidate, a tag of the operator's own — names no release, and is unknown.
RELEASE_TAGS: dict[str, re.Pattern[str]] = {
    "vllm": re.compile(r"^(?:docker\.io/)?vllm/vllm-openai(?:-rocm)?:v(\d{1,4}\.\d{1,4}\.\d{1,4})"
                       r"(?:-(?:cu\d{2,3}|rocm[0-9.]{0,12}))?(?:@sha256:[0-9a-f]{64})?$"),
}
#: The most a registry file may be: vLLM's is tens of kilobytes; more is not one.
MOST_REGISTRY_BYTES = 2 * 2**20
#: The most the hub's answer about one repository may be.
MOST_HUB_BYTES = 2 * 2**20
#: How long one read may take; past it, the fact is unknown.
TIMEOUT_S = 20.0
#: A fact that could not be read is asked again after this long, not on every pass.
RETRY_S = 15 * 60.0
#: Fewer names than this is a file whose shape changed, not a registry: unknown, never "lists none".
MIN_ENTRIES = 10
#: The most names kept from one registry, and architectures from one build.
MOST_ENTRIES = 5000
MOST_BUILD_ARCHITECTURES = 16
#: A build's configuration is read again after this long: a repository may change it.
BUILD_MAX_AGE_S = 7 * 24 * 3600.0
#: The suffixes of an architecture the engine is checked for: its generative classes. The engine
#: turns a generative class into others it does not list — a sequence classifier, a reward model, a
#: pooling model — so any other class, unlisted, is unknown, never lacking.
CHECKED_SUFFIXES = ("ForCausalLM", "ForConditionalGeneration")
#: Where what was read is kept, in `pool_meta`.
META_KEY = "architectures"
#: How the hub and the registry are reached where a read is handed no transport: the network. The
#: test suite puts one here that reaches nothing, so no test asks either.
default_transport: Optional[httpx.AsyncBaseTransport] = None

#: One table entry of the registry: a quoted class name, a colon, a parenthesis opening its value —
#: `"LlamaForCausalLM": ("llama", "LlamaForCausalLM"),`. Anchored to a line's start and bounded, so a
#: hostile text costs one linear scan.
_ENTRY = re.compile(r'^[ \t]{0,16}"([A-Za-z_][A-Za-z0-9_]{0,127})"[ \t]{0,4}:[ \t]{0,4}\(', re.M)
#: An architecture as a configuration names it: a class name.
_ARCHITECTURE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
#: A hub repository's name, as the pool's other hub lookups take it.
_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")


def checks(engine: str) -> bool:
    """Whether this engine's images are checked at all."""
    return engine in RELEASE_TAGS


def release_of(engine: str, image: str) -> Optional[str]:
    """The engine release an image's tag names (`0.35.0`), or None where it names none."""
    pattern = RELEASE_TAGS.get(engine)
    found = pattern.match(image or "") if pattern is not None else None
    return found.group(1) if found else None


def parse_registry(text: str) -> Optional[frozenset[str]]:
    """The architectures a registry file lists, by its tables' keys — or None where the text does
    not read as one (too few names: its shape changed). Text only: nothing in it is run."""
    names = []
    for found in _ENTRY.finditer(text):
        names.append(found.group(1))
        if len(names) >= MOST_ENTRIES:
            break
    return frozenset(names) if len(set(names)) >= MIN_ENTRIES else None


def build_architectures(answer: Any) -> Optional[tuple[str, ...]]:
    """The architectures the hub's answer about a repository names (`config.architectures`), or
    None where it names none this reads."""
    config = answer.get("config") if isinstance(answer, dict) else None
    listed = config.get("architectures") if isinstance(config, dict) else None
    if not isinstance(listed, list) or not listed or len(listed) > MOST_BUILD_ARCHITECTURES:
        return None
    if not all(isinstance(a, str) and _ARCHITECTURE.match(a) for a in listed):
        return None
    return tuple(dict.fromkeys(listed))


async def _unpaced() -> None:
    return None


async def _read(client: httpx.AsyncClient, url: str, most: int, **kwargs: Any) -> tuple[int, bytes]:
    """One GET's status and body, the body cut off past `most` bytes (a ValueError)."""
    async with client.stream("GET", url, **kwargs) as response:
        if response.status_code != 200:
            return response.status_code, b""
        chunks, size = [], 0
        async for chunk in response.aiter_bytes():
            size += len(chunk)
            if size > most:
                raise ValueError("the answer is larger than any it could be")
            chunks.append(chunk)
        return 200, b"".join(chunks)


def _kind(exc: BaseException) -> str:
    return type(exc).__name__


class Architectures:
    """What each release's registry lists and what each build needs, kept in the database so a
    restart asks neither again; and why a fact is unknown where it could not be read."""

    def __init__(self, db: Any):
        self.db = db
        #: `engine:version` → the architectures its registry lists.
        self.releases: dict[str, frozenset[str]] = {}
        #: hub repository → the architectures its configuration names, and when that was read.
        self.builds: dict[str, tuple[str, ...]] = {}
        self.read_at: dict[str, float] = {}
        #: A fact that could not be read: key → (why, when). Kept in memory: a restart asks again.
        self.unknown: dict[str, tuple[str, float]] = {}
        self._load()

    # --- state ---

    def _load(self) -> None:
        try:
            rows = self.db.query("SELECT value FROM pool_meta WHERE key = ?", (META_KEY,))
            data = json.loads(rows[0]["value"]) if rows else {}
        except Exception:  # noqa: BLE001 - what cannot be read is read again
            return
        if not isinstance(data, dict):
            return
        for key, names in (data.get("releases") or {}).items():
            if isinstance(names, list) and all(isinstance(n, str) for n in names):
                self.releases[str(key)] = frozenset(names)
        for repo, kept in (data.get("builds") or {}).items():
            names = kept.get("architectures") if isinstance(kept, dict) else None
            if isinstance(names, list) and names and all(isinstance(n, str) for n in names):
                self.builds[str(repo)] = tuple(names)
                at = kept.get("read_at")
                self.read_at[str(repo)] = float(at) if isinstance(at, (int, float)) else 0.0

    def _save(self) -> None:
        value = json.dumps({"releases": {k: sorted(v) for k, v in self.releases.items()},
                            "builds": {k: {"architectures": list(v), "read_at": self.read_at.get(k, 0.0)}
                                       for k, v in self.builds.items()}}, sort_keys=True)
        try:
            self.db.execute("INSERT OR REPLACE INTO pool_meta (key, value) VALUES (?, ?)", (META_KEY, value))
        except Exception:  # noqa: BLE001 - kept in memory; read again after a restart
            pass

    # --- what is known ---

    def supported(self, engine: str, image: str) -> Optional[frozenset[str]]:
        """The architectures this image loads, where known; None where not (unknown never refuses)."""
        release = release_of(engine, image)
        return self.releases.get(f"{engine}:{release}") if release else None

    def needs(self, tag: str) -> Optional[tuple[str, ...]]:
        """The architectures this build needs, where known."""
        return self.builds.get(tag)

    def lacking(self, engine: str, image: str, tags: Iterable[str]) -> Optional[tuple[str, str]]:
        """The first build of these this image is known unable to load, as (its architectures as
        words, the build) — or None. A configuration may name several architectures, and the engine
        loads the first it lists, so a build is lacking only where it lists none of them; and only
        where each is a generative class (`CHECKED_SUFFIXES`), which the engine does not make from
        another — both sides known."""
        supported = self.supported(engine, image)
        if supported is None:
            return None
        for tag in tags:
            needed = self.needs(tag)
            if not needed or any(a in supported for a in needed):
                continue
            if all(a.endswith(CHECKED_SUFFIXES) for a in needed):
                return " or ".join(needed), tag
        return None

    def lists_all(self, engine: str, image: str, tags: Sequence[str]) -> bool:
        """Whether this image is known to list an architecture of each of these builds, each known."""
        supported = self.supported(engine, image)
        if supported is None or not tags:
            return False
        return all((needed := self.needs(tag)) is not None and any(a in supported for a in needed) for tag in tags)

    def not_checked(self, engine: str, image: str, tags: Iterable[str]) -> list[str]:
        """Why the check could not be made, where something it needs was not read — empty where it
        was made, or where nothing is to be checked (a tag that names no release: an operator's own
        image, trusted)."""
        release = release_of(engine, image)
        if release is None:
            return []
        said = []
        if f"{engine}:{release}" not in self.releases:
            why = self.unknown.get(f"release:{engine}:{release}", ("not read yet", 0.0))[0]
            said.append(f"{engine} {release}'s model registry ({why})")
        for tag in tags:
            if hub_repo(tag) and tag not in self.builds:
                why = self.unknown.get(f"build:{tag}", ("not read yet", 0.0))[0]
                said.append(f"{tag}'s configuration ({why})")
        return said

    def wanted(self, images: Iterable[tuple[str, str]], tags: Iterable[str],
               now: Optional[float] = None) -> tuple[list[tuple[str, str]], list[str]]:
        """What to read for these (engine, image)s and builds: each release and repository not yet
        known and not failed in the last RETRY_S."""
        now = time.time() if now is None else now

        def due(key: str) -> bool:
            failed = self.unknown.get(key)
            return failed is None or now - failed[1] >= RETRY_S

        releases = []
        for engine, image in images:
            release = release_of(engine, image)
            if release and f"{engine}:{release}" not in self.releases and (engine, release) not in releases \
                    and due(f"release:{engine}:{release}"):
                releases.append((engine, release))
        repos = [tag for tag in dict.fromkeys(tags)
                 if hub_repo(tag) and (tag not in self.builds or now - self.read_at.get(tag, 0.0) >= BUILD_MAX_AGE_S)
                 and due(f"build:{tag}")]
        return releases, repos

    # --- reading ---

    async def refresh(self, releases: Sequence[tuple[str, str]], repos: Sequence[str], *, hub: str,
                      transport: Optional[httpx.AsyncBaseTransport] = None,
                      pace: Callable[[], Awaitable[None]] = _unpaced, timeout_s: float = TIMEOUT_S) -> None:
        """Read each release's registry and each repository's configuration; what could not be read
        is said unknown, with why, and asked again after RETRY_S."""
        if not releases and not repos:
            return
        transport = transport if transport is not None else default_transport
        timeout = httpx.Timeout(timeout_s, connect=min(timeout_s, 10.0))
        changed = False
        async with httpx.AsyncClient(transport=transport, timeout=timeout, follow_redirects=False,
                                     headers={"User-Agent": "gpm-architecture-check"}) as client:
            async def one_release(engine: str, release: str) -> None:
                nonlocal changed
                key = f"release:{engine}:{release}"
                try:
                    status, body = await asyncio.wait_for(
                        _read(client, REGISTRY_URL.format(version=release), MOST_REGISTRY_BYTES), timeout_s)
                except Exception as exc:  # noqa: BLE001 - a registry away changes nothing
                    self.unknown[key] = (f"could not be read: {_kind(exc)}", time.time())
                    return
                if status != 200:
                    self.unknown[key] = (f"answered {status}", time.time())
                    return
                found = parse_registry(body.decode("utf-8", errors="replace"))
                if found is None:
                    self.unknown[key] = ("its text did not read as a registry", time.time())
                    return
                self.releases[f"{engine}:{release}"] = found
                self.unknown.pop(key, None)
                changed = True

            await asyncio.gather(*(one_release(e, r) for e, r in releases))
            for repo in repos:
                key = f"build:{repo}"
                if not hub_repo(repo):
                    continue
                try:
                    await pace()
                    status, body = await asyncio.wait_for(
                        _read(client, f"{hub.rstrip('/')}/api/models/{repo}", MOST_HUB_BYTES,
                              params=[("expand[]", "config")]), timeout_s)
                except Exception as exc:  # noqa: BLE001 - the hub away changes nothing
                    self.unknown[key] = (f"the hub could not be asked: {_kind(exc)}", time.time())
                    continue
                if status != 200:
                    words = {401: "the hub refused it: gated or private", 403: "the hub refused it: gated or private",
                             404: "the hub has no such repository"}.get(status, f"the hub answered {status}")
                    self.unknown[key] = (words, time.time())
                    continue
                try:
                    found = build_architectures(json.loads(body))
                except Exception:  # noqa: BLE001 - any answer that is not one (deep nesting included)
                    found = None
                if found is None:
                    self.unknown[key] = ("its configuration names no architecture this reads", time.time())
                    continue
                self.builds[repo] = found
                self.read_at[repo] = time.time()
                self.unknown.pop(key, None)
                changed = True
        if changed:
            self._save()


def hub_repo(tag: str) -> bool:
    """A build named as a hub repository (`owner/name`), which is what is asked about."""
    return bool(_REPO.match(tag or "")) and not tag.startswith("upload/")


def refusal_words(engine: str, image: str, architecture: str, tag: str, profile: Optional[str]) -> str:
    """Why a machine is not rented from this image, in the words every refusal of it uses."""
    where = f"rented.profile_images.{profile}" if profile else "rented.profile_images"
    return (f"the {engine} image this machine would start from ({image}) does not list {architecture}, which {tag} "
            f"needs; name an image for its profile ({where}) or wait for a {engine} release that lists it")


def images_for(config: Any, tracker: Any, engine: str, profile: Optional[str] = None,
               platform: Optional[str] = None, tags: Sequence[str] = (),
               without_profile_image: bool = False,
               images_lacking: Optional[dict[str, set[str]]] = None) -> list[str]:
    """The images a machine of this engine (and profile) may start from, before an offer says its
    driver — the candidates the chooser (`Fleet.image_for`) picks among, in its order. Empty where
    nothing is checked: a container build (its image is the build), an engine not checked, a
    profile's own image (the operator's pin, trusted) unless `without_profile_image`, or a pinned
    image on a platform whose image the engine names apart (refused at load)."""
    from .config import engine_platform_image, platform_image_apart, platform_image_suffix
    from .engines import EngineNotFound, get_engine

    if config.rented is None or not checks(engine):
        return []
    builds = dict(config.rented.model_profiles.get(profile) or {}) if profile else {}
    if (config.container_build_of(builds) if builds else None) is not None:
        return []
    if profile and not without_profile_image and config.rented.profile_images.get(profile) is not None:
        return []
    try:
        found = get_engine(engine)
    except EngineNotFound:
        return []
    setup = config.rented_setup(engine)
    needs = config.image_needs(tags, engine)
    shipped = config.rented_image(engine)
    if platform is not None and platform_image_apart(found, platform):
        if not setup.tracks_latest or needs:
            return []
        followed = tracker.platform_image(engine, platform_image_suffix(found, platform) or "", platform) \
            if tracker is not None else None
        image = followed[0] if followed is not None else engine_platform_image(found, shipped, platform)
        return [image] if image else []
    if setup.tracks_latest and not needs:
        fallback = [(shipped, None, "")]
        lines = tracker.images(engine, fallback) if tracker is not None else fallback
        return [image for image, _, _ in lines]
    if not setup.images and not needs:
        return [shipped]
    lacking = images_lacking or {}
    return [i.image for i in setup.images
            if needs <= set(i.capabilities) and not needs & lacking.get(i.image, set())]


def subjects(config: Any) -> list[tuple[Optional[str], str, dict[str, str]]]:
    """Each kind of machine the shared lease may rent whose images are checked, as (profile, engine,
    {model: build}): each rented profile's, or — renting without profiles — `rented.engine`'s with
    the builds of what it rents for."""
    if config.rented is None or not config.rented.set_up:
        return []  # nothing is rented until renting is set up (D172)
    found: list[tuple[Optional[str], str, dict[str, str]]] = []
    if config.rented.rent_profiles:
        for name in config.rented.rent_profiles:
            engine = config.profile_engine(name)
            if checks(engine):
                found.append((name, engine, dict(config.rented.model_profiles.get(name) or {})))
        return found
    engine = config.rented_engine()
    if not checks(engine):
        return []
    from .catalog import variants_for_host

    models = (list(config.rented.models) if config.rented.models is not None else list(config.pool.model_set))
    variants = variants_for_host(models, config.catalog, config.rented_capabilities(engine), engine)
    found.append((None, engine, {m: group[0].tag for m, group in variants.items() if group}))
    return found


def warnings_for(config: Any, tracker: Any, known: Architectures) -> list[str]:
    """What `gpm config validate`, `plan` and a model's Add say of a file's rented builds: each whose
    image is known not to list its architecture — never a refusal; the file is the operator's — and,
    once, what could not be checked."""
    said: list[str] = []
    unread: list[str] = []
    for profile, engine, builds in subjects(config):
        tags = list(builds.values())
        candidates = images_for(config, tracker, engine, profile, _first_platform(config, profile, engine), tags)
        if not candidates:
            continue
        lacking = [known.lacking(engine, image, tags) for image in candidates]
        whose = f"rented.model_profiles.{profile}" if profile else "rented machines"
        if all(lacking):
            architecture, tag = lacking[0]  # type: ignore[misc]
            said.append(f"{whose}: {refusal_words(engine, candidates[0], architecture, tag, profile)} — "
                        "nothing is rented for it until then")
        for image in candidates[:1]:
            unread += [why for why in known.not_checked(engine, image, tags) if why not in unread]
    if unread:
        said.append(f"architecture not checked: {'; '.join(unread)} — a machine is rented as before")
    return said


def _first_platform(config: Any, profile: Optional[str], engine: str) -> Optional[str]:
    if profile:
        return next(iter(config.profile_platforms(profile)), None)
    return next(iter(config.rented_accelerators(engine)), None)


def to_read(config: Any, tracker: Any, known: Architectures,
            also: Sequence[str] = ()) -> tuple[list[tuple[str, str]], list[str]]:
    """What the supervisor reads for this file: each candidate image's release, and each rented
    build's repository — with what the pool's profiles would start from without their own images,
    so it can say when one may go. `also`: more builds to read — a workload's machines'."""
    images: list[tuple[str, str]] = []
    tags: list[str] = list(also)
    if also and config.rented is not None:
        for engine in RELEASE_TAGS:
            images += [(engine, image) for image in images_for(config, tracker, engine,
                                                                platform=_first_platform(config, None, engine))]
    for profile, engine, builds in subjects(config):
        names = list(builds.values())
        tags += names
        platform = _first_platform(config, profile, engine)
        for image in images_for(config, tracker, engine, profile, platform, names, without_profile_image=True):
            images.append((engine, image))
    return known.wanted(images, tags)


def unneeded_profile_images(config: Any, tracker: Any, known: Architectures) -> dict[str, str]:
    """Each rented profile with its own image whose engine's own image would now do — the first the
    engine's setup would give it lists every architecture of its builds, each known — with words
    saying so. Never acted on: the pin is the operator's to remove."""
    found: dict[str, str] = {}
    if config.rented is None or not config.rented.profile_images:
        return found
    for profile, engine, builds in subjects(config):
        own = config.rented.profile_images.get(profile) if profile else None
        if own is None:
            continue
        tags = list(builds.values())
        platform = _first_platform(config, profile, engine)
        candidates = images_for(config, tracker, engine, profile, platform, tags, without_profile_image=True)
        if candidates and known.lists_all(engine, candidates[0], tags):
            found[profile] = (f"rented.profile_images.{profile} ({own.image}) may be removed: {candidates[0]}, which "
                              f"the {engine} engine would start its machines from, lists every architecture its "
                              f"builds need ({', '.join(sorted({a for t in tags for a in known.needs(t) or ()}))})")
    return found


def known_lacking(known: Architectures, engine: str, images: Iterable[str],
                  tags: Sequence[str]) -> Optional[tuple[str, str, str]]:
    """Where every one of these images is known not to list a build's architecture: the first
    image with what it lacks (image, architecture, build). None where any may serve, or none is
    given."""
    first: Optional[tuple[str, str, str]] = None
    listed = list(images)
    if not listed:
        return None
    for image in listed:
        lacking = known.lacking(engine, image, tags)
        if lacking is None:
            return None
        first = first or (image, *lacking)
    return first

