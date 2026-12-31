"""The control API — everything that spends money or changes the pool.

docs/spec/console-and-control-api.md. It is served by the **supervisor**, not the router, and
the **admin key is required on every request**, as a header and never a cookie, with `Host` and
`Origin` checked — on loopback too, because any web page open in the same browser can post to
127.0.0.1 (threat model T1). **The app key is refused here** (T3).

Changing configuration never spends money. Spending is a lease or a host preparation, each
behind a call that states the worst case.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import re
import socket
import time
from pathlib import Path
from typing import Any, AsyncIterator, Mapping, Optional, Sequence
from urllib.parse import urlparse

import httpx
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from .. import engine_images, run_limits, whole_answer
from ..app_keys import AppKeyRefused, AppKeyStore
from ..catalog import variants_for_host
from ..config import (
    AUTO_ENGINES,
    COUNTRY_LIMITS,
    HOSTED_ENGINE,
    HUB_REPO,
    PYTORCH_ENGINE,
    TEXT_TO_SPEECH,
    TRAINED_ENGINES,
    Budget,
    ConfigError,
    EngineSetup,
    PoolConfig,
    Variant,
    fetch_hint_of,
)
from ..configplan import (
    CannotEdit,
    Change,
    ConfigStore,
    MachineNow,
    RentedNow,
    StaleVersion,
    _as_yaml,
    containers_turned_on,
    plan_changes,
    remove_key,
    remove_list_item,
    set_in_list_item,
    set_values,
    without_run_limits,
)
from ..contract import CONTRACT_VERSION
from ..directory import (
    HUB,
    DirectoryStore,
    build_memory_bytes,
    build_sizes_gb,
    machine_platform,
    read_directory,
)
from ..engines import (
    DECLARED_INPUTS,
    KINDS,
    UNGUIDED,
    EngineNotFound,
    available_engines,
    get_engine,
    kinds_of,
)
from ..hostcheck import test_connection
from ..hubbuilds import HubUnavailable, valid_search
from ..keys import verify
from ..ledger import LeaseRefused
from ..pytorch_builds import tasks as pytorch_tasks
from ..tls import sources as tls_sources
from ..translate import OPENAI_VOICES
from . import agents
from .service import Supervisor

log = logging.getLogger("gpm.control")

#: A lease's price ceiling was a bid ceiling; it is all-in now, and named for it (D108). Refused
#: by name, so a caller still sending the old field hears why rather than having it ignored.
_BID_CEILING_GONE = (
    "bid_ceiling is gone (D108): a lease tightens the pool's all-in maximum per host-hour with "
    "max_all_in_hourly"
)



def _priced(offer) -> str:
    """How a host or offer is paid for, in the console's words: bid, spot or on demand (D132)."""
    return ("bid" if offer.bidding else "spot") if offer.interruptible else "on_demand"

def _error(status_code: int, error: str, detail: Optional[str] = None) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": error, "detail": detail})


_SPAN = re.compile(r"^(\d+(?:\.\d+)?)([hd])$")


def _span(text: str) -> float:
    """`24h`, `7d`, `30d` — a stats range — in seconds."""
    found = _SPAN.fullmatch(text.strip())
    if found is None:
        raise ValueError(f"range {text!r} is a number of hours or days, as 24h or 7d")
    return float(found.group(1)) * (3600 if found.group(2) == "h" else 86400)


def _same_origin(request: Request, allowed_hosts: set[str]) -> bool:
    """A browser attaches Origin on cross-site requests; a mismatched one is a page on another
    site driving this API."""
    origin = request.headers.get("origin")
    if origin is None:
        return True
    host = urlparse(origin).hostname or ""
    return host in allowed_hosts


def _whole(value: Any, least: int = 1) -> Optional[int]:
    """A whole number an agent said, at least `least` — else None."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= least else None


def _held_on_disk(agent_models: Optional[dict[str, Any]]) -> frozenset[str]:
    """The tags a host's agent reports as on its disk — the fact the engine's own list cannot
    give for an engine that is launched with its models."""
    if not agent_models:
        return frozenset()
    return frozenset(
        entry["tag"] for entry in agent_models.get("models") or []
        if isinstance(entry, dict) and entry.get("on_disk") and isinstance(entry.get("tag"), str)
    )


def _engine_installing(rented: Any, engine: Any) -> Optional[dict[str, Any]]:
    """A rented host's engine while its agent is still installing what runs it (D304), as its facts
    say: nothing is held until it runs, so its silence is the plan and the install is what the
    machine is doing. None for any other host or engine, or once it runs."""
    if rented is None or not getattr(engine, "installed_by_agent", False):
        return None
    said = (getattr(rented, "agent_facts", None) or {}).get("engine")
    stands, words = agents.install_stands(200, said.get("install") if isinstance(said, dict) else None)
    if stands != "installing":
        return None
    return {"answers": False, "expected": True, "installing": True, "detail": words}


def _silent_engine(why: str, rented: Any, *, loads_by_restart: bool) -> dict[str, Any]:
    """An engine that did not answer, said truthfully (D105).

    For an engine that is started once its weights have landed, silence while the agent fetches
    is the plan, not a fault — and "not answering: ReadError" beside a download bar was read as
    one. It is expected silence only once the agent is there: before that the machine may
    still be booting, and the old words are the right ones.
    """
    if loads_by_restart and rented is not None and getattr(rented, "agent", None) is not None:
        if getattr(rented, "restart_asked_at", None) is None:
            return {
                "answers": False, "expected": True,
                "detail": "not started yet — this engine is started once every model it was bought for is on disk",
            }
        return {
            "answers": False, "expected": True,
            "detail": f"starting on the downloaded models, asked {time.time() - rented.restart_asked_at:.0f}s ago; not answering yet",
        }
    return {"answers": False, "detail": why}


def _model_states(
    required: set[str], *, progress: dict[str, Any], agent_models: Optional[dict[str, Any]],
    resident: frozenset[str], available: frozenset[str], loads_by_restart: bool, restart_asked: bool,
    on_demand: "bool | frozenset[str]" = False,
) -> list[dict[str, Any]]:
    """One state per model the host must hold, from every source the pool has (D105).

    In order of certainty: the engine serving it; the agent reporting it failed; the agent
    reporting it loaded; a download in progress (the pool's own, or the agent's); on disk by
    either account; nothing. Each carries the words for that state, so the console does not
    have to invent them. On an `on_demand` host a model on disk is where it should be: its engine
    loads it on first use (D39), so it is not said to be loading. `on_demand` is the host's whole
    set, or the builds held on demand among others pinned (D272).
    """
    by_tag: dict[str, dict[str, Any]] = {}
    for entry in (agent_models or {}).get("models") or []:
        if isinstance(entry, dict) and isinstance(entry.get("tag"), str):
            by_tag[entry["tag"]] = entry
    states: list[dict[str, Any]] = []
    for tag in sorted(required):
        agent = by_tag.get(tag, {})
        pulled = progress.get(tag) or {}
        pulling = agent.get("pulling") or {}
        done = pulled.get("completed") if pulled else pulling.get("completed_bytes")
        total = pulled.get("total") if pulled else pulling.get("total_bytes")
        downloading = bool(pulling) or (bool(pulled) and total and (done or 0) < total)
        state: dict[str, Any] = {"tag": tag}
        if tag in resident or agent.get("loaded"):
            state.update(state="loaded", detail="in memory, serving")
        elif agent.get("error"):
            state.update(state="failed", detail=str(agent["error"]))
        elif isinstance(agent.get("waiting"), str):
            # On disk, held back while its engine moves to a version that serves it (D367).
            state.update(state="waiting", detail=agent["waiting"])
        elif downloading:
            words = f"{(done or 0) / 1e9:.1f} of {total / 1e9:.1f} GB" if total else "download starting"
            if pulled.get("mbps") is not None:
                words += f" at {pulled['mbps']:.0f} Mbps"
            state.update(state="downloading", detail=words, completed=done or 0, total=total)
        elif agent.get("on_disk") or tag in available:
            if loads_by_restart:
                state.update(
                    state="loading" if restart_asked else "on disk",
                    detail=("downloaded; the engine is starting on it" if restart_asked
                            else "downloaded; the engine starts once every model has landed"),
                )
            elif on_demand is True or (not isinstance(on_demand, bool) and tag in on_demand):
                state.update(state="on disk", detail="on disk; the engine loads it on first use")
            else:
                state.update(state="loading", detail="downloaded; loading into memory")
        else:
            state.update(state="not here yet", detail="not on this machine yet")
        states.append(state)
    return states


def _not_ready_view(supervisor: Supervisor, host: Any) -> list[dict[str, Any]]:
    """A configured host's builds that could not be served at its last probe (D277), each with the
    models that name it and its state and words as the host's own view gives them (D105)."""
    if not host.not_ready:
        return []
    try:
        loads_by_restart = bool(getattr(supervisor.engine_for(host), "loads_by_restart", False))
    except Exception:  # noqa: BLE001 - an engine that cannot be loaded is said elsewhere
        loads_by_restart = False
    states = _model_states(
        set(host.not_ready), progress={}, agent_models=_agent_report(host),
        resident=frozenset(host.resident), available=frozenset(host.available),
        loads_by_restart=loads_by_restart, restart_asked=False,
        on_demand=frozenset(tag for tag in host.not_ready if host.residency_of(tag) == "on_demand"),
    )
    names: dict[str, list[str]] = {}
    for name, variants in host.variants.items():
        if variants:
            names.setdefault(variants[0].tag, []).append(name)
    report = _agent_report(host)
    own = {tag: said for tag, said in host.model_residency.items() if tag in host.not_ready}
    unheard = agents.residency_unheard(report, own)
    shown = []
    for state in states:
        tag = state["tag"]
        if host.config.kind == "hosted":
            # A provider's list, not a machine's disk.
            state.update(state="not offered", detail="the provider does not offer it now")
        elif state.get("state") == "loaded":
            # The agent says loaded and the engine did not list it: not servable at the probe.
            state.update(state="loading", detail="the agent reports it loaded; the engine does not list it yet")
        elif state.get("state") == "failed":
            # The agent's words with how often it has tried and when it tries next (D163).
            trouble = agents.model_trouble(report, (tag,))
            if trouble:
                state["detail"] = trouble.removeprefix(f"{tag}: ")
        if unheard and tag in own:
            state["detail"] = (f"{state.get('detail', '')}; its agent does not take a model's own residency "
                               "(gpm-agent older than 0.43.0, D272): upgrade gpm-agent on that machine")
        shown.append(state | {"models": sorted(names.get(tag, []))})
    return shown


def _agent_report(host: Any) -> Optional[dict[str, Any]]:
    """What a configured host's agent last said about the models it was asked to hold, or None
    where it has no agent or did not answer."""
    view = getattr(host, "agent", None)
    return view.models if view is not None and view.reachable else None


def _stage_of(detail: dict[str, Any]) -> str:
    """Where preparing this host has got to, in words, from what is known about it.

    Derived rather than stored, so it cannot drift from the facts it describes.
    """
    if detail.get("state") == "ready":
        waiting = set(detail.get("not_ready") or ())
        models = detail.get("models") or []
        behind = [m for m in models if m.get("tag") in waiting]
        if behind:
            # A host serving some of its models while another is still coming, or failed (D277).
            first = behind[0]
            more = f" (and {len(behind) - 1} more)" if len(behind) > 1 else ""
            return (f"ready — serving {len(models) - len(behind)} of {len(models)} models; "
                    f"{first['tag']} not yet: {first.get('state', '')} — {first.get('detail', '')}{more}")
        if detail.get("set_aside"):
            return f"ready — serving requests, without {', '.join(sorted(detail['set_aside']))}"
        return "ready — serving requests"
    if detail.get("state") == "parked":
        return "parked — stopped, disk kept, billing storage only"
    provider = (detail.get("provider") or {}).get("detail") or ""
    engine = detail.get("engine") or {}
    stage = detail.get("stage") or ""
    models = detail.get("models") or []

    failed = [m for m in models if m.get("state") == "failed"]
    if failed:
        return f"{failed[0]['tag']} failed to start: {failed[0].get('detail', '')}"
    if not engine.get("answers"):
        if engine.get("installing"):
            # Nothing is held until the engine runs (D304): the install is the whole of it now.
            return f"{engine.get('detail')}; its models are fetched once it runs"
        if engine.get("expected"):
            # The engine is silent on purpose: say what the machine is doing instead.
            landed = sum(1 for m in models if m.get("state") in ("on disk", "loading", "loaded"))
            downloading = [m for m in models if m.get("state") == "downloading"]
            if downloading:
                return (f"fetching models: {landed} of {len(models)} on disk; "
                        f"downloading {downloading[0]['tag']} — {downloading[0].get('detail', '')}")
            if models and landed == len(models):
                return "every model is on disk; the engine is starting on them"
            return f"fetching models: {landed} of {len(models)} on disk"
        if "pulling" in provider.lower():
            return f"the provider is still starting the machine: {provider.strip()}"
        return "waiting for the engine to answer — the machine is starting, or the tunnel is not up yet"
    if stage:
        progress = (detail.get("progress") or {}).get(stage.split()[-1] if stage.startswith("downloading") else "")
        if progress and progress.get("total"):
            done, total = progress["completed"] / 1e9, progress["total"] / 1e9
            return f"{stage} — {done:.1f} of {total:.1f} GB"
        return stage
    if engine.get("missing_from_disk"):
        return f"models still to download: {', '.join(engine['missing_from_disk'])}"
    if engine.get("not_loaded"):
        return f"downloaded; loading into memory: {', '.join(engine['not_loaded'])}"
    return "the model set is loaded; waiting for the next probe to mark it ready"


def _built_in_voices(variant: Variant) -> Optional[list[str]]:
    """The voices a speech build is known to speak in by name, for the console's "Try a model"
    (S24): a `pytorch` text-to-speech build's, from its task's packages (D265); OpenAI's own names
    for a hosted build in OpenAI's format (D224), which another provider behind that format may name
    differently. None where the pool knows no names: the console then takes any name typed."""
    if "speech" not in variant.kinds():
        return None
    if variant.engine == PYTORCH_ENGINE and variant.task == TEXT_TO_SPEECH:
        packages = pytorch_tasks().get(TEXT_TO_SPEECH, {}).get("packages", {})
        return list(dict.fromkeys(name for package in packages.values() for name in package.get("voices", {})))
    if variant.engine == HOSTED_ENGINE:
        return sorted(OPENAI_VOICES)
    return None


def _fetch_pattern(engine: Any) -> Optional[str]:
    """The pattern a build must match for this engine to fetch it as written, or None for any —
    `PoolConfig._fetches`' rule, as text a browser can match with."""
    pattern = getattr(engine, "build_tag", None)
    if pattern is not None:
        return pattern.pattern
    return HUB_REPO.pattern if getattr(engine, "builds_on_hub", False) else None


def engine_offers() -> dict[str, Any]:
    """What each installed engine's own start can switch on, and whether its builds can be
    looked up on a model hub (D100) — the editor's checkboxes, from the engines themselves."""
    offers: dict[str, Any] = {}
    for name in sorted(available_engines()):
        try:
            engine = get_engine(name)
        except EngineNotFound:
            continue
        offers[name] = {
            # What it can serve (D142), so a profile's build it cannot is said before saving.
            "kinds": sorted(kinds_of(engine)),
            "builds_on_hub": bool(getattr(engine, "builds_on_hub", False)),
            # Whether a profile may split its models across a group of cards (D114).
            "splits_across_cards": bool(getattr(engine, "splits_across_cards", False)),
            # What a build of it must look like to be fetched as written (D211): its own tag rule, a
            # hub repository where it builds from the hub, or anything — so the console holds a
            # profile's builds to the rule the file does, without naming engines.
            "fetch_pattern": _fetch_pattern(engine),
            "fetch_hint": fetch_hint_of(engine),
            "options": {
                key: {"label": option.label, "families": list(option.families)}
                for key, option in (getattr(engine, "options", None) or {}).items()
            },
        }
    return offers


#: Why a machine whose agent chooses its engine (D161) takes no new build from the panel (D260).
_AUTO_WORDS = ("{host}'s agent chooses its engine from the machine (engine: auto), so a model it holds needs a build "
               "for each engine it may choose: add them on the Configuration screen, and the model is then offered "
               "here from the catalog")

#: A name the pool may call a model by, as a request or the catalog names it.
_MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")


def _engine_of_unmarked(config: PoolConfig) -> str:
    """The engine a build that names none has been serving: the rented hosts' where the pool has
    no hosts of its own — they run vLLM unless told otherwise (D147) — and otherwise the pool's
    own engine, which its configured hosts run."""
    if config.rented is not None and not any(not h.disabled for h in config.hosts):
        return config.rented_engine()
    return config.engine


def _with_builds(text: str, config: PoolConfig, name: str, builds: dict[str, str], workloads_only: bool = False) -> str:
    """`text` with the catalog entry for `name` holding `builds` — one per engine — and every
    build it already had for other engines (D98, D101).

    Two things are done because getting them wrong is silent: a build written before the pool
    ran two engines names none, so it is marked as the pool's own engine's — otherwise a vLLM
    host could be handed an Ollama tag to fetch from a model hub; and a model with no entry keeps
    being served under its own name by the engine it was written for.
    """
    entry = config.catalog.get(name)
    before = [v.model_dump(exclude_defaults=True) for v in entry.variants] if entry else []
    unmarked = _engine_of_unmarked(config)
    if entry is not None:
        variants = [v | {"engine": v.get("engine") or unmarked} for v in before]
    elif workloads_only:
        variants = []  # no shared host serves it, so no build of the pool's own engine is implied
    else:
        variants = [{"tag": name, "engine": unmarked}]
    for engine, tag in builds.items():
        # A build sent again is kept as written — what it serves and takes, its size — not
        # reduced to its name (D143).
        kept = next((v for v in variants if v.get("engine") == engine and v.get("tag") == tag), None)
        variants = [v for v in variants if v.get("engine") != engine]
        variants.append(kept or {"tag": tag, "engine": engine})
    written = {"variants": variants, **({"workloads_only": True} if workloads_only else {})}
    if entry is not None and variants == before and entry.workloads_only == workloads_only:
        return text  # nothing about this model changes
    if entry is None and not workloads_only and variants == [{"tag": name, "engine": unmarked}]:
        return text  # served under its own name by the pool's engine: no entry needed
    if entry is not None:
        return set_values(text, ("catalog", name), written)
    try:
        return set_values(text, ("catalog",), {name: written})
    except CannotEdit:
        return set_values(text, (), {"catalog": {name: written}})


def _profile_build(build: str) -> bool:
    """A build a profile may name: a model's name as the catalog writes it, or a container build's
    image by digest (D183) — a profile of its own beside other engines' since D211."""
    if _MODEL_NAME.match(build):
        return True
    try:
        return bool(get_engine("container").build_tag.match(build))
    except EngineNotFound:
        return False


#: A model profile's name, as an operator would write it.
_PROFILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,39}$")


def _with_variants(
    text: str, config: PoolConfig, name: str, variants: list[dict[str, Any]],
    traits: Optional[dict[str, dict[str, Any]]] = None,
) -> str:
    """`text` with each of `variants` in the catalog entry for `name`, **after** those already
    there (D111): a profile names its build outright, and adding one must not move what any
    other host resolves the model to. A build already listed is kept as it is — except for
    what `traits` says it serves and takes, by tag (D143), a None there removing the field."""
    entry = config.catalog.get(name)
    before = [v.model_dump(exclude_defaults=True) for v in entry.variants] if entry else []
    unmarked = _engine_of_unmarked(config)
    if entry is not None:
        # A build that names no engine is marked with the one it has been serving only when a
        # build for another engine joins it — otherwise it is left as written, and saying what
        # it serves or takes changes nothing else about it.
        current = [v | {"engine": v.get("engine") or unmarked} for v in before] if variants else [dict(v) for v in before]
    elif any(v["tag"] == name for v in variants):
        current = []
    else:
        # Served under its own name until now: that stays its first build.
        current = [{"tag": name, "engine": unmarked} if variants else {"tag": name}] if name in config.pool.model_set else []
    tags = {v["tag"] for v in current}
    for variant in variants:
        if variant["tag"] not in tags:
            current.append(variant)
            tags.add(variant["tag"])
    for variant in current:
        for key, value in (traits or {}).get(variant["tag"], {}).items():
            if value is None:
                variant.pop(key, None)
            else:
                variant[key] = value
    if entry is not None and current == before:
        return text
    if entry is not None:
        return set_values(text, ("catalog", name), {"variants": current})
    try:
        return set_values(text, ("catalog",), {name: {"variants": current}})
    except CannotEdit:
        return set_values(text, (), {"catalog": {name: {"variants": current}}})


def _traits_from(item: Any) -> tuple[dict[str, Any], Optional[str]]:
    """`serves` and `inputs` as sent for a build (D143), or why they cannot be: each a list of
    known names, or null for "not said". Only the fields sent are returned."""
    said: dict[str, Any] = {}
    for key, known, may_be_empty in (("serves", KINDS, False), ("inputs", DECLARED_INPUTS, True)):
        if not isinstance(item, dict) or key not in item:
            continue
        value = item[key]
        if value is None:
            said[key] = None
            continue
        if not isinstance(value, list) or not all(isinstance(v, str) and v in known for v in value):
            return {}, f"`{key}` is a list of {sorted(known)}, or null"
        if not value and not may_be_empty:
            return {}, f"`{key}` names at least one of {sorted(known)}, or is null"
        said[key] = list(dict.fromkeys(value))
    return said, None


#: At most this many of an agent's reasons against vLLM are shown, each at most this long.
_REASONS, _REASON_CHARS = 6, 300


def _engine_choice(host: Any) -> Optional[dict[str, Any]]:
    """What an `auto` host's agent chose, and why not vLLM where it did not (D161) — from its facts,
    validated: an engine `auto` may choose, and a few short lines of reasons; anything else is no
    choice. While the agent is silent, the choice the pool still uses, said as such
    (`said_now: false`)."""
    view = host.agent
    facts = (view.facts or {}) if view is not None and view.reachable else None
    engine = facts.get("engine") if facts is not None else None
    choice = engine.get("choice") if isinstance(engine, dict) else None
    if isinstance(choice, dict) and choice.get("engine") in AUTO_ENGINES:
        reasons = choice.get("reasons")
        reasons = [agents.printable(r, _REASON_CHARS) for r in reasons if isinstance(r, str) and r][:_REASONS] \
            if isinstance(reasons, list) else []
        return {"engine": choice["engine"], "reasons": reasons, "said_now": True}
    if facts is None and getattr(host, "chosen_engine", None) is not None:
        return {"engine": host.chosen_engine, "reasons": [], "said_now": False}
    return None


def _host_can_serve(config: PoolConfig, host: Any, name: str, added: list[dict[str, Any]]) -> bool:
    """Could this configured host serve `name`, with the builds being added for it? Under `auto`,
    on either engine its agent may choose (D161)."""
    return all(_host_can_serve_on(config, host, name, added, engine) for engine in config.engines_of(host))


def _host_can_serve_on(config: PoolConfig, host: Any, name: str, added: list[dict[str, Any]], engine: str) -> bool:
    caps = set(host.capabilities)
    entry = config.catalog.get(name)
    listed = [v.model_dump() for v in entry.variants] if entry else []
    return any(
        set(v.get("requires") or []) <= caps and (not v.get("engine") or v.get("engine") == engine)
        for v in listed + added
    )


class _KeyHashes:
    """The app and admin key hashes, read again when the configuration or a key file changes —
    so `gpm key revoke` takes effect on the next request, not the next restart. A file that
    cannot be read keeps the last good set rather than admitting nothing or everything."""

    def __init__(self, auth: Any):
        self._auth = auth
        self._stamp: Any = None
        self._hashes: tuple[set[str], set[str]] = (set(), set())

    def _mtimes(self, auth: Any) -> tuple:
        stamps = []
        for path in auth.key_files():
            try:
                stamps.append(path.stat().st_mtime_ns)
            except OSError:
                stamps.append(None)
        return (id(auth), tuple(stamps))

    def current(self) -> tuple[set[str], set[str]]:
        auth = self._auth()
        stamp = self._mtimes(auth)
        if stamp != self._stamp:
            try:
                self._hashes = (auth.app_hashes(), auth.admin_hashes())
            except Exception:
                if self._stamp is None:
                    raise
                log.exception("the key files could not be read again; keeping the keys read before")
                return self._hashes
            self._stamp = stamp
        return self._hashes


def _server_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("gpm-server")
    except PackageNotFoundError:
        return "unknown"


def create_control_app(supervisor: Supervisor, config: PoolConfig) -> FastAPI:
    # The configuration given here until the supervisor applies a newer one from its file.
    started_with = supervisor.config
    keys = _KeyHashes(lambda: config.auth if supervisor.config is started_with else supervisor.config.auth)
    keys.current()  # a key in both roles, or a missing app key, stops the start
    allowed_hosts = {"127.0.0.1", "localhost", "::1", config.control.host}
    named_app_keys = AppKeyStore(supervisor.db)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield

    app = FastAPI(
        title="GPM control API",
        version=CONTRACT_VERSION,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    def _named_app_key(token: str, admin_hashes: set[str]) -> bool:
        """A named app key (D193) — any key shaped as an app key that is not an admin key: it has
        exactly the app key's powers, and none of them reaches here."""
        # Every named key is minted as `gpma_`: its shape says enough, so nothing is read from the
        # table on the event loop for a request.
        return token.startswith("gpma_") and not verify(token, admin_hashes)

    def authorised(request: Request) -> Optional[JSONResponse]:
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not token:
            return _error(401, "unauthorized", "the control API requires the admin key")
        app_hashes, admin_hashes = keys.current()
        if verify(token, app_hashes) or _named_app_key(token, admin_hashes):
            # Said plainly, because this is a mistake an operator will otherwise repeat.
            return _error(
                403,
                "app_key_refused",
                "that is the app key. An app that can request a completion must not be able "
                "to spend; use the admin key here.",
            )
        if token.startswith("gpmg_"):
            # The third role (docs/spec/host-agent.md §5): it admits the pool to one host's
            # agent, and must never admit anything to the pool.
            return _error(403, "agent_key_refused", "that is an agent key; use the admin key here.")
        if token.startswith("gpmp_"):
            # A program's provisioning key (D117): it asks the router for workloads, and reaches
            # nothing here.
            return _error(403, "provisioning_key_refused",
                          "that is a provisioning key: it asks the pool's listener for workloads. Use the admin key here.")
        if token.startswith("gpmw_"):
            # A workload's key reaches its workload's hosts and nothing else (D115).
            return _error(
                403, "workload_key_refused",
                "that is a workload key: it reaches its workload's inference only. Use the admin key here.",
            )
        if not verify(token, admin_hashes):
            return _error(401, "unauthorized", "unknown admin key")
        if not _same_origin(request, allowed_hosts):
            return _error(403, "bad_origin", "this request came from another site")
        return None

    @app.middleware("http")
    async def guard(request: Request, call_next):
        # The page itself holds no data and no secret; the key is entered into it, and every
        # call it then makes carries the key as a header like any other client.
        if request.url.path == "/ui" or request.url.path.startswith("/ui/"):
            response = await call_next(request)
            # Without this a browser keeps the page's script for as long as it likes and a
            # plain reload does not ask again — so after an upgrade, or a fix, the operator
            # is still running the old console and nothing tells them. `no-cache` means "ask
            # every time"; the ETag makes the answer a cheap 304 when nothing changed.
            response.headers["cache-control"] = "no-cache"
            # The page may keep the admin key in the browser (D137), so nothing but its own script
            # ever runs on it: no inline script, no other origin's, no framing. An image may come
            # from another site only where "Try a model" shows a picture a hosted API answered as
            # a link (D241) — an image runs nothing; providers' marks are the console's own (D276).
            # "Try a model" (D241) sends an app's request to the router: that one address joins
            # what the page may reach, where the screen is on, and a sound answered is played
            # from the page's own memory (`blob:`), never from another site.
            trying = supervisor.config.try_models()
            reach = "'self'" + (f" {trying.router_url}" if trying is not None else "")
            response.headers["content-security-policy"] = (
                "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                f"img-src 'self' data: blob: https:; media-src 'self' blob:; connect-src {reach}; "
                "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
            )
            response.headers["referrer-policy"] = "no-referrer"
            return response
        refusal = authorised(request)
        if refusal is not None:
            return refusal
        return await call_next(request)

    static_dir = Path(__file__).resolve().parent.parent / "console" / "static"
    app.mount("/ui", StaticFiles(directory=str(static_dir), html=True), name="console")

    # --- reading ---

    def _pinned(variants: Mapping[str, Sequence[Any]], builds: Mapping[str, str]) -> Mapping[str, Sequence[Any]]:
        """Only the builds a profile named, on a host bought as one (D111)."""
        if not builds:
            return variants
        return {
            name: [v for v in group if v.tag == builds[name]] for name, group in variants.items() if name in builds
        }

    def _profiles_view() -> list[dict[str, Any]]:
        """Every model profile, in the file's order: what it holds, each build's size where it
        is known, and the least card and disk a machine holding it needs (D111)."""
        rented = supervisor.config.rented
        fleet = supervisor.fleet
        if rented is None:
            return []
        view = []
        unneeded = fleet.profile_images_unneeded() if fleet is not None and rented.profile_images else {}
        for name, models in rented.model_profiles.items():
            cards = rented.cards_per_copy(name)
            # As on the platform its machines are searched for first (D328): its builds, and their
            # figures and install, are that platform's (D335).
            platform = (fleet.profile_first_platform(name, models) if fleet is not None else None)
            sizes = fleet.build_sizes(list(models), models, platform) if fleet is not None else {}
            # The rule of the engine the profile runs (D301): one card and its reserve for `pytorch`.
            needs = fleet.needs_of(list(models), models, cards, platform) if fleet is not None else None
            view.append({
                "name": name,
                "rented": name in rented.rent_profiles,
                "models": [{"model": model, "build": build, "size_gb": sizes.get(model)} for model, build in models.items()],
                "needs": needs.as_dict() if needs else None,
                "cards_per_copy": cards,
                "proxy": fleet.proxy_for(list(models), supervisor.config.profile_engine(name)) if fleet is not None else None,
                # The engine a machine rented as it runs (D211): its builds', read from them even
                # before renting is set up, so the console shows what it will be.
                "engine": supervisor.config.builds_engine(models),
                # Its own image and engine options, where it names them; and, where the engine's own
                # image would now do, that the image may be removed (D366).
                "image": (own.model_dump() if (own := rented.profile_images.get(name)) is not None else None),
                "engine_options": list(rented.profile_engine_options.get(name) or []),
                "image_unneeded": unneeded.get(name),
                # The offer-policy values it states for itself, in place of the search's (D393).
                "offer_policy": dict(rented.profile_offer_policy.get(name) or {}),
                # Where its machines may be, by its own limit and the search's together, where it states one.
                "countries": (rented.policy_of(name).countries_said
                              if set(COUNTRY_LIMITS) & set(rented.profile_offer_policy.get(name) or {}) else None),
            })
        return view

    def _pool_variants() -> list[dict[str, Any]]:
        """Every variant the pool's catalog lists, for every engine, with its size and precision
        where anything has measured them — what a profile picks from, a model and its variant
        in one row (D111). A model with no catalog entry is served under its own name by the
        pool's engine, and is listed that way."""
        config = supervisor.config
        store = DirectoryStore(supervisor.db)
        found = []
        for model in config.pool.model_set:
            entry = config.catalog.get(model)
            variants = entry.variants if entry else [Variant(tag=model, engine=_engine_of_unmarked(config))]
            looked_up = store.get(HUB, model)
            hub = {b.get("repo"): b for b in (looked_up[0].get("builds", []) if looked_up else [])}
            for variant in variants:
                size = variant.size_gb or build_sizes_gb(supervisor.db, {model: variant.tag}).get(model)
                found.append({
                    "model": model,
                    "tag": variant.tag,
                    # A build that names no engine is shown as the one it has been serving: the
                    # rented hosts' in a pool that only rents (D147), the pool's own otherwise.
                    "engine": variant.engine or _engine_of_unmarked(config),
                    # Whether the build names its engine: one that names none goes with whichever
                    # engine its profile's other builds run (D211).
                    "marked": entry is not None and variant.engine is not None,
                    "requires": list(variant.requires),
                    "size_gb": size,
                    "precision": (hub.get(variant.tag) or {}).get("precision"),
                    # What it serves and takes besides text, as the catalog says — None where
                    # it says nothing (D143).
                    "serves": list(variant.serves) if variant.serves is not None else None,
                    "inputs": list(variant.inputs) if variant.inputs is not None else None,
                    # A container build's weights from the hub (D208), shown on its profile; a
                    # pytorch build's repositories, as a list (D216).
                    "weights": (variant.weights_said() if variant.engine == "pytorch"
                                else variant.weights.model_dump(exclude_none=True) if variant.weights is not None else None),
                })
        return found

    def served_on(
        variants: Mapping[str, Sequence[Any]], resident: frozenset[str], available: frozenset[str],
        observed: Optional[Mapping[str, frozenset[str]]] = None,
        loading: frozenset[str] = frozenset(),
    ) -> dict[str, Any]:
        """Per logical model, the variant the pool resolved for this host — and whether *that
        tag* is loaded, on disk, and pinned and served while its agent loads it (D283). The logical
        name itself is never what the engine holds."""
        def said(tag: str) -> dict[str, Any]:
            # What it takes besides text, as this host's engine or agent says (D143, D282) — None
            # where it says nothing; and that it draws without guidance, where its agent says so
            # (D326): a word beside what it takes, never one of its inputs.
            seen = observed.get(tag) if observed else None
            if seen is None:
                return {"inputs": None}
            return {"inputs": sorted(seen - {UNGUIDED}), **({"unguided": True} if UNGUIDED in seen else {})}

        return {
            name: {
                "tag": group[0].tag,
                "runtime_class": group[0].runtime_class,
                "enforces_schema": group[0].enforces_schema,
                "resident": group[0].tag in resident,
                "available": group[0].tag in available,
                **said(group[0].tag),
                "served_while_loading": group[0].tag in loading,
            }
            for name, group in variants.items()
            if group
        }

    def machines_now() -> dict[str, MachineNow]:
        """What each answering agent last said, for a plan to reason from."""
        found: dict[str, MachineNow] = {}
        for host in supervisor.hosts.values():
            view = host.agent
            if view is None or not view.reachable or view.facts is None:
                continue
            engine = view.facts.get("engine") or {}
            memory = engine.get("memory") if isinstance(engine.get("memory"), dict) else {}
            allows = view.facts.get("allows") if isinstance(view.facts.get("allows"), dict) else {}
            found[host.host_id] = MachineNow(
                # The platform found before with it, where its answer does not say that one is gone
                # (D289, D302).
                capabilities=agents.platform_of(view, host.platform_found),
                on_disk=frozenset(m["tag"] for m in engine.get("models_on_disk", [])),
                free_disk_bytes=(view.facts.get("disk") or {}).get("free_bytes"),
                chosen_engine=host.chosen_engine,
                # What the machine's GPU may use and the owner's reserve (D215 (5)), for a build that
                # can never load there to be said before it is downloaded (D220).
                memory_budget_bytes=_whole(memory.get("budget_bytes")),
                memory_reserve_bytes=_whole(memory.get("reserve_bytes"), 0),
                # Where the machine stands against the set it holds now, for what it will delete once
                # a model leaves that set to be said before it happens (D289).
                models=view.models if isinstance(view.models, dict) else None,
                allows_delete=allows.get("delete") if isinstance(allows.get("delete"), bool) else None,
                held_for_cards=supervisor._held_for_cards(host) is not None,
                # Which platform's figures size its builds (D299): a Mac's never an NVIDIA card's.
                platform=machine_platform(view.facts),
            )
        return found

    def _wait_on(host_config: Any, host_id: str, name: str, tags: Sequence[str]) -> dict[str, Any]:
        """How long the router waits for a whole answer of a model on one of the operator's hosts,
        and where that came from (D321): set on the host, set on the model, learned from N runs, or
        its first run. A configured host serves the shared workload, so the model's limit is the
        pool's file's."""
        config = supervisor.config
        return whole_answer.wait_for(
            config.pool, supervisor.learned, host_id=host_id, tags=tags,
            host_limit=host_config.run_limit_of(name) if host_config is not None else None,
            model_limit=run_limits.seconds(config.pool.max_run_s.get(name)),
            model_source=whole_answer.SET_IN_POOL_FILE).as_dict()

    def status_payload() -> dict[str, Any]:
        fleet = supervisor.fleet
        counters = supervisor.counters.all()
        hosts: list[dict[str, Any]] = []
        for host in supervisor.hosts.values():
            counter = counters.get(host.host_id)
            entry: dict[str, Any] = {
                "host_id": host.host_id,
                "kind": host.config.kind,
                "transport": host.config.transport.type,
                "priority": host.config.routing_priority,
                "state": host.state.value,
                "workers": host.config.workers,
                "busy": counter.busy if counter else 0,
                "requests_served": counter.requests_served if counter else 0,
                # What builds are resolved against: the configured list, plus the platform the
                # agent found where the list names none.
                "capabilities": sorted(host.capabilities),
                "configured_capabilities": sorted(host.config.capabilities),
                "resident": sorted(host.resident),
                "available": sorted(host.available),
                "residency": host.config.residency,
                # The models held otherwise than `residency` says, by name (D272).
                "model_residency": dict(host.config.model_residency),
                # What this machine runs, and which of the pool's models it holds (D89, D93) —
                # under `auto`, what its agent chose and why (D161).
                "engine": supervisor.engine_name_of(host) or supervisor.config.engine_of(host.config),
                "engine_configured": supervisor.config.engine_of(host.config),
                "engine_choice": _engine_choice(host),
                "holds": supervisor.config.models_held_by(host.config),
                "served": served_on(host.variants, host.resident, host.available, host.observed,
                                    loading=host.pinned_loading),
                "last_error": host.last_error,
                # Its models that cannot be served now, one by one — downloading, loading, failed —
                # while a ready host serves the rest (D277).
                "models_not_ready": _not_ready_view(supervisor, host),
                # How long the router waits for each of its models' whole answers here, and where
                # that came from (D321).
                "whole_answer_waits": {
                    name: _wait_on(host.config, host.host_id, name, [b.tag for b in builds])
                    for name, builds in host.variants.items() if builds},
                # Out of service, where its memory stands — given back, being given back once the
                # requests on it end, or kept, and why (D306); in service, None — or `left_out` where
                # its agent still keeps its models unloaded because it is not sent its set again.
                "memory_out_of_service": host.memory,
                # A hosted API its provider said is out of money, as the router saw it (D164).
                "out_of_funds": counter.out_of_funds if counter else None,
                "out_of_funds_at": counter.out_of_funds_at if counter else None,
            }
            tunnel = supervisor.tunnel_status(host.host_id)
            if tunnel is not None:
                entry["tunnel"] = tunnel
            if host.config.agent is not None:
                view = host.agent
                entry["agent"] = {
                    "url": host.config.agent.url or f"127.0.0.1:{host.config.agent.remote_port} on the host, over its SSH tunnel",
                    "tunnel": (
                        {"up": host.agent_tunnel.up, "local_port": host.agent_tunnel.local_port,
                         "restarts": host.agent_tunnel.restarts, "last_error": host.agent_tunnel.last_error}
                        if host.agent_tunnel is not None else None
                    ),
                    "key": "set" if host.config.agent.key() else "missing",  # never the key
                    "reachable": bool(view and view.reachable),
                    "detail": view.detail if view else "not asked yet",
                    # An agent that does not answer, and how to bring it back: the pool cannot (D306).
                    "bring_back": agents.bring_back(view),
                    # Its state file not written (a full disk): what it holds is taken all the same (D306).
                    "state_not_written": agents.state_not_written(view),
                    "asked_at": view.asked_at if view else None,
                    "facts": view.facts if view and view.reachable else None,
                    # Its cards' heat and clock, checked and judged (D396); None where it says none.
                    "cards": supervisor.cards.view(host.host_id),
                    "manages_models": host.config.agent.manage_models,
                    "wanted_engine_settings": agents.wanted_engine_settings(host.config.workers, len(host.required_tags)),
                    "models": view.models if view and view.reachable else None,
                    "capability_conflict": agents.capability_conflict(host.config.capabilities, view),
                    # Where the engine versions its agent installs stand (S9, D153).
                    "engine_install": host.install,
                    "engine_version": host.config.engine_version,
                    "upgrade": (
                        dataclasses.asdict(supervisor.upgrades.active[host.host_id])
                        | {"held_before": sorted(supervisor.upgrades.active[host.host_id].held_before)}
                        if host.host_id in supervisor.upgrades.active else None
                    ),
                    "versions_not_taken": sorted(supervisor.upgrades.refused.get(host.host_id, ())),
                    "upgrade_asked": supervisor.upgrades.asked.get(host.host_id),
                }
            hosts.append(entry)

        rented = []
        if fleet is not None:
            shared_variants: dict[frozenset[str], dict] = {}

            def rented_variants(capabilities: frozenset[str]) -> dict:
                # The shared set on a machine of the pool's engine, by what the machine has (D303).
                if capabilities not in shared_variants:
                    shared_variants[capabilities] = variants_for_host(
                        fleet.rented_models, supervisor.config.catalog, capabilities, supervisor.config.rented_engine())
                return shared_variants[capabilities]

            for host in fleet.hosts.values():
                counter = counters.get(host.host_id)
                # Its own capabilities: its platform is its offer's, never the configuration's (D303).
                has = fleet.capabilities_of(host)
                rented.append(
                    {
                        "host_id": host.host_id,
                        "capabilities": sorted(has),
                        "state": host.state,
                        "resident": sorted(getattr(host, "resident", frozenset())),
                        # The pool built this host and pinned the set on it; a loaded tag is
                        # on disk by definition, and the rest is not probed separately.
                        "residency": "pinned",
                        "served": served_on(
                            # A host bought for its own models (a workload's group, a profile)
                            # serves those, whether or not the shared set names them.
                            _pinned(
                                variants_for_host(list(host.builds), supervisor.config.catalog,
                                                  has, fleet.engine_of(host).name)
                                if host.builds else (rented_variants(has) if fleet.engine_of(host).name
                                                     == supervisor.config.rented_engine() else {
                                    model: group for model, group in variants_for_host(
                                        list(host.models) or fleet.rented_models, supervisor.config.catalog,
                                        has, fleet.engine_of(host).name).items()
                                    if group}),
                                host.builds),
                            getattr(host, "resident", frozenset()),
                            getattr(host, "resident", frozenset()),
                        ),
                        # The model profile it was bought as, and the builds that named (D111).
                        "profile": host.profile,
                        "builds": dict(host.builds),
                        # How many cards each copy of its models spans (D114).
                        "cards_per_copy": host.cards_per_copy,
                        # What this machine runs, and what it was bought to serve (D93, D94).
                        # Neither was visible anywhere, so a pool buying the wrong thing looked
                        # exactly like one buying the right thing.
                        "engine": fleet.engine_of(host).name,
                        "bought_for": list(host.models),
                        "image": host.instance.spec.image if getattr(host, "instance", None) and getattr(host.instance, "spec", None) else None,
                        "machine": host.offer.machine_id,
                        "hardware": host.offer.hardware,
                        # Where its provider says it is (D392); null where it does not say.
                        "country": host.offer.country,
                        "card_slowed": host.card_slowed,
                        "bid_hourly": host.bid_hourly,
                        # A pool may hold both at once (D55): which can be outbid, which cannot.
                        "interruptible": host.interruptible,
                        # Which provider account, and how it is paid for: bid, spot or on demand (D129, D132).
                        "connection": host.connection_name,
                        "priced": _priced(host.offer),
                        # What its storage bills an hour now: a parked machine's as a stopped one is billed.
                        "storage_hourly": round(host.offer.parked_hourly if host.state == "parked"
                                                else host.offer.storage_hourly, 5),
                        "estimated_spend": round(host.estimate(), 4),
                        "reported_spend": round(host.reported_spend, 4),
                        "lease_id": host.lease_id,
                        "parked_at": host.parked_at,
                        "hours_held": round(host.hours_held, 3),
                        "workers": host.workers,
                        "busy": counter.busy if counter else 0,
                    }
                )

        leases = []
        for lease in supervisor.leases.open_leases():
            entry = {
                "lease_id": lease.lease_id,
                "workload": lease.workload,
                "workers": lease.workers,
                "max_hours": lease.max_hours,
                "max_spend": lease.max_spend,
                "allow_rent": lease.allow_rent,
                "hours_left": round(lease.hours_left(), 3),
            }
            if fleet is not None:
                spent, estimate = fleet.lease_spend(lease)
                entry |= {
                    "spent_enforced_on": round(spent, 4),
                    "estimated_spend": round(estimate, 4),
                    # The least it may still spend, wherever a search finds the machine (D318).
                    "dollars_left": round(fleet.budget_left(lease), 4),
                    # Per connection, where it is ended if the rest is spent there; and why, in a
                    # sentence: what each provider holds back, and why (D318).
                    "stops_at": ({name: round(stop, 4) for name, stop in fleet.stops_at(lease).items()}
                                 if lease.max_spend > 0 else None),
                    "stop_line": fleet.stop_line(lease),
                    # What it rents nothing more for, the same preparation failure having come back
                    # on machine after machine, in the machine's own words (D313).
                    "renting_stopped": fleet.stops_of(lease.lease_id),
                }
            leases.append(entry)

        return {
                "pool": supervisor.config.pool.name,
                # The release running: a console page loaded from an older one reloads (D122).
                "server_version": _server_version(),
                "contract_version": CONTRACT_VERSION,
                "as_of": time.time(),
                # The Models screen draws these, and they change when configuration is
                # reloaded — so they are read from the supervisor, not from the config the
                # app was built with.
                "model_set": list(supervisor.config.pool.model_set),
                # Whether container builds may run (D180), for the console's Add model.
                "containers_enabled": supervisor.config.containers.enabled,
                # Container images no machine is rented for, having failed on one (D331).
                "failed_images": supervisor.fleet.failed_images() if supervisor.fleet is not None else [],
                # Models only workloads serve (D115): offered for a workload, never shared.
                "workload_models": sorted(
                    name for name, entry in supervisor.config.catalog.items() if entry.workloads_only
                ),
                # How many models one workload may serve (D118): the console's form stops there.
                "workload_max_models": supervisor.config.workloads.max_models,
                # The plan chat's model (D204), or None: the console shows the chat only with one.
                "plan_assistant": ({"model": supervisor.config.console.plan_assistant.model}
                                   if supervisor.config.console.plan_assistant is not None else None),
                # "Try a model" (D241): where the page sends an app's request, or None where off.
                "try_models": ({"router_url": trying.router_url}
                               if (trying := supervisor.config.try_models()) is not None else None),
                # Whether apps may register voices, and for whom (D253): what "Try a model"
                # offers a registered voice for, and the Voices screen says.
                "voices": {"enabled": supervisor.config.pool.voices.enabled,
                           "shared": supervisor.config.pool.voices.shared,
                           "workloads": list(supervisor.config.pool.voices.workloads)},
                # What a video job not naming its length or size is asked at, the most it may ask
                # (D256), and how long a finished one is kept: what "Try a model" fills in and says
                # for a clip (D325).
                "videos": {"default_seconds": supervisor.config.pool.videos.default_seconds,
                           "default_size": supervisor.config.pool.videos.default_size,
                           "max_seconds": supervisor.config.pool.videos.max_seconds,
                           "max_side": supervisor.config.pool.videos.max_side,
                           "keep_s": supervisor.config.pool.videos.keep_s},
                "catalog": {
                    name: [
                        {
                            "tag": variant.tag,
                            # What it serves (D142): chat, transcribe, image … — what the
                            # "Try a model" screen offers to ask of it.
                            "kinds": sorted(variant.kinds()),
                            "requires": list(variant.requires),
                            "runtime_class": variant.runtime_class,
                            "enforces_schema": variant.enforces_schema,
                            # Which engine this build is for, or null for any (D93) — what the
                            # engine editor shows and fills in.
                            "engine": variant.engine,
                            # What it downloads, where the file says — a profile's needs (D111).
                            "size_gb": variant.size_gb,
                            # A speech build's voices by name, or null where none are known (S24).
                            "voices": _built_in_voices(variant),
                        }
                        for variant in entry.variants
                    ]
                    for name, entry in supervisor.config.catalog.items()
                },
                "hosts": hosts,
                "rented": rented,
                "open_leases": leases,
                "limits": {
                    "max_rented_hosts": supervisor.config.limits.max_rented_hosts,
                    "max_hourly_burn": supervisor.config.limits.max_hourly_burn,
                    # What the configured limits actually allow, whichever of them binds (D46).
                    "worst_case_hourly": supervisor.fleet.worst_case_hourly() if supervisor.fleet else 0.0,
                    "per_host_ceiling": supervisor.config.rented.highest_all_in_hourly if supervisor.config.rented else None,
                },
                # A provider account can be in before renting is set up; until it is, nothing is
                # rented (D172). None where the pool has no rented section at all.
                "renting": ({"set_up": supervisor.config.rented.set_up, "missing": supervisor.config.rented.setup_missing(),
                             "images": rented_images(),
                             # Every rented engine's (D211), rented.engine's first.
                             "images_by_engine": {e: rented_images(e) for e in _setup_engines()}}
                            if supervisor.config.rented else None),
                "provider": (
                    {
                        "name": fleet.provider.name,
                        # The connection it is configured as (D129).
                        "connection": fleet.connection,
                        "capabilities": vars(fleet.provider.capabilities),
                        # This connection's own (D318); each connection's is in `providers`.
                        "cap_safety_margin": fleet.margin(fleet.connection),
                        # Today's use of its daily search quota, where it has one (D121).
                        "search_quota": fleet.search_quota(),
                    }
                    if fleet is not None
                    else None
                ),
                # Every connection (D129): the console's Providers screen reads these. `provider`
                # above is the first enabled one's, for what reads one.
                "providers": (
                    [
                        {
                            "connection": name,
                            "type": p.name,
                            "enabled": name in fleet.rented.enabled_connections,
                            "capabilities": vars(p.capabilities),
                            "search_quota": fleet.search_quota(name),
                            "search_error": fleet.searching[name].error if name in fleet.searching else None,
                            # The share of a lease's cap held back for what is spent here, and
                            # why it is the wide one, where it is (D318).
                            "cap_margin": fleet.margin(name),
                            "margin_reason": fleet.margin_reason(name),
                            "rented": sum(1 for h in fleet.hosts.values() if not h.released and h.connection_name == name),
                            "hourly": round(sum(h.bid_hourly for h in fleet.hosts.values()
                                                if not h.released and h.connection_name == name), 4),
                        }
                        for name, p in list(fleet.providers.items())
                    ]
                    if fleet is not None
                    else None
                ),
                # What would actually be started on a machine this pool rents (D92). Together
                # these decide whether a rental can work at all, and until now neither was
                # visible anywhere: an engine and an image for a different engine looked
                # exactly like a correct pool until a host was bought and never answered.
                "engine": {
                    "name": supervisor.config.engine,
                    # A pool may run more than one (D93); the rented machines are commonly the
                    # ones that differ, and that is where the money goes.
                    "rented": supervisor.config.rented_engine(),
                    "in_use": supervisor.config.engines_in_use(),
                    "proxy": bool(supervisor.config.rented and supervisor.config.rented.engine_proxy),
                    "models_per_host": supervisor.config.pool.models_per_host,
                    # What the engine editor starts from (D98).
                    "rented_models": (
                        list(supervisor.config.rented.models)
                        if supervisor.config.rented and supervisor.config.rented.models is not None
                        else None
                    ),
                    # The model profiles, each with what a machine holding it needs (D111).
                    "profiles": _profiles_view(),
                    # Every variant a profile can pick from, a model and its variant together.
                    "pool_variants": _pool_variants(),
                    # What a rented machine has, as its builds are resolved (D303): the list typed in
                    # the file but for any platform in it, and the platform its engine's machines
                    # are searched for — what the profile editor offers builds by.
                    "rented_capabilities": sorted(supervisor.config.rented_capabilities()) if supervisor.config.rented else [],
                    "rent_profiles": list(supervisor.config.rented.rent_profiles) if supervisor.config.rented else [],
                    "engine_start": supervisor.config.rented.engine_start if supervisor.config.rented else None,
                    "image": supervisor.config.rented_image() if supervisor.config.rented else None,
                    "available": sorted(available_engines()),
                    # What each engine's own start can switch on, and whether its builds can be
                    # looked up on a model hub — what the editor offers as checkboxes (D100).
                    "offers": engine_offers(),
                    "engine_options": (
                        list(supervisor.config.rented.engine_options) if supervisor.config.rented else []
                    ),
                    "port": supervisor.config.engine_port(),
                    "images": (
                        [
                            {"image": i.image, "min_driver": i.min_driver, "note": i.note,
                             "capabilities": list(i.capabilities)}
                            for i in supervisor.config.rented.images
                        ]
                        or [{"image": supervisor.config.rented_image(), "min_driver": None, "note": None, "capabilities": []}]
                    )
                    if supervisor.config.rented is not None
                    else [],
                    # The engines a rented machine can run, what a profile may pick builds of (D211).
                    "rentable": _rentable_engines(),
                    # How each engine's machines start (D211): rented.engine's from the top-level
                    # fields (the ones above, kept for older consoles), another's from
                    # rented.engine_setup — for every engine a profile runs or the file sets up.
                    "setups": _engine_setups(),
                },
            }

    def rented_images(engine: Optional[str] = None) -> dict[str, Any]:
        """Which image rented hosts of this engine (rented.engine's by default) start from now
        (D177): the engine's newest releases, each on trial or proven, where the pool names none —
        for each platform a search may rent its machines on, apart (D316); else the one it names."""
        config = supervisor.config
        engine = engine or config.rented_engine()
        setup = config.rented_setup(engine)
        if not setup.tracks_latest:
            return {"tracked": False, "engine": engine,
                    "pinned": [i.image for i in setup.images] or [config.rented_image(engine)]}
        # A line no longer published, held to its last release (D341), beside those followed.
        held = [{"line": p.key, "image": p.image, "min_driver": p.min_driver, "note": p.note}
                for p in engine_images.pinned(engine)]
        fleet = supervisor.fleet
        if fleet is None:
            return {"tracked": True, "engine": engine, "lines": [], "pinned_lines": held,
                    "shipped": config.rented_image(engine)}
        shipped = config.rented_image(engine)
        return {"tracked": True, "engine": engine,
                "lines": fleet.image_tracker.view(engine, config.rented_image_suffixes(engine), shipped,
                                                  platforms=config.rented_platforms_apart(engine)),
                "pinned_lines": held, "shipped": shipped, "problem": fleet.image_tracker.problem}

    def _rentable_engines() -> list[str]:
        """Every installed engine a rented machine can run (D211): not a hosted API, not `auto`,
        not one whose server a machine's own agent starts (D148)."""
        config = supervisor.config
        return [name for name in sorted(available_engines()) if name != "auto" and config._why_not_rented(name) is None]

    def _setup_engines() -> list[str]:
        """The engines whose machine setup the console shows (D211): rented.engine, every engine a
        profile runs, and every engine the file sets up — a container build carries its own."""
        config = supervisor.config
        rented = config.rented
        if rented is None:
            return []
        found = [config.rented_engine()]
        found += [config.builds_engine(models) for models in rented.model_profiles.values()]
        found += list(rented.engine_setup)
        return [e for e in dict.fromkeys(found) if e != "container"]

    def _engine_setups() -> dict[str, Any]:
        config = supervisor.config
        if config.rented is None:
            return {}
        setups: dict[str, Any] = {}
        for engine in _setup_engines():
            setup = config.rented_setup(engine)
            setups[engine] = {
                "default": engine == config.rented_engine(),
                "image": config.rented_image(engine),
                "image_named": setup.image,
                "images": [{"image": i.image, "min_driver": i.min_driver, "note": i.note,
                            "capabilities": list(i.capabilities)} for i in setup.images],
                "engine_start": setup.engine_start,
                "engine_options": list(setup.engine_options),
                "port": config.engine_port(engine),
                # The port the file names, or None for the engine's own — what a save sends back.
                "port_named": setup.engine_port,
                "tracked": rented_images(engine),
            }
        return setups

    @app.get("/pool/status")
    async def status() -> JSONResponse:
        return JSONResponse(status_payload())

    @app.get("/pool/events/stream")
    async def events_stream(request: Request, after: int = 0) -> StreamingResponse:
        """Server-sent events: every new decision as it is recorded, and a status frame every
        few seconds, so the console never polls. Read with `fetch`, since the browser's own
        EventSource cannot send the admin key as a header."""

        async def frames() -> AsyncIterator[bytes]:
            last = after
            next_status = 0.0
            yield b"retry: 3000\n\n"
            while not await request.is_disconnected():
                for event in supervisor.events.since(last):
                    last = event["id"]
                    yield f"id: {last}\nevent: decision\ndata: {json.dumps(event)}\n\n".encode()
                if time.monotonic() >= next_status:
                    yield f"event: status\ndata: {json.dumps(status_payload())}\n\n".encode()
                    next_status = time.monotonic() + 3.0
                await asyncio.sleep(1.0)

        return StreamingResponse(
            frames(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/pool/events")
    async def events(limit: int = 100, kind: Optional[str] = None, host_id: Optional[str] = None) -> JSONResponse:
        return JSONResponse({"events": supervisor.events.recent(limit=limit, kind=kind, host_id=host_id)})

    @app.get("/pool/leases")
    async def leases() -> JSONResponse:
        fleet = supervisor.fleet
        awaited = fleet.spend.awaited_by_lease() if fleet is not None else {}
        out = []
        for lease in supervisor.leases.all():
            entry = {
                "lease_id": lease.lease_id,
                "workload": lease.workload,
                "workers": lease.workers,
                "max_hours": lease.max_hours,
                "max_spend": lease.max_spend,
                "allow_rent": lease.allow_rent,
                "state": lease.state,
                "hours_left": round(lease.hours_left(), 3),
                "closed_reason": lease.closed_reason,
            }
            if fleet is not None:
                spent, estimate = fleet.lease_spend(lease)
                entry |= {
                    "spent_enforced_on": round(spent, 4),
                    "estimated_spend": round(estimate, 4),
                    # What it may still spend: a closed lease may spend nothing more, and the figure
                    # follows the providers' margins, which move on after it closed — so none.
                    "dollars_left": round(fleet.budget_left(lease), 4) if lease.is_open else None,
                    # What its providers reported for its machines after each was released, and
                    # how many released ones are still asked for (D323).
                    "reported_after_release": round(fleet.charges_after_release(lease), 4),
                    "charges_awaited": awaited.get(lease.lease_id, 0),
                }
            out.append(entry)
        return JSONResponse({"leases": out})

    @app.get("/pool/plan")
    async def plan() -> JSONResponse:
        """What the supervisor would do right now. Spends nothing (spec §3)."""
        if supervisor.fleet is None:
            return JSONResponse({"plan": [], "detail": "this pool cannot rent"})
        return JSONResponse({"plan": await supervisor.fleet.plan(supervisor._ready_workers())})

    def _named(connections: Optional[str]) -> Optional[list[str]]:
        """`connections=a,b`: search only these providers (providers.md §7.2)."""
        return [n for n in connections.split(",") if n] if connections is not None else None

    @app.get("/pool/market/preview")
    async def market_preview(hours: float = 4.0, kinds: Optional[str] = None, search: bool = False,
                             connections: Optional[str] = None) -> JSONResponse:
        """Read-only: the live market through the pool's own filters. Spends nothing. The market
        is asked only with `search=true`; without it, the settings only (D120, D122) — a page or
        script that asks by habit never spends the provider's daily search quota."""
        if supervisor.fleet is None:
            return _error(400, "cannot_rent", "this pool has no rented capacity configured")
        try:
            return JSONResponse(await supervisor.fleet.market_preview(
                hours=hours, kinds=kinds, search=search, connections=_named(connections)))
        except ValueError as exc:
            return _error(400, "bad_kinds", str(exc))

    @app.post("/pool/market/preview")
    async def market_preview_unsaved(request: Request, hours: float = 4.0, kinds: Optional[str] = None,
                                     search: bool = False, connections: Optional[str] = None) -> JSONResponse:
        """The same pipeline with the values **currently in the form, not yet saved** — which
        is what makes moving a ceiling and watching "4 pass" become "0 pass" possible."""
        if supervisor.fleet is None:
            return _error(400, "cannot_rent", "this pool has no rented capacity configured")
        body = await request.json()
        try:
            return JSONResponse(
                await supervisor.fleet.market_preview(
                    hours=hours,
                    offer_policy=body.get("offer_policy"),
                    bidding=body.get("bidding"),
                    kinds=kinds,
                    search=search,
                    connections=_named(connections),
                )
            )
        except (TypeError, ValueError) as exc:
            return _error(400, "bad_policy", str(exc))

    # --- configuration: never spends money ---

    def store() -> Optional[ConfigStore]:
        return supervisor.store

    def known_connections() -> dict[str, str]:
        """Every name a connection has had, with its provider (D133)."""
        return dict(supervisor.fleet.connection_types) if supervisor.fleet is not None else {}

    def rented_now() -> list[RentedNow]:
        if supervisor.fleet is None:
            return []
        return [
            RentedNow(host_id=h.host_id, bid_hourly=h.bid_hourly, storage_hourly=h.offer.storage_hourly,
                      provider=supervisor.fleet.connection_types.get(h.connection_name, ""),
                      profile=supervisor.fleet.policy_profile_of(h))
            for h in supervisor.fleet.hosts.values()
            if not h.released
        ] + [
            # A host kept back at a restart is as much the pool's as one it watches (D129).
            RentedNow(host_id=row.host_id, bid_hourly=0.0, provider=supervisor.fleet.connection_types.get(name, ""))
            for name, rows in supervisor.fleet.pending_adoption.items() for row in rows
        ] + [
            RentedNow(host_id=f"volume:{v.volume_id}", bid_hourly=v.hourly,
                      provider=supervisor.fleet.connection_types.get(v.connection or supervisor.fleet.legacy_connection, ""))
            for v in supervisor.fleet.workload_store.volumes()
        ]

    @app.get("/pool/config")
    async def get_config() -> JSONResponse:
        if store() is None:
            return _error(400, "no_config_file", "this pool was not started from a file")
        text, version = store().read()
        # Where each TLS setting in force came from: a certificate given at startup is not in
        # the file (D368).
        return JSONResponse({"text": text, "version": version, "path": str(store().path),
                             "tls_sources": tls_sources(supervisor.config)})

    @app.post("/pool/config/validate")
    async def validate_config(request: Request) -> JSONResponse:
        if store() is None:
            return _error(400, "no_config_file", "this pool was not started from a file")
        text = (await request.json()).get("text", "")
        errors = store().validate(text)
        # What loads but will not work as meant is said beside it, never refused (D317) — and a
        # container image its registry refuses, or that could not be checked (D331).
        candidate = None if errors else store().parse(text)
        warning = None if candidate is None else supervisor.accounts.rents_nothing(candidate)
        images = [] if candidate is None else await supervisor.image_check_warnings(candidate)
        # And a rented build whose image is known not to load its architecture (D366).
        images += [] if candidate is None else await supervisor.architecture_warnings(candidate)
        return JSONResponse({"ok": not errors, "errors": errors, "warnings": ([warning] if warning else []) + images,
                             "tls_sources": {} if candidate is None else tls_sources(candidate)})

    @app.post("/pool/config/plan")
    async def plan_config(request: Request) -> JSONResponse:
        """What this change would cause, right now. Applies nothing, spends nothing."""
        if store() is None:
            return _error(400, "no_config_file", "this pool was not started from a file")
        text = (await request.json()).get("text", "")
        errors = store().validate(text)
        if errors:
            return JSONResponse({"errors": errors, "changes": [], "warnings": []})
        candidate = store().parse(text)
        changes = planned(candidate)
        # What the file, as it stands, will not do as meant — whether or not this change made it
        # so; never a refusal (D317); and its container images, checked (D331).
        warning = supervisor.accounts.rents_nothing(candidate)
        images = await supervisor.image_check_warnings(candidate)
        images += await supervisor.architecture_warnings(candidate)  # D366
        return JSONResponse({"errors": [], "changes": [change.as_dict() for change in changes],
                             "warnings": ([warning] if warning else []) + images})

    @app.put("/pool/config")
    async def put_config(request: Request) -> JSONResponse:
        if store() is None:
            return _error(400, "no_config_file", "this pool was not started from a file")
        body = await request.json()
        refused = _moves_holding(body.get("text", ""))
        if refused is not None:
            return _error(409, "change_refused", refused)
        # Raw text skips the plan, not this: containers run their image's code (D180).
        try:
            turned_on = containers_turned_on(supervisor.config, store().parse(body.get("text", "")))
        except ConfigError:
            turned_on = None  # refused below, by `apply`, in the operator's words
        if turned_on is not None and str(body.get("confirm")) != turned_on.requires_retype:
            return JSONResponse(status_code=400, content={
                "error": "not_confirmed",
                "detail": f"turning containers on is confirmed by typing the pool's name; send `confirm`: {turned_on.requires_retype!r}",
                "changes": [turned_on.as_dict()],
            })
        try:
            version = store().apply(body.get("text", ""), body.get("version"))
        except StaleVersion as exc:
            return _error(409, "stale_version", str(exc))
        except ConfigError as exc:
            return _error(400, "invalid_config", str(exc))
        async with supervisor.pass_lock:  # a provider change never lands mid-pass (D135)
            supervisor.reload_config()
        return JSONResponse({"version": version})

    @app.post("/pool/models/uploads")
    async def upload_model(request: Request) -> JSONResponse:
        """An ONNX file, streamed to the pool's store and kept by its sha256 (D182). Answers the
        tag a catalog build names it by. Refused past `models.max_upload_mb`, before it is all read."""
        from ..uploads import UploadRefused

        try:
            declared = int(request.headers.get("content-length") or "0")
        except ValueError:
            declared = 0
        store = supervisor.uploads()
        if declared > store.max_bytes:
            return _error(413, "upload_too_large", f"the file is larger than models.max_upload_mb ({store.max_bytes // 2**20} MB)")
        try:
            digest, size = await store.keep(request.stream())
        except UploadRefused as exc:
            return _error(413 if "larger" in str(exc) else 400, "upload_refused", str(exc))
        supervisor.events.record("model_uploaded", f"upload/{digest[:12]} kept ({size} bytes)", numbers={"bytes": size})
        return JSONResponse({"tag": f"upload/{digest}", "size_bytes": size})

    def _hub_store() -> Any:
        from ..credentials import CredentialStore

        return CredentialStore(supervisor.config.credentials_dir() / "hub")

    @app.get("/pool/models/hub-credential")
    async def hub_credential_saved(request: Request) -> JSONResponse:
        """Whether each of the hub's tokens is saved — never a token: when it was saved, whether it
        was saved for the hub this pool reads now (a token for another address is not used) (D182, D184)."""
        from .. import hubbuilds
        from .providers_api import _safe_transport

        said: dict[str, Any] = {}
        for role in ("write", "read"):
            try:
                found = _hub_store().get(role)
            except Exception as exc:  # noqa: BLE001 — said, never a traceback
                return _error(500, "credential_store", str(exc))
            said[role] = {
                "saved": found is not None,
                "set_at": found.set_at if found is not None else None,
                "for_this_hub": found is not None and found.bound_to({"hub": hubbuilds.hub_url()}),
            }
        return JSONResponse({**said, "hub": hubbuilds.hub_url(), "secure_transport": _safe_transport(request)})

    @app.put("/pool/models/hub-credential")
    async def set_hub_credential(request: Request) -> JSONResponse:
        """The hub's tokens for relayed uploads (D182): a write token, tested with the hub and kept
        by the supervisor alone; and a read-only one a rented machine is given. Never answered back."""
        from .. import hubbuilds
        from ..hubrelay import RelayFailed, whoami
        from .providers_api import _safe_transport

        if not _safe_transport(request):
            # As a provider's credential: encrypted on the wire, or not off this machine at all.
            return _error(403, "insecure_transport", "a token is accepted only over HTTPS, or from this machine")
        body = await request.json()
        if not isinstance(body, dict) or not any(isinstance(body.get(k), str) and body[k] for k in ("write_token", "read_token")):
            return _error(400, "bad_request", "send write_token, read_token, or both")
        bound = {"hub": hubbuilds.hub_url()}
        said: dict[str, Any] = {}
        checked: list[tuple[str, str]] = []
        async with httpx.AsyncClient(base_url=hubbuilds.hub_url(), transport=supervisor._hub_transport, timeout=30) as hub:
            for name, role in (("write_token", "write"), ("read_token", "read")):
                token = body.get(name)
                if not isinstance(token, str) or not token:
                    continue
                try:
                    who = await whoami(hub, token)
                except (RelayFailed, httpx.HTTPError) as exc:
                    return _error(400, "credential_refused", f"{role} token: {exc}")
                if role == "write" and who["role"] not in (None, "write", "fineGrained"):
                    return _error(400, "credential_refused", "the write token cannot write: give one with write access")
                if role == "read" and (who["role"] == "write" or who.get("can_write")):
                    # The one a rented machine would carry: never one that can write (D182). A
                    # fine-grained token says no more than that; its scope is the operator's word.
                    return _error(400, "credential_refused", "the read token can write: give a read-only one")
                checked.append((role, token))
                said[role] = {"user": who["user"], "role": who["role"]}
        # Kept only once every token sent was found good: all or nothing.
        for role, token in checked:
            _hub_store().put(role, token, bound)
        supervisor.events.record("hub_credential_set", f"the hub's {', '.join(sorted(said))} token saved")
        return JSONResponse({"saved": said})

    @app.delete("/pool/models/hub-credential")
    async def remove_hub_credential(request: Request) -> JSONResponse:
        """Remove the hub's tokens: both, or the one `?role=read|write` names."""
        role = request.query_params.get("role")
        if role not in (None, "read", "write"):
            return _error(400, "bad_request", "role is read or write; leave it out to remove both")
        removed = [r for r in ("write", "read") if role in (None, r) and _hub_store().remove(r)]
        if removed:
            supervisor.events.record("hub_credential_removed", f"the hub's {', '.join(sorted(removed))} token removed")
        return JSONResponse({"removed": removed})

    @app.post("/pool/models/uploads/{digest}/relay")
    async def relay_upload(digest: str, request: Request) -> JSONResponse:
        """Put an uploaded file into the operator's private hub repository (D182); answers the hub
        build's tag, which machines then fetch as any build."""
        from .. import hubbuilds
        from ..hubrelay import RelayFailed, relay

        body = await request.json()
        store = supervisor.uploads()
        path = store.path_of(digest)
        if path is None:
            return _error(404, "no_such_upload", f"upload/{digest} is not in the pool's store")
        if not isinstance(body, dict) or not isinstance(body.get("repo"), str):
            return _error(400, "bad_request", "send `repo`: the hub repository, owner/name")
        token = _hub_store().get("write")
        if token is None or not token.bound_to({"hub": hubbuilds.hub_url()}):
            return _error(409, "no_hub_credential", "type the hub's write token first (PUT /pool/models/hub-credential)")
        size = path.stat().st_size
        with open(path, "rb") as handle:
            sample = handle.read(512)

        async def chunks(start: int, length: int):
            with open(path, "rb") as handle:
                handle.seek(start)
                left = length
                while left > 0:
                    piece = handle.read(min(left, 1 << 20))
                    if not piece:
                        return
                    left -= len(piece)
                    yield piece

        file = body.get("file") or f"model-{digest[:16]}.onnx"
        async with httpx.AsyncClient(base_url=hubbuilds.hub_url(), transport=supervisor._hub_transport,
                                     timeout=httpx.Timeout(60.0, read=1800.0, write=1800.0)) as hub:
            try:
                tag = await relay(hub, token.value, body["repo"], file, digest, size, sample, chunks)
            except (RelayFailed, httpx.HTTPError) as exc:
                return _error(502, "relay_failed", str(exc))
        supervisor.events.record("upload_relayed", f"upload/{digest[:12]} put on the hub as {tag}")
        return JSONResponse({"tag": tag})

    @app.patch("/pool/containers")
    async def set_containers(request: Request) -> JSONResponse:
        """Turn container builds on or off (D180). On is confirmed by typing the pool's name: a
        catalogued image then runs its own code on the machines that hold it."""
        if store() is None:
            return _error(400, "no_config_file", "this pool was not started from a file")
        body = await request.json()
        if not isinstance(body, dict) or not isinstance(body.get("enabled"), bool):
            return _error(400, "bad_request", "send `enabled`: true or false")
        text, version = store().read()
        try:
            text = set_values(text, ("containers",), {"enabled": body["enabled"]})
        except CannotEdit:
            if "\ncontainers:" in "\n" + text:
                return _error(400, "cannot_edit", "`containers` is written on one line; change it on the Configuration screen")
            text = text.rstrip("\n") + f"\ncontainers:\n  enabled: {'true' if body['enabled'] else 'false'}\n"
        return _validate_plan_apply(text, version, body)

    @app.get("/pool/containers/registry-logins")
    async def list_registry_logins(request: Request) -> JSONResponse:
        """The logins saved for private registries (D183): each registry and user name, never a password."""
        try:
            return JSONResponse({"logins": supervisor.registry_logins().listed()})
        except Exception as exc:  # noqa: BLE001 — said, never a traceback
            return _error(500, "credential_store", str(exc))

    @app.put("/pool/containers/registry-logins")
    async def set_registry_login(request: Request) -> JSONResponse:
        """Save the login for one private registry (D183): kept by the supervisor alone, handed only
        to a provider's own create call when a rented container host pulls from it. Never answered back."""
        body = await request.json()
        if not isinstance(body, dict) or not all(isinstance(body.get(k), str) and body[k] for k in ("registry", "username", "password")):
            return _error(400, "bad_request", "send `registry`, `username` and `password`")
        try:
            supervisor.registry_logins().put(body["registry"], body["username"], body["password"])
        except ValueError as exc:
            return _error(400, "bad_request", str(exc))
        registry = body["registry"].strip().lower()
        supervisor.events.record("registry_login_set", f"a login for {registry} was saved, for rented container hosts")
        return JSONResponse({"saved": {"registry": registry, "username": body["username"]}})

    @app.delete("/pool/containers/registry-logins/{registry}")
    async def remove_registry_login(registry: str, request: Request) -> JSONResponse:
        if not supervisor.registry_logins().remove(registry):
            return _error(404, "not_found", f"no login is saved for {registry}")
        supervisor.events.record("registry_login_removed", f"the login for {registry.strip().lower()} was removed")
        return JSONResponse({"removed": registry.strip().lower()})

    @app.get("/pool/containers/failed-images")
    async def list_failed_images() -> JSONResponse:
        """Container images no machine is rented for, each having failed on a rented machine — not
        pulled, or not serving as the predict contract asks — with why, where and when (D331)."""
        return JSONResponse({"images": supervisor.fleet.failed_images() if supervisor.fleet is not None else []})

    @app.delete("/pool/containers/failed-images")
    async def clear_failed_image(image: str = "") -> JSONResponse:
        """The operator's word that an image may be rented for again (D331): `image`, the
        build's image by digest, in the query. A build that names another digest needs none."""
        if supervisor.fleet is None or not supervisor.fleet.clear_failed_image(image):
            return _error(404, "not_found", f"{image or 'no image'} is not among the images not rented for")
        return JSONResponse({"cleared": image})

    @app.patch("/pool/config/rented")
    async def set_rented_search(request: Request) -> JSONResponse:
        """Change what the Rented capacity screen edits: the offer search, the bidding, and how
        capacity is allocated — D51, extended to allocation by D74.

        The file stays the source of truth and the rules are the file's: the change is written
        into it in place — comments, ordering and flow style untouched — then validated,
        planned, and applied only if nothing that loosens a limit is unconfirmed.
        """
        if store() is None:
            return _error(400, "no_config_file", "this pool was not started from a file")
        body = await request.json()
        text, version = store().read()
        try:
            # `allocation` sits directly under `rented`; the rest are its own blocks, and one a
            # pool never wrote is added whole rather than guessed at line by line.
            # `mode` decides which listings are even searched, so a pool on `interruptible` (the
            # default until D320) never sees an on-demand offer at all — live, an operator
            # watching a fixed-price host sit there could not say why it was never rented, and
            # the only way to change it was the raw configuration file (D80).
            straight = {key: body[key] for key in ("allocation", "mode", "search_profile") if body.get(key) is not None}
            # A country list sent as null is one to take out (D392): left out as unset, as another
            # field's null is, it would go on limiting — and refuse the other list.
            no_countries = {k: None for k in COUNTRY_LIMITS if k in (body.get("offer_policy") or {})
                            and body["offer_policy"][k] is None}
            # Save the values on the screen under a name, and switch to it (D87).
            save_as = body.get("save_profile_as")
            if save_as:
                wanted = {k: v for k, v in (body.get("offer_policy") or {}).items() if v is not None}
                base = supervisor.config.rented.policy_in_force.model_dump()
                profile = {k: v for k, v in {**base, **wanted, **no_countries}.items() if v is not None}
                if _has_section(text, "search_profiles"):
                    text = set_values(text, ("rented", "search_profiles"), {str(save_as): profile})
                else:
                    # A block this pool never wrote is added whole, once — the same rule the
                    # allocation blocks follow, rather than guessing at it line by line.
                    straight["search_profiles"] = {str(save_as): profile}
                straight["search_profile"] = str(save_as)
            for section in ("dynamic", "workers_auto", "teardown"):
                wanted = body.get(section) or {}
                if wanted and not _has_section(text, section):
                    straight[section] = wanted
            if straight:
                text = set_values(text, ("rented",), straight)
            # The screen shows the search in force, so its edits go to the search in force (D108):
            # with a profile named, into that profile. Written into `offer_policy` instead, they
            # sat in the file unused while the screen went on showing the profile's values —
            # found live, as a max all-in that "kept showing 0.85".
            rented_config = supervisor.config.rented
            in_force = body.get("search_profile", rented_config.search_profile if rented_config else None)
            edits = {k: v for k, v in (body.get("offer_policy") or {}).items() if v is not None}
            if (edits or no_countries) and in_force and not save_as:
                profile = rented_config.search_profiles.get(in_force) if rented_config else None
                if profile is None:
                    return _error(400, "bad_request", f"there is no search profile named {in_force!r}")
                merged = {k: v for k, v in {**profile.model_dump(), **edits, **no_countries}.items()
                          if v is not None}
                text = set_values(text, ("rented", "search_profiles"), {str(in_force): merged})
            for section in ("offer_policy", "bidding", "dynamic", "workers_auto", "teardown"):
                # Saving under a name puts those filter values in the *profile*; writing them
                # to the live policy as well would edit the very thing being saved away from.
                # With a profile in force, the edits went to it above.
                if section == "offer_policy" and (save_as or in_force):
                    continue
                wanted = body.get(section) or {}
                if wanted and section not in straight:
                    text = set_values(text, ("rented", section), wanted)
            if "ssh_key" in body:
                text, refused = _with_ssh_key(text, body["ssh_key"])
                if refused is not None:
                    return refused
        except CannotEdit as exc:
            return _error(409, "cannot_edit", str(exc))
        if body.get("plan_only"):
            return _plan_only(text, version)
        return _validate_plan_apply(text, version, body)

    def _with_ssh_key(text: str, sent: Any) -> tuple[str, Optional[JSONResponse]]:
        """`text` with `rented.ssh_key` set to the path sent, or removed for null or "" (D210) — a
        path on the pool's machine, never the key: the pool reads only whether it and its `.pub`
        are there. Whether a provider needs it is the plan's to say, as for every other change."""
        rented = supervisor.config.rented
        if rented is None:
            return text, _error(400, "cannot_rent", "this pool has no rented capacity to configure")
        if sent is not None and not isinstance(sent, str):
            return text, _error(400, "bad_ssh_key", "ssh_key is a path on the pool's machine, or null to remove it")
        path = (sent or "").strip()
        if not path:
            if not rented.ssh_key:
                return text, None
            try:
                return remove_key(text, ("rented",), "ssh_key"), None
            except CannotEdit:
                return set_values(text, ("rented",), {"ssh_key": None}), None
        # One plain line: the file editor reads a ` #` as the start of a comment.
        if len(path) > 1024 or not path.isprintable() or " #" in path:
            return text, _error(400, "bad_ssh_key", "ssh_key is one line, at most 1024 characters, without ' #'")
        return set_values(text, ("rented",), {"ssh_key": path}), None

    @app.patch("/pool/config/engine")
    async def set_engine(request: Request) -> JSONResponse:
        """Change which engine rented hosts run and how models are placed, in one write (D98).

        These cannot be changed one at a time: an engine switched without its builds, images or
        start command is a configuration that rents machines which can never serve, and the
        load-time checks refuse every half-way state. So the whole of it arrives together, is
        written into the file in place — comments and layout kept (D51) — then validated,
        planned and confirmed exactly as every other change is.

        Two things are done for the operator because getting them wrong is silent:

        - a build written before the pool ran two engines names none, so any engine may be
          offered it; it is marked as the pool's own engine's, so a vLLM host is never handed an
          Ollama tag to fetch from a model hub;
        - a configured host that held the whole set keeps it when the set is spread across hosts
          — rather than silently dropping to the first model it can serve.
        """
        if store() is None:
            return _error(400, "no_config_file", "this pool was not started from a file")
        body = await request.json()
        config = supervisor.config
        rented_engine = body.get("rented_engine")
        placement = body.get("placement")
        if rented_engine not in available_engines():
            return _error(400, "bad_engine", f"rented_engine must be one of {sorted(available_engines())}")
        # Left out, the placement is left as it is — model profiles say what hosts hold (D111).
        if placement is not None and placement not in ("all", "all_proxy", "declared"):
            return _error(400, "bad_placement", "placement must be 'all', 'all_proxy' or 'declared'")
        if config.rented is None:
            return _error(400, "cannot_rent", "this pool has no rented capacity to configure")

        text, version = store().read()
        try:
            per_host = None
            rented: dict[str, Any] = {"engine": rented_engine}
            if placement is not None:
                per_host = "declared" if placement == "declared" else "all"
                text = set_values(text, ("pool",), {"models_per_host": per_host})
                rented["engine_proxy"] = placement == "all_proxy"
                rented["models"] = list(body.get("rented_models") or []) if per_host == "declared" else None
            # Each top-level field is written where it differs from the file, or where the engine
            # switches — a save that changes nothing leaves the file saying what it said (D211).
            switching = rented_engine != config.rented_engine()
            if "engine_start" in body:
                # Blank means "the engine's own start" (D97), which the file says as null.
                start = (body["engine_start"] or "").strip() or None
                if switching or start != config.rented.engine_start:
                    rented["engine_start"] = start
            if body.get("image"):
                rented["image"] = body["image"]
            if "engine_port" in body:
                port = body["engine_port"]
                if port is not None and (isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535):
                    return _error(400, "bad_port", "engine_port is a port number, or null for the engine's own")
                if switching or port != config.rented.engine_port:
                    rented["engine_port"] = port
            if "images" in body:
                images = [
                    {k: v for k, v in item.items()
                     if k in ("image", "min_driver", "note", "capabilities") and v not in (None, "", [])}
                    for item in body.get("images") or []
                ]
                now = [i.model_dump(mode="json", exclude_defaults=True) for i in config.rented.images]
                if switching or images != now:
                    rented["images"] = images
            # How each other engine's machines start (D211). Sent, `engine_setup` is the whole of
            # it: {engine: {image, images, engine_start, engine_options, engine_port}}. Unsent, it is
            # kept — and where rented.engine switches to an engine it sets up, that setup becomes the
            # top-level fields and the old engine's goes under engine_setup in its place, in this one
            # write (the file refuses an engine said in both places).
            setups, moved, refused = _engine_setups_written(config, rented_engine, body)
            if refused is not None:
                return refused
            if moved is not None:
                for key, empty in (("image", None), ("images", []), ("engine_start", None), ("engine_port", None)):
                    if key not in body or (key == "image" and not body.get("image")):
                        rented[key] = moved.get(key, empty)
            setups_before = {e: s.model_dump(mode="json", exclude_defaults=True) for e, s in config.rented.engine_setup.items()}
            # Named options of the engine's own start (D100). Unsent, the ones the new engine
            # also offers are kept, so switching engine never leaves a name it would refuse.
            offered = get_engine(rented_engine).options
            options = body.get("engine_options")
            if options is None:
                kept = moved.get("engine_options", []) if moved is not None else config.rented.engine_options
                options = [o for o in kept if o in offered]
            if not isinstance(options, list) or not all(isinstance(o, str) for o in options):
                return _error(400, "bad_options", "engine_options is a list of option names")
            if list(options) != list(config.rented.engine_options):
                rented["engine_options"] = list(dict.fromkeys(options))
            text = set_values(text, ("rented",), rented)
            text = _with_engine_setups(text, setups_before, setups)

            builds = body.get("builds") or {}
            for name in config.pool.model_set:
                build = (builds.get(name) or "").strip()
                text = _with_builds(text, config, name, {rented_engine: build} if build else {})

            for host in config.hosts if per_host is not None else ():
                if per_host == "declared" and host.models is None:
                    held = config.models_held_by(host)
                    text = set_in_list_item(text, "hosts", "id", host.id, {"models": held})
                elif per_host == "all" and host.models is not None:
                    text = set_in_list_item(text, "hosts", "id", host.id, {"models": None})
            # The model profiles, with the engine their builds are for (D111): switched apart,
            # each half would be refused until the other was saved.
            if "profiles" in body:
                if placement is not None:
                    return _error(400, "bad_request", "send `placement` or `profiles`, not both: profiles say what hosts hold")
                text, refused = _write_profiles(text, body)
                if refused is not None:
                    return refused
        except CannotEdit as exc:
            return _error(409, "cannot_edit", str(exc))
        if body.get("plan_only"):
            # What saving would do, for the console to show before it writes: nothing is written.
            return _plan_only(text, version)
        return _validate_plan_apply(text, version, body)

    def _with_engine_setups(text: str, before: dict[str, Any], after: dict[str, Any]) -> str:
        """`text` with `rented.engine_setup` saying `after` (D211), written engine by engine so what
        the file says about an engine left alone — comments inside it included — stays as it is."""
        if after == before:
            return text
        whole = set_values(text, ("rented",), {"engine_setup": after})
        if not before or not after or not (after.keys() & before.keys()):
            # Nothing there yet to edit within, or nothing of it kept: the whole of it, once.
            return whole
        try:
            edited = text
            for engine in before.keys() - after.keys():
                edited = remove_key(edited, ("rented", "engine_setup"), engine)
            changed = {e: v for e, v in after.items() if before.get(e) != v}
            return set_values(edited, ("rented", "engine_setup"), changed) if changed else edited
        except CannotEdit:
            # Written on one line, say: it has no comments inside to keep.
            return whole

    def _engine_setups_written(
        config: PoolConfig, rented_engine: str, body: dict
    ) -> tuple[dict[str, Any], Optional[dict[str, Any]], Optional[JSONResponse]]:
        """What `rented.engine_setup` becomes (D211), the setup moved to the top-level fields where
        rented.engine switches to an engine the file sets up (else None), or why it cannot be."""
        existing = {e: s.model_dump(mode="json", exclude_defaults=True) for e, s in config.rented.engine_setup.items()}
        old = config.rented_engine()
        switched = rented_engine != old
        sent = body.get("engine_setup")
        if sent is None:
            setups = dict(existing)
            if not switched:
                return setups, None, None
            # The new engine starts as the file set it up (or from its own defaults), and the old
            # engine's top-level setup is kept under its name — never left as the new one's.
            moved = setups.pop(rented_engine, {})
            before = config.rented_setup(old).model_dump(mode="json", exclude_defaults=True)
            if before and old != "container":
                setups[old] = before
            return setups, moved, None
        if not isinstance(sent, dict):
            return {}, None, _error(400, "bad_setup", "engine_setup is {engine: {image, images, engine_start, engine_options, engine_port}}")
        installed = set(available_engines())
        setups = {}
        for engine, setup in sent.items():
            if engine not in installed:
                return {}, None, _error(400, "bad_engine", f"engine_setup names {engine!r}; installed: {sorted(installed)}")
            if engine == rented_engine:
                return {}, None, _error(400, "bad_setup", f"{engine} is rented.engine: send its setup as the top-level fields, not under engine_setup")
            if not isinstance(setup, dict):
                return {}, None, _error(400, "bad_setup", f"engine_setup.{engine} is a mapping")
            cleaned = {k: v for k, v in setup.items()
                       if k in ("image", "images", "engine_start", "engine_options", "engine_port") and v not in (None, "", [])}
            if isinstance(cleaned.get("engine_start"), str):
                cleaned["engine_start"] = cleaned["engine_start"].strip()
            if "images" in cleaned and isinstance(cleaned["images"], list):
                cleaned["images"] = [
                    {k: v for k, v in item.items() if k in ("image", "min_driver", "note", "capabilities") and v not in (None, "", [])}
                    for item in cleaned["images"] if isinstance(item, dict) and str(item.get("image") or "").strip()
                ] or None
                if cleaned["images"] is None:
                    del cleaned["images"]
            try:
                checked = EngineSetup.model_validate(cleaned)
            except ValidationError as exc:
                return {}, None, _error(400, "bad_setup", f"engine_setup.{engine}: {exc.errors()[0].get('msg')}")
            offered = get_engine(engine).options
            wrong = [o for o in checked.engine_options if o not in offered]
            if wrong:
                return {}, None, _error(400, "bad_options", f"{engine} offers no option {wrong[0]!r}")
            dumped = checked.model_dump(mode="json", exclude_defaults=True)
            if dumped:
                setups[str(engine)] = dumped
        # Sent whole, the old engine's setup is among it where the operator kept it; the top-level
        # fields the body leaves out are the new engine's defaults.
        return setups, ({} if switched else None), None

    def _write_profiles(text: str, body: dict) -> tuple[str, Optional[JSONResponse]]:
        """`text` with the model profiles in `body` written in, or why they cannot be (D111).

        `profiles` is the whole set, {name: {model: build}}; `rent` the names rented as, in the
        order the pool prefers them; `add` models and builds new to the pool, each
        {name, builds: [{tag, engine, size_gb}]}, found by the operator's search.

        Two things are done for the operator because getting them wrong is silent: a build is
        added to the catalog *after* the ones already there, so what every other host resolves
        to does not move; and where a configured host held the whole set and cannot serve a
        model added here, the set is spread across hosts (`declared`) with each such host
        keeping exactly what it held.
        """
        config = supervisor.config
        profiles = body.get("profiles")
        rent = body.get("rent")
        if not isinstance(profiles, dict) or not isinstance(rent, list):
            return text, _error(400, "bad_request", "send `profiles`: {name: {model: build}}, and `rent`: a list of their names")
        if not rent:
            return text, _error(400, "bad_request", "tick at least one profile for the pool to rent hosts as")
        for name, models in profiles.items():
            if not _PROFILE_NAME.match(str(name)):
                return text, _error(400, "bad_profile", f"not a profile name: {name!r} — letters, digits, spaces, '.', '_' and '-'")
            if not isinstance(models, dict) or not models:
                return text, _error(400, "bad_profile", f"profile {name!r} holds no model")
            for model, build in models.items():
                if not _MODEL_NAME.match(str(model)) or not _profile_build(str(build or "")):
                    return text, _error(400, "bad_profile", f"profile {name!r}: not a model and build: {model!r} → {build!r}")
        unknown = [name for name in rent if name not in profiles]
        if unknown:
            return text, _error(400, "bad_profile", f"rent names profiles that are not sent: {unknown}")
        # How many cards each profile's copies span (D114). Not sent, it is kept for the profiles
        # still here, so a profile removed takes its split with it rather than leave the file
        # naming a profile that no longer exists.
        split_sent = body.get("split")
        if split_sent is None:
            split = {name: cards for name, cards in config.rented.split_across_cards.items() if name in profiles}
        elif not isinstance(split_sent, dict):
            return text, _error(400, "bad_request", "send `split`: {profile name: cards per copy}")
        else:
            split = {}
            for name, cards in split_sent.items():
                if name not in profiles:
                    return text, _error(400, "bad_profile", f"split names a profile that is not sent: {name!r}")
                if isinstance(cards, bool) or cards not in (1, 2, 4, 8):
                    return text, _error(400, "bad_profile", f"profile {name!r}: a model can be split across 1, 2, 4 or 8 cards")
                if cards > 1:
                    split[str(name)] = int(cards)

        installed = set(available_engines())
        model_set = list(config.pool.model_set)
        added: dict[str, list[dict[str, Any]]] = {}
        for item in body.get("add") or []:
            name = str((item or {}).get("name") or "").strip()
            if not _MODEL_NAME.match(name):
                return text, _error(400, "bad_model", f"not a model name: {name!r}")
            for build in (item or {}).get("builds") or []:
                tag, engine = str(build.get("tag") or "").strip(), str(build.get("engine") or "")
                if not _MODEL_NAME.match(tag):
                    return text, _error(400, "bad_build", f"not a build name: {tag!r}")
                if engine not in installed:
                    return text, _error(400, "bad_engine", f"no engine {engine!r}; installed: {sorted(installed)}")
                size = build.get("size_gb")
                variant: dict[str, Any] = {"tag": tag, "engine": engine}
                if isinstance(size, (int, float)) and size > 0:
                    variant["size_gb"] = round(float(size), 3)
                said, wrong = _traits_from(build)
                if wrong:
                    return text, _error(400, "bad_build", f"{tag}: {wrong}")
                variant.update({k: v for k, v in said.items() if v is not None})
                added.setdefault(name, []).append(variant)
            if name not in model_set:
                model_set.append(name)
        # Every model a profile holds is in the pool's set: a profile is how it gets served.
        for models in profiles.values():
            for model in models:
                if model not in model_set:
                    model_set.append(model)

        # What an existing build serves and takes, as the operator corrected it (D143).
        described: dict[str, dict[str, dict[str, Any]]] = {}
        described_items = body.get("describe") or []
        if not isinstance(described_items, list) or not all(isinstance(i, dict) for i in described_items):
            return text, _error(400, "bad_build", "`describe` is a list of {model, tag, serves?, inputs?}")
        for item in described_items:
            name, tag = str(item.get("model") or ""), str(item.get("tag") or "")
            listed = config.catalog.get(name)
            # A model with no catalog entry is served under its own name: that is its one build.
            tags = {v.tag for v in listed.variants} if listed else ({name} if name in config.pool.model_set else set())
            if tag not in tags:
                return text, _error(400, "bad_build", f"the catalog lists no build {tag!r} of {name!r} to describe")
            said, wrong = _traits_from(item)
            if wrong:
                return text, _error(400, "bad_build", f"{tag}: {wrong}")
            described.setdefault(name, {})[tag] = said
        for name in dict.fromkeys([*added, *described]):
            text = _with_variants(text, config, name, added.get(name, []), described.get(name))
        new_models = [name for name in model_set if name not in config.pool.model_set]
        if new_models:
            text = set_values(text, ("pool",), {"model_set": model_set})
        # A configured host told to hold the whole set cannot hold a model built only for the
        # rented engine; spread the set, and let it keep exactly what it held.
        if config.pool.models_per_host == "all" and new_models:
            cannot = [
                host for host in config.hosts
                if not host.disabled and any(
                    not _host_can_serve(config, host, name, added.get(name, [])) for name in new_models
                )
            ]
            if cannot:
                text = set_values(text, ("pool",), {"models_per_host": "declared"})
                for host in config.hosts:
                    if host.models is None:
                        text = set_in_list_item(text, "hosts", "id", host.id, {"models": list(config.pool.model_set)})
        rented: dict[str, Any] = {
            "model_profiles": {str(k): {str(m): str(b) for m, b in v.items()} for k, v in profiles.items()},
            "rent_profiles": [str(name) for name in rent],
        }
        if split or config.rented.split_across_cards:
            rented["split_across_cards"] = split
        # Each profile's own platforms (D328), likewise: kept for the profiles still here, and
        # taken away with a profile removed or renamed.
        platforms = {name: list(said) for name, said in config.rented.profile_accelerators.items() if name in profiles}
        if platforms != config.rented.profile_accelerators:
            rented["profile_accelerators"] = platforms
        # And each profile's own image and engine options (D366), the same way.
        images = {name: own.model_dump(exclude_defaults=True) for name, own in config.rented.profile_images.items()
                  if name in profiles}
        if set(images) != set(config.rented.profile_images):
            rented["profile_images"] = images
        options = {name: list(said) for name, said in config.rented.profile_engine_options.items() if name in profiles}
        if options != config.rented.profile_engine_options:
            rented["profile_engine_options"] = options
        # And what each states of the offer policy for itself (D393).
        policies = {name: dict(own) for name, own in config.rented.profile_offer_policy.items() if name in profiles}
        if policies != config.rented.profile_offer_policy:
            rented["profile_offer_policy"] = policies
        # One way to say what rented hosts hold (D111); the router in front of several engine
        # processes follows each profile's size, not a switch for the whole pool.
        if config.rented.models is not None:
            rented["models"] = None
        if config.rented.engine_proxy:
            rented["engine_proxy"] = False
        return set_values(text, ("rented",), rented), None

    @app.put("/pool/config/profiles")
    async def set_profiles(request: Request) -> JSONResponse:
        """Write the model profiles and which of them the pool rents as, in one change (D111) —
        written into the file in place, then validated, planned and confirmed like every other
        change. The file's own rules decide what is allowed: a build the catalog does not list
        for its model, or one rented hosts cannot run, is refused in words. The console saves
        these with the engine, through `PATCH /pool/config/engine`, since a profile's builds
        are one engine's."""
        if store() is None:
            return _error(400, "no_config_file", "this pool was not started from a file")
        body = await request.json()
        if supervisor.config.rented is None:
            return _error(400, "cannot_rent", "this pool has no rented capacity to configure")
        text, version = store().read()
        try:
            text, refused = _write_profiles(text, body)
        except CannotEdit as exc:
            return _error(409, "cannot_edit", str(exc))
        if refused is not None:
            return refused
        return _validate_plan_apply(text, version, body)

    @app.get("/pool/models/search")
    async def search_models(q: str) -> JSONResponse:
        """Find a model to put in a profile, by any part of its name (D111): the model hub,
        asked live, and Ollama's library from the directory's cache. Read-only; the hub is asked
        with no credential, at the directory's pace. The library is read only when the operator
        asks (`POST /pool/directory/refresh`); this says whether it ever has been."""
        term = (q or "").strip()
        if not valid_search(term):
            return _error(400, "bad_search", "search for a model's name: letters, digits, '.', '_', '-' and '/'")
        library = await asyncio.to_thread(
            read_directory, supervisor.db, term, tuple(supervisor.config.pool.model_set)
        )
        hub: list[dict[str, Any]] = []
        hub_problem = None
        try:
            hub = await supervisor.directory.search_hub(term)
        except HubUnavailable as exc:
            hub_problem = str(exc)
        return JSONResponse({
            "query": term,
            "hub": hub,
            "hub_problem": hub_problem,
            "library": library.get("models", []),
            "library_read": bool(library.get("refreshed", {}).get("ollama")),
            "library_refreshing": supervisor.directory.running,
            "in_pool": list(supervisor.config.pool.model_set),
        })

    @app.get("/pool/models/size")
    async def model_size(repo: str) -> JSONResponse:
        """One hub repository's weights, exactly, from its file listing (D111) — a search only
        has the hub's estimate, and a profile's minimums are worked out from this."""
        if not valid_search(repo):
            return _error(400, "bad_repo", "name a repository: letters, digits, '.', '_', '-' and '/'")
        try:
            size = await supervisor.directory.exact_size(repo)
        except HubUnavailable as exc:
            return _error(502, "hub_unavailable", str(exc))
        return JSONResponse({"repo": repo, "size_gb": size})

    @app.get("/pool/builds")
    async def builds_on_hub(model: str, engine: Optional[str] = None, search: Optional[str] = None,
                            fresh: bool = False) -> JSONResponse:
        """An engine's builds of one of the pool's models, found on the model hub and sorted
        (D100): the original and its quantisations, each with its precision, size, the cards it
        runs on and whether a rented host can fetch it; files the engine cannot load and
        different models under similar names left out, and counted.

        Read-only, and asked of the hub with no credential. Served from the model directory's
        cache (D101) unless it is stale or `fresh` is asked; a lookup is cached for everyone. The
        operator's choice is saved through the engine editor like any other build.
        """
        engine = engine or supervisor.config.rented_engine()
        if not _MODEL_NAME.match(model or ""):
            return _error(400, "bad_model", "name a model: letters, digits, '.', '_', ':', '-' and '/'")
        try:
            adapter = get_engine(engine)
        except EngineNotFound:
            return _error(400, "bad_engine", f"no engine {engine!r}; installed: {sorted(available_engines())}")
        if not getattr(adapter, "builds_on_hub", False):
            return _error(
                400, "no_hub",
                f"{engine!r} builds are named in its own library, not found on a model hub",
            )
        if search is not None and not valid_search(search):
            return _error(400, "bad_search", "search for a model's name: letters, digits, '.', '_', '-' and '/'")
        try:
            found = await supervisor.directory.lookup(model, search or None, fresh=fresh)
        except HubUnavailable as exc:
            return _error(502, "hub_unavailable", str(exc))
        return JSONResponse(found | {"engine": engine})

    @app.get("/pool/directory")
    async def directory(q: Optional[str] = None) -> JSONResponse:
        """The model directory (D101): Ollama's library and the hub builds looked up so far,
        from the cache — nothing here asks either of them anything."""
        # Asked before reading, not after: a refresh that ends between the two would otherwise be
        # reported finished beside what it had half written (found by CI).
        refreshing = supervisor.directory.running
        found = await asyncio.to_thread(
            read_directory, supervisor.db, q, tuple(supervisor.config.pool.model_set)
        )
        settings = supervisor.config.directory
        return JSONResponse(found | {
            "refreshing": refreshing,
            "settings": settings.model_dump(),
            "offers": engine_offers(),
            "model_set": list(supervisor.config.pool.model_set),
            "placement": supervisor.config.pool.models_per_host,
            "rented_models": (
                list(supervisor.config.rented.models)
                if supervisor.config.rented and supervisor.config.rented.models is not None else None
            ),
            "engine_options": list(supervisor.config.rented.engine_options) if supervisor.config.rented else [],
            "rent_profiles": list(supervisor.config.rented.rent_profiles) if supervisor.config.rented else [],
        })

    @app.post("/pool/directory/refresh")
    async def refresh_directory() -> JSONResponse:
        """Refresh the directory now, in the background. It reads Ollama's library and looks up
        builds on the hub at the stated pace; the status says how far it has got."""
        started = supervisor.directory.start()
        return JSONResponse(status_code=202, content={
            "started": started,
            "detail": "refreshing" if started else "a refresh is already running",
        })

    @app.post("/pool/config/models")
    async def add_models(request: Request) -> JSONResponse:
        """Add models to the pool from the directory, with a build for each engine (D101).

        One write, like every other editor: the model set, each model's builds, the hosts it is
        rented for and the engine's options, then validated, planned and confirmed. A model no
        host can hold is refused by the file's own rules, in words, before anything is written.
        """
        if store() is None:
            return _error(400, "no_config_file", "this pool was not started from a file")
        body = await request.json()
        config = supervisor.config
        wanted = body.get("add")
        if not isinstance(wanted, list) or not wanted:
            return _error(400, "bad_request", "send `add`: a list of models, each with its `name` and `builds`")
        installed = set(available_engines())
        model_set = list(config.pool.model_set)
        rent_for = list(config.rented.models or []) if config.rented and config.rented.models is not None else None
        text, version = store().read()
        try:
            for item in wanted:
                name = str((item or {}).get("name") or "").strip()
                if not _MODEL_NAME.match(name):
                    return _error(400, "bad_model", f"not a model name: {name!r}")
                builds = {str(k): str(v).strip() for k, v in ((item or {}).get("builds") or {}).items() if str(v).strip()}
                unknown = set(builds) - installed
                if unknown:
                    return _error(400, "bad_engine", f"no engine {sorted(unknown)}; installed: {sorted(installed)}")
                for tag in builds.values():
                    if not _MODEL_NAME.match(tag):
                        return _error(400, "bad_build", f"not a build name: {tag!r}")
                only = bool(item.get("workloads_only"))
                if only and name in model_set:
                    return _error(400, "bad_model", f"{name!r} is already in the shared set; it cannot also be workloads-only")
                if not only and name not in model_set:
                    model_set.append(name)
                if not only and item.get("rent_for") and rent_for is not None and name not in rent_for:
                    rent_for.append(name)
                # Outside the shared set when workloads-only: the shared hosts never fetch it (D115).
                text = _with_builds(text, config, name, builds, workloads_only=only)
            if model_set != list(config.pool.model_set):
                text = set_values(text, ("pool",), {"model_set": model_set})
            rented: dict[str, Any] = {}
            if rent_for is not None and rent_for != list(config.rented.models or []):
                rented["models"] = rent_for
            if "engine_options" in body and config.rented is not None:
                options = body.get("engine_options")
                if not isinstance(options, list) or not all(isinstance(o, str) for o in options):
                    return _error(400, "bad_options", "engine_options is a list of option names")
                if list(options) != list(config.rented.engine_options):
                    rented["engine_options"] = list(dict.fromkeys(options))
            if rented:
                text = set_values(text, ("rented",), rented)
        except CannotEdit as exc:
            return _error(409, "cannot_edit", str(exc))
        answer = _validate_plan_apply(text, version, body)
        if answer.status_code != 200:
            return answer
        # A rented build whose image is known not to load its architecture is said beside the answer,
        # never refused (D366).
        warnings = await supervisor.architecture_warnings(supervisor.config)
        if not warnings:
            return answer
        return JSONResponse({**json.loads(answer.body), "warnings": warnings})

    def _configured_host(host_id: str) -> Optional[JSONResponse]:
        """None when `host_id` is a host this pool's file configures; otherwise why not."""
        if store() is None:
            return _error(400, "no_config_file", "this pool was not started from a file")
        if any(host.id == host_id for host in supervisor.config.hosts):
            return None
        if supervisor.fleet is not None and host_id in supervisor.fleet.hosts:
            return _error(
                400, "rented_host",
                f"{host_id!r} is rented: it is released from the Rented capacity screen, not removed",
            )
        return _error(404, "unknown_host", f"no configured host {host_id!r}")

    @app.patch("/pool/config/hosts/{host_id}")
    async def set_host_service(host_id: str, request: Request) -> JSONResponse:
        """Take a configured host out of service, or return it (`disabled` in the file).

        The host stays in the file and comes back with one click; requests already on it finish.
        The file's own rules still hold — taking out the only host that serves a model is
        refused, with the reason, rather than leaving that model with nowhere to go.
        """
        refused = _configured_host(host_id)
        if refused is not None:
            return refused
        body = await request.json()
        if not isinstance(body.get("disabled"), bool):
            return _error(400, "bad_request", "send `disabled`: true to take the host out of service, false to return it")
        text, version = store().read()
        try:
            text = set_in_list_item(text, "hosts", "id", host_id, {"disabled": body["disabled"]})
        except CannotEdit as exc:
            return _error(409, "cannot_edit", str(exc))
        return _validate_plan_apply(text, version, body)

    @app.delete("/pool/config/hosts/{host_id}")
    async def remove_host(host_id: str, request: Request) -> JSONResponse:
        """Remove a configured host from the pool's file.

        Typed to confirm, like anything that cannot be undone with one click: the host's entry
        leaves the file. Requests already on it finish; its tunnels close. The file keeps its
        own history, so the previous version can be rolled back to.
        """
        refused = _configured_host(host_id)
        if refused is not None:
            return refused
        try:
            body = await request.json()
        except ValueError:
            body = {}
        text, version = store().read()
        try:
            text = remove_list_item(text, "hosts", "id", host_id)
        except CannotEdit as exc:
            return _error(409, "cannot_edit", str(exc))
        # What the file would say first: a removal the rules refuse is never offered to confirm.
        errors = store().validate(text)
        if errors:
            return _error(400, "invalid_config", "; ".join(errors))
        if str(body.get("confirm")) != host_id:
            changes = planned(store().parse(text))
            listed = [c.as_dict() for c in changes]
            for change in listed:
                if change["kind"] == "host_removed":
                    change["requires_retype"], change["value"] = True, host_id
            return JSONResponse(status_code=400, content={
                "error": "not_confirmed",
                "detail": f"removing a host is confirmed by typing its id; send `confirm`: {host_id!r}",
                "changes": listed,
            })
        return _validate_plan_apply(text, version, body)

    # --- the models on one machine of the operator's own (D260) ---

    def _machine_host(host_id: str) -> tuple[Any, Optional[JSONResponse]]:
        """The configured machine `host_id` names — not a rented one, not a hosted API — or why
        its models are not chosen here."""
        refused = _configured_host(host_id)
        if refused is not None:
            return None, refused
        host = next(h for h in supervisor.config.hosts if h.id == host_id)
        if host.kind == "hosted":
            return None, _error(400, "hosted_host", f"{host_id!r} is a hosted API: its models and prices are chosen on the "
                                                    "Providers screen")
        return host, None

    def _shown_engine(host: Any) -> str:
        """The engine a machine runs for what the console shows: its own or the pool's; under
        `auto` the one its agent chose, or the first it may choose until it has said (D161)."""
        supervised = supervisor.hosts.get(host.id)
        chosen = supervisor.engine_name_of(supervised) if supervised is not None else None
        return chosen or supervisor.config.engines_of(host)[0]

    def _add_sources(host: Any, engine_name: str) -> dict[str, Any]:
        """Where a model new to the pool can be found for this engine, by the engine's own
        declarations: the model hub for one that builds from it, Ollama's library for one with no
        rule of its own that does not; a trained model's engine on Models → Add model, which holds
        a build to its files (S15). A machine whose agent chooses its engine needs a build for
        each, and takes them from the Configuration screen."""
        if len(supervisor.config.engines_of(host)) > 1:
            return {"engine": engine_name, "hub": False, "library": False, "typed": False,
                    "elsewhere": _AUTO_WORDS.format(host=host.id), "elsewhere_screen": "config"}
        try:
            engine = get_engine(engine_name)
        except EngineNotFound:
            return {"engine": engine_name, "hub": False, "library": False, "typed": False,
                    "elsewhere": f"no engine {engine_name!r} is installed in this pool", "elsewhere_screen": None}
        trained = engine_name in TRAINED_ENGINES
        on_hub = bool(getattr(engine, "builds_on_hub", False))
        return {
            "engine": engine_name,
            "hub": on_hub and not trained,
            "library": not on_hub and not trained and getattr(engine, "build_tag", None) is None,
            "typed": not trained,
            "fetch_pattern": _fetch_pattern(engine),
            "fetch_hint": fetch_hint_of(engine),
            "elsewhere": ("a build of this engine names the files it is made from, checked against them before it "
                          "is saved: add it on Models → Add model, and it is then offered here from the catalog")
            if trained else None,
            "elsewhere_screen": "models" if trained else None,
        }

    def _machine_facts(supervised: Any) -> dict[str, Any]:
        """What the machine's agent last said it has, for whether a model fits: memory total and
        available, the largest card of its own memory, disk free where it keeps models. Nones where
        it has no agent or did not answer — said as unknown, never guessed."""
        view = getattr(supervised, "agent", None)
        facts = view.facts if view is not None and view.reachable and isinstance(view.facts, dict) else None
        if facts is None:
            return {"known": False, "memory_total_bytes": None, "memory_available_bytes": None,
                    "card_memory_bytes": None, "disk_free_bytes": None}
        memory = facts.get("memory") if isinstance(facts.get("memory"), dict) else {}
        disk = facts.get("disk") if isinstance(facts.get("disk"), dict) else {}
        cards = [a.get("memory_bytes") for a in facts.get("accelerators") or []
                 if isinstance(a, dict) and not a.get("unified") and _whole(a.get("memory_bytes"))]
        return {
            "known": True,
            "memory_total_bytes": _whole(memory.get("total_bytes")),
            "memory_available_bytes": _whole(memory.get("available_bytes"), 0),
            "card_memory_bytes": max(cards) if cards else None,
            "disk_free_bytes": _whole(disk.get("free_bytes"), 0),
        }

    def _build_view(variant: Any, measured: Optional[float] = None) -> dict[str, Any]:
        """A build as the panel shows it: its size from the catalog, else as measured (D108)."""
        size = variant.size_gb or measured
        return {"tag": variant.tag, "engine": variant.engine, "precision": variant.dtype,
                "kinds": sorted(variant.kinds()), "size_gb": size}

    @app.get("/pool/config/hosts/{host_id}/models")
    async def host_models(host_id: str) -> JSONResponse:
        """The models on one machine of the operator's own, for the Hosts screen's panel (D260):
        each with the build it serves and its state, the catalog's models it could add, what its
        agent says the machine has, and where a model new to the pool is found for its engine."""
        host, refused = _machine_host(host_id)
        if refused is not None:
            return refused
        config = supervisor.config
        supervised = supervisor.hosts.get(host_id)
        engine_name = _shown_engine(host)
        caps = supervised.capabilities if supervised is not None else frozenset(host.capabilities)
        held = config.models_held_by(host)
        engine = supervisor.engine_for(supervised) if supervised is not None else None
        report = _agent_report(supervised)
        # The build of each, by the resolver's rule — read from the file, so a machine whose agent
        # has not yet said which engine it chose (D161) still shows what it will be given.
        builds = {name: config.build_for_host(host, name, engine_name, caps) for name in held}
        candidates_of = {
            name: config.build_for_host(host, name, engine_name, caps) for name in config.pool.model_set
            if name not in held and not config.hosted_only(name)
            and all(config.build_for_host(host, name, e, caps) is not None for e in config.engines_of(host))
        }
        unsized = {name: v.tag for name, v in [*builds.items(), *candidates_of.items()] if v is not None and not v.size_gb}
        sizes = build_sizes_gb(supervisor.db, unsized) if unsized else {}
        tags = {name: v.tag for name, v in builds.items() if v is not None}
        states = {s["tag"]: s for s in _model_states(
            set(tags.values()), progress={}, agent_models=report,
            resident=frozenset(supervised.resident) if supervised else frozenset(),
            available=frozenset(supervised.available) if supervised else frozenset(),
            loads_by_restart=bool(getattr(engine, "loads_by_restart", False)), restart_asked=False,
            on_demand=frozenset(tag for name, tag in tags.items() if host.residency_of(name) == "on_demand"),
        )}
        reported = {m["tag"]: m for m in (report or {}).get("models") or []
                    if isinstance(m, dict) and isinstance(m.get("tag"), str)}
        models = []
        for name in held:
            variant = builds[name]
            if variant is None:
                models.append({"name": name, "build": None, "state": "no build",
                               "detail": f"the catalog has no build of it {engine_name} can serve here"})
                continue
            build = _build_view(variant, sizes.get(name))
            if _whole(reported.get(variant.tag, {}).get("size_bytes")):
                build["size_gb"] = round(reported[variant.tag]["size_bytes"] / 1e9, 2)  # what the machine holds
            state = states.get(variant.tag) or {"state": "not here yet", "detail": "not on this machine yet"}
            models.append({"name": name, "build": build, "residency": host.residency_of(name),
                           # Whether its own entry says it, so a model that only matches the machine
                           # is not shown as following it (D278).
                           "residency_said": name in host.model_residency,
                           # How long the router waits for its whole answer here, and why (D321).
                           "whole_answer_wait": _wait_on(host, host_id, name, [variant.tag]),
                           **{k: v for k, v in state.items() if k != "tag"}})
        candidates = [{"name": name, "build": _build_view(variant, sizes.get(name))}
                      for name, variant in candidates_of.items() if variant is not None]
        per_host = config.pool.models_per_host
        return JSONResponse({
            "host_id": host_id,
            "engine": engine_name,
            "engines": list(config.engines_of(host)),
            "capabilities": sorted(caps),
            "residency": host.residency,
            "disabled": host.disabled,
            "models_per_host": per_host,
            # Where the host's models are written: its own `models` list, or — every machine holding
            # the pool's whole set — the set itself, which changes what every machine holds.
            "edits": "host" if per_host == "declared" else "pool_set",
            "models": models,
            "candidates": candidates,
            "machine": _machine_facts(supervised),
            "sources": _add_sources(host, engine_name),
            # Whether its engine can load a model on first use, so `on_demand` is one it may take (D39, D148).
            "may_load_on_demand": _may_be_on_demand(host),
        })

    def _may_be_on_demand(host: Any) -> bool:
        """Whether the file would take `residency: on_demand` for this host: an engine whose
        agent reports what it holds may be on demand only where it loads on first use (D148)."""
        for name in supervisor.config.engines_of(host):
            try:
                engine = get_engine(name)
            except EngineNotFound:
                return False
            if getattr(engine, "residency_from_agent", False) and not getattr(engine, "loads_on_request", False):
                return False
        return True

    @app.put("/pool/config/hosts/{host_id}/models")
    async def set_host_models(host_id: str, request: Request) -> JSONResponse:
        """Choose the models one machine of the operator's own holds, and its residency (D260), in
        one write, through validate → plan → apply like every other edit. `models` is the whole new
        list; `add` the builds new to the catalog among them, each `{name, tag, engine, size_gb?,
        serves?, inputs?}`, written after the builds already there; `residency` `pinned` or
        `on_demand`, the default for its models; `model_residency` how some of its models are held,
        by name (D272, D278) — one held as the machine says is written as a plain name again;
        `plan_only` answers what saving would do and writes nothing.

        A model added that is new to the pool joins `pool.model_set`; one taken off that nothing
        else holds or names leaves it, and its catalog entry with it, since the file refuses an
        entry for a model outside the set. Where every machine holds the whole set
        (`models_per_host: all`), the list *is* the set: adding or removing changes every machine's.
        """
        host, refused = _machine_host(host_id)
        if refused is not None:
            return refused
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return _error(400, "bad_request", "send a JSON object: `models`, `add`, `residency`")
        wanted, residency, adds = body.get("models"), body.get("residency"), body.get("add") or []
        per_model = body.get("model_residency")
        if wanted is None and residency is None and per_model is None:
            return _error(400, "bad_request", "send `models` (the whole new list), `residency`, `model_residency`, "
                                              "or more than one")
        if residency is not None and residency not in ("pinned", "on_demand"):
            return _error(400, "bad_residency", "residency is `pinned` or `on_demand`")
        if per_model is not None:
            if not isinstance(per_model, dict) or not per_model or not all(
                    isinstance(n, str) and r in ("pinned", "on_demand") for n, r in per_model.items()):
                return _error(400, "bad_residency", "`model_residency` is each model's name and how it is held: "
                                                    "`pinned` or `on_demand`")
            if supervisor.config.pool.models_per_host != "declared":
                return _error(400, "models_per_host_all", "every machine holds the pool's whole set here "
                                                          "(pool.models_per_host: all), so each holds its models as "
                                                          "the machine says: change the machine's residency, or set "
                                                          "pool.models_per_host to declared and name each machine's "
                                                          "models")
        if wanted is not None and (not isinstance(wanted, list) or not all(isinstance(n, str) for n in wanted)):
            return _error(400, "bad_request", "`models` is the whole list of model names this machine holds")
        if not isinstance(adds, list) or not all(isinstance(i, dict) for i in adds):
            return _error(400, "bad_request", "`add` is a list of {name, tag, engine, size_gb?}")
        if adds and wanted is None:
            return _error(400, "bad_request", "a build in `add` is for a model in `models`: send the list too")
        if per_model is not None:
            held = [n.strip() for n in wanted] if wanted is not None else supervisor.config.models_held_by(host)
            stranger = next((n for n in per_model if n not in held), None)
            if stranger is not None:
                return _error(400, "not_held", f"{stranger!r} is not one of {host_id!r}'s models: a residency is "
                                               "said for a model the machine holds")
        text, version = store().read()
        try:
            if wanted is not None:
                wanted = list(dict.fromkeys(n.strip() for n in wanted))
                bad = [n for n in wanted if not _MODEL_NAME.match(n)]
                if bad:
                    return _error(400, "bad_model", f"not a model name: {bad[0]!r}")
                if not wanted and supervisor.config.pool.models_per_host != "declared":
                    return _error(400, "no_models", "every machine holds the pool's whole set here, and that would leave "
                                                    "it with no model a machine can run")
                if not wanted:
                    return _error(400, "no_models", f"a machine holds at least one model; to stop {host_id!r} serving, take "
                                                    "it out of service or remove it")
                added, refused = _builds_to_add(host, adds, wanted)
                if refused is not None:
                    return refused
                text, refused = _with_host_models(text, host, wanted, added)
                if refused is not None:
                    return refused
            if per_model is not None:
                text = set_in_list_item(text, "hosts", "id", host_id, {"models": _models_held_as(
                    host, wanted if wanted is not None else supervisor.config.models_held_by(host),
                    residency or host.residency, per_model)})
            if residency is not None and residency != host.residency:
                text = set_in_list_item(text, "hosts", "id", host_id, {"residency": residency})
        except CannotEdit as exc:
            return _error(409, "cannot_edit", str(exc))
        if body.get("plan_only"):
            return _plan_only(text, version)
        return _validate_plan_apply(text, version, body)

    def _models_held_as(host: Any, names: list[str], default: str, per_model: dict[str, str]) -> list[Any]:
        """The host's `models` as written with `per_model`'s residencies (D278): a model said to be
        held as the machine holds its others is a plain name again, and follows the machine's
        residency when that changes; one held otherwise is `{name, residency}`. Models not named
        keep what their entries said — a longest run there too (D321)."""
        said = dict(host.model_residency)
        for name, held in per_model.items():
            if held == default:
                said.pop(name, None)
            else:
                said[name] = held
        written: list[Any] = []
        for name in dict.fromkeys(names):
            entry: dict[str, Any] = {"name": name}
            if name in said:
                entry["residency"] = said[name]
            if name in host.model_max_run_s:
                entry["max_run_s"] = host.model_max_run_s[name]
            written.append(entry if len(entry) > 1 else name)
        return written

    def _builds_to_add(host: Any, adds: list[dict[str, Any]], wanted: list[str]
                       ) -> tuple[dict[str, list[dict[str, Any]]], Optional[JSONResponse]]:
        """The catalog builds `add` asks for, by model, or why one cannot be: each for an engine
        this machine runs that takes a build so named — a trained model's engine on Add model,
        which checks a build against its files — and never a second build of a model for the same
        engine, which this machine would not serve: the first such build in the catalog is."""
        config = supervisor.config
        engines = config.engines_of(host)
        supervised = supervisor.hosts.get(host.id)
        caps = supervised.capabilities if supervised is not None else frozenset(host.capabilities)
        added: dict[str, list[dict[str, Any]]] = {}
        if adds and len(engines) > 1:
            return {}, _error(400, "engine_chosen_by_agent", _AUTO_WORDS.format(host=host.id))
        for item in adds:
            name = str(item.get("name") or "").strip()
            tag = str(item.get("tag") or "").strip()
            engine = str(item.get("engine") or "")
            if name not in wanted:
                return {}, _error(400, "bad_build", f"{name!r} is added a build but is not in `models`")
            if any(v["engine"] == engine for v in added.get(name, [])):
                return {}, _error(400, "bad_build", f"{name!r} is sent two builds for {engine}: a machine serves one — "
                                                    "send the one it should")
            if not _MODEL_NAME.match(tag):
                return {}, _error(400, "bad_build", f"not a build name: {tag!r}")
            if engine not in engines:
                return {}, _error(400, "wrong_engine", f"{host.id!r} runs {' or '.join(engines)}, and {tag!r} is a build for "
                                                       f"{engine or 'no engine'}: a machine is given builds of its own engine")
            if engine in TRAINED_ENGINES:
                return {}, _error(400, "add_on_models", f"a {engine} build names the files it is made from, checked against "
                                                        "them first: add it on Models → Add model, then pick it here")
            if not config._fetches(engine, tag):
                return {}, _error(400, "bad_build", f"{engine} does not fetch a build named {tag!r}: it takes "
                                                    f"{fetch_hint_of(get_engine(engine))}")
            entry = config.catalog.get(name)
            if entry is not None and entry.workloads_only:
                return {}, _error(400, "workloads_only", f"{name!r} is a model only workloads serve (workloads_only): take "
                                                         "that off it on the Configuration screen first")
            if entry is not None and any(v.tag == tag and v.engine in (None, engine) for v in entry.variants):
                continue  # already in the catalog: nothing to write
            first = config.build_for_host(host, name, engine, caps) if (entry is not None or name in config.pool.model_set) else None
            if first is not None:
                return {}, _error(409, "already_built", f"{name!r} already has a build {host.id!r} would serve on {engine}, "
                                                        f"{first.tag!r} — it is chosen before one added after it. Add this one "
                                                        "under a name of its own")
            variant: dict[str, Any] = {"tag": tag, "engine": engine}
            size = item.get("size_gb")
            if isinstance(size, (int, float)) and not isinstance(size, bool) and size > 0:
                variant["size_gb"] = round(float(size), 3)
            said, wrong = _traits_from(item)
            if wrong:
                return {}, _error(400, "bad_build", f"{tag}: {wrong}")
            variant.update({k: v for k, v in said.items() if v is not None})
            added.setdefault(name, []).append(variant)
        return added, None

    def _with_host_models(text: str, host: Any, wanted: list[str], added: dict[str, list[dict[str, Any]]]
                          ) -> tuple[str, Optional[JSONResponse]]:
        """`text` with this machine holding `wanted` (D260): new builds in the catalog, new models in
        the set, the host's own list where hosts declare theirs, and what nothing else holds or
        names out of the set and the catalog. Where every machine holds the whole set, the set."""
        config = supervisor.config
        current = config.models_held_by(host)
        new = [n for n in wanted if n not in current]
        gone = [n for n in current if n not in wanted]
        for name in new:
            if name not in config.pool.model_set and name not in added:
                return text, _error(400, "unknown_model", f"{name!r} is not in the pool: send its build in `add`, found in the "
                                                          "catalog or by a search")
            entry = config.catalog.get(name)
            if entry is not None and entry.workloads_only:
                return text, _error(400, "workloads_only", f"{name!r} is a model only workloads serve (workloads_only): take "
                                                           "that off it on the Configuration screen first")
        if config.pool.models_per_host == "declared":
            elsewhere = config.models_held_elsewhere(host.id)
            leaving = [n for n in gone if n not in elsewhere]
        else:
            leaving = gone  # every machine holds the set: off this one is off the set
        # A running workload names its models (D115): one leaving the set would be left with a
        # model the pool no longer knows. Said, and nothing written.
        serving = {m: w.name for w in supervisor.workloads.store.active() for m in w.models if m in leaving}
        if serving:
            said = "; ".join(f"{m!r} by workload {w!r}" for m, w in serving.items())
            return text, _error(409, "workload_serves_it", f"nothing else in the pool holds it, so it would leave the pool's "
                                                           f"set, and a running workload serves it: {said}. End the workload "
                                                           "first, or keep the model on a machine")
        model_set = [n for n in config.pool.model_set if n not in leaving]
        model_set += [n for n in new if n not in model_set]
        empty_catalog = not config.catalog
        for name, variants in added.items():
            text = _with_variants(text, config, name, variants)
        if added and empty_catalog:
            # A catalog the file did not have, or an empty one, is written one entry to a line, so
            # the entry can be taken out again — written whole on one line, it never could be.
            text = _catalog_as_block(text)
        for name in leaving:
            if name in config.catalog:
                text = _without_catalog_entry(text, name)
        if leaving and not [n for n in config.catalog if n not in leaving] and not added:
            text = set_values(text, (), {"catalog": {}})  # an emptied block reads as null, which the file refuses
        if model_set != list(config.pool.model_set):
            text = set_values(text, ("pool",), {"model_set": model_set})
            text = without_run_limits(text, config, model_set)
        if config.pool.models_per_host == "declared" and wanted != current:
            # Each model whose entry said its residency keeps saying it (D272).
            text = set_in_list_item(text, "hosts", "id", host.id, {"models": host.models_as_written(wanted)})
        return text, None

    def _catalog_as_block(text: str) -> str:
        """`text` with a top-level `catalog` written on one line — as a first entry is written where
        the file had none — written as a block, an entry to a line, each entry as it was."""
        lines = text.splitlines()
        found = [n for n, line in enumerate(lines) if re.match(r"^catalog\s*:\s*\{", line)]
        if len(found) != 1:
            return text
        at = found[0]
        try:
            entries = yaml.safe_load(lines[at].split(":", 1)[1])
        except yaml.YAMLError:
            return text
        if not isinstance(entries, dict) or not entries:
            return text
        def key(name: Any) -> str:  # bare where it reads back as itself, as an operator writes it
            bare = str(name)
            try:
                return bare if yaml.safe_load(f"{bare}: 0") == {name: 0} else json.dumps(bare)
            except yaml.YAMLError:
                return json.dumps(bare)

        lines[at:at + 1] = ["catalog:", *(f"  {key(name)}: {_as_yaml(entry)}" for name, entry in entries.items())]
        return "\n".join(lines) + ("\n" if text.endswith("\n") else "")

    def _without_catalog_entry(text: str, name: str) -> str:
        """`text` without the catalog entry for `name`, its key written bare or quoted."""
        for key in (name, f'"{name}"', f"'{name}'"):
            try:
                return remove_key(text, ("catalog",), key)
            except CannotEdit as exc:
                if "is not in the configuration" not in str(exc):
                    raise
        raise CannotEdit(f"the catalog entry for {name!r} could not be found to take out; take it out on the "
                         "Configuration screen")

    def planned(candidate: PoolConfig) -> list[Change]:
        """What a file would cause, with what the running plug-ins refuse among it (D136, D175,
        D210) — so a preview never says a change will work that saving it would refuse."""
        changes = plan_changes(supervisor.config, candidate, rented_now(), machines_now(), known_connections(),
                               memory_figure=lambda *build: build_memory_bytes(supervisor.db, *build))
        refused = supervisor.accounts.refuse(candidate)
        if refused is not None and refused not in {c.refused for c in changes}:
            changes.append(Change("providers", refused, refused=refused))
        # Said, never refused (D317): a change that leaves no enabled provider selling what the
        # mode searches for — a line of what it causes only where the pool was not so already.
        rents_nothing = supervisor.accounts.rents_nothing(candidate)
        if rents_nothing is not None and supervisor.accounts.rents_nothing(supervisor.config) is None:
            changes.append(Change("rents_nothing", rents_nothing))
        return changes

    def _plan_only(text: str, version: str) -> JSONResponse:
        """What writing `text` would do, said and not written (`plan_only`): the plan's lines, with
        what the running plug-ins refuse among them as refused lines rather than as an error, and the
        file version it was made from — sent back as `plan_version`, the write is refused if the file
        has changed since, rather than writing a change the operator did not see."""
        errors = store().validate(text)
        if errors:
            return _error(400, "invalid_config", "; ".join(errors))
        return JSONResponse({"changes": [c.as_dict() for c in planned(store().parse(text))], "version": version})

    def _validate_plan_apply(text: str, version: str, body: dict) -> JSONResponse:
        """The path every edit takes: validated, planned, and applied only if nothing that
        loosens a limit is unconfirmed."""
        based = body.get("plan_version")
        if based is not None and based != version:
            return _error(409, "stale_plan", "the configuration changed after its plan was shown: nothing was written — look at the plan again")
        errors = store().validate(text)
        if errors:
            return _error(400, "invalid_config", "; ".join(errors))
        candidate = store().parse(text)
        # What the running plug-ins refuse — an account's address changed (D175), a holding one
        # moved (D136), one the pool could not reach (D210) — is among the plan's refusals, refused
        # here, before the file is written, never after it.
        changes = planned(candidate)
        refused = [c.refused for c in changes if c.refused]
        if refused:
            return _error(409, "change_refused", "; ".join(refused))
        loosening = [c for c in changes if c.requires_retype]
        if loosening and str(body.get("confirm")) not in {str(c.requires_retype) for c in loosening}:
            return JSONResponse(
                status_code=400,
                content={
                    "error": "not_confirmed",
                    "detail": "this loosens a limit; send `confirm` with the new value",
                    "changes": [c.as_dict() for c in changes],
                },
            )
        try:
            new_version = store().apply(text, version)
        except (StaleVersion, ConfigError) as exc:
            return _error(409 if isinstance(exc, StaleVersion) else 400, "not_applied", str(exc))
        supervisor.reload_config()
        return JSONResponse({"version": new_version, "changes": [c.as_dict() for c in changes]})

    # --- provider accounts (D130, D134-D136) ---
    from .providers_api import register as register_providers

    register_providers(
        app, supervisor, error=_error, validate_plan_apply=_validate_plan_apply,
        plan_of=lambda text: planned(store().parse(text)),
    )

    # --- setting up renting, once an account is in (S14, D172) ---
    from .renting_setup_api import register as register_renting_setup

    register_renting_setup(
        app, supervisor, error=_error, validate_plan_apply=_validate_plan_apply,
        plan_of=lambda text: planned(store().parse(text)),
    )

    # --- trained models: Add model (S15, D178–D182) ---
    from .trained_api import register as register_trained

    register_trained(app, supervisor, error=_error, validate_plan_apply=_validate_plan_apply, plan_only=_plan_only)

    # --- hosted model APIs (S13, D171) ---
    from .hosted_api import register as register_hosted

    register_hosted(
        app, supervisor, error=_error, validate_plan_apply=_validate_plan_apply,
        plan_of=lambda text: planned(store().parse(text)),
    )

    # --- what is left in each provider account (D188) ---
    from .balances_api import register as register_balances

    register_balances(app, supervisor, error=_error)

    def _has_section(text: str, name: str) -> bool:
        """Is this block already in the file? A missing one is written whole, once."""
        import re as _re

        return bool(_re.search(rf"^\s+{_re.escape(name)}\s*:", text, _re.M))

    def _moves_holding(text: str) -> Optional[str]:
        """The checks a raw save or a rollback cannot skip: a holding connection pointed elsewhere
        (D136), a connection the pool could not reach without its own SSH key (D210). Anything else
        the file gets wrong, its own load refuses."""
        if store().validate(text):
            return None
        return supervisor.accounts.refuse(store().parse(text))

    @app.get("/pool/config/history")
    async def config_history() -> JSONResponse:
        if store() is None:
            return _error(400, "no_config_file", "this pool was not started from a file")
        return JSONResponse({"versions": store().history()})

    @app.post("/pool/config/rollback")
    async def rollback_config(request: Request) -> JSONResponse:
        if store() is None:
            return _error(400, "no_config_file", "this pool was not started from a file")
        asked = await request.json()
        wanted = asked.get("version", "")
        refused = _moves_holding(store().text_of(wanted) or "")
        if refused is not None:
            return _error(409, "change_refused", refused)
        # A rollback is a write like any other: one that turns containers on is confirmed (D180).
        try:
            turned_on = containers_turned_on(supervisor.config, store().parse(store().text_of(wanted) or ""))
        except ConfigError:
            turned_on = None
        if turned_on is not None and str(asked.get("confirm")) != turned_on.requires_retype:
            return JSONResponse(status_code=400, content={
                "error": "not_confirmed",
                "detail": f"this version turns containers on; send `confirm`: {turned_on.requires_retype!r}",
                "changes": [turned_on.as_dict()],
            })
        try:
            version = store().rollback(wanted)
        except ConfigError as exc:
            return _error(400, "invalid_config", str(exc))
        async with supervisor.pass_lock:  # a provider change never lands mid-pass (D135)
            supervisor.reload_config()
        return JSONResponse({"version": version})

    @app.post("/pool/hosts/test")
    async def test_host(request: Request) -> JSONResponse:
        """Test connection for an **unsaved** host definition. Saves nothing, spends nothing."""
        body = await request.json()
        try:
            # The engine the definition names, not the pool's default: the check speaks to it on
            # its own paths (D93, D142).
            named = body.get("engine") if isinstance(body, dict) else None
            engine = get_engine(named) if isinstance(named, str) and named else supervisor.engine
        except EngineNotFound as exc:
            return _error(400, "bad_host", str(exc))
        try:
            result = await test_connection(
                body,
                engine=engine,
                settings=supervisor.config.pool,
                model_set=supervisor.config.pool.model_set,
                catalog=supervisor.config.catalog,
            )
        except (TypeError, ValueError) as exc:
            return _error(400, "bad_host", str(exc))
        return JSONResponse(result)

    @app.get("/pool/account")
    async def account() -> JSONResponse:
        """Is the provider credential valid, and how much credit is left. Spends nothing."""
        if supervisor.fleet is None:
            return _error(400, "cannot_rent", "this pool has no rented capacity configured")
        status = await supervisor.fleet.provider.account()
        return JSONResponse(
            {
                "provider": supervisor.fleet.provider.name,
                "connection": supervisor.fleet.connection,
                "credential_valid": status.credential_valid,
                "credit_remaining": status.credit_remaining,
            }
        )

    # --- spending ---

    @app.post("/pool/leases")
    async def open_lease(request: Request) -> JSONResponse:
        body = await request.json()
        fleet = supervisor.fleet
        if "bid_ceiling" in body:
            return _error(400, "bad_request", _BID_CEILING_GONE)
        try:
            if fleet is not None:
                lease = fleet.open_lease(
                    workers=int(body["workers"]),
                    max_hours=float(body.get("max_hours", 4)),
                    max_spend=body.get("max_spend"),
                    allow_rent=bool(body.get("allow_rent", False)),
                    max_all_in_hourly=body.get("max_all_in_hourly"),
                )
            else:
                lease = supervisor.leases.open(
                    workers=int(body["workers"]),
                    max_hours=float(body.get("max_hours", 4)),
                    max_spend=body.get("max_spend"),
                    allow_rent=bool(body.get("allow_rent", False)),
                )
        except LeaseRefused as exc:
            return _error(400, "lease_refused", str(exc))
        except (KeyError, TypeError, ValueError) as exc:
            return _error(400, "bad_request", str(exc))
        return JSONResponse(
            {
                "lease_id": lease.lease_id,
                "worst_case": {
                    "dollars": lease.max_spend,
                    "hours": lease.max_hours,
                    "max_rented_hosts": config.limits.max_rented_hosts,
                    "max_hourly_burn": config.limits.max_hourly_burn,
                    "worst_case_hourly": supervisor.fleet.worst_case_hourly() if supervisor.fleet else 0.0,
                },
                # Per connection, where it is ended — its cap less that provider's margin — and
                # why each holds back what it does, in a sentence (D318). None with no dollars, or
                # where the pool rents nothing.
                "stops_at": ({name: round(stop, 4) for name, stop in fleet.stops_at(lease).items()}
                             if fleet is not None and lease.max_spend > 0 else None),
                "stop_line": fleet.stop_line(lease) if fleet is not None else None,
            },
            status_code=201,
        )

    # --- workloads (D115, docs/spec/workloads.md) ---

    def _workload_request(body: dict) -> Any:
        from .workloads import WorkloadRefused, WorkloadRequest, parse_policy, parse_targets

        for required in ("name", "hours"):
            if body.get(required) in (None, ""):
                raise KeyError(required)
        hours, spend = body.get("hours"), body.get("max_spend")
        for name, value in (("hours", hours), ("max_spend", spend)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                raise WorkloadRefused(f"{name} must be a number")
        targets, placement = parse_targets(body)
        return WorkloadRequest.of(
            str(body.get("name") or "").strip(), targets, float(hours),
            max_spend=float(spend) if spend is not None else None,
            profile=(str(body["profile"]).strip() or None) if body.get("profile") else None,
            kind=str(body.get("kind") or "roi"), placement=placement, policy=parse_policy(body),
        )

    async def _workload_call(fn):
        from .workloads import WorkloadRefused

        try:
            return await fn()
        except WorkloadRefused as exc:
            return _error(400, "workload_refused", str(exc))
        except (KeyError, TypeError, ValueError) as exc:
            return _error(400, "bad_request", f"missing or malformed field: {exc}")

    def _connection(name: str, key: Optional[str]) -> dict:
        """What the app owner puts in the chat client: one URL, one key (workloads.md §3)."""
        listen = supervisor.config.listen
        tls = bool(listen.tls_certfile and listen.tls_keyfile)
        scheme = "https" if tls else "http"
        host = listen.host if listen.host not in ("0.0.0.0", "::") else socket.gethostname()
        return {
            "base_url": f"{scheme}://{host}:{listen.port}/v1",
            "path_prefix_url": f"{scheme}://{host}:{listen.port}/w/{name}/v1",
            "api_key": key,
            "tls": tls,
            "shown_once": key is not None,
        }

    # --- provisioning keys (D117) ---

    @app.post("/pool/provisioners")
    async def create_provisioner(request: Request) -> JSONResponse:
        """A provisioning key and its grant; the key is in this answer **once**."""
        from ..provisioning_store import Grant
        from .workloads import WorkloadRefused

        body = await request.json()
        try:
            fields = {k: body[k] for k in (
                "max_open", "max_spend", "max_spend_per_day", "max_hours", "models", "kinds", "may_borrow",
                "idle_end_minutes", "max_idle_end_minutes", "certs", "hosted_per_day", "hosted_per_month", "sources")
                if k in body}
            grant = Grant.from_dict(fields)
            key = supervisor.provisioning.grant(str(body.get("name") or ""), grant, body.get("expires_hours"))
        except WorkloadRefused as exc:
            return _error(400, "provisioner_refused", str(exc))
        except (TypeError, ValueError) as exc:
            return _error(400, "bad_request", str(exc))
        view = supervisor.provisioning.store.get(body["name"]).view()
        return JSONResponse({"provisioner": view, "key": key, "shown_once": True}, status_code=201)

    @app.get("/pool/provisioners")
    async def list_provisioners() -> JSONResponse:
        provisioning = supervisor.provisioning
        return JSONResponse({
            "provisioners": [{**p.view(), **provisioning.usage(p.name)} for p in provisioning.store.all()],
            "max_spend_per_day": supervisor.config.provisioning.max_spend_per_day,
            "max_hosted_per_day": supervisor.config.provisioning.max_hosted_per_day,
            "pool_url": _connection("-", None)["base_url"].removesuffix("/v1"),
        })

    @app.delete("/pool/provisioners/{name}")
    async def revoke_provisioner(name: str, end_workloads: bool = False) -> JSONResponse:
        from .workloads import WorkloadRefused

        try:
            ended = supervisor.provisioning.revoke(name, end_workloads=end_workloads)
        except WorkloadRefused as exc:
            return _error(404, "not_found", str(exc))
        return JSONResponse({"provisioner": name, "revoked": True, "ended": ended})

    # --- named app keys for the shared pool (D193) ---

    @app.get("/pool/apps")
    async def list_apps() -> JSONResponse:
        """Every named app and its keys — ids and dates, never a key or a hash — beside the shared
        pool's URL. The configured app key is the unnamed one, and is not listed here."""
        keys_now = await asyncio.to_thread(named_app_keys.all)
        apps: dict[str, dict[str, Any]] = {}
        for key in keys_now:
            entry = apps.setdefault(key.app, {"app": key.app, "keys": [], "usable": False})
            entry["keys"].append(key.view())
            entry["usable"] = entry["usable"] or key.revoked_at is None
        return JSONResponse({"apps": list(apps.values()), "base_url": _connection("-", None)["base_url"]})

    @app.post("/pool/apps")
    async def create_app_key(request: Request) -> JSONResponse:
        """A new key for an app on the shared pool — the app made if it is new; a second key for an
        app already there is how a key is rotated. The key is in this answer **once**."""
        try:
            body = await request.json()
        except ValueError:
            return _error(400, "bad_request", "the body is JSON: {\"app\": name}")
        name = body.get("app") if isinstance(body, dict) else None
        try:
            key, record = await asyncio.to_thread(named_app_keys.create, name)
        except AppKeyRefused as exc:
            return _error(400, "bad_request", str(exc))
        supervisor.events.record("app_key_created", f"a key was made for app {record.app!r} on the shared pool",
                                 numbers={"app": record.app, "key_id": record.key_id})
        return JSONResponse({"app": record.app, "key": record.view(),
                             "connection": _connection("-", key), "shown_once": True}, status_code=201)

    @app.delete("/pool/apps/{name}")
    async def revoke_app(name: str) -> JSONResponse:
        """Every key of this app revoked: the router refuses them from its next read of the table."""
        if not await asyncio.to_thread(named_app_keys.known, name):
            return _error(404, "not_found", f"no app named {name!r}")
        revoked = await asyncio.to_thread(named_app_keys.revoke, name)
        if revoked:
            supervisor.events.record("app_key_revoked", f"app {name!r}'s keys were revoked ({len(revoked)})",
                                     numbers={"app": name, "key_ids": revoked})
        return JSONResponse({"app": name, "revoked": revoked, "voices_removed": await _forget_voices_of(revoked)})

    @app.delete("/pool/apps/{name}/keys/{key_id}")
    async def revoke_app_key(name: str, key_id: str) -> JSONResponse:
        if not any(k.key_id == key_id and k.app == name for k in await asyncio.to_thread(named_app_keys.all)):
            return _error(404, "not_found", f"app {name!r} has no key {key_id!r}")
        revoked = await asyncio.to_thread(named_app_keys.revoke, name, key_id)
        if revoked:
            supervisor.events.record("app_key_revoked", f"a key of app {name!r} was revoked",
                                     numbers={"app": name, "key_ids": revoked})
        return JSONResponse({"app": name, "revoked": revoked, "voices_removed": await _forget_voices_of(revoked)})

    async def _forget_voices_of(key_ids: list[str]) -> int:
        """A revoked key's voices go with it, now (D255): sealed under it, they can never be opened
        again. Any way a key stops reaching anything else is followed by the supervisor's sweep."""
        if not key_ids:
            return 0
        try:
            hashes = await asyncio.to_thread(named_app_keys.hashes_of, key_ids)
            gone = await asyncio.to_thread(supervisor.voices().forget_keys, hashes)
        except Exception:  # noqa: BLE001 - the key is revoked either way; the sweep removes them next
            log.exception("a revoked key's voices could not be removed now; the supervisor's sweep removes them")
            return 0
        if gone:
            supervisor.events.record("voices_removed", f"{len(gone)} voice(s) removed with the key that registered them",
                                     numbers={"voice_ids": gone})
        return len(gone)

    # --- voices apps registered (S24, D253) ---

    @app.get("/pool/voices")
    async def list_voices(include_deleted: bool = False, limit: int = 1000) -> JSONResponse:
        """The newest `limit` voices kept (at most 10 000), by workload, app, size, length and date —
        never a name, a sample or the key that registered it, which only that key opens. With
        `include_deleted`, the rows of voices gone too: who attested what, when, and when and why it
        went. And how many speech requests each app sent a sample with today (UTC, D319): counts
        alone, for nothing of those samples is kept."""
        store = supervisor.voices()
        settings = supervisor.config.pool.voices
        listed = await asyncio.to_thread(store.listed, include_deleted, min(max(limit, 1), 10_000))
        usage = await asyncio.to_thread(store.usage)
        usage["inline_today"] = await asyncio.to_thread(store.inline_today)
        return JSONResponse({
            "voices": listed, "usage": usage,
            "settings": {"enabled": settings.enabled, "shared": settings.shared, "workloads": settings.workloads,
                         "max_per_app": settings.max_per_app, "max_mb_per_app": settings.max_mb_per_app,
                         "max_registrations_per_day": settings.max_registrations_per_day,
                         "max_mb": settings.max_mb, "max_sample_mb": settings.max_sample_mb,
                         "inline_samples": settings.inline_samples,
                         "max_inline_per_day": settings.max_inline_per_day},
        })

    @app.delete("/pool/voices/{voice_id}")
    async def remove_voice(voice_id: str) -> JSONResponse:
        """Remove a voice, whoever registered it: its sample goes; its row — who attested it, when —
        stays, marked removed by the operator."""
        if not await asyncio.to_thread(supervisor.voices().remove, voice_id):
            return _error(404, "not_found", f"no voice {voice_id!r} is kept")
        supervisor.events.record("voice_removed", "the operator removed a voice", numbers={"voice_id": voice_id})
        return JSONResponse({"id": voice_id, "removed": True})

    # --- video jobs and the clips kept for them (S25, D259) ---

    @app.get("/pool/videos")
    async def list_video_jobs() -> JSONResponse:
        """Every video job and what the clip store holds — never a prompt, a picture or a clip: the
        operator sees the jobs and the storage they use, not their content."""
        from ..video_jobs import VideoJobs

        jobs = VideoJobs(supervisor.db)
        rows, stored = await asyncio.to_thread(lambda: (jobs.all(), jobs.stored_bytes()))
        settings = supervisor.config.pool.videos
        return JSONResponse({"jobs": [{**row, "claimed": bool(row["claimed"])} for row in rows],
                             "store": {"bytes": stored, "max_bytes": int(settings.store_max_mb * 1_000_000)},
                             # The limits a job is held to, for the console to say beside the jobs
                             # (D325): how long a clip is kept, how often a job is
                             # tried, what one key may hold, what one router runs at once.
                             "settings": {"keep_s": settings.keep_s, "max_attempts": settings.max_attempts,
                                          "max_jobs_per_key": settings.max_jobs_per_key,
                                          "max_jobs_per_workload": settings.max_jobs_per_workload,
                                          "max_clips_per_workload": settings.max_clips_per_workload,
                                          "max_clips_per_key": settings.max_clips_per_key,
                                          "max_running": settings.max_running, "max_queued_s": settings.max_queued_s,
                                          "max_clip_mb": settings.max_clip_mb}})

    @app.delete("/pool/videos/{job_id}")
    async def remove_video_job(job_id: str) -> JSONResponse:
        """A job removed, with its clip: one running is taken from its runner, which stops its
        engine at its next look."""
        from .. import clip_store
        from ..video_jobs import VideoJobs

        if not await asyncio.to_thread(VideoJobs(supervisor.db).delete, job_id):
            return _error(404, "not_found", f"no video job {job_id!r}")
        await asyncio.to_thread(clip_store.of(supervisor.config, supervisor.db.path).remove, job_id)
        supervisor.events.record("video_job_removed", f"video job {job_id} was removed by the operator",
                                 numbers={"job": job_id})
        return JSONResponse({"id": job_id, "removed": True})

    # --- stats kept (D194, D196) ---

    @app.get("/pool/stats")
    async def stats(request: Request) -> JSONResponse:
        """Series and totals over a range: requests and how they ended, tokens, latency at p50 and
        p95, cost split hosted and rented — per hour or day, per app, model, host, provider, kind,
        option, route or the app's own tag (D370), narrowed by any of the first six. What
        is new in the logs is folded first, so the answer is current."""
        q = request.query_params
        now = time.time()
        try:
            to = float(q["to"]) if q.get("to") else now
            span = _span(q.get("range")) if q.get("range") else None
            start = float(q["from"]) if q.get("from") else to - (span or 86400.0)
        except ValueError as exc:
            return _error(400, "bad_request", f"from, to and range: {exc}")
        if not (start < to):
            return _error(400, "bad_request", "`from` is before `to`")
        bucket = q.get("bucket") or ("hour" if to - start <= 8 * 86400 else "day")
        if bucket not in ("hour", "day"):
            return _error(400, "bad_request", "bucket is hour or day")
        if bucket == "hour" and to - start > 31 * 86400:
            return _error(400, "bad_request", "an hourly view covers at most 31 days; ask for bucket=day")
        if to - start > 800 * 86400:
            return _error(400, "bad_request", "a view covers at most 800 days")
        by = q.get("by") or None
        if by not in (None, "app", "model", "host", "provider", "kind", "priority", "keep_on", "route", "tag"):
            return _error(400, "bad_request", "by is one of app, model, host, provider, kind, priority, keep_on, route, tag")
        filters = {name: q.get(name) for name in ("workload", "app", "model", "host", "provider", "kind")}
        if by in ("priority", "keep_on", "route", "tag") and (filters["host"] or filters["provider"]):
            return _error(400, "bad_request", f"by={by} is counted per request, not per host: drop the host and "
                                              "provider filters")

        def read() -> dict[str, Any]:
            supervisor.stats.roll_up(batches=5)
            answer = supervisor.stats.query(start, to, bucket, by, filters)
            settings = supervisor.config.stats
            answer["retention"] = {"keep_requests_days": settings.keep_requests_days,
                                   "keep_rollups_days": settings.keep_rollups_days}
            return answer

        return JSONResponse(await asyncio.to_thread(read))

    @app.post("/pool/workloads/plan")
    async def workload_plan(request: Request) -> JSONResponse:
        """What creating this workload would do: its sizing, start, kind, budget and caps.
        Nothing is opened, minted or rented."""
        body = await request.json()

        async def run():
            return JSONResponse({"plan": await supervisor.workloads.plan(_workload_request(body))})

        return await _workload_call(run)

    def _assistant_or_404() -> Optional[JSONResponse]:
        if supervisor.config.console.plan_assistant is None:
            return JSONResponse({"error": "not_found", "detail": "the plan chat is off: set console.plan_assistant.model "
                                 "to a chat model this pool serves on its own machines"}, status_code=404)
        return None

    @app.post("/pool/workloads/plan-assistant")
    async def ask_plan_assistant(request: Request) -> JSONResponse:
        """The plan chat (S19, D204): a description, and the plan the builder holds, written for
        a router to answer. It only proposes; nothing here creates or spends."""
        from ..plan_assistant import MAX_DESCRIPTION, AssistantBusy, AssistantRequests

        refused = _assistant_or_404()
        if refused is not None:
            return refused
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return JSONResponse({"error": "bad_request", "detail": "send {\"description\": ..., \"plan\": ...}"},
                                status_code=400)
        description, plan = body.get("description"), body.get("plan")
        if not isinstance(description, str) or not description.strip() or len(description) > MAX_DESCRIPTION:
            return JSONResponse({"error": "bad_request", "detail": f"description is text, up to {MAX_DESCRIPTION} "
                                 "characters"}, status_code=400)
        if plan is not None and not isinstance(plan, dict):
            return JSONResponse({"error": "bad_request", "detail": "plan is the serving plan's JSON object"},
                                status_code=400)
        try:
            request_id = await asyncio.to_thread(AssistantRequests(supervisor.db).create, description, plan or None,
                                                 supervisor.config.console.plan_assistant.timeout_s)
        except AssistantBusy as exc:
            return JSONResponse({"error": "busy", "detail": str(exc), "id": exc.request_id}, status_code=409)
        return JSONResponse({"id": request_id, "model": supervisor.config.console.plan_assistant.model},
                            status_code=202)

    @app.get("/pool/workloads/plan-assistant/{request_id}")
    async def read_plan_assistant(request_id: str) -> JSONResponse:
        """Its state, or its answer — read once: the row is deleted as the answer is given."""
        from ..plan_assistant import AssistantRequests

        requests = AssistantRequests(supervisor.db)
        row = await asyncio.to_thread(requests.get, request_id)
        if row is None:
            return JSONResponse({"error": "not_found", "detail": "no such chat request (answered and read, or "
                                 "cancelled)"}, status_code=404)
        if row["state"] != "answered":
            return JSONResponse({"id": request_id, "state": row["state"]})
        await asyncio.to_thread(requests.delete, request_id)
        return JSONResponse({"id": request_id, "state": "answered", **(row["answer"] or {})})

    @app.delete("/pool/workloads/plan-assistant/{request_id}")
    async def cancel_plan_assistant(request_id: str) -> JSONResponse:
        from ..plan_assistant import AssistantRequests

        gone = await asyncio.to_thread(AssistantRequests(supervisor.db).delete, request_id)
        return JSONResponse({"id": request_id, "cancelled": gone})

    @app.get("/pool/schema/serving-plan")
    async def serving_plan_schema() -> JSONResponse:
        """The serving plan's JSON Schema (§14.6, D203); both packages ship the same file."""
        from ..serving_plan import json_schema

        return JSONResponse(json_schema())

    @app.post("/pool/workloads")
    async def create_workload(request: Request) -> JSONResponse:
        """Create it: one lease bound to it, and its key, **shown once** in this answer. A budget
        that was not typed must be sent back as `confirm_max_spend` after reading the plan."""
        body = await request.json()

        async def run():
            from .workloads import parse_policy

            confirm = body.get("confirm_max_spend")
            workload, key, plan, _ = await supervisor.workloads.create(
                _workload_request(body), confirm_max_spend=float(confirm) if confirm is not None else None,
                policy=parse_policy(body),
            )
            return JSONResponse(
                {"workload": supervisor.workloads.view(workload), "plan": plan,
                 "connection": _connection(workload.name, key)},
                status_code=201,
            )

        return await _workload_call(run)

    @app.get("/pool/workloads")
    async def list_workloads() -> JSONResponse:
        context = supervisor.workloads.now_context()  # read once for every workload's Now line
        return JSONResponse({"workloads": [supervisor.workloads.view(w, context)
                                           for w in supervisor.workloads.store.all()]})

    @app.get("/pool/workloads/{name}")
    async def show_workload(name: str) -> JSONResponse:
        async def run():
            workload = supervisor.workloads.get(name)
            return JSONResponse({"workload": supervisor.workloads.view(workload),
                                 "connection": _connection(name, None)})

        return await _workload_call(run)

    @app.post("/pool/workloads/{name}/extend")
    async def extend_workload(name: str, request: Request) -> JSONResponse:
        """Hours added and/or a new dollar cap. Each raise carries its value typed again (D49):
        `confirm` for the dollar cap, `confirm_hours` for the hours added."""
        body = await request.json()

        async def run():
            hours = body.get("hours")
            spend = body.get("max_spend")
            confirm = body.get("confirm")
            confirm_hours = body.get("confirm_hours")
            workload = supervisor.workloads.extend(
                name, hours=float(hours) if hours is not None else None,
                max_spend=float(spend) if spend is not None else None,
                confirm=confirm is not None and spend is not None and float(confirm) == float(spend),
                confirm_hours=confirm_hours is not None and hours is not None and float(confirm_hours) == float(hours),
            )
            return JSONResponse({"workload": supervisor.workloads.view(workload)})

        return await _workload_call(run)

    @app.post("/pool/workloads/{name}/policy")
    async def workload_policy(name: str, request: Request) -> JSONResponse:
        """Replace a running workload's spending policy (D165): `{"bursts": {"hosted": {...}}}`,
        or `{"bursts": {}}` for none — or its serving plan, whole (S19): `{"serve": {...}}`."""
        body = await request.json()

        async def run():
            from .workloads import parse_policy

            if not isinstance(body, dict) or ("bursts" not in body and "serve" not in body):
                return _error(400, "bad_request", "send serve: a serving plan, or bursts: {\"hosted\": {...}} "
                                                  "({} for none)")
            workload = supervisor.workloads.set_policy(name, parse_policy(body))
            return JSONResponse({"workload": supervisor.workloads.view(workload)})

        return await _workload_call(run)

    @app.post("/pool/workloads/{name}/end")
    async def end_workload(name: str) -> JSONResponse:
        async def run():
            workload = supervisor.workloads.end(name)
            return JSONResponse({"workload": supervisor.workloads.view(workload)})

        return await _workload_call(run)

    @app.post("/pool/workloads/{name}/keys")
    async def rotate_workload_key(name: str) -> JSONResponse:
        """A new key, shown once; the old ones keep working for the rotation grace."""
        async def run():
            key_id, key = supervisor.workloads.rotate_key(name)
            return JSONResponse({"key_id": key_id, "connection": _connection(name, key),
                                 "old_keys_valid_minutes": supervisor.config.workloads.rotation_grace_minutes})

        return await _workload_call(run)

    def _workload_lease(lease_id: str) -> Optional[JSONResponse]:
        """A workload's lease is changed through its workload, which keeps the router's end time
        and the workload's state in step with it (D115)."""
        lease = supervisor.leases.get(lease_id)
        if lease is not None and lease.workload:
            return _error(
                409, "workload_lease",
                f"lease {lease_id} belongs to workload {lease.workload!r}; use /pool/workloads/{lease.workload}/extend or /end",
            )
        return None

    @app.delete("/pool/leases/{lease_id}")
    async def close_lease(lease_id: str) -> JSONResponse:
        refused = _workload_lease(lease_id)
        if refused is not None:
            return refused
        supervisor.leases.close(lease_id, "closed through the control API")
        return JSONResponse({"lease_id": lease_id, "state": "closed"})

    @app.patch("/pool/leases/{lease_id}")
    async def amend_lease(lease_id: str, request: Request) -> JSONResponse:
        """Tighten an open lease, or extend it (D49).

        Tightening needs nothing. Raising a limit — more dollars, more hours, more workers —
        needs `confirm` carrying the new value, the same rule the console applies to loosening
        anywhere else. Extending the hours also pushes out the hold on a host prepared under
        this lease, or the lease would outlive the host it was extended for.
        """
        refused = _workload_lease(lease_id)
        if refused is not None:
            return refused
        body = await request.json()
        before = supervisor.leases.get(lease_id)
        if before is None:
            return _error(404, "unknown_lease", f"no lease {lease_id!r}")

        wanted = {k: body.get(k) for k in ("max_spend", "max_hours", "workers")}
        raised = {
            k: v for k, v in wanted.items()
            if v is not None and v > getattr(before, k)
        }
        if raised and str(body.get("confirm")) not in {str(v) for v in raised.values()}:
            return _error(
                400, "not_confirmed",
                "raising " + ", ".join(sorted(raised)) + " must be confirmed: send `confirm` "
                "with the new value. Tightening needs no confirmation.",
            )
        try:
            lease = supervisor.leases.tighten(lease_id, **wanted, loosen=bool(raised))
        except LeaseRefused as exc:
            return _error(400, "lease_refused", str(exc))

        held = []
        if raised.get("max_hours") and supervisor.fleet is not None:
            # The host was held only as long as the lease was going to last.
            for host in supervisor.fleet.hosts.values():
                if host.lease_id == lease_id and host.prepared and not host.released:
                    host.hold_until = lease.opened_at + lease.max_hours * 3600
                    held.append(host.host_id)
        if raised:
            supervisor.events.record(
                "lease_extended",
                f"{lease_id} extended: "
                + ", ".join(f"{k} {getattr(before, k)} → {v}" for k, v in sorted(raised.items()))
                + (f"; {', '.join(held)} held for the longer lease" if held else ""),
                numbers={**raised, "was": {k: getattr(before, k) for k in raised}},
                lease_id=lease_id,
            )
        return JSONResponse({
            "lease_id": lease.lease_id, "max_spend": lease.max_spend,
            "max_hours": lease.max_hours, "workers": lease.workers,
            "hours_left": round(lease.hours_left(), 3), "hosts_held": held,
        })

    @app.post("/pool/hosts/prepare")
    async def prepare_host(request: Request) -> JSONResponse:
        body = await request.json()
        if supervisor.fleet is None:
            return _error(400, "cannot_rent", "this pool has no rented capacity configured")
        if "bid_ceiling" in body:
            return _error(400, "bad_request", _BID_CEILING_GONE)
        try:
            # Under the pass's lock: a pass running meanwhile would find the new instance in the
            # provider's listing before the fleet knows it, and sweep it as an orphan.
            async with supervisor.pass_lock:
                host = await supervisor.fleet.prepare(
                    max_spend=float(body["max_spend"]),
                    max_hours=float(body.get("max_hours", 1)),
                    max_all_in_hourly=body.get("max_all_in_hourly"),
                    when_ready=body.get("when_ready", "join"),
                    # Optional: exactly this offer, and how to rent it (D55).
                    offer_id=str(body["offer_id"]) if body.get("offer_id") is not None else None,
                    kind=body.get("kind"),
                    connection=str(body["connection"]) if body.get("connection") else None,
                )
        except LeaseRefused as exc:
            return _error(400, "lease_refused", str(exc))
        if host is None:
            # The real reason, not a fixed sentence: a burn cap, a filter, a lost bid and a
            # vanished offer all used to read "no acceptable offer".
            why = supervisor.fleet.last_refusal or "no acceptable offer"
            return _error(503, "nothing_prepared", f"{why}; nothing was spent")
        return JSONResponse(
            {"host_id": host.host_id, "lease_id": host.lease_id, "bid_hourly": host.bid_hourly},
            status_code=201,
        )

    @app.get("/pool/hosts/{host_id}")
    async def host_detail(host_id: str) -> JSONResponse:
        """Everything about one host in one answer: what it is, what stage preparing it has
        reached, what its engine holds right now, and its own slice of the decision log.

        This is what an operator otherwise has to assemble by hand from three places while a
        host sits at "preparing" with nothing to look at.
        """
        configured = supervisor.hosts.get(host_id)
        rented = supervisor.fleet.hosts.get(host_id) if supervisor.fleet else None
        if configured is None and rented is None:
            return _error(404, "unknown_host", f"no host {host_id!r}")

        detail: dict[str, Any] = {"host_id": host_id, "events": supervisor.events.recent(limit=60, host_id=host_id)}
        required: set[str] = set()
        client = None

        if configured is not None:
            required = set(configured.required_tags)
            client = configured.client
            detail.update(
                kind=configured.config.kind, state=configured.state.value, workers=configured.config.workers,
                residency=configured.config.residency, last_error=configured.last_error,
                # What could not be served at its last probe (D277): a ready host serves the rest.
                not_ready=sorted(configured.not_ready),
                transport=configured.config.transport.type, dial_url=configured.dial_url,
                tunnel=supervisor.tunnel_status(host_id),
            )
        else:
            # What *this* host was bought for — its workload's group, its profile, or the rented
            # set — exactly as the supervisor prepares it (service: `fleet.tags_for`). Read from
            # the shared set, a workload's host serving gemma4:26b and e4b was shown as still to
            # download the shared pool's gemma4:31b (found live, 2026-10-06).
            set_aside = supervisor.fleet.set_aside(rented)  # what it serves without, and why (D395)
            required = set(supervisor.fleet.tags_for(rented)) - set(set_aside)
            detail["set_aside"] = set_aside
            client = supervisor._rented_clients.get(host_id)
            detail.update(
                kind="rented-interruptible" if rented.interruptible else "rented-on-demand",
                state=rented.state, workers=rented.workers,
                residency="pinned", hardware=rented.offer.hardware, machine=rented.offer.machine_id,
                instance=rented.instance.instance_id, bid_hourly=rented.bid_hourly,
                interruptible=rented.interruptible,
                connection=rented.connection_name, priced=_priced(rented.offer),
                hours_held=round(rented.hours_held, 3), lease_id=rented.lease_id,
                estimated_spend=round(rented.estimate(), 4), reported_spend=round(rented.reported_spend, 4),
                stage=rented.stage, progress=rented.progress, prepared=rented.prepared,
                # What the machine says about itself, where the pool put an agent on it (D63).
                agent={
                    "installed": rented.agent is not None,
                    "beats": rented.agent_beats,
                    "detail": rented.agent_detail,
                    "facts": rented.agent_facts,
                    "models": rented.agent_models,
                    # Whether it was given the hub's read-only token, and why (D395); never the token.
                    "hub_token": rented.hub_token,
                },
                tunnel=(
                    {"up": t.up, "local_port": t.local_port, "restarts": t.restarts, "last_error": t.last_error}
                    if (t := supervisor.fleet.tunnels.get(host_id)) else None
                ),
            )
            try:  # what the provider itself says — "Pulling from ollama/ollama", and the like
                status = await supervisor.fleet.provider_for(rented).status(rented.instance)
                detail["provider"] = {"state": str(status.state), "detail": status.detail}
            except Exception as exc:  # noqa: BLE001 - a detail view never fails over a detail
                detail["provider"] = {"state": "unknown", "detail": str(exc)}

        # Its cards' heat and clock, and whether one has slowed itself down (D396); None where its
        # agent says nothing of them.
        detail["cards"] = supervisor.cards.view(host_id)
        detail["required_tags"] = sorted(required)
        # This machine's own engine, not the pool's default (D93): asked with the wrong
        # adapter, a vLLM host read as "not answering: 405 /api/ps" while it was.
        engine = supervisor.engine_for(rented) if rented is not None else supervisor.engine_for(configured)
        loads_by_restart = bool(getattr(engine, "loads_by_restart", False))
        # What the machine's agent says it holds: a rented host's from its preparation, a configured
        # one's from its last answer — a configured host's was never read here, so a model its agent
        # was fetching showed as "not here yet" beside a download bar on the Hosts screen.
        agent_models = (rented.agent_models if rented is not None else _agent_report(configured))
        resident: frozenset[str] = frozenset()
        available: frozenset[str] = frozenset()
        installing = _engine_installing(rented, engine)
        if installing is not None:
            detail["engine"] = installing
        elif client is not None:
            try:
                resident = await engine.models_resident(client)
                available = await engine.models_available(client)
                if getattr(engine, "residency_from_agent", False):
                    # Its server cannot say what it holds (a trained model's engine): what the
                    # supervisor's own probe found it holding is — its agent's word, or, for a rented
                    # container host, its one image serving (D183, D331). Read from the engine alone,
                    # a ready container host showed its build still to download and not loaded.
                    # A rented host's record keeps what it last held while its server is down, so it
                    # is read only while the host is ready; a configured host's is cleared then.
                    if rented is None or rented.state == "ready":
                        held = rented or configured
                        resident = resident | frozenset(held.resident)
                        available = available | frozenset(getattr(held, "available", None) or ())
                # What the agent holds on disk counts too. An engine launched with its models
                # (vLLM) can only name what it is serving, so while its processes are still
                # loading it says nothing is here — and the operator watching three fetched
                # models read "still to download" beside a 16 GB file that had landed.
                on_disk = available | resident | _held_on_disk(agent_models)
                detail["engine"] = {
                    "answers": True,
                    "loaded": sorted(resident),
                    "on_disk": sorted(on_disk),
                    "missing_from_disk": sorted(required - on_disk),
                    "not_loaded": sorted(required - resident),
                }
            except Exception as exc:  # noqa: BLE001 - say it is not answering, do not 500
                detail["engine"] = _silent_engine(
                    str(exc) or type(exc).__name__, rented, loads_by_restart=loads_by_restart
                )
        else:
            detail["engine"] = {"answers": False, "detail": "the pool has no connection to this host yet"}

        # One state per model, from everything the pool knows (D105): its own downloads, the
        # agent's report, the engine's list. The engine alone cannot say it — for one launched
        # with its models it knows nothing until it is up.
        detail["models"] = _model_states(
            required,
            progress=detail.get("progress") or {},
            agent_models=agent_models,
            resident=resident,
            available=available,
            loads_by_restart=loads_by_restart,
            restart_asked=rented is not None and rented.restart_asked_at is not None,
            on_demand=(frozenset(tag for tag in required if configured.residency_of(tag) == "on_demand")
                       if configured is not None else False),
        )
        detail["models"] += [{"tag": tag, "state": "set aside", "detail": why}
                             for tag, why in sorted((detail.get("set_aside") or {}).items())]
        detail["stage_detail"] = _stage_of(detail)
        return JSONResponse(detail)

    @app.post("/pool/hosts/{host_id}/engine/restart")
    async def restart_host_engine(host_id: str, request: Request) -> JSONResponse:
        """Restart a host's engine through its agent, optionally after writing the settings the
        pool needs it to run with (D41). An operator's explicit act — a restart drops whatever the
        engine is doing — with the host id typed again. The pool's own pass restarts an engine
        only to start one its owner installed that serves none of its set yet (D160).

        Answered at once (202): the restart runs in the background, as one through an agent that
        runs vLLM can take many minutes, and its outcome is an event (`agent_engine_restarted`,
        `agent_engine_restart_failed`). One at a time per host, the operator's or the pool's."""
        host = supervisor.hosts.get(host_id)
        if host is None or host.config.agent is None:
            return _error(404, "no_agent", f"no configured host {host_id!r} with an agent")
        try:
            body = await request.json()
        except ValueError:
            return _error(400, "bad_request", "the body must be JSON")
        if not isinstance(body, dict):
            return _error(400, "bad_request", "the body must be a JSON object")
        if body.get("confirm") != host_id:
            return _error(400, "not_confirmed", "type the host id again as `confirm`: requests in flight on that host will fail over or fail")
        if host.restart_task is not None and not host.restart_task.done():
            return _error(409, "restart_in_progress",
                          f"{host_id}'s engine is already being restarted; its outcome will be in the events")
        # What the agent last said it allows is answered at once; the agent still has the last word.
        view = host.agent
        if view is None or not view.reachable:
            return _error(502, "agent_unreachable", (view.detail if view else None) or f"{host_id}'s agent has not answered yet")
        allows = (view.facts or {}).get("allows")
        allows = allows if isinstance(allows, dict) else {}
        if not allows.get("restart"):
            return _error(409, "owner_has_not_enabled_restart",
                          f"{host_id}'s owner has set no restart_command in its agent's settings; the pool cannot supply one")
        if body.get("apply_settings") and not allows.get("engine_settings"):
            return _error(409, "owner_has_not_enabled_settings",
                          f"{host_id}'s owner has set no engine_env_file in its agent's settings; restart without the settings")
        settings = (
            agents.wanted_engine_settings(host.config.workers, len(host.required_tags))
            if body.get("apply_settings") else None
        )
        supervisor.restart_for_operator(host, settings)
        wait_s = agents.restart_read_s(host.install)
        return JSONResponse(status_code=202, content={
            "restarting": host_id,
            "settings": settings,
            "detail": f"the engine on {host_id} is restarting through its agent"
                      + (" with the pool's settings" if settings else "")
                      + f"; its outcome will be in the events, within {wait_s:g}s",
        })

    @app.post("/pool/hosts/{host_id}/engine/{what}")
    async def switch_host_engine(host_id: str, what: str, request: Request) -> JSONResponse:
        """Upgrade now, or roll back, an engine the host's agent installed (D153). Either goes
        through the same drain and check as an upgrade at a quiet moment, on the next pass."""
        if what not in ("upgrade", "rollback"):
            return _error(404, "not_found", "engine actions are upgrade and rollback")
        host = supervisor.hosts.get(host_id)
        if host is None or host.config.agent is None:
            return _error(404, "no_agent", f"no configured host {host_id!r} with an agent")
        install = host.install or {}
        if not install.get("allowed"):
            return _error(409, "installs_not_allowed",
                          f"{host_id}'s agent does not install its engine: its owner sets install_engines there")
        try:
            body = await request.json()
        except ValueError:
            return _error(400, "bad_request", "the body must be JSON")
        if not isinstance(body, dict) or body.get("confirm") != host_id:
            return _error(400, "not_confirmed", "type the host id again as `confirm`: the host stops taking requests while it switches")
        if host_id in supervisor.upgrades.active or host_id in supervisor.upgrades.asked:
            return _error(409, "upgrade_in_progress",
                          f"{host_id} already has an engine switch under way or asked for; wait for it to end")
        if what == "rollback" and host.config.engine_version != "latest":
            return _error(409, "version_pinned",
                          f"{host_id} is held to {host.config.engine_version} by its engine_version; change that to go back")
        if what == "rollback" and not install.get("previous"):
            return _error(409, "nothing_to_roll_back_to", f"{host_id} keeps no previous version")
        if what == "upgrade" and (not install.get("staged") or install.get("staged") == install.get("running")):
            return _error(409, "nothing_staged", f"{host_id} has no newer version staged yet")
        supervisor.upgrades.ask(host_id, what)
        supervisor.events.record(
            f"engine_{what}_asked", f"host {host_id}: an operator asked to "
            + (f"upgrade to {install.get('staged')}" if what == "upgrade" else f"roll back to {install.get('previous')}"),
            host_id=host_id,
        )
        return JSONResponse({"asked": what, "install": install})

    @app.post("/pool/hosts/{host_id}/models/delete")
    async def delete_host_model(host_id: str, request: Request) -> JSONResponse:
        """Delete one model from a host's disk, through its agent (D40). An operator's explicit
        act and nothing else: the supervisor's own pass never calls this. Three refusals stand
        between the button and the disk — this one, and two the agent makes for itself."""
        host = supervisor.hosts.get(host_id)
        if host is None or host.config.agent is None:
            return _error(404, "no_agent", f"no configured host {host_id!r} with an agent")
        try:
            body = await request.json()
        except ValueError:
            return _error(400, "bad_request", "the body must be JSON")
        tag, confirm = body.get("tag"), body.get("confirm")
        if not isinstance(tag, str) or not tag:
            return _error(400, "bad_request", "name the tag to delete")
        if confirm != tag:
            return _error(400, "not_confirmed", "type the tag again as `confirm`: deleting a model cannot be undone")
        named = {variant.tag for group in host.variants.values() for variant in group}
        if tag in named:
            return _error(
                409, "model_required",
                f"{tag} is a build this pool's catalog names for {host_id}; take it out of the model set first",
            )
        status_code, answer = await agents.delete_model(host.agent_endpoint, tag, transport=supervisor._agent_transport)
        if status_code == 200:
            supervisor.events.record(
                "agent_model_deleted", f"host {host_id}: {tag} deleted from disk on the operator's instruction", host_id=host_id,
            )
            return JSONResponse({"host_id": host_id, "deleted": tag})
        return JSONResponse(status_code=status_code, content=answer)

    @app.get("/pool/machines")
    async def machines() -> JSONResponse:
        """What each machine has done for this pool (D69) — a view over the logs, not a store."""
        fleet = supervisor.fleet
        if fleet is None:
            return _error(400, "cannot_rent", "this pool has no rented capacity configured")
        records = fleet.machine_history(refresh_after_s=0)
        return JSONResponse(
            {
                "machines": [
                    record.as_dict()
                    for record in sorted(
                        records.values(), key=lambda r: (-r.rentals, r.machine_id)
                    )
                ],
                "policy": fleet.rented.history.model_dump(),
            }
        )

    @app.post("/pool/hosts/{host_id}/resize")
    async def resize_host(host_id: str, request: Request) -> JSONResponse:
        """How many requests this host takes at once, changed while it runs (D56).

        Lowering is immediate and graceful. Raising relaunches the engine through the host's
        own agent, so it costs that host about a minute and cuts off its requests in flight: an
        operator's explicit act, with the host id typed again (D41).
        """
        fleet = supervisor.fleet
        if fleet is None or host_id not in fleet.hosts:
            return _error(404, "unknown_host", f"no rented host {host_id!r}")
        try:
            body = await request.json()
        except ValueError:
            return _error(400, "bad_request", "the body must be JSON")
        workers = body.get("workers")
        if not isinstance(workers, int) or isinstance(workers, bool):
            return _error(400, "bad_request", "`workers` must be a whole number")
        host = fleet.hosts[host_id]
        if workers > host.workers and body.get("confirm") != host_id:
            return _error(
                400,
                "not_confirmed",
                "raising the count relaunches this host's engine: requests in flight on it will "
                "fail over or fail. Type the host id again as `confirm`.",
            )
        done, why = await fleet.resize(host, workers)
        if not done:
            return _error(400, "cannot_resize", why)
        supervisor._publish_rented()
        return JSONResponse({"host_id": host_id, "workers": host.workers, "detail": why})

    @app.post("/pool/hosts/{host_id}/funds-restored")
    async def funds_restored(host_id: str) -> JSONResponse:
        """The operator says a hosted API's money is back (D164): the router, which took it out of
        routing when its provider said otherwise, routes to it again at its next look at the table."""
        host = supervisor.hosts.get(host_id)
        if host is None or host.config.kind != "hosted":
            return _error(404, "unknown_host", f"no hosted API {host_id!r}")
        counter = supervisor.counters.all().get(host_id)
        said = counter.out_of_funds if counter else None
        if not supervisor.table.reset_funds(host_id):
            return _error(409, "not_published", f"{host_id} is not in the host table yet; the supervisor publishes it first")
        # A balance at $0 would take it out again at once: a typed one is cleared, a provider's
        # asked again (D188).
        balance = supervisor.balances.funds_restored(host_id)
        supervisor.events.record(
            "hosted_funds_restored",
            f"{host_id}: the operator says its money is back; the router routes to it again"
            + (f" (its provider had said: {said})" if said else " (the router had not seen it out of money)")
            + (f"; {balance}" if balance else ""),
            host_id=host_id,
        )
        return JSONResponse({"host_id": host_id, "was_out_of_funds": said is not None, "provider_said": said,
                             "balance": balance})

    @app.get("/pool/spending")
    async def spending(request: Request) -> JSONResponse:
        """What hosted APIs and rented bursts have cost, today and this month (UTC): per workload
        and provider, against each budget (D165, D166) — or, `by=tag`, per workload, named app and
        the tag its app sent (D370)."""
        by = request.query_params.get("by") or "provider"
        if by not in ("provider", "tag"):
            return _error(400, "bad_request", "by is provider or tag")
        return JSONResponse(await asyncio.to_thread(spending_payload, by))

    def spending_payload(group: str = "provider") -> dict[str, Any]:
        from ..router.budgets import period_starts

        day, month = period_starts()
        # By tag, a tag is its app's own: two apps' `tenant=42` are two customers, never one row.
        columns = "workload, app, tag" if group == "tag" else "workload, host_id"
        rows = supervisor.db.query(
            f"SELECT {columns}, SUM(CASE WHEN ts >= ? THEN cost_usd ELSE 0 END) AS today, "
            "SUM(cost_usd) AS this_month, SUM(CASE WHEN ts >= ? THEN 1 ELSE 0 END) AS answers_today, "
            "COUNT(*) AS answers_this_month FROM request_log "
            f"WHERE ts >= ? AND cost_usd IS NOT NULL AND cost_usd > 0 GROUP BY {columns} "
            "ORDER BY this_month DESC",
            (day, day, month),
        )

        def named(r: Any) -> dict[str, Any]:
            if group == "tag":
                return {"workload": r["workload"], "app": r["app"], "tag": r["tag"]}
            return {"workload": r["workload"], "provider": r["host_id"]}

        by = [{**named(r), "today": round(r["today"] or 0.0, 6),
               "this_month": round(r["this_month"] or 0.0, 6), "answers_today": int(r["answers_today"] or 0),
               "answers_this_month": int(r["answers_this_month"] or 0)} for r in rows]
        spent: dict[Optional[str], list[float]] = {}
        for row in by:
            totals = spent.setdefault(row["workload"], [0.0, 0.0])
            totals[0] += row["today"]
            totals[1] += row["this_month"]

        def budget(name: Optional[str], raw: Any) -> dict[str, Any]:
            today, this_month = spent.get(name, [0.0, 0.0])
            return {"workload": name, "per_request": raw.get("per_request"), "per_day": raw.get("per_day"),
                    "per_month": raw.get("per_month"), "today": round(today, 6), "this_month": round(this_month, 6),
                    "alert_at": raw.get("alert_at") or Budget.ALERT_AT}

        budgets = []
        shared = supervisor.config.pool.bursts.hosted
        if shared is not None:
            budgets.append(budget(None, shared.budget.model_dump()))
        bursts = []
        for workload in supervisor.workloads.store.active():
            if workload.state not in ("preparing", "serving"):
                continue
            hosted, rented = workload.policy.get("hosted"), workload.policy.get("rented")
            if hosted:
                budgets.append(budget(workload.name, hosted["budget"]))
            if rented and supervisor.fleet is not None:
                cost = supervisor.fleet.burst_spent(workload.lease_id)
                bursts.append({
                    "workload": workload.name, "per_day": rented["budget"].get("per_day"),
                    "per_month": rented["budget"].get("per_month"), "max_hosts": rented["max_hosts"],
                    "today": round(cost["today"], 6), "this_month": round(cost["this_month"], 6),
                    "hosts": len([h for h in supervisor.fleet.hosts_of(workload.name) if h.burst]),
                })
        counters = supervisor.counters.all()
        providers = []
        for h in supervisor.hosts.values():
            if h.config.kind != "hosted":
                continue
            counter = counters.get(h.host_id)
            providers.append({"host_id": h.host_id, "state": h.state.value,
                              "out_of_funds": counter.out_of_funds if counter else None,
                              "out_of_funds_at": counter.out_of_funds_at if counter else None,
                              "balance": supervisor.balances.view_of(f"hosted:{h.host_id}")})
        return {
            "day_starts": day, "month_starts": month,
            "hosted": {"today": round(sum(r["today"] for r in by), 6),
                       "this_month": round(sum(r["this_month"] for r in by), 6), "grouped_by": group, "by": by,
                       "budgets": budgets},
            "rented_bursts": bursts,
            "providers": providers,
        }

    @app.post("/pool/hosts/{host_id}/{action}")
    async def host_action(host_id: str, action: str) -> JSONResponse:
        fleet = supervisor.fleet
        if fleet is None or host_id not in fleet.hosts:
            return _error(404, "unknown_host", f"no rented host {host_id!r}")
        host = fleet.hosts[host_id]
        if action == "park":
            await fleet.park(host, "operator asked")
        elif action in ("release", "drain"):
            await fleet.destroy(host, "operator asked")
        else:
            return _error(400, "unknown_action", f"{action!r} is not park, drain or release")
        # What was done: a host not worth keeping parked is released instead (D139, D396).
        done = "release" if action == "park" and host.released else action
        return JSONResponse({"host_id": host_id, "action": done})

    @app.post("/pool/down")
    async def down() -> JSONResponse:
        """The panic button: destroy everything rented, now, verified."""
        fleet = supervisor.fleet
        if fleet is None:
            for lease in supervisor.leases.open_leases():
                supervisor.leases.close(lease.lease_id, "gpm down --all")
            return JSONResponse({"released": []})
        return JSONResponse({"released": await fleet.down_all()})

    return app
