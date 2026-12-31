"""Configuration: versions on disk, and what a change would cause *now*.

docs/spec/console-and-control-api.md §1. One source of truth — the file. Nothing is applied
blind: validate → **plan** → apply. Changing configuration never spends money, and loosening a
limit is harder than tightening one.

`plan_changes` is a pure function of (running config, candidate config, what is rented right
now), so what the console shows before Apply is computed, never guessed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import yaml

from . import countries
from .config import (
    AUTO_ENGINE,
    AUTO_ENGINES,
    COUNTRY_LIMITS,
    BestModels,
    ConfigError,
    OfferPolicy,
    PoolConfig,
    RentedConfig,
    best_as_written,
    load_config,
)

#: Applied versions kept beside the file (spec §1: the last 50, with a diff and rollback).
HISTORY_LIMIT = 50


@dataclasses.dataclass(frozen=True)
class Change:
    kind: str
    detail: str
    #: The value an operator must type again to confirm. Set only for loosening.
    requires_retype: Optional[str] = None
    #: True when the change cannot take effect without restarting a process — `restarts` says which.
    needs_restart: bool = False
    restarts: str = "router"
    #: Set when the change is not allowed at all, with the reason: nothing is applied.
    refused: Optional[str] = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "detail": self.detail,
            "requires_retype": self.requires_retype is not None,
            "value": self.requires_retype,
            "needs_restart": self.needs_restart,
            "restarts": self.restarts,
            "refused": self.refused,
        }


@dataclasses.dataclass(frozen=True)
class MachineNow:
    """What a host's agent last said about the machine, while the change is considered."""

    #: The platform found; None when the agent is silent or could not tell.
    capabilities: Optional[frozenset[str]]
    on_disk: frozenset[str]
    free_disk_bytes: Optional[int]
    #: The engine the agent chose from the machine (`engine.choice`, D161), as the pool holds it;
    #: None where it has not said.
    chosen_engine: Optional[str] = None
    #: What the machine's GPU may use and the owner's reserve, where its agent says them
    #: (`engine.memory`, D215 (5)): a build over the one less the other can never load there (D220).
    memory_budget_bytes: Optional[int] = None
    memory_reserve_bytes: Optional[int] = None
    #: Where the machine stands against the set the pool last sent its agent — the agent's answer
    #: to *set models*: each model's size on disk and whether the agent fetched it itself, and
    #: whether it deletes such a model once the set no longer names it (D289). None where unknown.
    models: Optional[Mapping[str, Any]] = None
    #: Whether the machine's owner lets its agent delete models at all (`allows.delete`).
    allows_delete: Optional[bool] = None
    #: Whether its set is held back while its agent cannot read its cards (D289): sent no set, its
    #: agent deletes nothing.
    held_for_cards: bool = False
    #: Where a `pytorch` figure for this machine was measured, from its agent's facts
    #: (`directory.machine_platform`, D299); None where they do not say: no measured figure is read then.
    platform: Optional[str] = None


#: What a build needs loaded, in bytes, by (engine, tag, commit, catalog size in GB, the machine's
#: platform) — or None where nothing says. The supervisor passes the pool's own figure
#: (`directory.build_memory_bytes`, a `pytorch` build's as measured on that platform, D299); the
#: default is D207's estimate from the catalog's size alone.
MemoryFigure = Callable[[str, str, Optional[str], Optional[float], Optional[str]], Optional[int]]


def _estimated_memory(engine: str, tag: str, revision: Optional[str], size_gb: Optional[float],
                      platform: Optional[str] = None) -> Optional[int]:
    from .sizing import memory_estimate_bytes

    return memory_estimate_bytes(size_gb * 1e9) if size_gb else None


@dataclasses.dataclass(frozen=True)
class RentedNow:
    """What the pool is holding while the change is considered."""

    host_id: str
    bid_hourly: float
    #: The storage it is billed beside its bid, so its all-in can be set against a ceiling.
    storage_hourly: float = 0.0
    #: The provider it is held at (D129, D133): a change that drops that provider is refused.
    provider: str = ""
    #: The model profile whose offer policy it is held to (D393), its workload's or its own.
    profile: Optional[str] = None


def containers_turned_on(current: PoolConfig, candidate: PoolConfig) -> Optional[Change]:
    """Turning containers on lets a catalogued image run its own code on every machine whose
    owner has not refused (D180): confirmed by typing the pool's name again, whichever way the
    file is written."""
    if current.containers.enabled or not candidate.containers.enabled:
        return None
    return Change(
        "containers_enabled",
        "containers are turned on: a container build's image runs its own code on every machine that "
        "holds it whose owner has not set `run_containers: never` (D180)",
        requires_retype=candidate.pool.name,
    )


def _engine_setup_changes(current: PoolConfig, candidate: PoolConfig) -> list[Change]:
    """How each engine's own setup under `rented.engine_setup` changes (D211): one line per engine,
    saying what is added, changed or removed — image or images, start, options, port. An engine
    that becomes `rented.engine`, or stops being it, is said as its setup moving."""
    old = current.rented.engine_setup if current.rented else {}
    new = candidate.rented.engine_setup if candidate.rented else {}
    changes: list[Change] = []
    for engine in sorted(old.keys() | new.keys()):
        before, after = old.get(engine), new.get(engine)
        if before == after:
            continue
        if after is None:
            moved = engine == candidate.rented_engine()
            changes.append(Change("engine_setup", (
                f"{engine}'s setup moves to rented.engine's own fields, as {engine} becomes rented.engine" if moved
                else f"{engine}'s own setup is removed: its rented machines start from its newest release and its own start")))
            continue
        if before is None:
            moved = engine == current.rented_engine()
            said = _setup_words(after)
            changes.append(Change("engine_setup", (
                f"{engine} is no longer rented.engine; its setup is kept under rented.engine_setup.{engine}" if moved
                else f"{engine}'s rented machines get a setup of their own: {said}")))
            continue
        parts = []
        for field, label in (("image", "image"), ("images", "images"), ("engine_start", "start command"),
                             ("engine_options", "options"), ("engine_port", "port")):
            a, b = getattr(before, field), getattr(after, field)
            if a == b:
                continue
            if field == "images" and [i.image for i in a] == [i.image for i in b]:
                # The same images, one of them described otherwise: say which, and what.
                parts.extend(_image_changes(a, b))
                continue
            if field == "images":
                a, b = [i.image for i in a], [i.image for i in b]
            if b in (None, []):
                parts.append(f"its {label} is removed")
            elif a in (None, []):
                parts.append(f"its {label} becomes {_said(b)}")
            else:
                parts.append(f"its {label} changes from {_said(a)} to {_said(b)}")
        changes.append(Change("engine_setup", f"{engine}'s rented machines: {'; '.join(parts)}; it applies to hosts rented from now on"))
    return changes


def _image_changes(before: Sequence[Any], after: Sequence[Any]) -> list[str]:
    """What changed about each image named on both sides: its least driver, note, capabilities."""
    said = []
    for old, new in zip(before, after, strict=True):
        for field, label in (("min_driver", "least driver"), ("note", "note"), ("capabilities", "capabilities")):
            a, b = getattr(old, field), getattr(new, field)
            if a != b:
                said.append(f"image {new.image}'s {label} changes from {_said(a) if a not in (None, []) else 'none'} "
                            f"to {_said(b) if b not in (None, []) else 'none'}")
    return said


def _said(value: Any) -> str:
    return ", ".join(str(v) for v in value) if isinstance(value, list) else str(value)


def _setup_words(setup: Any) -> str:
    said = []
    if setup.images:
        said.append(f"images {', '.join(i.image for i in setup.images)}")
    elif setup.image:
        said.append(f"image {setup.image}")
    if setup.engine_start:
        said.append("its own start command")
    if setup.engine_options:
        said.append(f"options {', '.join(setup.engine_options)}")
    if setup.engine_port:
        said.append(f"port {setup.engine_port}")
    return ", ".join(said) or "its defaults"


def _left_out(old: Any, new: Any) -> str:
    """What a host out of service leaves on its machine when the pool stops sending its agent a set
    (D306): told out of service, the agent keeps its models unloaded and its engine stopped until a
    set comes without the word — which then never comes."""
    if not old.disabled or old.agent is None or not old.agent.manage_models:
        return ""
    if new is not None and new.agent is not None and new.agent.manage_models:
        return ""
    return ("; out of service, its agent keeps its models unloaded and its engine stopped until it is sent its set "
            "again, which it no longer will be — return the host to service first if they are wanted back there")


def plan_changes(
    current: PoolConfig,
    candidate: PoolConfig,
    rented: Sequence[RentedNow] = (),
    machines: Optional[Mapping[str, MachineNow]] = None,
    connection_types: Optional[Mapping[str, str]] = None,
    memory_figure: Optional[MemoryFigure] = None,
) -> list[Change]:
    changes: list[Change] = []
    # Everything the pool holds stops a provider's removal; only hosts count as hosts and burn.
    held = list(rented)
    rented = [r for r in held if not r.host_id.startswith("volume:")]
    changes.extend(_machine_changes(candidate, machines or {}, memory_figure or _estimated_memory))
    turned_on = containers_turned_on(current, candidate)
    if turned_on is not None:
        changes.append(turned_on)

    # --- hosts ---
    before = {host.id: host for host in current.hosts}
    after = {host.id: host for host in candidate.hosts}
    for host_id in sorted(after.keys() - before.keys()):
        joins = "on disk" if after[host_id].residency == "on_demand" else "resident"
        changes.append(Change("host_added", f"host {host_id!r} is added; it will be probed and joins once the whole model set is {joins}"))
    for host_id in sorted(before.keys() - after.keys()):
        changes.append(Change("host_removed", f"host {host_id!r} is removed; it will be drained and stop receiving requests"
                              + _left_out(before[host_id], None)))
    for host_id in sorted(after.keys() & before.keys()):
        old, new = before[host_id], after[host_id]
        if old.transport != new.transport:
            changes.append(Change("host_transport", f"host {host_id!r} changes transport or address; it will be drained, reconnected and re-tested"))
        if old.workers != new.workers:
            if new.workers > old.workers:
                changes.append(Change("workers_raised", f"host {host_id!r} goes from {old.workers} to {new.workers} workers; the new ones start idle at once"))
            else:
                changes.append(Change("workers_lowered", f"host {host_id!r} goes from {old.workers} to {new.workers} workers; the surplus drain after their current request"))
        if old.disabled != new.disabled:
            detail = f"host {host_id!r} is {'disabled' if new.disabled else 'enabled'}"
            stranded = [m for m in candidate.models_without_a_host_in_service()
                        if m not in current.models_without_a_host_in_service()]
            if stranded:
                detail += (f"; no host in service holds {', '.join(stranded)} then, so requests for "
                           f"{'it' if len(stranded) == 1 else 'them'} are refused until it returns")
            if new.agent is not None and new.agent.manage_models:
                # Its memory, given back and taken again (D306).
                detail += ("; once no request is on it, its agent unloads its models — each stays on disk"
                           if new.disabled else "; its agent loads its pinned models again")
            changes.append(Change("host_disabled", detail))
        if old.agent != new.agent:
            if new.agent is None:
                detail = f"host {host_id!r} loses its agent: the pool goes back to verifying this host only, and stops learning what the machine is"
            elif old.agent is None:
                detail = (f"host {host_id!r} gains an agent at {_where(new.agent)}: the pool will read what the machine is from it"
                          + (", pull the models its set needs there, and hold them as its residency says"
                             if new.agent.manage_models else "; it reports only, because manage_models is off"))
            else:
                detail = f"host {host_id!r}'s agent moves to {_where(new.agent)}; traffic to its engine is not interrupted"
            changes.append(Change("host_agent", detail + _left_out(old, new)))
        if old.residency != new.residency:
            if new.residency == "on_demand":
                detail = (f"host {host_id!r} becomes on-demand: each of its models is routable once it is on disk, "
                          "the engine loads a model on first use, and an evicted model is no longer taken out of routing")
            else:
                detail = (f"host {host_id!r} becomes pinned: each of its models is routable only while it is loaded "
                          "(or, where its engine loads on first use, while its agent loads it, D283), and one that "
                          "is not leaves routing at the next probe; the host leaves with it only where it can serve "
                          "no other")
            changes.append(Change("host_residency", detail))
        for name in sorted(set(candidate.models_held_by(new)) & set(current.models_held_by(old))):
            was, now = old.residency_of(name), new.residency_of(name)
            # A model following its host's residency is said by `host_residency` above.
            if was != now and (name in old.model_residency or name in new.model_residency):
                changes.append(Change("model_residency", (
                    f"host {host_id!r} holds {name!r} on demand: it is routable for it once it is on disk, its "
                    "engine loads it on first use and may unload it, and the pool may unload it for room (D272, D273)"
                    if now == "on_demand" else
                    f"host {host_id!r} holds {name!r} pinned: loaded and kept loaded, never unloaded for room, "
                    "and routable for it only while it is loaded — or, where its engine loads on first use, "
                    "while its agent loads it (D272, D283)")))
        for name in sorted(set(old.model_max_run_s) | set(new.model_max_run_s)):
            was, now = old.run_limit_of(name), new.run_limit_of(name)
            if was == now or name not in (new.models or ()):
                continue  # one leaving the host goes with it, said by `host_models` below
            if now is None:
                detail = (f"host {host_id!r} no longer sets how long one run of {name!r} may take there: its own "
                          "limit holds, else the wait for its whole answer is learned again (D321)")
            elif now == "unlimited":
                detail = (f"one run of {name!r} on host {host_id!r} may take as long as it takes, whatever its own "
                          "limit; the wait for its whole answer there is learned (D321)")
            else:
                detail = (f"one run of {name!r} on host {host_id!r} may take {now:g} s, over its own limit: the "
                          "router waits that long for its whole answer there and ends any run of it there at it (D321)")
            changes.append(Change("model_max_run_s", detail))
        if old.models != new.models:
            changes.append(Change("host_models", _host_models_words(host_id, current.models_held_by(old),
                                                                    candidate.models_held_by(new), new,
                                                                    _takes_models_by_restart(candidate, new))))
        if not old.transport.allow_insecure and new.transport.allow_insecure:
            changes.append(Change(
                "allow_insecure",
                f"host {host_id!r} switches on allow_insecure: its bearer key will travel in clear text",
                requires_retype=host_id,
            ))

    # --- the model set and the catalog ---
    if current.pool.model_set != candidate.pool.model_set:
        changes.append(Change(
            "model_set",
            f"the model set changes from {current.pool.model_set} to {candidate.pool.model_set}; "
            "each host is asked for its new models, and serves those it already can while the rest are "
            "fetched — a model is routed to a machine only once it can be served there; a machine that can "
            "serve none of its models leaves routing until one is ready, and a rented one, or one whose engine "
            "takes a new model only by restarting, until all are",
        ))
    if current.catalog != candidate.catalog:
        changes.append(Change("catalog", "the catalog changes; affected (host, model) pairs are re-prepared and resolution changes on the next request"))

    # --- the request path ---
    if current.pool.queue_timeout_s != candidate.pool.queue_timeout_s:
        changes.append(Change("queue_timeout", f"the queue timeout changes from {current.pool.queue_timeout_s}s to {candidate.pool.queue_timeout_s}s; it applies to the next request"))
    if current.listen != candidate.listen:
        changes.append(Change(
            "listen",
            "the router's listen address or TLS changes; this needs a restart of the router process. Rented hosts are unaffected",
            needs_restart=True,
        ))

    # --- provider connections (D129, D133) ---
    were = current.rented.providers if current.rented else {}
    become = candidate.rented.providers if candidate.rented else {}
    if were != become:
        kept = {conn.type for conn in become.values()}
        stranded = sorted({r.provider for r in held if r.provider and r.provider not in kept})
        held_there = [r.host_id for r in held if r.provider in stranded]
        turned_on = sorted(name for name, conn in become.items()
                           if conn.enabled and not (name in were and were[name].enabled))
        said = []
        if turned_on:
            said.append(f"{', '.join(turned_on)} will be searched and rented from")
        turned_off = sorted(name for name, conn in were.items() if conn.enabled and not (name in become and become[name].enabled))
        if turned_off:
            said.append(f"{', '.join(turned_off)} will not be rented from again (its hosts stay until released)")
        # Keeping models between hosts (D139): for hosts not yet created, at once.
        keeps = sorted(name for name, conn in become.items() if conn.keep_models and not (name in were and were[name].keep_models))
        if keeps:
            said.append(f"{', '.join(keeps)} will keep models between hosts: each workload renting there gets a model "
                        "volume in its first host's data center, billed to its lease, and deleted when it ends")
        stops = sorted(name for name, conn in were.items() if conn.keep_models and name in become and not become[name].keep_models)
        if stops:
            said.append(f"{', '.join(stops)} will stop keeping models: no new model volume, and each one there is "
                        "deleted once no host has it")
        # A provider's own cap margins (D318), as they will be held: the pool's where it sets none.
        spend = candidate.rented.spend if candidate.rented else None
        for name, conn in sorted(become.items()):
            was = were.get(name)
            own = (conn.cap_safety_margin, conn.margin_without_reported_charges)
            if spend is None or (was is None and own == (None, None)) or (
                    was is not None and (was.cap_safety_margin, was.margin_without_reported_charges) == own):
                continue
            narrow = spend.cap_safety_margin if conn.cap_safety_margin is None else conn.cap_safety_margin
            wide = (spend.margin_without_reported_charges if conn.margin_without_reported_charges is None
                    else conn.margin_without_reported_charges)
            said.append(f"a lease holds back {narrow * 100:g}% of its cap for what is spent on {name} once it has "
                        f"reported a charge, {wide * 100:g}% until then (always, where its plug-in reports no charges)")
        # A provider in both, under another name, is a rename — neither an addition nor a removal.
        types_were = {conn.type for conn in were.values()}
        types_become = {conn.type for conn in become.values()}
        added = sorted(name for name, conn in become.items() if name not in were and conn.type not in types_were)
        if added:
            said.insert(0, f"{', '.join(added)} added")
        removed = sorted(name for name, conn in were.items() if name not in become and conn.type not in types_become)
        if removed:
            said.append(f"{', '.join(removed)} removed")
        # One connection per provider (D133), so a provider's entry before and after is the same
        # connection, renamed or not. Pointed elsewhere, or at another credential, it could be
        # another account: its hosts would read as gone while they bill (D136).
        before_of = {conn.type: (name, conn) for name, conn in were.items()}
        moved = [name for name, conn in become.items()
                 if conn.type in before_of
                 and (before_of[conn.type][1].settings != conn.settings
                      or before_of[conn.type][1].credential_env != conn.credential_env)
                 and any(r.provider == conn.type for r in held)]
        # Renamed, or with new settings or credential source: built again at once (D174).
        changed = sorted(name for name, conn in become.items()
                       if conn.type in before_of and (
                           before_of[conn.type][0] != name
                           or before_of[conn.type][1].settings != conn.settings
                           or before_of[conn.type][1].credential_env != conn.credential_env))
        if changed:
            said.append(f"{', '.join(changed)}: renamed, or new settings or credential source")
        # A name once one provider's names that provider's records (D133).
        reused = [f"{name!r} names {connection_types[name]!r}'s records; give {conn.type!r} another name"
                  for name, conn in become.items()
                  if connection_types and connection_types.get(name, conn.type) != conn.type]
        fresh = current.rented is None
        refusal = (f"the pool still holds {len(held_there)} host(s) or volume(s) at {', '.join(stranded)} "
                   f"({', '.join(held_there)}): release them first, or keep that provider in the file — removed, "
                   "nothing could stop them billing") if held_there else (
            f"{', '.join(moved)} holds hosts or volumes, and changing where its requests go or which credential it uses "
            "could make it another account, where they would read as gone while they bill: release them first") if moved else (
            "; ".join(reused) or None)
        changes.append(Change(
            "providers",
            "the provider accounts change" + (f": {'; '.join(said)}" if said else "")
            # Renting new to the pool starts at once, as the file is applied (D173).
            + ((". Renting is new to this pool: it starts at once" if candidate.rented.set_up
                else ". The account is in use at once; nothing is rented until renting is set up")
               if fresh
               else ". It takes effect at once (D135, D174)"),
            needs_restart=False,
            restarts="supervisor",
            # Renting somewhere new is a loosening: typed again, like any (D129).
            # An account in a pool not set up to rent spends nothing (D172).
            requires_retype=turned_on[0] if turned_on and candidate.rented is not None and candidate.rented.set_up else None,
            refused=refusal,
        ))

    # --- capacity profiles ---
    def profiles(config: PoolConfig) -> dict[str, tuple[int, Optional[str]]]:
        found = {}
        for profile in config.capacity_profiles:
            m = profile.match
            key = ", ".join(f"{k}={v}" for k, v in m.model_dump(exclude_none=True).items()) or "all hardware"
            found[key] = (profile.max_workers, profile.note)
        return found

    old_profiles, new_profiles = profiles(current), profiles(candidate)
    for key in sorted(old_profiles.keys() | new_profiles.keys()):
        before, after = old_profiles.get(key), new_profiles.get(key)
        if before == after:
            continue
        if after is None:
            detail = f"the capacity profile for {key} ({before[0]} workers) is removed"
        elif before is None:
            detail = f"hosts matching {key} will run {after[0]} workers" + (f" — {after[1]}" if after[1] else "")
        else:
            detail = f"hosts matching {key} go from {before[0]} to {after[0]} workers"
        changes.append(Change(
            "capacity_profile",
            detail + "; applies to hosts rented from now on — a running host keeps the "
            "parallelism its engine was started with",
        ))
    if [p.match for p in current.capacity_profiles] != [p.match for p in candidate.capacity_profiles] and \
            old_profiles.keys() == new_profiles.keys():
        changes.append(Change("capacity_profile", "the capacity profiles are reordered; the first match wins"))

    # --- limits and money ---
    changes.extend(_limit_changes(current, candidate, rented))
    # --- and everything else: a plan is never silent about part of the file ---
    changes.extend(_everything_else(current, candidate))
    return changes


#: Settings a change above already explains, in words. Everything not listed here is still
#: reported — generically, by `_everything_else` — so adding a setting to the configuration
#: can never again produce a plan that omits it.
_EXPLAINED = (
    "pool.model_set", "pool.queue_timeout_s", "catalog", "listen",
    "limits.max_rented_hosts", "limits.max_hourly_burn",
    "rented.image", "rented.engine_setup",
    "rented.teardown.idle_minutes", "rented.teardown.deadman_minutes",
    "rented.offer_policy.max_all_in_hourly", "rented.offer_policy.max_all_in_per_gpu",
    "rented.offer_policy.max_download_per_gb", "rented.offer_policy.min_disk_gb",
    "rented.offer_policy.allowed_countries", "rented.offer_policy.excluded_countries", "rented.profile_offer_policy",
    "capacity_profiles",
)
_EXPLAINED_PER_HOST = ("transport", "workers", "disabled", "agent", "residency", "models", "model_residency",
                       "model_max_run_s")


def _leaves(value: Any, path: str = "") -> dict[str, Any]:
    if isinstance(value, dict) and value:
        found: dict[str, Any] = {}
        for key, inner in value.items():
            found.update(_leaves(inner, f"{path}.{key}" if path else str(key)))
        return found
    return {path: value}


def _everything_else(current: PoolConfig, candidate: PoolConfig) -> list[Change]:
    before, after = current.model_dump(mode="json"), candidate.model_dump(mode="json")
    if (before.get("rented") is None) != (after.get("rented") is None):
        before.pop("rented", None), after.pop("rented", None)  # said once, as `rented_section`
    hosts_before = {host["id"]: host for host in before.pop("hosts")}
    hosts_after = {host["id"]: host for host in after.pop("hosts")}

    pairs = [("", _leaves(before), _leaves(after))]
    for host_id in sorted(hosts_before.keys() & hosts_after.keys()):  # added and removed are said already
        old = {k: v for k, v in hosts_before[host_id].items() if k not in _EXPLAINED_PER_HOST}
        new = {k: v for k, v in hosts_after[host_id].items() if k not in _EXPLAINED_PER_HOST}
        pairs.append((f"host {host_id!r}: ", _leaves(old), _leaves(new)))

    changes: list[Change] = []
    for prefix, old, new in pairs:
        for path in sorted(old.keys() | new.keys()):
            if old.get(path) == new.get(path):
                continue
            if not prefix and any(path == known or path.startswith(known + ".") for known in _EXPLAINED):
                continue
            if _said_deeper(path, old, new):
                continue
            if old.get(path) in _UNSET and new.get(path) in _UNSET:
                continue  # an empty section that came or went with its parent, whose own lines say it
            changes.append(Change("setting", f"{prefix}{path} {_setting_change(path, old, new)}"))
    return changes


_UNSET = (None, {}, [])


def _said_deeper(path: str, old: dict[str, Any], new: dict[str, Any]) -> bool:
    """An empty section on one side whose entries the other side lists: those entries' own
    lines say the change (a section gaining its first entry is not "changed to None")."""
    for side, other in ((old, new), (new, old)):
        if path in side and side[path] in ({}, []) and path not in other:
            if any(key.startswith(path + ".") for key in other):
                return True
    return False


def _setting_change(path: str, old: dict[str, Any], new: dict[str, Any]) -> str:
    before, after = old.get(path), new.get(path)
    if before in _UNSET and after not in _UNSET:
        return f"is set to {after!r}"
    if after in _UNSET and before not in _UNSET:
        return f"is removed (it was {before!r})"
    return f"changes from {before!r} to {after!r}"


def _takes_models_by_restart(config: PoolConfig, host: Any) -> bool:
    """Whether an engine this host may run takes a new model only by restarting what serves the
    others (D160; ONNX's one server), which keeps such a host out of routing until its whole set is
    served (D277). Under `auto`, either engine its agent may choose."""
    from .engines import EngineNotFound, get_engine, takes_models_by_restart

    for name in config.engines_of(host):
        try:
            if takes_models_by_restart(get_engine(name)):
                return True
        except EngineNotFound:
            continue
    return False


def _host_models_words(host_id: str, before: Sequence[str], after: Sequence[str], host: Any,
                       by_restart: bool = False) -> str:
    """What a host's own list of models changing means (D89, D260): what it is asked to hold from
    now, and what it no longer is — whose files its agent deletes where it fetched them itself, and
    keeps otherwise (D289; the machine's own line says which, with sizes). Its other models keep
    being served while a new one comes (D277), except on an engine that takes a model only by
    restarting."""
    if host.kind == "hosted":
        return f"hosted API {host_id!r} will serve {list(after)}"
    added = [m for m in after if m not in before]
    dropped = [m for m in before if m not in after]
    agent = host.agent
    said = [f"host {host_id!r} will hold {list(after)}"]
    if added:
        said.append(f"{', '.join(added)} {'is' if len(added) == 1 else 'are'} added"
                    + ("; its agent fetches what is not on its disk" if agent is not None and agent.manage_models
                       else "; no agent manages its models, so its engine must be given them")
                    + ("; the host may be out of routing until its engine serves every one of its models, "
                       "since its engine may take a new model only by restarting" if by_restart and before else
                       "; each is routed to it once it can be served there, and the models it already serves "
                       "stay in routing meanwhile" if before else ""))
    if dropped:
        said.append(f"{', '.join(dropped)} {'is' if len(dropped) == 1 else 'are'} no longer asked of it"
                    + ("; its agent deletes the files of one it downloaded itself once it is no longer loaded "
                       "(gpm-agent 0.50.0 and later, where the machine's owner allows deleting), and leaves any "
                       "other on the machine, to delete by hand under its agent on the Hosts screen"
                       if agent is not None and agent.manage_models else
                       "; its files stay on the machine" if agent is not None else ""))
    return "; ".join(said)


def _where(agent: Any) -> str:
    return agent.url or f"port {agent.remote_port} on the far side of the host's SSH tunnel"


_PLATFORMS = frozenset({"apple-silicon", "cuda", "rocm"})


def _never_loads(missing: Sequence[Any], machine: MachineNow, memory_figure: MemoryFigure) -> list[str]:
    """Each `pytorch` build about to be downloaded whose figure is over the machine's budget less its
    reserve, as its agent says them: one that can never load there, not even alone (D220). A build
    whose entry states what it needs loaded in turns (D290) may load so where its whole figure would
    not: it is said only where that figure is over too. A task whose builds are always loaded in
    turns (a clip's, D262) is counted at its stated figure even where that is the larger, as its agent
    counts it. Said in the plan, not refused: the agent itself refuses it before its weights move."""
    from .config import PYTORCH_ENGINE
    from .pytorch_builds import tasks

    budget, reserve = machine.memory_budget_bytes, machine.memory_reserve_bytes
    if not isinstance(budget, int) or not isinstance(reserve, int) or budget <= 0:
        return []
    said = []
    for variant in missing:
        if variant.engine != PYTORCH_ENGINE:
            continue
        repositories = variant.repositories()
        revision = getattr(repositories[0], "revision", None) if repositories else None
        try:
            need = memory_figure(PYTORCH_ENGINE, variant.tag, revision, variant.size_gb, machine.platform)
        except Exception:  # noqa: BLE001 — a figure not read is a line not said; the agent still refuses
            need = None
        in_turns, how = variant.memory_in_turns_bytes(), ""
        always = bool((tasks().get(variant.task or "", {}).get("in_turns") or {}).get("always"))
        if in_turns and (always or not need or in_turns < need):
            need, how = in_turns, " loaded in turns (its `memory_in_turns_gb`)"
        if need and need > budget - reserve:
            said.append(f"{variant.tag} can never load there: it needs {need / 1e9:.1f} GB{how}, the machine's budget "
                        f"less its reserve is {max(budget - reserve, 0) / 1e9:.1f} GB")
    return said


def _gigabytes(sizes: Sequence[Any]) -> str:
    """How much a list of models takes on disk, in the words the download line uses."""
    known = [size for size in sizes if isinstance(size, int) and not isinstance(size, bool) and size >= 0]
    if len(known) == len(sizes):
        return f"about {sum(known) / 1e9:.1f} GB"
    return f"at least {sum(known) / 1e9:.1f} GB; some sizes are not known" if known else "sizes not known"


def _agent_deletes(host_id: str, chose: str, machine: MachineNow, wanted: set[str]) -> Optional[Change]:
    """What the machine's agent will delete once its set no longer names a model it holds on disk
    now (D289) — only one it fetched itself, with its size — and what it keeps: one it did not
    fetch, or all of them where the machine's owner forbids deletion, or its agent predates this."""
    said = machine.models
    if not isinstance(said, Mapping):
        return None
    rows = {m["tag"]: m for m in said.get("models") or [] if isinstance(m, Mapping) and isinstance(m.get("tag"), str)}
    leaving = sorted(tag for tag, m in rows.items() if tag not in wanted and m.get("on_disk"))
    if not leaving:
        return None
    one = len(leaving) == 1
    head = f"host {host_id!r}{chose}: {leaving} {'leaves' if one else 'leave'} its set"
    deletes = said.get("deletes_what_it_fetched")
    if deletes is None:
        return Change("agent_delete", f"{head}; its agent, older than gpm-agent 0.50.0, keeps {'its' if one else 'their'} "
                      "files on the machine — delete them by hand under its agent on the Hosts screen")
    if deletes is not True:
        why = ("the machine's owner has switched deletion off in the agent's own settings (allow_delete: false)"
               if machine.allows_delete is False else "its agent deletes no model of this engine on its own")
        return Change("agent_delete", f"{head}; {'its' if one else 'their'} files stay on the machine: {why}")
    fetched = [tag for tag in leaving if rows[tag].get("fetched_by_agent") is True]
    kept = [tag for tag in leaving if tag not in fetched]
    said_now = [head]
    if fetched:
        size = _gigabytes([rows[tag].get("size_bytes") for tag in fetched])
        after = said.get("deletes_after_s")
        when = (f"each once it has been out of its set for {after / 60:g} minutes and nothing holds it loaded"
                if isinstance(after, (int, float)) and not isinstance(after, bool) and after > 0
                else "each once nothing holds it loaded")
        said_now.append(f"its agent will delete {fetched} ({size}) from the machine's disk, since it downloaded "
                        f"{'it' if len(fetched) == 1 else 'them'} itself — {when}")
    if kept:
        said_now.append(f"{kept} {'was' if len(kept) == 1 else 'were'} not downloaded by its agent, so "
                        f"{'it stays' if len(kept) == 1 else 'they stay'} on the machine, listed under its agent "
                        "on the Hosts screen to delete by hand")
    return Change("agent_delete", "; ".join(said_now))


def _machine_changes(candidate: PoolConfig, machines: Mapping[str, MachineNow],
                     memory_figure: MemoryFigure = _estimated_memory) -> list[Change]:
    """What applying this would make each delegated machine do — stated before it happens,
    in gigabytes where the catalog says how big a build is."""
    from .catalog import variants_for_host

    changes: list[Change] = []
    builds = {v.tag: v for entry in candidate.catalog.values() for v in entry.variants}
    sizes = {tag: v.size_gb for tag, v in builds.items()}
    for host in candidate.hosts:
        machine = machines.get(host.id)
        if host.agent is None or machine is None:
            continue
        stated = frozenset(host.capabilities) & _PLATFORMS
        found = None if machine.capabilities is None else machine.capabilities & _PLATFORMS
        if found is not None and stated and stated != found:
            changes.append(Change(
                "capability_conflict",
                f"host {host.id!r} is configured as {sorted(stated)} but its agent found "
                f"{sorted(found) or 'no accelerator'}; the configured list would be used as written",
            ))
        if not host.agent.manage_models or host.disabled:
            # Out of service, its agent fetches and deletes nothing (D306): a plan says no download it
            # will not make — found live, an edit about something else said a host out of service
            # would download its model.
            continue
        engine, chose = candidate.engine_of(host), ""
        if engine == AUTO_ENGINE:
            # Its agent chooses the engine, and with it the builds it fetches (D161).
            if machine.chosen_engine not in AUTO_ENGINES:
                changes.append(Change(
                    "agent_download",
                    f"host {host.id!r}: its agent chooses its engine from the machine (engine: auto) and has not "
                    "said which yet; what it downloads follows that choice",
                ))
                continue
            engine, chose = machine.chosen_engine, f" (engine: auto; its agent chose {machine.chosen_engine})"
        capabilities = frozenset(host.capabilities) | (found or frozenset() if not stated else frozenset())
        # What the supervisor will ask this agent to hold: the host's share of the set (D89),
        # in its own engine's builds (D93) — not the whole set in the pool's engine.
        variants = variants_for_host(
            candidate.models_held_by(host), candidate.catalog, capabilities, engine,
        )
        wanted = {group[0].tag for group in variants.values() if group}
        # One whose agent runs another engine than the configuration names (it holds nothing until the
        # two agree), or whose cards its agent cannot read, is sent no set: its agent downloads and
        # deletes nothing meanwhile.
        runs_another = not chose and machine.chosen_engine is not None and machine.chosen_engine != engine
        # Held while its agent cannot read its cards — judged by the configuration in force, and
        # ended by one that types the platform, as this one may (D289).
        if runs_another or (machine.held_for_cards and not stated):
            continue
        deletes = _agent_deletes(host.id, chose, machine, wanted)
        if deletes is not None:
            changes.append(deletes)
        missing = sorted(wanted - machine.on_disk)
        if not missing:
            continue
        known = [sizes[tag] for tag in missing if sizes.get(tag)]
        size = f"about {sum(known):.1f} GB" if len(known) == len(missing) else (
            f"at least {sum(known):.1f} GB; some sizes are not stated in the catalog" if known else "sizes not stated in the catalog"
        )
        free = "" if machine.free_disk_bytes is None else f"; {machine.free_disk_bytes / 1e9:.0f} GB free there"
        detail = f"host {host.id!r}{chose}: its agent will download {missing} ({size}{free})"
        if known and machine.free_disk_bytes is not None and sum(known) * 1e9 > machine.free_disk_bytes:
            detail += " — which does not fit, so the agent will refuse and the host will stay out of routing"
        never = _never_loads([builds[tag] for tag in missing if tag in builds], machine, memory_figure)
        if never:
            detail += " — " + "; ".join(never) + " (its agent refuses it before downloading it)"
        changes.append(Change("agent_download", detail))
    return changes


def _price(cap: Optional[float], unit: str) -> str:
    return "no limit" if cap is None else f"${cap:.3f}{unit}"


#: The price ceilings of an offer policy: raised or taken away, the pool may pay more, which is typed
#: again; the search's own, and a profile's (D393).
_CEILINGS = (
    ("max_all_in_hourly", "the most the pool pays per host, all-in, bids included", "/h"),
    ("max_all_in_per_gpu", "the most the pool pays per card, all-in", "/h"),
    ("max_download_per_gb", "the download price the pool will accept", "/GB"),
)


def _countries_said(policy: OfferPolicy) -> str:
    if policy.allowed_countries is not None:
        return f"in {', '.join(policy.allowed_countries)} only"
    if policy.excluded_countries is not None:
        return f"anywhere but {', '.join(policy.excluded_countries)}"
    return "in any country"


def _policy_changes(old: OfferPolicy, new: OfferPolicy, held: Sequence[RentedNow], both_set_up: bool,
                    profile: Optional[str] = None, fields: Optional[set[str]] = None) -> list[Change]:
    """What changes of the prices, the disk and the countries one kind of machine is searched for by
    (D108, D392): every machine's by the search in force, or — `profile` and the `fields` it states
    — one profile's (D393). What loosens is typed again, whichever way it came about."""
    changes: list[Change] = []
    whose = f" for machines of profile {profile}" if profile is not None else ""
    also = "; a workload created naming the profile, by a provisioning key too, is held to it as well" if profile else ""
    for field, what, unit in _CEILINGS:
        old_cap, new_cap = getattr(old, field), getattr(new, field)
        if (old_cap == new_cap or (field == "max_all_in_hourly" and not both_set_up)
                or (fields is not None and field not in fields)):
            continue  # renting set up, or refused unset, is said apart
        loosened = new_cap is None or (old_cap is not None and new_cap > old_cap)
        detail = f"{what}{whose} goes from {_price(old_cap, unit)} to {_price(new_cap, unit)}"
        if not loosened:
            detail += "; offers above it are rejected from the next pass"
            if field == "max_all_in_hourly":
                over = [h for h in held if h.bid_hourly + h.storage_hourly > new_cap]
                if over:
                    names = ", ".join(
                        f"{h.host_id} at ${h.bid_hourly + h.storage_hourly:.3f}" for h in over
                    )
                    detail += f"; {names} already costs more, and keeps its bid until it is re-bid"
        changes.append(Change(
            f"{field}_{'raised' if loosened else 'lowered'}", detail + also,
            requires_retype=("none" if new_cap is None else f"{new_cap:.3f}") if loosened else None,
        ))
    if (both_set_up and old.min_disk_gb != new.min_disk_gb and (fields is None or "min_disk_gb" in fields)):
        changes.append(Change(
            "disk",
            f"hosts are rented with {new.min_disk_gb:g} GB of disk{whose}, from "
            f"{old.min_disk_gb:g} GB, and only machines offering that much are "
            "considered; hosts already running keep theirs",
        ))
    if (any(getattr(old, f) != getattr(new, f) for f in COUNTRY_LIMITS)
            and (fields is None or fields & set(COUNTRY_LIMITS))):
        # Loosened where any country, or one not said, was refused and no longer is.
        loosened = any(new.allows_country(c) and not old.allows_country(c) for c in (None, *countries.CODES))
        changes.append(Change(
            f"countries_{'widened' if loosened else 'narrowed'}",
            f"machines{f' of profile {profile}' if profile is not None else ''} are rented {_countries_said(new)}, where "
            f"they were rented {_countries_said(old)}; it applies to hosts rented from now on{also}",
            requires_retype="countries" if loosened else None,
        ))
    return changes


def _profile_policy_changes(old: RentedConfig, new: RentedConfig, held: Sequence[RentedNow],
                            both_set_up: bool) -> list[Change]:
    """What changes of the offer policy each profile states for itself (D393): by what its machines
    are held to before and after, so a ceiling taken out of a profile where the search's is higher
    is as much a loosening as one raised — and one that only follows the search's is said by it."""
    changes: list[Change] = []
    for name in sorted(set(old.profile_offer_policy) | set(new.profile_offer_policy)):
        was, now = old.profile_offer_policy.get(name, {}), new.profile_offer_policy.get(name, {})
        stated = set(was) | set(now)
        before, after = old.policy_of(name), new.policy_of(name)
        said = _policy_changes(before, after, [h for h in held if h.profile == name], both_set_up, name, stated)
        changes.extend(said)
        in_words = {*(field for field, _, _ in _CEILINGS), "min_disk_gb", *COUNTRY_LIMITS}
        for field in sorted(stated):
            if (field in was) == (field in now) and was.get(field) == now.get(field):
                continue
            if field in in_words and getattr(before, field) != getattr(after, field) and said:
                continue  # said above, in its own words
            told = (f"its own {field}, {now[field]!r}" if field in now
                    else f"the search's {field}, {getattr(after, field)!r}, not one of its own")
            changes.append(Change("profile_setup", f"machines of profile {name} are searched for by {told}; it applies "
                                  "to hosts rented from now on"))
        if was and name not in new.model_profiles and any(change.requires_retype for change in said):
            changes.append(Change("profile_setup", f"profile {name} is gone, and what it stated of the offer policy with "
                                  "it: a workload created naming it is held to the search's own from now on"))
    return changes


def _limit_changes(current: PoolConfig, candidate: PoolConfig, rented: Sequence[RentedNow]) -> list[Change]:
    changes: list[Change] = []
    old_limits, new_limits = current.limits, candidate.limits

    if new_limits.max_rented_hosts > old_limits.max_rented_hosts:
        changes.append(Change(
            "max_rented_hosts_raised",
            f"the maximum rented hosts goes from {old_limits.max_rented_hosts} to {new_limits.max_rented_hosts}",
            requires_retype=str(new_limits.max_rented_hosts),
        ))
    elif new_limits.max_rented_hosts < old_limits.max_rented_hosts:
        over = max(0, len(rented) - new_limits.max_rented_hosts)
        detail = f"the maximum rented hosts drops to {new_limits.max_rented_hosts}"
        if over:
            detail += f"; {over} host(s) beyond it will be drained and released"
        changes.append(Change("max_rented_hosts_lowered", detail))

    # The overall cap is optional (D46): unset, the bound is hosts × the per-host ceiling.
    # Unset is the *looser* end — removing a cap is loosening, setting one is tightening.
    old_burn, new_burn = old_limits.max_hourly_burn, new_limits.max_hourly_burn
    says = lambda cap: "no overall cap" if cap is None else f"${cap:.2f}/h"  # noqa: E731
    if old_burn != new_burn:
        loosened = new_burn is None or (old_burn is not None and new_burn > old_burn)
        if loosened:
            detail = f"the overall hourly burn cap goes from {says(old_burn)} to {says(new_burn)}"
            if new_burn is None and candidate.rented is not None and candidate.rented.set_up:
                ceiling = candidate.rented.highest_all_in_hourly
                bound = new_limits.max_rented_hosts * ceiling
                detail += (f"; spending is then bounded per host — {new_limits.max_rented_hosts} host(s) × "
                           f"${ceiling:.2f}/h = ${bound:.2f}/h at most")
            changes.append(Change(
                "burn_raised", detail,
                requires_retype="none" if new_burn is None else f"{new_burn:.2f}",
            ))
        else:
            burn = sum(host.bid_hourly for host in rented)
            detail = f"the overall hourly burn cap goes from {says(old_burn)} to {says(new_burn)}"
            if burn > new_burn:
                detail += f"; the pool is burning ${burn:.3f}/h, so nothing new will be rented until it falls"
            changes.append(Change("burn_lowered", detail))

    old_rented, new_rented = current.rented, candidate.rented
    if (old_rented is None) != (new_rented is None):
        # An account added before renting is set up spends nothing, so nothing to type again (D172).
        changes.append(Change(
            "rented_section",
            "rented capacity is switched on; a lease will be able to spend" if new_rented and new_rented.set_up
            else ("a provider account is added; nothing is rented until renting is set up — "
                  + " and ".join(new_rented.setup_missing())) if new_rented
            else "rented capacity is removed; the pool will not be able to rent at all",
            requires_retype="rented" if new_rented and new_rented.set_up else None,
        ))
    elif old_rented is not None and new_rented is not None:
        if old_rented.set_up and not new_rented.set_up:
            # Once set, the ceilings are changed, never taken away: a pool holding machines would
            # have nothing to re-bid them under (D172).
            changes.append(Change(
                "renting_unset",
                "renting would no longer be set up: " + " and ".join(new_rented.setup_missing()) + " would be missing",
                refused="the disk a machine is rented with and the most one may cost an hour can be changed, not "
                        "removed; to stop renting, turn the provider account off or remove it",
            ))
        elif not old_rented.set_up and new_rented.set_up:
            policy = new_rented.policy_in_force
            models = candidate._rented_models()
            highest = new_rented.highest_all_in_hourly
            changes.append(Change(
                "renting_set_up",
                f"renting is set up: machines with {policy.min_disk_gb:g} GB of disk, at most "
                f"${policy.max_all_in_hourly:.2f}/h each all-in"
                + (f" (${highest:.2f}/h for a profile that states its own)" if highest > policy.max_all_in_hourly else "")
                + f", running {candidate.rented_engine()}"
                + (f", for {', '.join(models)}" if models else "")
                + " — a lease with a dollar cap is still what rents one",
                requires_retype=f"{highest:.2f}",
            ))
        # The search in force is what the pool rents with (D108) — the file's own policy, or the
        # profile it names — so switching profile can raise the price as surely as editing it.
        old_policy, new_policy = old_rented.policy_in_force, new_rented.policy_in_force
        both_set_up = old_rented.set_up and new_rented.set_up
        # Raising or removing a price ceiling lets the pool pay more, so it is loosening, and
        # loosening is typed again — for one profile's machines (D393) as for every machine.
        stated = {name for name, own in new_rented.profile_offer_policy.items() if "max_all_in_hourly" in own}
        changes.extend(_policy_changes(old_policy, new_policy, [h for h in rented if h.profile not in stated], both_set_up))
        changes.extend(_profile_policy_changes(old_rented, new_rented, rented, both_set_up))
        if new_rented.search_profile and any(getattr(old_rented.offer_policy, f) != getattr(new_rented.offer_policy, f)
                                             for f in COUNTRY_LIMITS):
            changes.append(Change("setting", "rented.offer_policy, not the search in force, would rent machines "
                                  f"{_countries_said(new_rented.offer_policy)}"))

        if candidate.rented_image() != current.rented_image():
            changes.append(Change("image", f"the engine image changes to {candidate.rented_image()}; it applies to hosts rented from now on"))
        changes.extend(_engine_setup_changes(current, candidate))
        # A profile's own image and engine options (D366): for its machines rented from now on.
        for name in sorted(set(old_rented.profile_images) | set(new_rented.profile_images)):
            was, now = old_rented.profile_images.get(name), new_rented.profile_images.get(name)
            if was != now:
                changes.append(Change("profile_setup", (f"machines of profile {name} start from {now.image}" if now is not None
                                                else f"machines of profile {name} start from their engine's image")
                                      + "; it applies to hosts rented from now on"))
        for name in sorted(set(old_rented.profile_engine_options) | set(new_rented.profile_engine_options)):
            was, now = old_rented.profile_engine_options.get(name), new_rented.profile_engine_options.get(name)
            if was != now:
                changes.append(Change("profile_setup", f"machines of profile {name} start with the engine options "
                                      f"{', '.join(now) if now else 'their engine has'}; it applies to hosts rented "
                                      "from now on"))
        if new_rented.teardown.idle_minutes != old_rented.teardown.idle_minutes:
            changes.append(Change("idle_minutes", f"idle release changes from {old_rented.teardown.idle_minutes} to {new_rented.teardown.idle_minutes} minutes"))
        if new_rented.teardown.deadman_minutes != old_rented.teardown.deadman_minutes:
            changes.append(Change(
                "deadman",
                f"the dead-man timer changes from {old_rented.teardown.deadman_minutes} to "
                f"{new_rented.teardown.deadman_minutes} minutes; hosts already running keep the timer they were armed with",
                requires_retype=(
                    str(new_rented.teardown.deadman_minutes)
                    if new_rented.teardown.deadman_minutes > old_rented.teardown.deadman_minutes
                    else None
                ),
            ))
    return changes


def version_of(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class StaleVersion(Exception):
    """The file changed since it was read. A write based on a stale version is refused."""


class ConfigStore:
    """The file, its applied history, and the two operations that change either."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.versions_dir = self.path.with_suffix(self.path.suffix + ".versions")

    def read(self) -> tuple[str, str]:
        text = self.path.read_text()
        return text, version_of(text)

    def validate(self, text: str) -> list[str]:
        """Parse the candidate exactly as the pool would. No network, no side effect."""
        temporary = self.versions_dir / ".candidate.yaml"
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        temporary.write_text(text)
        try:
            load_config(temporary)
            return []
        except ConfigError as exc:
            # The problems themselves. The heading names this temporary file, which means
            # nothing to whoever is editing the pool's real one.
            lines = str(exc).splitlines()
            if lines and lines[0].startswith(str(temporary)):
                lines = lines[1:]
            return [line.strip().removeprefix("- ") for line in lines if line.strip()] or [str(exc)]
        finally:
            temporary.unlink(missing_ok=True)

    def parse(self, text: str) -> PoolConfig:
        temporary = self.versions_dir / ".candidate.yaml"
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        temporary.write_text(text)
        try:
            return load_config(temporary)
        finally:
            temporary.unlink(missing_ok=True)

    def apply(self, text: str, expected_version: Optional[str] = None) -> str:
        """Validate, keep the outgoing version, then replace the file atomically."""
        errors = self.validate(text)
        if errors:
            raise ConfigError("\n".join(errors))

        if expected_version is not None:
            _, actual = self.read()
            if actual != expected_version:
                raise StaleVersion(
                    "the configuration changed since it was read; reload and re-apply"
                )

        self._keep_current()
        # Written next to the file and renamed: a reader never sees a half-written config.
        temporary = self.path.with_suffix(self.path.suffix + ".new")
        temporary.write_text(text)
        os.replace(temporary, self.path)
        return version_of(text)

    def _keep_current(self) -> None:
        if not self.path.exists():
            return
        text = self.path.read_text()
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.time()
        name = f"{int(stamp * 1000)}-{version_of(text)[:12]}.yaml"
        (self.versions_dir / name).write_text(text)
        (self.versions_dir / (name + ".json")).write_text(
            json.dumps({"applied_at": stamp, "version": version_of(text)})
        )
        self._trim()

    def _trim(self) -> None:
        kept = sorted(self.versions_dir.glob("*.yaml"))
        for stale in kept[:-HISTORY_LIMIT]:
            stale.unlink(missing_ok=True)
            stale.with_suffix(".yaml.json").unlink(missing_ok=True)

    def history(self) -> list[dict[str, Any]]:
        if not self.versions_dir.exists():
            return []
        entries = []
        for path in sorted(self.versions_dir.glob("*.yaml"), reverse=True):
            meta_path = path.with_suffix(".yaml.json")
            meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
            entries.append(
                {
                    "version": meta.get("version") or version_of(path.read_text()),
                    "applied_at": meta.get("applied_at", path.stat().st_mtime),
                    "file": path.name,
                }
            )
        return entries

    def text_of(self, version: str) -> Optional[str]:
        for entry in self.history():
            if entry["version"] == version:
                return (self.versions_dir / entry["file"]).read_text()
        return None

    def rollback(self, version: str) -> str:
        text = self.text_of(version)
        if text is None:
            raise ConfigError(f"no kept version {version!r}")
        return self.apply(text)


# --- changing one setting without rewriting the file ---------------------------------------


class CannotEdit(Exception):
    """The file cannot be changed here without guessing. The message is for an operator."""


def _as_yaml(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)) or value is None:
        return "null" if value is None else repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_as_yaml(item) for item in value) + "]"
    if isinstance(value, Mapping):
        # Flow style, on one line: a section the operator never wrote is added whole rather
        # than guessed at line by line, and `_set_in_flow` can edit it again afterwards.
        return "{ " + ", ".join(f"{_yaml_key(key)}: {_as_yaml(item)}" for key, item in value.items()) + " }"
    return json.dumps(str(value))


def _yaml_key(key: Any) -> str:
    """A mapping's key as written: bare where YAML reads it back as itself, quoted where it would
    not — `no` (Norwegian's code, D351) is YAML 1.1's false."""
    written = str(key)
    try:
        same = yaml.safe_load(f"{{{written}: 0}}") == {written: 0}
    except yaml.YAMLError:
        same = False
    return written if same else json.dumps(written)


def _block_of(lines: list[str], key: str, start: int, end: int, indent: Optional[int]) -> tuple[int, int, int]:
    """Where `key:`'s own lines are, within lines[start:end]. Returns (its line, first child,
    last child). Raises if it is missing or appears more than once, because a config the pool
    cannot read unambiguously is one it must not edit."""
    pattern = re.compile(rf"^(\s*){re.escape(key)}\s*:(.*)$")
    found = [
        (n, m) for n in range(start, end)
        if (m := pattern.match(lines[n])) and (indent is None or len(m.group(1)) == indent)
    ]
    if not found:
        raise CannotEdit(f"{key!r} is not in the configuration; add it on the Configuration screen first")
    if len(found) > 1:
        raise CannotEdit(f"{key!r} appears {len(found)} times; change it on the Configuration screen")
    at, match = found[0]
    own_indent = len(match.group(1))
    last = at
    for n in range(at + 1, end):
        stripped = lines[n].strip()
        if not stripped or stripped.startswith("#"):
            continue
        if len(lines[n]) - len(lines[n].lstrip()) <= own_indent:
            break
        last = n
    return at, at + 1, last + 1


def set_values(text: str, path: Sequence[str], values: Mapping[str, Any]) -> str:
    """Change `values` inside the mapping at `path` (e.g. `("rented", "offer_policy")`).

    Everything else in the file is left byte for byte: comments, ordering, and whether a
    mapping was written in block or flow style. The alternative — loading the YAML and dumping
    it back — silently deletes every comment an operator wrote, which is not an acceptable
    price for changing one number (D51).
    """
    if not values:
        return text
    lines = text.splitlines()
    start, end, indent = 0, len(lines), 0
    for index, step in enumerate(path):
        at, first, last = _block_of(lines, step, start, end, indent)
        inline = lines[at].split(":", 1)[1].strip()
        if inline.startswith("{"):
            if index != len(path) - 1:
                # The values belong further in: written into this line they would land a level
                # too high, and the file would no longer load as the same thing.
                raise CannotEdit(f"{'.'.join(path[:index + 1])} is written on one line; change it on the Configuration screen")
            lines[at] = _set_in_flow(lines[at], values, step)
            return "\n".join(lines) + ("\n" if text.endswith("\n") else "")
        start, end = first, last
        indent = None  # children of this block; their own indent is whatever it is

    child_indent = next(
        (len(line) - len(line.lstrip()) for line in lines[start:end] if line.strip() and not line.strip().startswith("#")),
        None,
    )
    if child_indent is None:
        raise CannotEdit(f"{'.'.join(path)} has nothing in it to change")

    for key, value in values.items():
        pattern = re.compile(rf"^(\s*){re.escape(key)}(\s*:\s*)(.*?)(\s+#.*)?$")
        hits = [n for n in range(start, end) if pattern.match(lines[n]) and len(pattern.match(lines[n]).group(1)) == child_indent]
        if len(hits) > 1:
            raise CannotEdit(f"{key!r} appears more than once under {'.'.join(path)}")
        if hits:
            match = pattern.match(lines[hits[0]])
            # The trailing comment is the operator's and is kept, even when it no longer fits.
            # A key that held a block ends at its colon; a value needs a space after it.
            separator = match.group(2).rstrip() + " "
            lines[hits[0]] = f"{match.group(1)}{key}{separator}{_as_yaml(value)}{match.group(4) or ''}"
            # A key that held a whole indented block — a list of variants, say — has its block
            # replaced too. Rewriting only the key's own line left the old block under it: a
            # file that no longer parsed, or worse, one that parsed as something else.
            own = child_indent
            stop = hits[0] + 1
            while stop < end:
                stripped = lines[stop].strip()
                if stripped and not stripped.startswith("#") and len(lines[stop]) - len(lines[stop].lstrip()) <= own:
                    break
                stop += 1
            # Trailing blank lines and comments belong to what follows, not to this value.
            while stop > hits[0] + 1 and (not lines[stop - 1].strip() or lines[stop - 1].strip().startswith("#")):
                stop -= 1
            if stop > hits[0] + 1:
                del lines[hits[0] + 1:stop]
                end -= stop - (hits[0] + 1)
        else:
            lines.insert(end, f"{' ' * child_indent}{key}: {_as_yaml(value)}")
            end += 1
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def set_in_list_item(
    text: str, list_key: str, match_key: str, match_value: str, values: Mapping[str, Any]
) -> str:
    """Change `values` inside one item of a top-level list — the host whose `id` is `laptop`.

    The same promise as `set_values`: everything outside the keys changed stays byte for byte.
    Only block-style items are edited; a list item written in flow style on one line is refused
    rather than rewritten, because rewriting it would lose how the operator wrote it.
    """
    if not values:
        return text
    lines = text.splitlines()
    _, first, last = _block_of(lines, list_key, 0, len(lines), 0)
    starts = [n for n in range(first, last) if lines[n].lstrip().startswith("- ")]
    if not starts:
        raise CannotEdit(f"{list_key!r} holds no items to change")
    item_indent = len(lines[starts[0]]) - len(lines[starts[0]].lstrip())
    starts = [n for n in starts if len(lines[n]) - len(lines[n].lstrip()) == item_indent]
    bounds = list(zip(starts, starts[1:] + [last], strict=True))
    wanted = re.compile(rf"^\s*(?:-\s+)?{re.escape(match_key)}\s*:\s*[\"']?{re.escape(str(match_value))}[\"']?\s*(#.*)?$")

    def one_line_match(a: int) -> bool:
        # An item written `- { id: desk, ... }` is read to say *why* it is refused, never edited.
        head = lines[a].lstrip()[2:].split(" #", 1)[0].strip()
        if not head.startswith("{"):
            return False
        try:
            item = yaml.safe_load(head)
        except yaml.YAMLError:
            return False
        return isinstance(item, dict) and str(item.get(match_key)) == str(match_value)

    found = [
        (a, b) for a, b in bounds
        if one_line_match(a) or any(wanted.match(lines[n]) for n in range(a, b))
    ]
    if not found:
        raise CannotEdit(f"no item in {list_key!r} has {match_key}: {match_value}")
    if len(found) > 1:
        raise CannotEdit(f"{len(found)} items in {list_key!r} have {match_key}: {match_value}")
    begin, finish = found[0]
    if lines[begin].lstrip()[2:].lstrip().startswith("{"):
        raise CannotEdit(f"the {match_value!r} item in {list_key!r} is written on one line; change it there")
    key_indent = item_indent + 2
    # Trailing blank lines and comments belong to what follows.
    while finish > begin + 1 and (not lines[finish - 1].strip() or lines[finish - 1].strip().startswith("#")):
        finish -= 1
    for key, value in values.items():
        pattern = re.compile(rf"^(\s*)(-\s+)?{re.escape(key)}(\s*:\s*)(.*?)(\s+#.*)?$")
        hit = next(
            (n for n in range(begin, finish)
             if (m := pattern.match(lines[n]))
             and len(m.group(1)) + len(m.group(2) or "") == key_indent),
            None,
        )
        if hit is None:
            lines.insert(finish, f"{' ' * key_indent}{key}: {_as_yaml(value)}")
            finish += 1
            continue
        m = pattern.match(lines[hit])
        separator = m.group(3).rstrip() + " "
        lines[hit] = f"{m.group(1)}{m.group(2) or ''}{key}{separator}{_as_yaml(value)}{m.group(5) or ''}"
        stop = hit + 1
        while stop < finish:
            stripped = lines[stop].strip()
            if stripped and not stripped.startswith("#") and len(lines[stop]) - len(lines[stop].lstrip()) <= key_indent:
                break
            stop += 1
        if stop > hit + 1:
            del lines[hit + 1:stop]
            finish -= stop - (hit + 1)
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def append_list_item(text: str, list_key: str, item: Mapping[str, Any]) -> str:
    """Add one item at the end of a top-level list — a new host — and change nothing else.

    The item is written as a block — one key to a line, a nested mapping on its key's line — at the
    indent the list's items already use (two spaces where it has none), so it reads like the items
    an operator wrote and can be edited key by key afterwards. A list written `[]` becomes a block;
    a file with no such list gains one at its end."""
    lines = text.splitlines()

    def block(indent: int) -> list[str]:
        pairs = list(dict(item).items())
        first = f"{' ' * indent}- {pairs[0][0]}: {_as_yaml(pairs[0][1])}"
        return [first] + [f"{' ' * (indent + 2)}{key}: {_as_yaml(value)}" for key, value in pairs[1:]]
    try:
        at, first, last = _block_of(lines, list_key, 0, len(lines), 0)
    except CannotEdit:
        at = None
    if at is None:
        while lines and not lines[-1].strip():
            lines.pop()
        lines += ["", f"{list_key}:", *block(2)]
        return "\n".join(lines) + "\n"
    head, _, comment = lines[at].partition(" #")
    inline = head.split(":", 1)[1].strip()
    if inline.startswith("[") and inline.rstrip().endswith("]"):
        if yaml.safe_load(inline) not in ([], None):
            raise CannotEdit(f"{list_key!r} is written on one line; add the item there")
        lines[at] = f"{list_key}:" + (f" #{comment}" if comment else "")
        lines[at + 1:at + 1] = block(2)
        return "\n".join(lines) + ("\n" if text.endswith("\n") else "")
    if inline:
        raise CannotEdit(f"{list_key!r} is not a list written as a block")
    starts = [n for n in range(first, last) if lines[n].lstrip().startswith("- ")]
    indent = len(lines[starts[0]]) - len(lines[starts[0]].lstrip()) if starts else 2
    # After the list's last item, before any blank lines and comments that belong to what follows.
    end = last
    while end > first and (not lines[end - 1].strip() or lines[end - 1].strip().startswith("#")):
        end -= 1
    lines[end:end] = block(indent)
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def remove_list_item(text: str, list_key: str, match_key: str, match_value: str) -> str:
    """Delete one item of a top-level list — the host whose `id` is `laptop` — and nothing else.

    The item's own lines go; the comments around it stay, because nothing in a file says which
    item a comment was about. A list left empty is written `[]`, since an empty block means
    null to YAML and a pool's list of hosts is never null.
    """
    lines = text.splitlines()
    at, first, last = _block_of(lines, list_key, 0, len(lines), 0)
    inline = lines[at].split(":", 1)[1].split(" #", 1)[0].strip()
    if inline.startswith("["):
        raise CannotEdit(f"{list_key!r} is written on one line; remove the item there")
    starts = [n for n in range(first, last) if lines[n].lstrip().startswith("- ")]
    if not starts:
        raise CannotEdit(f"{list_key!r} holds no items")
    item_indent = len(lines[starts[0]]) - len(lines[starts[0]].lstrip())
    starts = [n for n in starts if len(lines[n]) - len(lines[n].lstrip()) == item_indent]
    bounds = list(zip(starts, starts[1:] + [last], strict=True))
    wanted = re.compile(rf"^\s*(?:-\s+)?{re.escape(match_key)}\s*:\s*[\"']?{re.escape(str(match_value))}[\"']?\s*(#.*)?$")

    def matches(a: int, b: int) -> bool:
        head = lines[a].lstrip()[2:].split(" #", 1)[0].strip()
        if head.startswith("{"):
            try:
                item = yaml.safe_load(head)
            except yaml.YAMLError:
                return False
            return isinstance(item, dict) and str(item.get(match_key)) == str(match_value)
        return any(wanted.match(lines[n]) for n in range(a, b))

    found = [(a, b) for a, b in bounds if matches(a, b)]
    if not found:
        raise CannotEdit(f"no item in {list_key!r} has {match_key}: {match_value}")
    if len(found) > 1:
        raise CannotEdit(f"{len(found)} items in {list_key!r} have {match_key}: {match_value}")
    begin, finish = found[0]
    # Only the item's own lines: trailing blank lines and comments belong to what follows.
    while finish > begin + 1 and (not lines[finish - 1].strip() or lines[finish - 1].strip().startswith("#")):
        finish -= 1
    del lines[begin:finish]
    if len(bounds) == 1:
        head = lines[at]
        comment = head[len(head.split(" #", 1)[0]):] if " #" in head else ""
        lines[at] = f"{head.split(':', 1)[0]}: []{comment}"
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def _flow_items(body: str) -> list[str]:
    """The items of a flow mapping's body, split only at its own commas — not at those inside a
    nested `{ }` or `[ ]`, or inside quotes. Splitting at every comma cut a profile written as
    `{ cheap: { min_disk_gb: 50, ... } }` in half, and the file it wrote did not load."""
    items, depth, quote, start = [], 0, None, 0
    for at, char in enumerate(body):
        if quote:
            if char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
        elif char == "," and depth == 0:
            items.append(body[start:at])
            start = at + 1
    items.append(body[start:])
    return items


def _set_in_flow(line: str, values: Mapping[str, Any], name: str) -> str:
    """A one-line `key: { a: 1, b: { c: 2 } }`, changed inside its outer braces."""
    head, _, rest = line.partition("{")
    body, closing, tail = rest.rpartition("}")
    if not closing:
        raise CannotEdit(f"{name!r} is written across lines; change it on the Configuration screen")
    items = _flow_items(body) if body.strip() else []
    for key, value in values.items():
        for index, item in enumerate(items):
            found, colon, _old = item.partition(":")
            if colon and found.strip().strip("\"'") == key:
                lead = item[: len(item) - len(item.lstrip())]
                trail = item[len(item.rstrip()):]
                items[index] = f"{lead}{found.strip()}: {_as_yaml(value)}{trail}"
                break
        else:
            if items:
                items[-1] = items[-1].rstrip()
                items.append(f" {key}: {_as_yaml(value)} ")
            else:
                items = [f" {key}: {_as_yaml(value)} "]
    return f"{head}{{{','.join(items)}}}{tail}"


def without_run_limits(text: str, config: PoolConfig, model_set: Sequence[str]) -> str:
    """`text` with `pool.max_run_s`, `pool.best` and `workloads.best` keeping only the models of
    `model_set` (D314, D350) — and, in a workload's, its workloads-only models: a model that
    leaves the shared set takes its limit and its place as a best model with it, in the same write —
    either, for a model the set does not hold, does not load."""
    kept = {m: v for m, v in config.pool.max_run_s.items() if m in model_set}
    if kept != config.pool.max_run_s:
        text = set_values(text, ("pool",), {"max_run_s": kept})
    # So does its place as a best model (D350): a best model the set does not hold does not load.
    best = _best_keeping(config.pool.best, set(model_set))
    if best != config.pool.best:
        text = set_values(text, ("pool",), {"best": best_as_written(best)})
    # A workload's too, but for a model only workloads serve, which was never in the set.
    workloads_only = {name for name, entry in config.catalog.items() if entry.workloads_only}
    theirs = {name: _best_keeping(table, set(model_set) | workloads_only)
              for name, table in config.workloads.best.items()}
    theirs = {name: table for name, table in theirs.items() if table}
    if theirs != config.workloads.best:
        text = set_values(text, ("workloads",), {"best": {name: best_as_written(table)
                                                          for name, table in theirs.items()}})
    return text


def _best_keeping(table: BestModels, models: set[str]) -> BestModels:
    """A best-model table with only the models of `models`, each list in its order (D362)."""
    kept: BestModels = {}
    for kind, by_input in table.items():
        inputs = {}
        for start, entry in by_input.items():
            languages = {language: [m for m in chosen if m in models] for language, chosen in entry.items()}
            languages = {language: chosen for language, chosen in languages.items() if chosen}
            if languages:
                inputs[start] = languages
        if inputs:
            kept[kind] = inputs
    return kept


def remove_key(text: str, path: Sequence[str], key: str) -> str:
    """Delete `key` and everything under it from the block mapping at `path` — a connection
    under `rented.providers` — leaving every other line as it was. Comments around it stay."""
    lines = text.splitlines()
    start, end, indent = 0, len(lines), 0
    for step in path:
        at, first, last = _block_of(lines, step, start, end, indent)
        if lines[at].split(":", 1)[1].split(" #", 1)[0].strip().startswith("{"):
            raise CannotEdit(f"{'.'.join(path)} is written on one line; change it on the Configuration screen")
        start, end, indent = first, last, None
    at, _first, last = _block_of(lines, key, start, end, None)
    while last > at + 1 and (not lines[last - 1].strip() or lines[last - 1].strip().startswith("#")):
        last -= 1
    del lines[at:last]
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def with_connections(text: str, config: PoolConfig) -> str:
    """The file in the connections shape (D129): `rented.provider` and `provider_settings`
    become one `providers:` entry, written where `provider:` was. The first save from the
    Providers screen does this once; a file already in the shape is returned as it is."""
    lines = text.splitlines()
    _, first, last = _block_of(lines, "rented", 0, len(lines), 0)
    child = re.compile(r"^(\s*)(provider|provider_settings|providers)\s*:")
    found = {m.group(2): (n, len(m.group(1))) for n in range(first, last) if (m := child.match(lines[n]))}
    if "providers" in found or "provider" not in found or config.rented is None:
        return text
    indent = found["provider"][1]
    drop: list[tuple[int, int]] = []
    for key in ("provider", "provider_settings"):
        if key not in found:
            continue
        at = found[key][0]
        stop = at + 1
        while stop < last and (not lines[stop].strip() or lines[stop].strip().startswith("#")
                               or len(lines[stop]) - len(lines[stop].lstrip()) > indent):
            stop += 1
        while stop > at + 1 and (not lines[stop - 1].strip() or lines[stop - 1].strip().startswith("#")):
            stop -= 1
        drop.append((at, stop))
    (name, conn), = config.rented.providers.items()
    entry: dict[str, Any] = {"type": conn.type}
    if conn.settings:
        entry["settings"] = dict(conn.settings)
    block = [f"{' ' * indent}providers:", f"{' ' * (indent + 2)}{name}: {_as_yaml(entry)}"]
    at = found["provider"][0]
    # Where `provider:` is once the lines before it are gone: `provider_settings:` may come first.
    at -= sum(stop - begin for begin, stop in drop if stop <= at)
    for begin, stop in sorted(drop, reverse=True):
        del lines[begin:stop]
    lines[at:at] = block
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")
