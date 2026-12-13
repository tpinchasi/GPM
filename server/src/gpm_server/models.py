"""Runtime objects: hosts and workers.

docs/spec/hosts-routing-capacity.md §1.1 and §2. A worker is a first-class object — it belongs
to one host, serves one request at a time, and has its own state and counters.
"""

from __future__ import annotations

import dataclasses
from enum import Enum
from typing import Optional

import httpx

from .catalog import ResolvedVariant


class HostState(str, Enum):
    """The subset of the host state machine a router-only phase can reach.

    `preparing`, `recovering`, `quarantined`, `draining`, `parked` and the rented states arrive
    with the supervisor (phase 2), which is what drives those transitions.
    """

    READY = "ready"
    #: Reachable, but none of its models can be served yet — or, for a host the pool rents or one
    #: whose engine takes a model only by restarting, not every one of them (D277).
    PREPARING = "preparing"
    #: On its way out: it keeps the requests it already has and is given no new ones (D53).
    DRAINING = "draining"
    UNREACHABLE = "unreachable"
    DISABLED = "disabled"


class WorkerState(str, Enum):
    IDLE = "idle"
    BUSY = "busy"
    DISABLED = "disabled"


@dataclasses.dataclass
class Worker:
    worker_id: str
    state: WorkerState = WorkerState.IDLE
    request_id: Optional[str] = None
    served: int = 0
    #: Serving a workload's request on a host the shared workload lent it (D115).
    borrowed: bool = False
    #: The model it is answering, while busy: a host holding several models of one workload
    #: takes at most its share of each (D118).
    model: Optional[str] = None
    #: The workload whose request it is answering, while busy: a reservation counts its own (S19).
    workload: Optional[str] = None
    #: Lent within a reservation (S19): still not the shared workload's load (`borrowed`), but
    #: outside `borrow_share`, which bounds borrowing alone.
    reserved: bool = False

    @property
    def is_idle(self) -> bool:
        return self.state is WorkerState.IDLE


#: Every kind of host the pool rents. An interruptible one can be taken away mid-generation;
#: an on-demand one cannot, and the difference decides how its responses are delivered (D62).
RENTED_KINDS = ("rented-interruptible", "rented-on-demand")


@dataclasses.dataclass
class Host:
    host_id: str
    kind: str
    priority: int
    capabilities: frozenset[str]
    client: httpx.AsyncClient
    workers: list[Worker]
    #: Per logical model, the variants this host could serve, in preference order.
    variants: dict[str, tuple[ResolvedVariant, ...]]
    #: Every tag the pool knows by name, for requests that name a build explicitly.
    literal_variants: dict[str, ResolvedVariant]
    #: tag -> what it accepts besides text, where this host's engine says so (D143). Narrows the
    #: catalog's declaration: the same Ollama files take pictures under one version, not another.
    observed_inputs: dict[str, frozenset[str]] = dataclasses.field(default_factory=dict)
    transport_type: str = "http"
    #: The engine on this machine (D93). A pool may run more than one — a laptop on one, rented
    #: hosts on another — and a request that arrived on a path this host's engine does not serve
    #: must never reach it.
    engine: str = "ollama"
    state: HostState = HostState.UNREACHABLE
    #: Tags the engine reports loaded right now. Empty until the first successful probe.
    resident: frozenset[str] = frozenset()
    #: Tags on the engine's disk, loaded or not; and whether this host may be routed to for a
    #: tag that is on disk but not loaded (the engine then loads it on first use).
    available: frozenset[str] = frozenset()
    residency: str = "pinned"
    #: The builds held otherwise than `residency` says, by tag (D272): one model on demand on a
    #: pinned host, or one pinned on an on-demand host.
    model_residency: dict[str, str] = dataclasses.field(default_factory=dict)
    last_error: Optional[str] = None
    last_probe_at: Optional[float] = None
    #: Counters the router publishes for the supervisor (docs/spec/supervisor.md §1).
    last_request_at: Optional[float] = None
    requests_served: int = 0
    failures: int = 0
    #: The workload this host serves (D115); None is the shared workload.
    workload: Optional[str] = None
    #: Bought for the workload's burst, not its base (S19): answers here are when_full's.
    burst: bool = False
    #: A hosted API's provider said its money has run out (D164): never retried as busy, kept
    #: out of routing until an operator says the money is back. What it said, and when.
    out_of_funds: Optional[str] = None
    out_of_funds_at: Optional[float] = None
    #: The mark above was put there by the supervisor's balance reaching $0 (D188), not by the
    #: provider's answer: it goes when the supervisor clears it.
    out_of_funds_by_balance: bool = False
    #: A hosted API answered busy: not tried again before this moment (its `retry-after`).
    cooling_until: float = 0.0
    #: tag -> why that build is held back while its engine moves to a version that serves it, in
    #: the agent's words (D367): said in the `503` a request for it is answered.
    waiting: dict[str, str] = dataclasses.field(default_factory=dict)

    @property
    def hosted(self) -> bool:
        return self.kind == "hosted"

    @property
    def servable(self) -> frozenset[str]:
        """The tags a request may be routed here for: a pinned build while it is loaded; an
        on-demand one while it is on disk, where the engine loads it on first use — each build as
        its own residency says, else as its host's does (D272)."""
        if not self.model_residency:
            return self.available | self.resident if self.residency == "on_demand" else self.resident
        on_demand = {tag for tag in self.available
                     if self.model_residency.get(tag, self.residency) == "on_demand"}
        return self.resident | on_demand

    def serves(self, model: str) -> bool:
        """Whether a request for `model` may be routed here now: a build of it is servable. A host
        is ready while any of its models is (D277), so being ready no longer says this one is."""
        servable = self.servable
        if any(variant.tag in servable for variant in self.variants.get(model, ())):
            return True
        literal = self.literal_variants.get(model)
        return literal is not None and literal.tag in servable

    def holds_unready(self, model: str) -> bool:
        """Whether this host holds `model` and cannot serve it yet — its build still being fetched
        or loaded there, or failed — while it may serve its others (D277)."""
        return bool(self.variants.get(model)) and not self.serves(model)

    @property
    def busy(self) -> int:
        return sum(1 for w in self.workers if w.state is WorkerState.BUSY)

    @property
    def total_workers(self) -> int:
        return len(self.workers)

    @property
    def load(self) -> float:
        """busy / total — the within-tier tie-break (spec §5)."""
        return self.busy / self.total_workers if self.workers else 1.0

    def idle_worker(self) -> Optional[Worker]:
        return next((w for w in self.workers if w.is_idle), None)
