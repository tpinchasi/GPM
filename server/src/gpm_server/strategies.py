"""Strategies: pure functions of (market, hosts, lease, configuration) → decision.

docs/spec/plugin-interfaces.md §3. No I/O, no clock, no randomness of their own — everything
they need arrives as arguments, and everything they decide is returned **with the numbers that
produced it**. That is what makes them unit-testable and explainable.

They are advisory. The supervisor clamps every bid to both ceilings and re-checks every cap
*after* a strategy returns, so a faulty or hostile strategy cannot spend past the limits.
"""

from __future__ import annotations

import dataclasses
import math
import re
import statistics
from typing import Any, Optional, Sequence

from .config import (
    CUDA_DRIVER_FLOORS,
    BiddingConfig,
    EngineImage,
    OfferPolicy,
    ScaleConfig,
    TeardownConfig,
    cuda_major,
)
from .providers.base import Offer


@dataclasses.dataclass(frozen=True)
class Demand:
    """What a lease wants, against what the pool already has."""

    wanted_workers: int
    ready_workers_higher_tiers: int
    rented_workers: int
    overflow_since: Optional[float] = None
    #: Seconds the overflow has persisted, as measured by the caller.
    overflow_age_s: float = 0.0
    hosts_pending: int = 0
    rented_hosts: int = 0
    #: Where one-at-a-time is held per profile (D213): the profile the next machine would be
    #: bought as, whose hosts on their way `hosts_pending` counts, and the workers every host on
    #: its way will bring, which the overflow already counts as covered.
    pending_profile: Optional[str] = None
    workers_on_their_way: int = 0

    @property
    def overflow(self) -> int:
        return max(0, self.wanted_workers - self.ready_workers_higher_tiers - self.rented_workers
                   - self.workers_on_their_way)


@dataclasses.dataclass(frozen=True)
class LeaseView:
    """The spending authority a decision is made under."""

    lease_id: str
    allow_rent: bool
    hours_left: float
    dollars_left: float
    #: The lease's own all-in ceiling per host-hour, if it tightened the pool's (D108).
    max_all_in_hourly: Optional[float] = None


@dataclasses.dataclass(frozen=True)
class RentDecision:
    rent: bool
    count: int
    reasons: list[str]


@dataclasses.dataclass(frozen=True)
class Bid:
    hourly: float
    reasons: list[str]


@dataclasses.dataclass(frozen=True)
class EvictionDecision:
    action: str  # "rebid" | "replace" | "destroy"
    bid: Optional[float]
    reasons: list[str]


@dataclasses.dataclass(frozen=True)
class TeardownAction:
    host_id: str
    action: str  # "drain" | "park" | "destroy"
    reasons: list[str]


@dataclasses.dataclass(frozen=True)
class HostView:
    """What tear-down and eviction need to know about a rented host."""

    host_id: str
    priority: int
    busy_workers: int
    total_workers: int
    idle_seconds: float
    bid_hourly: float
    machine_id: Optional[str] = None
    hours_held: float = 0.0


@dataclasses.dataclass(frozen=True)
class Load:
    """What the traffic is actually asking of the pool right now (D66).

    Measured by the router on the request path's edges, never asked of a client: a client that
    sizes itself to the capacity it can see never builds a queue, so saturation is watched
    beside the queue rather than instead of it.
    """

    busy_workers: int
    ready_workers: int
    #: Requests that waited, or were refused for waiting, in the window.
    waiting: int

    def wanted(self, target_utilisation: float) -> int:
        """How many workers this load would like, to sit at the target rather than at full."""
        return math.ceil((self.busy_workers + self.waiting) / max(0.01, target_utilisation))

    @property
    def saturated(self) -> bool:
        return self.ready_workers > 0 and self.busy_workers >= self.ready_workers

    @property
    def present(self) -> bool:
        """Is the pool being asked for more than it is giving?"""
        return self.waiting > 0 or self.saturated


@dataclasses.dataclass(frozen=True)
class RampDecision:
    """How many hosts this round asks for, and why."""

    hosts: int
    reasons: list[str]


def decide_ramp(
    *,
    round_size: int,
    load_present: bool,
    previous_round_landed: bool,
    since_last_round_s: float,
    hosts_pending: int,
    cfg,
) -> RampDecision:
    """The next round of a ramp: one, then a multiple, then a multiple again (D66).

    Waiting for the previous round to land is what separates this from multiplying on a timer:
    a host takes minutes to become ready, and doubling before it has helped buys capacity the
    last round was about to supply.
    """
    if not load_present:
        return RampDecision(0, ["the load that started this ramp is gone"])
    if hosts_pending > 0 and not previous_round_landed:
        return RampDecision(0, [f"{hosts_pending} host(s) from the last round still coming up"])
    if round_size and since_last_round_s < cfg.ramp_backoff_s:
        return RampDecision(
            0,
            [f"the last round landed {since_last_round_s:.0f}s ago, inside the "
             f"{cfg.ramp_backoff_s:.0f}s the ramp waits before growing"],
        )
    if round_size <= 0:
        return RampDecision(1, ["load has held: the first round of the ramp is one host"])
    grown = min(cfg.max_round, max(1, int(round_size * cfg.ramp_factor)))
    return RampDecision(
        grown,
        [f"load is still there after a round of {round_size}; this round asks for {grown}"],
    )


@dataclasses.dataclass(frozen=True)
class WorkerReading:
    """One host's measured behaviour over the last window, for deciding its worker count.

    Everything here is written by the router on the request path's edges, or read from the
    host's own agent — nothing is asked of the engine to produce it.
    """

    host_id: str
    #: How many requests it is given at once now, and the most its engine could run.
    workers: int
    launch_workers: int
    busy_workers: int
    #: Requests waiting anywhere in the pool: raising a host that nobody is queuing for buys
    #: nothing.
    waiting: int
    #: Tokens a second across everything it served in the window, and in the window before it.
    throughput: Optional[float] = None
    throughput_before: Optional[float] = None
    #: Its median service time for the model it served most, and the pool's for the same model.
    service_s: Optional[float] = None
    pool_service_s: Optional[float] = None
    #: True when a model the pool requires was seen to leave memory — the engine ran out of it.
    evicted_a_model: bool = False
    #: What the last change to this host was, so a step is judged against its own evidence.
    last_change: int = 0


@dataclasses.dataclass(frozen=True)
class WorkerDecision:
    host_id: str
    workers: int
    reasons: list[str]

    @property
    def changed(self) -> bool:
        return bool(self.reasons)


def decide_workers(reading: WorkerReading, cfg) -> WorkerDecision:
    """How many requests this host should be given at once (D67, D68).

    Down on evidence that it is struggling; up on evidence that it paid. A host starts at its
    profile's number — six where none matches — and climbs from there, bounded by what its
    engine was actually launched to run, because a worker the engine cannot serve is a queue
    slot pretending to be capacity.
    """
    workers = reading.workers
    at_most = max(1, reading.launch_workers)

    # Evidence that this host is struggling. Any of it settles the pass: a host being asked to
    # do less is never also a candidate for doing more, even when it cannot go lower.
    struggling: Optional[str] = None
    if reading.evicted_a_model:
        struggling = f"a model the pool requires left memory at {workers} workers"
    elif (
        reading.service_s is not None
        and reading.pool_service_s
        and reading.service_s > reading.pool_service_s * cfg.slow_host_factor
    ):
        struggling = (
            f"its {reading.service_s:.1f}s is over {cfg.slow_host_factor:g}x the pool's "
            f"{reading.pool_service_s:.1f}s for the same model"
        )
    elif (
        reading.last_change > 0
        and reading.throughput is not None
        and reading.throughput_before
        and reading.throughput < reading.throughput_before * (1 + cfg.min_gain)
    ):
        struggling = (
            f"the last step up did not pay: {reading.throughput:.0f} tokens/s against "
            f"{reading.throughput_before:.0f} before it"
        )

    if struggling is not None:
        if workers <= 1:
            # Already at the floor. A host that cannot be given less and still struggles is a
            # machine not worth keeping — which is the tear-down's decision, not this one.
            return WorkerDecision(reading.host_id, workers, [])
        return WorkerDecision(reading.host_id, workers - 1, [struggling])

    # Up, and only on evidence: full, with work actually waiting, and inside what the engine
    # was launched to run.
    if workers >= at_most or reading.busy_workers < workers or reading.waiting <= 0:
        return WorkerDecision(reading.host_id, workers, [])
    return WorkerDecision(
        reading.host_id, workers + 1,
        [f"every worker busy with {reading.waiting} waiting, and the last step up paid"],
    )


# --- a host that is bad value (D75) ---


@dataclasses.dataclass(frozen=True)
class ValueReading:
    """What one ready host costs for the work it does, over the last window (D75)."""

    host_id: str
    #: The model it served most: hosts are compared only with others serving the same one, since
    #: a larger model is slower everywhere and that does not make its host bad value.
    model: str
    #: What it costs an hour, all-in.
    hourly: float
    #: Tokens a second while it was serving in the window, and how many answers that rests on.
    throughput: Optional[float]
    requests: int
    #: Since when it has been found far worse than the others, while it still is; None if not.
    bad_since: Optional[float] = None
    #: False while its worker count is still moving, or it became ready only lately: a host that
    #: runs fewer answers at once serves fewer tokens a second, and the controller may yet raise
    #: it. Such a host is a yardstick for the others, and is not judged itself.
    settled: bool = True
    #: Hosts are compared only within one kind: the same model for the same demand — a workload
    #: sending long prompts for short answers serves fewer tokens a second on any machine.
    kind: str = ""


@dataclasses.dataclass(frozen=True)
class ValueVerdict:
    host_id: str
    #: Far worse than the others now.
    worse: bool
    #: Worse for long enough: to be given up.
    replace: bool
    #: Its cost per unit of work over the others' median, where both are known.
    ratio: Optional[float]
    reasons: tuple[str, ...]


def busy_seconds(spans: Sequence[tuple[float, float]]) -> float:
    """How long a host had at least one answer in hand, from each answer's (start, end).

    Value is judged on the tokens a second a host serves *while serving*: over the whole window
    it would read how much traffic the router happened to give it, so a host idle half the
    window — or ready only for its last minutes — would look like bad value (D75)."""
    total, reach = 0.0, None
    for start, end in sorted(spans):
        if reach is None or start > reach:
            total += end - start
            reach = end
        elif end > reach:
            total += end - reach
            reach = end
    return total


def _per_million_tokens(hourly: float, throughput: float) -> float:
    return hourly / (throughput * 3600) * 1e6


def judge_value(readings: Sequence[ValueReading], cfg, now: float) -> list[ValueVerdict]:
    """Which hosts cost far more per unit of work than the rest (D75).

    Cost per unit of work is what a host costs an hour over the tokens a second it serves —
    counted in work, not in slots, because a host with six slow workers is exactly the machine
    this is for. Each is compared with the **median of the other hosts serving the same model**:
    the pool's own yardstick, so a dear market has no bad host, only dear hosts; and without the
    host itself in it, so two hosts are enough to tell one from the other. A host is judged only
    on `replace_min_requests` answers or more, and given up only once it has stayed worse than
    `replace_above_factor` times that median for `replace_after_s`.
    """
    def cost(r: ValueReading) -> Optional[float]:
        if not r.throughput or r.throughput <= 0 or r.requests < cfg.replace_min_requests:
            return None
        return _per_million_tokens(r.hourly, r.throughput)

    known = {r.host_id: cost(r) for r in readings}
    verdicts = []
    for r in readings:
        mine = known[r.host_id]
        others = [known[o.host_id] for o in readings
                  if o.host_id != r.host_id and (o.kind, o.model) == (r.kind, r.model) and known[o.host_id] is not None]
        if mine is None or not others or not r.settled:
            verdicts.append(ValueVerdict(r.host_id, False, False, None, ()))
            continue
        median = statistics.median(others)
        ratio = mine / median if median > 0 else None
        worse = ratio is not None and ratio > cfg.replace_above_factor
        if not worse:
            verdicts.append(ValueVerdict(r.host_id, False, False, ratio, ()))
            continue
        said = (f"${mine:.2f} per million tokens of {r.model}, {ratio:.1f}x the ${median:.2f} the other "
                f"{len(others)} host(s) serving it cost — over the {cfg.replace_above_factor:g}x the pool gives up at")
        lasted = now - r.bad_since if r.bad_since is not None else 0.0
        replace = r.bad_since is not None and lasted >= cfg.replace_after_s
        verdicts.append(ValueVerdict(
            r.host_id, True, replace, ratio,
            (said + (f", for {lasted / 60:.0f} minutes" if replace else ""),)))
    return verdicts


# --- when to rent, and how many (spec §5) ---


def decide_rent(demand: Demand, lease: Optional[LeaseView], cfg: ScaleConfig, offer_workers: int) -> RentDecision:
    reasons: list[str] = []
    if lease is None:
        return RentDecision(False, 0, ["no lease is open, so nothing may be rented"])
    if not lease.allow_rent:
        return RentDecision(False, 0, [f"lease {lease.lease_id} does not allow renting"])
    if demand.overflow <= 0:
        return RentDecision(
            False,
            0,
            [f"no overflow: {demand.wanted_workers} wanted, "
             f"{demand.ready_workers_higher_tiers + demand.rented_workers} already available"
             + (f" and {demand.workers_on_their_way} on their way" if demand.workers_on_their_way else "")],
        )
    if demand.overflow_age_s < cfg.scale_up_after_s:
        return RentDecision(
            False,
            0,
            [f"overflow has persisted {demand.overflow_age_s:.0f}s, below "
             f"{cfg.scale_up_after_s:.0f}s — a short burst is not worth a model download"],
        )
    if lease.hours_left < cfg.min_useful_hours:
        return RentDecision(
            False,
            0,
            [f"lease has {lease.hours_left:.2f}h left, below the {cfg.min_useful_hours}h a new "
             "host needs to be worth starting"],
        )
    if cfg.one_at_a_time and demand.hosts_pending > 0:
        if demand.pending_profile is not None:
            return RentDecision(
                False, 0, [f"{demand.hosts_pending} host of profile {demand.pending_profile} already on "
                           "its way; one at a time per profile"]
            )
        return RentDecision(
            False, 0, [f"{demand.hosts_pending} host already on its way; one at a time"]
        )

    count = max(1, math.ceil(demand.overflow / max(1, offer_workers)))
    if cfg.one_at_a_time:
        count = 1
    reasons.append(
        f"overflow {demand.overflow} workers for {demand.overflow_age_s:.0f}s; "
        f"renting {count} host(s) of {offer_workers} workers"
    )
    return RentDecision(True, count, reasons)


def _asked_words(requests: int, jobs: int) -> str:
    said = []
    if requests:
        said.append(f"{requests} request{'s' if requests != 1 else ''} refused in the last minute")
    if jobs:
        said.append(f"{jobs} clip job{'s' if jobs != 1 else ''} queued")
    return " and ".join(said) or "nothing asked"


def decide_rent_for_model(
    model: str,
    requests: int,
    jobs: int,
    lease: Optional[LeaseView],
    cfg: ScaleConfig,
    *,
    on_its_way: int,
    rented_workers: int,
    lease_workers: int,
) -> RentDecision:
    """Whether the shared lease rents one machine now for a model of the set no ready machine
    serves (D315): what asks for it is `requests` refused `machine_starting` in the last minute and
    `jobs` clip jobs queued for it.

    At once, with no persistence window: the overflow's window is there because a queue may drain
    by itself, and nothing drains here — no machine can answer the model until one is bought. One
    machine at a time for the model: one on its way will serve it. Never past the lease's
    `workers`, counted over the machines it rents — the operator's own cannot serve the model, so
    they do not use the lease up. The supervisor re-checks every cap after this returns.

    Its reasons are what it does or why not, then what asked: the first does not change with every request
    counted, so it is what is said once.
    """
    asked = f"{_asked_words(requests, jobs)} for {model}, which no ready machine serves"
    if requests <= 0 and jobs <= 0:
        return RentDecision(False, 0, [f"nothing asks for {model}"])
    if lease is None:
        return RentDecision(False, 0, ["no lease is open, so nothing may be rented", asked])
    if not lease.allow_rent:
        return RentDecision(False, 0, [f"lease {lease.lease_id} does not allow renting", asked])
    if on_its_way > 0:
        return RentDecision(False, 0, [f"a machine for {model} is already on its way; one at a time", asked])
    if rented_workers >= lease_workers:
        return RentDecision(False, 0, [
            f"the lease's {lease_workers} worker{'s' if lease_workers != 1 else ''} "
            f"{'are' if lease_workers != 1 else 'is'} all rented ({rented_workers})", asked])
    if lease.hours_left < cfg.min_useful_hours:
        return RentDecision(False, 0, [f"lease has {lease.hours_left:.2f}h left, below the {cfg.min_useful_hours}h "
                                       "a new host needs to be worth starting", asked])
    return RentDecision(True, 1, [f"renting one machine for {model} now", asked])


# --- which offers are acceptable, and in what order (spec §6.1) ---


def driver_below(reported: Optional[str], floor: str) -> Optional[bool]:
    """Is `reported` below `floor`? None when it cannot be told from a version string.

    Compared part by part as numbers, so "595.84" is above "550" and "9.1" is above "9". A
    provider that reports something unparseable is not guessed at: the caller decides what an
    unknown driver is worth, and an unknown one is not treated as a pass.
    """
    def parts(text: Optional[str]) -> Optional[tuple[int, ...]]:
        if not text:
            return None
        found = re.findall(r"\d+", str(text))
        return tuple(int(n) for n in found) if found else None

    got, want = parts(reported), parts(floor)
    if got is None or want is None:
        return None
    width = max(len(got), len(want))
    return got + (0,) * (width - len(got)) < want + (0,) * (width - len(want))


def cuda_for_driver(floor: Optional[str]) -> Optional[str]:
    """The least CUDA version, "major.0", that every NVIDIA driver at or above `floor` is known to
    run beneath — so a machine whose driver runs that CUDA or later runs a driver at or above
    `floor` — or None where no CUDA major the pool knows is (D339).

    A driver runs CUDA M.0 and later of that major from the least driver of M on
    (`CUDA_DRIVER_FLOORS`, NVIDIA's own figures), so the answer is the least known major whose
    least driver is not below `floor`. By whole majors, never finer: a floor between two majors'
    least drivers (`550`, for a CUDA 12.9 image) is held to the next major (13.0) — stricter than
    the floor, never looser. A floor above every major's least driver has none, and a machine that
    says no driver is not matched to it.
    """
    if not floor:
        return None
    for major in sorted(CUDA_DRIVER_FLOORS):
        if driver_below(CUDA_DRIVER_FLOORS[major], floor) is False:
            return f"{major}.0"
    return None


def meets_driver_floor(offer: Offer, floor: str) -> Optional[bool]:
    """Does this machine run a driver at or above `floor`? None where it cannot be told.

    By the driver its offer reports, where it reports one (D81). Where it reports none, by the CUDA
    version its offer says it runs (D339): the newest its driver runs, or — from a provider
    that places a machine by CUDA version — the least it would be placed at, the machine then being
    created held to it. That CUDA meets the floor where it is at or above `cuda_for_driver(floor)`.
    """
    below = driver_below(offer.driver_version, floor)
    if below is not None:
        return not below
    if offer.driver_version is None and offer.cuda_version is not None and offer.accelerator == "cuda":
        least = cuda_for_driver(floor)
        if least is None:
            return False
        return driver_below(offer.cuda_version, least) is False
    return None


def image_for(offer: Offer, images: Sequence[EngineImage]) -> Optional[EngineImage]:
    """The first build this machine's driver can run, or None if it can run none (D92).

    Listed newest first, so "first that fits" is also "best that fits". A machine whose driver
    the provider does not report is judged by the CUDA version its offer says it runs, where it
    says one (D339, `meets_driver_floor`); one that says neither is **not** given the
    benefit of the doubt: the same reasoning as the driver floor itself (D81), where an unknown
    driver on an 80GB card turned out to be an engine quietly serving from the processor at an
    accelerator's price.
    """
    for candidate in images:
        if meets_driver_floor(offer, candidate.min_driver) is True:
            return candidate
    return None


def _cuda_refusal(offer: Offer, least: str) -> Optional[str]:
    """Why this machine is not known to run CUDA `least`, in fixed words, or None (D301).

    A driver the offer reports is held to the least driver of that CUDA major — NVIDIA's own
    minor-version rule, the floor the agent's sets carry. A machine whose driver is not reported is
    held to the CUDA version its offer says it runs. One that says neither is refused, as an unknown
    driver is (D81): a card whose driver is older than its libraries sits idle at its price.
    """
    floor = CUDA_DRIVER_FLOORS[cuda_major(least)]
    below = driver_below(offer.driver_version, floor)
    if below is True:
        return f"driver {offer.driver_version} runs no CUDA {least}, which needs {floor} or later"
    if below is False:
        return None
    if offer.cuda_version is not None:
        if driver_below(offer.cuda_version, least) is False:
            return None
        return f"this machine runs CUDA {offer.cuda_version}, below the {least} required"
    return f"this machine says neither its driver nor the CUDA it runs, and CUDA {least} is required"


def _driver_refusal(offer: Offer, policy: OfferPolicy) -> Optional[str]:
    """Why this machine's driver is below its maker's floor, in fixed words, or None (D81,
    D309). A driver's number is its maker's own, so each maker's cards are held to their
    maker's floor alone: AMD's (`rocm`) to `min_rocm_driver_version`, every other offer to
    `min_driver_version`, NVIDIA's numbering — never one maker's number against the other's. A
    machine that does not say its driver is refused where its maker's floor is set: an unknown
    driver is not a pass — unless, on NVIDIA's cards, its offer says the CUDA version it runs, which
    tells the driver (`meets_driver_floor`, D339)."""
    amd = offer.accelerator == "rocm"
    floor = policy.min_rocm_driver_version if amd else policy.min_driver_version
    if floor is None:
        return None
    on = " on AMD's cards" if amd else ""
    below = driver_below(offer.driver_version, floor)
    if below is True:
        return (f"driver: {offer.driver_version} below the {floor} this engine image needs{on} — the card "
                "would sit idle while the CPU serves")
    if below is None and offer.driver_version is None:
        if offer.accelerator == "cuda" and offer.cuda_version is not None:
            # NVIDIA's driver, said by the CUDA it runs where the offer says no driver (D339).
            if meets_driver_floor(offer, floor):
                return None
            least = cuda_for_driver(floor)
            return (f"driver: this machine says no driver and runs CUDA {offer.cuda_version}, and {floor} is required"
                    + (f" — CUDA {least} or later" if least else
                       ", above the least driver of every CUDA version the pool knows"))
        return f"driver: this machine does not say, and {floor} is required{on}"
    return None


def accelerator_refusal(offer: Offer, applied: Sequence[str]) -> Optional[str]:
    """Why this machine's cards are not of a platform the list applied allows (D301, D303), or
    None: another maker's card runs none of the engine's libraries, and one whose maker the
    provider does not say is not guessed. Said by the list applied — the operator's, or narrowed
    to the engine's — never as the engine's own. The same words wherever it is refused: in a
    search's hard filters, and again where a machine's image is chosen."""
    allowed = applied[0] if len(applied) == 1 else f"one of {', '.join(applied)}"
    if not applied:
        return ("accelerator: none is allowed — the search's accelerators share none with the "
                "engine's platforms")
    if offer.accelerator is None:
        return f"accelerator: this machine does not say who made its cards, and {allowed} is required"
    if offer.accelerator not in applied:
        return f"accelerator: {offer.accelerator}, not {allowed}"
    return None


def country_refusal(country: Optional[str], policy: OfferPolicy) -> Optional[str]:
    """Why a machine in this country may not be rented (D392), or None. One whose provider does not
    say its country is refused wherever a limit is set: a place not known is not an allowed one. The
    same words for an offer, for the machine it became, and for one whose provider moved it."""
    if policy.allows_country(country):
        return None
    if policy.allowed_countries is not None:
        limit = f"only {', '.join(policy.allowed_countries)} {'is' if len(policy.allowed_countries) == 1 else 'are'} allowed"
    else:
        limit = f"{', '.join(policy.excluded_countries or ())} {'is' if len(policy.excluded_countries or ()) == 1 else 'are'} excluded"
    if country is None:
        return f"country: the provider does not say which country this machine is in, and {limit}"
    return f"country: {country}, and {limit}"


def reject_reasons(offer: Offer, policy: OfferPolicy, model_set_gb: float = 0.0) -> list[str]:
    """Hard filters. **Never relaxed unattended** — an empty result means stay paused."""
    # Each reason is "<filter>: <what happened>". The filter name is stable, so the console
    # can count rejections by filter; the rest carries the numbers.
    reasons: list[str] = []
    if offer.gpu_memory_gb < policy.min_gpu_memory_gb:
        reasons.append(
            f"gpu memory: {offer.gpu_memory_gb}GB below the {policy.min_gpu_memory_gb}GB minimum"
        )
    if policy.gpus_multiple_of > 1 and (offer.gpus < policy.gpus_multiple_of or offer.gpus % policy.gpus_multiple_of):
        reasons.append(
            f"cards: {offer.gpus} is not a whole number of groups of {policy.gpus_multiple_of}, "
            f"which each model is split across"
        )
    if offer.disk_gb < policy.min_disk_gb:
        reasons.append(
            f"disk: {offer.disk_gb:g}GB below the {policy.min_disk_gb:g}GB this pool rents a host with"
        )
    if policy.max_all_in_hourly is not None and offer.all_in_hourly > policy.max_all_in_hourly:
        reasons.append(
            f"all-in ceiling: ${offer.all_in_hourly:.3f}/h above ${policy.max_all_in_hourly:.3f}"
        )
    if policy.max_all_in_per_gpu is not None and offer.gpus:
        per_gpu = offer.all_in_hourly / offer.gpus
        if per_gpu > policy.max_all_in_per_gpu:
            reasons.append(
                f"per-GPU ceiling: ${per_gpu:.3f}/h per card "
                f"({offer.gpus}x ${offer.all_in_hourly:.3f}) above ${policy.max_all_in_per_gpu:.3f}"
            )
    if policy.max_download_per_gb is not None and offer.download_per_gb > policy.max_download_per_gb:
        reasons.append(
            f"download price: ${offer.download_per_gb:.4f}/GB above "
            f"${policy.max_download_per_gb:.4f}"
        )
    if offer.download_mbps < policy.min_download_mbps:
        reasons.append(
            f"download speed: {offer.download_mbps:.0f}Mbps below the "
            f"{policy.min_download_mbps:.0f}Mbps minimum"
        )
    if offer.reliability < policy.min_reliability:
        reasons.append(
            f"reliability: {offer.reliability:.3f} below the {policy.min_reliability:.3f} minimum"
        )
    refused = _driver_refusal(offer, policy)
    if refused:
        reasons.append(refused)
    if policy.accelerators is not None:
        refused = accelerator_refusal(offer, policy.accelerators)
        if refused:
            reasons.append(refused)
    if policy.min_cuda_version is not None:
        refused = _cuda_refusal(offer, policy.min_cuda_version)
        if refused:
            reasons.append(f"cuda: {refused}")
    if policy.min_compute_capability is not None:
        # Unknown is refused as an unknown driver is (D81): a card below the floor has no kernels in
        # the engine's libraries, and the agent refuses it only after the machine bills.
        if offer.compute_capability is None:
            reasons.append(
                f"compute capability: this card does not say its compute capability, and "
                f"{policy.min_compute_capability} is required"
            )
        elif driver_below(offer.compute_capability, policy.min_compute_capability) is not False:
            reasons.append(
                f"compute capability: {offer.compute_capability} below the {policy.min_compute_capability} "
                "the engine's builds need"
            )
    if policy.whole_cards and offer.card_slice:
        reasons.append(
            "cards: a slice of a card (MIG), and the engine runs on a whole one — its memory read on "
            "a slice is not known to be the slice's"
        )
    if policy.max_gpus is not None and offer.gpus > policy.max_gpus:
        reasons.append(
            f"cards: {offer.gpus}, more than the {policy.max_gpus} the engine runs on — the rest would be "
            "paid for and never used"
        )
    if policy.min_ram_gb:
        # Unknown is refused: a clip's frames are held in the machine's memory beside the card, and
        # the server refuses a clip that does not fit only after the machine bills.
        if offer.ram_gb is None:
            reasons.append(
                f"machine memory: this machine does not say its memory, and {policy.min_ram_gb:g}GB is required"
            )
        elif offer.ram_gb < policy.min_ram_gb:
            reasons.append(f"machine memory: {offer.ram_gb:g}GB, below the {policy.min_ram_gb:g}GB minimum")
    if policy.verified_only and not offer.verified:
        reasons.append("verification: the provider has not verified this machine")
    refused = country_refusal(offer.country, policy)
    if refused:
        reasons.append(refused)
    if offer.machine_id in policy.avoid_machines:
        reasons.append(f"avoid list: machine {offer.machine_id} is on it")
    excluded = next(
        (name for name in policy.exclude_hardware if name.lower() in offer.hardware.lower()), None
    )
    if excluded is not None:
        reasons.append(f"excluded hardware: {offer.hardware!r} matches {excluded!r}")
    if model_set_gb and policy.min_disk_gb < model_set_gb:
        # The disk rented is the disk searched for (D108), so this is about the search, not
        # the machine — and it is said on every offer, because none of them would do.
        reasons.append(
            f"disk: the {policy.min_disk_gb:g}GB this pool rents a host with cannot hold the "
            f"models it would be bought for ({model_set_gb:.1f}GB)"
        )
    return reasons


def filter_name(reason: str) -> str:
    return reason.split(":", 1)[0]


def score(offer: Offer, bid_hourly: float, hours: float, model_set_gb: float) -> float:
    """Throughput proxy per run-dollar, where run-dollars include the model download
    amortised over the hours the lease expects to use it (spec §6.1)."""
    download = offer.download_per_gb * model_set_gb
    run_dollars = (bid_hourly + offer.storage_hourly) * max(hours, 0.01) + download
    if run_dollars <= 0:
        return 0.0
    return offer.throughput_proxy / run_dollars


def rank_offers(
    offers: Sequence[Offer],
    policy: OfferPolicy,
    bidding: BiddingConfig,
    hours: float,
    model_set_gb: float,
    history: Optional[dict[str, Any]] = None,
    history_cfg: Optional[Any] = None,
) -> tuple[list[tuple[Offer, float]], dict[str, list[str]]]:
    """Returns the acceptable offers best-first, and why each rejected one was rejected.

    Where a machine has a record with this pool, that record moves its score — up for one that
    has served well here, down for one that has not (D69). It never *admits* an offer the hard
    filters rejected, and never rejects one they accepted: it only changes the order.
    """
    accepted: list[tuple[Offer, float]] = []
    rejected: dict[str, list[str]] = {}
    for offer in offers:
        reasons = reject_reasons(offer, policy, model_set_gb)
        if reasons:
            rejected[offer.offer_id] = reasons
            continue
        bid = price_bid(offer, bidding, policy)
        if bid.hourly <= 0:
            rejected[offer.offer_id] = ["bid: " + bid.reasons[-1]]
            continue
        points = score(offer, bid.hourly, hours, model_set_gb)
        if history_cfg is not None:
            from .history import adjustment

            factor, _why = adjustment((history or {}).get(offer.machine_id), history_cfg)
            points *= factor
        accepted.append((offer, points))
    accepted.sort(key=lambda pair: (-pair[1], pair[0].offer_id))
    return accepted, rejected


def history_note(offer: Offer, history: Optional[dict[str, Any]], history_cfg: Optional[Any]) -> Optional[str]:
    """Why this machine's record moved its score, in one line — or None if it did not."""
    if history_cfg is None:
        return None
    from .history import adjustment

    factor, why = adjustment((history or {}).get(offer.machine_id), history_cfg)
    if why is None:
        return None
    direction = "better" if factor > 1 else "worse"
    return f"scored {direction} on its record here: {why}"


# --- how much to bid (spec §6.1) ---


def all_in_ceiling(offer: Offer, policy: OfferPolicy, lease_ceiling: Optional[float] = None) -> tuple[float, str]:
    """The most this host may cost per hour, all-in, and which rule set it (D108).

    One number the operator searched with — `max_all_in_hourly` — tightened by the per-card
    ceiling on a multi-card machine (D85) and by the lease's own, where either is set.
    """
    ceilings = []
    if policy.max_all_in_hourly is not None:
        ceilings.append((policy.max_all_in_hourly, f"the ${policy.max_all_in_hourly:.3f}/h all-in maximum"))
    if policy.max_all_in_per_gpu is not None and offer.gpus:
        per_host = policy.max_all_in_per_gpu * offer.gpus
        ceilings.append((per_host, f"the ${policy.max_all_in_per_gpu:.3f}/h per-card maximum x {offer.gpus}"))
    if lease_ceiling is not None:
        ceilings.append((lease_ceiling, f"the lease's ${lease_ceiling:.3f}/h all-in maximum"))
    if not ceilings:
        # Refused at load wherever the pool rents; a policy without one bids nothing.
        return 0.0, "no all-in maximum is set"
    return min(ceilings)


def price_bid(
    offer: Offer, cfg: BiddingConfig, policy: OfferPolicy, lease_ceiling: Optional[float] = None,
) -> Bid:
    """`floor_plus_premium`: the market floor plus an **absolute** premium, stopping where the
    host's all-in price reaches the search's maximum (D108).

    A multiplier is wrong here — floors span an order of magnitude or more, so any fixed
    multiple is either free or wasteful. The bid is the machine's price alone; the host is
    billed that plus its storage, so the bid may rise to the maximum less the storage.
    """
    ceiling, which = all_in_ceiling(offer, policy, lease_ceiling)
    if not offer.interruptible:
        # Nothing to bid: the price is fixed and the host cannot be outbid. A ceiling it
        # exceeds is a refusal, never a clamp — offering less does not rent it (D52).
        price = offer.all_in_hourly
        reasons = [f"on-demand at ${price:.3f}/h all-in — a fixed price, not a bid; it cannot be outbid"]
        if price > ceiling:
            reasons.append(f"above {which}, and a fixed price cannot be lowered to meet it")
            return Bid(hourly=0.0, reasons=reasons)
        return Bid(hourly=round(price, 4), reasons=reasons)

    if not offer.bidding:
        # A spot price: the provider's, paid as listed. Nothing to bid, so no premium, and a
        # ceiling it passes is a refusal, not a clamp (D132).
        price = offer.min_bid_hourly
        reasons = [f"spot at ${price:.3f}/h — the provider's price, not a bid; it can be taken away"]
        if price + offer.storage_hourly > ceiling:
            reasons.append(f"above {which} with ${offer.storage_hourly:.3f}/h of storage, and a spot price "
                           "cannot be lowered to meet it")
            return Bid(hourly=0.0, reasons=reasons)
        return Bid(hourly=round(price, 4), reasons=reasons)

    reasons = [f"floor ${offer.min_bid_hourly:.3f} + premium ${cfg.premium:.3f}"]
    bid = offer.min_bid_hourly + cfg.premium

    most = ceiling - offer.storage_hourly
    if bid > most:
        reasons.append(
            f"clamped to ${most:.3f}: {which}, less ${offer.storage_hourly:.3f}/h of storage"
        )
        bid = most

    if offer.on_demand_hourly:
        crossover = cfg.on_demand_crossover * offer.on_demand_hourly
        if bid > crossover:
            reasons.append(
                f"clamped to {cfg.on_demand_crossover:g}x the on-demand price "
                f"(${crossover:.3f}) — past it an interruptible host carries the eviction risk "
                "without the discount"
            )
            bid = crossover

    if bid < offer.min_bid_hourly:
        # Below the floor nothing wins. That is a refusal, not a bid: the interruptible price
        # of this machine is not far enough under its on-demand price to be worth the risk.
        reasons.append(
            f"${bid:.3f} is below the floor ${offer.min_bid_hourly:.3f}, so no bid is placed"
        )
        return Bid(hourly=0.0, reasons=reasons)

    return Bid(hourly=round(bid, 4), reasons=reasons)


# --- on eviction: re-bid in place, or replace (spec §6.2) ---


def decide_eviction(
    host: HostView,
    same_machine_offer: Optional[Offer],
    best_alternative: Optional[Offer],
    lease: Optional[LeaseView],
    cfg: BiddingConfig,
    policy: OfferPolicy,
    not_wanted: Optional[str] = None,
) -> EvictionDecision:
    """Outbid: win the machine back if a bid within the ceilings can, and otherwise let it go
    (D109). The machine already holds the disk and the models it was prepared with; a bid that
    wins it back is worth more than anything a new rental could give sooner. Whether that bid
    won is judged after it is placed — the supervisor releases a host its re-bid did not bring
    back. `not_wanted`: why the machine is not to be won back at any price (D396)."""
    if lease is None or not lease.allow_rent:
        return EvictionDecision(
            "destroy", None, ["no lease allows renting, so the host is not replaced"]
        )

    reasons: list[str] = []
    if not_wanted is not None:
        reasons.append(f"not won back: {not_wanted}")
    elif same_machine_offer is None:
        reasons.append("the machine's price could not be read, so there is nothing to bid against")
    else:
        rebid = price_bid(same_machine_offer, cfg, policy, lease.max_all_in_hourly)
        if rebid.hourly > 0:
            return EvictionDecision(
                "rebid", rebid.hourly,
                [f"re-bid ${rebid.hourly:.3f}/h to win the machine back"] + rebid.reasons,
            )
        # Every step of the bid, not only the last: "below the floor" alone does not say which
        # ceiling held the bid down. Found live: an eviction read "$0.982 is below the floor
        # $1.200" and the operator was told the lease was the cause — it was the on-demand
        # crossover, in the step this dropped.
        reasons.append("it cannot be won back within the ceilings: " + "; ".join(rebid.reasons))

    if best_alternative is None:
        return EvictionDecision(
            "destroy", None, reasons + ["no acceptable alternative offer; stopping billing"]
        )
    # Replacing is not this decision's to do: a released host is its lease's missing capacity,
    # and renting for it is the ordinary acquire path (spec §6.2) — which a prepared host's
    # lease, closing with it, never takes. So this names what is on offer, not a rental.
    return EvictionDecision(
        "replace", None, reasons + [f"the best other offer is machine {best_alternative.machine_id}"]
    )


# --- who goes, and park or destroy (spec §9) ---


def decide_teardown(
    hosts: Sequence[HostView],
    demand: Demand,
    lease: Optional[LeaseView],
    cfg: TeardownConfig,
    lease_open: bool,
) -> list[TeardownAction]:
    """Idle time, not the hourly rate, dominates cost — so idleness is checked first."""
    actions: list[TeardownAction] = []
    idle_limit_s = cfg.idle_minutes * 60

    for host in sorted(hosts, key=lambda h: (-h.priority, -h.bid_hourly, h.busy_workers)):
        if lease is None or not lease_open:
            actions.append(
                TeardownAction(host.host_id, "destroy", ["no lease is open; rented hosts are released"])
            )
            continue
        if lease.dollars_left <= 0:
            actions.append(
                TeardownAction(host.host_id, "destroy", ["the lease's dollar cap is spent"])
            )
            continue
        if host.idle_seconds >= cfg.destroy_after_minutes * 60:
            actions.append(
                TeardownAction(
                    host.host_id,
                    "destroy",
                    [f"idle {host.idle_seconds / 60:.1f} min, past the {cfg.destroy_after_minutes:g} min limit"],
                )
            )
            continue
        if host.idle_seconds >= idle_limit_s:
            action = "park" if cfg.park_when_idle else "destroy"
            actions.append(
                TeardownAction(
                    host.host_id,
                    action,
                    [f"idle {host.idle_seconds / 60:.1f} min, past the {cfg.idle_minutes} min limit"],
                )
            )
            continue
        if demand.overflow <= 0 and demand.overflow_age_s == 0:
            actions.append(
                TeardownAction(
                    host.host_id,
                    "park" if cfg.park_when_idle else "destroy",
                    ["the overflow this host was rented for is gone"],
                )
            )

    return actions
