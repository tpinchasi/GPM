"""Dispatch: eligibility, strict priority tiers, and the first-come-first-served queue.

docs/spec/hosts-routing-capacity.md §5. Dispatch is a pull: a request goes to an idle worker on
the highest-priority eligible tier; if none is idle it queues, and the next worker to free up
takes the oldest request it is eligible for. Priority and queueing are one mechanism.

**A request's workload comes first** (docs/spec/workloads.md §4, D115): it may only reach that
workload's hosts. While a workload has no ready host of its own it may borrow the shared
workload's — never while a shared request is queued, and never more than its share of the shared
ready workers at once. The moment one of its own hosts is ready, borrowing stops.
"""

from __future__ import annotations

import asyncio
import dataclasses
import math
import time
from typing import Any, Callable, Optional

from ..catalog import ResolvedVariant, Traits, select_variant
from ..models import Host, HostState, Worker, WorkerState

#: The plan's word for each kind of the operator's own machine (S19).
_SOURCE_OF = {"local": "local", "fixed-remote": "fixed"}


@dataclasses.dataclass(frozen=True)
class Need:
    model: str
    wants_schema: bool = False
    runtime_class_pin: Optional[str] = None
    #: The host that last answered this request's session (D244): chosen where it is among the
    #: machines the request would be given to and has a free worker; otherwise load decides.
    prefer_host: Optional[str] = None
    #: Engines that can serve the path this request arrived on (D93). Empty means "any" — which
    #: is every pool running one engine, and is what this meant before pools could run two.
    #: A request on an engine's own API must never reach a host running a different engine: the
    #: path is not there, and the host would answer 404 to a request the pool called eligible.
    engines: frozenset[str] = frozenset()
    #: The workload the request is for (D115); None is the shared workload.
    workload: Optional[str] = None
    #: Whether it may be served on a shared host while its workload has none ready, and the
    #: share of the shared workload's ready workers all borrowers together may hold.
    may_borrow: bool = False
    borrow_share: float = 0.0
    #: The most answers of this model one host of the workload takes at once, where the host
    #: holds several of its models (D118) — a fixed share of the card, so no model starves
    #: another and each stays within its target. None: no such limit (one model, or shared).
    cap: Optional[int] = None
    #: What the request asks for, and what it carries besides text (D142, D143).
    kind: str = "chat"
    inputs: frozenset[str] = frozenset()
    #: When this request may go to a hosted API (S11, D165): a monotonic moment — after it has
    #: waited its burst's `after_s` for a machine — or None, never (no hosted burst, no budget).
    hosted_after: Optional[float] = None
    #: Holds the request's worst case against its budget for a hosted build, or returns None
    #: where it does not fit (D166). Called under the dispatch lock.
    reserve: Optional[Callable[[Host, ResolvedVariant], Optional[Any]]] = None
    #: A serving plan's stop-gap (S19, D198). Which host kinds it may borrow (None: any of the
    #: shared workload's); whether it borrows even though the workload has a ready host of its
    #: own for the model — a replacement being prepared; and until_ready's sources in order, by
    #: type, which rank borrowed machines and a hosted API after the workload's own hosts. Empty:
    #: no plan, and machines are ranked by their tier alone, as always.
    borrow_kinds: Optional[frozenset[str]] = None
    borrow_while_ready: bool = False
    order: tuple[str, ...] = ()
    #: The need as it is now, where it can change while the request waits — a serving plan's
    #: gap opening or ending. Called under the dispatch lock: cheap, and never blocking.
    again: Optional[Callable[["Need"], "Need"]] = None
    #: What the request's options keep it off (S19, D201): `hosted` — every hosted API; `rented`
    #: — every rented machine, the workload's own included. Removed here, where every attempt,
    #: retry and failover chooses, so nothing passes around them.
    kept_off: frozenset[str] = frozenset()
    #: A serving plan's hosted sources' `providers` (S19): the hosted hosts it may use now, or
    #: None — any. And its hold, told whether no machine could serve the request at all (then a
    #: source's wait is not waited, D165's rule); `reserve` is the same with that false.
    hosted_ids: Optional[frozenset[str]] = None
    #: The order the plan's `providers` list them in: tried first to last, before load decides.
    hosted_order: tuple[str, ...] = ()
    #: Every later moment a plan's hosted source may take the request (each source's own wait):
    #: the request looks again at each, not only at the first (`hosted_after`).
    hosted_moments: tuple[float, ...] = ()
    #: Workers of the operator's own machines reserved for this workload now, by host kind,
    #: scaled to what is ready (S19, §14.2): taken before a waiting shared request and beyond
    #: `borrow_share`. Those of `steady_kinds` are where it runs, its own hosts in all but name;
    #: the others serve its stop-gap while it covers.
    reserved: tuple[tuple[str, int], ...] = ()
    #: A plan's rules in force keep this request off its workload's rented burst hosts (S19).
    no_burst: bool = False
    steady_kinds: frozenset[str] = frozenset()
    reserve_now: Optional[Callable[[Host, ResolvedVariant, bool], Optional[Any]]] = None
    #: Substitute models (S19, D202): (model, the monotonic moment it may answer), in order. A
    #: request that has waited past one's moment with no worker of its own model free goes to a
    #: worker of it — through the same eligible hosts its options and plan allow.
    substitutes: tuple[tuple[str, float], ...] = ()


@dataclasses.dataclass(frozen=True)
class Assignment:
    host: Host
    worker: Worker
    variant: ResolvedVariant
    #: Served on a host the shared workload lent (D115).
    borrowed: bool = False
    #: How many answers the host was serving once this one was given it — the concurrency its
    #: latency is measured at, read under the dispatch lock where it cannot move (D115).
    concurrency: int = 1
    #: Of those, how many were of the same model (D118).
    model_concurrency: int = 1
    #: What is held against a budget for a hosted answer (D166), settled when it ends.
    hold: Optional[Any] = None
    #: The model asked for, where a substitute answers (D202), and the substitute that did; None
    #: where its own model answers.
    substituted_for: Optional[str] = None
    substituted_model: Optional[str] = None


class NoReadyHost(Exception):
    """Nothing in the pool is answering."""


class NoEligibleHost(Exception):
    """Hosts are ready, but none can serve this particular request."""


class QueueTimeout(Exception):
    """Eligible workers exist but stayed busy past the queue limit."""


class BudgetSpent(Exception):
    """Only a hosted API could serve this request now, and its budget has no room for it."""


class Dispatcher:
    def __init__(self, hosts: list[Host]):
        self.hosts = hosts
        self._condition = asyncio.Condition()
        #: Requests waiting for a worker, by request id: what each needs and which hosts it has
        #: already failed on. A borrower never takes a shared worker a queued shared request could
        #: use — the shared workload's own requests come first (D115). An entry is removed when
        #: its request **leaves** `acquire`, never merely when it is woken: a woken waiter has not
        #: yet re-taken the lock, and a request arriving meanwhile must still see it queued.
        self._waiting: dict[str, tuple[Need, frozenset[str]]] = {}
        #: What each build does and takes, from the router's own configuration (D143); set by
        #: the router's state on every configuration it loads. None: everything is chat.
        self.traits: Optional[Traits] = None

    def variant_for(self, host: Host, need: Need) -> Optional[ResolvedVariant]:
        variants = host.variants.get(need.model)
        if variants is None:
            literal = host.literal_variants.get(need.model)
            if literal is None:
                return None
            variants = (literal,)
        return select_variant(
            variants,
            host.servable,
            wants_schema=need.wants_schema,
            runtime_class_pin=need.runtime_class_pin,
            kind=need.kind,
            inputs=need.inputs,
            traits=self.traits,
            observed=host.observed_inputs,
        )

    def eligible(self, need: Need, exclude: frozenset[str] = frozenset()) -> list[tuple[Host, ResolvedVariant]]:
        own: list[tuple[Host, ResolvedVariant]] = []
        shared: list[tuple[Host, ResolvedVariant]] = []
        reserved: list[tuple[Host, ResolvedVariant]] = []
        for host in self.hosts:
            if host.state is not HostState.READY or host.host_id in exclude:
                continue
            if host.hosted and (need.hosted_after is None or need.reserve is None or host.out_of_funds is not None):
                continue  # only within a hosted burst, and never a provider out of money
            if need.engines and host.engine not in need.engines:
                continue
            if host.hosted and "hosted" in need.kept_off:
                continue
            if need.no_burst and host.burst and host.workload == need.workload:
                continue  # a burst host its plan's rules keep this request off
            if host.hosted and need.hosted_ids is not None and host.host_id not in need.hosted_ids:
                continue  # a hosted API none of the plan's sources in force names
            if host.kind.startswith("rented") and "rented" in need.kept_off:
                continue
            # A hosted API is the pool's, and every workload with a hosted burst reaches it on its
            # own budget — never as borrowing (D165).
            if not host.hosted and host.workload != need.workload and not (need.workload is not None and host.workload is None):
                continue  # another workload's host: never
            if not host.hosted and host.workload is None and need.workload is not None and host.kind in dict(need.reserved):
                variant = self.variant_for(host, need)
                if variant is None:
                    continue
                if host.kind in need.steady_kinds:
                    own.append((host, variant))  # where it runs (S19)
                elif any(s == "shared" or _SOURCE_OF.get(host.kind) == s for s in need.order):
                    reserved.append((host, variant))  # its stop-gap's reserved workers, while it covers
                elif need.may_borrow and (need.borrow_kinds is None or host.kind in need.borrow_kinds):
                    shared.append((host, variant))
                continue
            if (need.borrow_kinds is not None and not host.hosted and host.workload != need.workload
                    and host.kind not in need.borrow_kinds):
                continue  # a shared machine of a kind the plan's stop-gap does not name
            variant = self.variant_for(host, need)
            if variant is None:
                continue
            (own if host.workload == need.workload or host.hosted else shared).append((host, variant))
        if need.workload is not None and need.may_borrow and (need.borrow_while_ready or not self.ready_for(need)):
            return own + reserved + shared
        return own + reserved

    @staticmethod
    def rank(host: Host, need: Need) -> int:
        """Where a host stands in a plan's order (S19): the workload's own hosts first, then
        until_ready's sources as the plan lists them, then anything else (a when_full hosted API).
        Without a plan every host ranks the same, and the tiers alone decide, as always."""
        if not need.order or host.workload == need.workload and not host.hosted:
            return 0
        if not host.hosted and host.workload is None and host.kind in need.steady_kinds:
            return 0  # steady on the operator's machines: its own
        for index, source in enumerate(need.order, start=1):
            if source == "hosted" and host.hosted:
                return index
            if not host.hosted and (source == "shared" or (source == "local" and host.kind == "local")
                                    or (source == "fixed" and host.kind == "fixed-remote")):
                return index
        return len(need.order) + 1

    def has_ready_host(self, workload: Optional[str]) -> bool:
        return any(h.workload == workload and h.state is HostState.READY for h in self.hosts)

    def ready_for(self, need: Need) -> bool:
        """Is a host of the request's own workload ready that holds its model? For the shared
        workload, any ready host of it, as always. For a workload, per model (D118): with its
        models apart, one group may be serving while another still comes up, and a request for
        the second is waiting for its hosts — not ineligible on the first group's."""
        if need.workload is None:
            return self.has_ready_host(None)
        if need.steady_kinds:
            # Steady on the operator's machines (S19): those are its hosts.
            # Serving the model, not merely holding it: a machine of the operator's is ready while
            # any of its models is (D277), and one still fetching this one is not its host yet.
            return any(
                h.workload is None and h.kind in need.steady_kinds and h.state is HostState.READY
                and h.serves(need.model)
                for h in self.hosts
            )
        # Holds the model at all — not "can serve this request": a ready host that lacks the
        # schema or runtime class asked for makes the request ineligible, not the workload
        # unready (app contract: `no_eligible_host`).
        return any(
            h.workload == need.workload and h.state is HostState.READY
            and (need.model in h.variants or need.model in h.literal_variants)
            for h in self.hosts
        )

    @staticmethod
    def busy_with(host: Host, model: str) -> int:
        return sum(1 for w in host.workers if w.state is WorkerState.BUSY and w.model == model)

    def lent_workers(self) -> int:
        """Shared workers serving a borrower right now."""
        return sum(
            1 for h in self.hosts if h.workload is None and not h.hosted
            for w in h.workers if w.borrowed and not w.reserved and w.state is WorkerState.BUSY
        )

    def borrow_limit(self, share: float) -> int:
        """How many shared workers borrowers may hold at once: the share of the shared ready
        workers, rounded down — at least one, where there is any."""
        ready = sum(h.total_workers for h in self.hosts
                    if h.workload is None and not h.hosted and h.state is HostState.READY)
        return max(1, math.floor(share * ready)) if ready and share > 0 else 0

    def _shared_request_wants(self, host: Host) -> bool:
        """Is a queued shared request one this host could serve?"""
        for waiting, exclude in self._waiting.values():
            if waiting.workload is not None or host.host_id in exclude:
                continue
            if waiting.engines and host.engine not in waiting.engines:
                continue
            if self.variant_for(host, waiting) is not None:
                return True
        return False

    def reserved_in_use(self, workload: Optional[str], kind: str) -> int:
        """Workers of the shared workload's hosts of `kind` busy with this workload's requests."""
        return sum(1 for h in self.hosts if h.workload is None and h.kind == kind
                   for w in h.workers if not w.is_idle and w.workload == workload)

    def _reservation_waits(self, host: Host) -> bool:
        """Is a queued workload request waiting for a worker reserved for it on this host's kind?"""
        for waiting, exclude in self._waiting.values():
            if waiting.workload is None or host.host_id in exclude:
                continue
            reserved = dict(waiting.reserved).get(host.kind, 0)
            if not reserved or self.reserved_in_use(waiting.workload, host.kind) >= reserved:
                continue
            if waiting.engines and host.engine not in waiting.engines:
                continue
            if host.kind not in waiting.steady_kinds and not any(
                    s == "shared" or _SOURCE_OF.get(host.kind) == s for s in waiting.order):
                continue  # a reservation its stop-gap does not use now
            if self.variant_for(host, waiting) is not None:
                return True
        return False

    def _may_take(self, host: Host, need: Need) -> bool:
        if host.hosted:
            return True
        if need.workload is None and host.workload is None:
            # The shared workload's own request — after a workload's request waiting for a worker
            # reserved for it (S19): shared requests use reserved workers only while left idle.
            return not self._reservation_waits(host)
        if host.workload == need.workload:
            return True
        reserved = dict(need.reserved).get(host.kind, 0)
        if reserved and self.reserved_in_use(need.workload, host.kind) < reserved:
            return True  # within its reservation: ahead of shared requests, beyond borrow_share
        if host.kind in need.steady_kinds:
            return False  # where it runs, at most what is reserved for it
        # Borrowing: after the shared workload's own requests, and within the share — which is
        # for every borrower together, not each workload's own (D115).
        if self._shared_request_wants(host):
            return False
        return self.lent_workers() < self.borrow_limit(need.borrow_share)

    def knows_model(self, name: str, workload: Optional[str] = None) -> bool:
        """Does any host of this workload know the name? A workload's hosts say nothing to the
        shared workload's requests: an app key must not learn another workload's model exists."""
        return any(
            name in host.variants or name in host.literal_variants
            for host in self.hosts if host.workload == workload
        )

    @staticmethod
    def _substitute_needs(need: Need) -> list[tuple[Need, float]]:
        """The need of each substitute model (D202): the request's own, for that model — the same
        options, sources, kind and inputs — never itself substituted, and with no per-model cap."""
        # A session's host is its model's, never a substitute's (D244).
        return [(dataclasses.replace(need, model=model, substitutes=(), again=None, cap=None, prefer_host=None), moment)
                for model, moment in need.substitutes]

    async def acquire(
        self,
        need: Need,
        *,
        request_id: str,
        deadline: float,
        exclude: frozenset[str] = frozenset(),
    ) -> Assignment:
        async with self._condition:
            try:
                while True:
                    if need.again is not None:
                        need = need.again(need)
                    candidates = self.eligible(need, exclude)
                    substitutes = [(sub, self.eligible(sub, exclude), moment)
                                   for sub, moment in self._substitute_needs(need)]
                    if not candidates and not any(found for _, found, _ in substitutes):
                        # Judged within the request's own workload: a workload with no ready host
                        # is not "ready but ineligible" because the shared hosts are up, and the
                        # other way round. A workload's request is judged by its own model's hosts.
                        if need.workload is not None and not self.ready_for(need):
                            raise NoReadyHost()
                        if self.has_ready_host(need.workload) or (need.steady_kinds and self.ready_for(need)):
                            raise NoEligibleHost()
                        raise NoReadyHost()

                    assignment = self._take_idle(candidates, request_id, need) if candidates else None
                    if assignment is not None:
                        return assignment
                    now = time.monotonic()
                    for sub, found, moment in substitutes:
                        if found and now >= moment:
                            taken = self._take_idle(found, request_id, sub)
                            if taken is not None:
                                return dataclasses.replace(taken, substituted_for=need.model, substituted_model=sub.model)
                    # Every way left is a hosted API whose budget is spent — its own model's and
                    # each substitute's alike: said at once, as before substitutes (D166).
                    ways = [(found, n) for found, n in ([(candidates, need)]
                                                         + [(found, sub) for sub, found, _ in substitutes]) if found]
                    if ways and all(self._only_hosted_and_unaffordable(found, n) for found, n in ways):
                        raise BudgetSpent()

                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise QueueTimeout()
                    # A request that may spill to a hosted API wakes when it may (D165), not only
                    # when a machine's worker frees.
                    wait = remaining
                    # ... and when a substitute may answer (D202).
                    later_subs = [moment - now for _, found, moment in substitutes if found and moment > now]
                    if later_subs:
                        wait = min(wait, min(later_subs) + 0.01)
                    # ... for its own model's hosted APIs and each substitute's alike.
                    for found, n in [(candidates, need)] + [(found, sub) for sub, found, _ in substitutes]:
                        if n.hosted_after is not None and any(h.hosted for h, _ in found):
                            now = time.monotonic()
                            # ... and when a busy provider's `retry-after` is over.
                            moments = [n.hosted_after, *n.hosted_moments] + [
                                h.cooling_until for h, _ in found if h.hosted]
                            later = [moment - now for moment in moments if moment > now]
                            if later:
                                wait = min(wait, min(later) + 0.01)
                    self._waiting[request_id] = (need, exclude)
                    try:
                        # Waiters re-acquire the condition lock in the order they began waiting,
                        # so the oldest eligible request takes the freed worker.
                        await asyncio.wait_for(self._condition.wait(), timeout=wait)
                    except asyncio.TimeoutError:
                        if wait < remaining:
                            continue  # the moment to spill: look again
                        raise QueueTimeout() from None
            finally:
                # Leaving — served, refused, timed out or cancelled with its client. A shared
                # request leaving may be the one a borrower was yielding to: wake them to look.
                left = self._waiting.pop(request_id, None)
                if left is not None and (left[0].workload is None or left[0].reserved):
                    # ... or a workload request a shared one held off a reserved worker for.
                    self._condition.notify_all()

    def _take_idle(
        self, candidates: list[tuple[Host, ResolvedVariant]], request_id: str, need: Optional[Need] = None
    ) -> Optional[Assignment]:
        need = need or Need(model="")
        # Hardware first (D165): a hosted API only once the request has waited its burst's
        # `after_s` — or at once where no machine could serve it at all.
        machines = any(not h.hosted for h, _ in candidates)
        now = time.monotonic()
        spill = need.hosted_after is not None and (not machines or now >= need.hosted_after)
        # A provider that answered busy is not free until its `retry-after` is over.
        candidates = [(h, v) for h, v in candidates if not (h.hosted and h.cooling_until > now)]
        # A plan's `providers` order ranks hosted APIs before their configured priority does (S19).
        listed = {host_id: i for i, host_id in enumerate(need.hosted_order)}

        def listed_at(host: Host) -> int:
            return listed.get(host.host_id, len(listed)) if host.hosted and listed else 0

        for rank, at, priority in sorted({(self.rank(host, need), listed_at(host), host.priority)
                                          for host, _ in candidates}):
            tier = [
                (h, v) for h, v in candidates
                if h.priority == priority and self.rank(h, need) == rank and listed_at(h) == at
                and h.idle_worker() is not None and self._may_take(h, need)
                # A host holding several of the workload's models takes its share of each, and a
                # request past its model's share waits for one to finish — never refused (D118).
                and not (need.cap is not None and h.workload == need.workload
                         and self.busy_with(h, need.model) >= need.cap)
            ]
            # Machines first within a tier too; a hosted API only when spilling, and only one
            # whose budget holds the request's worst case (D166).
            hold = None
            machines_here = [(h, v) for h, v in tier if not h.hosted]
            if machines_here:
                tier = machines_here
            else:
                affordable = []
                for host, variant in (sorted(tier, key=lambda pair: (pair[0].load, pair[0].host_id)) if spill else []):
                    if need.reserve_now is not None:
                        hold = need.reserve_now(host, variant, not machines)
                    else:
                        hold = need.reserve(host, variant) if need.reserve is not None else None
                    if hold is not None:
                        affordable = [(host, variant)]
                        break
                tier = affordable
            if not tier:
                continue
            # Among equals, the machine that last answered the request's session, where it is one of
            # them (D244); else the least loaded. A hosted API is no machine: its tier is its own.
            host, variant = min(tier, key=lambda pair: (not (machines_here and pair[0].host_id == need.prefer_host),
                                                        pair[0].load, pair[0].host_id))
            worker = host.idle_worker()
            assert worker is not None
            worker.state = WorkerState.BUSY
            worker.request_id = request_id
            worker.borrowed = host.workload != need.workload and not host.hosted
            # Within its reservation (S19): beyond borrow_share, and not borrowing in the log.
            worker.reserved = worker.borrowed and self.reserved_in_use(need.workload, host.kind) < dict(
                need.reserved).get(host.kind, 0)
            worker.model = need.model
            worker.workload = need.workload
            return Assignment(
                host=host, worker=worker, variant=variant, borrowed=worker.borrowed and not worker.reserved,
                concurrency=host.busy,
                model_concurrency=self.busy_with(host, need.model), hold=hold,
            )
        return None

    @staticmethod
    def _only_hosted_and_unaffordable(candidates: list[tuple[Host, ResolvedVariant]], need: Need) -> bool:
        """No machine could serve this request, a hosted API has a free worker, and none of them
        fits its budget: waiting would not help, so it is said now."""
        if any(not h.hosted for h, _ in candidates) or need.reserve is None:
            return False
        now = time.monotonic()
        idle = [(h, v) for h, v in candidates if h.idle_worker() is not None and h.cooling_until <= now]
        return bool(idle)

    async def release(self, assignment: Assignment) -> None:
        async with self._condition:
            worker = assignment.worker
            worker.state = WorkerState.IDLE
            worker.request_id = None
            worker.borrowed = False
            worker.reserved = False
            worker.model = None
            worker.workload = None
            worker.served += 1
            self._condition.notify_all()

    async def wake(self) -> None:
        """Called when host state changes, so queued requests re-check eligibility."""
        async with self._condition:
            self._condition.notify_all()

    async def update(self, mutate: Callable[[], None]) -> None:
        """Change the host list under the dispatch lock, then wake anything queued.

        The published table can add, remove or re-state a host at any moment; doing it here
        means a request is never choosing between hosts while the list is half-rewritten.
        """
        async with self._condition:
            mutate()
            self._condition.notify_all()
