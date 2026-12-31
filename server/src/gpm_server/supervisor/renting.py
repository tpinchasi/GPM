"""Renting: the only part of the pool that can spend money.

docs/spec/supervisor.md §3–§6 and §9. Order within a pass is strict: **release what should not
exist → recover what is broken → acquire what is missing**, and acquisition is refused when any
cap would be crossed.

Every decision a strategy returns is re-checked here. The strategies are advisory; the caps are
not.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import math
import re
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional, Sequence

from gpm_agent import volume as model_volume

from .. import agentpkg, download_speed, history, hub_access, video_jobs
from .. import workloads as workload_math
from ..architectures import refusal_words
from ..config import (
    COUNTRY_LIMITS,
    CUDA_DRIVER_FLOORS,
    PLATFORM_CAPABILITIES,
    TEXT_TO_VIDEO,
    BiddingConfig,
    OfferPolicy,
    PoolConfig,
    RentedConfig,
    TransportConfig,
    builds_accelerators,
    engine_platform_image,
    engine_platforms_said,
    no_set_words,
    platform_image_apart,
    platform_image_suffix,
    platforms_left,
    platforms_without_a_set,
    rented_capabilities_of,
    rented_platforms,
)
from ..countries import expanded
from ..deadman import heartbeat_command, onstart_script
from ..directory import (
    build_memory_bytes,
    build_memory_gb,
    machine_platform,
    record_measurements,
    rented_platform,
    with_memory_figures,
)
from ..engines import get_engine
from ..engines.base import PullResult
from ..engines.trained import container_start_line, weights_directory
from ..history import adjustment as history_adjustment
from ..hub_access import HubAccess, TokenNeed
from ..hubbuilds import DEFAULT_HUB
from ..hubbuilds import hub_url as hub_endpoint
from ..ledger import EventLog, Lease, LeaseRefused, LeaseStore, SpendLedger
from ..providers.base import (
    BidLost,
    ConnectionInfo,
    Instance,
    InstanceSpec,
    InstanceState,
    InstanceStatus,
    LandedElsewhere,
    Offer,
    OfferGone,
    OfferQuery,
    Provider,
    ProviderError,
    ProviderRateLimited,
    VolumeSpec,
    redacted,
)
from ..sizing import (
    Needs,
    agent_floor_gb,
    agent_install_gb,
    clip_memory_gb,
    needs_for,
    placed_on_disk,
    pytorch_needs_for,
)
from ..stats import MEASURED_ROWS
from ..strategies import (
    Demand,
    HostView,
    LeaseView,
    Load,
    accelerator_refusal,
    all_in_ceiling,
    country_refusal,
    cuda_for_driver,
    decide_eviction,
    decide_ramp,
    decide_rent,
    decide_rent_for_model,
    decide_teardown,
    driver_below,
    filter_name,
    image_for,
    price_bid,
    rank_offers,
)
from ..transports import SshTunnel, build_ssh_exec_command, run_command
from ..workload_store import Volume, WorkloadStore, group_key
from . import agents, hostagent

log = logging.getLogger("gpm.renting")

#: The most of a provider's own words kept with an event or a log line.
PROVIDER_WORDS_MAX = 300

#: The platforms whose cards the agent pins an Ollama server to one each (D190, D329), and by what.
PIN_VARIABLES = {"cuda": "CUDA_VISIBLE_DEVICES", "rocm": "ROCR_VISIBLE_DEVICES"}


def provider_words(status: InstanceStatus) -> Optional[str]:
    """What the provider said about an instance, made safe to keep: one line of printable text,
    bounded. A provider's message may be relayed from the machine's own operator, whom the pool
    does not trust (T7) — a line break in it would forge a log line, an escape sequence would
    reach the terminal reading the log. A plug-in without its own words gives its `detail`."""
    text = status.reported or status.detail
    if not text:
        return None
    printable = "".join(c if c.isprintable() else " " for c in str(text))
    one_line = " ".join(printable.split())
    if len(one_line) > PROVIDER_WORDS_MAX:
        one_line = one_line[:PROVIDER_WORDS_MAX - 1] + "…"
    return one_line or None


#: Docker's own words for an image download, as a provider relays them (D209): a layer being tried
#: again, and a layer done. Only these are read; anything else a provider says leaves the clock alone.
_PULL_RETRYING = re.compile(r"\bRetrying in \d+ seconds?\b")
_LAYER_DONE = ("Pull complete", "Already exists", "Download complete")
def example_key(example: Optional[Mapping[str, Any]]) -> str:
    """What a failed image's record names a build's example input by (D331): its hash, as
    written out with sorted keys — '' for none — so a corrected example is tried afresh."""
    if example is None:
        return ""
    written = json.dumps(example, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(written.encode()).hexdigest()[:16]


#: Docker's words for an image its registry will not give, as a provider relays them (D331):
#: not there, not to this login, or no manifest for the machine's platform. The image's, by digest —
#: never a machine's link, which `_PULL_RETRYING` reads.
_IMAGE_REFUSED = re.compile(
    r"manifest unknown|manifest for \S+ not found|pull access denied|repository does not exist"
    r"|requested access to the resource is denied|unauthorized: authentication required"
    r"|no matching manifest for linux/amd64", re.I)


class PullTooSlow(Exception):
    """Raised from inside a download's progress report to stop it: the machine's link is far
    below what its offer advertised, and every minute of waiting is billed."""


@dataclasses.dataclass
class RentedHost:
    host_id: str
    instance: Instance
    offer: Offer
    bid_hourly: float
    lease_id: str
    created_at: float = dataclasses.field(default_factory=time.time)
    state: str = "scheduling"
    dial_url: Optional[str] = None
    estimated_spend: float = 0.0
    reported_spend: float = 0.0
    connection: Optional[ConnectionInfo] = None
    #: The models this host was bought to serve (D94). With the set spread across hosts and an
    #: engine that holds one model per process, that is a single model, chosen when the machine
    #: was bought from whatever the pool was shortest of. Empty means the whole rented set, which
    #: is what every host meant before the pool could buy one per model.
    models: tuple[str, ...] = ()
    #: The model profile it was bought as, and the build of each model that profile named
    #: (D111). Empty for a host bought without profiles: its builds are the catalog's first.
    profile: Optional[str] = None
    builds: dict[str, str] = dataclasses.field(default_factory=dict)
    #: The image it was started from, where this pool started it — kept in its published record, so
    #: a restarted supervisor reads it from the machine's record (not known for one rented before).
    image: Optional[str] = None
    #: How many cards each copy of its models spans (D114), fixed when it was bought: the
    #: machine was searched for that many, and every relaunch must ask for the same.
    cards_per_copy: int = 1
    #: The workload it was bought for (D115); None is the shared workload.
    workload: Optional[str] = None
    #: Bought beyond its workload's base, for a burst (D165): paid within the burst's own budget,
    #: given up first, and never counted towards the hosts the workload keeps.
    burst: bool = False
    #: The volume it was created with, and where its models came from: "volume" (copied from its
    #: workload's model volume, D139), "sibling" (copied from a ready host of its workload), or
    #: "hub" (D116).
    volume_id: Optional[str] = None
    models_source: str = "hub"
    #: Whether what its agent said about its volume has been taken in (D139): once per host.
    volume_reported: bool = False
    #: Since when it has been far worse value than the hosts serving the same model (D75).
    bad_value_since: Optional[float] = None
    #: When its worker count last changed: value is judged only on a count that has settled (D75).
    workers_changed_at: Optional[float] = None
    copy_state: Optional[str] = None
    copy_task: Optional[asyncio.Task] = dataclasses.field(default=None, repr=False, compare=False)
    copy_started_at: Optional[float] = None
    #: The disk it was rented with — the search's minimum, raised to what its models need.
    disk_gb: Optional[float] = None
    ready_at: Optional[float] = None
    #: Its time to ready is in the event log (`host_ready`), once per rental: not again when a
    #: restart adopts it ready.
    ready_recorded: bool = False
    parked_at: Optional[float] = None
    #: Spend settled for its current lease, and from when the rate has run since (see estimate).
    accrued: float = 0.0
    accrued_at: Optional[float] = None
    #: What the provider had reported for this instance when it joined its current lease: that
    #: much was another lease's.
    charges_base: float = 0.0
    #: The provider's whole figure for it when last read, and its estimate for its current lease
    #: then — None until its figure is read on this lease (`move_to_lease`).
    reported_spend_total: float = 0.0
    charges_read_estimate: Optional[float] = None
    #: The agent the pool installed here, if any, and what it reported. A host without one is
    #: prepared the way it always was (D63).
    agent: Optional[hostagent.RentedAgent] = None
    agent_facts: Optional[dict] = None
    #: The same, kept while the agent does not answer: what is on its disk is still there.
    last_facts: Optional[dict] = None
    agent_models: Optional[dict] = None
    #: Whether its agent was given the hub's read-only token, `{"given": bool, "why": words}` (D395)
    #: — None where it fetches nothing from the hub that may need one, or has no agent yet.
    hub_token: Optional[dict] = None
    #: How often, and when last, its working agent was to be put on again with that token (D395):
    #: counted apart from `agent_attempts`, which is of a host that has none.
    token_tries: int = 0
    token_tried_at: Optional[float] = None
    #: Why the last such try failed, and the builds it does without that were said (`Fleet.set_aside`).
    token_failed: Optional[str] = None
    aside_said: set[str] = dataclasses.field(default_factory=set)
    #: How many times in a row its agent did not answer as the machine was prepared through it.
    agent_silent: int = 0
    #: Why its card counts as having slowed itself down, while it does (D396).
    card_slowed: Optional[str] = None
    #: For an engine that loads by being restarted (D97): the models on disk the last time the
    #: pool asked for that restart, and when. One ask per set of downloaded models — a restart
    #: takes minutes, and asking again every pass would only ever interrupt it.
    restarted_for: Optional[frozenset] = None
    restart_asked_at: Optional[float] = None
    #: Whether the pool has asked this host's agent to start its Ollama again, now that the agent's
    #: launcher is on the machine, as one server per card (D190). Once per host: what the launcher
    #: chose is in the agent's facts afterwards, and a host adopted with them is not asked again.
    per_card_asked: bool = False
    #: How often, and when last, its engine was started again because the router in front of its
    #: servers per card was found not running (D190): a few times, apart.
    per_card_recoveries: int = 0
    per_card_recovered_at: Optional[float] = None
    #: When the pool last re-bid for this host and asked the provider to start it again. While
    #: that start is in flight the instance still reads "stopped", and read as a fresh
    #: eviction the pool bids against itself (D106).
    rebid_at: Optional[float] = None
    restart_task: Optional[asyncio.Task] = dataclasses.field(default=None, repr=False, compare=False)
    #: True once this host's agent has answered a heartbeat, so an operator can see the verb
    #: working before the ssh beat beside it is retired.
    agent_beats: bool = False
    #: What this host's engine was launched to run at once. A change up to it is the pool
    #: using slots the engine already has; past it, the engine has to be relaunched (D68).
    launch_workers: int = 0
    #: Which way this host's count last moved, so a step is judged against its own evidence.
    last_worker_change: int = 0
    #: True when a model the pool requires was seen to leave this host's memory.
    lost_a_model: bool = False
    #: The engine this machine was rented to run, and the port it listens on — fixed when it
    #: was bought. The pool's rented engine can be switched while hosts are running (D98), and
    #: a machine started for one engine does not become the other: it keeps being dialled,
    #: prepared and restarted as what it is. Empty for a row from before this was recorded.
    engine: str = ""
    engine_port: int = 0
    #: The accelerator platform this machine was rented as (D303) — the one its offer said its
    #: cards run — fixed when it was bought: what its builds are resolved against, beside
    #: `rented.capabilities`' own labels. Empty on a host rented before this was recorded, whose
    #: builds stay resolved against `rented.capabilities` as typed, as they were when its disk and
    #: card were sized — a release never changes the builds of a machine already paid for.
    platform: str = ""
    agent_detail: Optional[str] = None
    #: Why its preparation over its engine's own API failed, in the engine's words: what its release
    #: is counted by, beside other machines of its demand (D313). Never a download found
    #: too slow (`found_too_slow`): that is the machine's own link, and it is avoided instead.
    failed_preparing: Optional[str] = None
    found_too_slow: bool = False
    #: Its failure counted for its demand already: a release reached twice counts once.
    failure_counted: bool = False
    #: A rented container machine's server shown to serve (D331): `/v1/models` lists a
    #: model and, where its build gives one, its example input was answered. Until then, when it was
    #: last asked and what it said.
    serving_proven: bool = False
    serving_asked_at: Optional[float] = None
    serving_said: str = ""

    @property
    def connection_name(self) -> str:
        """The provider connection it was rented through (D129) — not `connection`, which is how
        the pool reaches the machine."""
        return self.offer.connection
    #: How many times the pool has tried to put an agent here, so it stops trying.
    agent_attempts: int = 0
    #: When the agent was last tried on a host whose engine cannot answer yet (D97): such an
    #: install cannot wait for the engine, so it waits for the clock instead, and a machine still
    #: settling does not spend every attempt in the first half-minute.
    agent_tried_at: Optional[float] = None
    #: When this host was parked for having no traffic, the moment its idleness began — so the
    #: destroy limit is counted from its last request, not from the park (D64).
    idle_since: Optional[float] = None
    prepared: bool = False
    #: Set by a preparation, so idle release does not reap a host that has no traffic *yet*.
    hold_until: Optional[float] = None
    when_ready: str = "join"
    #: What fetching its models has cost, at its offer's price: every byte seen fetched, as it arrives
    #: (`note_fetched`), whichever lease paid for it — and how much of it is not its current lease's to
    #: pay beside `accrued`: settled into that already, or a lease's before (D391).
    download_cost: float = 0.0
    download_base: float = 0.0
    #: The most of each model seen fetched, the ones seen whole, and the bytes fetched over again
    #: after a model seen whole was found gone.
    fetched: dict[str, int] = dataclasses.field(default_factory=dict)
    fetched_whole: set[str] = dataclasses.field(default_factory=set)
    fetched_again: int = 0
    last_request_at: Optional[float] = None
    idle_since: Optional[float] = None
    released: bool = False
    resident: frozenset[str] = frozenset()
    #: What it held the last time its engine, or its agent for it, said: `resident` is emptied while
    #: that agent does not answer, and not answering is not holding nothing (D395).
    last_held: frozenset[str] = frozenset()
    #: When this host's engine first answered. None means it has never started — which is
    #: what "stuck scheduling" looks like from here.
    engine_seen_at: Optional[float] = None
    #: While draining: when to stop waiting for its work to finish, and what to do then.
    drain_until: Optional[float] = None
    drain_then: str = "destroy"
    drain_reason: str = ""
    #: Why it must go, whatever else changes (D392): never put back in service, and destroyed again
    #: every pass until its provider no longer lists it, through a restart too.
    must_end: Optional[str] = None
    #: Whether this host was bid for. A non-interruptible one cannot be outbid, so a stop is
    #: a fault to recover from, never an eviction to re-bid on (D52).
    interruptible: bool = True
    #: When this host started *preparing* — not when it was created. A host taken back after
    #: a supervisor restart is marked preparing again so readiness is re-verified, and the
    #: "not ready in time" rule must measure from then, or a host that has been serving for an
    #: hour is destroyed the moment it is adopted (D50: it was, live).
    preparing_since: Optional[float] = None
    #: What preparing this host is doing right now, and how far each download has got —
    #: for the operator watching, not for any decision.
    stage: str = ""
    progress: dict = dataclasses.field(default_factory=dict)
    #: Since when its provider has reported the image download retrying with no layer finishing
    #: (D209); None while it moves or has not been seen retrying.
    pull_retrying_since: Optional[float] = None
    #: Its download as measured while it runs (D208): what the machine history records of it, and
    #: what the slow-download floor judges on either way of preparing.
    download: download_speed.DownloadMeter = dataclasses.field(default_factory=download_speed.DownloadMeter)
    #: How many workers this host runs — fixed at creation, because the engine was launched
    #: with that parallelism. From the matching capacity profile, or the rented default.
    workers: int = 1

    def mark_preparing(self) -> None:
        """Enter `preparing`, starting the clock that "not ready in time" is measured against.

        Only on the way *in*: a host already preparing keeps the deadline it has. Anything that
        measures this from `created_at` instead destroys hosts that have been serving for
        hours the moment they are adopted or blink (D50 — seen live).
        """
        if self.state != "preparing":
            self.preparing_since = time.time()
        self.state = "preparing"

    def mark_scheduling(self) -> None:
        """Enter `scheduling` — waiting for the provider to start it again after a re-bid —
        starting the same clock. A host that served for hours and is then outbid has not been
        "not ready for 30 minutes"; it has been not ready since now (found live, 2026-09-26)."""
        if self.state != "scheduling":
            self.preparing_since = time.time()
        self.state = "scheduling"

    @property
    def hours_held(self) -> float:
        return (time.time() - self.created_at) / 3600

    def rate(self) -> float:
        """What it bills an hour now: its bid while it runs, only its disk while parked."""
        return self.offer.parked_hourly if self.state == "parked" else self.bid_hourly

    def estimate(self, now: Optional[float] = None) -> float:
        """What it has cost its current lease: what was settled, then the time since at the rate
        it bills now, and what it has downloaded since at its offer's price (D391). Settled when the
        rate changes kind (parked, restarted) and when it moves to another lease, which pays only
        from then."""
        now = now if now is not None else time.time()
        since = self.accrued_at if self.accrued_at is not None else self.created_at
        return (self.accrued + max(0.0, now - since) / 3600 * self.rate()
                + max(0.0, self.download_cost - self.download_base))

    def settle(self, now: Optional[float] = None) -> None:
        now = now if now is not None else time.time()
        self.accrued, self.accrued_at = self.estimate(now), now
        self.download_base = self.download_cost

    def note_fetched(self, tag: str, done: Any, *, whole: bool = False) -> None:
        """`done` bytes of `tag` are on the machine — `whole`, all of it: counted into what its
        downloads cost, by the furthest each model was seen to get, so a pull cut and resumed, or a
        model found still there after a restart, adds nothing twice (D391). One seen whole and then
        being fetched from near its start again was gone: what comes now is a second download."""
        done = int(_count(done))
        before = self.fetched.get(tag, 0)
        if not whole and tag in self.fetched_whole and 0 < done < before:
            self.fetched_whole.discard(tag)
            self.fetched_again += before
            before = 0
        self.fetched[tag] = max(before, done)
        if whole:
            self.fetched_whole.add(tag)
        self._price_downloads()

    def note_fetched_again(self, moved: int) -> None:
        """`moved` more bytes of a model seen whole before were seen to arrive."""
        self.fetched_again += int(_count(moved))
        self._price_downloads()

    def refetch_cost(self) -> float:
        """What fetching its models once more would cost: what its downloads cost, less what was
        fetched over again."""
        return max(0.0, self.download_cost - self._download_price(self.fetched_again))

    def _download_price(self, fetched: int) -> float:
        """What `fetched` bytes cost at its offer's price — never more than the disk it was rented
        with holds: not its offer's, which may be all the machine has free, and not what its models are
        said to weigh, which may be the machine's own word."""
        return self.offer.download_per_gb * min(fetched / 1e9, self.disk_gb or 0.0)

    def _price_downloads(self) -> None:
        """What it fetched, priced: its disk once, and at most once more for all it ever fetched again,
        whatever it reports. A rented machine is not trusted, and what it says must not spend a
        lease's cap, or a month's budget, on downloads that never were."""
        # Never less than it was: a machine taken back from a record that says its cost and not its
        # bytes is found holding what that cost was for.
        self.download_cost = max(self.download_cost, self._download_price(sum(self.fetched.values()))
                                 + self._download_price(self.fetched_again))

    def move_to_lease(self, lease_id: str, now: Optional[float] = None) -> None:
        """From now on it bills `lease_id`, which owes nothing it cost before: neither the pool's
        estimate nor what the provider had already reported for it."""
        now = now if now is not None else time.time()
        # Of the provider's figure for it, the lease before's share (D323): the figure last read,
        # and what the pool estimated for the time since — or, where none was read on that lease,
        # the share before and the whole lease's estimate. A provider read a pass ago gives about
        # its own figure, so a machine billed below its bid hands the new lease no estimate in its
        # place; one whose figure lags the machine's use (RunPod's) gives about the estimate, so
        # its figure, read whole later, is not charged to the new lease for the old one's time.
        if self.charges_read_estimate is not None:
            since = max(0.0, self.estimate(now) - self.charges_read_estimate)
            self.charges_base = self.reported_spend_total + since
        else:
            self.charges_base += self.estimate(now)
        self.charges_read_estimate = None
        self.lease_id = lease_id
        self.accrued, self.accrued_at = 0.0, now
        self.download_base = self.download_cost  # downloaded on the lease before, which paid for it


#: Each word of a reason holding a digit — a figure, a size, a version, an id, a path with a port in
#: it — with the unit after it, which differ from machine to machine for the same failure
#: (D313): *21.4 GB* on one, *980.0 MB* on the next.
_MACHINE_DETAIL = re.compile(r"[\w.:/-]*\d[\w.:/-]*(?:\s+(?:[kmgtp]i?b|b|bytes?)(?:/s)?(?!\w))?")
#: Where an agent's words were cut, their start dropped (`agents.printable`).
_CUT = "…"
#: The fewest words after a cut that two reasons must share to be one.
_LEAST_AFTER_CUT = 6


def _most_often(rejected: Mapping[str, Sequence[str]]) -> str:
    """The filter that stopped most offers, as "none passed the policy" is said with it: how many of
    them, and what it said of one — an offer counted against the first filter that stopped it. Of its
    words the first in order, not in the market's, so the same offers listed otherwise read the same."""
    first = [reasons[0] for reasons in rejected.values() if reasons]
    if not first:
        return ""
    names = [filter_name(reason) for reason in first]
    name = max(dict.fromkeys(names), key=names.count)
    return f"; most often ({names.count(name)} of {len(names)}): {min(r for r in first if filter_name(r) == name)}"


def failure_kind(words: str, own: Sequence[Optional[str]] = ()) -> str:
    """What a machine's failure says, with what is that machine's own taken out (D313):
    its own names (`own`: its host, instance, machine and offer ids, which need hold no digit) and
    every word holding a digit, with its unit — so *21.4 GB free* on one and *21.3 GB free* on the
    next, another host id, another card, read the same — in lower case, its spacing made one.
    Where the words were cut (`…`, an agent's long words kept by their end), the word the cut fell
    in is dropped: where it falls moves with the figures before it (`same_failure`)."""
    said = words.lower()
    for name in own:
        if name:
            said = said.replace(name.lower(), "#")
    head, cut, tail = said.partition(_CUT)
    head = " ".join(_MACHINE_DETAIL.sub("#", head).split())
    if not cut:
        return head
    return f"{head} {_CUT} {' '.join(_MACHINE_DETAIL.sub('#', tail).split()[1:])}".strip()


def same_failure(one: str, other: str) -> bool:
    """Whether two failures' kinds (`failure_kind`) are one reason. Equal; or, where the words were
    cut — and the cut falls a word earlier or later as the figures before it are longer or shorter
    — the same before the cut and the same in the words after it they both hold, six at least."""
    if one == other:
        return True

    def parts(kind: str) -> tuple[list[str], Optional[list[str]]]:
        head, cut, tail = kind.partition(_CUT)
        return head.split(), (tail.split() if cut else None)

    (one_head, one_tail), (other_head, other_tail) = parts(one), parts(other)
    if one_tail is None and other_tail is None:
        return False
    if one_tail is not None and other_tail is not None:
        short, long_ = sorted((one_tail, other_tail), key=len)
        return (one_head == other_head and len(short) >= _LEAST_AFTER_CUT
                and long_[len(long_) - len(short):] == short)
    (head, tail), whole = ((one_head, one_tail), other_head) if one_tail is not None else \
        ((other_head, other_tail), one_head)
    return (len(tail) >= _LEAST_AFTER_CUT and len(whole) >= len(head) + len(tail)
            and whole[:len(head)] == head and whole[len(whole) - len(tail):] == tail)


@dataclasses.dataclass
class StoppedRenting:
    """A demand that rents no more machines (D313): the same preparation failure came
    back on machine after machine rented for it, and would on the next. Held until the operator acts
    — its lease extended, or the configuration applied — which the situation it was found in is
    kept to tell; a workload made again, or another lease opened, is another demand."""

    lease_id: str
    workload: Optional[str]
    #: The models its machines hold: a workload's group (D118), or what the shared lease's machines
    #: are bought for where it has no model profile (D94). None for a profile's.
    group: Optional[tuple[str, ...]]
    #: The shared lease's model profile its machines were bought as (D111), or None.
    profile: Optional[str]
    #: The last failure, in the machine's own words, and how many in a row said the same.
    words: str
    failures: int
    since: float
    #: The situation it was found in: the lease's dollars and hours, and the configuration.
    max_spend: float
    max_hours: float
    config: Any = dataclasses.field(default=None, repr=False, compare=False)

    @property
    def who(self) -> str:
        if self.workload is not None:
            return f"workload {self.workload}" + (f" ({', '.join(self.group)})" if self.group else "")
        if self.profile:
            return f"profile {self.profile}"
        return "the shared pool's machines" + (f" for {', '.join(self.group)}" if self.group else "")

    @property
    def resumes_when(self) -> str:
        if self.workload is not None:
            return "the workload is extended or made again, or the pool's configuration is applied"
        return "its lease is extended or another is opened, or the pool's configuration is applied"

    @property
    def refusal(self) -> str:
        return (f"renting stopped for {self.who}: {self.failures} machines in a row failed their preparation "
                f"the same way, the last saying: {self.words} — another would fail so too, and nothing is rented "
                f"for it until {self.resumes_when}")

    def as_dict(self) -> dict[str, Any]:
        return {"lease_id": self.lease_id, "workload": self.workload,
                "group": list(self.group) if self.group else None, "profile": self.profile,
                "failures": self.failures, "words": self.words, "since": self.since,
                "resumes_when": self.resumes_when, "said": self.refusal}


@dataclasses.dataclass
class Unit:
    """One demand inside the pool (D115): the shared workload, or one group of one workload's
    hosts (D118). Its own hosts, and the state its scaling keeps between passes. Passed explicitly
    wherever a decision is about *one* demand, so no decision can act on another's hosts by
    default. A workload's lease is its groups' together."""

    workload: Optional[str] = None
    #: The models every host of the group holds, sorted; None for the shared workload.
    group: Optional[tuple[str, ...]] = None
    #: When the gap between what is wanted and what is ready opened, and when it closed.
    #: Scale-down waits on the second, deliberately longer than scale-up (spec §9).
    overflow_since: Optional[float] = None
    overflow_gone_since: Optional[float] = None
    #: Set when a host is given up for idleness: from then on the lease's standing demand does
    #: not bring capacity back by itself — measured load does (D64).
    idle_gate: bool = False
    #: The ramp: how many hosts the last round asked for, and when it landed (D66).
    ramp_round: int = 0
    ramp_landed_at: float = 0.0
    #: A workload whose budget could not carry any offer: the hosts and lease it was found with.
    #: No search is made for it again until one of them changes (D126) — or, while it has no machine
    #: at all, for `BUDGET_LOOK_AGAIN_S` from when it was found so (D394).
    budget_bound: Optional[tuple] = None
    budget_bound_at: float = 0.0
    #: The situation it was last said to be bound in, so looking again says nothing twice.
    budget_bound_said: Optional[tuple] = None
    #: Since when its base has been serving in full and its load still above it: how long a
    #: burst has lasted (D165). And, as `budget_bound`, the situation a burst's budget was found
    #: unable to carry another host in — no search for one again until it changes.
    burst_since: Optional[float] = None
    burst_bound: Optional[tuple] = None


@dataclasses.dataclass
class Found(list):
    """Offers a search found, saying whether it asked a market for them (D211): it did, or answered
    from one asked a moment ago (D206) — not where every connection was waiting out a refusal or
    could not be reached. A list, so every caller that reads offers reads it as before.

    It also carries what this search alone did — never read back from the fleet, where a search
    run meanwhile (a preview, a plan) would have replaced it: the connections it did not ask because
    they sell none of the listings it was for, with why (D317); whether that left none to ask; the
    connections asked that failed, and why none answered where none did (D44); and what the
    providers were asked to filter (D123)."""

    def __init__(self, offers: Iterable[Any] = (), asked: bool = False, not_asked: Optional[Mapping[str, str]] = None,
                 none_asked: bool = False, failed: Sequence[str] = (), error: Optional[str] = None,
                 filters: Sequence[str] = ()):
        super().__init__(offers)
        self.asked = asked
        self.not_asked: dict[str, str] = dict(not_asked or {})
        self.none_asked = none_asked
        self.failed = list(failed)
        self.error = error
        self.filters = list(filters)


@dataclasses.dataclass
class PlatformSearch:
    """One search of the market for a machine of one accelerator platform (D328): the
    platform, the search sent, what the market answered (`found`), of it the offers the rental may
    take, those that passed (ranked) and those refused with why — and what more its caller keeps."""

    platform: str
    policy: Any
    found: Any
    offers: list
    ranked: list
    rejected: dict
    extra: Any = None


def offers_passed(done: PlatformSearch) -> tuple[bool, str]:
    """Whether a search for a machine of one platform ends its pass (D328): it does where an
    offer of it passed; where none did, the next platform is searched — and why, in words."""
    if done.ranked:
        return True, f"{len(done.ranked)} {done.platform} offer(s) passed"
    return False, f"no {done.platform} offer passed"


def platforms_said(by_platform: Sequence[Mapping[str, Any]]) -> Optional[str]:
    """Which platforms a machine was searched for on, and why, in an operator's words
    (D328) — None where one alone was searched and no other was left out for a reason of
    its own: a machine searched for on one platform is said as every machine was before."""
    searched = [line for line in by_platform if line["searched"]]
    left_out = [line for line in by_platform if not line["searched"] and not line.get("after_a_pass")]
    if len(searched) < 2 and not left_out:
        return None

    def counts(line: Mapping[str, Any]) -> str:
        if not line.get("asked", True):
            return "no market asked"  # each one not asked, or not answering, is said beside it
        return f"{line['seen']} seen, {line['passed'] or 'none'} passed"

    said = []
    if searched:
        said.append(f"searched for {searched[0]['platform']} machines ({counts(searched[0])})" + "".join(
            f", then for {line['platform']} machines, as {line['why']} ({counts(line)})"
            for line in searched[1:]))
    said += [f"not for {line['platform']} machines: {line['why']}" for line in left_out]
    return "; ".join(said)


def platforms_sold(capabilities: Any) -> Optional[tuple[str, ...]]:
    """The accelerator platforms whose machines a provider rents, by what it declares
    (D328) — None where it does not say. `capabilities` is a running plug-in's own, or the
    mapping its class declares."""
    said = (capabilities.get("accelerators") if isinstance(capabilities, Mapping)
            else getattr(capabilities, "accelerators", None))
    return tuple(said) if said is not None else None


def platform_not_sold_why(sold: Optional[Sequence[str]], searched: Optional[Sequence[str]]) -> Optional[str]:
    """Why a search for a machine of these platforms does not ask a provider that rents machines of
    `sold`, in an operator's words — or None: it rents one of them, it does not say what it rents, or
    the search names no platform (the broad search for a machine already held, D123)."""
    if sold is None or not searched or set(searched) & set(sold):
        return None
    rents = f"rents {', '.join(sold)} machines alone" if sold else "says it rents machines of no platform"
    return f"rents no {' or '.join(searched)} machines — its plug-in {rents}"


def not_asked_of(found: Any) -> dict[str, str]:
    """The connections a search did not ask, and why (D317): none for a plain list of offers."""
    return dict(getattr(found, "not_asked", None) or {})


def _not_asked_grouped(not_asked: Mapping[str, str]) -> list[tuple[str, list[str]]]:
    grouped: dict[str, list[str]] = {}
    for name, why in not_asked.items():
        grouped.setdefault(why, []).append(name)
    return list(grouped.items())


def not_asked_said(not_asked: Mapping[str, str]) -> Optional[str]:
    """The connections a search did not ask, by name and why (D317), for an operator; None where
    it asked every one it searches."""
    return "; ".join(f"{names[0]} was not asked: it {why}" if len(names) == 1
                     else f"{', '.join(names)} were not asked: each {why.replace('would search it', 'would search them')}"
                     for why, names in _not_asked_grouped(not_asked)) or None


def not_asked_unnamed(not_asked: Mapping[str, str]) -> Optional[str]:
    """The same, for an application (a workload's plan): how many, never which — an application is
    not told where the pool rents."""
    return "; ".join(f"a provider here was not asked: it {why}" if len(names) == 1
                     else f"{len(names)} providers here were not asked: each "
                          f"{why.replace('would search it', 'would search them')}"
                     for why, names in _not_asked_grouped(not_asked)) or None


class SearchState:
    """One connection's searching (D119, D129): asked again only after `retry_at`."""

    backoff_s: float = 0.0
    retry_at: float = 0.0
    #: The provider's own words for why it refused, kept apart from the wait they earned.
    refusal: Optional[str] = None
    #: Why its last search came back empty, when it was not the market's doing.
    error: Optional[str] = None
    #: The last search that answered, for each accelerator platform asked for (`OfferQuery.accelerators`,
    #: None for a search naming none): when, what was asked, and what came back (D206). The same
    #: question within `OFFER_REUSE_S` is answered from it, not asked again — each platform's apart, so
    #: a pass that searches a second platform (D328) does not put the first's out of memory.
    kept: dict[Optional[tuple[str, ...]], tuple[float, OfferQuery, list[Offer]]]

    def __init__(self) -> None:
        self.kept = {}


class ConnectionEvents:
    """The decision log, as the fleet writes it: an event that names a machine also names the
    connection it is on (D129), since a machine identifier is unique only within one. The
    machine history is built from these."""

    def __init__(self, events: EventLog, connection: str, hosts: Optional[dict] = None):
        self._events = events
        self._connection = connection
        self._hosts = hosts if hosts is not None else {}

    def record(self, kind: str, summary: str, *, numbers: Optional[dict] = None, **where: Any) -> Any:
        if numbers and numbers.get("machine") and not numbers.get("connection"):
            host = self._hosts.get(where.get("host_id") or "")
            numbers = {**numbers, "connection": host.connection_name if host is not None else self._connection}
        return self._events.record(kind, summary, numbers=numbers, **where)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._events, name)


class ConnectionNameReused(ValueError):
    """A connection's name, once one provider's, configured as another's (D133)."""


def public_key_beside(ssh_key: Optional[str]) -> Optional[str]:
    """The public half of a private key, read from the `.pub` beside it, or None — no key named,
    or no `.pub` there. What the start-up script installs so the pool can reach a host."""
    if not ssh_key:
        return None
    private = Path(ssh_key).expanduser()
    pub = private.with_suffix(private.suffix + ".pub")
    try:
        return pub.read_text().strip() or None
    except OSError:
        return None


def pool_key_problem(ssh_key: Optional[str]) -> Optional[str]:
    """What keeps `rented.ssh_key` from reaching a host, or None: not set, its private half not
    there (the pool could not sign in), or no `.pub` beside it (nothing to put on the machine)."""
    if not ssh_key:
        return "rented.ssh_key is not set"
    private = Path(ssh_key).expanduser()
    if not private.is_file():
        return f"{private} is not there to sign in with"
    if public_key_beside(ssh_key) is None:
        return f"{private}.pub is not there to put on its machines"
    return None


def pool_key_missing(ssh_key: Optional[str], connection: str) -> str:
    """Why a connection whose provider puts no account key on its machines cannot be used (D210)."""
    why = pool_key_problem(ssh_key) or "rented.ssh_key cannot be used"
    return (f"provider connection {connection!r} puts none of the account's SSH keys on the machines it rents, so the "
            f"pool reaches them only with its own key, and {why}: set rented.ssh_key to a private key with its .pub "
            "beside it (D210)")


def legacy_connection(db: Any, current: str) -> str:
    """The connection a record that names none belongs to (D129): fixed the first time a pool
    with connections ran, as the one it was configured with then."""
    rows = db.query("SELECT value FROM pool_meta WHERE key = 'legacy_connection'")
    if rows:
        return str(rows[0]["value"])
    db.execute("INSERT OR IGNORE INTO pool_meta (key, value) VALUES ('legacy_connection', ?)", (current,))
    return str(db.query("SELECT value FROM pool_meta WHERE key = 'legacy_connection'")[0]["value"])


#: How long the market is not asked again after the provider says it is asked too often (D119).
OFFER_RATE_LIMIT_WAIT_S = 60.0
#: How long one search's answer stands for the same question on the same connection (D206). A
#: workload's create asks the same market several times in seconds — the plan shown, the plan
#: made, the rental — and a provider may bill every row of each. The market barely moves in this
#: time, and an offer taken meanwhile fails its create as it always could (`OfferGone`).
OFFER_REUSE_S = 30.0


#: Which listings each choice searches, (interruptible, on demand): `rented.mode`, or one search's
#: own `kinds` (D55).
SEARCH_KINDS = {"interruptible": (True, False), "on_demand": (False, True),
                "cheaper": (True, True), "both": (True, True)}


def listings_sold(capabilities: Any) -> tuple[bool, bool]:
    """The listings a provider can offer, by what it declares (D317): (bid or spot, on demand).
    Bid and spot offers where it declares `interruptible`; on demand always — without
    `interruptible` every offer is on demand, and no capability says a provider sells none.
    `capabilities` is a running plug-in's own, or the mapping its class declares."""
    said = (capabilities.get("interruptible") if isinstance(capabilities, Mapping)
            else getattr(capabilities, "interruptible", False))
    return bool(said), True


def not_searched_why(sold: tuple[bool, bool], bids: bool, fixed: bool, kinds: Optional[str],
                     mode: str) -> Optional[str]:
    """Why a search for these listings does not ask a provider that sells `sold`, in an operator's
    words — or None, where it sells one of them (D317). `kinds` is the search's own choice; None
    for the pool's `rented.mode`, which is named with the choices that would search the provider."""
    if (bids and sold[0]) or (fixed and sold[1]):
        return None
    # Every provider sells on demand (`listings_sold`), so what one lacks here is bid and spot.
    if kinds is None:
        return (f"sells only on demand (fixed price); `rented.mode` is `{mode}`, which searches bid and spot "
                "offers only — `on_demand` or `cheaper` would search it")
    return f"sells only on demand (fixed price), and this search asks for bid and spot offers only (`{kinds}`)"


def describe_query(query: OfferQuery) -> list[str]:
    """What a search asks the provider to filter, in words (D123)."""
    said = []
    if query.min_gpu_memory_gb:
        said.append(f"card memory ≥ {query.min_gpu_memory_gb:g} GB")
    if query.min_gpus > 1:
        said.append(f"≥ {query.min_gpus} cards")
    if query.max_gpus is not None:
        said.append(f"≤ {query.max_gpus} card{'s' if query.max_gpus > 1 else ''}")
    if query.whole_cards:
        said.append("whole cards, no slice")
    if query.accelerators is not None:
        # The cards' platform the machine's engine runs on (D303): asked of the provider, and
        # checked again on every offer it returns.
        said.append(f"{', '.join(query.accelerators)} cards only" if query.accelerators
                    else "cards of no platform: none the engine and its builds run on is allowed")
    if query.min_cuda_version is not None:
        said.append(f"CUDA ≥ {query.min_cuda_version}")
    if query.min_compute_capability is not None:
        said.append(f"compute capability ≥ {query.min_compute_capability}")
    if query.min_ram_gb:
        said.append(f"machine memory ≥ {query.min_ram_gb:g} GB")
    if query.min_disk_gb:
        said.append(f"disk ≥ {query.min_disk_gb:g} GB")
    if query.max_all_in_hourly is not None:
        said.append(f"base price ≤ ${query.max_all_in_hourly:.3f}/h")
    if query.min_download_mbps:
        said.append(f"download ≥ {query.min_download_mbps:g} Mb/s")
    if query.max_download_per_gb is not None:
        said.append(f"download price ≤ ${query.max_download_per_gb:g}/GB")
    if query.min_reliability:
        said.append(f"reliability ≥ {query.min_reliability:g}")
    if query.verified_only:
        said.append("verified only")
    if query.allowed_countries is not None:
        said.append(f"in {', '.join(query.allowed_countries)} only")
    if query.excluded_countries is not None:
        said.append(f"not in {', '.join(query.excluded_countries)}")
    if query.exclude_hardware:
        said.append("not " + ", ".join(query.exclude_hardware))
    if query.avoid_machines:
        said.append(f"not machines {', '.join(query.avoid_machines)}")
    return said


def _higher_cuda(one: Optional[str], other: Optional[str]) -> Optional[str]:
    """The higher of two CUDA versions, either of which may be None."""
    if one is None or other is None:
        return one or other
    return other if driver_below(one, other) is True else one


def cuda_held_for(offer: Offer, policy: OfferPolicy) -> Optional[str]:
    """The least CUDA a machine is created held to (`InstanceSpec.min_cuda_version`): the policy's
    floor (D301), and — for an offer of NVIDIA's cards that said no driver, so was judged by the
    CUDA version it said (D339) — that CUDA too, so a provider that places by CUDA puts
    it on a machine the judgement holds for. A provider whose offers are single machines, its
    driver said, was chosen by that driver already and does not read it."""
    if offer.driver_version is None and offer.cuda_version is not None and offer.accelerator == "cuda":
        return _higher_cuda(policy.min_cuda_version, offer.cuda_version)
    return policy.min_cuda_version


def _driver_said(offer: Offer) -> str:
    """What a machine's offer says of its driver, in words: its driver, else the CUDA it runs."""
    if offer.driver_version:
        return offer.driver_version
    if offer.cuda_version is not None and offer.accelerator == "cuda":
        return f"no driver and runs CUDA {offer.cuda_version}"
    return "nothing"


def _driver_need_words(offer: Offer, floor: Optional[str]) -> str:
    """What an image needs, in words: its driver floor, and — for a machine judged by the CUDA it
    runs (D339) — the CUDA that floor is met at."""
    if offer.driver_version is None and offer.cuda_version is not None and offer.accelerator == "cuda":
        least = cuda_for_driver(floor)
        return f"{floor}, CUDA {least} or later" if least else f"{floor}, above every CUDA version's least driver"
    return str(floor)


def _driver_met(offer: Offer, floor: Optional[str]) -> str:
    """Why a machine runs the image chosen, in words: its driver, or the CUDA it runs."""
    if offer.driver_version is None and offer.cuda_version is not None and offer.accelerator == "cuda":
        return f"CUDA {offer.cuda_version} meets {floor} (CUDA {cuda_for_driver(floor)} or later)"
    return f"driver {offer.driver_version} meets {floor}"


#: How an assumed field is said (providers.md §6).
_ASSUMED_WORDS = {"download_mbps": "download speed", "reliability": "reliability", "verified": "verified",
                  "download_per_gb": "download price"}

#: What a drain for bad value says first, so the next one waits for it (D75).
BAD_VALUE = "bad value"
#: Hosts given up for bad value on one lease, at most: a market whose cheapest offers are all poor
#: hardware would otherwise have the pool pay a download every half hour for the lease's life.
MAX_VALUE_REPLACEMENTS_PER_LEASE = 2

#: How long after a volume is made the pool waits before taking its absence from the provider's
#: listing as its deletion (D139).
VOLUME_LISTING_GRACE_S = 600.0

#: Offer fields a host's record keeps beside its offer, not in it: a release from before them
#: builds the offer from that dict and refuses a field it does not know (D129).
_OFFER_FIELDS_BESIDE = ("assumed", "locations", "volume_per_gb_hourly", "advertised_download_mbps", "download_basis",
                        "accelerator", "card_slice", "cuda_version", "compute_capability", "ram_gb",
                        "storage_beside_gb", "storage_least_gb", "parked_storage_per_gb_hourly",
                        "parked_storage_hourly", "country")


def _offer_beside(saved: Any) -> dict:
    """The fields kept beside a host's offer, as the offer takes them."""
    if not isinstance(saved, dict):
        return {}
    out: dict[str, Any] = {}
    for key in ("assumed", "locations"):
        if isinstance(saved.get(key), (list, tuple)):
            out[key] = tuple(str(v) for v in saved[key])
    if isinstance(saved.get("volume_per_gb_hourly"), (int, float)):
        out["volume_per_gb_hourly"] = float(saved["volume_per_gb_hourly"])
    # D208: the advertised speed beside a measured one, and what the measured one rests on.
    if isinstance(saved.get("advertised_download_mbps"), (int, float)):
        out["advertised_download_mbps"] = float(saved["advertised_download_mbps"])
    if isinstance(saved.get("download_basis"), str):
        out["download_basis"] = saved["download_basis"]
    # D301: what a machine for an engine on one card is searched by.
    for key in ("accelerator", "cuda_version", "compute_capability", "country"):
        if isinstance(saved.get(key), str):
            out[key] = saved[key]
    if isinstance(saved.get("card_slice"), bool):
        out["card_slice"] = saved["card_slice"]
    for key in ("ram_gb", "storage_beside_gb", "storage_least_gb", "parked_storage_per_gb_hourly",
                "parked_storage_hourly"):
        if isinstance(saved.get(key), (int, float)) and not isinstance(saved.get(key), bool):
            out[key] = float(saved[key])
    return out


#: How long a host filling a model volume has, once it is ready, to say it has filled it (D139).
#: Its fill runs in the background and is lost if its agent is put back — at a restart's
#: adoption — and a volume left "filling" for ever would never be used. At least half an hour,
#: and as long as 50 MB/s would need for the volume.
def _fill_deadline_s(size_gb: float) -> float:
    return max(1800.0, size_gb * 1e9 / 50e6)


def _count(value: Any, whole: bool = True) -> float:
    """A number a host reported, as a finite, non-negative and bounded one — or 0. Hosts are not
    trusted, and a value that is not a number is not a reason to stop (D139)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    if isinstance(value, float) and not math.isfinite(value):  # asked of a float alone: a huge int overflows it
        return 0
    value = min(max(value, 0), 10**15)
    return int(value) if whole else float(value)


def _amount(value: Any) -> Optional[float]:
    """A figure a restarted pool reads back, as a finite, non-negative one — or None where it was
    not written (a row from before it was) or is not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        return None
    return float(value)


#: How fast a host copies its models from a model volume to its own disk, for estimating what a
#: volume saves until the pool has its own times (D139): a network volume reads at about 200–400
#: MB/s by its provider's own figure, and a parallel copy reached ~1.2 GiB/s in a third-party
#: benchmark (decisions.md, Verified facts). The lower figure, so the saving is never overstated.
VOLUME_COPY_MB_PER_S = 300.0

#: How long a connection's last reported charge — read since the supervisor started, or from
#: the spend ledger at a start — still counts as its provider reporting (D318): a provider whose
#: reporting stopped falls back to its wide cap margin that long after its last figure, rather
#: than never.
CHARGES_REMEMBERED_S = 30 * 86400

#: How long after a rented machine is released its provider is still asked what it charged for
#: it (D323), where its plug-in cannot say a figure is whole. RunPod's billing records lag a pod's
#: use: a pod released at about 06:44 UTC had no record at 06:49, while every pod of the UTC day
#: before had its record by then (D318's Verified facts) — so a record comes within about a day.
#: Two days cover a whole UTC day's records being posted, a day's margin past that, and a
#: supervisor stopped for some hours in between; a figure later than that is not waited for.
CHARGES_AFTER_RELEASE_S = 48 * 3600

#: How often the released machines' charges are read (D323). Records arrive hours after a
#: machine's use, so a figure reaches the ledger within ten minutes of the provider posting it —
#: soon enough for a margin or a lease's figure — and a connection is asked six times an hour,
#: however many machines it awaits: RunPod's and Vast's plug-ins read every instance's charges in
#: one request (and keep it ten seconds, so a pass that read live hosts' charges just before
#: usually costs nothing more).
CHARGES_AFTER_RELEASE_EVERY_S = 600.0

#: Under this, a figure read after a release above the pool's estimate is not said (D323), however
#: far over the estimate in proportion: providers bill to the cent or finer, and a few seconds
#: between the pool's estimate to the release and the provider's own end of billing come to less —
#: a cent says nothing an operator can act on.
LATE_DRIFT_FLOOR_USD = 0.01


def _burst_spend_by_host(db: Any, lease_id: str, since: float) -> dict[str, tuple[float, Optional[str]]]:
    """Per burst host of a lease, what it cost since a moment — of each of its running totals, the
    rises of the rows dated since then, in the order they were written, as the hourly stats fold
    them; the higher of the pool's estimate and the provider's figure (spec §4) — and the
    connection its records name (D165, D318). A provider's figure read after the machine's release
    is written dated over the hours it ran (D323): its rise counts in the day and month it was
    spent, never the day it was read. A total that went down was re-based, as the fold reads it:
    nothing is taken back, and the next rise counts from there.

    Read every pass, on the supervisor's connection: only the rows from the first dated in the
    period on (`spend_period`), and the one before it, are read — a row written after it but dated
    before the period is among them, and counts as the row before the next, nothing more — never a
    month of 15-second rows for each host."""
    ids = [r["host_id"] for r in db.query(
        "SELECT host_id FROM events WHERE kind = 'rented' AND lease_id = ? AND host_id IS NOT NULL "
        "AND json_extract(numbers, '$.burst') = 1", (lease_id,))]
    per_host: dict[str, tuple[float, Optional[str]]] = {}
    for host_id in dict.fromkeys(ids):
        for source in ("estimate", "reported"):
            key = (lease_id, host_id, source)
            where = "lease_id = ? AND host_id = ? AND source = ?"
            if db.query(f"SELECT MAX(id) AS id FROM spend WHERE {where}", key)[0]["id"] is None:
                continue
            # Every row of a host carries the connection it was rented under (D133).
            named = db.query(f"SELECT connection FROM spend WHERE {where} AND connection IS NOT NULL "
                             "ORDER BY id DESC LIMIT 1", key)
            spent = 0.0
            first = db.query(f"SELECT MIN(id) AS id FROM spend WHERE {where} AND ts >= ?", (*key, since))[0]["id"]
            if first is not None:
                before = db.query(f"SELECT MAX(id) AS id FROM spend WHERE {where} AND id < ?", (*key, first))[0]["id"]
                spent = float(db.query(
                    "SELECT SUM(CASE WHEN ts >= ? THEN MAX(0, amount - COALESCE(before, 0)) ELSE 0 END) AS spent "
                    "FROM (SELECT ts, amount, LAG(amount) OVER (ORDER BY id) AS before "
                    f"FROM spend WHERE {where} AND id >= ?)",
                    (since, *key, first if before is None else before))[0]["spent"] or 0.0)
            was, was_named = per_host.get(host_id, (0.0, None))
            per_host[host_id] = (max(was, spent), was_named or (named[0]["connection"] if named else None))
    return per_host


def _reached(grossed: float, limit: float) -> bool:
    """A cap or budget reached by spend grossed up by its margins (D318) — at it to within a
    billionth of a dollar, so spend exactly at the cap less one margin is the cap reached, as it
    was before the division."""
    return grossed >= limit - 1e-9


def _percent(share: float) -> str:
    """0.25 as "25%", 0.125 as "12.5%"."""
    return f"{share * 100:.4g}%"


def _and(words: Sequence[str]) -> str:
    """"a", "a and b", "a, b and c"."""
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]



def _scrub_exception(exc: BaseException, login: Any) -> None:
    """Take a registry password out of everything the pool may write down about a failed create —
    its message, and the provider's answer kept beside it (D183). In place, so its type stays."""

    def clean(value: Any) -> Any:
        if isinstance(value, str):
            return login.scrub(value)
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value

    exc.args = tuple(clean(a) for a in exc.args)
    for name in ("response", "instance_state"):
        if hasattr(exc, name):
            setattr(exc, name, clean(getattr(exc, name)))

class Fleet:
    """The rented half of the pool: what exists, what it costs, and what to do next."""

    def __init__(
        self,
        config: PoolConfig,
        rented: RentedConfig,
        provider: Provider,
        leases: LeaseStore,
        events: EventLog,
        spend: SpendLedger,
    ):
        self.config = config
        self.rented = rented
        #: Every configured connection's provider, enabled or not (D129): a disabled connection's
        #: hosts are still watched, charged and swept. A single provider is the pool's one connection.
        self.providers: dict[str, Provider] = (
            dict(provider) if isinstance(provider, dict) else {rented.connection_name: provider})
        #: The first enabled connection: whose provider `provider` is, for everything that asks of
        #: "the" provider — a single-provider pool's, and the default where none is named.
        self.connection = rented.connection_name
        #: What a record from before connections existed belongs to: the connection the pool's
        #: configuration became the first time this version ran, remembered so a later rename or
        #: a second connection does not reassign those records.
        #: Settled by `claim_records`, under the pool lock; until then, this connection's.
        self.legacy_connection = self.connection
        #: Every name a connection has been configured under, with its provider (D133). At most
        #: one connection per provider, so a record naming a connection that has since been
        #: renamed is found by its provider; one whose provider is gone is never guessed at.
        self.connection_types: dict[str, str] = {name: conn.type for name, conn in rented.providers.items()}
        #: Hosts whose connection could not be listed at a restart, or is no longer configured,
        #: by connection: kept exactly as found, and that connection is not swept, until it can be.
        self.pending_adoption: dict[str, list] = {}
        self._said_pending: dict[str, tuple] = {}
        self.leases = leases
        self.spend = spend
        self.hosts: dict[str, RentedHost] = {}
        self.events = ConnectionEvents(events, self.connection, self.hosts)
        self.label_prefix = rented.label_prefix or f"gpm/{config.pool.name}/"
        #: One demand per workload, and the shared one under None (D115).
        self.units: dict[tuple, Unit] = {(None, None): Unit()}
        #: The workloads that are not over, as the supervisor read them this pass.
        self.workloads: dict[str, Any] = {}
        #: Told a workload (None: the shared one) and why, as its lease is closed at a limit and before
        #: its machines go (D394). The supervisor's to set.
        self.lease_closed: Callable[[Optional[str], str], None] = lambda workload, reason: None
        #: Machines of workloads that went, each with its workload and whether its provider took it
        #: away: their jobs are queued again once the host table says those machines are gone
        #: (`give_back_taken`, D394).
        self.taken: list[tuple[str, str, bool]] = []
        #: Why the last search for a workload's group rented nothing, where its own hours, dollars or
        #: model are the reason (`video_jobs.NONE_WORDS`, D394): its status says so.
        self.why_none: dict[tuple[str, tuple[str, ...]], str] = {}
        #: Workloads whose plan's rules in force keep their rented burst out (S19, D200): it is
        #: not rented, and its hosts drain, as a burst the policy no longer has.
        self.bursts_held_back: set[str] = set()
        #: A rule's steady switch per workload (S19 stage 5b): what its rules want — `local`,
        #: `fixed`, `rented:<kind>`, or None for the plan's own — and where steady is served while
        #: it is handed over. Set by the workloads' pass.
        self.steady_targets: dict[str, Optional[str]] = {}
        self.steady_serving: dict[str, Optional[str]] = {}
        #: Workloads' volumes, as the database keeps them (D116).
        self.workload_store = WorkloadStore(leases.db)
        #: What the request log says a class of machine serves at a latency, read at most every
        #: thirty seconds; and the last rental-kind choice said, per workload (D82's rule).
        self._sizing_cache: dict[tuple, tuple[float, Any]] = {}
        #: Each workload's rented burst, parsed from the policy it was read with (D165).
        self._bursts: dict[str, tuple[Any, Any]] = {}
        self._hardware_cache: Optional[tuple[float, dict[str, str]]] = None
        self._said_kind: dict[tuple, tuple] = {}
        #: The last "no offer holds this group's split" said, per group (D118).
        self._said_unfit: dict[tuple, int] = {}
        #: When each connection's provider last actually reported a charge (spec §4, D318): one
        #: that only *says* it can keeps its wide margin. Read from the spend ledger at a start —
        #: so a restart keeps a margin earned — and moved on by every figure since; a connection
        #: counts as reporting while its last figure is within CHARGES_REMEMBERED_S.
        self.charges_reported_at: dict[str, float] = {}
        #: The last failure to read each connection's charges, as said: said once, not every pass,
        #: and again only once a pass has read them all without one, or the words change (D318).
        self._said_charges: dict[str, str] = {}
        self._charges_read: dict[str, bool] = {}
        #: Released machines' charges (D323): read every so often (substituted in tests), when
        #: they were last, and the last failure said per connection — kept apart from the live
        #: reads', so a plug-in that cannot read a released instance is not said again each time a
        #: live read works in between.
        self.charges_after_release_every_s = CHARGES_AFTER_RELEASE_EVERY_S
        self._charges_after_release_at = 0.0
        self._charges_after_release_turn = -1
        self._said_late_charges: dict[str, str] = {}
        #: How a command is run on a rented host. Substituted in tests; ssh otherwise.
        self.run_on_host = self._ssh_run
        self.push_to_host = self._ssh_push
        #: Where the packed agent is kept between installs, beside the pool's own state.
        self.state_dir = Path(config.request_log).expanduser().resolve().parent
        #: Tests dial the agent through their own transport; nothing else sets this.
        self._agent_transport = None
        #: Sends files uploaded to the pool to a host's agent (D182): the supervisor's, set once it
        #: has made the fleet — `(host_id, agent, tags, report)`.
        self.deliver_uploads: Optional[Any] = None
        #: The hub's read-only token, for a rented machine one of whose builds is a hub file
        #: (D184) — set by the supervisor; None, or answering None, places none.
        self.hub_read_token: Optional[Callable[[], Optional[str]]] = None
        #: The login for an image's private registry, where the operator saved one (D183) — set by
        #: the supervisor; handed only to a provider that declares `private_images`.
        self.registry_login: Optional[Callable[[str], Any]] = None
        #: A container image whose server answered its example input with a server error on one
        #: machine, by (image, example key): that machine and what it said (D331). A second,
        #: other machine saying it remembers the image; a restart forgets the first.
        self._image_suspects: dict[tuple[str, str], tuple[str, str]] = {}
        #: Engine adapters by name, loaded once each.
        self._engines: dict[str, Any] = {}
        #: How a forward is opened — `SshTunnel` here, or through the forwarder (D110), which the
        #: supervisor sets from the pool's configuration.
        self.make_tunnel: Any = SshTunnel
        #: A second forward per host, to the agent on its loopback (D63).
        self.agent_tunnels: dict[str, SshTunnel] = {}
        #: Forwards to rented hosts the provider cannot expose directly, keyed by host id.
        self.tunnels: dict[str, SshTunnel] = {}
        #: Machines that just failed to start or to download, and until when they are skipped.
        #: In memory only: a restart forgets, which costs at most one more try.
        self.avoided: dict[str, tuple[float, str]] = {}
        #: The same, passed over only by a search that limits countries: placed elsewhere (D392).
        self.misplaced: dict[str, tuple[float, str]] = {}
        #: The same for machines whose card slowed itself down (D396), apart: they are skipped only
        #: while `avoid_slowed_machine_days` is above 0.
        self.slowed_machines: dict[str, tuple[float, str]] = {}
        self._value_avoids_restored = False
        #: Models whose build the directory has not measured, from the last size worked out: the
        #: disk check and the download cost leave them out, and the preview says so (D108).
        self.model_sizes_unknown: list[str] = []
        #: Why the last offer search came back empty, when it was not the market's doing: every
        #: connection asked failed. One that failed beside others that answered is in `searching`.
        self.last_offer_error: Optional[str] = None
        #: The last "nothing passed the policy" written down, so a market that has not changed
        #: is not written down again on every pass (D82) — by the demand it was said for (its
        #: lease, workload, and group or profile), so two demands searching differently do not
        #: take turns writing it (D317).
        self._said_nothing_passed: dict[tuple, tuple] = {}
        #: The last refusal before the market written down — "cannot be sized" (D301), or no
        #: accelerator platform left to search for (D303) — for the same reason, by the machine
        #: asked for: (workload, its group) or (None, the shared lease's profile).
        self._said_unsized: dict[tuple, str] = {}
        #: Preparation failures in a row, by the demand a machine was rented for — (its lease, its
        #: workload, its group or profile) — as the kind they said, how many, and when the last was
        #: counted (D313).
        self._failing: dict[tuple, tuple[str, int, float]] = {}
        #: The demands that rent no more, the same failure having come back machine after machine.
        self.renting_stopped: dict[tuple, StoppedRenting] = {}
        #: What the provider was last asked to filter (D123), in words, for what a search says.
        self.last_query_filters: list[str] = []
        #: Why the last attempt to rent rented nothing — for whoever asked, in their words.
        self.last_refusal: Optional[str] = None
        #: The last attempt rented nothing because the workload's budget carried none of its
        #: offers, and nothing else was tried (D126).
        self.last_budget_bound = False
        #: Images a host's agent found not to carry what they were listed as carrying, by image
        #: (D146): not rented again for those needs while this supervisor runs.
        self.images_lacking: dict[str, set[str]] = {}
        #: Profiles of machines given up, each with its lease and when (D211): that lease's next
        #: machine is bought as it, so a replacement holds what the host it replaces held, on the same
        #: engine, rather than whatever the choice of a profile would say afresh. Used by one search.
        self.replacement_profiles: list[tuple[str, Optional[str], float]] = []
        #: The engine's newest releases, where the pool names no image (D177).
        from ..engine_images import ImageTracker

        self.image_tracker = ImageTracker(self.leases.db, self.events)
        #: What each engine release's images load and each build needs, where read (D366).
        from ..architectures import Architectures

        self.architectures = Architectures(self.leases.db)
        #: Which hub repositories anyone can read, so the hub's token goes only where one needs it (D395).
        self.hub_access = HubAccess(self.leases.db)
        #: Each profile whose own image was said removable, with the image that would now do: said
        #: once a pair (D366).
        self._said_image_unneeded: dict[str, str] = {}
        #: The machine history, rebuilt from the logs every few seconds (D69).
        self._history: Optional[dict] = None
        self._history_at = 0.0
        #: By connection, how far measured downloads fell short of advertised ones (D208).
        self._download_ratios: dict[str, tuple[float, int]] = {}
        #: Each connection's searching: its back-off after "too many requests", the provider's own
        #: words for it, and why its last search came back empty (D119, D129).
        self.searching: dict[str, SearchState] = {name: SearchState() for name in self.providers}
        #: How long a search's answer stands for the same question (D206); 0 asks every time.
        self.offer_reuse_s = OFFER_REUSE_S
        #: Connections not rented through while a change to them could not be applied (D174).
        self.paused: set[str] = set()
        #: What is known or estimated to be left in each account, by connection, in dollars (D188):
        #: set by the supervisor's balances, absent where nothing is known. Nothing new is rented
        #: on an account it would not cover an hour of what the pool would run there.
        self.balances: dict[str, float] = {}
        #: When a refusal for an account's balance was last recorded, by connection: said, not repeated.
        self._balance_said: dict[str, float] = {}
        #: By connection, the instances under the pool's label it could not be made to end (D392).
        self._unended: dict[str, set[str]] = {}
        #: The connections nothing is rented on for them, said; and parked hosts whose provider could
        #: not be asked where they are, said.
        self._said_unended: set[tuple[str, str]] = set()  # each connection, to each lease it holds back
        self._said_unplaced: set[str] = set()
        #: The models of the shared lease's rented set that no machine of the operator's in service
        #: holds (D315), and what asks for each now — requests refused `machine_starting` in the
        #: last minute, clip jobs queued — as the supervisor read them this pass. Measurements, not
        #: state: replaced every pass.
        self.only_rented: frozenset[str] = frozenset()
        self.asked_unserved: dict[str, tuple[int, int]] = {}
        #: The last word said for each such model's renting, so a refusal that has not changed is
        #: not written down again every pass (D82's rule); and the hosts already said to be kept.
        self._said_for_model: dict[str, str] = {}
        self._said_kept_alone: set[str] = set()
        self.remember_reported_charges()

    # --- connections (D129) ---

    @property
    def provider(self) -> Provider:
        return self.providers[self.connection]

    @provider.setter
    def provider(self, value: Provider) -> None:
        self.providers[self.connection] = value

    def searchable(self) -> list[str]:
        """The connections a search asks: the enabled ones the pool has a provider for, but for
        one whose change could not be applied — renting there now would put hosts on a plug-in
        the file no longer describes (D136, D174)."""
        return [name for name in self.rented.enabled_connections if name in self.providers and name not in self.paused]

    def provider_for(self, what: Any) -> Provider:
        """The provider a host, an offer or a connection's name belongs to. A record whose
        connection is no longer configured belongs to the only one, where there is only one — a
        renamed connection's hosts; otherwise it cannot be acted on, and saying so is the answer."""
        name = what if isinstance(what, str) else (
            what.connection_name if isinstance(what, RentedHost) else getattr(what, "connection", ""))
        resolved = self.resolve(name or self.legacy_connection)
        if resolved is None:
            raise ProviderError(f"provider connection {name!r} is no longer configured: restore it to manage "
                                "what the pool holds there")
        return self.providers[resolved]

    def resolve(self, name: str) -> Optional[str]:
        """The configured connection a record's connection name is now: itself, or — renamed —
        the one with its provider (D133). None where its provider is no longer configured."""
        if name in self.providers:
            return name
        kind = self.connection_types.get(name)
        return next((n for n, conn in self.rented.providers.items() if kind and conn.type == kind
                     and n in self.providers), None)

    def _at(self, offer: Offer) -> tuple[str, str]:
        """Where a machine is: a machine identifier is unique only within its connection."""
        named = offer.connection or self.legacy_connection
        return (self.resolve(named) or named, offer.machine_id)

    # Before connections, one provider's back-off; kept for whatever reads it as one.
    @property
    def _offer_retry_at(self) -> float:
        return self.searching[self.connection].retry_at

    @_offer_retry_at.setter
    def _offer_retry_at(self, value: float) -> None:
        self.searching[self.connection].retry_at = value

    @property
    def _offer_backoff_s(self) -> float:
        return self.searching[self.connection].backoff_s

    @_offer_backoff_s.setter
    def _offer_backoff_s(self, value: float) -> None:
        self.searching[self.connection].backoff_s = value

    # --- units (D115) ---

    def unit(self, workload: Optional[str] = None, group: Optional[tuple[str, ...]] = None) -> Unit:
        if workload is not None and group is None:
            group = self.first_group(workload)
        key = (workload, group)
        if key not in self.units:
            self.units[key] = Unit(workload=workload, group=group)
        return self.units[key]

    def first_group(self, workload: Optional[str]) -> Optional[tuple[str, ...]]:
        spec = self.workloads.get(workload) if workload is not None else None
        return spec.groups[0].key if spec is not None and spec.groups else None

    def held_back_rows(self, workload: Any = ...) -> list:
        """Records kept at a restart for hosts on a provider not yet asked (D61, D129): hosts the
        pool may still be paying for, so they count against its limits as held hosts do — or a
        pool with one account unreachable would rent past them on the others. Given a workload,
        only its own (None is the shared workload's)."""
        return [r for held in self.pending_adoption.values() for r in held
                if workload is ... or r.workload == workload]

    def held_back_burn(self) -> float:
        return sum(float((r.provider_ref or {}).get("bid_hourly") or r.hourly_rate or 0.0)
                   for r in self.held_back_rows())

    @property
    def adoption_retry_due(self) -> bool:
        """A configured connection still holds hosts back: worth asking again each pass. One no
        longer configured is not — asking every provider for it would never end (D129)."""
        return any(name in self.providers for name in self.pending_adoption)

    def hosts_of(self, workload: Optional[str], group: Optional[tuple[str, ...]] = None) -> list[RentedHost]:
        """The live hosts one demand holds: a workload's, or one group of them (D118)."""
        return [
            h for h in self.hosts.values()
            if not h.released and h.workload == workload and (group is None or group_key(h.models) == group)
        ]

    @staticmethod
    def group_of_host(host: "RentedHost") -> Optional[tuple[str, ...]]:
        """A workload host's group is the models it was bought for (D118)."""
        return group_key(host.models) if host.workload is not None else None

    def workload_profile(self, spec: Any, builds: Optional[Mapping[str, str]] = None) -> Optional[str]:
        """The model profile a workload was created naming, where the file still has it (D211,
        D366): its machines start from that profile's image, with its engine options — through
        the same `image_for`, `architecture_refusal` and `engine_start_command` as the shared
        lease's machines of the profile — and are still the workload's own. None for one that named
        none, whose profile is gone, or whose profile now runs another engine than these builds
        (edited since): its image and options are for that engine, so the engine's own are used."""
        named = (getattr(spec, "plan", None) or {}).get("profile")
        if not isinstance(named, str) or named not in self.rented.model_profiles:
            return None
        if builds is not None and self.config.profile_engine(named) != self.engine_name_for(builds):
            return None
        return named

    @staticmethod
    def policy_profile_of_workload(spec: Any) -> Optional[str]:
        """The profile whose own offer policy a workload's machines are held to (D393): the one it was
        created naming, for as long as the file has it — whichever engine its builds run on now: a
        price or a country stated for it is no less stated for an edit of its builds."""
        named = (getattr(spec, "plan", None) or {}).get("profile")
        return named if isinstance(named, str) else None

    def policy_profile_of(self, host: "RentedHost") -> Optional[str]:
        """The same for a machine the pool holds: its workload's, or the one the shared lease bought
        it as."""
        if host.workload is not None:
            return self.policy_profile_of_workload(self.workloads.get(host.workload))
        return host.profile

    def policy_of_host(self, host: "RentedHost") -> OfferPolicy:
        """The offer policy a machine the pool holds is bid on, restarted and priced by (D393)."""
        return self.rented.policy_of(self.policy_profile_of(host))

    def workload_platform(self, models: Sequence[str], builds: Optional[Mapping[str, str]],
                          cards_per_copy: int, profile: Optional[str] = None) -> Optional[str]:
        """The one platform a workload's machine holding these builds is planned and searched for
        on: the first its builds fit, by the pool's lists but no profile's (D328 (4)). `profile`,
        the one it names, is asked only for what it states of the offer policy (D393)."""
        return next(iter(self.accelerators_for(models, dict(builds) if builds else None,
                                               self.rented.policy_of(profile), cards_per_copy=cards_per_copy)), None)

    def workload_policy(self, models: Sequence[str], builds: Optional[Mapping[str, str]], cards_per_copy: int,
                        profile: Optional[str] = None) -> OfferPolicy:
        """The search a workload's plan prices a machine of these builds by: on its one platform
        (`workload_platform`), placed at the CUDA its image runs at (D339) — the image of the profile
        it named, where it named one (D366), whose own offer-policy values it is held to (D393)."""
        platform = self.workload_platform(models, builds, cards_per_copy, profile)
        return self.policy_for(models, dict(builds) if builds else None, self.rented.policy_of(profile),
                               cards_per_copy=cards_per_copy,
                               profile=profile if platform is not None else None, platform=platform)

    def group_spec(self, workload: Optional[str], group: Optional[tuple[str, ...]]) -> Any:
        spec = self.workloads.get(workload) if workload is not None else None
        if spec is None:
            return None
        return next((g for g in spec.groups if group is None or g.key == group), None)

    def group_ceiling(self, lease: Optional[Lease], workload: Optional[str], group: Optional[tuple[str, ...]]) -> int:
        """The most workers a demand may reach: the lease's for the shared workload; for a group,
        the answers at once its models were asked for (D118) — the lease holds every group's."""
        spec = self.workloads.get(workload) if workload is not None else None
        chosen = self.group_spec(workload, group)
        if spec is None or chosen is None:
            return lease.workers if lease else 0
        wanted = sum(t.parallel for t in spec.targets if t.model in chosen.models)
        return min(wanted, lease.workers) if lease else wanted

    @staticmethod
    def lease_of(open_leases: Sequence[Lease], workload: Optional[str]) -> Optional[Lease]:
        """The lease that may rent for this demand: the shared workload's is the first open lease
        that allows renting and belongs to no workload, as before workloads; a workload's is its own."""
        return next((lease for lease in open_leases if lease.allow_rent and lease.workload == workload), None)

    def unit_order(self, open_leases: Sequence[Lease]) -> list[tuple[Optional[str], Optional[tuple[str, ...]]]]:
        """The shared workload, then each workload in the order its lease was opened, and each of
        its groups in order: the room the pool's caps leave is taken in that order (workloads.md
        §8, D118)."""
        opened = {lease.workload: lease.opened_at for lease in open_leases if lease.workload}
        named = sorted(self.workloads, key=lambda name: (opened.get(name, float("inf")), name))
        return [(None, None), *((name, g.key) for name in named for g in self.workloads[name].groups)]

    # --- money ---

    def margins_of(self, name: Optional[str]) -> tuple[float, float]:
        """A connection's two margins (D318): its own where its entry sets them, else
        `rented.spend`'s — (the narrow one, earned by a reported charge; the wide one)."""
        spend = self.rented.spend
        conn = self.rented.providers.get(name) if name is not None else None
        narrow = conn.cap_safety_margin if conn is not None and conn.cap_safety_margin is not None else None
        wide = (conn.margin_without_reported_charges
                if conn is not None and conn.margin_without_reported_charges is not None else None)
        return (spend.cap_safety_margin if narrow is None else narrow,
                spend.margin_without_reported_charges if wide is None else wide)

    def margin_reason(self, connection: str) -> Optional[str]:
        """Why a connection's spend is held back at its wide margin (spec §4, D318), or None
        where its narrow one is earned: `unconfigured` (a record's connection no longer
        configured), `paused` (a change to it could not be applied, D174), `reports_none` (its
        plug-in declares no charges) or `not_reported` (no figure within CHARGES_REMEMBERED_S —
        this supervisor's, or the ledger's from before it started).

        A provider that *says* it can report but never has keeps the wide margin. Found live:
        the declaration was true of the API in general and false of every instance payload,
        which would have left the cap on estimate-only with the narrow margin, silently."""
        name = self.resolve(connection)
        if name is None:
            return "unconfigured"
        if name in self.paused:
            return "paused"
        if not self.providers[name].capabilities.reports_charges:
            return "reports_none"
        if time.time() - self.charges_reported_at.get(name, float("-inf")) > CHARGES_REMEMBERED_S:
            return "not_reported"
        return None

    def margin(self, connection: Optional[str] = None) -> float:
        """The share of what is spent on a connection that a lease's cap holds back (spec §4,
        D318): its narrow margin once its plug-in reports charges and it has reported one, else
        its wide one. With no connection named — a figure before any is chosen — the widest
        over the connections a search asks (else over every configured one): the most
        conservative, never a narrower one than the money may end up at."""
        if connection is not None:
            narrow, wide = self.margins_of(self.resolve(connection))
            return wide if self.margin_reason(connection) is not None else narrow
        among = self.searchable() or list(self.providers)
        return max((self.margin(name) for name in among), default=self.rented.spend.margin_without_reported_charges)

    def grossed(self, by_connection: Mapping[str, float]) -> float:
        """Dollars spent, each grossed up by its own connection's margin (D318): what a cap or
        budget is held against — reached once this is at it. With every margin alike it is
        the spend over (1 - margin), the rule before."""
        return sum(spent / (1 - self.margin(name)) for name, spent in by_connection.items())

    def blended_margin(self, by_connection: Mapping[str, float]) -> float:
        """The one margin these dollars amount to across their connections — or, with nothing
        spent, the most conservative (`margin()`)."""
        spent, grossed = sum(by_connection.values()), self.grossed(by_connection)
        return 1 - spent / grossed if grossed > 0 else self.margin()

    def stops_at(self, lease: Lease) -> dict[str, float]:
        """Per connection — every one a search asks, and every configured one the lease's spend
        is recorded under — the dollars the lease is ended at if the rest of its budget is spent
        there (D318): what it has spent, and the room left on that connection (`budget_left`).
        On a lease that has spent nothing, the cap less that connection's margin. Spend on a
        connection no longer configured counts in what was spent, but nothing more goes there."""
        counted = {name: c for name, (c, _) in self.lease_spend_by_connection(lease).items()}
        spent, room = sum(counted.values()), lease.max_spend - self.grossed(counted)
        where = set(self.searchable()) | {name for name in counted if self.resolve(name) is not None}
        return {name: spent + room * (1 - self.margin(name)) for name in sorted(where)}

    def stop_line(self, lease: Lease) -> Optional[str]:
        """Where a lease stops, provider by provider, and why each holds back what it does, in
        one sentence for the operator (D318). None for a lease with no dollars to stop at."""
        if lease.max_spend <= 0:
            return None
        stops = self.stops_at(lease)
        cap = f"Of its ${lease.max_spend:.2f} cap, the lease stops at"
        if not stops:
            return (f"{cap} ${lease.max_spend * (1 - self.margin()):.2f} ({_percent(self.margin())} held back): "
                    "no provider connection can be rented from now.")
        days = round(CHARGES_REMEMBERED_S / 86400)
        groups: dict[tuple, list[str]] = {}
        for name, stop in stops.items():
            groups.setdefault((round(stop, 2), self.margin(name), self.margin_reason(name)), []).append(name)
        parts = []
        for (stop, margin, why), names in sorted(groups.items(), key=lambda g: (-g[0][0], g[1])):
            one = len(names) == 1
            words = {
                None: "held back",
                "reports_none": "it reports no charges" if one else "they report no charges",
                "not_reported": (f"it has not reported a charge in the last {days} days" if one
                                 else f"they have not reported a charge in the last {days} days"),
                "paused": "it is paused, a change to it not applied" if one else "they are paused, a change to them not applied",
            }[why]
            narrow = min(self.margins_of(self.resolve(n))[0] for n in names)
            if why == "not_reported" and narrow < margin:
                words += f"; {_percent(narrow)} once {'it has' if one else 'they have'}"
            parts.append(f"${stop:.2f} on {_and(names)} ({_percent(margin)}{' ' if why is None else ': '}{words})")
        if len(parts) == 1:
            return f"{cap} {parts[0]}."
        return (f"{cap} {parts[0]}, at " + ", at ".join(parts[1:])
                + "; spent on several, each provider's share is held back at its own rate.")

    def remember_reported_charges(self) -> None:
        """When each connection last reported a charge, from the spend ledger (D318), so a
        restart keeps the narrow margin a provider earned. A row from before connections is the
        legacy connection's; one written under a name since renamed, the connection its provider
        is now (D133). Read when the fleet is made, and again once `claim_records` has settled
        which connection is the legacy one — every figure since is in the ledger too."""
        at: dict[str, float] = {}
        for named, ts in self.spend.reported_at_by_connection(time.time() - CHARGES_REMEMBERED_S).items():
            name = self.record_connection(named)
            at[name] = max(at.get(name, ts), ts)
        self.charges_reported_at = at

    @property
    def charges_ever_reported(self) -> bool:
        return bool(self.charges_reported_at)

    def record_connection(self, named: Optional[str]) -> str:
        """The connection a ledger or host record is now: a record from before connections is
        the legacy connection's, one renamed since its provider's (D129, D133)."""
        named = named or self.legacy_connection
        return self.resolve(named) or named

    def lease_spend_by_connection(self, lease: Lease) -> dict[str, tuple[float, float]]:
        """Per connection, (the figure the cap is held against, the raw estimate): each host's
        and volume's newest figures, the higher of the pool's estimate and the provider's report
        for each (spec §4), summed under the connection it is on (D318)."""
        hosts: dict[str, dict[str, Any]] = {}
        for row in self.spend.latest_by_host(lease.lease_id):
            host = hosts.setdefault(row["host_id"], {"estimate": 0.0, "reported": 0.0, "connection": None})
            host[row["source"]] = float(row["amount"] or 0.0)
            host["connection"] = host["connection"] or row["connection"]
        out: dict[str, tuple[float, float]] = {}
        for host in hosts.values():
            name = self.record_connection(host["connection"])
            counted, estimate = out.get(name, (0.0, 0.0))
            out[name] = (counted + max(host["estimate"], host["reported"]), estimate + host["estimate"])
        return out

    def lease_spend(self, lease: Lease) -> tuple[float, float]:
        """(the figure caps are enforced on, the raw estimate), over every connection: each
        host's higher of the pool's estimate and the provider's report."""
        by = self.lease_spend_by_connection(lease).values()
        return sum(c for c, _ in by), sum(e for _, e in by)

    def lease_grossed(self, lease: Lease) -> float:
        """A lease's spend, each connection's grossed up by its margin (D318): the lease has
        reached its cap once this is at `max_spend`."""
        return self.grossed({name: counted for name, (counted, _) in self.lease_spend_by_connection(lease).items()})

    def budget_left(self, lease: Lease, connection: Optional[str] = None) -> float:
        """What the lease may still spend on a connection, in that provider's dollars (D318):
        the cap less every connection's spend grossed up by its own margin, less this one's
        margin again. Its sign is the same on every connection — whether anything may be spent
        at all is one answer; how much depends on where. With none named, the most conservative
        (`margin()`): the least it could be wherever a search finds the machine."""
        return (lease.max_spend - self.lease_grossed(lease)) * (1 - self.margin(connection))

    async def record_spend_all(self) -> None:
        """Every live host's spend, under its own lease — open or not. A host draining after its
        lease closed still bills, and the ledger must say so (D115, the review's finding 2)."""
        self._charges_read = {}
        for lease_id in sorted({h.lease_id for h in self.hosts.values() if not h.released and h.lease_id}):
            lease = self.leases.get(lease_id)
            if lease is not None:
                await self.record_spend(lease)
        # A connection whose every read this pass worked may be said again when one next fails;
        # one with a host read and another refused (a plug-in that reads per host) is not (D318).
        for name, every_one in self._charges_read.items():
            if every_one:
                self._said_charges.pop(name, None)
        # A workload's volume bills its storage whether or not a host has it attached (D116): its
        # cost goes on the workload's lease, under the volume's own name.
        now = time.time()
        for volume in self.workload_store.volumes():
            if volume.lease_id and volume.hourly:
                self.spend.record(
                    lease_id=volume.lease_id, host_id=f"volume:{volume.volume_id}", source="estimate",
                    amount=round(volume.hourly * max(0.0, now - volume.created_at) / 3600, 6),
                    connection=volume.connection or self.legacy_connection,
                )

    async def record_spend(self, lease: Lease) -> None:
        for host in self.hosts.values():
            if host.lease_id != lease.lease_id or host.released:
                continue
            host.estimated_spend = host.estimate()
            self.spend.record(
                lease_id=lease.lease_id,
                host_id=host.host_id,
                source="estimate",
                amount=host.estimated_spend,
                connection=host.connection_name,
            )
            # Under the connection the host's provider is now: a host keeps the name it was rented
            # under through a rename (D133).
            connection = self.record_connection(host.connection_name)
            try:
                charges = await self.provider_for(host).reported_charges(host.instance)
            except ProviderError as exc:
                # Still no figure — the pool's estimate, and no margin earned: the safe side —
                # but said (D318). RunPod's read was refused on every pass for weeks unseen.
                self._charges_unreadable(connection, str(exc), host.host_id, host.lease_id)
                self._charges_read[connection] = False
                charges = None
            else:
                self._charges_read.setdefault(connection, True)
            if charges is not None:
                self.charges_reported_at[connection] = time.time()
                host.reported_spend_total = charges.total
                host.charges_read_estimate = host.estimated_spend
                host.reported_spend = max(0.0, charges.total - host.charges_base)
                self.spend.record(
                    lease_id=lease.lease_id,
                    host_id=host.host_id,
                    source="reported",
                    amount=host.reported_spend,
                    connection=host.connection_name,
                )
                drift = host.reported_spend - host.estimated_spend
                if host.estimated_spend > 0 and drift / host.estimated_spend > self.rented.spend.drift_alert:
                    self.events.record(
                        "spend_drift",
                        f"provider reports ${host.reported_spend:.4f} against an estimate of "
                        f"${host.estimated_spend:.4f}",
                        numbers={"reported": host.reported_spend, "estimate": host.estimated_spend},
                        host_id=host.host_id,
                        lease_id=lease.lease_id,
                    )

    def _charges_unreadable(self, name: str, words: str, host_id: str, lease_id: Optional[str]) -> None:
        """A provider's charges could not be read: said once per connection and words, never
        every pass, and said again once a pass has read them all in between (D318)."""
        if self._said_charges.get(name) == words:
            return
        self._said_charges[name] = words
        self.events.record(
            "charges_unreadable",
            f"{name}'s charges could not be read: {words}. Until they can be, its machines are counted "
            "at the pool's own estimate, or the last figure read where higher",
            numbers={"connection": name, "error": words},
            host_id=host_id,
            lease_id=lease_id,
        )

    # --- a machine's charge, read after its release (D323) ---

    def await_charges(self, connection: Optional[str], instance: Instance, host_id: str,
                      lease_id: Optional[str], charges_base: float = 0.0,
                      released_at: Optional[float] = None) -> None:
        """A rented machine is gone: its provider is still asked what it charged for it, for a while
        (D323) — a provider's billing can lag a machine's use, and a short rental released before
        its record appeared kept the pool's estimate, and its provider the wide margin, for ever.
        Only where its plug-in reports charges, and for a machine on a lease: a plug-in that
        reports none is never asked. Kept in the database, so a restart reads it on. Never in the
        way of the release it follows: a failure to write it is logged, and its charge is not read."""
        named = connection or self.legacy_connection
        name = self.resolve(named)
        provider = self.providers.get(name) if name is not None else None
        if provider is None or not lease_id or not getattr(provider.capabilities, "reports_charges", False):
            return
        try:
            self.spend.await_charges(connection=named, instance_id=instance.instance_id, label=instance.label,
                                     machine_id=instance.machine_id, host_id=host_id, lease_id=lease_id,
                                     released_at=released_at if released_at is not None else time.time(),
                                     charges_base=charges_base)
        except Exception as exc:  # noqa: BLE001 — the release it follows is done, whatever this does
            log.warning("%s's charge will not be read after its release: %s", host_id, exc)

    def _after_release(self, host: RentedHost, estimated: float, released_at: float) -> None:
        """A rented machine released, or found gone: after its release's own bookkeeping — its
        `released` event, its prepare lease closed — the pool's estimate to the moment it went (the
        last pass's is up to a pass short of it, and a figure read after its release is held to it,
        D323), and its charge awaited. A failure in either is logged, and the release stands."""
        if host.lease_id:
            try:
                self.spend.record(lease_id=host.lease_id, host_id=host.host_id, source="estimate",
                                  amount=estimated, connection=host.connection_name)
            except Exception as exc:  # noqa: BLE001 — as await_charges
                log.warning("%s's estimate to its release was not written: %s", host.host_id, exc)
        self.await_charges(host.connection_name, host.instance, host.host_id, host.lease_id, host.charges_base,
                           released_at)
        if host.card_slowed:
            try:
                self.avoid_slowed_machine(host, host.card_slowed)  # counted from when it could be rented again
            except Exception as exc:  # noqa: BLE001 — as above: the release stands
                log.warning("%s's machine was not put aside at its release: %s", host.host_id, exc)

    async def read_charges_after_release(self) -> None:
        """Each released machine's charge, asked of its provider every
        `charges_after_release_every_s` until one it says is whole has been read, or until
        CHARGES_AFTER_RELEASE_S after its release (D323). A connection's machines are asked in a
        row, and its first failure ends its turn — said once in its words, asked again next time:
        a plug-in that bills every instance in one list (RunPod's, Vast's) is called once per
        connection, however many machines it awaits. A figure is the machine's reported charge on
        its lease, as one read live is, and its connection has reported a charge: every lease open
        on it is held back at the narrow margin from then, as after a live read (D318). A figure
        never itself starts a rental, and never reopens a lease."""
        now = time.time()
        if now - self._charges_after_release_at < self.charges_after_release_every_s:
            return
        self._charges_after_release_at = now
        by_connection: dict[Optional[str], list[dict[str, Any]]] = {}
        for row in self.spend.awaited():
            by_connection.setdefault(self.resolve(row["connection"]), []).append(row)
        self._charges_after_release_turn += 1
        for name, rows in by_connection.items():
            provider = self.providers.get(name) if name is not None else None
            # A connection no longer configured, or a plug-in that no longer reports charges, is not
            # asked: each of its machines waits out its window, and goes.
            asking = provider is not None and getattr(provider.capabilities, "reports_charges", False)
            # Each turn starts at the next machine: one whose read always fails (a plug-in that reads
            # per instance) holds back the others on its connection for one turn, never all of them.
            first = self._charges_after_release_turn % len(rows)
            rows = rows[first:] + rows[:first]
            failed = False
            for row in rows:
                # Past its window a machine goes only once it was asked this turn — or its
                # connection is not asked at all: one whose turn a failure cut short before it is
                # asked next turn, so the window always ends on a read.
                tried = not asking or not failed
                if asking and not failed:
                    instance = Instance(instance_id=row["instance_id"], label=row["label"], machine_id=row["machine_id"])
                    try:
                        charges = await provider.reported_charges(instance)
                    except Exception as exc:  # noqa: BLE001 — a plug-in's own failure stays its own (D129)
                        failed = True
                        self._late_charges_unreadable(name, row, exc)
                    else:
                        total = getattr(charges, "total", None)
                        if (charges is not None and isinstance(total, (int, float)) and not isinstance(total, bool)
                                and math.isfinite(total)):
                            self._late_charge(name, row, float(total), now)
                            if getattr(charges, "final", False) is True:
                                self.spend.stop_awaiting(row["connection"], row["instance_id"])
                                continue
                if tried and now - float(row["released_at"]) >= CHARGES_AFTER_RELEASE_S:
                    self._stop_awaiting(row, now)
            if asking and not failed:
                self._said_late_charges.pop(name, None)

    def _late_charge(self, name: str, row: Mapping[str, Any], total: float, now: float) -> None:
        """A released machine's charge, read: its connection has reported a charge (D318), and the
        figure, where it changed, is written as the machine's reported charge on its lease — spread
        over the hours it ran (`SpendLedger.record_after_release`), so an hour's or a day's spend
        counts it when it was spent, with when it was read beside it. The lease's spend counts each
        machine at the higher of its two figures, as ever, and a lease still open is held to its cap
        by the pass as for any figure. A figure well above the pool's estimate is said, in figures
        (`spend_drift`), once — and again only a step further."""
        self.charges_reported_at[name] = now
        amount = max(0.0, total - float(row["charges_base"] or 0.0))
        before = self.spend.newest_of(row["lease_id"], row["host_id"])
        reported = before.get("reported")
        if reported is not None and abs(amount - reported) < 1e-6:
            return  # the figure last read: nothing new
        released_at = float(row["released_at"])
        self.spend.record_after_release(lease_id=row["lease_id"], host_id=row["host_id"], connection=row["connection"],
                                        amount=amount, since=reported or 0.0, released_at=released_at, read_at=now)
        estimate = before.get("estimate", 0.0)
        counted = max(estimate, reported or 0.0)
        # As live (D318): above the estimate by more than `drift_alert` of it, and by more than a
        # cent — and above what was counted for it: a figure below one read live adds nothing.
        # Said once for a machine on its lease, and again only once the figure has risen a further
        # such step since it was said, however often it is read and however little each read adds.
        step = max(self.rented.spend.drift_alert * estimate, LATE_DRIFT_FLOOR_USD)
        if (amount - estimate > step and amount > counted + 1e-6
                and ((said := self._late_drift_said(row)) is None or amount - said > step)):
            self.events.record(
                "spend_drift",
                f"{name} reports ${amount:.4f} for {row['host_id']}, read {(now - released_at) / 3600:.1f} h after "
                f"its release, against ${counted:.4f} counted for it (the pool's estimate ${estimate:.4f}): its "
                f"lease counts ${amount - counted:.4f} more",
                numbers={"reported": amount, "estimate": estimate, "counted": counted, "after_release": True,
                         "connection": name, "instance": row["instance_id"]},
                host_id=row["host_id"],
                lease_id=row["lease_id"],
            )

    def _late_drift_said(self, row: Mapping[str, Any]) -> Optional[float]:
        """The figure a released machine's last `spend_drift` said after its release, on its lease
        — from the event log, so a restart does not say it again — or None."""
        found = self.events.db.query(
            "SELECT json_extract(numbers, '$.reported') AS reported FROM events WHERE kind = 'spend_drift' "
            "AND ts >= ? AND host_id = ? AND lease_id = ? AND json_extract(numbers, '$.after_release') = 1 "
            "ORDER BY id DESC LIMIT 1", (float(row["released_at"]), row["host_id"], row["lease_id"]))
        return float(found[0]["reported"]) if found and found[0]["reported"] is not None else None

    def _stop_awaiting(self, row: Mapping[str, Any], now: float) -> None:
        """A released machine's window is over: its charge is asked for no more — and where none
        was ever read for it, said, with the estimate its lease keeps."""
        self.spend.stop_awaiting(row["connection"], row["instance_id"])
        figures = self.spend.newest_of(row["lease_id"], row["host_id"])
        if "reported" in figures:
            return
        self.events.record(
            "charges_not_reported",
            f"no charge was read from {row['connection']} for {row['host_id']} ({row['instance_id']}) in the "
            f"{(now - float(row['released_at'])) / 3600:.0f} h after its release: its lease keeps the pool's "
            f"estimate for it, ${figures.get('estimate', 0.0):.4f}",
            numbers={"connection": row["connection"], "instance": row["instance_id"],
                     "estimate": figures.get("estimate", 0.0)},
            host_id=row["host_id"],
            lease_id=row["lease_id"],
        )

    def _late_charges_unreadable(self, name: str, row: Mapping[str, Any], exc: Exception) -> None:
        """Released machines' charges could not be read: said once per connection and words (as
        D318's), again once a turn has read all of that connection's in between. A plug-in's
        failure that is not a provider error is said by its kind alone: its words are not the
        plug-in's own, and could carry anything."""
        words = str(exc) if isinstance(exc, ProviderError) else f"the plug-in failed ({type(exc).__name__})"
        if self._said_late_charges.get(name) == words:
            return
        self._said_late_charges[name] = words
        self.events.record(
            "charges_unreadable",
            f"{name}'s charges for machines it has released could not be read: {words}. They are asked again "
            f"every {self.charges_after_release_every_s / 60:g} minutes until "
            f"{CHARGES_AFTER_RELEASE_S / 3600:g} h after each release; until then each is counted at the pool's "
            "own estimate, or the last figure read where higher",
            numbers={"connection": name, "error": words, "after_release": True},
            host_id=row["host_id"],
            lease_id=row["lease_id"],
        )

    def charges_after_release(self, lease: Lease) -> float:
        """Of a lease's machines, what their providers reported after each was released (D323):
        each one's newest reported figure, where it was read after its release."""
        return sum(float(row["amount"] or 0.0) for row in self.spend.latest_by_host(lease.lease_id)
                   if row["source"] == "reported" and row.get("read_at") is not None)

    # --- the pass ---

    async def pass_once(
        self,
        ready_workers_higher_tiers: int,
        idle_seconds: dict[str, float],
        busy: Optional[Mapping[str, int]] = None,
        pressure: bool = False,
        load: Optional[Load] = None,
        waiting_by_model: Optional[Mapping[str, int]] = None,
        workloads: Optional[Sequence[Any]] = None,
        loads: Optional[Mapping[str, Load]] = None,
        pressures: Optional[Mapping[str, bool]] = None,
        only_rented: Optional[frozenset[str]] = None,
        asked_unserved: Optional[Mapping[str, tuple[int, int]]] = None,
    ) -> None:
        # What each model's traffic is waiting on, for deciding which model to buy for (D95).
        # Held for this pass only: it is a measurement, not state.
        self._waiting_by_model = dict(waiting_by_model or {})
        # The models only a rented machine could serve, and what asks for them (D315): likewise.
        self.only_rented = frozenset(only_rented or ())
        self.asked_unserved = {model: asked for model, asked in (asked_unserved or {}).items()
                               if model in self.only_rented}
        self._said_kept_alone &= {h.host_id for h in self.hosts.values() if not h.released}
        if workloads is not None:
            self.workloads = {w.name: w for w in workloads if w.active}
        await self.finish_draining(busy or {})
        await self.connect_late()
        await self.beat_deadman_timers()
        await self.sweep_orphans()
        await self.expire_parked()
        await self.release_parked_put_aside()

        await self.record_spend_all()
        # Before the limits, so a lease still open is held to a figure read after a release (D323).
        await self.read_charges_after_release()
        for lease in self.leases.open_leases():
            await self.enforce_lease_limits(lease)
        # Read again: a lease the limits just closed must not rent anything below.
        open_leases = self.leases.open_leases()
        await self.enforce_burst_budgets(open_leases)
        await self.hand_over_steady()
        await self.release_unleased(open_leases, busy or {})

        await self.handle_evictions()
        # Release before acquire, across every demand (spec §3): each unit's tear-down, then each
        # unit's acquisition, in the order their leases were opened (workloads.md §8).
        units = self.unit_order(open_leases)

        def per_unit(values: Optional[Mapping], workload: str, group: Any) -> Any:
            # Keyed by (workload, group); a workload's own name is its first group's (D118).
            values = values or {}
            return values.get((workload, group), values.get(workload) if group == self.first_group(workload) else None)

        for workload, group in units:
            await self.tear_down(
                open_leases, idle_seconds, ready_workers_higher_tiers if workload is None else 0,
                workload=workload, group=group, load=None if workload is None else per_unit(loads, workload, group),
            )
        # And again: a prepared host released above — evicted, idle, or put aside for its card —
        # closed its lease with it (D47), which must rent nothing now.
        open_leases = self.leases.open_leases()
        for workload, group in units:
            await self.acquire(
                open_leases, ready_workers_higher_tiers if workload is None else 0,
                pressure=pressure if workload is None else bool(per_unit(pressures, workload, group)),
                load=load if workload is None else per_unit(loads, workload, group),
                workload=workload, group=group,
            )

    async def release_unleased(self, open_leases: Sequence[Lease], busy: Mapping[str, int]) -> None:
        """A host whose lease is no longer open is drained (D53), whatever demand it served —
        however the lease came to close: its caps, its time, an operator, a workload ended, or
        closed while no supervisor was running. Without this a host nobody's demand looks at
        again bills until its dead-man timer fires (the review's finding 1).

        A parked host of the shared workload is left to its own limits, as before: parking is
        for keeping a machine between runs. A workload's parked host has no run to come back to."""
        open_ids = {lease.lease_id for lease in open_leases}
        for host in list(self.hosts.values()):
            if host.released or host.state == "draining" or host.lease_id in open_ids:
                continue
            if host.state == "parked":
                if host.workload is not None:
                    await self.destroy(host, "its workload's lease is no longer open")
                continue
            if host.state != "ready" or self.makes_only_clips(host):
                # Serving nothing — still coming up, or being re-verified after a restart — so
                # there is nothing to finish: draining would only bill for longer.
                await self.destroy(host, "its lease is no longer open")
                continue
            # A ready host is drained even when the counters read idle: they are from the start of
            # the pass, and the router still routes to it until the next publish (D53).
            await self.drain(host, "its lease is no longer open")

    async def enforce_lease_limits(self, lease: Lease) -> bool:
        """Time or dollars reached → release everything the lease holds. Returns True when
        the lease was closed."""
        by_connection = self.lease_spend_by_connection(lease)
        spent, estimate = sum(c for c, _ in by_connection.values()), sum(e for _, e in by_connection.values())
        counted = {name: c for name, (c, _) in by_connection.items()}
        # Each provider's spend held back at its own margin (D318): the cap is reached once the
        # spend, grossed up connection by connection, is at it — with one margin, spend at the cap
        # less that margin, as before. `limit` is that point for the spend as it is split now.
        margin = self.blended_margin(counted)
        limit = lease.max_spend * (1 - margin)
        # A lease that cannot rent and has no cap — a workload served by hosted APIs alone (D165)
        # or on the operator's reserved workers (D199) — holds hours, not dollars: nothing is
        # billed to it (its hosted budgets are enforced on their own), so $0 spent is not "the cap
        # reached". Found live: such a workload ended on the pass after it was created.
        no_dollars = not lease.allow_rent and lease.max_spend <= 0

        if not no_dollars and _reached(self.grossed(counted), lease.max_spend):
            margins = {name: self.margin(name) for name in counted}
            self.events.record(
                "lease_capped",
                f"spend ${spent:.4f} reached ${limit:.4f} — the cap of ${lease.max_spend:.2f} "
                f"less a {_percent(margin)} margin"
                + (f" ({', '.join(f'{name} {_percent(m)}' for name, m in sorted(margins.items()))}, each on what was "
                   "spent there)" if len(set(margins.values())) > 1 else "")
                + " — so the lease stops before its limit",
                numbers={
                    "spent": spent,
                    "estimate": estimate,
                    "cap": lease.max_spend,
                    "enforced_at": limit,
                    "margin": margin,
                    "margins": margins,
                    "by_connection": counted,
                },
                lease_id=lease.lease_id,
            )
            self.leases.close(lease.lease_id, "dollar cap reached")
            self.lease_closed(lease.workload, "dollar cap reached")
            await self.release_lease(lease, "dollar cap reached")
            return True

        if lease.expired():
            self.events.record(
                "lease_expired",
                f"lease reached its {lease.max_hours}h limit",
                numbers={"max_hours": lease.max_hours},
                lease_id=lease.lease_id,
            )
            self.leases.close(lease.lease_id, "time limit reached")
            self.lease_closed(lease.workload, "time limit reached")
            await self.release_lease(lease, "time limit reached")
            return True
        return False

    async def release_lease(self, lease: Lease, reason: str) -> None:
        for host in list(self.hosts.values()):
            if host.lease_id == lease.lease_id:
                if self.makes_only_clips(host):
                    await self.destroy(host, reason)
                    continue
                # Not destroyed outright: a lease ending is not a reason to drop the requests
                # already running on its host (D53).
                await self.drain(host, reason)

    def makes_only_clips(self, host: RentedHost) -> bool:
        """A workload's machine whose every model makes clips and nothing else (D394). Its workload
        over, its jobs have failed and a clip under way could never be kept: nothing is left to drain
        (D53), and it is destroyed at once."""
        return host.workload is not None and bool(host.models) and all(
            self.config.makes_only_clips(model, host.builds.get(model)) for model in host.models)

    def _taken_from_its_job(self, host: RentedHost, no_fault: bool = True) -> None:
        """A workload's machine going from under the clip it was making: it is queued again (D394),
        once the host table no longer says the machine is ready — with its attempts as they were where
        the provider took it away or the pool gave it up while it served, by no fault of the job's that
        can be told. What was said of a machine first decides, until it is given back."""
        if host.workload is not None and not any(host_id == host.host_id for _, host_id, _ in self.taken):
            self.taken.append((host.workload, host.host_id, no_fault))

    def give_back_taken(self) -> None:
        """The jobs of the machines this pass found gone, queued again (D394): after the host
        table says so, which is what a claim is judged by."""
        while self.taken:
            workload, host_id, no_fault = self.taken[0]
            video_jobs.VideoJobs(self.leases.db).machine_taken(
                workload, host_id, self.config.pool.videos, counted=not no_fault)
            self.taken.pop(0)

    # --- a host that is bad value (D75) ---

    def may_replace(self, host: RentedHost) -> Optional[str]:
        """Why this host may not be given up for bad value now, or None. The bounds D75 sets:
        one at a time — none while another is draining or a host of its demand is coming up, and
        none on a lease until a host on it has become ready since the last; at most
        MAX_VALUE_REPLACEMENTS_PER_LEASE a lease; never the last ready host of its demand; never
        without an open lease that may rent and whose budget and hours cover a replacement."""
        if host.released or host.state != "ready":
            return f"{host.host_id} is {host.state}"
        if any(h.state == "draining" and (h.drain_reason or "").startswith(BAD_VALUE) for h in self.hosts.values()):
            return "another host given up for bad value is still draining: one at a time"
        group = self.group_of_host(host)
        mine = [h for h in self.hosts_of(host.workload, group) if not h.released and h.host_id != host.host_id]
        if any(h.state in ("scheduling", "preparing", "adopting") for h in mine):
            return "a host of the same demand is still being prepared: one at a time"
        if not any(h.state == "ready" for h in mine):
            return "it is the only ready host serving its demand"
        lease = self.leases.get(host.lease_id) if host.lease_id else None
        if lease is None or not lease.is_open or not lease.allow_rent:
            return "its lease is not open for renting"
        # From the event log, so a restart forgets none of it.
        before = [e for e in self.events.recent(200, kind="replaced_for_value") if e.get("lease_id") == lease.lease_id]
        if len(before) >= MAX_VALUE_REPLACEMENTS_PER_LEASE:
            return f"{len(before)} hosts were already given up for bad value on this lease"
        if before:
            last = before[0]["ts"]
            if not any(h.lease_id == lease.lease_id and h.ready_at is not None and h.ready_at > last
                       for h in self.hosts.values() if not h.released):
                return "no host on its lease has become ready since the last one given up: one at a time"
        sizes = self.download_sizes(host.models, host.builds)  # not model_set_gb: it rewrites the unknowns
        ready_h = workload_math.time_to_ready_hours(
            sum(size for size in sizes.values() if size), host.offer.download_mbps or 100.0,
            self.config.workloads.engine_load_s)
        if lease.hours_left() <= ready_h:
            return f"its lease has {lease.hours_left() * 60:.0f} minutes left, too few for a replacement to get ready"
        needed = host.refetch_cost() + host.bid_hourly * ready_h
        # The replacement is rented as any host is, wherever a search finds it: what is left
        # there is at least this, the most conservative margin's (D318).
        left = self.budget_left(lease)
        if left < needed:
            return f"its lease has ${left:.2f} left, less than the ${needed:.2f} a replacement costs to get ready"
        return None

    async def give_up_for_value(self, host: RentedHost, why: str, ratio: Optional[float]) -> None:
        """Drain it, then destroy it; avoid its machine for the rest of its lease, so the next
        round does not buy it straight back; the ordinary allocation rents the replacement — one
        way capacity is acquired, not two (D75)."""
        lease = self.leases.get(host.lease_id) if host.lease_id else None
        minutes = max(60.0, (lease.hours_left() if lease is not None else 1.0) * 60)
        # Where an id names a class of machine (a GPU type in a cloud), avoiding it would bar every
        # host of that class — the good ones' too — for the lease's hours.
        machine = self._capability(host, "machine_ids_are_machines", True)
        if machine:
            self.avoid(host.offer.machine_id, f"given up for bad value: {why}", minutes=minutes)
        self.events.record(
            "replaced_for_value",
            f"{host.host_id} on {host.offer.machine_id} ({host.offer.hardware}) is given up: {why}; "
            "the pool rents its replacement as it rents any host",
            numbers={"machine": host.offer.machine_id, "hardware": host.offer.hardware,
                     "ratio": round(ratio, 2) if ratio is not None else None, "hourly": host.bid_hourly,
                     "avoid_until": time.time() + minutes * 60 if machine else None},
            host_id=host.host_id, lease_id=host.lease_id)
        self.replace_later(host)
        await self.drain(host, f"{BAD_VALUE}: {why}")

    async def drain(self, host: RentedHost, reason: str, then: str = "destroy") -> None:
        """Stop sending this host new work, let what it has finish, then end it.

        The router stops choosing a host that is not `ready`, so publishing `draining` is what
        makes it stop taking new requests; the ones already on it keep their workers until they
        answer. `teardown.drain_timeout_s` bounds the wait — a host that never finishes is
        still billing, so it is ended anyway and that is said plainly.
        """
        if host.state == "draining":
            return
        if host.state not in ("ready", "preparing"):
            await self.destroy(host, reason)  # nothing is being served on it
            return
        host.state = "draining"
        host.drain_until = time.time() + self.rented.teardown.drain_timeout_s
        host.drain_then = then
        host.drain_reason = reason
        self.events.record(
            "draining",
            f"{host.host_id} is draining ({reason}): no new requests, and up to "
            f"{self.rented.teardown.drain_timeout_s:g}s for the ones it has",
            numbers={"drain_timeout_s": self.rented.teardown.drain_timeout_s},
            host_id=host.host_id,
            lease_id=host.lease_id,
        )

    async def finish_draining(self, busy: Mapping[str, int]) -> None:
        """End each draining host once its last request has answered, or time is up."""
        for host in list(self.hosts.values()):
            if host.must_end is not None and not host.released:
                await self.destroy(host, host.must_end)  # nothing it is doing is waited for
                continue
            if host.state != "draining" or host.released:
                continue
            still = busy.get(host.host_id, 0)
            if still <= 0:
                await self._end_drain(host, f"{host.drain_reason}; its work had finished")
            elif host.drain_until is not None and time.time() >= host.drain_until:
                await self._end_drain(
                    host,
                    f"{host.drain_reason}; {still} request(s) had still not finished after "
                    f"{self.rented.teardown.drain_timeout_s:g}s, and it was still billing",
                )

    async def end_now(self, host: RentedHost, reason: str) -> None:
        """Out of service and destroyed, waiting for no request (D392). A destroy that fails is tried
        again by every pass (`finish_draining`), as a drained host's is, and a restart keeps it so."""
        host.must_end = reason
        if host.state != "parked":  # a parked one serves nothing, and bills as parked until it is gone
            host.state, host.drain_until = "draining", time.time()
            host.drain_then, host.drain_reason = "destroy", reason
        await self.destroy(host, reason)

    async def _end_drain(self, host: RentedHost, reason: str) -> None:
        if host.drain_then == "park":
            self._taken_from_its_job(host)  # one it did not finish: the drain was never its doing
            await self.park(host, reason)
        else:
            await self.destroy(host, reason)

    # --- leases ---

    def open_lease(self, **kwargs) -> Lease:
        """Opening a lease goes through the fleet, because only it knows what the provider can
        do — and a lease longer than the dead-man timer can cover is refused outright."""
        limit = self.max_lease_hours()
        requested = kwargs.get("max_hours")
        if limit is not None and requested is not None and requested > limit:
            raise LeaseRefused(
                f"{self._without_deadman()} (it has no instance-scoped credential), so leases are "
                f"limited to {limit}h, not {requested}h"
            )
        if kwargs.get("allow_rent") and not self.rented.set_up:
            # A provider account added before renting was set up rents nothing (D172); a lease
            # that may not rent spends nothing and opens as ever.
            raise LeaseRefused(self.not_set_up())
        return self.leases.open(pool_max_all_in_hourly=self.rented.highest_all_in_hourly, **kwargs)

    def not_set_up(self) -> str:
        """Why nothing is rented yet, and where that is put right."""
        return ("renting is not set up: this pool still needs " + " and ".join(self.rented.setup_missing())
                + " — set them on the console's Rented capacity, or in the file")

    # --- the dead-man timer ---

    def deadman_onstart(self, models: Optional[Sequence[str]] = None, connection: Optional[str] = None,
                        builds: Optional[Mapping[str, str]] = None, profile: Optional[str] = None) -> Optional[str]:
        """The start-up script: the timer armed first, the pool's key, then the engine.

        Where the provider has no instance-scoped credential there is no timer: the pool would
        otherwise have to choose between putting the account credential on a machine it does not
        trust and having none. It does neither — it refuses long leases on that provider instead
        (spec §7) — and the script still carries the pool's way in and the engine's start.
        """
        provider = self.provider_for(connection or self.connection)
        timer = (provider.self_terminate_request(self.rented.teardown.deadman_action)
                 if provider.capabilities.self_terminate else None)
        return onstart_script(
            timer,
            window_s=int(self.rented.teardown.deadman_minutes * 60),
            engine_port=self.port_for(builds),
            public_key=self.pool_public_key(),
            ssh_user=self.rented.ssh_user,
            extra=self.engine_start_command(models, builds, profile),
        )

    def engine_start_command(self, models: Optional[Sequence[str]] = None,
                             builds: Optional[Mapping[str, str]] = None,
                             profile: Optional[str] = None) -> Optional[str]:
        """How the engine is started on a host this pool creates: the operator's `engine_start`
        if there is one, and otherwise the engine's own (D97). vLLM has one — the agent's
        launcher — because starting it means reading what the agent fetched, which is not a
        line an operator should have to get exactly right. For the engine of the builds the
        machine is bought to fetch, with that engine's setup (D211) — and, for the shared lease's
        machine of a profile, the profile's own options beside the engine's (D366)."""
        engine = self.engine_name_for(builds)
        setup = self.config.rented_setup(engine)
        if setup.engine_start:
            return setup.engine_start
        container = self.container_build_for(builds)
        if container is not None and container.start:
            # The build's own start, as an argument list made into one line word by word (D183):
            # in the background, as every engine is, so the start-up script goes on — waiting
            # first, where the agent fetches its weights, until they are all there (D208).
            return container_start_line(container.start, self.rented_weights_dir(builds))
        return self._engine_named(engine).default_start_command(
            port=self.port_for(builds),
            models_dir=hostagent.MODELS_DIR,
            agent_archive=hostagent.ARCHIVE,
            proxy=self.proxy_for(models, engine),
            options=tuple(dict.fromkeys([*setup.engine_options, *self.config.profile_engine_options(profile)])),
        )

    def engine_name_for(self, builds: Optional[Mapping[str, str]] = None) -> str:
        """The engine a new machine fetching these builds runs (D211): the one they name, or
        `rented.engine` where they name none — as for a pool renting without profiles."""
        return self.config.builds_engine(builds) if builds else self.config.rented_engine()

    def container_build_for(self, builds: Optional[Mapping[str, str]] = None) -> Optional[Any]:
        """The container build a machine fetching these builds starts from (D183, D211), or None."""
        return self.config.container_build_of(builds) if builds else self.config.rented_container_build()

    def port_for(self, builds: Optional[Mapping[str, str]] = None) -> int:
        """Where the engine of a machine fetching these builds listens (D92, D211): its setup's
        stated port, else its container build's, else the engine's own default."""
        if not builds:
            return self.engine_port
        engine = self.engine_name_for(builds)
        stated = self.config.rented_setup(engine).engine_port
        if stated is not None:
            return stated
        container = self.container_build_for(builds)
        if container is not None and container.port is not None:
            return container.port
        try:
            return self._engine_named(engine).default_port or 11434
        except Exception:  # noqa: BLE001 - an engine not installed is refused when the file loads
            return 11434

    def rented_weights_dir(self, builds: Optional[Mapping[str, str]] = None) -> Optional[str]:
        """Where a rented container host's agent puts its build's weights (D208), on the machine —
        None where the build carries its own."""
        container = self.container_build_for(builds)
        if container is None or container.weights is None:
            return None
        name = weights_directory(container.weights.hub, container.weights.include)
        return f"{hostagent.MODELS_DIR}/{name}"

    def _outside_models_gb(self, policy: OfferPolicy, models: Sequence[str], builds: Optional[dict[str, str]],
                           cards_per_copy: int, platform: Optional[str] = None) -> float:
        """Of the disk a machine is rented with (`policy.min_disk_gb`), what lies outside the pool's
        models directory (D313): what its builds' needs put there — or, for an engine that
        keeps its models in a store of its own, the whole disk, an operator's larger one included,
        since nothing lands in the models directory."""
        needs = self.needs_of(models, builds, cards_per_copy, platform)
        engine = self._engine_named(self.engine_name_for(builds))
        if self.weights_in_models_dir(engine, builds):
            return needs.outside_models_gb
        return max(float(policy.min_disk_gb), needs.outside_models_gb)

    def weights_through_agent(self, host: RentedHost) -> bool:
        """Whether this host's build waits for weights its agent fetches (D208): a rented container
        host whose build names them. Such a host gets the agent before its server can answer."""
        return self.engine_of(host).name == "container" and self.rented_weights_dir(host.builds or None) is not None

    def agent_never_coming(self, host: RentedHost) -> bool:
        """Whether the pool has stopped trying to put an agent on this host, or never would."""
        return host.agent is None and (not self.rented.agent_on_rented_hosts
                                       or host.agent_attempts >= self.rented.agent_attempts)

    def prepared_by_agent(self, host: RentedHost) -> bool:
        """Whether nothing answers on this host until its agent has done something: fetched what
        its engine serves (D97), installed the engine (S15), or fetched its build's weights (D208).
        Its agent goes on first, and its answering is what proves the machine up."""
        engine = self.engine_of(host)
        return bool(engine.loads_by_restart or getattr(engine, "installed_by_agent", False)
                    or self.weights_through_agent(host))

    def proxy_for(self, models: Optional[Sequence[str]], engine: Optional[str] = None) -> bool:
        """Whether a machine holding these models runs the router in front of one engine
        process per model (D96): where the pool says so, or where it holds several models under
        an engine that serves one per process (D111) — a profile of two is a router of two. For
        the machine's own engine (D211); `rented.engine` where none is said."""
        if self.rented.engine_proxy and (engine is None or engine == self.config.rented_engine()):
            return True  # `rented.engine`'s setting (D96); another engine's machines follow their own rule (D211)
        many = len(models) > 1 if models is not None else False
        runs = self._engine_named(engine) if engine else self.engine
        return many and bool(getattr(runs, "serves_one_model", False))

    def pool_public_key(self) -> Optional[str]:
        """The public half of `rented.ssh_key`, read from the `.pub` beside it."""
        key = public_key_beside(self.rented.ssh_key)
        if key is None and self.rented.ssh_key:
            log.warning("no public key beside %s; rented hosts will only accept the account's keys", self.rented.ssh_key)
        return key

    def unreachable(self, connection: str) -> Optional[str]:
        """Why nothing may be rented on this connection, or None: its provider puts none of the
        account's SSH keys on a machine, and the pool has no key of its own to put there (D210) —
        every machine bought would bill until it was given up as never answering."""
        provider = self.providers.get(self.resolve(connection) or connection)
        if provider is None or not getattr(provider.capabilities, "needs_pool_ssh_key", False):
            return None
        if pool_key_problem(self.rented.ssh_key) is None:
            return None
        return pool_key_missing(self.rented.ssh_key, connection)

    def machine_history(self, refresh_after_s: float = 30.0) -> dict:
        """What each machine has done for this pool (D69), from the logs it already writes.

        Cached for a few seconds: it is read on every market preview and every renting pass,
        and the logs it folds do not move between them.
        """
        now = time.monotonic()
        if self._history is not None and now - self._history_at < refresh_after_s:
            return self._history
        try:
            events = list(reversed(self.events.recent(2000)))
            requests = [
                dict(row)
                for row in self.events.db.query(
                    "SELECT host_id, outcome, latency_ms, tokens_out, generate_ms FROM request_log "
                    "WHERE host_id IS NOT NULL AND (kind IS NULL OR kind = 'chat') ORDER BY id DESC LIMIT ?",
                    (MEASURED_ROWS,),
                )
            ]
        except Exception as exc:  # noqa: BLE001 - a view is never worth failing a bid for
            log.warning("could not build the machine history: %s", exc)
            return {}
        self._history = history.build(events, requests)
        self._download_ratios = download_speed.ratios(events)
        self._history_at = now
        return self._history

    def with_measured_download(self, offer: Offer) -> Offer:
        """The offer judged by the download speed this pool measured (D208): on that machine where it
        has rented it, else by how far its provider's figures have fallen short — the advertised
        figure kept beside it, and in words what the one used rests on."""
        record = self.machine_history().get(offer.machine_id)
        # A machine's own figure only where the provider's identifier names one machine: on RunPod
        # it names a class of cards, and one pod's speed is not every pod's.
        one_machine = getattr(self.provider_for(offer).capabilities, "machine_ids_are_machines", True)
        mbps, basis = download_speed.estimate(
            offer.download_mbps, record.download_mbps if record is not None and one_machine else None,
            self._download_ratios.get(offer.connection))
        if not basis:
            return offer
        return dataclasses.replace(offer, download_mbps=mbps, advertised_download_mbps=offer.download_mbps,
                                   download_basis=basis)

    #: Reports further apart than this start a new stretch of downloading rather than counting the
    #: gap (D208): longer than a pass between two reports through the agent, whatever the grace.
    DOWNLOAD_GAP_S = 60.0

    def download_window_s(self) -> float:
        return max(self.rented.teardown.slow_pull_grace_s, 1.0)

    def note_download(self, host: RentedHost, downloading: bool = True) -> None:
        """Take this host's latest progress, through its agent, into its download meter (D208);
        `downloading` false while nothing moves — between attempts, or once the bytes are in."""
        host.download.note(time.monotonic(), host.progress, self.download_window_s(), downloading,
                           gap_s=self.DOWNLOAD_GAP_S)

    def record_download(self, host: RentedHost, why: str) -> None:
        """Write what this host's download ran at into the decision log, once a rental (D208) — when
        it is prepared, given up for being slow, or destroyed — where enough was seen to say."""
        if host.download.recorded:
            return
        measured = host.download.average()
        if measured is None:
            return
        host.download.recorded = True
        mbps, seconds, moved = measured
        advertised = host.offer.advertised_download_mbps or host.offer.download_mbps
        self.events.record(
            "download_measured",
            f"{host.host_id} downloaded {moved / 1e9:.1f} GB at {mbps:.0f} Mbps over {seconds / 60:.1f} min ({why}); "
            f"its offer advertised {advertised:.0f} Mbps",
            numbers={"machine": host.offer.machine_id, "connection": host.offer.connection, "mbps": round(mbps, 1),
                     "advertised_mbps": advertised, "gb": round(moved / 1e9, 2), "seconds": round(seconds)},
            host_id=host.host_id, lease_id=host.lease_id,
        )
        self._history_at = 0.0  # read again: the next offer on this machine is judged by it

    #: However many cards a machine has, one engine is not launched past this. The per-card
    #: arithmetic is sound and an eight-card machine would otherwise ask for a number no engine
    #: has been measured at.
    MOST_WORKERS_A_HOST_MAY_RUN = 64

    @staticmethod
    def _card_of(hardware: str) -> str:
        """"2x RTX PRO 6000 WS" -> "rtx pro 6000 ws". The count is a fact about the machine;
        what one card runs at once is a fact about the card (D88)."""
        return re.sub(r"^\s*\d+\s*x\s*", "", hardware or "", count=1).strip().lower()

    def workers_for(self, offer: Offer, workload: Optional[str] = None,
                    models: Optional[Sequence[str]] = None) -> tuple[int, str]:
        """How many workers a host rented from this offer would run, and why (spec §2.1) — for a
        workload, no more than the class of machine was measured to serve within its latency
        target (D115); what was not measured is said. A host of several of a workload's models
        runs its group's split: the sum of each model's share (D118)."""
        workers, why = self._workers_for_card(offer)
        spec = self.workloads.get(workload) if workload is not None else None
        if spec is None:
            return workers, why
        chosen = self.group_spec(workload, group_key(models) if models else None)
        if chosen is not None and len(chosen.models) > 1:
            split = ", ".join(f"{m} {chosen.caps.get(m, 0)}" for m in chosen.models)
            return chosen.workers_per_host, f"{why}; its group's split: {split} at once"
        model = chosen.models[0] if chosen is not None else spec.model
        target = spec.target(model) or spec.targets[0]
        if self.config.makes_only_clips(model, (chosen.builds if chosen else spec.builds).get(model)):
            return 1, f"{why}; a machine makes one clip at a time"
        at = self.model_at_latency(offer.hardware, (chosen.builds if chosen else spec.builds).get(model) or model,
                                   target.latency_s, ceiling=workers)
        if at.workers is not None and at.workers < workers:
            return at.workers, f"{why}; held to {at.workers} for the {target.latency_s:g}s target: {at.reasons[0]}"
        return workers, f"{why}; {at.reasons[0]}"

    def per_model_on(self, offer: Offer, spec: Any, models: Sequence[str], builds: dict[str, str]) -> dict[str, int]:
        """How many answers of each model, alone, one host from this offer serves within the
        model's target: measured where the log has it, else the card's own number (D115, D118).

        A measured number no higher measured concurrency refutes is a floor, not a ceiling, and
        the card's own number is used (D156, in `workers_at_latency`): a split host only ever runs
        a model up to its share, so its own answers could otherwise never show the card holds the
        split, and a lost host of a group could never be replaced on the card it was planned on.
        Once the rental's rule only; the plan, which did not use it, sized a model measured at one
        answer at a time at one."""
        card_workers, _ = self._workers_for_card(offer)
        found = {}
        for model in models:
            if self.config.makes_only_clips(model, builds.get(model)):
                found[model] = 1  # one clip at a time on a machine, whatever its card (D394)
                continue
            target = spec.target(model)
            latency = target.latency_s if target is not None else spec.latency_s
            at = self.model_at_latency(offer.hardware, builds.get(model) or model, latency, ceiling=card_workers)
            found[model] = card_workers if at.workers is None else min(card_workers, at.workers)
        return found

    def split_fits_on(self, offer: Offer, spec: Any, group: Any) -> bool:
        """Can a host from this offer run the group's split within every target? Judged by what
        has been measured to fail, not by what a split host has had the chance to show."""
        return workload_math.split_fits(
            group.caps, self.per_model_on(offer, spec, group.models, group.builds))

    def model_at_latency(self, hardware: str, tag: str, latency_s: float, ceiling: int) -> workload_math.AtLatency:
        """What the request log measured for this build on machines of this card: the whole
        answer, by how many answers the host was serving at once (D115) — from answers served
        with nothing else on the host, so a model's curve never carries another's load (D118).
        Rows from before the same-model count was logged are kept."""
        card = self._card_of(hardware)
        # The samples are cached, not the answer: one read of the log serves every target and
        # every ceiling asked of the same card and build within the window.
        key = (card, tag)
        cached = self._sizing_cache.get(key)
        if cached is not None and time.monotonic() - cached[0] < 30.0:
            return workload_math.workers_at_latency(cached[1], latency_s, ceiling)
        host_ids = [host_id for host_id, seen in self._hardware_of_hosts().items() if self._card_of(seen) == card]
        samples: list[tuple[int, float]] = []
        if host_ids:
            marks = ",".join("?" * len(host_ids))
            rows = self.events.db.query(
                f"SELECT concurrency, latency_ms FROM request_log WHERE outcome = 'ok' AND model_served = ? "
                f"AND concurrency IS NOT NULL AND latency_ms IS NOT NULL AND host_id IN ({marks}) "
                "AND (model_concurrency IS NULL OR model_concurrency = concurrency) "
                "ORDER BY id DESC LIMIT ?",
                (tag, *host_ids, MEASURED_ROWS),
            )
            samples = [(int(r["concurrency"]), float(r["latency_ms"]) / 1000) for r in rows]
        # Read once in a while, not once per offer: a search weighs dozens (the review's finding 12).
        self._sizing_cache[key] = (time.monotonic(), samples)
        return workload_math.workers_at_latency(samples, latency_s, ceiling)

    def _hardware_of_hosts(self) -> dict[str, str]:
        """Each rented host's hardware, from the decision log (the `rented` events carry it)."""
        if self._hardware_cache is not None and time.monotonic() - self._hardware_cache[0] < 30.0:
            return self._hardware_cache[1]
        rows = self.events.db.query("SELECT host_id, numbers FROM events WHERE kind = 'rented' AND host_id IS NOT NULL")
        found: dict[str, str] = {}
        for row in rows:
            try:
                hardware = json.loads(row["numbers"] or "{}").get("hardware")
            except ValueError:
                hardware = None
            if hardware:
                found[row["host_id"]] = str(hardware)
        self._hardware_cache = (time.monotonic(), found)
        return found

    def _workers_for_card(self, offer: Offer) -> tuple[int, str]:
        """How many workers a host rented from this offer would run, and why (spec §2.1).

        The first capacity profile the offer matches decides; with none, the rented default,
        which is per card like a profile that names the card (D88, D107).
        """
        # A machine's platform is its offer's (D303), never one typed in `rented.capabilities`.
        capabilities = set(self.capabilities_for(accelerator=offer.accelerator))
        for profile in self.config.capacity_profiles:
            match = profile.match
            if match.hardware is not None and match.hardware.strip().lower() != offer.hardware.strip().lower():
                continue
            if match.gpu is not None and match.gpu.strip().lower() != self._card_of(offer.hardware):
                continue
            if match.min_gpu_memory_gb is not None and offer.gpu_memory_gb < match.min_gpu_memory_gb:
                continue
            if match.capability is not None and match.capability not in capabilities:
                continue
            if match.gpu is not None:
                # Per card, times the cards (D88). A machine with two of them runs twice the
                # work; the second card idling is not what its price was paid for.
                cards = max(1, offer.gpus or 1)
                workers = min(profile.max_workers * cards, self.MOST_WORKERS_A_HOST_MAY_RUN)
                why = (
                    f"capacity profile for {match.gpu}: {profile.max_workers} per card "
                    f"x {cards} card(s)"
                )
                if workers < profile.max_workers * cards:
                    why += f", held at {self.MOST_WORKERS_A_HOST_MAY_RUN}"
                return workers, why + (f" ({profile.note})" if profile.note else "")
            why = f"capacity profile for {match.hardware or 'this hardware'}"
            return profile.max_workers, why + (f" ({profile.note})" if profile.note else "")
        # Per card, like a profile that names the card: a second card left idle is what its
        # price was not paid for, and the engine runs a copy on each (D107).
        cards = max(1, offer.gpus or 1)
        workers = min(self.rented.workers * cards, self.MOST_WORKERS_A_HOST_MAY_RUN)
        why = f"the rented default, {self.rented.workers} per card x {cards} card(s)"
        if workers < self.rented.workers * cards:
            why += f", held at {self.MOST_WORKERS_A_HOST_MAY_RUN}"
        return workers, why + "; no capacity profile matches this hardware"

    def launch_workers_for(self, starts_at: int, workload: Optional[str] = None) -> int:
        """What the engine is *launched* to run at once (D68).

        Under automatic adjustment a host starts at its profile's number and climbs from there,
        and climbing is only free while the engine already has the slots — so the engine is
        started at the most the machine may be asked for. Without it, the engine is launched
        with exactly what the host will be given, as before.
        """
        auto = self.rented.workers_auto
        if not auto.enabled or workload is not None:
            # A workload's host is held to what meets its latency target: climbing past it would
            # trade the target for throughput nobody asked for (D115).
            return starts_at
        return max(starts_at, auto.max)

    def _engine_named(self, name: str) -> Any:
        if name not in self._engines:
            self._engines[name] = get_engine(name)
        return self._engines[name]

    @property
    def engine(self) -> Any:
        """The engine on the machines this fleet buys **next** — not necessarily the pool's
        default (D93). Read from the configuration in force every time: it was once fixed when
        the supervisor started, so a switch to vLLM from the console rented a vLLM image with
        Ollama's start, port and download directory, and a machine that could never serve."""
        return self._engine_named(self.config.rented_engine())

    def engine_of(self, host: "RentedHost") -> Any:
        """The engine this machine was rented to run, whatever the pool buys now."""
        return self._engine_named(host.engine or self.config.rented_engine())

    def accelerators_of(self, engine: Optional[str] = None) -> tuple[str, ...]:
        """The accelerator platforms a machine rented for this engine may be (D303), the first the
        one a search is for: what the engine says its rented image runs on — `cuda` for one that
        says none — held to the platforms `rented.capabilities` names where it names any, and to
        those the search in force allows (`offer_policy.accelerators`, or its search profile's,
        D309): the operator's lists pick among the engine's platforms, in its own
        order, and builds and search move together. `rented.engine`'s where none is said — and
        where that is `container`, rented without profiles, what its one build's image is built for
        (D328)."""
        engine = engine or self.config.rented_engine()
        container = self.config.rented_container_build() if engine == self.config.rented_engine() else None
        return platforms_left(builds_accelerators(self._engine_named(engine), container),
                              self.rented.capabilities, self.rented.policy_in_force.accelerators)

    def runs_on(self, builds: Optional[Mapping[str, str]] = None) -> tuple[str, ...]:
        """The platforms a machine holding these builds runs on (D303, D328): its container
        build's own, where it says what its image is built for, else its engine's."""
        return builds_accelerators(self._engine_named(self.engine_name_for(builds)), self.container_build_for(builds))

    def capabilities_for(self, engine: Optional[str] = None, accelerator: Optional[str] = None) -> frozenset[str]:
        """What a rented machine's builds are resolved against (D303): `rented.capabilities`' own
        labels and the machine's platform — its offer's (`accelerator`), or, before there is an
        offer, the one a machine of this engine is searched for on. Never a platform typed in
        `rented.capabilities`: no machine is made one by that list."""
        platform = accelerator or next(iter(self.accelerators_of(engine)), None)
        return rented_capabilities_of(self.rented.capabilities, platform)

    def capabilities_of(self, host: "RentedHost") -> frozenset[str]:
        """What this machine has (D303): `rented.capabilities`' own labels and the platform it was
        rented as — the one its offer said its cards run, fixed at the rent. A machine rented
        before that was recorded keeps `rented.capabilities` exactly as typed, which is what its
        builds were chosen and its disk sized by: a host alive across the upgrade is not handed
        another build."""
        if not host.platform:
            return frozenset(self.rented.capabilities)
        return rented_capabilities_of(self.rented.capabilities, host.platform)

    def platforms_searched(self, models: Sequence[str], builds: Optional[dict[str, str]] = None,
                           base: Optional[OfferPolicy] = None, profile: Optional[str] = None,
                           cards_per_copy: Optional[int] = None) -> tuple[list[str], dict[str, str]]:
        """Every platform a machine holding these builds is searched for on, in the order searched,
        and each other the lists leave that is not searched, with why (D303, D309, D328).

        What its builds run on (`runs_on`: its engine's platforms, or its container build's own),
        held to `rented.capabilities`, to the search in force's `accelerators` and — for the shared
        lease's machine of a profile — to the profile's own (`rented.profile_accelerators`): **the
        first alone where none of them names a platform**, as every machine was searched (D303);
        every one left where any does, the first searched first and each next only in a pass where
        the one before found no offer that passes. A list `base` brings that the search in force
        does not (a preview's, D122) narrows: it may leave a later platform out, never the first —
        that would move the search to another platform behind the builds' back, so nothing is
        searched (D309).

        A platform is not searched where the builds a machine of it would hold do not fit it — one
        requires another platform, or a model has no build for it — or where the engine starts
        another image there (`image_tag_suffix`, `image_repository`) and the operator pinned one,
        which is taken for the engine's first (D309), or a build needs something of the image that
        only a pinned one can say it carries (D146) — or where the engine's machine of that platform
        runs one copy on one card (`single_card_platforms`) and the machine's copies are split
        across cards (`cards_per_copy`, else its profile's), or the search asks for whole groups of
        cards (D332) — or, after the first, where the engine's agent installs it from locked sets and
        the agent the pool puts on the machine carries none for that platform yet (D335).
        Each platform's builds are resolved as on a machine of it, so builds,
        disk, card and image move with the platform searched."""
        base = base or self.rented.policy_of(profile)
        engine_name = self.engine_name_for(builds)
        engine = self._engine_named(engine_name)
        own = self.rented.profile_accelerators.get(profile) if profile is not None else None
        left = list(rented_platforms(self.runs_on(builds), self.rented.capabilities,
                                     self.rented.policy_in_force.accelerators, own))
        if base.accelerators is not None:
            if left and left[0] not in base.accelerators:
                return [], {}
            left = [p for p in left if p in base.accelerators]
        container = self.container_build_for(builds)
        # An image the operator pinned — for the engine, or the profile's own (D366).
        pinned = container is None and (not self.config.rented_setup(engine_name).tracks_latest
                                        or self.config.profile_image(profile) is not None)
        cards = cards_per_copy if cards_per_copy is not None else self.rented.cards_per_copy(profile)
        single = set(getattr(engine, "single_card_platforms", ()) or ()) if container is None else set()
        platforms: list[str] = []
        skipped: dict[str, str] = {}
        if container is None:
            # A platform the engine says, that the lists would search after the first, but that the
            # agent the pool puts on the machine has no locked set of the engine for yet
            # (D335): not searched, and said so — never the first, which the lists' check
            # refuses the file for.
            said = rented_platforms(engine_platforms_said(engine), self.rented.capabilities,
                                    self.rented.policy_in_force.accelerators, own)
            waiting = platforms_without_a_set(engine, [p for p in said[1:] if base.accelerators is None
                                                       or p in base.accelerators])
            skipped.update({p: no_set_words(engine, [p]) for p in waiting})
        for i, platform in enumerate(left):
            required = sorted({c for v in self._chosen_variants(models, builds, platform=platform).values()
                               for c in v.requires if c in PLATFORM_CAPABILITIES} - {platform})
            # A model with no build for a later platform leaves it out; the first is judged as before.
            missing = [m for m in models if m not in self.builds_of(models, builds, platform=platform)] if i else []
            if required:
                skipped[platform] = f"a build of {', '.join(models)} requires {', '.join(required)}"
            elif missing:
                skipped[platform] = f"the catalog has no build of {', '.join(missing)} a {platform} machine can run"
            elif container is None and platform_image_apart(engine, platform) and (needs := self.config.image_needs(
                    self.builds_of(models, builds, platform=platform).values(), engine_name)):
                # Before a pinned image: one pinned to carry it is what such builds are served from.
                skipped[platform] = (f"a build of {', '.join(models)} needs {', '.join(sorted(needs))} of its image "
                                     f"(D146), and {engine_name}'s own {platform} image is not known to carry it")
            elif pinned and platform_image_apart(engine, platform):
                skipped[platform] = (f"the image pinned for {engine_name} says no platform and is taken for the "
                                     f"engine's first; a {platform} machine starts the engine's own {platform} image, "
                                     "only where none is pinned")
            elif platform in single and (cards > 1 or base.gpus_multiple_of > 1):
                skipped[platform] = (f"a {platform} machine for {engine_name} runs one copy of each model on one card "
                                     "(D332), and "
                                     + (f"each copy is split across {cards} cards" if cards > 1
                                        else f"the search asks for cards in groups of {base.gpus_multiple_of}"))
            else:
                platforms.append(platform)
        return platforms, skipped

    def platforms_for(self, models: Sequence[str], builds: Optional[dict[str, str]] = None,
                      base: Optional[OfferPolicy] = None, profile: Optional[str] = None,
                      cards_per_copy: Optional[int] = None) -> list[str]:
        """Every platform a machine holding these builds is searched for on, in the order searched
        (`platforms_searched`, D328)."""
        return self.platforms_searched(models, builds, base, profile, cards_per_copy)[0]

    def accelerators_for(self, models: Sequence[str], builds: Optional[dict[str, str]] = None,
                         base: Optional[OfferPolicy] = None, profile: Optional[str] = None,
                         cards_per_copy: Optional[int] = None) -> list[str]:
        """The platform a machine holding these builds is searched for first (D303), as the list an
        offer's cards are checked against: the first of `platforms_for` — the one its builds, disk
        and card are chosen for (`capabilities_for`) unless that search finds nothing that passes
        and another is searched in the same pass (D328). Empty where no platform is left:
        nothing passes, and no market is asked (`no_platform_refusal`). One platform a search: a
        machine's builds are chosen before its offer (D111), and for one. `cards_per_copy`: the
        cards each copy spans — a workload group's — else the profile's (`platforms_searched`)."""
        return self.platforms_for(models, builds, base, profile, cards_per_copy)[:1]

    def no_platform_refusal(self, models: Sequence[str], builds: Optional[dict[str, str]] = None,
                            base: Optional[OfferPolicy] = None, profile: Optional[str] = None,
                            cards_per_copy: Optional[int] = None) -> Optional[str]:
        """Why no machine is searched for to hold these builds, where no accelerator platform is
        left to search for (D303) — or None. Said before any market is asked: a search no offer
        could pass spends a provider's search quota (D121) for nothing. Asked with what the search
        is asked with — `cards_per_copy` included (a workload group's) — so the two never disagree."""
        platforms, skipped = self.platforms_searched(models, builds, base, profile, cards_per_copy)
        if platforms:
            return None
        base = base or self.rented.policy_of(profile)
        engine = self.engine_name_for(builds)
        runs_on = self.runs_on(builds)
        container = self.container_build_for(builds)
        held = [c for c in self.rented.capabilities if c in PLATFORM_CAPABILITIES]
        own = self.rented.profile_accelerators.get(profile) if profile is not None else None
        # A platform a list names that the engine says, but that its agent has no locked set for yet
        # (D335): said as the file's check says it, in place of a skip.
        waiting = (platforms_without_a_set(self._engine_named(engine), [*(base.accelerators or ()), *(own or ()),
                                                                        *held])
                   if container is None else [])
        if container is not None and container.accelerators:
            said = [f"the container build {container.tag} is built for {', '.join(runs_on)}"]
        else:
            said = [f"machines rented for {engine} run on {', '.join(runs_on) or 'no platform an offer says'}"
                    + (f" ({no_set_words(self._engine_named(engine), waiting)})" if waiting else "")]
        if held and platforms_left(runs_on, self.rented.capabilities) != runs_on:
            # Said only where it leaves a platform of the engine's out.
            said.append(f"`rented.capabilities` holds them to {', '.join(held)}")
        searched = rented_platforms(runs_on, self.rented.capabilities, self.rented.policy_in_force.accelerators,
                                    own)[:1]
        if searched and len(runs_on) > 1:
            # An engine of more than one platform: its machines are searched for on the first.
            said.append(f"one is searched for on {searched[0]}")
        if base.accelerators is not None:
            said.append(f"`offer_policy.accelerators` allows {', '.join(base.accelerators) or 'none'}")
        if own is not None:
            said.append(f"`rented.profile_accelerators.{profile}` allows {', '.join(own)}")
        required = sorted({c for v in self._chosen_variants(models, builds).values()
                           for c in v.requires if c in PLATFORM_CAPABILITIES})
        if required:
            said.append(f"a build of {', '.join(models)} requires {', '.join(required)}")
        said += [f"{platform} is not searched: {why}" for platform, why in skipped.items()
                 if (not why.startswith("a build of ") or not required) and platform not in waiting]
        return (f"no machine is searched for: {', '.join(said)} — no accelerator platform is left to search "
                "for, and nothing is rented until they agree")

    def port_of(self, host: "RentedHost") -> int:
        return host.engine_port or self.engine_port

    @property
    def engine_port(self) -> int:
        """Where this pool's engine listens on a host it creates — stated, or the engine's own
        default (D92). Keeping the previous engine's port after changing engine would have the
        pool dial a closed door on every machine it rented."""
        return self.config.engine_port()

    @property
    def rented_models(self) -> list[str]:
        """The models the pool may rent **for** (D89, D94).

        With `all` that is the whole set and every host holds it. With `declared` it is what
        `rented.models` names, or the whole set where it names nothing — and each host the pool
        buys is given one of them, not all of them.
        """
        if self.rented.rent_profiles:
            from ..config import rented_profile_models

            return rented_profile_models(self.rented)
        if self.config.pool.models_per_host == "all" or self.rented.models is None:
            return list(self.config.pool.model_set)
        return list(self.rented.models)

    def builds_of(self, models: Sequence[str], builds: Optional[dict[str, str]] = None,
                  engine: Optional[str] = None, platform: Optional[str] = None) -> dict[str, str]:
        """The build a rented host fetches for each of these models: the profile's, where one
        names it (D111), and otherwise the catalog's first for the machine's engine — the one its
        builds name (D211), or `rented.engine`. `platform`: as on a machine of it (D328);
        else of the platform its engine's machines are searched for on first."""
        from ..catalog import variants_for_host

        runs = engine or self.engine_name_for(builds)
        # As on the machine the search is for (D303): of the platform its engine's machines are
        # searched for on, never one typed in `rented.capabilities`.
        variants = variants_for_host(list(models), self.config.catalog, self.capabilities_for(runs, platform), runs)
        chosen = {model: group[0].tag for model, group in variants.items() if group}
        chosen.update({model: tag for model, tag in (builds or {}).items() if model in chosen or model in models})
        return chosen

    def build_sizes(self, models: Sequence[str], builds: Optional[dict[str, str]] = None,
                    platform: Optional[str] = None) -> dict[str, Optional[float]]:
        """Each model's build size in GB, or None where nobody has measured it: the catalog's
        own `size_gb` first, then what the directory measured (D108)."""
        from ..directory import build_sizes_gb

        chosen = self.builds_of(models, builds, platform=platform)
        stated = {
            v.tag: v.size_gb for entry in self.config.catalog.values() for v in entry.variants if v.size_gb
        }
        sizes = build_sizes_gb(self.leases.db, chosen) if chosen else {}
        for model, tag in chosen.items():
            if tag in stated:
                sizes[model] = stated[tag]
        return sizes

    def image_sizes(self, models: Sequence[str], builds: Optional[dict[str, str]] = None,
                    platform: Optional[str] = None) -> dict[str, float]:
        """Each container build's image size in GB, by model, as its registry said when it was checked
        (D331): what a rented machine downloads before its server starts. Only where one was
        read: a model of another engine, or an image never checked, is not here."""
        from ..image_check import remembered

        found: dict[str, float] = {}
        for model, variant in self._chosen_variants(models, builds, platform).items():
            if variant.engine != "container":
                continue
            kept = remembered(self.leases.db, variant.tag)
            if kept is not None and kept.get("size_gb"):
                found[model] = float(kept["size_gb"])
        return found

    def download_sizes(self, models: Sequence[str], builds: Optional[dict[str, str]] = None,
                       platform: Optional[str] = None) -> dict[str, Optional[float]]:
        """`build_sizes`, with a container build's image size where its build's is not known
        (D331): what a rented machine downloads and holds on its disk. Never the card's
        figure — an image's bytes are its libraries and its system, not the memory its model takes."""
        sizes = self.build_sizes(models, builds, platform)
        for model, gb in self.image_sizes(models, builds, platform).items():
            if not sizes.get(model):
                sizes[model] = gb
        return sizes

    def model_set_gb(self, models: Sequence[str], builds: Optional[dict[str, str]] = None,
                     platform: Optional[str] = None, *, images: bool = True) -> float:
        """What these models take to download and on disk, from the sizes of the builds this pool's
        rented engine fetches (D108) — the builds the directory has measured, and a container build's
        image its registry sized (D331; `images=False` leaves it out, for a volume, which
        holds no image). A build none says is left out and said so in `model_sizes_unknown`, rather
        than guessed at."""
        sizes = (self.download_sizes(models, builds, platform) if images
                 else self.build_sizes(models, builds, platform))
        self.model_sizes_unknown = sorted(model for model, size in sizes.items() if size is None)
        return round(sum(size for size in sizes.values() if size), 3)

    def needs_of(
        self, models: Sequence[str], builds: Optional[dict[str, str]] = None, cards_per_copy: int = 1,
        platform: Optional[str] = None,
    ) -> Needs:
        """The least card, cards and disk a machine holding these builds needs (D111, D114) — for
        builds of an engine whose server runs on one card, by that engine's own fit check (D301) —
        its disk sized for each volume what it holds lands on (D313)."""
        engine = self._engine_named(self.engine_name_for(builds))
        sizes = self.build_sizes(models, builds, platform)
        if getattr(engine, "runs_on_one_card", False):
            chosen = self._chosen_variants(models, builds, platform)
            in_turns = {model: v.memory_in_turns_gb for model, v in chosen.items() if v.memory_in_turns_gb}
            needs = pytorch_needs_for(sizes, self._figures_by_commit(engine.name, chosen, platform), in_turns)
        else:
            needs = needs_for(sizes, cards_per_copy, self.build_memory(models, builds, platform))
        stated = self.stated_card_gb(models, builds, platform)
        if stated > needs.card_memory_gb:
            # What a build that needs a card says it needs of memory (D364): never a card
            # with less, whatever its size says — or, unsized, where nothing else would size the card.
            needs = dataclasses.replace(needs, card_memory_gb=stated)
        downloads = self.download_sizes(models, builds, platform)
        if downloads != sizes:
            # A container image its registry sized lands on the machine's disk (D331): the
            # disk counts it; the card searched for stays what the builds' own sizes say.
            needs = dataclasses.replace(
                needs, disk_gb=max(needs.disk_gb, needs_for(downloads, cards_per_copy).disk_gb))
        return placed_on_disk(
            needs,
            # What its agent asks free to install the engine, by its own installer's figure, where it
            # installs one on the machine (S15, D300); the free disk it keeps on each volume.
            install_gb=(agent_install_gb(engine.name, self._sized_platform(engine.name, platform))
                        if getattr(engine, "installed_by_agent", False) else None),
            floor_gb=agent_floor_gb(),
            weights_in_models_dir=self.weights_in_models_dir(engine, builds),
        )

    def stated_card_gb(self, models: Sequence[str], builds: Optional[dict[str, str]] = None,
                       platform: Optional[str] = None) -> float:
        """The most memory any of these builds that needs a card states it needs (`needs: {memory_gb,
        card: true}`), in whole GB — the least card a machine rented for them is searched for with
        (D364); 0 where none states one. On a machine of the operator's own the figure is
        the container's memory limit (D180); a rented container machine is its image, run with no
        limit, and a build that needs a card holds its model there."""
        stated = [v.needs.memory_gb for v in self._chosen_variants(models, builds, platform).values()
                  if v.needs is not None and v.needs.card and v.needs.memory_gb]
        return float(math.ceil(max(stated))) if stated else 0.0

    def weights_in_models_dir(self, engine: Any, builds: Optional[Mapping[str, str]] = None) -> bool:
        """Whether a rented machine's agent fetches its builds into the pool's models directory
        (`hostagent.MODELS_DIR`) — for an engine that loads by restart (D97), one whose builds go on
        the disk the machine was sized for (D301), and a container build whose weights the agent
        fetches (D208) — rather than leaving them to the engine's own store elsewhere on the machine
        (Ollama's, ONNX's). Where they land is where the disk is sized for them (D313), and
        a provider that splits a machine's disk keeps the models directory on its kept volume."""
        return bool(engine.loads_by_restart or getattr(engine, "fetches_into_models_dir", False)
                    or (engine.name == "container" and self.rented_weights_dir(dict(builds) if builds else None)
                        is not None))

    def unsized_refusal(self, models: Sequence[str], builds: Optional[dict[str, str]] = None,
                        cards_per_copy: int = 1, platform: Optional[str] = None) -> Optional[str]:
        """Why no machine is rented for these builds, where the files' size of one of them is not
        known, for an engine whose machine is sized by its one card (D301) — or None. Its disk would
        hold no weights, and its card, with no figure, any card: the machine would bill until its
        weights or its load failed."""
        unsized = self.needs_of(models, builds, cards_per_copy, platform).unsized
        if not unsized:
            return None
        named, them = ", ".join(unsized), "it" if len(unsized) == 1 else "them"
        sized = self._sized_platform(self.engine_name_for(builds), platform)
        return (f"the machine for {named} cannot be sized: the files' size is not known — no `size_gb` in the "
                f"catalog, and no host has held {them} — so neither the disk the weights land on nor, without a "
                f"figure measured on {sized} or a stated `memory_in_turns_gb`, the card can be; nothing "
                f"is rented for {them} until a `size_gb` is written or a host holds {them}")

    def _sized_platform(self, engine: Optional[str] = None, accelerator: Optional[str] = None) -> str:
        """The platform a machine rented for this engine is sized as before it exists (D299): Linux on
        x86_64 with the cards of the accelerator platform it is searched for — `accelerator`, the one a
        search after the first in a pass is for (D328), else the first (`accelerators_of`) — an AMD
        card's figures and set are its own (D335)."""
        return rented_platform(accelerator or next(iter(self.accelerators_of(engine)), None))

    def _figures_by_commit(self, engine: str, chosen: Mapping[str, Any],
                           accelerator: Optional[str] = None) -> dict[str, Optional[float]]:
        """What each build was measured to take loaded on a machine of the platform rented (D299), in
        GB, by its commit — the figure its agent is then sent (`with_memory_figures`), so a machine is
        sized by what its agent is told; None where none was."""
        found: dict[str, Optional[float]] = {}
        platform = self._sized_platform(engine, accelerator)
        for model, variant in chosen.items():
            weights = variant.repositories()
            revision = getattr(weights[0], "revision", None) if weights else None
            figure = build_memory_bytes(self.leases.db, engine, variant.tag, revision, None, platform)
            found[model] = figure / 1e9 if figure else None
        return found

    def _chosen_variants(self, models: Sequence[str], builds: Optional[dict[str, str]] = None,
                         platform: Optional[str] = None) -> dict[str, Any]:
        """The catalog's entry for each build a machine holding these models fetches, by model — of a
        machine of `platform`, where one is given (D328)."""
        chosen = self.builds_of(models, builds, platform=platform)
        found: dict[str, Any] = {}
        for model, tag in chosen.items():
            entry = self.config.catalog.get(model)
            variant = next((v for v in entry.variants if v.tag == tag), None) if entry is not None else None
            if variant is not None:
                found[model] = variant
        return found

    def _one_card_floors(self, models: Sequence[str], builds: Optional[dict[str, str]] = None,
                         platform: Optional[str] = None) -> dict[str, Any]:
        """What a machine for builds of an engine whose server runs on one card must offer beyond
        memory and disk (D301): that one card, at the CUDA its locked sets are built for and the
        compute capability they run on — the bfloat16 floor where a build loads in bfloat16 — and,
        for a clip's builds, the machine's own memory its frames need beside the card. On an AMD
        card (D335) the one whole card alone: CUDA's floors are an NVIDIA card's, an offer
        says no LLVM target to hold one to, and the agent's ROCm set refuses, in words, a card whose
        target it has no libraries for. Empty for any other engine."""
        engine = self._engine_named(self.engine_name_for(builds))
        if not getattr(engine, "runs_on_one_card", False):
            return {}
        chosen = self._chosen_variants(models, builds, platform)
        capability = engine.min_compute_capability
        if any(v.dtype == "bfloat16" for v in chosen.values()):
            capability = engine.bfloat16_compute_capability
        # A whole card: its agent sizes the server by the card's memory as `nvidia-smi` reads it, and
        # on a slice of one (MIG) that reading is not known to be the slice's.
        floors: dict[str, Any] = {"max_gpus": 1, "whole_cards": True, "min_cuda_version": engine.min_cuda_version,
                                  "min_compute_capability": capability}
        if (platform or next(iter(self.accelerators_of(engine.name)), None)) == "rocm":
            del floors["min_cuda_version"], floors["min_compute_capability"]
        rates = [v.fps or self.config.pool.videos.fps for v in chosen.values() if v.task == TEXT_TO_VIDEO]
        if rates:
            # The most frames a job may ask, at the fastest frame rate among the clip builds (D296):
            # a 24 fps model's longest clip is half again the frames of a 16 fps one's. One more than
            # asked, as the agent counts what a pipeline may hand back (D297).
            clips = self.config.pool.videos
            width, _, height = clips.default_size.partition("x")
            frames = min(clips.max_frames, clips.max_seconds * max(rates)) + 1
            floors["min_ram_gb"] = clip_memory_gb(int(width), int(height), frames)
        return floors

    def build_memory(self, models: Sequence[str], builds: Optional[dict[str, str]] = None,
                     platform: Optional[str] = None) -> dict[str, Optional[float]]:
        """What each model's build was seen to take loaded on a machine that held it (D207), or
        None where none has — the estimate from its size is used for those. A `pytorch` build's
        only as measured on a machine like the ones rented (D299): never a Mac's."""
        chosen = self.builds_of(models, builds, platform=platform)
        return (build_memory_gb(self.leases.db, chosen, self._sized_platform(self.engine_name_for(builds), platform))
                if chosen else {})

    def policy_for(
        self, models: Sequence[str], builds: Optional[dict[str, str]] = None,
        base: Optional[OfferPolicy] = None, cards_per_copy: int = 1,
        profile: Optional[str] = None, platform: Optional[str] = None,
    ) -> OfferPolicy:
        """The search for a machine that will hold these models: the search in force — with what
        `profile` states of it for itself (D393), or `base` where one is given — with its
        card-memory and disk minimums raised to what the models need where they are lower
        (D111), and its cards to whole groups of those each model is split across (D114).
        Never lowered — an operator's higher minimum is a choice, and stands. The disk
        searched for is the disk the host is rented with (D108), so it is raised as one.

        For one platform (D303): `platform`, one of `platforms_for`'s — a search after the first
        in a pass (D328) — else the first, of the machine of `profile` where the shared
        lease buys one; the builds are those of a machine of it, and so are its card and disk."""
        base = base or self.rented.policy_of(profile)
        searched = ([platform] if platform is not None
                    else self.accelerators_for(models, builds, base, profile, cards_per_copy))
        platform = next(iter(searched), None)
        needs = self.needs_of(models, builds, cards_per_copy, platform)
        raised: dict[str, Any] = {}
        if needs.card_memory_gb > base.min_gpu_memory_gb:
            raised["min_gpu_memory_gb"] = needs.card_memory_gb
        if needs.disk_gb > base.min_disk_gb:
            raised["min_disk_gb"] = needs.disk_gb
        if cards_per_copy > base.gpus_multiple_of:
            raised["gpus_multiple_of"] = cards_per_copy
        # An engine on one card (D301): its floors, each raised where the operator's is lower — and
        # the cards held to one, whatever the operator allowed.
        for key, floor in self._one_card_floors(models, builds, platform).items():
            said = getattr(base, key)
            if key == "max_gpus":
                if said is None or said > floor:
                    raised[key] = floor
            elif key == "whole_cards":
                if floor and not said:
                    raised[key] = True
            elif key == "min_ram_gb":
                if floor > said:
                    raised[key] = floor
            elif said is None or driver_below(said, floor) is True:
                raised[key] = floor
        # The one accelerator platform the machine's engine and builds run on (D301, D303) — for
        # every engine, whichever image the machine would start from: the operator's list narrowed
        # to it, never widened, and never left unset.
        if base.accelerators is None or searched != list(base.accelerators):
            raised["accelerators"] = searched
        # On a platform where the engine's start runs one copy on one card (vLLM on AMD's cards,
        # D332), a second card would be paid for and never used: held to one, whatever the
        # operator allowed. A split across cards there is refused when the file loads, or the
        # platform not searched for it (`platforms_searched`).
        engine = self._engine_named(self.engine_name_for(builds))
        if searched and searched[0] in (getattr(engine, "single_card_platforms", ()) or ()):
            if base.max_gpus is None or base.max_gpus > 1:
                raised["max_gpus"] = 1
        policy = base.model_copy(update=raised) if raised else base
        # Where a provider places a machine by CUDA version and says no driver (D339), the
        # search asks for the CUDA the machine's image runs at, so its offers say it.
        return policy.placed_at_cuda(self.placement_cuda_for(models, builds, platform, policy, profile))

    @property
    def cards_per_copy_for_new_host(self) -> int:
        """How many cards each copy spans on the next machine: its profile's split (D114)."""
        return self.rented.cards_per_copy(self.profile_for_new_host())

    def next_host_policy(self, base: Optional[OfferPolicy] = None, platform: Optional[str] = None) -> OfferPolicy:
        """The search for the next machine, sized for what it would be bought for — on the first
        platform it is searched for on, or `platform` (D328)."""
        return self.policy_for(
            self.models_for_new_host(), self.builds_for_new_host(), base, self.cards_per_copy_for_new_host,
            self.profile_for_new_host(), platform,
        )

    @property
    def one_model_per_host(self) -> bool:
        """Does a rented host hold a single model (D94)? True where the set is spread across
        hosts and this engine serves one model per process."""
        return (
            self.config.pool.models_per_host != "all"
            and bool(getattr(self.engine, "serves_one_model", False))
        )

    @property
    def hosts_hold_part_of_the_set(self) -> bool:
        """Is each rented host bought for part of the rented set — by profile (D111), or one
        model at a time (D94)? Then which it is bought for, and which may be let go, matter."""
        return bool(self.rented.rent_profiles) or self.one_model_per_host

    @property
    def one_at_a_time_per_profile(self) -> bool:
        """Does the shared lease's one-at-a-time rule hold per profile (D213)? Where it rents to its
        count one machine at a time (not by measured load, D66) as several profiles."""
        return (self.rented.scale.one_at_a_time and self.rented.allocation != "dynamic"
                and len(self.rented.profiles_rented()) > 1)

    def profile_for_new_host(self, lease_id: Optional[str] = None, holds: bool = True) -> Optional[str]:
        """Which profile the next machine is bought as (D111) — D95's rule, over profiles.

        1. **A profile holding a model no host serves** — the first such model in the order the
           operator listed profiles, and the first profile holding it — or, of those, the one this
           lease holds for a host it lost (D211). Availability first.
        2. **Otherwise the profile this lease holds for a host it lost** (D211).
        3. **Otherwise the profile whose models' requests are waiting most.**
        4. **Otherwise the profile with the fewest hosts**, ties to the operator's order.

        Where the shared lease rents one machine at a time, that is one at a time per profile
        (D213): a profile with a machine on its way is passed over while another has none, since a
        machine of one profile never stands in for another's models — except where requests wait
        only for profiles with a machine on their way: a machine nobody asks for is not bought
        instead, and the choice is the profile waited for, whose machine the pass then waits for.
        With every profile's machine on its way, the choice is made over all of them, and nothing is
        rented until one lands. A profile whose builds cannot be sized (D301) is passed over the same
        way, whatever the one-at-a-time rule: it would rent nothing, and the others would wait on it —
        so the lease's machines are bought as the others', and it is chosen, and refused and said, only
        where requests wait for it alone. So is one no accelerator platform is left to search for (D303).

        With a lease, that lease's holds; without one — a preview, the plan — those of the lease the
        shared pass would rent under, so what is shown is what the next rental would buy. `holds=False`: none, for a rental of an
        offer the operator named. Choosing never uses a hold up: the search that follows it does.
        """
        profiles = self.rented.profiles_rented()
        if not profiles:
            return None
        every = list(profiles)
        live = self.hosts_of(None)
        coming = ({host.profile for host in live if host.state in ("scheduling", "preparing")}
                  if self.one_at_a_time_per_profile else set())

        def not_coming(among: list[str]) -> list[str]:
            return [name for name in among if name not in coming] or among

        # A profile whose builds cannot be sized (D301) is passed over while another can be, the way
        # one with a machine on its way is: nothing is rented as it, and choosing it would stop the
        # other profiles' rentals with it — never having a host, it would have the fewest for ever.
        # Requests waiting for it alone still choose it, and the refusal says why. Likewise one no
        # accelerator platform is left to search for (D303): it rents nothing either.
        # So is one whose renting stopped (D313): its machines fail the same way.
        names = not_coming([name for name in every if not self._profile_rents_nothing(name, profiles[name])
                            and not self._profile_stopped(name, lease_id)]
                           or every)
        held = [name for name in self._holds(lease_id, profiles) if name in names] if holds else []
        serving: dict[str, int] = {}
        for host in live:
            for model in self.models_served(host):
                serving[model] = serving.get(model, 0) + 1
        for model in self.rented_models:
            if not serving.get(model):
                holding = [name for name in names if model in profiles[name]]
                if holding:
                    return next((name for name in held if name in holding), holding[0])
        if held:
            return held[0]

        waiting = getattr(self, "_waiting_by_model", {})
        demand = {name: sum(waiting.get(model, 0) for model in profiles[name]) for name in every}
        if any(demand[name] for name in names):
            return max(names, key=lambda name: (demand[name], -names.index(name)))
        if any(demand.values()):
            # Requests wait only for profiles with a machine on its way (D213): that machine may
            # meet them, and one of another profile would be bought for nobody.
            return max(every, key=lambda name: (demand[name], -every.index(name)))

        count = {name: sum(1 for host in live if host.profile == name) for name in names}
        return min(names, key=lambda name: (count[name], names.index(name)))

    def _profile_cannot_be_sized(self, name: str, builds: Mapping[str, str]) -> bool:
        """Is a machine of this profile one no machine is rented as, its builds' size not known (D301)?
        Only an engine whose machine is sized by its one card ever refuses so."""
        if not getattr(self._engine_named(self.engine_name_for(builds)), "runs_on_one_card", False):
            return False
        return self.unsized_refusal(tuple(builds), dict(builds), self.rented.cards_per_copy(name),
                                    self.profile_first_platform(name, builds)) is not None

    def profile_first_platform(self, name: str, builds: Mapping[str, str]) -> Optional[str]:
        """The platform a machine of this profile is searched for on first (`accelerators_for`, D328),
        which its builds, card and disk are sized for — None where none is left to search."""
        return next(iter(self.accelerators_for(tuple(builds), dict(builds), profile=name,
                                               cards_per_copy=self.rented.cards_per_copy(name))), None)

    def _profile_stopped(self, name: str, lease_id: Optional[str]) -> bool:
        """Has renting stopped for machines of this profile on this lease — on any open one, without
        a lease (D313)?"""
        return any(demand[1] is None and demand[2] == name and (lease_id is None or demand[0] == lease_id)
                   and self.stop_in_force(demand) is not None for demand in list(self.renting_stopped))

    def _models_stopped(self, models: Sequence[str]) -> bool:
        """Has renting stopped, on any open lease, for the shared lease's machines bought for these
        models (D313)?"""
        key = group_key(models)
        return any(demand[1] is None and demand[2] == key and self.stop_in_force(demand) is not None
                   for demand in list(self.renting_stopped))

    def _profile_rents_nothing(self, name: str, builds: Mapping[str, str]) -> bool:
        """Is a machine of this profile one no machine is rented as: its builds' size not known
        (D301), no accelerator platform left to search for it on (D303), or its image one that
        failed on a rented machine (D331), or every image it could start from one known not to load a
        build's architecture (D366), or a build of it one no machine could fetch (D395)?"""
        return (self._profile_cannot_be_sized(name, builds)
                or self.no_platform_refusal(tuple(builds), dict(builds), profile=name) is not None
                or self.failed_image_refusal(tuple(builds), builds) is not None
                or self.hub_token_refusal(tuple(builds), builds) is not None
                or self.architecture_refusal(tuple(builds), builds, profile=name) is not None)

    #: How long a given-up host's profile is held for its replacement (D211): long enough for the
    #: next rounds to rent it, short enough that a lease that stopped wanting it moves on.
    REPLACEMENT_HOLD_S = 1800.0

    def replace_later(self, host: RentedHost) -> None:
        """Hold this host's profile for the machine its lease buys to replace it (D211)."""
        if host.profile and not host.workload and host.lease_id:
            self.replacement_profiles.append((host.profile, host.lease_id, time.time()))

    def _holds(self, lease_id: Optional[str], profiles: Mapping[str, Any]) -> list[str]:
        """The profiles this lease holds for hosts it lost, oldest first. A hold whose lease has
        closed, whose profile is no longer rented, or that is older than the hold, is dropped."""
        now = time.time()

        def standing(lease: Optional[str]) -> bool:
            found = self.leases.get(lease) if lease else None
            return found is not None and found.is_open

        self.replacement_profiles = [(p, lease, at) for p, lease, at in self.replacement_profiles
                                     if p in profiles and now - at < self.REPLACEMENT_HOLD_S and standing(lease)]
        if lease_id is None:
            shared = self.lease_of(self.leases.open_leases(), None)
            lease_id = shared.lease_id if shared is not None else None
        return [p for p, lease, _ in self.replacement_profiles if lease_id is not None and lease == lease_id]

    def _use_hold(self, profile: Optional[str], lease_id: str) -> None:
        """A market search is about to run for this lease's machine of `profile`: its hold, if it has
        one, is used up — one search, whatever it finds, so a hold no offer meets cannot keep the
        pool from buying anything else."""
        for i, (held, lease, _) in enumerate(self.replacement_profiles):
            if held == profile and lease == lease_id:
                del self.replacement_profiles[i]
                return

    def _replaced(self, profile: Optional[str]) -> None:
        """Kept for callers that record a rental; a hold is used up by the search that follows it."""

    def builds_for_new_host(self) -> dict[str, str]:
        """The builds the next machine is bought to fetch, where a profile names them."""
        name = self.profile_for_new_host()
        return dict(self.rented.model_profiles[name]) if name else {}

    def models_for_new_host(self) -> tuple[str, ...]:
        """Which models the next machine is bought to serve (D94, D95).

        Where a host holds one, two questions are asked in order, and the order is the point:

        1. **Is any model served by nothing?** Then buy for that one. A model with no host
           cannot be served at all, and no amount of throughput elsewhere makes up for it —
           availability comes before capacity.
        2. **Otherwise, which model's traffic is waiting most?** Measured the same way the pool
           measures whether to rent at all: requests that queued or were refused for queueing.
           Buying for coverage alone would keep adding hosts to a model nobody is asking for.

        Ties go to the order the operator listed them, so the answer is stable and explainable.
        """
        profile = self.profile_for_new_host()
        if profile is not None:
            return tuple(self.rented.model_profiles[profile])
        candidates = self.rented_models
        if not self.one_model_per_host or not candidates:
            return tuple(candidates)
        # Passed over while another can be rented: one whose renting stopped (D313), or whose build no
        # machine could fetch (D395).
        candidates = [name for name in candidates if not self._models_stopped((name,))
                      and self.hub_token_refusal((name,)) is None] or candidates

        serving: dict[str, int] = {name: 0 for name in candidates}
        for host in self.hosts_of(None):
            aside = self.models_aside(host)
            for name in host.models:
                if name in serving and name not in aside:
                    serving[name] += 1

        uncovered = [name for name in candidates if serving[name] == 0]
        if uncovered:
            return (uncovered[0],)

        waiting = getattr(self, "_waiting_by_model", {})
        if any(waiting.get(name) for name in candidates):
            busiest = max(candidates, key=lambda name: (waiting.get(name, 0), -candidates.index(name)))
            return (busiest,)

        fewest = min(candidates, key=lambda name: (serving[name], candidates.index(name)))
        return (fewest,)

    def last_host_serving(self, host: RentedHost, but_not: frozenset[str] = frozenset()) -> bool:
        """Would taking this host leave one of its models with no host at all (D95)?

        Only where a host holds a single model: with the whole set on every host, any remaining
        host still serves everything, and the question does not arise. A host that is being
        released, or is not serving, does not count as cover. `but_not`: models not weighed — a
        shared host's models only a rented machine serves, which go by D64's limits (D315).
        """
        if not self.hosts_hold_part_of_the_set or not host.models:
            return False
        aside = self.models_aside(host)
        for name in host.models:
            if name in but_not or name in aside:
                continue
            others = [
                other for other in self.hosts_of(host.workload)
                if other.host_id != host.host_id
                and other.state in ("ready", "preparing")
                and name in other.models and name not in self.models_aside(other)
            ]
            if not others:
                return True
        return False

    def alone_serving(self, host: RentedHost) -> list[str]:
        """The models no machine of the operator's in service holds (D315) that this host of the
        shared workload alone serves among its rented machines — one ready or on its way counts
        as cover, one leaving does not. Such a host is never surplus to the lease's overflow, and
        goes when unused (D64): the model's next request rents a machine back."""
        if host.workload is not None or not self.only_rented:
            return []
        return [
            name for name in self.models_served(host)
            if name in self.only_rented and not any(
                other.host_id != host.host_id and other.state in ("ready", "scheduling", "preparing")
                and name in self.models_served(other)
                for other in self.hosts_of(None)
            )
        ]

    def models_of(self, host: RentedHost) -> list[str]:
        """What this host was bought to serve, falling back to the rented set for one bought
        before the pool assigned models."""
        return list(host.models) if host.models else self.rented_models

    def image_for(self, offer, tags: Sequence[str] = (),
                  builds: Optional[Mapping[str, str]] = None,
                  platform: Optional[str] = None, profile: Optional[str] = None) -> tuple[Optional[str], str]:
        """Which build of the engine this machine gets, and why (D92).

        With a single `image` the answer never varies, and the driver floor in the offer policy
        is what keeps an unusable machine out. With several, the pool takes the first whose
        driver floor this machine meets — so a newer, faster build is used where it can be, and
        an older machine still gets a build that runs rather than being refused outright.

        Only images carrying what the host's builds need are candidates (D146): speech on vLLM
        needs an image with its audio extra, known before the bid as the driver floor is.

        `platform`: the one the machine was searched for on (D328) — the rental says which
        of its platforms that search was for; else the first its engine's machines may be.

        `profile`: the shared lease's machine of a profile, which starts from the profile's own image
        where it names one (D366) — the operator's pin, never second-guessed. Any other
        image is not chosen where it is known not to list a build's architecture: both the image's
        release registry and the build's configuration read, and the build's architecture missing.
        """
        engine = self.engine_name_for(builds)
        # Whichever way its image is chosen below — a container build's own, the pool's only one,
        # a listed one, a followed line's — the machine's cards are of the platform it was
        # searched for on (D303): the one its builds were chosen for — never another the engine
        # also runs on. The search refused every other already; this holds it here too, in the
        # same words, where the image is chosen, so no path to an image goes round it.
        searched = ([platform] if platform is not None else
                    list(platforms_left(self.runs_on(builds), self.rented.capabilities,
                                        self.rented.policy_in_force.accelerators)[:1]))
        wrong_maker = accelerator_refusal(offer, searched)
        if wrong_maker is not None:
            return None, wrong_maker
        # A container build is its image (D183) — a profile's, whatever `rented.engine` is (D211), or
        # the pool's one where `rented.engine` is `container` — on whichever platform it says it is
        # built for (D328): never the container engine's own platforms' images.
        container = self.container_build_for(builds)
        if container is not None:
            return container.tag, "the container build's own image (D183)"
        # The images of the machine's engine (D211): `rented.engine`'s, or its own setup's.
        setup = self.config.rented_setup(engine)
        needs = self.config.image_needs(tags, engine)
        own = self.config.profile_image(profile)
        if own is not None:
            return self._profile_image_for(own, profile, engine, searched, needs)
        if searched and platform_image_apart(self._engine_named(engine), searched[0]):
            # A machine of another of the engine's platforms, whose image the engine names apart
            # (D309, D332): the engine's own image for it, never one the operator pinned, which
            # is taken for its first.
            image, why = self._platform_image_for(offer, engine, searched[0], setup.tracks_latest, needs)
            lacking = self.architectures.lacking(engine, image, tags) if image is not None else None
            if lacking is not None:
                return None, f"architecture: {refusal_words(engine, image, *lacking, profile)}"
            return image, why
        if setup.tracks_latest and not needs:
            return self._tracked_image_for(offer, engine, tags, profile)
        listed = [i for i in setup.images if needs <= set(i.capabilities)]
        # An image a host's agent found not to carry what it claimed is not rented again for
        # that need: every round would pay for a machine to learn the same thing (D146).
        images = [i for i in listed if not needs & self.images_lacking.get(i.image, set())]
        if not setup.images and not needs:
            image = self.config.rented_image(engine)
            lacking = self.architectures.lacking(engine, image, tags)
            if lacking is not None:
                return None, f"architecture: {refusal_words(engine, image, *lacking, profile)}"
            return image, "the pool's only image"
        # Nor one known not to list a build's architecture (D366): it would download
        # the build and fail to load it.
        loadable = [i for i in images if self.architectures.lacking(engine, i.image, tags) is None]
        if images and not loadable:
            return None, f"architecture: {refusal_words(engine, images[0].image, *self.architectures.lacking(engine, images[0].image, tags), profile)}"
        images = loadable
        if not images:
            if listed:
                return None, (
                    f"image: {', '.join(i.image for i in listed)} — listed as carrying {sorted(needs)} — "
                    "was found by a host's agent not to; correct `rented.images` and the pool rents again"
                )
            return None, (
                f"image: no image of the engine is listed as carrying {sorted(needs)}, which this "
                f"host's builds need"
            )
        chosen = image_for(offer, images)
        if chosen is None:
            wanted = ", ".join(f"{i.image} needs {_driver_need_words(offer, i.min_driver)}" for i in images)
            return None, (
                f"driver: this machine reports {_driver_said(offer)}, and no build "
                f"of the engine runs on it ({wanted})"
            )
        return chosen.image, (
            _driver_met(offer, chosen.min_driver)
            + (f", carries {', '.join(sorted(needs))}" if needs else "")
            + (f" — {chosen.note}" if chosen.note else "")
        )

    def instance_env(self, workers: Optional[int] = None, models: Optional[Sequence[str]] = None,
                     builds: Optional[Mapping[str, str]] = None) -> dict[str, str]:
        """What makes the engine run this many workers at this context, holding the models this
        host is asked for — set at creation on hosts the pool creates (spec §2.2). The engine of
        the builds it fetches (D211)."""
        return self._engine_named(self.engine_name_for(builds)).launch_settings(
            workers=workers if workers is not None else self.rented.workers,
            context=self.rented.context_length,
            n_models=len(models) if models is not None else len(self.rented_models),
            # The pool reaches this engine through a forward into the machine, never across
            # the network, so it binds loopback and nothing a provider publishes leads to it.
            listen=f"127.0.0.1:{self.port_for(builds)}",
        )

    def max_lease_hours(self) -> Optional[float]:
        """Without a dead-man timer, nothing on the host can stop it billing — so leases are
        capped short there. With several connections, a lease is as long as the one that can arm
        a timer allows; the others are not rented from for it (`lease_hours_on`)."""
        if any(self.lease_hours_on(name) is None for name in self.searchable()):
            return None
        return self.rented.teardown.max_hours_without_deadman

    def lease_hours_on(self, connection: str) -> Optional[float]:
        """The longest lease a host on this connection may serve: None where it arms a timer."""
        if self.provider_for(connection).capabilities.self_terminate:
            return None
        return self.rented.teardown.max_hours_without_deadman

    def _without_deadman(self) -> str:
        """For an operator: which provider accounts cannot arm a dead-man timer, as the start of a
        sentence. Never for an application, which is not told where the pool rents."""
        names = [n for n in self.searchable() if self.lease_hours_on(n) is not None] or [self.connection]
        if len(names) == 1:
            return f"provider account {names[0]!r} cannot arm a dead-man timer"
        return f"none of the provider accounts ({', '.join(names)}) can arm a dead-man timer"

    async def beat_deadman_timers(self) -> None:
        """Refresh the timestamp on every live host, over the connection already held.

        A failure here is not fatal: the timer is *meant* to fire when the supervisor cannot
        reach the host.
        """
        for host in list(self.hosts.values()):
            if host.released or host.connection is None:
                continue
            if host.agent is not None:
                # Through the agent where there is one — and *beside* the ssh beat, not instead
                # of it, until the verb has been seen working on a live host (D63).
                detail = await agents.beat(host.agent, transport=self._agent_transport)
                if detail is not None:
                    host.agent_detail = detail
                else:
                    host.agent_beats = True
            try:
                code, output = await self.run_on_host(host, heartbeat_command())
            except Exception as exc:  # noqa: BLE001 - never let a heartbeat take a pass down
                log.warning("heartbeat to %s failed: %s", host.host_id, exc)
                continue
            if code != 0:
                log.warning("heartbeat to %s failed: %s", host.host_id, output.strip())

    async def connect_late(self) -> None:
        """A host its provider gave no address yet is asked again every pass, and its forward
        opened as soon as there is one. Found live on RunPod: a pod's SSH address appears a little
        after the pod is created, and a host asked only at its creation never had a forward — it
        could not be reached, beaten or prepared, and billed until it was given up."""
        for host in list(self.hosts.values()):
            if host.released or host.dial_url or host.state == "parked":
                continue
            try:
                connection = await self.provider_for(host).connection(host.instance)
            except ProviderError as exc:
                log.warning("could not ask where %s is: %s", host.host_id, exc)
                continue
            if not (connection.public_url or connection.ssh_host):
                continue
            host.connection = connection
            host.dial_url = connection.public_url or await self._open_tunnel(host.host_id, connection, host.engine_port)
            if host.dial_url:
                self.events.record(
                    "host_reachable",
                    f"{host.host_id} can be reached now: its provider gave its address only after creating it",
                    host_id=host.host_id, lease_id=host.lease_id)

    async def _open_tunnel(self, host_id: str, connection: ConnectionInfo,
                           port: Optional[int] = None) -> Optional[str]:
        """The default way to a rented host: a supervised forward, so the engine is never
        exposed (hosts-routing-capacity.md §1.3). Returns the local URL the router dials."""
        if not connection.ssh_host:
            return None
        transport = TransportConfig(
            type="tunnel",
            ssh_host=connection.ssh_host,
            ssh_port=connection.ssh_port or 22,
            ssh_user=connection.ssh_user or self.rented.ssh_user,
            ssh_key=self.rented.ssh_key,
            remote_port=port or self.engine_port,
            known_hosts=self.rented.known_hosts,
        )
        tunnel = self.make_tunnel(host_id, transport)
        self.tunnels[host_id] = tunnel
        # A host that is still booting refuses SSH for a while; the forward keeps retrying,
        # and the probe simply finds nothing listening until it is up.
        await tunnel.start(wait_s=1.0)
        return tunnel.local_url

    async def _open_agent_tunnel(self, host_id: str, connection: ConnectionInfo, port: int) -> Optional[str]:
        """The second forward: the agent listens on the host's loopback and nothing else."""
        if not connection.ssh_host:
            return None
        transport = TransportConfig(
            type="tunnel",
            ssh_host=connection.ssh_host,
            ssh_port=connection.ssh_port or 22,
            ssh_user=connection.ssh_user or self.rented.ssh_user,
            ssh_key=self.rented.ssh_key,
            remote_port=port,
            known_hosts=self.rented.known_hosts,
        )
        tunnel = self.make_tunnel(f"{host_id}/agent", transport)
        self.agent_tunnels[host_id] = tunnel
        await tunnel.start(wait_s=1.0)
        return tunnel.local_url

    async def detach_tunnels(self) -> None:
        """The supervisor is going. Forwards kept by the forwarder stay up for the next one
        (D110); forwards run here go with it, as they always did."""
        for tunnel in [*self.agent_tunnels.values(), *self.tunnels.values()]:
            await tunnel.detach()
        self.agent_tunnels.clear()
        self.tunnels.clear()

    def forward_survived(self, host_id: str) -> bool:
        """Is this host's forward one that outlived the last supervisor, still up on the port
        the router dials? Only a forward kept by the forwarder can have (D110)."""
        tunnel = self.tunnels.get(host_id)
        return bool(getattr(tunnel, "reused", False)) and bool(getattr(tunnel, "up", False))

    async def close_tunnel(self, host_id: str) -> None:
        agent_tunnel = self.agent_tunnels.pop(host_id, None)
        if agent_tunnel is not None:
            await agent_tunnel.stop()
        tunnel = self.tunnels.pop(host_id, None)
        if tunnel is not None:
            await tunnel.stop()

    async def _ssh_run(self, host: RentedHost, command: str) -> tuple[int, str]:
        connection = host.connection
        if connection is None or not connection.ssh_host:
            return 1, "no ssh connection for this host"
        return await run_command(
            build_ssh_exec_command(
                ssh_host=connection.ssh_host,
                ssh_port=connection.ssh_port or 22,
                ssh_user=connection.ssh_user,
                ssh_key=self.rented.ssh_key,
                known_hosts=self.rented.known_hosts,
                command=command,
            )
        )

    async def _ssh_push(self, host: RentedHost, data: bytes, path: str) -> tuple[int, str]:
        """Copy one file to a rented host over the connection the pool already has."""
        connection = host.connection
        if connection is None or not connection.ssh_host:
            return 1, "no ssh connection for this host"
        return await run_command(
            build_ssh_exec_command(
                ssh_host=connection.ssh_host,
                ssh_port=connection.ssh_port or 22,
                ssh_user=connection.ssh_user,
                ssh_key=self.rented.ssh_key,
                known_hosts=self.rented.known_hosts,
                command=hostagent.push_command(path),
            ),
            timeout=120.0,
            stdin=data,
        )

    async def install_agent(self, host: RentedHost, *, again: bool = False) -> bool:
        """Put the agent on a host once its SSH answers. Never fatal (D63). `again`: in place of the
        one the pool put there, for a hub token that one was not given (D395) — its tries are the
        caller's to count. True where an agent that ran there before may be gone: replaced, or
        stopped by an install that then failed. False: whatever ran there runs on.

        Tried a few times, because SSH answers before the machine has settled — and then left
        alone. A host that cannot take an agent is not going to start being able to, and
        asking it every pass costs an SSH round trip a pass and fills the log with one host's
        refusal (seen in the simulation: 153 events for two hosts).
        """
        if (host.agent is not None and not again) or not self.rented.agent_on_rented_hosts:
            return False
        if host.agent_attempts >= self.rented.agent_attempts and not again:
            return False
        in_place = self.weights_through_agent(host)
        if self.engine_of(host).name == "container" and not in_place:
            # The machine is the image (D183): its server is the build's, started by its `start`,
            # and an agent there would look for a Docker to run images with. None is put on it —
            # unless the build's weights come from the hub, which only an agent fetches (D208).
            host.agent_detail = "a rented container host is its image alone; it runs without the pool's agent"
            return False
        archive = agentpkg.cached(self.state_dir)
        if archive is None:
            host.agent_detail = "the agent could not be packed on the pool's machine"
            return False
        need = self.need_at_install(host)
        if need is not None and need.needed is None:
            # Asked off the pass, and answered or given up on in minutes: the next pass looks
            # again, and at once — nothing was tried on the machine (D395).
            host.agent_detail = need.why
            host.agent_tried_at = None
            return False
        hub_token = self._held_hub_token() if need is not None and need.needed else None
        try:
            key = await hostagent.install(
                run=lambda command: self.run_on_host(host, command),
                push=lambda data, path: self.push_to_host(host, data, path),
                archive=archive,
                engine_port=self.port_of(host),
                engine=self.engine_of(host).name,
                # Where the agent fetches to, for an engine that does not fetch for itself —
                # the same directory its start command reads (D97) — or one whose builds go on the
                # disk the machine was sized for, not its agent's own default (D301) — as
                # `weights_in_models_dir` says, which sizes that disk (D313).
                models_path=hostagent.MODELS_DIR if (self.engine_of(host).loads_by_restart or in_place
                                                     or getattr(self.engine_of(host), "fetches_into_models_dir", False))
                else None,
                # An engine its agent installs from the locked set it carries (ONNX Runtime, S15).
                installs_engine=bool(getattr(self.engine_of(host), "installed_by_agent", False)),
                hub_token=hub_token,
                # A hub of the operator's own goes to the machine without the token too, while the pool
                # holds one: it was asked, and answered for its own copy, not the public hub's.
                hub_endpoint=hub_endpoint() if hub_token or (
                    need is not None and self._held_hub_token() is not None and hub_endpoint() != DEFAULT_HUB) else None,
                in_place=in_place,
            )
        except hostagent.HostNotReachable as exc:
            # Not an attempt: nothing was learned about the machine, only that it is not up yet.
            host.agent_detail = f"waiting for the machine to accept SSH ({exc})"
            return False
        except hostagent.AgentInstallFailed as exc:
            host.agent_detail = str(exc)
            if again:
                return exc.agent_stopped
            host.agent_attempts += 1
            if host.agent_attempts >= self.rented.agent_attempts:
                # Said once, when the pool has stopped trying — not once a pass.
                self.events.record(
                    "agent_not_installed",
                    f"{host.host_id} is preparing without an agent: {exc}",
                    numbers={"attempts": host.agent_attempts},
                    host_id=host.host_id,
                    lease_id=host.lease_id,
                )
            return exc.agent_stopped
        except Exception as exc:  # noqa: BLE001 - an agent is never worth failing a host for
            host.agent_attempts += 0 if again else 1
            host.agent_detail = f"installing the agent failed: {exc}"
            log.warning("installing the agent on %s failed: %s", host.host_id, exc)
            return False

        # Kept with the token's need as it was decided: what the agent now running was given.
        host.hub_token = {"given": bool(hub_token), "why": need.why} if need is not None else None
        if again:
            host.agent_models = None  # the last one's report, its failures with it
            if (replaced := self.agent_tunnels.pop(host.host_id, None)) is not None:
                await replaced.stop()
        if host.released:
            return True  # given up while the install ran: no forward to a machine that is going
        url = None
        if host.connection is not None:
            url = await self._open_agent_tunnel(host.host_id, host.connection, hostagent.AGENT_PORT)
        if host.released:
            if (opened := self.agent_tunnels.pop(host.host_id, None)) is not None:
                await opened.stop()
            return True
        if url is None:
            host.agent_detail = "the agent is installed but no forward to it could be opened"
            return True
        host.agent = hostagent.RentedAgent(url=url, secret=key)
        host.agent_detail = None
        host.agent_attempts = host.token_tries = 0  # counted afresh should it ever need another
        host.token_tried_at = host.token_failed = None
        self.events.record(
            "agent_installed",
            f"{host.host_id} runs the pool's agent, reached on its own forward",
            numbers={"digest": agentpkg.digest(archive)},
            host_id=host.host_id,
            lease_id=host.lease_id,
        )
        if hub_token:
            # Where the read token went, and for what, is the operator's to know (D184, D395); the
            # token itself, never.
            self.events.record(
                "hub_token_placed",
                f"{host.host_id} was given the hub's read-only token, {need.why}; it leaves with the machine",
                numbers={"repositories": list(need.repositories)},
                host_id=host.host_id,
                lease_id=host.lease_id,
            )
        elif need is not None and self._held_hub_token() is not None:
            self.events.record(
                "hub_token_not_placed",
                f"{host.host_id} was given no hub token: {need.why}",
                host_id=host.host_id,
                lease_id=host.lease_id,
            )
        return True

    def registry_login_for(self, image: str, builds: Optional[Mapping[str, str]] = None) -> Any:
        """The operator's login for `image`'s registry, where it is the image of the container build
        being rented (D183) — that machine's own builds' (D211) — None for any other engine's image,
        or where none is saved."""
        found = getattr(self, "registry_login", None)
        container = self.container_build_for(builds)
        if found is None or container is None or container.tag != image:
            return None
        return found(image)

    def hub_token_need(self, host: RentedHost, tags: Optional[Iterable[str]] = None) -> Optional[TokenNeed]:
        """Whether this machine needs the hub's read-only token — never the write token — for a
        build its agent fetches from the hub (D184, D208): for one repository, at least, that is
        not open to anyone (D395). `tags`: these of its builds alone. None where it fetches none."""
        engine = self.engine_of(host).name
        if engine not in hub_access.GIVEN_TOKEN:
            return None
        wanted = hub_access.repositories(self.config, self.tags_for(host) if tags is None else tags, engine)
        if not wanted:
            return None
        if self._held_hub_token() is None:
            return TokenNeed(False, "the pool holds no read-only hub token")
        return self.hub_access.token_need(wanted)

    def _held_hub_token(self) -> Optional[str]:
        return self.hub_read_token() if self.hub_read_token is not None else None

    def _closed_without_token(self, tags: Iterable[str], engine: str) -> list[str]:
        """The repositories of these builds known to be gated or private, in words, while the pool
        holds no read token for them: no rented machine can fetch them, however often it is tried."""
        if engine not in hub_access.GIVEN_TOKEN or self._held_hub_token() is not None:
            return []
        return self.hub_access.not_public(hub_access.repositories(self.config, tags, engine))[0]

    def hub_token_refusal(self, models: Sequence[str], builds: Optional[Mapping[str, str]] = None) -> Optional[str]:
        """Why no machine is rented to hold these builds, where one is fetched from a repository known
        to be gated or private and no read token is saved (D395) — or None. Said before any market is
        asked: the machine would be refused the file, and given up. One nothing is known of never refuses."""
        if self._held_hub_token() is not None:
            return None
        tags = self.builds_of(models, dict(builds) if builds else None).values()
        closed = self._closed_without_token(tags, self.engine_name_for(builds))
        if not closed:
            return None
        return (f"no machine is rented for {', '.join(models)}: it would fetch from {', '.join(closed)}, and no "
                "read-only hub token is saved — save one that may read it (Models → Model hub tokens)")

    def models_no_machine_can_fetch(self) -> dict[str, str]:
        """The shared workload's models no machine is rented for while no read token is saved, each
        with why (D395): published, so that a request for one is not told a machine is starting. An
        application reads it, so it names no repository: a private one's name is the operator's."""
        if self._held_hub_token() is not None or not self.hub_access.not_public(self.hub_access.known)[0]:
            return {}
        said = {}
        for model in self.rented_models:
            profile, holds = self.machine_for_model(model)
            why = self.hub_token_refusal(holds, self.rented.model_profiles[profile] if profile is not None else None)
            if why is not None:
                said[model] = hub_access.NO_TOKEN_FOR_APPS
        return said

    def to_fetch(self, host: RentedHost) -> Optional[list[str]]:
        """This machine's builds that are not on it, as far as its agent last said — all of them on one
        that never served and has not said — or None where it is not known: one that served before,
        whose agent, put on afresh after a restart of the supervisor, has not said yet."""
        wanted = self.tags_for(host)
        listed = self._listed_on_disk(host)
        reported = (host.agent_models or {}).get("models")
        there = self._there(host)
        there |= {m.get("tag") for m in reported or [] if isinstance(m, dict) and m.get("on_disk")}
        left = sorted(wanted - there)
        if left and host.ready_at is not None and listed is None and reported is None:
            return None
        return left

    @staticmethod
    def _listed_on_disk(host: RentedHost) -> Optional[set[str]]:
        """The builds this machine's agent last said are on its disk, or None where it said nothing of it."""
        engine = (host.last_facts or {}).get("engine")
        listed = engine.get("models_on_disk") if isinstance(engine, dict) else None
        return {m["tag"] for m in listed if isinstance(m, dict) and isinstance(m.get("tag"), str)} if isinstance(
            listed, list) else None

    def _there(self, host: RentedHost) -> set[str]:
        """The builds last said to be on this machine: loaded, or on its disk — a server that was
        started again answers before it has loaded any."""
        return set(host.last_held) | (self._listed_on_disk(host) or set())

    def need_at_install(self, host: RentedHost) -> Optional[TokenNeed]:
        """Whether the agent about to be put on this machine is given the token: for what is still to
        be fetched there alone. A machine that served before goes without until its agent has said
        what is missing (`give_hub_token_late` follows): most have it all."""
        engine = self.engine_of(host).name
        if engine not in hub_access.GIVEN_TOKEN or not hub_access.repositories(self.config, self.tags_for(host), engine):
            return None
        left = self.to_fetch(host)
        if left is None:
            return TokenNeed(False, "it served before, and its agent is to say first whether anything is left to fetch")
        return self.hub_token_need(host, left) or TokenNeed(False, "nothing is left to fetch there from the hub")

    def ask_hub_access(self) -> None:
        """Start asking the hub about the repositories rented machines may fetch, where no recent
        answer is kept — before a machine waits for one. Where the pool holds no token to decide
        about, only of those last said to be closed: one opened since is rented for again."""
        tags = {*self.required_tags, *self.workload_builds()}
        for host in self.hosts.values():
            tags |= self.tags_for(host)
        wanted = hub_access.repositories(self.config, tags)
        if self._held_hub_token() is None:
            wanted = [repository for repository in wanted if self.hub_access.not_public([repository])[0]]
        self.hub_access.ask(wanted)

    #: How long between tries to put an agent on again with the hub's token (D395): the first
    #: `rented.agent_attempts`, and those after them, which a machine that serves is given for as long as it runs.
    TOKEN_SPACING_S = 30.0
    TOKEN_LATER_SPACING_S = 600.0

    def _token_try_due(self, host: RentedHost) -> bool:
        spacing = self.TOKEN_SPACING_S if host.token_tries < self.rented.agent_attempts else self.TOKEN_LATER_SPACING_S
        return host.token_tried_at is None or time.time() - host.token_tried_at >= spacing

    async def give_hub_token_late(self, host: RentedHost, *, refused: bool = False) -> bool:
        """Put the agent on again with the hub's token, where it was given none and a build still to
        be fetched needs it (D395): its builds changed since, or a repository was gated since — asked
        of the hub now where its agent could not fetch one (`refused`). Called off the pass. True where
        the next pass is to look again before anything else is done, or judged, here.

        A try that did not reach the agent leaves it working; one that stopped it leaves a host without
        one. A machine still preparing has `rented.agent_attempts` tries, and is given another agent as
        any host is. One that serves is tried for as long as it runs, and is never given up for this:
        the builds are set aside there meanwhile (`set_aside`), and its other builds are seen to."""
        serving = self.serving(host)
        if (host.hub_token or {}).get("given") and host.agent is not None or host.agent is None and not serving:
            return False
        left = self.to_fetch(host)
        if left is None:
            return False  # its agent says what is missing first
        need = self.hub_token_need(host, left)
        if refused and need is not None and need.needed is False and self._held_hub_token() is not None:
            await self._ask_hub_again(host, left)
            need = self.hub_token_need(host, left)
        needed = host.agent is None or (need is not None and need.needed)
        if serving:
            if not needed or not self._token_try_due(host):
                return refused and self._failed_only_what_is_aside(host)
        elif not needed:
            return need is not None and need.needed is None
        elif host.token_tries >= self.rented.agent_attempts:
            return False  # its agent is asked for the build all the same, and says what the hub said
        elif not self._token_try_due(host):
            return True
        host.token_tries += 1
        host.token_tried_at = time.time()
        before = host.agent
        stopped = await self.install_agent(host, again=True)
        if host.released or (host.agent is not None and host.agent is not before):
            return True
        host.token_failed = host.agent_detail or "it was not said why"
        if stopped:
            host.agent = None  # gone, or its key is: another is put on
        if serving:
            self._say_set_aside(host)
            return host.agent is None or (refused and self._failed_only_what_is_aside(host))
        if stopped or host.token_tries < self.rented.agent_attempts:
            return True
        host.hub_token = {"given": False, "why": "its agent could not be put on again with the hub's token"
                                                 + (f", {need.why}" if need is not None else "") + f": {host.token_failed}"}
        return False

    def _say_set_aside(self, host: RentedHost) -> None:
        """What this machine serves without, and why: once for each build."""
        aside = self.set_aside(host)
        if new := sorted(set(aside) - host.aside_said):
            host.aside_said |= set(new)
            self.events.record(
                "build_unavailable",
                f"{host.host_id} keeps serving what it holds, without {', '.join(new)}: {aside[new[0]]}",
                numbers={"tags": new}, host_id=host.host_id, lease_id=host.lease_id,
            )

    async def _ask_hub_again(self, host: RentedHost, tags: Sequence[str]) -> None:
        """Ask the hub now about what this machine could not fetch. Where it refused the machine a
        file and does not answer this, the answer kept from before is not relied on any more: gated
        since, the machine — and each rented after it — would be given up for want of the token."""
        engine, began = self.engine_of(host).name, time.time()
        await self.hub_access.ask_now(hub_access.repositories(self.config, tags, engine))
        refused = [tag for tag, error in self._agent_errors(host).items() if tag in tags and re.search(r"\((401|403)\)", error)]
        self.hub_access.doubt(hub_access.repositories(self.config, refused, engine), before=began)

    @staticmethod
    def _agent_errors(host: RentedHost) -> dict[str, str]:
        return {str(m.get("tag")): str(m["error"]) for m in (host.agent_models or {}).get("models") or []
                if isinstance(m, dict) and m.get("error")}

    def _failed_only_what_is_aside(self, host: RentedHost) -> bool:
        return set(self._agent_errors(host)) <= set(self.set_aside(host))

    def serving(self, host: RentedHost) -> bool:
        """Whether this machine has served, and has a build of its models still, as far as was last
        said — any the catalog lists, which is what it may be asked for: loaded, or on its disk and
        about to be, its server having been started again. An agent that does not answer now has not
        said that it holds none. How long either is waited for is another question."""
        if host.ready_at is None:
            return False
        there = self._there(host)
        return any(self._listed(name) & there for name in self.models_of(host))

    def _listed(self, model: str) -> set[str]:
        entry = self.config.catalog.get(model)
        return {build.tag for build in entry.variants} if entry is not None else set()

    def set_aside(self, host: RentedHost) -> dict[str, str]:
        """The builds a machine that serves does without, each with why (D395): not on it, and
        its agent, given no token, cannot fetch them — or was stopped as it was put on again, and
        fetches nothing. Worked out from what is so now, never kept: one that arrived, or whose
        repository anyone can read since, or that is no longer this machine's, is not one of them."""
        if getattr(host, "ready_at", None) is None or not self.serving(host):
            return {}
        if host.agent is not None and (host.hub_token or {}).get("given"):
            return {}
        engine = self.engine_of(host).name
        if engine not in hub_access.GIVEN_TOKEN:
            return {}
        failed = f"; putting its agent on again with it failed: {host.token_failed}" if host.token_failed else ""
        found = {}
        for tag in self.to_fetch(host) or []:
            closed, unknown = self.hub_access.not_public(hub_access.repositories(self.config, [tag], engine))
            if closed or (unknown and self._held_hub_token() is not None):
                why = ("for which its agent was given no hub token" if self._held_hub_token() is not None
                       else "and no read-only hub token is saved")
                found[tag] = (f"it is fetched from {', '.join(closed or unknown)}{'' if closed else ' (not known to be public)'}, "
                              f"{why}{failed}")
            elif self.agent_lost(host):
                found[tag] = f"its agent stopped as it was put on again, and nothing else fetches it{failed}"
        return found

    def agent_lost(self, host: RentedHost) -> bool:
        """Whether this serving machine's agent was stopped by a try to put it on again (D395): put
        back by those tries, spaced as they are, and not as on a host that never had one."""
        return host.agent is None and host.token_tries > 0 and self.serving(host)

    def token_try_wanted(self, host: RentedHost) -> bool:
        """Whether a machine that serves is due a try to give its agent the token. What was said and
        counted for builds set aside before is forgotten once they are not."""
        aside = self.set_aside(host)
        host.aside_said &= set(aside)
        if not aside and not self.agent_lost(host):
            host.token_tries, host.token_tried_at, host.token_failed = 0, None, None
            return False
        if self._held_hub_token() is None:
            self._say_set_aside(host)  # no try is made that would say it
        return self._token_try_due(host) and (host.agent is None or self._held_hub_token() is not None)

    def builds_wanted(self, host: RentedHost) -> frozenset[str]:
        """The builds this machine is to hold now: its own (`tags_for`), less those set aside — and in
        place of one set aside, another build of its model that is there, which it serves the model by.
        So a machine is never called ready with nothing loaded."""
        aside = self.set_aside(host)
        wanted = self.tags_for(host) - frozenset(aside)
        if not aside or host.builds:
            return wanted
        there = self._there(host)
        instead = {min(others, key=lambda tag: (tag not in host.last_held, tag))
                   for name, tag in self._build_of_each_model(host).items()
                   if tag in aside and (others := self._listed(name) & there)}
        return wanted | instead

    def _build_of_each_model(self, host: RentedHost) -> dict[str, Optional[str]]:
        """The build this machine is to hold of each of its models: what it was bought with, else the
        catalog's first for it."""
        from ..catalog import variants_for_host

        names = self.models_of(host)
        groups = variants_for_host(names, self.config.catalog, self.capabilities_of(host), self.engine_of(host).name)
        return {name: (host.builds or {}).get(name) or (groups[name][0].tag if groups.get(name) else None) for name in names}

    def models_aside(self, host: RentedHost) -> frozenset[str]:
        """The models a machine that serves does not: the build set aside, and no other of them held."""
        aside = self.set_aside(host)
        if not aside:
            return frozenset()
        return frozenset(name for name, tag in self._build_of_each_model(host).items() if tag in aside
                         and (host.builds or not self._listed(name) & self._there(host)))

    def models_served(self, host: RentedHost) -> list[str]:
        """What this machine was bought to serve, less what it does without (D395)."""
        aside = self.models_aside(host)
        return [name for name in self.models_of(host) if name not in aside]

    def short_of_a_model(self, host: RentedHost) -> bool:
        """Whether this machine serves without one of its models, and the first tries to give it the
        token are spent — or none is saved to try with: it counts then for no worker the lease asks
        for, so another may be rented, and is the first to go once it is surplus. Until then that
        model is on its way there."""
        return bool(self.models_aside(host)) and (
            host.token_tries >= self.rented.agent_attempts
            or bool(self._closed_without_token(self.set_aside(host), self.engine_of(host).name)))

    def workers_counted(self, hosts: Iterable[RentedHost]) -> int:
        return sum(h.workers for h in hosts if not self.short_of_a_model(h))

    #: Lines in a machine's boot output worth repeating when a host never answered. A stuck
    #: host writes thousands of lines and almost all of them are ordinary; these are the ones
    #: that have actually explained a failure.
    _TELLING = (
        "remote port forwarding failed",   # the provider's proxy never published the host
        "no space left",
        "out of memory",
        "cannot allocate",
        "permission denied",
        "failed to start",
        "error response from daemon",
        "cuda",
        "rocm",     # Ollama's ROCm runner, vLLM's ROCm build, on a machine of AMD's cards (D309)
        "amdgpu",
    )

    def _tracked_image_for(self, offer, engine: Optional[str] = None, tags: Sequence[str] = (),
                           profile: Optional[str] = None) -> tuple[Optional[str], str]:
        """The engine's newest release this machine can run (D177): a line with no driver floor
        is taken as it is, the offer policy's floor keeping unusable machines out; lines with one
        are matched to the machine's driver as `rented.images` are (D92). A line whose release is
        known not to list a build's architecture is not one (D366)."""
        from ..config import EngineImage

        engine = engine or self.config.rented_engine()
        shipped = [(self.config.rented_image(engine), None, "the engine's shipped image, until the registry answers")]
        every = self.image_tracker.images(engine, shipped)
        lines = [line for line in every if self.architectures.lacking(engine, line[0], tags) is None]
        if not lines:
            lacking = self.architectures.lacking(engine, every[0][0], tags)
            return None, f"architecture: {refusal_words(engine, every[0][0], *lacking, profile)}"
        floorless = [line for line in lines if line[1] is None]
        if floorless:
            image, _, note = floorless[0]
            return image, f"the engine's newest release — {note}"
        chosen = image_for(offer, [EngineImage(image=i, min_driver=d, note=n) for i, d, n in lines])
        if chosen is None:
            wanted = ", ".join(f"{i} needs {_driver_need_words(offer, d)}" for i, d, _ in lines)
            return None, (f"driver: this machine reports {_driver_said(offer)}, and no release of the "
                          f"engine runs on it ({wanted})")
        return chosen.image, f"{_driver_met(offer, chosen.min_driver)} — {chosen.note}"

    def placement_cuda_for(self, models: Sequence[str], builds: Optional[Mapping[str, str]] = None,
                           platform: Optional[str] = None, policy: Optional[OfferPolicy] = None,
                           profile: Optional[str] = None) -> Optional[str]:
        """The least CUDA version a machine for these models is placed at, where its provider
        places machines by CUDA version and says no driver (D339) — or None where its
        image does not depend on its driver, or it is not of NVIDIA's cards.

        Found by asking `image_for` itself, so it never disagrees with how the image is chosen: a
        machine that says nothing of its driver or CUDA, then one that says each CUDA version the
        pool knows the least driver of, lowest first. None where the first gets an image (the
        image needs no driver: a container build's, the pool's only image, a line with no floor);
        else the first CUDA at which some image runs — the search's least, each offer then
        matched to the image its own CUDA runs. Held at least to what the policy's
        `min_driver_version` needs, which every offer of NVIDIA's cards is held to."""
        if platform != "cuda":
            return None
        tags = list(self.builds_of(models, builds, platform=platform).values())
        said = (policy or self.rented.policy_of(profile)).min_driver_version
        floor = cuda_for_driver(said)
        if said and floor is None:
            return None  # a floor no CUDA is known to meet: an offer saying no driver is refused whatever it says

        def runs(cuda: Optional[str]) -> bool:
            probe = Offer(offer_id="probe", machine_id="probe", hardware="probe", gpus=1, gpu_memory_gb=0.0,
                          disk_gb=0.0, min_bid_hourly=0.0, all_in_hourly=0.0, accelerator="cuda", cuda_version=cuda)
            return self.image_for(probe, tags, builds, platform, profile)[0] is not None

        if runs(None):
            return floor
        for major in sorted(CUDA_DRIVER_FLOORS):
            version = f"{major}.0"
            if (floor is None or driver_below(version, floor) is False) and runs(version):
                return version
        return None

    def _profile_image_for(self, own: Any, profile: Optional[str], engine: str, searched: Sequence[str],
                           needs: frozenset[str]) -> tuple[Optional[str], str]:
        """A profile's own image (D366), as an image the operator pinned is taken: for the
        engine's first platform alone (D303, D309), carrying what its builds need where it says it
        does (D146), and not again for a need a host's agent found it lacks. No driver is matched — it
        says no floor, and the search's `min_driver_version` keeps unusable machines out — and no
        architecture is checked: the pin is the operator's word."""
        where = f"rented.profile_images.{profile}"
        if searched and platform_image_apart(self._engine_named(engine), searched[0]):
            return None, (f"image: machines of the profile are searched for on {searched[0]}, and {where} says no "
                          "platform — it is taken for the engine's first")
        if needs and not needs <= set(own.capabilities):
            return None, f"image: {where} ({own.image}) is not listed as carrying {sorted(needs)}, which this host's builds need"
        if needs & self.images_lacking.get(own.image, set()):
            return None, (f"image: {where} ({own.image}) — listed as carrying {sorted(needs)} — was found by a host's "
                          "agent not to; correct its `capabilities` and the pool rents again")
        return own.image, (f"the profile's own image ({where})"
                           + (f", carries {', '.join(sorted(needs))}" if needs else ""))

    def architecture_refusal(self, models: Sequence[str], builds: Optional[Mapping[str, str]] = None,
                             profile: Optional[str] = None, platform: Optional[str] = None) -> Optional[str]:
        """Why no machine is rented to hold these builds, where every image it could start from is
        known not to list one of their architectures (D366) — or None. Said before any
        market is asked: a machine would download the build — hundreds of gigabytes, for the models
        this is for — and then fail to load it. Unknown on either side never refuses."""
        from ..architectures import images_for, known_lacking

        engine = self.engine_name_for(builds)
        if self.container_build_for(dict(builds) if builds else None) is not None:
            return None
        tags = list(self.builds_of(models, dict(builds) if builds else None, platform=platform).values())
        if platform is None:
            platform = next(iter(self.accelerators_for(models, dict(builds) if builds else None, profile=profile)), None)
        candidates = images_for(self.config, self.image_tracker, engine, profile, platform, tags,
                                images_lacking=self.images_lacking)
        found = known_lacking(self.architectures, engine, candidates, tags)
        if found is None:
            return None
        image, architecture, tag = found
        return (f"no machine is rented for {', '.join(models) or tag}: "
                f"{refusal_words(engine, image, architecture, tag, profile)}")

    def workload_builds(self) -> list[str]:
        """Every build a workload's machines fetch, for what the supervisor reads of them (D366)."""
        return [tag for spec in list(self.workloads.values()) for group in getattr(spec, "groups", ())
                for tag in dict(getattr(group, "builds", None) or {}).values()]

    def profile_images_unneeded(self) -> dict[str, str]:
        """Each rented profile whose own image the engine's would now do (D366), with words."""
        from ..architectures import unneeded_profile_images

        try:
            return unneeded_profile_images(self.config, self.image_tracker, self.architectures)
        except Exception:  # noqa: BLE001 - a note must never stop a pass
            log.exception("could not tell whether a profile's own image may go")
            return {}

    def say_profile_images_unneeded(self) -> None:
        """Say once, for each profile and the image that would now do, that its own image may be
        removed (D366). Never removed here: the pin is the operator's."""
        found = self.profile_images_unneeded()
        for profile, words in found.items():
            if self._said_image_unneeded.get(profile) == words:
                continue
            self._said_image_unneeded[profile] = words
            self.events.record("profile_image_unneeded", words, numbers={"profile": profile})
        for profile in [p for p in self._said_image_unneeded if p not in found]:
            del self._said_image_unneeded[profile]

    def _platform_image_for(self, offer, engine: str, platform: str, tracks_latest: bool,
                            needs: frozenset[str]) -> tuple[Optional[str], str]:
        """The engine's own image for a machine of a platform other than its first, which it names
        apart (`image_tag_suffix`, D309; `image_repository`, D332): the release followed for
        this platform's machines (D177, D316) — its own line, judged by its own machines — else the
        version the engine ships, as the engine names it for the platform: `ollama/ollama:0.40.15-rocm`,
        `vllm/vllm-openai-rocm:v0.33.0`. No driver is matched here: a line's driver floor is NVIDIA's
        numbering, and an AMD machine's driver is held to its own maker's floor by the search
        (`min_rocm_driver_version`). An image the operator pinned is refused when the file loads,
        and again here."""
        if not tracks_latest:
            return None, (f"image: machines for {engine} are searched for on {platform}, and the image pinned "
                          "for it says no platform — it is taken for the engine's first; leave it unpinned")
        if needs:
            return None, (f"image: no {platform} image of the engine is known to carry {sorted(needs)}, which "
                          "this host's builds need")
        suffix = platform_image_suffix(self._engine_named(engine), platform) or ""
        followed = self.image_tracker.platform_image(engine, suffix, platform)
        if followed is not None:
            return followed[0], f"the engine's newest release, its {platform} image — {followed[1]}"
        shipped = self.config.rented_image(engine)
        found = engine_platform_image(self._engine_named(engine), shipped, platform)
        if found is None:
            return None, f"image: the {engine} engine names no image for {platform} machines"
        return found, (f"the engine's {platform} image of {shipped} — the shipped version's, until a release is "
                       f"followed for {platform} machines")

    async def why_it_never_started(self, host: RentedHost, tail: int = 80) -> Optional[str]:
        """What the machine itself said, for a host that never answered (D78).

        The pool has been guessing at these from the outside, and guessed wrong: two hosts were
        read as refusing the pool's SSH key when their own logs said the provider's proxy had
        refused to publish them at all — the same `Permission denied` either way, from opposite
        causes. One call distinguishes them.

        Best-effort by construction. It runs only as a host is given up, never on the request
        path, and anything it cannot get back leaves the host given up exactly as before. What
        comes back is a machine's output: recorded and shown, never executed, and never used to
        decide anything.
        """
        if host.instance is None:
            return None
        try:
            provider = self.provider_for(host)
        except ProviderError:
            return None
        if not provider.capabilities.reports_instance_logs:
            return None
        try:
            text = await provider.instance_logs(host.instance, tail=tail)
        except Exception as exc:  # noqa: BLE001 - diagnosis must never delay a tear-down
            log.debug("could not read %s's boot output: %s", host.host_id, exc)
            return None
        if not text:
            return None

        seen: list[str] = []
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or not any(word in stripped.lower() for word in self._TELLING):
                continue
            if stripped not in seen:
                seen.append(stripped)
            if len(seen) >= 3:
                break
        if not seen:
            # Nothing recognised: the last line still beats nothing at all.
            last = [line.strip() for line in text.splitlines() if line.strip()]
            return last[-1][:200] if last else None
        repeats = len(text.splitlines())
        note = "; ".join(line[:160] for line in seen)
        return f"{note} (in {repeats} lines of boot output)"

    async def resize(self, host: RentedHost, workers: int) -> tuple[bool, str]:
        """Change how many requests a running host is given (D56). Returns (done, why).

        The two directions are not the same thing. **Lowering** is the pool using fewer of the
        slots the engine already has: the surplus workers drain and nothing in flight is
        disturbed. **Raising** needs the engine itself to run more at once, which means a
        relaunch — so it needs this host's agent, and it costs the host about a minute.
        """
        if workers < 1:
            return False, "a host serves with at least one worker"
        if workers == host.workers:
            return True, f"{host.host_id} already runs {workers} workers"
        if host.workload is not None and len(host.models) > 1:
            # Its workers are its models' shares added up (D118): fewer, and one model's share
            # starves the other's; more, and nothing ever uses them.
            return False, (f"{host.host_id} runs its workload's split of {', '.join(host.models)}: its worker "
                           "count is the sum of their shares, and is not changed by hand")

        if workers < host.workers:
            was = host.workers
            host.workers = workers
            host.workers_changed_at = time.time()
            self.events.record(
                "host_resized",
                f"{host.host_id} now takes {workers} requests at once, down from {was}; the "
                "surplus workers drain and the engine is left alone",
                numbers={"workers": workers, "was": was, "restarted": False},
                host_id=host.host_id,
                lease_id=host.lease_id,
            )
            return True, f"{host.host_id} now takes {workers} at once"

        if workers <= (host.launch_workers or 0):
            # Its engine was already launched to run this many, so the pool is simply using
            # slots that exist: instant, graceful, and nothing is restarted (D68).
            was = host.workers
            host.workers = workers
            host.workers_changed_at = time.time()
            self.events.record(
                "host_resized",
                f"{host.host_id} now takes {workers} requests at once, up from {was}; its "
                f"engine was launched for {host.launch_workers}, so nothing restarted",
                numbers={"workers": workers, "was": was, "restarted": False},
                host_id=host.host_id,
                lease_id=host.lease_id,
            )
            return True, f"{host.host_id} now takes {workers} at once"

        if host.agent is None:
            return False, (
                f"{host.host_id} has no agent, and raising its workers past the "
                f"{host.launch_workers} its engine was launched for means relaunching it — "
                "which only an agent on that host can do"
            )
        settings = self.restart_settings(workers, len(self.tags_for(host)), host.cards_per_copy)
        status, answer = await agents.restart_engine(
            host.agent, settings, transport=self._agent_transport
        )
        outcome, words = agents.restart_outcome(status, answer)
        if status != 200 or outcome == "failed":
            # Refused, busy, unreachable, its restart failed there, or the pool stopped waiting
            # without word that the restart ran: nothing is known to run with the new numbers, so
            # the host keeps the count it was launched for. A host whose engine is down meanwhile
            # is found unready by the probe and prepared, or given up, like any other.
            if status == 200:
                self.events.record(
                    "host_resize_failed",
                    f"{host.host_id}: its engine was not relaunched for {workers} workers — {words}",
                    numbers={"workers": workers},
                    host_id=host.host_id,
                    lease_id=host.lease_id,
                )
            return False, f"the resize is not known to be made — its agent did not say the engine runs the new numbers: {words}"
        # The agent ran the restart with the new numbers. An engine that does not answer yet is
        # still loading — a large model takes longer than the agent waits — and it is loading for
        # `workers` all the same: the count it was relaunched for is recorded now, and the host
        # holds its model set again before anything is routed to it, returning to `ready` at the
        # new count once it does. One that never answers is given up at `max_preparing_minutes`,
        # whose clock starts here. Recorded as not made, a host whose engine came back running
        # `workers` at once was routed at its old count, and a second resize relaunched it and
        # failed again (seen live, a large model on vLLM).
        was = host.workers
        host.workers = workers
        host.launch_workers = workers
        host.workers_changed_at = time.time()
        host.mark_preparing()  # it has to hold the model set again before it is routed to
        answers = outcome == "done"
        self.events.record(
            "host_resized",
            f"{host.host_id} now takes {workers} requests at once, up from {was}; its engine "
            "was relaunched by its own agent"
            + ("" if answers else
               ", is still loading, and is routed to once it holds its models again"),
            numbers={"workers": workers, "was": was, "restarted": True, "engine_answers": answers},
            host_id=host.host_id,
            lease_id=host.lease_id,
        )
        return True, (f"{host.host_id} now takes {workers} at once" if answers else
                      f"{host.host_id} was relaunched for {workers} at once; its engine is still loading, "
                      "and it serves again once it holds its models")

    async def ask_agent(self, host: RentedHost) -> None:
        """What the machine says about itself — load, accelerator, memory (D63)."""
        if host.agent is None:
            return
        view = await agents.ask(host.agent, transport=self._agent_transport)
        if view.reachable:
            host.agent_facts = host.last_facts = view.facts
            host.agent_detail = None
            try:
                record_measurements(self.leases.db, (view.facts or {}).get("engine"), host.host_id,
                                    machine_platform(view.facts))
            except Exception:  # noqa: BLE001 — what a host says must never stop a pass
                log.exception("%s: what its engine said about its builds' sizes could not be kept", host.host_id)
            try:
                self._volume_news(host)
            except Exception:  # noqa: BLE001 — what a host says must never stop a pass
                log.exception("%s's facts about its model volume could not be read", host.host_id)
                host.volume_reported = True
        else:
            host.agent_facts = None
            host.agent_detail = view.detail

    def image_falls_short(self, host: RentedHost) -> Optional[str]:
        """Why this host's image cannot serve its builds, when its agent has checked and found
        it lacks what the image was chosen for (D146) — or None, including when the agent has
        not said: an agent that cannot tell is not one that found the image wanting."""
        runs = self.engine_of(host).name
        needs = self.config.image_needs(list(self.builds_of(self.models_of(host), host.builds, engine=runs).values()), runs)
        engine = (host.agent_facts or {}).get("engine")
        carries = engine.get("carries") if isinstance(engine, dict) else None
        if not needs or not isinstance(carries, list):
            return None
        missing = needs - set(carries)
        if not missing:
            return None
        if host.image:
            self.images_lacking.setdefault(host.image, set()).update(missing)
        detail = engine.get("carries_detail")
        return (
            f"its image was listed as carrying {sorted(missing)} and does not"
            + (f" ({str(detail)[:200]})" if detail else "")
            + "; correct the image's `capabilities` in rented.images"
        )

    # --- what would happen (spec §3) ---

    async def plan(self, ready_workers_higher_tiers: int) -> list[dict]:
        """Everything the next pass would do, and nothing else. Spends nothing.

        This is the payoff of strategies being pure functions: the plan is produced by asking
        the same functions the pass would ask, not by a second implementation that can drift.
        """
        steps: list[dict] = []
        open_leases = self.leases.open_leases()

        instances = []
        for name, provider in list(self.providers.items()):
            try:
                instances += [(name, i) for i in await provider.list_instances(self.label_prefix)]
            except ProviderError as exc:
                steps.append({"step": "observe", "detail": f"{name} is not answering: {exc}"})

        known = {(h.connection_name, h.instance.instance_id) for h in self.hosts.values() if not h.released}
        for name, instance in instances:
            if (name, instance.instance_id) not in known:
                steps.append(
                    {
                        "step": "sweep",
                        "host": instance.instance_id,
                        "detail": "carries this pool's label but was never intended; would be destroyed",
                    }
                )

        for lease in open_leases:
            spent, estimate = self.lease_spend(lease)
            steps.append(
                {
                    "step": "lease",
                    "lease_id": lease.lease_id,
                    "spent_enforced_on": round(spent, 4),
                    "estimate": round(estimate, 4),
                    # Per connection, and why, as the lease's views give them (D318).
                    "stops_at": ({name: round(stop, 4) for name, stop in self.stops_at(lease).items()}
                                 if lease.max_spend > 0 else None),
                    "stop_line": self.stop_line(lease),
                    "hours_left": round(lease.hours_left(), 3),
                    "detail": ("would be closed and released"
                               if lease.max_spend > 0 and _reached(self.lease_grossed(lease), lease.max_spend)
                               else "within its caps"),
                }
            )

        lease = self.lease_of(open_leases, None)
        demand = self.shared_demand(
            lease, ready_workers_higher_tiers,
            (time.time() - self.unit(None).overflow_since) if self.unit(None).overflow_since else 0.0,
        )
        decision = decide_rent(
            demand, self._lease_view(lease) if lease else None, self.rented.scale, self.rented.workers
        )
        refusal = self._refuse_for_caps(demand, lease) if decision.rent else None
        if decision.rent and refusal is None:
            unended = [self.unended_refusal(name) for name in self.searchable()]
            refusal = unended[0] if unended and None not in unended else None
        # The platforms the next machine is searched for on, in turn (D303, D328).
        next_models, next_builds, next_profile = (self.models_for_new_host(), self.builds_for_new_host(),
                                                  self.profile_for_new_host())
        platforms, skipped = self.platforms_searched(next_models, next_builds, profile=next_profile)
        # A next machine whose card cannot be sized is not rented, and its market not asked (D301).
        unsized = (self.unsized_refusal(next_models, next_builds, self.cards_per_copy_for_new_host,
                                        next(iter(platforms), None))
                   if decision.rent and refusal is None else None)
        # Nor is one no accelerator platform is left to search for (D303).
        no_platform = (self.no_platform_refusal(next_models, next_builds, profile=next_profile)
                       if decision.rent and refusal is None and unsized is None and not platforms else None)
        # Nor one whose image failed on a rented machine before (D331).
        failed_image = (self.failed_image_refusal(next_models, next_builds)
                        if decision.rent and refusal is None and unsized is None and no_platform is None else None)
        # Nor one that could not fetch a build, with no hub token saved (D395).
        no_hub_token = (self.hub_token_refusal(next_models, next_builds)
                        if decision.rent and refusal is None and unsized is None and no_platform is None
                        and failed_image is None else None)
        # Nor one whose every image is known not to load a build's architecture (D366).
        architecture = (self.architecture_refusal(next_models, next_builds, next_profile, next(iter(platforms), None))
                        if decision.rent and refusal is None and unsized is None and no_platform is None
                        and failed_image is None and no_hub_token is None else None)
        # Nor one whose renting stopped, the same failure having come back (D313).
        stop = (self.stop_in_force(self.shared_stop_key(lease.lease_id, self.profile_for_new_host(lease.lease_id),
                                                        self.models_for_new_host()))
                if lease is not None and decision.rent and refusal is None and unsized is None
                and no_platform is None and failed_image is None and no_hub_token is None
                and architecture is None else None)
        step = {
            "step": "acquire",
            "overflow": demand.overflow,
            "would_rent": bool(decision.rent and refusal is None and unsized is None and no_platform is None
                               and failed_image is None and no_hub_token is None and architecture is None
                               and stop is None),
            "reasons": decision.reasons,
        }
        if stop is not None:
            step["renting_stopped"] = stop.refusal
        if refusal:
            step["refused_by_caps"] = refusal
        if unsized:
            step["cannot_size"] = unsized
        if no_platform:
            step["no_platform"] = no_platform
        if failed_image:
            step["failed_image"] = failed_image
        if no_hub_token:
            step["no_hub_token"] = no_hub_token
        if architecture:
            step["architecture"] = architecture
        if (decision.rent and refusal is None and unsized is None and no_platform is None and failed_image is None
                and no_hub_token is None and architecture is None and stop is None and lease is not None):
            async def search_on(platform: str) -> PlatformSearch:
                searched = self.next_host_policy(platform=platform)
                found = await self._offers(searched)
                ranked, rejected = rank_offers(
                    found, self._policy_with_avoided(searched), self.rented.bidding,
                    lease.hours_left(), self.model_set_gb(next_models, next_builds, platform),
                    history=self.machine_history(), history_cfg=self.rented.history,
                )
                ranked = self.in_time(ranked, rejected, self.model_set_gb(next_models, next_builds, platform))
                return PlatformSearch(platform, searched, found, list(found), ranked, rejected)

            # Each platform in turn, as the rental searches them (D328): what is said below
            # is the last searched's.
            last, by_platform = await self.search_platforms(platforms, skipped, search_on)
            assert last is not None  # a platform is left: `no_platform` says so otherwise
            policy, offers, ranked, rejected = last.policy, last.found, last.ranked, last.rejected
            # The cards' platform the search is for (D303): every offer of another, or that does
            # not say, is among the rejected below, in the same words a rental refuses it with.
            step["accelerators"] = list(policy.accelerators or [])
            # Every platform it may be searched for on, searched or not, and why (D328).
            step["platforms"] = by_platform
            platforms_line = platforms_said(by_platform)
            step["offers_seen"] = len(offers)
            step["offers_rejected"] = {key: value for key, value in list(rejected.items())[:10]}
            not_asked = not_asked_of(offers)
            if not_asked:
                # Not asked: they sell none of the listings the pool's mode searches for (D317).
                step["not_asked"] = not_asked
            if ranked:
                best, best_score = ranked[0]
                bid = price_bid(best, self.rented.bidding, policy, lease.max_all_in_hourly)
                step["would_bid"] = {
                    "machine": best.machine_id,
                    "hardware": best.hardware,
                    # Where its provider says it is (D392); None where it does not say.
                    "country": best.country,
                    "floor": best.min_bid_hourly,
                    "bid": bid.hourly,
                    "score": round(best_score, 3),
                    "reasons": bid.reasons,
                }
                # The same check the pass makes once it knows what it would bid.
                burn_refusal = self._refuse_bid_for_burn(bid.hourly)
                if burn_refusal is not None:
                    step["would_rent"] = False
                    step["refused_by_caps"] = burn_refusal
            else:
                step["would_rent"] = False
                said = not_asked_said(not_asked)
                step["refused_by_caps"] = (("nothing was searched" if getattr(offers, "none_asked", False)
                                            else "no offer passed the policy") + (f"; {said}" if said else "")
                                           + (f"; {platforms_line}" if platforms_line else ""))
        steps.append(step)
        steps.extend(self._plan_for_unserved(lease))
        return steps

    def _plan_for_unserved(self, lease: Optional[Lease]) -> list[dict]:
        """What the next pass would rent for each model of the set no ready machine serves that is
        asked for (D315), by the same strategy and caps the pass weighs — as measured at the last
        pass. Asks no market: the acquire step's search is the pool's, and this one's machine is
        searched for only when it is rented."""
        steps = []
        for model in self.unserved_asked():
            decision = self.decision_for_model(lease, model)
            requests, jobs = self.asked_unserved.get(model, (0, 0))
            profile, holds = self.machine_for_model(model, lease.lease_id if lease else None)
            step: dict[str, Any] = {
                "step": "acquire_for_model",
                "model": model,
                "requests_refused": requests,
                "jobs_queued": jobs,
                "profile": profile,
                "models": list(holds),
                "would_rent": decision.rent,
                "reasons": decision.reasons,
            }
            if decision.rent and lease is not None:
                parked = next((h.host_id for h in self.hosts_of(None)
                               if h.state == "parked" and model in self.models_served(h)
                               and self.put_aside_for_its_card(h) is None), None)
                refusal = self._refuse_for_caps(Demand(wanted_workers=lease.workers, ready_workers_higher_tiers=0,
                                                       rented_workers=0), lease)
                stopped = self.stop_in_force(self.shared_stop_key(lease.lease_id, profile, holds))
                failed_image = self.failed_image_refusal(holds, dict(self.rented.model_profiles[profile]) if profile else None)
                no_hub_token = self.hub_token_refusal(holds, self.rented.model_profiles[profile] if profile else None)
                architecture = self.architecture_refusal(
                    holds, dict(self.rented.model_profiles[profile]) if profile else None, profile)
                if parked is not None:
                    step["would_restart"] = parked
                elif refusal is not None:
                    step["would_rent"] = False
                    step["refused_by_caps"] = refusal
                elif failed_image is not None:
                    step["would_rent"] = False
                    step["failed_image"] = failed_image
                elif no_hub_token is not None:
                    step["would_rent"] = False
                    step["no_hub_token"] = no_hub_token
                elif architecture is not None:
                    step["would_rent"] = False
                    step["architecture"] = architecture
                elif stopped is not None:
                    step["would_rent"] = False
                    step["renting_stopped"] = stopped.refusal
            steps.append(step)
        return steps

    async def market_preview(
        self,
        hours: float = 4.0,
        offer_policy: Optional[dict] = None,
        bidding: Optional[dict] = None,
        kinds: Optional[str] = None,
        search: bool = True,
        connections: Optional[Sequence[str]] = None,
    ) -> dict:
        """The offer pipeline, read-only (docs/spec/console-and-control-api.md §2.2), across every
        provider or the ones named (providers.md §7.2).

        `search=False` answers with the settings and the next host's needs, and asks the market
        nothing: the provider counts every offer a search returns against a daily quota, which
        a screen merely being open must not spend (D120).

        Moving a ceiling and watching "4 pass" become "0 pass" is the fastest way to learn what
        a number means — so this runs the *same* filters and the same bid strategy the
        supervisor would, and creates nothing.
        """
        # Unsaved values from the console's form, merged over what is configured. Validated
        # here, so a typo in the form is a 400 and never something the pool acts on.
        policy = self.rented.policy_in_force
        bid_config = self.rented.bidding
        if offer_policy:
            policy = OfferPolicy.model_validate({**policy.model_dump(), **offer_policy})
        if bidding:
            bid_config = BiddingConfig.model_validate({**bid_config.model_dump(), **bidding})
        # Searched as the next host would be: minimums raised to what it would hold (D111), on each
        # platform it may be searched for on, in turn, as its rental would (D328).
        typed = policy
        next_models, next_builds = self.models_for_new_host(), self.builds_for_new_host()
        next_cards = self.cards_per_copy_for_new_host
        next_profile = self.profile_for_new_host()
        # What the next profile states for itself stands over the form's values, as it will over the
        # saved ones (D393).
        held_to = self.rented.policy_of(next_profile, typed)
        platforms, skipped = self.platforms_searched(next_models, next_builds, held_to, next_profile)
        shown = next(iter(platforms), None)
        policy = self.policy_for(next_models, next_builds, held_to, next_cards, next_profile, shown)
        # A next host that cannot be sized is not rented (D301): the market is still shown, and no
        # row is the one the pool would rent.
        unsized = self.unsized_refusal(next_models, next_builds, next_cards, shown)

        if kinds is not None and kinds not in self._KINDS:
            raise ValueError(f"kinds must be one of {sorted(self._KINDS)}")
        searchable = self.searchable()
        if connections is not None:
            if not connections:
                raise ValueError("name at least one provider to search")
            unknown = [n for n in connections if n not in searchable]
            if unknown:
                raise ValueError(f"not a provider this pool searches now: {', '.join(unknown)}")
        chosen = list(connections) if connections is not None else searchable
        # No accelerator platform left to search for (D303): no offer could pass, so no market is
        # asked — as a rental would not ask it — and the reason is said in place of offers.
        no_platform = None if platforms else self.no_platform_refusal(next_models, next_builds, held_to, next_profile)
        search = search and no_platform is None

        async def search_on(platform: str) -> PlatformSearch:
            searched = self.policy_for(next_models, next_builds, held_to, next_cards, next_profile, platform)
            found = await self._offers(searched, kinds, connections=chosen)
            ranked, rejected = rank_offers(
                found, self._policy_with_avoided(searched), bid_config, hours,
                self.model_set_gb(next_models, next_builds, platform),
                history=self.machine_history(), history_cfg=self.rented.history,
            )
            ranked = self.in_time(ranked, rejected, self.model_set_gb(next_models, next_builds, platform))
            return PlatformSearch(platform, searched, found, list(found), ranked, rejected)

        if search:
            # Each platform in turn, the next only where the one before found nothing that passes: the
            # offers shown are the last platform's searched, the one the pool would rent from.
            last, by_platform = await self.search_platforms(platforms, skipped, search_on, chosen)
            assert last is not None  # a platform is left: `no_platform` says so otherwise
            shown, policy, offers, ranked, rejected = last.platform, last.policy, last.found, last.ranked, last.rejected
        else:
            offers, ranked, rejected = [], [], {}
            by_platform = [*({"platform": platform, "searched": False,
                              "why": "no search yet" if i == 0 else "searched only where the one before finds "
                                                                     "no offer that passes"}
                             for i, platform in enumerate(platforms)),
                           *({"platform": platform, "searched": False, "why": why} for platform, why in skipped.items())]
        needs = self.needs_of(next_models, next_builds, next_cards, shown)
        if ranked:
            # The order the pool rents in: least expected cost per worker-hour (D131), not the score.
            lease_hours = max((lease.hours_left() for lease in self.leases.open_leases() if lease.workload is None),
                              default=hours or 1.0)
            ordered, _why = self.expected_costs(ranked, lease_hours, None, next_models, next_builds,
                                                policy.max_all_in_hourly, policy=policy)
            by_key = {(o.connection, o.offer_id, o.interruptible): (o, s) for o, s in ranked}
            cost_of = {(c.connection, c.offer_id, c.interruptible): c.per_worker_hour for c in ordered}
            ranked = [by_key[(c.connection, c.offer_id, c.interruptible)] for c in ordered] + [
                pair for pair in ranked if (pair[0].connection, pair[0].offer_id, pair[0].interruptible) not in cost_of]
        else:
            cost_of = {}
        # This search's own answer (D317): a search run meanwhile replaces what the fleet last kept.
        problem = (offers.error if isinstance(offers, Found) else self.last_offer_error) if search else None
        by_reason: dict[str, int] = {}
        for reasons in rejected.values():
            # An offer is counted against the first filter that stopped it.
            key = filter_name(reasons[0])
            by_reason[key] = by_reason.get(key, 0) + 1

        # The row the pool would rent by itself: the first of the kinds its mode allows, and only
        # when every provider it searches was asked — a narrowed search shows the cheapest of what
        # was asked, not the pool's pick.
        bids_ok, fixed_ok = self._KINDS[self.rented.mode]
        pick = None
        if unsized is None and (connections is None or set(chosen) == set(searchable)):
            pick = next(((o.connection, o.offer_id, o.interruptible) for o, _ in ranked
                         if (bids_ok if o.interruptible else fixed_ok)), None)
        accepted = []
        for offer, offer_score in ranked[:10]:
            bid = price_bid(offer, bid_config, policy)
            workers, workers_why = self.workers_for(offer)
            accepted.append(
                {
                    # What to name to rent exactly this one, and how it would be rented.
                    "offer_id": offer.offer_id,
                    "kind": "interruptible" if offer.interruptible else "on_demand",
                    # Which provider lists it, and how it is paid for: bid, spot or on demand (D129, D132).
                    "connection": offer.connection,
                    "priced": ("bid" if offer.bidding else "spot") if offer.interruptible else "on_demand",
                    # What the pool chooses by (D131): expected dollars per worker-hour.
                    "per_worker_hour": cost_of.get((offer.connection, offer.offer_id, offer.interruptible)),
                    "machine": offer.machine_id,
                    "hardware": offer.hardware,
                    # Where its provider says it is (D392); None where it does not say.
                    "country": offer.country,
                    # What a host rented from this offer would run, and whether a profile says so.
                    "workers": workers,
                    "workers_from": workers_why,
                    "gpu_memory_gb": round(offer.gpu_memory_gb, 1),
                    "gpus": offer.gpus,
                    "floor": offer.min_bid_hourly,
                    "would_bid": bid.hourly,
                    "all_in": offer.all_in_hourly,
                    "on_demand": offer.on_demand_hourly,
                    "download_per_gb": offer.download_per_gb,
                    "download_mbps": offer.download_mbps,
                    "storage_hourly": round(offer.storage_hourly, 5),
                    "reliability": offer.reliability,
                    # What the provider does not report, filled with a stated default (§6).
                    "assumed": list(offer.assumed),
                    "score": round(offer_score, 3),
                    # The row the pool's own rule picks, across every provider asked (D131).
                    "would_rent": (offer.connection, offer.offer_id, offer.interruptible) == pick,
                }
            )
        # A line per provider (providers.md §7.2): asked or not and why, what it returned, what
        # passed, what stopped the rest, and its quota.
        by_connection: dict[str, dict] = {}
        searched_bids, searched_fixed = self._KINDS[kinds or self.rented.mode]
        asked_now: list[str] = []
        for name, settings in self.rented.providers.items():
            mine = [o for o in offers if o.connection == name]
            stopped: dict[str, int] = {}
            for offer in mine:
                reasons = rejected.get(offer.offer_id)
                if reasons:
                    stopped[filter_name(reasons[0])] = stopped.get(filter_name(reasons[0]), 0) + 1
            # Not asked where it sells none of the listings this search is for (D317), searched or
            # not yet: "0 seen" from a provider never asked would read as no stock.
            unsold = (self.not_searched(name, searched_bids, searched_fixed, kinds)
                      or self.platform_not_sold(name, policy.accelerators))
            asked = search and name in chosen and unsold is None
            if asked:
                asked_now.append(name)
            state = self.searching.get(name)
            provider = self.providers.get(name)
            by_connection[name] = {
                "asked": asked,
                "display_name": str(getattr(provider, "display_name", "") or name),
                # Searchable now, whether or not this search asked it: what the console offers as
                # a chip for the next search.
                "searchable": name in searchable,
                "why_not": None if asked else (
                    "turned off" if not settings.enabled
                    else "not running — it needs a credential, or a change to it could not be applied" if name not in self.providers
                    else "not asked: no offer could pass" if no_platform
                    else "not chosen for this search" if search and name not in chosen
                    else unsold or "no search yet"),
                "error": state.error if asked and state is not None and state.error else None,
                "seen": len(mine),
                "passed": sum(1 for o, _ in ranked if o.connection == name),
                "rejected_by_reason": dict(sorted(stopped.items(), key=lambda kv: -kv[1])),
                "search_quota": self.search_quota(name) if name in self.providers else None,
            }
        return {
            "searched": search,
            # Why no market was asked, where no accelerator platform is left to search for (D303):
            # the next machine's engine, the operator's list and its builds do not agree on one.
            "no_platform": no_platform,
            # Each platform the next machine may be searched for on, in the order searched — whether
            # this search asked for it, what it saw and passed, and why (D328); the offers
            # below are those of the last searched, `platform`. In words where more than one was
            # a candidate (`platforms_said`), else None.
            "platform": shown,
            "platforms": by_platform,
            "platforms_said": platforms_said(by_platform) if search else None,
            # What this search, and the day's others, have used of the provider's quota (D121).
            "search_quota": self.search_quota(),
            "seen": len(offers),
            "passed": len(ranked),
            "rejected": len(rejected),
            "rejected_by_reason": dict(sorted(by_reason.items(), key=lambda kv: -kv[1])),
            "by_connection": by_connection,
            # Filters the provider applied before answering (D123): an offer failing one is never
            # returned, so it is not counted among the rejections — said here instead.
            # Empty where no provider was asked: every one sells none of the listings searched for (D317).
            "filtered_by_provider": list(getattr(offers, "filters", None) or self.last_query_filters)
            if search and asked_now else [],
            # None when the market really was asked. Set when it could not be, so nobody
            # reads "0 offers seen" as "there is nothing out there" (D44).
            "problem": problem,
            # A provider that could not be asked while others answered: what is shown is theirs (D129).
            # Of the providers this search asked: one not asked has no error of this search's (D317).
            "provider_errors": ({n: self.searching[n].error for n in asked_now
                                 if n in self.searching and self.searching[n].error} if search and not problem else {}),
            # Machines skipped for now because they just failed, and why.
            "avoided": self.avoided_now(policy.limits_countries),
            "best": accepted,
            # What the next host would be bought for takes this much disk, from its builds' sizes;
            # a build the directory has not measured is named rather than counted as nothing.
            "model_set_gb": self.model_set_gb(next_models, next_builds, shown),
            "model_sizes_unknown": self.model_sizes_unknown,
            # What the next host is bought as and holds, what that needs, and the minimums the
            # search used because of it — beside the operator's own (D111).
            "next_host": {
                "profile": next_profile,
                "models": list(next_models),
                "builds": self.builds_of(next_models, next_builds, platform=shown),
                "needs": needs.as_dict(),
                # Why nothing is rented for it, where its builds cannot be sized (D301); else None.
                "cannot_size": unsized,
                # Why nothing is rented for it, where its image failed on a rented machine before
                # (D331); else None.
                "failed_image": self.failed_image_refusal(next_models, next_builds),
                # Why nothing is rented for it, where a build's repository is gated or private and no
                # read-only hub token is saved (D395); else None.
                "no_hub_token": self.hub_token_refusal(next_models, next_builds),
                # Why nothing is rented for it, where every image it could start from is known not to
                # load a build's architecture (D366); else None.
                "architecture": self.architecture_refusal(next_models, next_builds, next_profile, shown),
                # The cards' platform beside them (D303): the one its engine's image runs on, which
                # the operator's own list — None where there is none — only narrows.
                "searched": {"min_gpu_memory_gb": policy.min_gpu_memory_gb, "min_disk_gb": policy.min_disk_gb,
                             "gpus_multiple_of": policy.gpus_multiple_of,
                             "accelerators": list(policy.accelerators or [])},
                "typed": {"min_gpu_memory_gb": typed.min_gpu_memory_gb, "min_disk_gb": typed.min_disk_gb,
                          "gpus_multiple_of": typed.gpus_multiple_of, "accelerators": typed.accelerators},
                # The offer-policy values its profile states for itself, in place of the form's (D393).
                "own_policy": dict(self.rented.profile_offer_policy.get(next_profile or "") or {}),
                # Where both limits let it be, where the profile states one of its own (D393).
                "countries": (held_to.countries_said if set(COUNTRY_LIMITS)
                              & set(self.rented.profile_offer_policy.get(next_profile or "") or {}) else None),
            },
            "policy": {
                "max_all_in_hourly": policy.max_all_in_hourly,
                "disk_gb": policy.min_disk_gb,
                "premium": bid_config.premium,
                "on_demand_crossover": bid_config.on_demand_crossover,
            },
            # What this preview ran with, and what is saved — the console builds its form from
            # these, so the fields are always the pool's own, never a copy that can drift.
            "offer_policy": policy.model_dump(),
            "bidding": bid_config.model_dump(),
            "saved": {
                # What is *in force* — the named profile where one is chosen (D87), so the
                # console shows the filters the pool is really searching with.
                "offer_policy": self.rented.policy_in_force.model_dump(),
                "search_profile": self.rented.search_profile,
                "search_profiles": sorted(self.rented.search_profiles),
                "bidding": self.rented.bidding.model_dump(),
                # Which listings are searched at all (D80). Not a filter: an offer in a listing
                # this pool never asks for is not rejected, it is never seen — so it cannot
                # appear among the reasons below, and an operator looking at a fixed-price host
                # in the market had no way to learn why it was never rented.
                "mode": self.rented.mode,
                # How capacity is allocated, edited on the same screen (D74): two opt-in
                # features that spend money should not be visible only in a file.
                "allocation": self.rented.allocation,
                "dynamic": self.rented.dynamic.model_dump(),
                "workers_auto": self.rented.workers_auto.model_dump(),
                # Every lever that decides when a host is given up (D86). The whole block was
                # missing from the console, so an operator wanting to change how long a stuck
                # host bills had to edit the supervisor's own file.
                "teardown": self.rented.teardown.model_dump(),
            },
        }

    # --- preparing a host on request (spec §8) ---

    async def prepare(
        self,
        *,
        max_spend: float,
        max_hours: float,
        max_all_in_hourly: Optional[float] = None,
        when_ready: str = "join",
        engine: Optional[object] = None,
        client_for: Optional[object] = None,
        offer_id: Optional[str] = None,
        kind: Optional[str] = None,
        connection: Optional[str] = None,
    ) -> Optional[RentedHost]:
        """Get a host ready *before* a run, or keep one warm between runs.

        It is its own small lease: it cannot start without a price ceiling, a dollar cap and a
        time limit, and it borrows authority from no other open lease.
        """
        lease = self.open_lease(
            workers=self.rented.workers,
            max_hours=max_hours,
            max_spend=max_spend,
            allow_rent=True,
            max_all_in_hourly=max_all_in_hourly,
        )
        self.events.record(
            "prepare_started",
            f"preparing a host: up to ${max_spend:.2f} over {max_hours}h, then {when_ready}",
            numbers={"max_spend": max_spend, "max_hours": max_hours, "when_ready": when_ready},
            lease_id=lease.lease_id,
        )

        if kind is not None and kind not in ("interruptible", "on_demand"):
            self.leases.close(lease.lease_id, "nothing could be prepared")
            raise LeaseRefused("kind must be interruptible or on_demand")
        # A parked host is reused only when the operator did not name a particular one.
        reused = None if (offer_id or kind) else await self.restart_parked(lease)
        if reused is None:
            # A new rental counts against the pool's host limit, as every other does: without
            # this an operator could prepare past it, and the worst case it bounds (D46) was not.
            live = len([h for h in self.hosts.values() if not h.released]) + len(self.held_back_rows())
            reserved = self.reserved_hosts()
            if live + reserved >= self.config.limits.max_rented_hosts:
                self.last_refusal = (f"{live} rented hosts already"
                                     + (f", and {reserved} reserved for workloads still starting" if reserved else "")
                                     + f", at the pool's limit of {self.config.limits.max_rented_hosts}")
                self.leases.close(lease.lease_id, "nothing could be prepared")
                return None
        host = reused or await self.rent_one(
            lease, ["prepared on request" + (f": chosen offer {offer_id}" if offer_id else "")],
            offer_id=offer_id, kind=kind, connection=connection,
        )
        if host is None:
            self.leases.close(lease.lease_id, "nothing could be prepared")
            return None

        host.prepared = True
        host.hold_until = time.time() + max_hours * 3600
        host.when_ready = when_ready
        return host

    def avoid(self, machine_id: str, why: str, minutes: Optional[float] = None, for_countries: bool = False) -> None:
        """Do not bid on this machine again for a while. Without this the best-ranked offer —
        the machine that just failed — is simply rented again (seen live: four times running).
        `for_countries`: only by a search that limits countries (D392)."""
        minutes = self.rented.teardown.avoid_failed_machine_minutes if minutes is None else minutes
        if minutes <= 0:
            return
        until = time.time() + minutes * 60
        (self.misplaced if for_countries else self.avoided)[machine_id] = (until, why)
        self.events.record(
            "machine_avoided",
            f"machine {machine_id} {why}; not bidding on it for {minutes:g} minutes"
            + (", where the search limits countries" if for_countries else ""),
            numbers={"machine": machine_id, "minutes": minutes, "avoid_until": until, "why": why,
                     **({"for_countries": True} if for_countries else {})},
        )

    def avoid_slowed_machine(self, host: RentedHost, why: str) -> Optional[float]:
        """Do not rent this host's machine again for `avoid_slowed_machine_days`: its card slowed
        itself down (D396). Until when — or None where it is not put aside: the setting is 0, or its
        provider's id names a class of machine, whose good ones avoiding it would bar too (as
        `give_up_for_value`). Called as it is noticed and again at its release, which counts the days
        from there. Kept apart from every other avoidance: neither shortens nor hides the other."""
        days = self.rented.teardown.avoid_slowed_machine_days
        if days <= 0 or not self._capability(host, "machine_ids_are_machines", True):
            return None
        machine, until = host.offer.machine_id, time.time() + days * 86400
        why = f"has a card that slowed itself down ({why})"
        self.slowed_machines[machine] = (until, why)
        self.events.record(
            "machine_avoided", f"machine {machine} {why}; not renting it for {days:g} days",
            numbers={"machine": machine, "minutes": days * 1440, "avoid_until": until, "why": why, "slowed_card": True},
            host_id=host.host_id, lease_id=host.lease_id)
        return until

    def put_aside_for_its_card(self, host: RentedHost) -> Optional[str]:
        """Why this host is not to be kept parked, nor started again once it is: its card counts as
        slowed down, or its machine is put aside for one (D396) — or None, as always while
        `avoid_slowed_machine_days` is 0."""
        if self.rented.teardown.avoid_slowed_machine_days <= 0:
            return None
        if host.card_slowed:
            return f"its machine has a card that slowed itself down ({host.card_slowed})"
        self._restore_avoided()
        until, why = self.slowed_machines.get(host.offer.machine_id, (0.0, ""))
        return f"its machine {why}" if until > time.time() else None

    #: How many of the newest avoidances are read back at a start: a machine put aside for days must
    #: be found behind every bid lost since, each an avoidance of its own.
    AVOIDANCES_READ = 5000

    def _restore_avoided(self) -> None:
        """Read back after a restart, once: a machine given up for bad value would be bought straight
        back, as the cheapest (D75), and one whose bid just lost bid on again at once — the burst of
        creates that tripped the provider's request limits (D124)."""
        if self._value_avoids_restored:
            return
        self._value_avoids_restored = True
        now = time.time()
        for event in self.events.recent(200, kind="replaced_for_value"):
            until, machine = event["numbers"].get("avoid_until"), event["numbers"].get("machine")
            if until and machine and until > now:
                self.avoided.setdefault(machine, (until, "given up for bad value"))
        for event in self.events.recent(self.AVOIDANCES_READ, kind="machine_avoided"):
            numbers = event["numbers"] or {}
            until, machine = numbers.get("avoid_until"), numbers.get("machine")
            if isinstance(until, (int, float)) and isinstance(machine, str) and until > now:
                kept = (self.slowed_machines if numbers.get("slowed_card") is True else
                        self.misplaced if numbers.get("for_countries") is True else self.avoided)
                kept.setdefault(machine, (until, str(numbers.get("why") or "avoided before a restart")))

    def avoided_now(self, limits_countries: bool = False) -> dict[str, str]:
        """The machines not bid on now, each with why; with `limits_countries`, also those a search
        that limits countries passes over (D392)."""
        now = time.time()
        self._restore_avoided()
        self.avoided = {m: (until, why) for m, (until, why) in self.avoided.items() if until > now}
        self.slowed_machines = {m: (until, why) for m, (until, why) in self.slowed_machines.items() if until > now}
        self.misplaced = {m: (until, why) for m, (until, why) in self.misplaced.items() if until > now}
        skipped = {m: why for m, (_, why) in {**(self.misplaced if limits_countries else {}), **self.avoided}.items()}
        if self.rented.teardown.avoid_slowed_machine_days > 0:  # at 0 an operator has them all back
            skipped |= {m: why for m, (_, why) in self.slowed_machines.items()}
        # A machine this pool already rents still appears in the interruptible listing — its
        # GPU is "available" to anyone who outbids the tenant, and the tenant is us. Bidding on
        # it either fails or evicts our own host at a higher price (seen live: both).
        for host in self.hosts.values():
            if not host.released and self._capability(host, "machine_ids_are_machines", True):
                # Not where an id names a class of machine (a GPU type in a cloud): there, another
                # host of the same class is another machine (the code review's finding).
                skipped.setdefault(host.offer.machine_id, f"already rented by this pool as {host.host_id}")
        return skipped

    def _policy_with_avoided(self, policy: OfferPolicy) -> OfferPolicy:
        skipped = self.avoided_now(policy.limits_countries)
        if not skipped:
            return policy
        return policy.model_copy(update={"avoid_machines": sorted(set(policy.avoid_machines) | set(skipped))})

    # --- the same failure on machine after machine (D313) ---

    #: How many machines in a row, rented for one demand, may fail their preparation the same way
    #: before it rents no more until the operator acts. One failure may be the machine's — D304
    #: releases it and the next is rented, the right answer to a bad machine. A second machine saying
    #: the same, its own figures aside, says the cause is not in either: the disk asked for, the image,
    #: a build its engine refuses. A third would only pay again for the same words.
    SAME_FAILURE_STOPS_AFTER = 2

    @staticmethod
    def demand_of(host: RentedHost) -> tuple:
        """The demand a machine was rented for: its lease, and its workload's group (D118) — or, on
        the shared lease, the model profile it was bought as (D111), else the models it was bought
        for (D94). What a stop is held for."""
        if host.workload is None and host.profile is not None:
            return (host.lease_id, None, host.profile)
        return (host.lease_id, host.workload, group_key(host.models))

    def shared_stop_key(self, lease_id: str, profile: Optional[str], models: Sequence[str]) -> tuple:
        """The demand of the shared lease's next machine: its profile's, else its models'."""
        return (lease_id, None, profile if profile is not None else group_key(models))

    def preparation_failed(self, host: RentedHost, words: str) -> None:
        """A machine released, never having served, for a failure its agent or engine said in its own
        words (D313). Counted for the demand it was rented for while each says the same
        kind (`failure_kind`); at `SAME_FAILURE_STOPS_AFTER`, that demand rents no more, said once —
        in the status, its workload's view and one event (`renting_stopped`) — until the operator
        acts. A stop across machines, not an avoidance of one: no machine is avoided for it (D304).

        In a row means one after another: a machine rented before the last one counted failed —
        rented beside it — is not counted again for the same reason, so two that meet one passing
        fault at once (a hub refusing both for a minute) count once. A machine that served once is
        not counted, nor one counted already."""
        self._forget_closed()
        if host.failure_counted or host.ready_at is not None:
            return
        host.failure_counted = True
        demand = self.demand_of(host)
        kind = failure_kind(words, (host.host_id, getattr(host.instance, "instance_id", None),
                                    host.offer.machine_id, host.offer.offer_id))
        said, count, last = self._failing.get(demand, ("", 0, 0.0))
        if said and same_failure(kind, said):
            if host.created_at < last:
                return  # rented beside the one counted: the same moment's failure
            count += 1
        else:
            count = 1
        self._failing[demand] = (kind, count, time.time())
        if count < self.SAME_FAILURE_STOPS_AFTER or demand in self.renting_stopped:
            return
        lease = self.leases.get(host.lease_id)
        if lease is None or not lease.is_open:
            return  # nothing more is rented under it in any case
        shown = words if len(words) <= 500 else words[:500] + _CUT
        stop = StoppedRenting(
            lease_id=lease.lease_id, workload=host.workload,
            group=demand[2] if isinstance(demand[2], tuple) else None,
            profile=host.profile if host.workload is None else None,
            words=shown, failures=count, since=time.time(),
            max_spend=lease.max_spend, max_hours=lease.max_hours, config=self.config,
        )
        self.renting_stopped[demand] = stop
        self.events.record(
            "renting_stopped", stop.refusal,
            numbers={"workload": stop.workload, "group": list(stop.group) if stop.group else None,
                     "profile": stop.profile, "failures": count, "words": shown, "kind": kind},
            host_id=host.host_id, lease_id=lease.lease_id,
        )

    def given_up_unready(self, host: RentedHost) -> Optional[str]:
        """What a workload's machine given up for never starting, preparing too long, or downloading its
        models too slowly or its image over and over counts as (D394): one failure whichever it was, so one after another stops that workload's renting
        (`preparation_failed`). None for the shared lease's: another machine may do better, and its
        operator sees it."""
        if host.workload is None:
            return None
        return ("its machine was not ready in time: it never started, downloaded too slowly or without end, or was "
                "still preparing at the pool's limit (rented.teardown.max_starting_minutes, max_pull_retrying_minutes, "
                "min_pull_mbps, max_preparing_minutes)")

    def _forget_closed(self) -> None:
        """Drop what is counted, and the stops held, for leases no longer open: nothing more is
        rented under them, and a pool that runs for months keeps none of them."""
        for table in (self._failing, self.renting_stopped):
            for demand in list(table):
                lease = self.leases.get(demand[0])
                if lease is None or not lease.is_open:
                    del table[demand]

    def preparation_succeeded(self, host: RentedHost) -> None:
        """A machine of this demand became ready: whatever failed before is no longer in a row."""
        self._failing.pop(self.demand_of(host), None)

    def _operator_acted(self, stop: StoppedRenting, lease: Optional[Lease]) -> Optional[str]:
        """What the operator has done since renting stopped that may change its outcome, or None:
        the configuration applied, or its lease's dollars or hours raised."""
        if self.config is not stop.config:
            return "the pool's configuration was applied"
        if lease is not None and (lease.max_spend > stop.max_spend or lease.max_hours > stop.max_hours):
            return "the workload was extended" if stop.workload is not None else "its lease was extended"
        return None

    def stop_in_force(self, demand: tuple) -> Optional[StoppedRenting]:
        """The stop held for this demand, while its lease is open and the operator has not acted."""
        stop = self.renting_stopped.get(demand)
        if stop is None:
            return None
        lease = self.leases.get(stop.lease_id)
        if lease is None or not lease.is_open or self._operator_acted(stop, lease) is not None:
            return None
        return stop

    def renting_stopped_for(self, demand: tuple) -> Optional[str]:
        """Why nothing is rented for this demand, where its renting stopped and still holds — or None,
        lifting a stop the operator has acted on since, said once (`renting_resumed`)."""
        stop = self.renting_stopped.get(demand)
        if stop is None:
            return None
        if self.stop_in_force(demand) is not None:
            return stop.refusal
        del self.renting_stopped[demand]
        self._failing.pop(demand, None)
        lease = self.leases.get(stop.lease_id)
        acted = self._operator_acted(stop, lease) if lease is not None and lease.is_open else None
        if acted is not None:
            self.events.record(
                "renting_resumed", f"renting again for {stop.who}: {acted} since it stopped ({stop.words})",
                numbers={"workload": stop.workload, "group": list(stop.group) if stop.group else None,
                         "profile": stop.profile, "acted": acted},
                lease_id=stop.lease_id,
            )
        return None

    def stops_of(self, lease_id: Optional[str] = None, workload: Any = ...) -> list[dict[str, Any]]:
        """The stops in force, for the status and a workload's view: of one lease, or one workload."""
        return [stop.as_dict() for demand, stop in self.renting_stopped.items()
                if (lease_id is None or stop.lease_id == lease_id)
                and (workload is ... or stop.workload == workload) and self.stop_in_force(demand) is not None]

    # --- an image a rented machine could not pull or serve from, remembered by digest (D331) ---

    def failed_images(self) -> list[dict[str, Any]]:
        """Every container image no machine is rented for, oldest first: why, where and when, and
        `example` — the hash of the example input it failed on, or '' where it failed whatever the
        example."""
        rows = self.leases.db.query(
            "SELECT image, example, why, host_id, lease_id, failed_at FROM failed_images ORDER BY failed_at")
        return [dict(row) for row in rows]

    def image_failure(self, image: str, example: Optional[Mapping[str, Any]] = None) -> Optional[dict[str, Any]]:
        """The failure that holds for a build of this image and example input, or None: one whatever
        the example, or one on this very example."""
        rows = self.leases.db.query(
            "SELECT image, example, why, host_id, lease_id, failed_at FROM failed_images "
            "WHERE image = ? AND example IN ('', ?) ORDER BY example", (image, example_key(example)))
        return dict(rows[0]) if rows else None

    def image_of(self, host: RentedHost) -> Optional[str]:
        """The container build's image a rented machine was started from, by digest — or None for a
        machine of another engine."""
        if self.engine_of(host).name != "container":
            return None
        if host.image:
            return host.image
        container = self.container_build_for(host.builds or None)
        return container.tag if container is not None else None

    def image_failed(self, host: RentedHost, words: str, *, example: Optional[Mapping[str, Any]] = None) -> None:
        """Remember the machine's image as one that cannot serve, by its digest — and, where it failed
        on its build's example input (`example`), by that example: the same bytes fail the same way
        on every machine, so no machine is rented for it again until the build names another digest
        (or example), a machine serves it, or the operator clears it. Said once (`image_failed`)."""
        image = self.image_of(host)
        key = example_key(example)
        if image is None or self.leases.db.query(
                "SELECT 1 FROM failed_images WHERE image = ? AND example = ?", (image, key)):
            return
        shown = words if len(words) <= 500 else words[:500] + _CUT
        self.leases.db.execute(
            "INSERT OR REPLACE INTO failed_images (image, example, why, host_id, lease_id, failed_at) "
            "VALUES (?, ?, ?, ?, ?, ?)", (image, key, shown, host.host_id, host.lease_id, time.time()))
        self.events.record(
            "image_failed",
            f"{host.host_id}'s image {image} {shown}: no machine is rented for it again until its build names "
            + ("another digest or example input" if key else "another digest")
            + ", a machine serves it, or the image is cleared",
            numbers={"image": image, "example": key, "why": shown, "machine": host.offer.machine_id},
            host_id=host.host_id, lease_id=host.lease_id,
        )

    def image_suspected(self, host: RentedHost, words: str, example: Optional[Mapping[str, Any]]) -> bool:
        """A server error answering the build's example input (D331): the machine's — its card,
        its memory — or the image's. The first machine to say it is avoided, the image not blamed;
        a second, other machine saying it remembers the image, as `image_failed`. Whether it did."""
        image = self.image_of(host)
        if image is None:
            return False
        key, machine = (image, example_key(example)), host.offer.machine_id
        before = self._image_suspects.get(key)
        if before is not None and before[0] != machine:
            self._image_suspects.pop(key, None)
            self.image_failed(host, f"did not serve: {words} — as machine {before[0]} did before it", example=example)
            return True
        self._image_suspects[key] = (machine, words)
        self.events.record(
            "image_suspected",
            f"{host.host_id}'s server answered {image}'s example input with a server error ({words}): the machine "
            "is given up and avoided; the image is not rented for again if another machine does the same",
            numbers={"image": image, "example": key[1], "machine": machine, "why": words},
            host_id=host.host_id, lease_id=host.lease_id,
        )
        self.avoid(machine, f"answered {image}'s example input with a server error")
        return False

    def image_served(self, host: RentedHost) -> None:
        """A machine served its image (D331): whatever was remembered of that image — a pull
        refused, another machine's failure, a suspicion — no longer holds. Said where something did."""
        image = self.image_of(host)
        if image is None:
            return
        for key in [k for k in self._image_suspects if k[0] == image]:
            self._image_suspects.pop(key, None)
        held = self.leases.db.query("SELECT why FROM failed_images WHERE image = ?", (image,))
        if not held:
            return
        self.leases.db.execute("DELETE FROM failed_images WHERE image = ?", (image,))
        self.events.record("image_cleared", f"{image} may be rented for again: {host.host_id} serves it "
                                            f"(it had failed: {held[0]['why']})",
                           numbers={"image": image, "by": "served"}, host_id=host.host_id, lease_id=host.lease_id)

    def clear_failed_image(self, image: str) -> bool:
        """The operator's word: the image may be rented for again, whatever example it failed on.
        Said once (`image_cleared`)."""
        found = self.leases.db.query("SELECT why FROM failed_images WHERE image = ?", (image,))
        if not found:
            return False
        self.leases.db.execute("DELETE FROM failed_images WHERE image = ?", (image,))
        for key in [k for k in self._image_suspects if k[0] == image]:
            self._image_suspects.pop(key, None)
        self.events.record("image_cleared", f"{image} may be rented for again: cleared by the operator "
                                            f"(it had failed: {found[0]['why']})", numbers={"image": image, "by": "operator"})
        return True

    def failed_image_refusal(self, models: Sequence[str], builds: Optional[Mapping[str, str]] = None) -> Optional[str]:
        """Why no machine is rented to hold these builds, where their image failed on a rented machine
        before (D331) — or None. Said before any market is asked."""
        container = self.container_build_for(dict(builds) if builds else None)
        if container is None:
            return None
        found = self.image_failure(container.tag, container.example)
        if found is None:
            return None
        another = "another digest or example input" if found["example"] else "another digest"
        return (f"no machine is rented for {', '.join(models) or container.tag}: its image {container.tag} failed on a "
                f"rented machine ({found['why']}) — nothing is rented for it until the build names {another} "
                "or the image is cleared (Models → Images not rented for, or DELETE /pool/containers/failed-images)")

    async def _image_refused(self, host: RentedHost, status: InstanceStatus) -> bool:
        """Give up a rented container machine whose image its provider could not pull for a reason that
        is the image's — not there, not this login's, no platform the machine runs — where the provider
        relays Docker's words (D209's reading), and remember the image (D331). Judged while the
        machine is still starting; a download that is slow or retrying is the machine's link (D209)."""
        if host.engine_seen_at is not None or host.agent is not None or self.image_of(host) is None:
            return False
        words = provider_words(status) or ""
        refused = _IMAGE_REFUSED.search(words)
        if refused is None:
            return False
        words = self._without_login(host, words, refused.group(0))
        said = f"could not be pulled — the provider says: {words}"
        self.image_failed(host, said)
        await self.destroy(host, f"its image could not be pulled: {words}", failed_preparing=said)
        return True

    def _without_login(self, host: RentedHost, words: str, safe: str) -> str:
        """A provider's words about a container machine's pull, its registry login's password taken
        out before they are kept anywhere (D183) — a provider may echo the `docker login` it ran. Where
        the login cannot be read, only `safe`, the words the pool itself matched."""
        image = self.image_of(host)
        try:
            login = self.registry_login_for(image, host.builds or None) if image else None
        except Exception:  # noqa: BLE001 — a store that cannot be read: nothing of the provider's kept
            return safe
        return login.scrub(words) if login is not None else words

    async def _pull_with_retries(self, host: RentedHost, engine, client, tag: str):
        """One model's download, tried again when the failure is the kind that passes.

        Found live: three H200 hosts in a row were destroyed because the download stream was
        cut partway ("peer closed connection without sending complete message body"). The
        engine keeps the layers that arrived, so another attempt resumes rather than restarts
        — much cheaper than a new host, and a new host re-downloads everything. A failure the
        engine calls permanent (a tag it does not have) is not retried. Returns None if the
        host is released meanwhile; the last result otherwise.
        """
        attempts = self.rented.teardown.pull_attempts
        wait = self.rented.teardown.pull_retry_after_s
        result = None
        for attempt in range(1, attempts + 1):
            if host.released:
                return None
            host.stage = f"downloading {tag}" + (f" (attempt {attempt} of {attempts})" if attempt > 1 else "")

            samples: list[tuple[float, int]] = []
            # The engine reports each layer of a model on its own (Ollama: `completed` of that layer's
            # `total`), so a small layer after a large one starts again near nothing. The floor judges
            # one layer at a time; the meter adds the layers up.
            layers: dict[int, int] = {}
            had_it = tag in host.fetched_whole

            def progress(done: int, total: int, tag=tag, attempt=attempt, samples=samples, layers=layers,
                         had_it=had_it) -> None:
                now = time.monotonic()
                done, total = int(_count(done)), int(_count(total))
                if total not in layers:
                    samples.clear()  # a new layer: its own window, not the last one's bytes
                arrived = done - layers.get(total, done)
                layers[total] = max(layers.get(total, 0), done)
                if had_it:
                    # Asked for again, after a restart: a layer still there is said whole at once,
                    # and only one seen to grow is downloaded again.
                    host.note_fetched_again(arrived)
                else:
                    host.note_fetched(tag, sum(layers.values()))
                samples.append((now, done))
                grace = self.rented.teardown.slow_pull_grace_s
                # The oldest kept while the next is inside the window, so a full window is ever seen
                # (D208's review): dropping every older sample left it just short, and the floor
                # below, judged over a full window, never fired.
                while len(samples) > 2 and now - samples[1][0] >= max(grace, 1.0):
                    samples.pop(0)
                window = now - samples[0][0]
                mbps = (done - samples[0][1]) * 8 / 1e6 / window if window > 0 else None
                host.progress[tag] = {"completed": done, "total": total, "attempt": attempt, "mbps": mbps}
                host.download.note(now, {tag: {"completed": sum(layers.values())}},
                                   self.download_window_s(), gap_s=self.DOWNLOAD_GAP_S)
                floor = self.rented.teardown.min_pull_mbps
                # Judged only over a full window: a download ramps up, and a blip is not a verdict.
                if floor > 0 and mbps is not None and window >= grace and mbps < floor and done < total:
                    raise PullTooSlow(
                        f"downloading {tag} at {mbps:.0f} Mbps, under the {floor:.0f} Mbps floor for "
                        f"{window:.0f}s — the offer advertised "
                        f"{host.offer.advertised_download_mbps or host.offer.download_mbps:.0f} Mbps"
                    )

            try:
                result = await self._pull(engine, client, tag, progress)
            except PullTooSlow as slow:
                # Not retried: the same link on the same machine will be just as slow.
                host.found_too_slow = True
                host.failed_preparing = self.given_up_unready(host)
                self.events.record(
                    "host_too_slow", f"{host.host_id}: {slow}",
                    numbers={"tag": tag, "floor_mbps": self.rented.teardown.min_pull_mbps,
                             "advertised_mbps": host.offer.advertised_download_mbps or host.offer.download_mbps},
                    host_id=host.host_id, lease_id=host.lease_id,
                )
                self.record_download(host, "too slow")
                return PullResult(tag=tag, ok=False, detail=str(slow), retryable=False)
            if result.ok:
                host.note_fetched(tag, result.bytes_total, whole=True)
                host.progress[tag] = {"completed": result.bytes_total, "total": result.bytes_total, "attempt": attempt}
            if result.ok or not result.retryable or attempt == attempts:
                if not result.ok and attempt > 1:
                    result = dataclasses.replace(
                        result, detail=f"{result.detail} (after {attempt} attempts)"
                    )
                return result
            self.events.record(
                "pull_retry",
                f"{host.host_id}: pulling {tag} was cut ({result.detail}); trying again in "
                f"{wait:.0f}s — attempt {attempt + 1} of {attempts}, resuming what arrived",
                numbers={"tag": tag, "attempt": attempt + 1, "of": attempts, "wait_s": wait},
                host_id=host.host_id,
                lease_id=host.lease_id,
            )
            await asyncio.sleep(wait)
            wait = min(wait * 2, 120.0)
        return result

    @staticmethod
    async def _pull(engine, client, tag: str, progress):
        """Ask for progress where the engine reports it, and do not require it: an engine
        adapter written before progress existed takes two arguments and still works."""
        try:
            return await engine.pull(client, tag, on_progress=progress)
        except TypeError:
            return await engine.pull(client, tag)

    def _progress_from_agent(self, host: RentedHost, tags: list[str], held: dict) -> dict:
        """The agent's report, in the one shape everything downstream reads.

        Both preparation paths feed the same console and the same slow-download check, so they
        must say the same thing: `{tag: {completed, total, attempt, mbps}}`. Found live, the
        first time a rented host was ever prepared through its agent: the agent's own words
        were passed along as they came, and the console drew an empty bar for a download that
        was running at a gigabit.
        """
        now = time.time()
        progress: dict = {}
        for tag in tags:
            model = held.get(tag) or {}
            pulling = model.get("pulling") or {}
            size = int(model.get("size_bytes") or 0)
            if pulling:
                completed = int(pulling.get("completed_bytes") or 0)
                total = int(pulling.get("total_bytes") or 0)
            elif size and (model.get("on_disk") or model.get("loaded")):
                completed = total = size
            else:
                continue
            entry = {"completed": completed, "total": total, "attempt": 1}
            before = (host.progress or {}).get(tag) or {}
            seen_at = before.get("seen_at")
            if pulling and seen_at and now > seen_at and completed >= before.get("completed", 0):
                entry["mbps"] = (completed - before["completed"]) * 8 / 1e6 / (now - seen_at)
            entry["seen_at"] = now
            progress[tag] = entry
        return progress

    def _note_fetched_by_agent(self, host: RentedHost, tags: list[str], report: Mapping[str, Any]) -> None:
        """What the agent says of each model on this machine, counted into what its downloads cost
        (`RentedHost.note_fetched`, D391) on every report, so a lease's cap sees a large download while
        it runs. A model on disk that was never seen arriving came between two reports."""
        models = report.get("models")
        for model in models if isinstance(models, list) else ():
            if not isinstance(model, dict) or model.get("tag") not in tags:
                continue
            pulling = model.get("pulling")
            if isinstance(pulling, dict):
                host.note_fetched(model["tag"], pulling.get("completed_bytes"))
            elif model.get("on_disk") or model.get("loaded"):
                host.note_fetched(model["tag"], model.get("size_bytes"), whole=True)

    def _too_slow_through_agent(self, host: RentedHost, tags: list[str], held: dict) -> Optional[str]:
        """Why this host's download, through its agent, is under the slow-download floor — judged over
        a full window, as over the engine's API, and only while something is still downloading."""
        floor = self.rented.teardown.min_pull_mbps
        if floor <= 0 or not any((held.get(tag) or {}).get("pulling") for tag in tags):
            return None
        recent = host.download.recent_mbps()
        grace = self.rented.teardown.slow_pull_grace_s
        if recent is None or recent[1] < grace or recent[0] >= floor:
            return None
        advertised = host.offer.advertised_download_mbps or host.offer.download_mbps
        return (f"downloading at {recent[0]:.0f} Mbps, under the {floor:.0f} Mbps floor for {recent[1]:.0f}s — "
                f"the offer advertised {advertised:.0f} Mbps")

    #: How long a just-installed agent is given to start answering before the pool prepares
    #: the host without it.
    agent_hold_attempts = 5
    agent_hold_retry_s = 2.0

    def _specs_for(self, host: RentedHost, tags: Sequence[str]) -> dict[str, dict[str, Any]]:
        """What a rented machine's agent is sent of its trained builds with their tags (D179, D180)."""
        specs = self.config.trained_build_specs(tags)
        if specs:
            # A `pytorch` build's memory, as measured on a machine like this one (D299) — the figure it
            # was rented by (D301) — or estimated; the platform the machine says, until it has said,
            # the one rented.
            sizes = {v.tag: v.size_gb for entry in self.config.catalog.values() for v in entry.variants}
            specs = with_memory_figures(self.leases.db, specs, sizes,
                                        machine_platform(host.agent_facts) or rented_platform(host.platform or None))
        return specs

    def inputs_said(self, host: RentedHost) -> dict[str, frozenset[str]]:
        """What a workload's machine says its builds take besides text (D143, D394), where its engine's
        word comes through its agent. Nothing for the shared lease's: another machine may serve those."""
        if host.workload is None or not getattr(self.engine_of(host), "residency_from_agent", False):
            return {}
        return agents.inputs_said(host.agent_models, self.tags_for(host))

    async def ask_inputs(self, host: RentedHost) -> None:
        """The same set asked of a workload's machine once more as it becomes ready, where its last
        answer said nothing of what its builds take: that answer may be from before its server ran."""
        if (host.workload is None or host.agent is None or not host.agent.manage_models or self.inputs_said(host)
                or not getattr(self.engine_of(host), "residency_from_agent", False)):
            return
        tags = sorted(self.tags_for(host))
        specs = self._specs_for(host, tags)
        report = await agents.hold(host.agent, tags, "pinned", transport=self._agent_transport,
                                   **({"specs": specs} if specs else {}))
        if report is not None:
            host.agent_models = report

    async def load_model_set_through_agent(self, host: RentedHost) -> Optional[bool]:
        """Let the host's own agent fetch and hold the model set (D63, stage 3).

        It works toward the whole desired state in the background, one pull at a time, and
        loads each model the moment that model's own download finishes (D57) — so the last
        phase of preparation is not a minute of an idle accelerator on a billing host.

        Returns True when the set is held, False while it is still coming — its engine still
        being installed (D304) — or its agent could not hold it (`host.agent_models` says why), or
        once the host has been given up here, None when this host has no agent to ask — the caller then prepares it the way it always did.
        """
        if host.agent is None or not host.agent.manage_models:
            return None
        tags = sorted(self.builds_wanted(host))
        if getattr(self.engine_of(host), "installed_by_agent", False):
            # Its agent installs what runs the engine (S15): the newest version it carries a set
            # for, started as soon as it is in, since nothing runs there yet to drain. Nothing is
            # held until it runs (D304): held at once, every model failed for want of a program,
            # and the machine was released a minute into an install that would have served (seen
            # live, 2026-12-07). Asked on every pass: a repeat of what is in hand starts nothing.
            # With the hold's patience where no answer came: an agent started a second ago may not
            # be listening yet, and a set held before it was asked to install fails as before.
            status, answer = 502, None
            for attempt in range(self.agent_hold_attempts):
                if attempt:
                    await asyncio.sleep(self.agent_hold_retry_s)
                status, answer = await agents.set_engine_version(host.agent, "latest", transport=self._agent_transport)
                if status != 502:
                    break
            stands, words = agents.install_stands(status, answer)
            if stands == "unknown":
                # Then the facts read earlier on this pass: an agent or its tunnel silent for those
                # tries mid-install does not undo minutes of it, nor is a failed install held. Not
                # an install merely about to start — a refusal (`foreign_engine`) leaves the agent
                # so, which would be waited on to the preparing limit.
                said = (host.agent_facts or {}).get("engine")
                install = said.get("install") if isinstance(said, dict) else None
                seen = agents.install_stands(200, install)
                if seen[0] == "failed" or (seen[0] == "installing" and install.get("working")):
                    stands, words = seen
            if stands == "installing":
                return False  # still coming; the next pass asks again
            if stands == "failed":
                # Nothing is installing it now (the agent tries a failed install again only after
                # minutes): the machine stops billing now, saying why in the agent's words, rather
                # than at the preparing limit as "not ready".
                self.events.record("prepare_failed", f"{host.host_id}: {words}",
                                   host_id=host.host_id, lease_id=host.lease_id)
                await self.destroy(host, words, failed_preparing=words)
                return False
        specs = self._specs_for(host, tags)
        # An agent that was started a second ago may not be listening yet. Seen live: the pool
        # asked the moment the install returned, the one call failed, and the host was prepared
        # the slow way for its whole life — a minute of idle accelerator that D57 exists to
        # remove. A few seconds of patience is cheap next to that; a real silence still falls
        # back, as before.
        report = None
        for attempt in range(self.agent_hold_attempts):
            if attempt:
                await asyncio.sleep(self.agent_hold_retry_s)
            report = await agents.hold(host.agent, tags, "pinned", transport=self._agent_transport,
                                       **({"specs": specs} if specs else {}))
            if report is not None:
                break
        if report is None:
            host.agent_detail = "the agent stopped answering while the model set was loading"
            return None
        host.agent_models = report
        self._note_fetched_by_agent(host, tags, report)
        if self.deliver_uploads is not None:
            # Files uploaded to the pool go to a rented machine as to any (D182), through its tunnel.
            self.deliver_uploads(host.host_id, host.agent, tags, report)
        held = {
            model.get("tag"): model
            for model in report.get("models", [])
            if isinstance(model, dict)
        }
        failed = [
            f"{tag}: {held[tag].get('error')}"
            for tag in tags
            if tag in held and held[tag].get("error")
        ]
        if failed:
            return False  # recorded by the caller, which first tries the hub's token where that is why (D395)
        host.progress = self._progress_from_agent(host, tags, held)
        # A wait the hub asked for (its rate limit) is no part of the link's speed (D395).
        self.note_download(host, any((p := (held.get(tag) or {}).get("pulling")) and not p.get("hub_busy")
                                     for tag in tags))
        slow = self._too_slow_through_agent(host, tags, held)
        if slow is not None:
            # The same floor as a download over the engine's own API (D208): the same link on the
            # same machine will be just as slow, and a large build would take hours on it.
            self.events.record(
                "host_too_slow", f"{host.host_id}: {slow}",
                numbers={"floor_mbps": self.rented.teardown.min_pull_mbps,
                         "advertised_mbps": host.offer.advertised_download_mbps or host.offer.download_mbps},
                host_id=host.host_id, lease_id=host.lease_id,
            )
            self.record_download(host, "too slow")
            self.avoid(host.offer.machine_id, "its download was too slow")
            await self.destroy(host, slow, failed_preparing=self.given_up_unready(host))
            return False
        if not all(held.get(tag, {}).get("loaded") for tag in tags):
            if report.get("loads_by_restart"):
                self._restart_when_downloaded(host, tags, held, report)
            return False
        self.record_download(host, "prepared")
        self.events.record(
            "prepared",
            f"{host.host_id} holds the pool's model set, fetched by its own agent",
            numbers={"tags": tags},
            host_id=host.host_id,
            lease_id=host.lease_id,
        )
        return True

    #: How long before a failed restart request is tried again. The agent answers fast when it
    #: refuses, so without a pause a machine that cannot restart would be asked every pass.
    RESTART_RETRY_S = 120.0
    #: How long after a re-bid a "stopped" instance is the pool's own restart in flight rather
    #: than a new eviction (D106). Long enough for a provider to bring a container back; short
    #: enough that a start that never happens is judged within the pass or two after.
    REBID_GRACE_S = 120.0
    #: How long a workload's group with no machine, whose budget carried no offer, waits before the
    #: market is asked for it again (D394): what a machine costs it to the end falls as its hours run
    #: down. Six searches an hour, where the fault D126 ended was ten a minute.
    BUDGET_LOOK_AGAIN_S = 600.0

    def _restart_when_downloaded(
        self, host: RentedHost, tags: list[str], held: dict[str, dict], report: dict
    ) -> None:
        """Start the engine again once every model this host was bought for is on disk (D97).

        An engine that serves only what it was started with cannot be asked to load a model, so
        on a host the pool created this *is* loading: the agent fetched the weights, and the
        pool's own restart script — installed at boot, never sent over the protocol — starts
        the engine on them. Without it a machine with every model safely downloaded sat
        unserving until it was given up, and was paid for the whole time.

        Asked in the background: a restart waits for the engine to answer, which on a large
        model is minutes, and nothing slow runs in the control pass.
        """
        if host.agent is None:
            return
        # Every model complete on disk, and nothing still downloading. Not the agent's "busy":
        # asking it starts a pass and it reports in the same breath, so it is busy every time
        # the pool asks — waiting on that waited for ever. "On disk" already means complete
        # (the fetch marks a model only when every file has landed).
        if not all(held.get(tag, {}).get("on_disk") for tag in tags):
            return  # still fetching: a restart now would start the engine on half the set
        if any(held.get(tag, {}).get("pulling") for tag in tags):
            return
        if not any(held.get(tag, {}).get("awaiting_restart") for tag in tags):
            return
        on_disk = frozenset(tags)
        if host.restarted_for == on_disk:
            return  # asked already; the engine is loading them
        now = time.time()
        if host.restart_asked_at is not None and now - host.restart_asked_at < self.RESTART_RETRY_S:
            return
        if host.restart_task is not None and not host.restart_task.done():
            return
        host.restarted_for = on_disk
        host.restart_asked_at = now
        self.events.record(
            "engine_restart",
            f"{host.host_id}: every model it was bought for is on disk "
            f"({', '.join(sorted(tags))}); starting its engine on them",
            host_id=host.host_id,
            lease_id=host.lease_id,
        )
        settings = self.restart_settings(host.launch_workers or host.workers, len(tags), host.cards_per_copy)

        async def ask() -> None:
            status, answer = await agents.restart_engine(
                host.agent, settings, transport=self._agent_transport
            )
            if status != 200:
                # Let the next pass after the pause ask again, rather than wait on a restart
                # that was never made.
                host.restarted_for = None
                self.events.record(
                    "engine_restart_failed",
                    f"{host.host_id}: its agent did not restart the engine — "
                    f"{answer.get('detail') or answer.get('error') or status}",
                    host_id=host.host_id,
                    lease_id=host.lease_id,
                )

        host.restart_task = asyncio.create_task(ask(), name=f"gpm:restart:{host.host_id}")

    def restart_settings(self, workers: int, models_held: int, cards_per_copy: int = 1) -> dict[str, int]:
        """The numbers every restart of a rented host's engine the pool asks for carries: its
        workers, the set it holds, its split, and the pool's `rented.context_length` — the
        context it was created with (`instance_env`). The agent writes the engine's numbers
        afresh on a restart, so one without the context started vLLM at the model's own length
        (found live: 262,144 tokens on a 48 GB card, more cache than it had, and it exited)."""
        return agents.wanted_engine_settings(
            workers, models_held, cards_per_copy, context=int(self.rented.context_length or 0))

    def wants_per_card(self, host: RentedHost) -> bool:
        """Whether this host's Ollama is to be started again as one server per card (D190): an
        Ollama host with more than one card — as its agent counts them, else as it was bought —
        whose agent answers and has not said what its launcher chose, started by the pool's own
        start (not an operator's `engine_start`), not yet serving, and whose models fit one card
        (`per_card_fits`, D191). Asked once."""
        if host.per_card_asked or host.agent is None or not host.agent.manage_models:
            return False
        if (self.engine_of(host).name != "ollama" or self.config.rented_setup("ollama").engine_start
                or host.state == "ready"):
            return False
        facts = host.agent_facts or {}
        if (facts.get("engine") or {}).get("layout") is not None:
            host.per_card_asked = True  # its launcher has run: a host adopted after it is not asked again
            return False
        fits, why = self.per_card_fits(host)
        if not fits:
            host.per_card_asked = True
            if why:
                self.events.record("engine_one_server", f"{host.host_id}: its Ollama stays one server across its "
                                   f"cards — {why}", host_id=host.host_id, lease_id=host.lease_id)
            return False
        return True

    def per_card_fits(self, host: RentedHost) -> tuple[bool, Optional[str]]:
        """Whether a server on each of this host's cards would hold every model it is for (D191):
        more than one card, every model's size known, and the set — by the pool's own sizing, as
        the search sized the machine (D111) — within the smallest card. The pool decides, before
        anything is pulled: on the machine nothing is on disk yet to judge by. A reason where it
        does not fit; None where there is one card.

        The cards counted are the host's platform's — its offer's, fixed at the rent (D303); NVIDIA's
        for a host rented before that was kept — as its agent lists them (D302): an AMD machine's
        cards are counted as its own (D309), and the machine's card count from its offer stands in
        where its agent lists none. A server is pinned to each card — an NVIDIA card by
        `CUDA_VISIBLE_DEVICES`, an AMD card by `ROCR_VISIBLE_DEVICES` (D329) — and to AMD's
        only where they are all one product, by the device id its agent gives each — as its agent
        judges them: it gives a processor's own graphics no server, and runs one server across cards
        that differ or whose device id it could not read."""
        facts = host.agent_facts or {}
        platform = host.platform or "cuda"
        accelerators = facts.get("accelerators")
        own = [card for card in accelerators if isinstance(card, dict) and card.get("kind") == platform] \
            if isinstance(accelerators, list) and accelerators else []
        cards = len(own) if own else int(getattr(host.offer, "gpus", 1) or 1)
        if cards < 2:
            return False, None
        maker = agents.CARD_MAKERS.get(platform, platform)
        if platform not in PIN_VARIABLES:
            return False, (f"its {cards} cards are {maker}'s, and the agent pins a server to NVIDIA's and AMD's "
                           "cards alone")
        products = sorted({str(card.get("device_id") or "not read") for card in own})
        if platform == "rocm" and own and (len(products) > 1 or "not read" in products):
            return False, (f"its {cards} cards are {maker}'s, not all of one product its agent read (device ids "
                           f"{', '.join(products)}), and its agent puts a server on each of AMD's cards only "
                           "where they are all one")
        sizes = self.build_sizes(self.models_of(host), host.builds or None)
        unknown = sorted(model for model, size in sizes.items() if not size)
        if unknown or not sizes:
            return False, f"the size of {', '.join(unknown) or 'its models'} is not known, so it cannot be told they fit one card"
        memory = [card.get("memory_bytes") for card in own]
        if own and all(isinstance(size, int) and size > 0 for size in memory):
            card_gb = min(memory) / 1e9
        else:
            card_gb = float(getattr(host.offer, "gpu_memory_gb", 0.0) or 0.0)
        needs = needs_for(sizes, 1, self.build_memory(self.models_of(host), host.builds or None))
        if needs.card_memory_gb > card_gb:
            return False, (f"its models need {needs.card_memory_gb:.0f} GB of a card and its smallest has "
                           f"{card_gb:.0f} GB")
        return True, None

    def recover_per_card(self, host: RentedHost) -> None:
        """Ask again, in the background, for the engine of a host whose servers per card are recorded
        and whose router is not running (D190): killed, or the record outlived the processes (a
        machine started again by its provider, D106). Three times at most, two minutes apart."""
        if host.agent is None or self.engine_of(host).name != "ollama" or self.config.rented_setup("ollama").engine_start:
            return
        layout = ((host.agent_facts or {}).get("engine") or {}).get("layout")
        if not isinstance(layout, dict) or not layout.get("servers") or layout.get("running"):
            return
        now = time.time()
        if host.per_card_recoveries >= self.PER_CARD_RECOVERIES:
            return
        if host.per_card_recovered_at is not None and now - host.per_card_recovered_at < self.RESTART_RETRY_S:
            return
        if host.restart_task is not None and not host.restart_task.done():
            return
        host.per_card_recoveries += 1
        host.per_card_recovered_at = now
        self.events.record(
            "engine_per_card_recovered",
            f"{host.host_id}: the router in front of its Ollama servers per card is not running; "
            f"starting its engine again ({host.per_card_recoveries} of {self.PER_CARD_RECOVERIES})",
            host_id=host.host_id, lease_id=host.lease_id,
        )
        host.restart_task = asyncio.create_task(self._restart_per_card(host), name=f"gpm:per-card:{host.host_id}")

    #: How often a host's servers per card are started again when their router is found not running.
    PER_CARD_RECOVERIES = 3

    async def start_per_card(self, host: RentedHost) -> None:
        """Start a several-card Ollama host's engine again through its agent, before any model is
        pulled, so that the pool's restart script — at boot without the agent's archive, and so the
        one server — now finds the launcher and starts an Ollama on each card behind the router
        (D190), or the one server where the cards or the models do not allow it (D191). With the
        host's own numbers, as any restart: the workers it was launched for, the set it holds, its
        context. A restart that fails leaves the one server serving, as before; it is said, and the
        host prepares on it."""
        if not self.wants_per_card(host):
            return
        await self._restart_per_card(host)

    async def _restart_per_card(self, host: RentedHost) -> None:
        host.per_card_asked = True
        settings = self.restart_settings(host.launch_workers or host.workers, len(self.tags_for(host)))
        self.events.record(
            "engine_per_card",
            f"{host.host_id}: its agent is on the machine; starting its Ollama again, as one server per card",
            host_id=host.host_id,
            lease_id=host.lease_id,
        )
        status, answer = await agents.restart_engine(host.agent, settings, transport=self._agent_transport)
        if status != 200 or not answer.get("engine_answers"):
            self.events.record(
                "engine_per_card_failed",
                f"{host.host_id}: its Ollama was not started again as one server per card — "
                f"{str(answer.get('detail') or answer.get('error') or answer.get('restart_output') or status)[-300:]}",
                host_id=host.host_id,
                lease_id=host.lease_id,
            )

    async def load_model_set(self, host: RentedHost, engine, client) -> bool:
        """Fetch the set, loading each model as its own download finishes, then check they are
        resident **together** — a host that cannot hold the whole set does not join the pool.

        Loading as each lands rather than after them all (D57) is worth about a minute of idle
        accelerator on a billing host, and it holds whether or not this host runs an agent: the
        agent does the same thing on hosts that have one.
        """
        tags = sorted(self.tags_for(host))
        moved = 0
        for tag in tags:
            result = await self._pull_with_retries(host, engine, client, tag)
            if result is None:
                return False  # the host was released while its download was being retried
            if not result.ok:
                if not result.retryable and not host.found_too_slow:
                    # The engine's word that the build cannot be had here — not a link cut, nor one
                    # too slow, which are this machine's — counted for its demand (D313).
                    host.failed_preparing = f"pulling {tag} failed: {result.detail}"
                self.events.record(
                    "prepare_failed",
                    f"{host.host_id}: pulling {tag} failed: {result.detail}",
                    numbers={"tag": tag, "retryable": result.retryable},
                    host_id=host.host_id,
                    lease_id=host.lease_id,
                )
                self.avoid(host.offer.machine_id, f"could not download {tag}")
                return False
            moved += result.bytes_total
            host.stage = f"loading {tag} while the rest downloads"
            try:
                await engine.load_and_pin(client, [tag])
            except Exception as exc:  # noqa: BLE001 — the whole-set check below is the verdict
                # Not fatal on its own: what decides is whether the set is resident together,
                # which is checked once everything has landed.
                log.info("%s: %s did not load as it landed (%s); trying again with the set", host.host_id, tag, exc)

        host.stage = "checking the model set is resident together"
        try:
            await engine.load_and_pin(client, tags)
        except Exception as exc:  # noqa: BLE001 - the engine says why, and the host does not join
            host.failed_preparing = f"the model set would not stay resident together: {exc}"
            self.events.record(
                "prepare_failed",
                f"{host.host_id}: the model set would not stay resident together: {exc}",
                host_id=host.host_id,
                lease_id=host.lease_id,
            )
            return False

        host.stage = ""
        self.record_download(host, "prepared")
        self.events.record(
            "prepared",
            f"{host.host_id} holds the pool's model set; download moved {moved / 1e9:.2f}GB "
            f"at ${host.download_cost:.4f}",
            numbers={"bytes": moved, "download_cost": host.download_cost, "tags": tags},
            host_id=host.host_id,
            lease_id=host.lease_id,
        )
        return True

    @property
    def required_tags(self) -> frozenset[str]:
        """Every build the pool may be asked to put on a rented host. Where each host holds one
        model this is the union across them, not what any single machine carries."""
        return self.tags_for(None)

    def tags_for(self, host: Optional[RentedHost]) -> frozenset[str]:
        """The builds one host must hold (D94) — what it was bought for, or the whole rented set
        for a host bought before the pool assigned models."""
        if host is not None and host.builds:
            # Bought as a profile: exactly the builds it named, whatever the catalog lists first.
            return frozenset(host.builds.values())
        if host is None and self.rented.rent_profiles:
            return frozenset(
                tag for models in self.rented.profiles_rented().values() for tag in models.values()
            )
        from ..catalog import variants_for_host

        variants = variants_for_host(
            self.models_of(host) if host is not None else self.rented_models,
            self.config.catalog,
            # A machine's own platform (D303); before there is one, the one it is searched for on.
            self.capabilities_of(host) if host is not None else self.capabilities_for(),
            self.engine_of(host).name if host is not None else self.config.rented_engine(),
        )
        return frozenset(group[0].tag for group in variants.values() if group)

    # --- parking (spec §8) ---

    async def restart_parked(self, lease: Lease, workload: Optional[str] = None,
                             group: Optional[tuple[str, ...]] = None,
                             holding: Optional[str] = None) -> Optional[RentedHost]:
        """Parked hosts are tried before new offers: no download, minutes instead of tens of
        minutes. It must still win the auction on that machine within the ceilings. Only this
        demand's own: another workload's host holds another model (D115), and another group's
        other models (D118). `holding`: only one that holds this model — the one asked for (D315)."""
        for host in self.hosts_of(workload, group):
            if host.state != "parked" or host.must_end is not None:
                continue
            if holding is not None and holding not in self.models_served(host):
                continue
            if self.put_aside_for_its_card(host) is not None:
                # Never started again (D396). Only passed over here: releasing it can close the very
                # lease the caller goes on to rent under, so the pass releases it, before any.
                continue
            if host.connection_name not in self.searchable():
                continue  # a disabled connection rents nothing, a restart included (D129)
            limit = self.lease_hours_on(host.connection_name)
            if limit is not None and (limit < lease.max_hours or host.hours_held >= limit):
                continue  # no dead-man timer there: this lease, or this host's hours, run past it
            account = self.resolve(host.connection_name) or host.connection_name
            broke = self.balance_refusal(account, host.bid_hourly, without=host)
            if broke is not None:
                # Restarting starts its bid billing again: new spending, which the account would
                # not cover (D188). Decided before the market is asked, and said once in a while.
                self._say_balance_refusal(account, f"{host.host_id} stays parked: {broke}", lease, host.host_id)
                continue
            # Restarted only where its demand rents its kind now (D317): a workload's machine by the
            # workload's own kind, as its rental asks — not the pool's mode, which only the shared
            # lease follows. Its own listing alone is asked: the machine is found nowhere else.
            held_to = self.policy_of_host(host)
            if host.offer.country is None and held_to.limits_countries:
                # Never said, or rented before it was kept: its provider is asked now, and only what it
                # answers decides (D392) — an answer that fails to come releases nothing.
                try:
                    now_said = await self.provider_for(host).status(host.instance)
                except ProviderError as exc:
                    if host.host_id not in self._said_unplaced:  # once, until it answers
                        self._said_unplaced.add(host.host_id)
                        self.events.record("park_restart_refused", f"{host.host_id} stays parked: its search limits "
                                           f"countries, and its provider could not be asked where it is: {exc}",
                                           host_id=host.host_id, lease_id=lease.lease_id)
                    continue
                self._said_unplaced.discard(host.host_id)
                if now_said.state == InstanceState.GONE:
                    continue  # the next pass finds it gone
                host.offer = dataclasses.replace(host.offer, country=now_said.country)
            elsewhere = country_refusal(host.offer.country, held_to)
            if elsewhere is not None:
                # Its search no longer allows where it is (D392), so nothing would restart it: kept, it
                # would only bill its disk.
                self.events.record("country_refused", f"{host.host_id} is not restarted from its park: {elsewhere}; "
                                   "releasing it", numbers={"country": host.offer.country},
                                   host_id=host.host_id, lease_id=lease.lease_id)
                await self.end_now(host, elsewhere)
                continue
            own = "interruptible" if host.offer.interruptible else "on_demand"
            if not SEARCH_KINDS[self.kinds_rented_for(host.workload, host.burst) or self.rented.mode][
                    0 if host.offer.interruptible else 1]:
                continue
            offers = await self._offers(kinds=own, connections=[host.connection_name], fresh=True, held_to=held_to)
            same_machine = next((o for o in offers if self._at(o) == self._at(host.offer)
                                 and o.interruptible == host.offer.interruptible
                                 and o.bidding == host.offer.bidding), None)
            if same_machine is None:
                continue
            bid = price_bid(same_machine, self.rented.bidding, held_to, lease.max_all_in_hourly)
            capped = self._cap_bid(bid.hourly, lease, same_machine, held_to)
            if capped is None:
                continue
            refused = self._refuse_rebid(host, capped, lease)
            if refused is None:
                refused = self.balance_refusal(account, capped, without=host)
                if refused is not None:
                    self._say_balance_refusal(account, f"{host.host_id} stays parked: {refused}", lease, host.host_id)
                    continue
            if refused is not None:
                self.events.record("park_restart_refused", f"{host.host_id} stays parked: {refused}",
                                   host_id=host.host_id, lease_id=lease.lease_id)
                continue
            try:
                provider = self.provider_for(host)
                if same_machine.bidding:
                    await provider.set_bid(host.instance, capped)
                await provider.start(host.instance)
            except ProviderError as exc:
                self.events.record(
                    "park_restart_failed",
                    f"{host.host_id} could not be restarted: {exc}; it stays parked",
                    host_id=host.host_id,
                    lease_id=lease.lease_id,
                )
                continue
            host.settle()  # parked until now, at its disk's rate
            if host.lease_id != lease.lease_id:
                host.move_to_lease(lease.lease_id)  # the new lease pays from its restart only
            host.bid_hourly = capped
            host.mark_preparing()  # its clock starts now, not when it was first rented
            host.parked_at = None
            host.idle_since = None
            self.events.record(
                "park_restarted",
                f"{host.host_id} restarted from parked at ${capped:.3f}/h — it already holds "
                "the models, so nothing is downloaded",
                numbers={"bid": capped, "machine": host.offer.machine_id},
                host_id=host.host_id,
                lease_id=lease.lease_id,
            )
            return host
        return None

    async def expire_parked(self) -> None:
        """Parking is never open-ended: past the limit the disk stops being worth its storage."""
        limit = self.rented.teardown.max_park_hours * 3600
        now = time.time()
        for host in list(self.hosts.values()):
            if host.released or host.state != "parked" or host.parked_at is None:
                continue
            idle_limit = self.rented.teardown.destroy_after_minutes * 60
            if host.idle_since is not None and now - host.idle_since >= idle_limit:
                await self.destroy(
                    host,
                    f"unused for {(now - host.idle_since) / 60:.1f} min, past the "
                    f"{self.rented.teardown.destroy_after_minutes:g} min limit",
                )
                continue
            if now - host.parked_at >= limit:
                await self.destroy(
                    host, f"parked longer than the {self.rented.teardown.max_park_hours}h limit"
                )

    async def release_parked_put_aside(self) -> None:
        """A parked host put aside for its card is never started again, so it would only bill for its
        disk (D396). A step of its own, before the pass reads the leases it rents under: a prepared
        host's lease closes with it (D47)."""
        for host in list(self.hosts.values()):
            if host.released or host.state != "parked":
                continue
            slowed = self.put_aside_for_its_card(host)
            if slowed is not None:
                await self.destroy(host, f"released rather than kept parked: {slowed}")

    # --- adopting what a previous supervisor rented (spec §1.2) ---

    def published_ref(self, host: RentedHost) -> dict:
        """Everything a successor needs to pick this host up: no secret, only facts."""
        return {
            "instance_id": host.instance.instance_id,
            "machine_id": host.offer.machine_id,
            "bid_hourly": host.bid_hourly,
            "created_at": host.created_at,
            "ready_at": host.ready_at,
            "prepared": host.prepared,
            "hold_until": host.hold_until,
            "when_ready": host.when_ready,
            "download_cost": host.download_cost,
            # What of it is not beside `accrued` for its lease to pay, and the bytes it was for: lost,
            # a restarted pool would charge a download twice, or to the wrong lease (D391).
            "download_base": host.download_base,
            "fetched": dict(host.fetched),
            "fetched_whole": sorted(host.fetched_whole),
            "fetched_again": host.fetched_again,
            "workers": host.workers,
            "interruptible": host.interruptible,
            "engine_seen_at": host.engine_seen_at,
            "state": host.state,
            "parked_at": host.parked_at,
            "idle_since": host.idle_since,
            "launch_workers": host.launch_workers,
            "engine": host.engine,
            "engine_port": host.engine_port,
            "platform": host.platform,
            # The image it was started from (D366): a restarted supervisor follows the
            # machine, never what the file names now.
            "image": host.image,
            # What it was bought to hold. Left out once, so a restarted supervisor read every
            # host bought for one model as holding the whole rented set.
            "models": list(host.models),
            "profile": host.profile,
            "builds": dict(host.builds),
            "cards_per_copy": host.cards_per_copy,
            "workload": host.workload,
            "burst": host.burst,
            "disk_gb": host.disk_gb,
            # Beside the offer, not in it: a release from before connections builds the offer from
            # this dict and refuses a field it does not know — rolling back must still adopt (D129).
            "offer": {k: v for k, v in dataclasses.asdict(dataclasses.replace(host.offer, raw={})).items()
                      if k not in ("connection", *_OFFER_FIELDS_BESIDE)},
            # Beside the offer for the same reason: fields 0.32 added (D138, D139).
            "offer_beside": {k: (list(v) if isinstance(v, tuple) else v)
                             for k, v in ((k, getattr(host.offer, k)) for k in _OFFER_FIELDS_BESIDE)},
            "connection": host.connection_name,
            # Its model volume, and what its agent has said of it (D139): lost, a restarted pool
            # would park a host with nothing to keep, and never learn its volume was filled.
            "volume_id": host.volume_id,
            "models_source": host.models_source,
            "volume_reported": host.volume_reported,
            # Of the provider's figure for it, what was a lease before's (`move_to_lease`): lost, a
            # restarted pool would charge its current lease for all of it (D323). What it has cost
            # its current lease, settled, and from when — lost, a restarted pool would estimate it
            # from its rental, a lease before's time with it, and a parked one at its disk's rate
            # throughout. Its figure last read, and its estimate then, for the next move's share.
            # Its label, for its charge to be asked by after it is gone.
            "charges_base": host.charges_base,
            "accrued": host.accrued,
            "accrued_at": host.accrued_at,
            "reported_spend_total": host.reported_spend_total,
            "charges_read_estimate": host.charges_read_estimate,
            # That it must go, and why (D392): its country is already the one it was found in, so
            # nothing else would tell a restarted supervisor.
            "must_end": host.must_end,
            "label": host.instance.label,
        }

    @staticmethod
    def _take_in_download(host: RentedHost) -> None:
        """A machine whose record was written before downloads were counted into the estimate (D391):
        its lease is charged for its download now, once — or not at all where the machine came to it
        from another lease, on which it was downloaded. Its estimate as it stood when the provider's
        figure was last read rises with it: that figure held the download already, and the next move
        to a lease (`move_to_lease`) must not take it for spent since."""
        if host.charges_base > 0:
            host.download_base = host.download_cost
        elif host.charges_read_estimate is not None:
            host.charges_read_estimate += host.download_cost

    async def adopt(self, rows: list) -> Optional[list[str]]:
        """On start, list what the provider has under this pool's label, take back what the
        database says was intended, and leave the rest for the sweep.

        The provider is the source of truth for what exists; the database for what was
        intended. A restart is not a reason to destroy a good host — nor to keep billing for
        one that is gone.
        """
        # "Could not ask" is not "nothing there" (D44, D61). Dropping rows on it once told the
        # caller to forget a host — and the next supervisor, finding the instance with no record
        # of it, destroyed a healthy host as an orphan (seen live). Per connection (D129): one
        # that cannot be asked, or is no longer configured, holds back only its own hosts.
        by_connection: dict[str, list] = {}
        for row in rows:
            ref = row.provider_ref or {}
            named = ref.get("connection") or (ref.get("offer") or {}).get("connection") or self.legacy_connection
            by_connection.setdefault(self.resolve(named) or f"?{named}", []).append(row)
        pending: dict[str, list] = {}
        existing: dict[tuple[str, str], Instance] = {}
        answered = 0
        # Every configured connection is asked, rows or not: "nobody could be asked" must mean
        # exactly that, or a retry holding only one account's rows reads as the whole pool down.
        for name, provider in list(self.providers.items()):
            try:
                existing.update({(name, i.instance_id): i for i in await provider.list_instances(self.label_prefix)})
                answered += 1
            except Exception as exc:  # a plug-in's own failure, of any kind, stays its own (D129)
                log.warning("could not list %s's instances to adopt: %s", name, exc)
                if name in by_connection:
                    pending[name] = by_connection[name]
        for name, held in by_connection.items():
            if name.startswith("?"):
                pending[name[1:]] = held
        if rows and not answered:
            self.pending_adoption = pending
            return None  # nothing could be asked: every record kept, and the pass waits (D61)
        for name, held in pending.items():
            # Said when it changes, not every pass (D82).
            ids = tuple(sorted(r.host_id for r in held))
            if self._said_pending.get(name) == ids:
                continue
            self._said_pending[name] = ids
            gone = name not in self.providers
            self.events.record(
                "adoption_deferred",
                (f"{len(held)} rented host(s) are on provider connection {name!r}, which is no longer configured: "
                 "their records are kept, and nothing is done to them until it is again") if gone else
                (f"provider connection {name!r} could not be asked about {len(held)} rented host(s); their records "
                 "are kept and it is not swept until it can be — the other connections carry on"),
                numbers={"hosts": list(ids), "connection": name},
            )
        for name in [n for n in self._said_pending if n not in pending]:
            del self._said_pending[name]
        self.pending_adoption = pending
        held_back = {r.host_id for held in pending.values() for r in held}
        rows = [row for row in rows if row.host_id not in held_back]

        adopted: list[str] = []
        for row in rows:
            ref = row.provider_ref or {}
            instance_id = ref.get("instance_id")
            if not instance_id or "offer" not in ref:
                continue
            row_connection = self.resolve(
                ref.get("connection") or (ref.get("offer") or {}).get("connection") or self.legacy_connection) or ""
            instance = existing.get((row_connection, instance_id))
            if instance is None:
                self.events.record(
                    "host_gone",
                    f"{row.host_id} was intended but the provider no longer has "
                    f"{instance_id}; dropped from the table",
                    numbers={"instance": instance_id},
                    host_id=row.host_id,
                    lease_id=row.lease_id,
                )
                # Ended while no supervisor ran — its timer fired, or its provider took it: what
                # it cost may still be posted (D323).
                self.await_charges(ref.get("connection") or (ref.get("offer") or {}).get("connection"),
                                   Instance(instance_id=str(instance_id), label=ref.get("label"),
                                            machine_id=(ref.get("offer") or {}).get("machine_id")),
                                   row.host_id, row.lease_id, _count(ref.get("charges_base"), whole=False))
                continue

            host = RentedHost(
                host_id=row.host_id,
                instance=instance,
                offer=Offer(**{**{k: v for k, v in ref["offer"].items() if k != "connection"},
                               **_offer_beside(ref.get("offer_beside")),
                               "connection": row_connection}),
                volume_id=ref.get("volume_id"),
                models_source=str(ref.get("models_source") or "hub"),
                volume_reported=bool(ref.get("volume_reported")),
                bid_hourly=float(ref.get("bid_hourly") or row.hourly_rate or 0.0),
                lease_id=row.lease_id or "",
                created_at=float(ref.get("created_at") or time.time()),
                state=ref.get("state") if ref.get("state") in ("parked", "ready", "preparing") else "preparing",
                ready_at=ref.get("ready_at"),
                prepared=bool(ref.get("prepared")),
                hold_until=ref.get("hold_until"),
                models=tuple(ref.get("models") or ()),
                profile=ref.get("profile"),
                builds={str(k): str(v) for k, v in (ref.get("builds") or {}).items()},
                # A row from before splitting existed ran a copy on every card.
                cards_per_copy=int(ref.get("cards_per_copy") or 1),
                workload=ref.get("workload"),
                burst=bool(ref.get("burst")),
                # A row from before it was written: the least the pool rents, never its offer's.
                disk_gb=_amount(ref.get("disk_gb")) or self.rented.disk_gb,
                when_ready=ref.get("when_ready") or "join",
                download_cost=_count(ref.get("download_cost"), whole=False),
                download_base=_count(ref.get("download_base"), whole=False),
                fetched={str(tag): int(_count(done)) for tag, done in (ref.get("fetched") or {}).items()},
                fetched_whole={str(tag) for tag in ref.get("fetched_whole") or ()},
                fetched_again=int(_count(ref.get("fetched_again"))),
                parked_at=ref.get("parked_at"),
                idle_since=ref.get("idle_since"),
                launch_workers=int(ref.get("launch_workers") or 0),
                # What its engine was launched with. A row from before profiles existed was
                # launched with the rented default of the day.
                workers=int(ref.get("workers") or self.rented.workers),
                interruptible=bool(ref.get("interruptible", True)),
                engine_seen_at=ref.get("engine_seen_at"),
                engine=str(ref.get("engine") or ""),
                engine_port=int(ref.get("engine_port") or 0),
                platform=str(ref.get("platform") or ""),
                image=ref.get("image") if isinstance(ref.get("image"), str) else None,
                charges_base=_count(ref.get("charges_base"), whole=False),
                accrued=_count(ref.get("accrued"), whole=False),
                accrued_at=_amount(ref.get("accrued_at")),
                reported_spend_total=_count(ref.get("reported_spend_total"), whole=False),
                charges_read_estimate=_amount(ref.get("charges_read_estimate")),
                must_end=ref.get("must_end") if isinstance(ref.get("must_end"), str) else None,
            )
            if "download_base" not in ref:
                self._take_in_download(host)
            if host.idle_since is not None:
                # Paused for idleness: load, not the lease, brings it back.
                self.unit(host.workload, self.group_of_host(host)).idle_gate = True
            was_ready = host.state == "ready"
            host.ready_recorded = was_ready
            if was_ready:
                # Readiness is re-verified, never assumed — and the clock on "not ready in
                # time" starts now, not when the host was created (D50).
                host.state = "adopting"
            if host.must_end is None:
                host.mark_preparing()
            elif host.state != "parked":
                host.state, host.drain_reason = "draining", host.must_end  # never back in service (D392)
            was_ready = was_ready and host.must_end is None
            try:
                host.connection = await self.provider_for(row_connection).connection(instance)
            except ProviderError as exc:
                log.warning("no connection details for %s yet: %s", row.host_id, exc)
            if host.state != "parked" and host.connection is not None:
                host.dial_url = host.connection.public_url or await self._open_tunnel(
                    row.host_id, host.connection, self.port_of(host)
                )
            if was_ready and self.forward_survived(row.host_id):
                # Its forward outlived the last supervisor and is still up on the same port, so
                # the router never stopped reaching it (D110). It keeps `ready` rather than
                # leaving routing to be re-verified: the pass's probe checks it now as it checks
                # every host every pass, and takes it out if it no longer holds its models.
                host.state = "ready"
            self.hosts[row.host_id] = host
            adopted.append(row.host_id)
            self.events.record(
                "adopted",
                f"{row.host_id} taken back after a restart: {instance_id} on "
                f"{host.offer.machine_id} at ${host.bid_hourly:.3f}/h, held "
                f"{host.hours_held:.2f}h so far",
                numbers={"instance": instance_id, "bid": host.bid_hourly, "created_at": host.created_at},
                host_id=row.host_id,
                lease_id=host.lease_id,
            )
        return adopted

    async def _left_nothing_behind(self, label: str, lease: Lease, connection: Optional[str] = None,
                                   found: Optional[list[str]] = None) -> bool:
        """After a bid the provider reported lost: is anything running under its label?

        Returns False when something was left and could not be ended, or when the provider
        could not be asked at all — either way the pool stops bidding rather than stacking a
        second machine on top of one that may be billing.
        """
        try:
            stray = await self.provider_for(connection or self.connection).list_instances(label)
        except ProviderError as exc:
            self.events.record(
                "bid_unverifiable",
                f"a bid failed and the provider could not be asked what it left behind ({exc}); "
                "no further bids this pass",
                numbers={"label": label},
                lease_id=lease.lease_id,
            )
            return False
        if not stray:
            return True
        if found is not None:
            found.extend(instance.instance_id for instance in stray)

        ended = []
        for instance in stray:
            self.events.record(
                "bid_left_an_instance",
                f"the bid reported lost had in fact created {instance.instance_id}; destroying it",
                numbers={"instance": instance.instance_id, "label": label},
                lease_id=lease.lease_id,
            )
            if await self._destroy_instance(instance, "left behind by a failed bid", connection):
                ended.append(instance.instance_id)
        if len(ended) == len(stray):
            return True
        self.events.record(
            "bid_left_an_instance_undestroyed",
            "an instance left by a failed bid could not be destroyed; no further bids this pass",
            numbers={"label": label},
            lease_id=lease.lease_id,
        )
        return False

    # --- release what should not exist ---

    async def sweep_orphans(self) -> None:
        """The provider is the source of truth for what exists; the database for what was
        intended. Anything carrying this pool's label that we did not intend is swept."""
        known = {(self.resolve(host.connection_name), host.instance.instance_id)
                 for host in self.hosts.values() if not host.released}
        for name, provider in list(self.providers.items()):
            if name in self.pending_adoption:
                continue  # its hosts are not taken back yet: what it lists may be ours
            try:
                instances = await provider.list_instances(self.label_prefix)
            except ProviderError as exc:
                log.warning("could not list %s's instances: %s", name, exc)
                continue
            self._unended.get(name, set()).intersection_update(i.instance_id for i in instances)
            for instance in instances:
                if (name, instance.instance_id) in known:
                    continue
                self.events.record(
                    "orphan_swept",
                    f"instance {instance.instance_id} carries this pool's label but was never "
                    "intended; destroying so it stops billing",
                    numbers={"instance": instance.instance_id, "label": instance.label, "connection": name},
                )
                await self._destroy_instance(instance, "orphan", name)
        await self.sweep_volumes()

    async def sweep_volumes(self) -> None:
        """A volume under the pool's label whose workload is over, or that the pool has no record
        of, is deleted (D116). A provider that cannot be asked leaves every volume where it is:
        "could not list" is never "none there" (D61)."""
        live = {(self.resolve(v.connection or self.legacy_connection) or v.connection, v.volume_id): v
                for v in self.workload_store.volumes()}
        for name, provider in list(self.providers.items()):
            if not provider.capabilities.volumes:
                continue
            try:
                found = await provider.list_volumes(self.label_prefix)
            except ProviderError as exc:
                log.warning("could not list %s's volumes: %s", name, exc)
                continue
            settings = self.rented.providers.get(name)
            attached = {h.volume_id for h in self.hosts.values() if h.volume_id}
            # A volume the pool holds a record of that the provider no longer lists is gone — deleted
            # by hand, or by the provider for an empty account — and its record goes with it, or it
            # would be handed to new hosts and counted as spend for ever (the code review's finding).
            # A few minutes' grace for one just made, which a listing may not show yet.
            listed = {v.volume_id for v in found}
            for (connection, volume_id), record in live.items():
                if (connection == name and record.location is not None and volume_id not in listed
                        and time.time() - record.created_at > VOLUME_LISTING_GRACE_S):
                    self.workload_store.volume_deleted(volume_id)
                    self.events.record(
                        "volume_gone",
                        f"model volume {volume_id} at {record.location} is gone at {name}; new hosts download "
                        "their models, and the next one there makes a new volume",
                        numbers={"volume": volume_id, "location": record.location, "workload": record.workload})
            for volume in found:
                record = live.get((name, volume.volume_id))
                if record is not None and record.workload in self.workloads:
                    if (record.location is None or volume.volume_id in attached or settings is None
                            or settings.keep_models):
                        continue
                    # Keeping models was turned off for this account: each of its model volumes
                    # goes once no host has it (D139).
                    await self._delete_volume(volume.volume_id, f"keeping models between hosts is off for {name}", name)
                    continue
                await self._delete_volume(volume.volume_id, "its workload is over" if record else "never recorded by this pool",
                                          name)

    async def delete_volumes(self, workload: str) -> None:
        """Every volume of a workload that is over."""
        for volume in self.workload_store.volumes(workload):
            await self._delete_volume(volume.volume_id, f"workload {workload} is over", volume.connection or None)

    async def _delete_volume(self, volume_id: str, why: str, connection: Optional[str] = None) -> None:
        try:
            provider = self.provider_for(connection or self.legacy_connection)
            await provider.delete_volume(volume_id)
            remaining = {v.volume_id for v in await provider.list_volumes(self.label_prefix)}
        except ProviderError as exc:
            log.warning("could not delete volume %s: %s", volume_id, exc)
            return
        if volume_id in remaining:
            return  # asked again next pass; a delete counts only once the listing agrees
        self.workload_store.volume_deleted(volume_id)
        self.events.record("volume_deleted", f"volume {volume_id} deleted and verified: {why}",
                           numbers={"volume": volume_id})

    # --- recover what is broken ---

    async def _image_pull_stuck(self, host: RentedHost, status: InstanceStatus) -> bool:
        """Give up a host whose image download keeps failing (D209), where its provider relays the
        download's own words. A layer cut and tried again from the start never arrives on a slow
        enough link — seen live, one 3.8 GB layer retried for an hour — and nothing of the pool's
        runs on the machine until the image is there. Judged while the host is still starting:
        retrying with no layer finishing for `max_pull_retrying_minutes`."""
        limit = self.rented.teardown.max_pull_retrying_minutes
        if limit <= 0 or host.engine_seen_at is not None or host.agent is not None \
                or status.state != InstanceState.SCHEDULING:
            host.pull_retrying_since = None
            return False
        words = provider_words(status) or ""
        if any(done in words for done in _LAYER_DONE):
            host.pull_retrying_since = None  # a layer finished: it is moving
            return False
        if not _PULL_RETRYING.search(words):
            return False
        now = time.time()
        host.pull_retrying_since = host.pull_retrying_since or now
        minutes = (now - host.pull_retrying_since) / 60
        if minutes < limit:
            return False
        self.avoid(host.offer.machine_id, "its image download kept retrying")
        words = self._without_login(host, words, "Retrying")  # a provider may echo its `docker login` (D183)
        self.events.record(
            "image_pull_stuck",
            f"{host.host_id}: the provider's download of its image has been retrying for {minutes:.0f} minutes "
            f"with no layer finishing (limit {limit:g}); giving it up. The provider says: {words}",
            numbers={"minutes": round(minutes, 1), "machine": host.offer.machine_id},
            host_id=host.host_id, lease_id=host.lease_id,
        )
        await self.destroy(host, f"its image download kept retrying for {minutes:.0f} minutes",
                           failed_preparing=self.given_up_unready(host))
        return True

    async def handle_evictions(self) -> None:
        for host in list(self.hosts.values()):
            if host.released:
                continue
            try:
                status = await self.provider_for(host).status(host.instance)
            except ProviderError as exc:
                log.warning("status for %s failed: %s", host.host_id, exc)
                continue
            if await self._spot_moved(host, status):
                continue
            if await self._past_its_timerless_hours(host):
                continue

            if status.state == InstanceState.GONE:
                self.events.record(
                    "host_gone",
                    f"{host.host_id} no longer exists at the provider",
                    host_id=host.host_id,
                    lease_id=host.lease_id,
                )
                gone_at = time.time()
                estimated = host.estimate(gone_at)
                host.released = True
                self.hosts.pop(host.host_id, None)
                self._taken_from_its_job(host)
                self._end_prepare_lease(host, "no longer exists at the provider")
                self._after_release(host, estimated, gone_at)
                continue

            if host.must_end is not None:
                continue  # on its way out: neither bid for nor looked at again (D392)
            if await self._found_elsewhere(host, status):
                continue

            if status.startup_material is False and host.state != "ready":
                # Created with a start-up script — every host is (D140) — and reported back without
                # one (seen live): no key for the pool, nor a dead-man timer where it would have had
                # one, so it can never join and nothing on it would stop it billing. There is no way
                # in to repair it. End it now (D65).
                self.avoid(host.offer.machine_id, "came up without its start-up material")
                self.events.record(
                    "host_without_startup",
                    f"{host.host_id} came up without the start-up material it was created with: "
                    "no way in for the pool, nor its dead-man timer; ending it",
                    numbers={"machine": host.offer.machine_id},
                    host_id=host.host_id,
                    lease_id=host.lease_id,
                )
                await self.destroy(host, "came up without its start-up material")
                continue

            if await self._image_refused(host, status):
                continue
            if await self._image_pull_stuck(host, status):
                continue

            if status.state != InstanceState.STOPPED:
                if status.state == InstanceState.RUNNING:
                    host.rebid_at = None  # the start the last re-bid asked for has landed
                continue
            if host.state == "parked":
                # Stopped because the pool parked it. Read as an eviction, it would be re-bid
                # and restarted the moment it was parked (D64).
                continue
            if host.rebid_at is not None and time.time() - host.rebid_at < self.REBID_GRACE_S:
                # Stopped because the provider has not yet restarted it after the pool's own
                # re-bid — one pass is not long enough. Found live: sixteen seconds after a
                # re-bid the instance still read "stopped", the pool judged a second eviction,
                # took the machine's floor — now its own bid, as the top bidder — added the
                # premium, and paid ten cents an hour more to outbid itself (D106).
                continue
            # One rented on demand is never outbid: what stopped it may be the job itself.
            self._taken_from_its_job(host, no_fault=host.interruptible)
            if host.state == "ready":
                # It serves nothing now, whatever becomes of the re-bid or the release below: left
                # ready, requests and jobs would be sent to it for as long as either fails (D394).
                host.mark_scheduling()

            # What the provider said, kept with whatever the pool does next: the only account of
            # why a machine was lost, once it is destroyed.
            words = provider_words(status)
            said = {"provider_said": words} if words else {}
            if words:
                log.warning("%s read as stopped; the provider says: %s", host.host_id, words)

            if not host.interruptible:
                # Nobody outbid this one — it is not that kind of rental. Something else
                # stopped it, so there is nothing to re-bid: give it up and say so (D52).
                self.events.record(
                    "host_stopped",
                    f"{host.host_id} stopped, and it was rented on demand so it was not outbid; releasing it"
                    + (f" (the provider says: {words})" if words else ""),
                    numbers=said,
                    host_id=host.host_id,
                    lease_id=host.lease_id,
                )
                await self.destroy(host, "an on-demand host stopped without being asked to")
                continue

            # Stopped, and the pool never asked for that: an eviction (spec §1.2).
            lease = self.leases.get(host.lease_id)
            if lease is None or not lease.is_open:
                await self.destroy(host, "evicted with no open lease")
                continue

            if host.rebid_at is not None:
                # The pool re-bid, the grace has run out, and the machine is still not ours: the
                # bid did not win it back. Let it go rather than bid again and again (D109).
                self.events.record(
                    "rebid_lost",
                    f"{host.host_id}: the re-bid at ${host.bid_hourly:.3f}/h did not win "
                    f"{host.offer.machine_id} back within {self.REBID_GRACE_S:.0f}s; releasing it",
                    numbers={"bid": host.bid_hourly, "machine": host.offer.machine_id, **said},
                    host_id=host.host_id,
                    lease_id=host.lease_id,
                )
                self.replace_later(host)
                await self.destroy(host, "outbid, and the re-bid did not win it back")
                continue

            held_to = self.policy_of_host(host)
            elsewhere = country_refusal(host.offer.country, held_to)
            if elsewhere is not None:
                # Its search no longer allows where it is (D392): not won back, and replaced elsewhere.
                self.events.record("country_refused", f"{host.host_id} was outbid and is not bid for again: "
                                   f"{elsewhere}; releasing it", numbers={"country": host.offer.country, **said},
                                   host_id=host.host_id, lease_id=lease.lease_id)
                self.replace_later(host)
                await self.end_now(host, elsewhere)
                continue

            offers = await self._offers(fresh=True, held_to=held_to)
            same_machine = next((o for o in offers if self._at(o) == self._at(host.offer) and o.bidding), None)
            slowed = self.put_aside_for_its_card(host)
            if not host.offer.bidding or slowed is not None:
                # Won back, it would be the same slowed card (D396); and a spot host taken back is
                # replaced: there is no bid to win it with.
                same_machine = None
            elif same_machine is None and host.interruptible:
                # Outbid means someone else holds it now, so the search does not list it: ask
                # for this machine's own price (D109).
                same_machine = await self._machine_price(host)
            alternatives = [o for o in offers if self._at(o) != self._at(host.offer)]
            best_alternative = alternatives[0] if alternatives else None

            decision = decide_eviction(
                HostView(
                    host_id=host.host_id,
                    priority=20,
                    busy_workers=0,
                    total_workers=host.workers,
                    idle_seconds=0,
                    bid_hourly=host.bid_hourly,
                    machine_id=host.offer.machine_id,
                    hours_held=host.hours_held,
                ),
                same_machine,
                best_alternative,
                self._lease_view(lease),
                self.rented.bidding,
                held_to,
                not_wanted=slowed,
            )
            # Say what happens next, not the strategy's label for it. Found live: "was outbid:
            # replace … replacing on 43532" on a prepared host, whose lease closed with it a
            # second later and rented nothing.
            capped = (
                self._cap_bid(decision.bid, lease, same_machine, held_to)
                if decision.action == "rebid" and decision.bid is not None and same_machine is not None
                else None
            )
            over_cap = self._refuse_rebid(host, capped, lease) if capped is not None else None
            if over_cap is None and capped is not None:
                # Winning it back starts its bid billing again: new spending, refused where the
                # account would not cover an hour of it (D188). It is not running: outbid, it stopped.
                over_cap = self.balance_refusal(self.resolve(host.connection_name) or host.connection_name,
                                                capped, without=host)
            if over_cap is not None:
                capped = None
            if capped is not None:
                outcome = f"re-bidding ${capped:.3f}/h to win it back"
            elif decision.action == "rebid":
                outcome = f"released; the re-bid would cross a ceiling{f' ({over_cap})' if over_cap else ''}"
            elif host.prepared and not any(
                h.lease_id == host.lease_id and h is not host and not h.released for h in self.hosts.values()
            ):
                outcome = ("released; it was a prepared host, so its lease closes with it and nothing "
                           "is rented in its place")
            else:
                # The lease stays open, as standing demand; whether it rents again is the
                # ordinary acquire path's to decide, not this one's (spec §6.2).
                outcome = "released; its lease rents a replacement if it still needs the capacity"
                if decision.action != "rebid":
                    self.replace_later(host)
            self.events.record(
                "eviction",
                f"{host.host_id} was outbid: {outcome}" + (f"; not won back: {slowed}" if slowed else ""),
                numbers={"action": decision.action, "reasons": decision.reasons, "bid": decision.bid, **said},
                host_id=host.host_id,
                lease_id=lease.lease_id,
            )

            if decision.action == "rebid":
                if capped is None:
                    self.replace_later(host)
                    await self.destroy(host, "re-bid would cross a ceiling")
                    continue
                try:
                    provider = self.provider_for(host)
                    await provider.set_bid(host.instance, capped)
                    # Billed at the new bid from here, whether or not the start below goes through.
                    host.bid_hourly = capped
                    await provider.start(host.instance)
                    host.mark_scheduling()
                    host.rebid_at = time.time()
                except ProviderError as exc:
                    log.warning("re-bid for %s failed: %s", host.host_id, exc)
            else:
                await self.destroy(host, f"evicted; {decision.action}")

    async def _machine_price(self, host: "RentedHost") -> Optional[Offer]:
        """The current bid listing for the machine this host was rented on, asked of the machine
        itself — or None where the provider cannot say, which releases rather than guesses."""
        if not host.offer.bidding:
            return None  # a spot price is not won back with a bid
        try:
            finder = getattr(self.provider_for(host), "offer_for_machine", None)
        except ProviderError:
            return None
        if finder is None:
            return None
        try:
            offer = await self._counted(finder(host.offer.machine_id, host.offer.gpus), host.connection_name)
        except ProviderError as exc:
            log.warning("the price of %s could not be read: %s", host.offer.machine_id, exc)
            return None
        if offer is None:
            return None
        return dataclasses.replace(offer.priced_for(host.disk_gb or self.policy_of_host(host).min_disk_gb),
                                   connection=host.connection_name)

    async def _found_elsewhere(self, host: RentedHost, status: Any) -> bool:
        """What the provider now says of where a machine is (D392). First said, it is kept with the
        machine; said to be another country than its offer's, which its search does not allow, the
        machine is destroyed. An edit of the policy alone ends no machine the pool holds. True when
        it was destroyed."""
        country = status.country
        if country is None or country == host.offer.country:
            return False
        was = host.offer.country
        host.offer = dataclasses.replace(host.offer, country=country)
        elsewhere = country_refusal(country, self.policy_of_host(host)) if was is not None else None
        if elsewhere is None:
            return False
        self._avoid_misplaced(host.offer.machine_id)
        self.events.record(
            "country_refused",
            f"{host.host_id} was rented in {was}, and its provider now says it is elsewhere — {elsewhere}; destroying it",
            numbers={"machine": host.offer.machine_id, "offered_in": was, "country": country},
            host_id=host.host_id, lease_id=host.lease_id,
        )
        self.replace_later(host)
        await self.end_now(host, elsewhere)
        return True

    # --- acquire what is missing ---

    async def acquire(
        self,
        open_leases: list[Lease],
        ready_workers_higher_tiers: int,
        pressure: bool = False,
        load: Optional[Load] = None,
        workload: Optional[str] = None,
        group: Optional[tuple[str, ...]] = None,
    ) -> None:
        unit = self.unit(workload, group)
        lease = self.lease_of(open_leases, workload)
        if workload is not None:
            # A workload always sizes from load, above a floor of the hosts it starts with: its
            # lease reserved them for the run (D115). Nothing measured is no load, not no floor.
            # Each group of its hosts on its own (D118).
            chosen = self.group_spec(workload, unit.group)
            if lease is None or chosen is None:
                return
            if self.steady_targets.get(workload) in ("local", "fixed"):
                return  # steady switched to the operator's machines: nothing is rented (S19 5b)
            self.widen_while_short(workload, chosen)
            await self._acquire_dynamically(
                lease, 0, load or Load(busy_workers=0, ready_workers=0, waiting=0), unit=unit,
                floor=chosen.hosts_at_start, per_host=chosen.workers_per_host,
                ceiling=self.group_ceiling(lease, workload, unit.group),
                burst=self.rented_burst_of(workload),
            )
            return
        # A model of the set no ready machine serves, asked for: a machine for it, whatever the
        # lease's own demand says (D315) — before it, and under every allocation. One machine for
        # each such model, each re-checked on its own; the lease's own demand is weighed again on
        # the next pass, with what this rented counted.
        if await self.rent_for_unserved(lease):
            return
        if self.rented.allocation == "dynamic" and lease is not None:
            await self._acquire_dynamically(lease, ready_workers_higher_tiers, load, unit=unit)
            return
        if unit.idle_gate:
            # A host was given up because nothing was using it. The lease says what may be
            # spent, not that it must be: capacity comes back when load asks for it (D64).
            if not pressure:
                unit.overflow_since = None
                return
            unit.idle_gate = False
            if lease is not None and self._refuse_for_caps_quietly(lease) is None:
                back = await self.restart_idle_parked(lease, workload)
                if back is not None:
                    return
        rented_workers = self.workers_counted(h for h in self.hosts_of(workload) if h.state == "ready")
        wanted = lease.workers if lease else 0
        overflow = max(0, wanted - ready_workers_higher_tiers - rented_workers)

        now = time.time()
        if overflow > 0 and unit.overflow_since is None:
            unit.overflow_since = now
        elif overflow <= 0:
            unit.overflow_since = None

        # One machine a pass — or, held per profile (D213), up to one of each profile: each is
        # decided afresh, with the machines already on their way counted, and re-checked on its own.
        for _ in range(len(self.rented.profiles_rented()) if self.one_at_a_time_per_profile else 1):
            demand = self.shared_demand(lease, ready_workers_higher_tiers,
                                        (now - unit.overflow_since) if unit.overflow_since else 0.0)
            decision = decide_rent(
                demand,
                self._lease_view(lease) if lease else None,
                self.rented.scale,
                self.rented.workers,
            )
            if not decision.rent:
                return

            # Every cap is re-checked here, after the strategy has had its say.
            refusal = self._refuse_for_caps(demand, lease)
            if refusal is not None:
                self.events.record(
                    "rent_refused", refusal, numbers={"reasons": decision.reasons},
                    lease_id=lease.lease_id if lease else None,
                )
                return

            assert lease is not None
            if await self.rent_one(lease, decision.reasons) is None:
                return

    def shared_demand(self, lease: Optional[Lease], ready_workers_higher_tiers: int,
                      overflow_age_s: float) -> Demand:
        """What the shared lease asks of the pool, as its renting pass weighs it — and as the plan
        shows it. Held per profile (D213), the hosts on their way that count against one more are
        those of the profile the next machine would be bought as, and every host on its way counts
        towards the lease's workers: they come at once, but never beyond what it calls for."""
        mine = self.hosts_of(None)
        coming = [h for h in mine if h.state in ("scheduling", "preparing")]
        profile, pending, on_their_way = None, len(coming), 0
        if self.one_at_a_time_per_profile:
            profile = self.profile_for_new_host(lease.lease_id if lease else None)
            pending = sum(1 for h in coming if h.profile == profile)
            on_their_way = sum(h.workers for h in coming)
        return Demand(
            wanted_workers=lease.workers if lease else 0,
            ready_workers_higher_tiers=ready_workers_higher_tiers,
            rented_workers=self.workers_counted(h for h in mine if h.state == "ready"),
            overflow_age_s=overflow_age_s,
            hosts_pending=pending,
            rented_hosts=len([h for h in self.hosts.values() if not h.released]),
            pending_profile=profile,
            workers_on_their_way=on_their_way,
        )

    # --- a model of the set no ready machine serves, asked for (D315) ---

    def unserved_asked(self) -> list[str]:
        """The models asked for that no ready machine of the shared workload serves now, most asked
        first, ties to the operator's order. A request refused a moment before its machine became
        ready asks for nothing more: the machine is there."""
        ready = {model for host in self.hosts_of(None) if host.state == "ready"
                 for model in self.models_served(host)}
        order = {name: i for i, name in enumerate(self.config.pool.model_set)}
        asked = [model for model, (requests, jobs) in self.asked_unserved.items()
                 if (requests or jobs) and model not in ready]
        return sorted(asked, key=lambda m: (-sum(self.asked_unserved[m]), order.get(m, len(order)), m))

    def profile_for_model(self, model: str, lease_id: Optional[str] = None) -> Optional[str]:
        """The profile a machine for this model is bought as (D315): of the rented profiles holding
        it, in the operator's order, the first a machine can be rented as — not one whose builds
        cannot be sized (D301), have no platform to search for (D303), or whose renting stopped
        (D313) — else the first, which then says why it rents nothing. None where the pool rents
        without profiles."""
        profiles = self.rented.profiles_rented()
        holding = [name for name in profiles if model in profiles[name]]
        if not holding:
            return None
        return next((name for name in holding if not self._profile_rents_nothing(name, profiles[name])
                     and not self._profile_stopped(name, lease_id)), holding[0])

    def machine_for_model(self, model: str, lease_id: Optional[str] = None) -> tuple[Optional[str], tuple[str, ...]]:
        """What a machine bought for this model holds (D315): its profile's models; one model where
        the engine serves one a host (D94); otherwise the rented set, as every rented host holds."""
        profile = self.profile_for_model(model, lease_id)
        if profile is not None:
            return profile, tuple(self.rented.model_profiles[profile])
        if self.one_model_per_host:
            return None, (model,)
        return None, tuple(self.rented_models)

    def decision_for_model(self, lease: Optional[Lease], model: str) -> Any:
        """The strategy's word on renting for this model now, with what it was weighed on: the
        machines of the shared workload on their way that hold it, and the workers it rents."""
        live = self.hosts_of(None)
        # One that serves without it, and is being given the token it needs for it, will have it in a moment.
        # Not one short of it that is preparing for a moment, its agent not heard: it comes back without it.
        on_its_way = sum(1 for h in live if (h.state in ("scheduling", "preparing") and model in self.models_of(h)
                                             or h.state == "ready" and model in self.models_aside(h))
                         and not (model in self.models_aside(h) and self.short_of_a_model(h)))
        rented_workers = self.workers_counted(h for h in live if h.state in ("ready", "scheduling", "preparing"))
        requests, jobs = self.asked_unserved.get(model, (0, 0))
        return decide_rent_for_model(
            model, requests, jobs, self._lease_view(lease) if lease else None, self.rented.scale,
            on_its_way=on_its_way, rented_workers=rented_workers, lease_workers=lease.workers if lease else 0,
        )

    def _say_for_model(self, model: str, why: str, asked: str, lease: Optional[Lease]) -> None:
        """Why nothing is rented for this model, written down when it changes, per model (D82's
        rule): the pass asks every few seconds, and what asks changes with every request. A
        reason whose figures alone moved — the lease's hours left, the offers seen — has not
        changed: compared without them, or the lease's last hour would say it every 36 s."""
        said = re.sub(r"\d+(?:\.\d+)?", "#", why)
        if self._said_for_model.get(model) == said:
            return
        self._said_for_model[model] = said
        self.events.record("rent_refused", f"{asked}; nothing rented: {why}", numbers={"for_model": model},
                           lease_id=lease.lease_id if lease else None)

    async def rent_for_unserved(self, lease: Optional[Lease]) -> bool:
        """Rent, under the shared lease, a machine for each model of the set no ready machine
        serves that requests or clip jobs ask for (D315). A machine of it that is parked comes back
        first — it holds the model, so nothing is downloaded. The strategy decides; every cap is then
        re-checked, and the rental itself holds every ceiling of the offer search. True when a
        machine was rented or restarted."""
        acted = False
        asked = self.unserved_asked()
        for model in list(self._said_for_model):
            if model not in asked:
                del self._said_for_model[model]  # no longer asked for: a new ask is said afresh
        for model in asked:
            decision = self.decision_for_model(lease, model)
            said = decision.reasons[-1]  # what asked for it
            if not decision.rent:
                # Without a lease the app was told so (`no_lease`), and a machine on its way is
                # what was asked for: neither is news for the decision log.
                if lease is not None and "on its way" not in decision.reasons[0]:
                    self._say_for_model(model, decision.reasons[0], said, lease)
                continue
            assert lease is not None
            back = await self.restart_parked(lease, None, None, holding=model)
            if back is not None:
                acted = True
                continue
            # Every cap, re-checked after the strategy has had its say.
            demand = Demand(wanted_workers=lease.workers, ready_workers_higher_tiers=0,
                            rented_workers=self.workers_counted(h for h in self.hosts_of(None) if h.state == "ready"),
                            rented_hosts=len([h for h in self.hosts.values() if not h.released]))
            refusal = self._refuse_for_caps(demand, lease)
            if refusal is not None:
                self._say_for_model(model, refusal, said, lease)
                continue
            host = await self.rent_one(lease, list(decision.reasons), for_model=model)
            if host is None:
                # The rental says its own refusal where it is news (no offer, a balance, D301, D303);
                # this says which model went without, once.
                self._say_for_model(model, self.last_refusal or "no machine was rented", said, lease)
                continue
            self._said_for_model.pop(model, None)
            acted = True
        return acted

    async def _acquire_dynamically(
        self, lease: Lease, ready_workers_higher_tiers: int, load: Optional[Load],
        unit: Optional[Unit] = None, floor: Optional[int] = None, per_host: Optional[int] = None,
        ceiling: Optional[int] = None, burst: Any = None,
    ) -> None:
        """Hosts added from measured load, in rounds that grow while it lasts (D66).

        The lease is still the only spending authority, and still the ceiling: its `workers` is
        the most this pool may reach, its dollars and hours the most it may spend. What it is
        no longer is the *demand* — that is what the traffic asks for.

        A workload's rented burst (D165) adds hosts beyond its base: only once every base host
        is serving, the load has stayed above them for the burst's `after_min`, and within its
        `max_hosts` and budget. Burst hosts are not the base: they never count towards the hosts
        it keeps, and a base host lost is rented again at once, beside them.
        """
        now = time.time()
        if load is None:
            return
        unit = unit or self.unit(None)
        live = [h for h in self.hosts_of(unit.workload, unit.group) if h.state != "draining"]
        ready = [h for h in live if h.state == "ready"]
        pending = [h for h in live if h.state in ("scheduling", "preparing")]
        rented_workers = self.workers_counted(ready)
        # A workload's base is its hosts of the kind steady rents in force: a rule's switch (S19 5b)
        # rents a new base of the new kind while the old keeps serving, and gives the old up once
        # the new is ready (hand_over_steady).
        base = [h for h in live if not h.burst and (unit.workload is None or self._of_kind_in_force(h))
                and not self.short_of_a_model(h)]
        in_burst = [h for h in live if h.burst]

        base_ceiling = lease.workers if ceiling is None else ceiling
        # Bursting only from a base that is all there and serving: before then, more load is the
        # base's to meet, and a burst host would be bought in place of the base it waits for.
        bursting = burst is not None and all(h.state == "ready" for h in base) and \
            sum(h.workers for h in base) >= base_ceiling
        room = burst.max_hosts * max(1, per_host or self.rented.workers) if bursting else 0
        wanted = min(base_ceiling + room, load.wanted(self.rented.dynamic.target_utilisation))
        least = self.rented.dynamic.min_hosts if floor is None else floor
        below_floor = len(base) < least
        overflow = max(0, wanted - ready_workers_higher_tiers - rented_workers)

        if bursting and overflow > 0:
            unit.burst_since = unit.burst_since or now
        else:
            unit.burst_since = None
        if overflow > 0 and unit.overflow_since is None:
            unit.overflow_since = now
        elif overflow <= 0 and not below_floor:
            unit.overflow_since = None
            if unit.ramp_round:
                # The load that started this ramp is gone: the next one starts from one again.
                self.events.record(
                    "ramp_reset",
                    "the load has cleared; the ramp starts from one host again",
                    numbers={"was": unit.ramp_round, "workload": unit.workload},
                    lease_id=lease.lease_id,
                )
                unit.ramp_round = 0
            return

        held = (now - unit.overflow_since) if unit.overflow_since else 0.0
        if not below_floor and bursting:
            # A burst is measured from the moment the whole base served and still fell short, and
            # waits the app's own minutes rather than the pool's window (D165).
            if now - (unit.burst_since or now) < burst.after_min * 60:
                return
            if len(in_burst) >= burst.max_hosts:
                return
            if unit.burst_bound is not None:
                if unit.burst_bound == self._burst_situation(lease, unit):
                    return  # its budget carried no further host, and nothing has changed since
                unit.burst_bound = None
        elif not below_floor and held < self.rented.dynamic.window_s:
            return  # a burst shorter than the window is not worth a model download

        if not live and unit.ramp_round:
            # Every host the ramp bought is gone — evicted, or given up. There is no new
            # capacity to wait and see about, so the back-off has nothing to measure: the ramp
            # starts again from one, at once. Seen live: a host was outbid three minutes after
            # it was rented, and the pool then sat out its whole back-off while every request
            # was refused.
            unit.ramp_round = 0
            unit.ramp_landed_at = 0.0
        elif pending:
            unit.ramp_landed_at = 0.0  # the round has not landed while a host is still coming
        elif unit.ramp_round and not unit.ramp_landed_at:
            unit.ramp_landed_at = now

        # A paused host is capacity the pool already has: waking one adds nothing to the host
        # count, costs no download, and is the right answer before renting anything. It has to
        # be tried *before* the caps are consulted, or a pool sitting at its host limit with
        # every host paused refuses the load it could serve at once (found by the simulation).
        woken = await self.restart_idle_parked(lease, unit.workload, unit.group)
        if woken is not None:
            return

        if unit.budget_bound is not None:
            if (unit.budget_bound == self._budget_situation(lease, unit.workload)
                    and (live or now - unit.budget_bound_at < self.BUDGET_LOOK_AGAIN_S)):
                return  # its budget carried no offer, and nothing has changed since (D126)
            unit.budget_bound = None

        if below_floor and unit.workload is not None:
            # A workload below the hosts it starts with: exactly the gap, each host re-checked on
            # its own, whatever the ramp would say — the ramp is for load above the floor (D115).
            await self._rent_round(
                lease, unit, least - len(base), [f"workload {unit.workload}: {len(base)} of the "
                                                   f"{least} host(s) it runs on at least"],
                wanted=wanted, rented_workers=rented_workers,
                ready_workers_higher_tiers=ready_workers_higher_tiers, held=held, load=load, ramp=False,
            )
            return

        ramp = decide_ramp(
            round_size=unit.ramp_round,
            load_present=load.present or below_floor,
            previous_round_landed=not pending,
            since_last_round_s=(now - unit.ramp_landed_at) if unit.ramp_landed_at else 0.0,
            hosts_pending=len(pending),
            cfg=self.rented.dynamic,
        )
        if ramp.hosts <= 0:
            return

        # Never more than the gap itself asks for: a ramp is a rate, not a target.
        by_overflow = max(1, math.ceil(overflow / max(1, per_host or self.rented.workers)))
        asked = max(1, min(ramp.hosts, by_overflow)) if not below_floor else ramp.hosts
        if bursting:
            asked = min(asked, burst.max_hosts - len(in_burst))
            reasons = [f"rented burst: the load has stayed above the base for "
                       f"{(now - (unit.burst_since or now)) / 60:.0f} min; {ramp.reasons[0]}"]
        else:
            reasons = [f"dynamic allocation: {ramp.reasons[0]}"]
        await self._rent_round(
            lease, unit, asked, reasons,
            wanted=wanted, rented_workers=rented_workers,
            ready_workers_higher_tiers=ready_workers_higher_tiers, held=held, load=load, ramp=True,
            burst=bursting,
        )

    def _burst_situation(self, lease: Lease, unit: Unit) -> tuple:
        """What a rented burst's room depends on: the day and month it is counted in, the burst
        hosts it holds, its policy and its lease's cap. Any change, and it is looked at again."""
        from ..router.budgets import day_and_month

        hosts = tuple(sorted(h.host_id for h in self.hosts_of(unit.workload, unit.group) if h.burst and not h.released))
        spec = self.workloads.get(unit.workload) if unit.workload is not None else None
        rented = (spec.policy or {}).get("rented") if spec is not None else None
        return (day_and_month(), hosts, json.dumps(rented, sort_keys=True), lease.max_spend, lease.max_hours)

    async def _rent_round(
        self, lease: Lease, unit: Unit, asked: int, reasons: list[str], *, wanted: int, rented_workers: int,
        ready_workers_higher_tiers: int, held: float, load: Load, ramp: bool, burst: bool = False,
    ) -> None:
        rented_now = 0
        for _ in range(asked):
            demand = Demand(
                wanted_workers=wanted,
                ready_workers_higher_tiers=ready_workers_higher_tiers,
                rented_workers=rented_workers,
                overflow_age_s=held,
                hosts_pending=0,  # the ramp decides how many at once, not the one-at-a-time rule
                rented_hosts=len([h for h in self.hosts.values() if not h.released]),
            )
            # Every host in a round is re-checked on its own: a round is a number of attempts,
            # never a bulk purchase (D66).
            refusal = self._refuse_for_caps(demand, lease, group=unit.group)
            if refusal is not None:
                if unit.workload is not None:
                    self.why_none[(unit.workload, unit.group)] = (
                        video_jobs.NONE_WITHIN_BUDGET if self.budget_left(lease) <= 0 else video_jobs.NONE_POOL_LIMIT)
                self.events.record(
                    "rent_refused", refusal,
                    numbers={"round": asked, "rented_so_far": rented_now, "workload": unit.workload},
                    lease_id=lease.lease_id,
                )
                break
            host = await self.rent_one(lease, list(reasons), workload=unit.workload, group=unit.group, burst=burst,
                                       kind=self.burst_kind_of(unit.workload) if burst else None)
            if host is None:
                if self.last_budget_bound and burst:
                    # Its burst's budget, or its lease, carries no further burst host: its base is
                    # untouched, and the burst is looked at again when either changes (D165, D126).
                    unit.burst_bound = self._burst_situation(lease, unit)
                    self.events.record(
                        "workload_burst_bound",
                        f"workload {unit.workload}: no further burst host fits its budget ({self.last_refusal}); "
                        "looked at again tomorrow, when one leaves, or when its policy or lease changes",
                        numbers={"workload": unit.workload, "last_refusal": self.last_refusal},
                        lease_id=lease.lease_id,
                    )
                elif self.last_budget_bound and unit.workload is not None:
                    # Searching again finds the same offers beyond the same budget, and every
                    # search spends the provider's daily quota: seen live, ten a minute for a
                    # host no offer could be afforded for (D126).
                    unit.budget_bound = self._budget_situation(lease, unit.workload)
                    unit.budget_bound_at = time.time()
                    live = len([h for h in self.hosts_of(unit.workload, unit.group) if h.state != "draining"])
                    if unit.budget_bound_said != unit.budget_bound:
                        unit.budget_bound_said = unit.budget_bound
                        self.events.record(
                            "workload_budget_bound",
                            f"workload {unit.workload}: its budget carries no further host; "
                            + (f"it runs on the {live} it has, and looks again when a host leaves or its lease is extended"
                               if live else f"it has none, and looks again every {self.BUDGET_LOOK_AGAIN_S / 60:g} minutes, "
                                            "or when its lease is extended"),
                            numbers={"workload": unit.workload, "hosts": live, "last_refusal": self.last_refusal},
                            lease_id=lease.lease_id,
                        )
                break  # a round that loses its bids does not grow the next one
            rented_now += 1
            unit.budget_bound_said = None

        if rented_now:
            # Said once a round, and only when a round actually bought something: a pass that
            # decides to rent and is then refused by a cap has already said so.
            self.events.record(
                "ramp_round",
                f"{reasons[0].removeprefix('dynamic allocation: ')}; rented {rented_now} of {asked}"
                + (" beyond the base" if burst else ""),
                numbers={
                    "round": asked,
                    "rented": rented_now,
                    "wanted_workers": wanted,
                    "ready_workers": rented_workers + ready_workers_higher_tiers,
                    "waiting": load.waiting,
                    "busy": load.busy_workers,
                    "workload": unit.workload,
                    "burst": burst,
                },
                lease_id=lease.lease_id,
            )
            if ramp:
                unit.ramp_round = asked
            unit.ramp_landed_at = 0.0

    def claim_records(self) -> None:
        """Fix what a record from before connections belongs to, and carry the search use counted
        before into this connection's counter (D129, D121). Called under the pool lock: a second
        supervisor started on the same database, which then exits on the lock, must not decide it."""
        db = self.leases.db
        self.legacy_connection = legacy_connection(db, self.connection)
        for row in db.query("SELECT key, value FROM pool_meta WHERE key LIKE 'connection_type:%'"):
            name, was = str(row["key"]).split(":", 1)[1], str(row["value"])
            now = self.rented.providers[name].type if name in self.rented.providers else None
            if now is not None and now != was:
                # Its records — hosts, volumes, spend — are that provider's: read as another's, the
                # pool would act on them at the wrong provider.
                raise ConnectionNameReused(
                    f"provider connection {name!r} was {was!r} and is now configured as {now!r}: give the new "
                    f"provider another name — {name!r} names {was!r}'s records (D133)")
            self.connection_types.setdefault(name, was)
        if self.legacy_connection not in self.connection_types:
            # The first pool with connections had only this one; its records are its provider's.
            self.connection_types[self.legacy_connection] = self.rented.providers[self.connection].type
        for name, conn in self.rented.providers.items():
            db.execute("INSERT OR REPLACE INTO pool_meta (key, value) VALUES (?, ?)", (f"connection_type:{name}", conn.type))
        db.execute("INSERT OR IGNORE INTO pool_meta (key, value) VALUES (?, ?)",
                   (f"connection_type:{self.legacy_connection}", self.connection_types[self.legacy_connection]))
        db.execute(
            "INSERT OR IGNORE INTO provider_search_usage (connection, day, rows, quota, exhausted_at, resets_at, "
            "updated_at) SELECT ?, day, rows, quota, exhausted_at, resets_at, updated_at FROM search_usage",
            (self.legacy_connection,))
        # A reported charge from before connections is the legacy connection's, now settled (D318).
        self.remember_reported_charges()

    def add_connection(self, name: str, type_name: str, provider: Provider) -> None:
        """A connection added or rebuilt while the supervisor runs (D135): searched from the next
        pass. A name once another provider's is refused, as at a start (D133)."""
        was = self.connection_types.get(name)
        if was is not None and was != type_name:
            raise ConnectionNameReused(
                f"provider connection {name!r} names {was!r}'s records; give {type_name!r} another name (D133)")
        self.providers[name] = provider
        self.searching.setdefault(name, SearchState())
        self.connection_types[name] = type_name
        self.leases.db.execute("INSERT OR REPLACE INTO pool_meta (key, value) VALUES (?, ?)",
                               (f"connection_type:{name}", type_name))

    def rename_connection(self, was: str, name: str) -> None:
        """A connection renamed while the supervisor runs (D174): its plug-in, its search's
        back-off and today's search use carry on under the new name. Records under the old name
        stay that provider's (D133) and resolve to this one; the old name stays its provider's."""
        type_name = self.connection_types[was]
        was_named = self.connection_types.get(name)
        if was_named is not None and was_named != type_name:
            raise ConnectionNameReused(
                f"provider connection {name!r} names {was_named!r}'s records; give {type_name!r} another name (D133)")
        self.providers[name] = self.providers.pop(was)
        self.searching[name] = self.searching.pop(was, None) or SearchState()
        # The margin it earned is its provider's, under whichever name (D318).
        if was in self.charges_reported_at:
            self.charges_reported_at[name] = max(self.charges_reported_at.pop(was), self.charges_reported_at.get(name, 0.0))
        for said in (self._said_charges, self._said_late_charges):
            if was in said:
                said[name] = said.pop(was)
        self.connection_types[name] = type_name
        db = self.leases.db
        db.execute("INSERT OR REPLACE INTO pool_meta (key, value) VALUES (?, ?)", (f"connection_type:{name}", type_name))
        db.execute("UPDATE OR IGNORE provider_search_usage SET connection = ? WHERE connection = ?", (name, was))
        if self.connection == was:
            self.connection = name
            self.events._connection = name

    def held_at(self, name: str) -> list[tuple[str, str]]:
        """What the pool holds at a connection, as (record, provider's instance or volume id):
        live hosts, kept volumes and hosts held back at a restart. While any is held, the
        connection's provider is kept and its credential cannot be taken away."""
        # By provider, never by the file: one connection per provider (D133), so whatever name a
        # record carries — an old name, a rename's — it is held at that provider's connection,
        # and the answer does not change with a file the supervisor has only half applied.
        kind = self.connection_types.get(name)
        if kind is None:
            return []

        def here(named: Optional[str]) -> bool:
            return self.connection_types.get(named or self.legacy_connection) == kind

        held = [(h.host_id, h.instance.instance_id) for h in self.hosts.values()
                if not h.released and here(h.connection_name)]
        held += [(f"volume:{v.volume_id}", v.volume_id) for v in self.workload_store.volumes() if here(v.connection)]
        for pending_name, rows in self.pending_adoption.items():
            if here(pending_name):
                held += [(row.host_id, str((row.provider_ref or {}).get("instance_id") or "")) for row in rows]
        return held

    def widen_while_short(self, workload: str, chosen: Any) -> None:
        """A group of several models with fewer ready hosts than it planned runs more of each card
        (D128): its planned shares spread the models' targets over every planned host, so two of
        three hosts would serve two thirds of the target with a sixth of each card unused. Back
        to the plan when its hosts are. Never past what the engines were launched for."""
        if len(chosen.models) < 2:
            return
        spec = self.workloads.get(workload)
        live = [h for h in self.hosts_of(workload, chosen.key) if h.state != "draining"]
        ready = [h for h in live if h.state == "ready" and not self.short_of_a_model(h)]
        shares = dict(chosen.caps)
        if spec is not None and ready and len(ready) < chosen.hosts_at_start:
            per_model = {m: min(self.per_model_on(h.offer, spec, chosen.models, chosen.builds)[m] for h in ready)
                         for m in chosen.models}
            most = min(h.launch_workers or h.workers for h in ready)
            wider = workload_math.split_short({m: spec.target(m).parallel for m in chosen.models},
                                              per_model, len(ready), most)
            if wider is not None and sum(wider.values()) > sum(shares.values()):
                shares = wider
        if shares != chosen.shares:
            self.workload_store.set_caps_now(workload, chosen.key, {} if shares == chosen.caps else shares)
            fresh = self.workload_store.get(workload)
            if fresh is not None:
                self.workloads[workload] = fresh
            said = ", ".join(f"{m} {shares[m]}" for m in chosen.models)
            self.events.record(
                "workload_resplit",
                (f"workload {workload}: {len(ready)} of its {chosen.hosts_at_start} planned host(s) ready; each "
                 f"takes {said} at once until the rest are" if shares != chosen.caps
                 else f"workload {workload}: its planned hosts are ready; each takes {said} at once, as planned"),
                numbers={"workload": workload, "models": list(chosen.models), "shares": shares,
                         "planned": chosen.caps, "ready": len(ready)},
            )
        workers = sum(shares.values())
        for host in live:
            if host.workers != workers and workers <= (host.launch_workers or host.workers):
                host.workers = workers

    def _budget_situation(self, lease: Lease, workload: Optional[str]) -> tuple:
        """What a workload's budget for another host depends on, but for the market: its hosts
        and its lease's dollars and hours (D126)."""
        hosts = tuple(sorted(h.host_id for h in self.hosts_of(workload) if h.state != "draining"))
        return (hosts, lease.max_spend, lease.max_hours)

    def _refuse_for_caps_quietly(self, lease: Lease) -> Optional[str]:
        """The dollar check alone: a parked host is already counted among the pool's hosts.
        Whether anything is left is one answer on every connection (D318)."""
        left = self.budget_left(lease)
        return None if left > 0 else f"the lease has ${left:.4f} left"

    async def restart_idle_parked(self, lease: Lease, workload: Optional[str] = None,
                                  group: Optional[tuple[str, ...]] = None) -> Optional[RentedHost]:
        """Load came back while a host was paused: it returns at once, with no download and no
        wait for the scale-up window, which exists to stop a burst buying a download."""
        if not any(h.state == "parked" and h.idle_since is not None for h in self.hosts_of(workload, group)):
            return None
        return await self.restart_parked(lease, workload, group)

    def reserved_hosts(self, besides: Optional[str] = None, group: Optional[tuple[str, ...]] = None) -> int:
        """Hosts workloads still mean to rent to reach the start they were created with: room
        another demand may not take (workloads.md §8). Counted per group (D118): one group above
        its floor hides nothing of another still below its own. The shared workload yields to
        every workload's; a workload yields to those created before it, and they to none of its —
        the room is taken in the order the workloads were opened, never held back both ways. Within
        one workload the same holds in the order of its groups: a group yields to those listed
        before it, never they to it — two groups yielding to each other would both wait for ever."""
        mine = self.workloads.get(besides) if besides is not None else None
        if mine is not None and group is None:
            group = self.first_group(besides)
        my_index = next((i for i, g in enumerate(mine.groups) if g.key == group), 0) if mine is not None else 0
        total = 0
        for name, spec in self.workloads.items():
            if spec.state not in ("preparing", "serving"):
                continue
            if mine is not None and name != besides and not spec.created_at < mine.created_at:
                continue
            for index, g in enumerate(spec.groups):
                if name == besides and index >= my_index:
                    continue
                total += max(0, g.hosts_at_start - len(self.hosts_of(name, g.key)))
        return total

    def volume_burn(self) -> float:
        """What the pool's live volumes cost per hour (D116): spend the hosts' prices do not show."""
        return sum(v.hourly for v in self.workload_store.volumes())

    def _refuse_for_caps(self, demand: Demand, lease: Optional[Lease],
                         group: Optional[tuple[str, ...]] = None) -> Optional[str]:
        if lease is None:
            return "no lease is open"
        mine = self.held_back_rows(lease.workload)
        if mine:
            # Its hosts there may still be serving and billing: one rented in their place would
            # bill beside them until the provider answers.
            return (f"{len(mine)} of its hosts are on a provider not yet asked since the restart; "
                    "nothing is rented in their place until it answers")
        live = [h for h in self.hosts.values() if not h.released]
        held = len(self.held_back_rows())
        reserved = self.reserved_hosts(besides=lease.workload, group=group)
        if len(live) + held + reserved >= self.config.limits.max_rented_hosts:
            return (
                f"{len(live) + held} rented hosts already"
                + (f" ({held} on a provider not yet asked)" if held else "")
                + (f", and {reserved} reserved for workloads still starting" if reserved else "")
                + f", at the pool's limit of {self.config.limits.max_rented_hosts}"
            )
        burn = sum(h.bid_hourly for h in live) + self.volume_burn() + self.held_back_burn()
        total = self.config.limits.max_hourly_burn
        if total is not None and burn >= total:
            return f"hourly burn ${burn:.3f} is at the ${total:.2f} cap"
        # Before a search no connection is chosen: whether anything is left is the same answer on
        # every one, and the figure said is the most conservative margin's (D318).
        left = self.budget_left(lease)
        if left <= 0:
            return f"the lease has ${left:.4f} left once the safety margin is taken off"
        return None

    def worst_case_hourly(self) -> float:
        """The most the rented hosts can burn per hour: every host at the all-in maximum — the
        highest any profile states, where that is above the search's (D393) — as many hosts as the
        pool may hold, or the overall cap, if one is set below that (D46)."""
        if not self.rented.set_up:
            return 0.0  # nothing is rented until it is (D172)
        bound = self.config.limits.max_rented_hosts * self.rented.highest_all_in_hourly
        total = self.config.limits.max_hourly_burn
        return bound if total is None else min(bound, total)

    def _refuse_for_workload_budget(self, offer: Offer, bid: float, lease: Lease, workload: Optional[str],
                                    also_hourly: float = 0.0, burst: bool = False,
                                    download: float = 0.0) -> Optional[str]:
        """A workload's host it cannot pay for to the end of its hours (D124): what the
        workload's hosts already burn, with this one at its price, over the hours the lease has
        left, beyond what the budget has left. Seen live: a $5, 1.75-hour workload fell back to a
        $7.17/h on-demand host, which would have spent the budget in forty minutes. A model volume
        this host would make bills too, to the end, and is counted with it (D139); and so is what its
        provider charges for downloading its models (`download`, D394)."""
        hourly = ((bid + offer.storage_hourly) if offer.interruptible else offer.all_in_hourly) + also_hourly
        live = [h for h in self.hosts_of(workload) if h.state != "draining"]
        burning = sum(h.bid_hourly for h in live)
        hours = lease.hours_left()
        # The dollars left, not the margin-reduced figure the cap is enforced on: the margin
        # stops a lease early, it says nothing about whether a host fits the budget.
        left = lease.max_spend - self.lease_spend(lease)[0]
        cost = (burning + hourly) * hours
        rented = self.rented_burst_of(workload)
        if rented is not None:
            # Burst hosts cost no more over the hours than the burst's budget lets them (D165):
            # the base to the end, the burst to its budget.
            in_burst = sum(h.bid_hourly for h in live if h.burst) + (hourly if burst else 0.0)
            cost = (burning + hourly - in_burst) * hours + min(
                in_burst * hours, rented.budget.most_over(time.time(), hours))
        cost += download
        if cost > left:
            return (f"{offer.machine_id} at ${hourly:.3f}/h: with its hosts' ${burning:.3f}/h, "
                    f"${cost:.2f} over the {hours:.2f}h left"
                    + (f", ${download:.2f} of it to download its models" if download else "")
                    + f", more than the ${left:.2f} its budget has left")
        if burst and rented is not None:
            # A burst host is rented only where the burst's budget holds an hour of every burst
            # host with it: one it would give up within minutes is a download paid for nothing.
            in_burst = sum(h.bid_hourly for h in live if h.burst) + hourly
            room = self.burst_left(lease, rented)
            if in_burst > room:
                return (f"{offer.machine_id} at ${hourly:.3f}/h: its burst hosts would burn ${in_burst:.3f}/h, "
                        f"more than the ${max(0.0, room):.2f} its rented burst's budget has left for an hour of them")
        return None

    # --- a workload's rented burst (D165) ---

    def kind_in_force(self, workload: Optional[str]) -> str:
        """The kind of machine a workload's steady rents now: a rule's switch's, else `machines=`."""
        target = self.steady_targets.get(workload) if workload is not None else None
        if target is not None and target.startswith("rented:"):
            return target.split(":", 1)[1]
        spec = self.workloads.get(workload) if workload is not None else None
        return spec.kind if spec is not None else "roi"

    def _of_kind_in_force(self, host: "RentedHost") -> bool:
        kind = self.kind_in_force(host.workload)
        return kind == "roi" or (kind == "interruptible") == bool(host.interruptible)

    async def hand_over_steady(self) -> None:
        """A rule's steady switch, make-before-break (S19 stage 5b): once the operator's machines
        serve it, its rented hosts are given up; between rented kinds, a host not of the kind in
        force is given up as one of that kind is ready in its place — never leaving fewer ready
        than the group planned — and at once where it is not serving yet. Judged for every
        workload, not only those a rule switches now: a switch that ended, or whose rule was
        removed, hands back the same way."""
        for name, target in self.steady_targets.items():
            if target in ("local", "fixed") and self.steady_serving.get(name) == target:
                for host in [h for h in self.hosts_of(name) if h.state != "draining"]:
                    await self.drain(host, f"workload {name}: steady switched to the operator's {target} machines")
        for name, spec in list(self.workloads.items()):
            if name is None or self.steady_targets.get(name) in ("local", "fixed"):
                continue
            hosts = [h for h in self.hosts_of(name) if h.state != "draining"]
            for group in getattr(spec, "groups", ()):
                mine = [h for h in hosts if group.holds(h.models) and not h.burst]
                old = [h for h in mine if not self._of_kind_in_force(h)]
                if not old:
                    continue
                kind = self.kind_in_force(name)
                for host in [h for h in old if h.state in ("scheduling", "preparing")]:
                    await self.drain(host, f"workload {name}: its steady now rents {kind} machines")
                ready_old = sorted((h for h in old if h.state == "ready"), key=lambda h: -h.bid_hourly)
                fresh = [h for h in mine if self._of_kind_in_force(h) and h.state == "ready" and not self.models_aside(h)]
                surplus = len(fresh) + len(ready_old) - group.hosts_at_start
                for host in ready_old[:max(0, min(surplus, len(fresh)))]:
                    await self.drain(host, f"workload {name}: its steady now rents {kind} machines, and one is ready "
                                           "in its place")

    def burst_kind_of(self, workload: Optional[str]) -> Optional[str]:
        """The kind of machine a workload's burst rents, where its serving plan's rented source
        names one (S19, §14.2): `on_demand`, `interruptible`, or `both` for `roi`. None: the kind
        steady rents in force (the workload's `machines=`), as every host of it does."""
        spec = self.workloads.get(workload) if workload is not None else None
        raw = (spec.policy or {}).get("serve") if spec is not None else None
        if not raw:
            return None
        from ..serving_plan import PlanRefused, parse_serve

        try:
            rented = parse_serve(raw).rented()
        except PlanRefused:
            return None
        if rented is None:
            return None
        if rented.kind is None:
            # The kind steady rents in force (§14.2): a rule's switch changes it, else machines=.
            target = self.steady_targets.get(workload)
            if target is None or not target.startswith("rented:"):
                return None
            kind = target.split(":", 1)[1]
        else:
            kind = rented.kind
        return {"roi": "both"}.get(kind, kind)

    def rented_burst_of(self, workload: Optional[str]) -> Any:
        """The rented burst a workload's policy carries, or None — parsed once per version of it."""
        spec = self.workloads.get(workload) if workload is not None else None
        raw = (spec.policy or {}).get("rented") if spec is not None else None
        if not raw or workload in self.bursts_held_back:
            return None
        cached = self._bursts.get(workload)
        if cached is not None and cached[0] is raw:
            return cached[1]
        from ..config import RentedBurst

        try:
            burst = RentedBurst.model_validate(raw)
        except ValueError:
            burst = None  # written by a newer supervisor, or damaged: no burst rather than a guess
        self._bursts[workload] = (raw, burst)
        return burst

    def burst_spend(self, lease_id: str, since: float) -> float:
        """What a workload's burst hosts have cost since a moment — those still running and those
        given up — from the ledger's running totals: each host's latest, less its last before
        then, the higher of the pool's estimate and the provider's figure (spec §4)."""
        return sum(spent for spent, _ in _burst_spend_by_host(self.events.db, lease_id, since).values())

    def burst_spent(self, lease_id: str) -> dict[str, float]:
        """What a workload's burst hosts cost today and this month (UTC)."""
        from ..router.budgets import period_starts

        day, month = period_starts()
        return {"today": self.burst_spend(lease_id, day), "this_month": self.burst_spend(lease_id, month)}

    def burst_spent_by_connection(self, lease_id: str) -> dict[str, dict[str, float]]:
        """The same, per period and per connection the hosts were on — each held back at its
        own margin (D318)."""
        from ..router.budgets import period_starts

        out: dict[str, dict[str, float]] = {}
        for period, since in zip(("today", "this_month"), period_starts(), strict=True):
            by: dict[str, float] = {}
            for spent, named in _burst_spend_by_host(self.events.db, lease_id, since).values():
                name = self.record_connection(named)
                by[name] = by.get(name, 0.0) + spent
            out[period] = by
        return out

    def burst_left(self, lease: Lease, burst: Any) -> float:
        """What the rented burst's budget has left — the less of the day's and the month's."""
        spent = self.burst_spent(lease.lease_id)
        left = [limit - spent[period] for limit, period in ((burst.budget.per_day, "today"),
                                                           (burst.budget.per_month, "this_month"))
                if limit is not None]
        return min(left)

    async def enforce_burst_budgets(self, open_leases: Sequence[Lease]) -> None:
        """A workload's burst hosts are drained once its rented burst's budget is reached, less
        the safety margin a lease's cap is enforced with — or at once, when its policy no longer
        has a rented burst (D165). Its base is untouched."""
        for name in list(self.workloads):
            hosts = [h for h in self.hosts_of(name) if h.burst and h.state != "draining"]
            if not hosts:
                continue
            lease = self.lease_of(open_leases, name)
            if lease is None:
                continue  # its lease closed: everything it holds is released already
            burst = self.rented_burst_of(name)
            why = None
            if burst is None:
                why = ("a rule of its serving plan in force keeps its rented burst out" if name in self.bursts_held_back
                       else "its policy no longer has a rented burst")
            else:
                spent = self.burst_spent_by_connection(lease.lease_id)
                for limit, period, words in ((burst.budget.per_day, "today", "a day"),
                                             (burst.budget.per_month, "this_month", "a month")):
                    # Each provider's share held back at its own margin, as the lease's cap (D318).
                    if limit is not None and _reached(self.grossed(spent[period]), limit):
                        why = (f"its rented burst has spent ${sum(spent[period].values()):.4f} of its ${limit:.2f} "
                               f"{words}, less a {_percent(self.blended_margin(spent[period]))} margin")
                        break
            if why is None:
                continue
            self.events.record(
                "workload_burst_ended", f"workload {name}: {why}; its {len(hosts)} burst host(s) are given up",
                numbers={"workload": name, "hosts": [h.host_id for h in hosts]}, lease_id=lease.lease_id,
            )
            for host in hosts:
                await self.drain(host, f"workload {name}: {why}")

    def _refuse_bid_for_burn(self, bid: float, also_hourly: float = 0.0) -> Optional[str]:
        """The cap applies to the burn this bid *would* create, not only to today's. With no
        overall cap set there is nothing to refuse here: the bid is already clamped to the
        per-host ceiling, and the host count to the pool's limit (D46). A model volume this host
        would make burns too (D139)."""
        if self.config.limits.max_hourly_burn is None:
            return None
        burn = (sum(h.bid_hourly for h in self.hosts.values() if not h.released) + self.volume_burn()
                + self.held_back_burn() + bid + also_hourly)
        if burn > self.config.limits.max_hourly_burn:
            return (
                f"bidding ${bid:.3f}/h would take the burn to ${burn:.3f}/h, above the "
                f"${self.config.limits.max_hourly_burn:.2f} cap"
            )
        return None

    def balance_refusal(self, connection: str, adding_hourly: float,
                        without: Optional["RentedHost"] = None) -> Optional[str]:
        """Why nothing more may be rented on this account for its balance, or None (D188). The
        safety margin is an hour of everything the pool would then run there — the machine about to
        be rented with the rest — so a machine the account cannot pay for is never rented. Machines
        already running are never stopped for it: this only refuses what would start billing."""
        left = self.balances.get(connection)
        if left is None:
            return None
        running = sum(h.rate() for h in self.hosts.values()
                      if not h.released and h is not without and self.resolve(h.connection_name) == connection)
        need = running + adding_hourly
        if left > need:
            return None
        if adding_hourly <= 0:
            what = f"not more than an hour of what the pool runs there (${running:.3f}/h)" if running > 0 else "nothing"
            return f"the {connection} account has about ${left:.2f} left, {what}: nothing new is rented there until it is topped up"
        return (f"the {connection} account has about ${left:.2f} left, not more than an hour of what the pool would run "
                f"there (${need:.3f}/h with this machine): nothing new is rented there until it is topped up")

    def _say_balance_refusal(self, connection: str, refusal: str, lease: Optional[Lease] = None,
                             host_id: Optional[str] = None) -> None:
        """An event says why, once in a while rather than every pass the demand lasts."""
        now = time.time()
        if now - self._balance_said.get(connection, 0.0) < 900:
            return
        self._balance_said[connection] = now
        self.events.record("rent_refused", refusal, numbers={"connection": connection,
                                                              "balance": self.balances.get(connection)},
                           lease_id=lease.lease_id if lease is not None else None, host_id=host_id)

    def _refuse_rebid(self, host: "RentedHost", bid: float, lease: Lease) -> Optional[str]:
        """A new bid on a host the pool already holds — won back after an eviction, or restarted
        from parked — is spending like any other: the pool's burn with this host at its new
        price, and the lease's budget, are checked as they are for a new rental — on the host's
        own connection, at its margin (D318)."""
        left = self.budget_left(lease, host.connection_name)
        if left <= 0:
            return f"the lease has ${left:.4f} left"
        cap = self.config.limits.max_hourly_burn
        if cap is None:
            return None
        others = sum(h.bid_hourly for h in self.hosts.values() if not h.released and h is not host)
        burn = others + self.volume_burn() + self.held_back_burn() + bid
        if burn > cap:
            return f"bidding ${bid:.3f}/h on {host.host_id} would take the burn to ${burn:.3f}/h, above the ${cap:.2f} cap"
        return None

    async def rent_one(
        self, lease: Lease, reasons: list[str],
        offer_id: Optional[str] = None, kind: Optional[str] = None,
        workload: Optional[str] = None, group: Optional[tuple[str, ...]] = None,
        connection: Optional[str] = None, burst: bool = False, for_model: Optional[str] = None,
    ) -> Optional[RentedHost]:
        """Rent the best offer — or, when an operator named one, exactly that one.

        Naming an offer chooses *among* what the policy allows; it is not a way round it. The
        offer still has to pass every hard filter and every ceiling, and if it has gone, or no
        longer passes, nothing else is rented in its place: the operator asked for that host,
        not for a host (D55).

        `for_model`: the shared lease's machine is bought for this model of the set, which no ready
        machine serves and something asks for (D315) — as the profile holding it, never another.
        """
        self.last_refusal = None
        self.last_budget_bound = False
        if not self.rented.set_up:
            # Every rental is under a lease, and none opens while renting is not set up; this
            # holds even for one opened before the ceilings were taken out of the file (D172).
            self.last_refusal = self.not_set_up()
            reasons.append(self.last_refusal)
            return None
        spec = self.workloads.get(workload) if workload is not None else None
        chosen_group = self.group_spec(workload, group) if spec is not None else None
        if spec is not None and chosen_group is None:
            return None
        if spec is not None:
            self.why_none.pop((spec.name, chosen_group.key), None)  # what an earlier round found (D394)
            # A workload's host holds exactly its group's models, as the builds it was created
            # with (D115, D118). It is no machine of the shared lease's profile — none of its holds,
            # stops or replacements, nor the profile's platform list (D328 (4)) — but one created
            # naming a profile starts from that profile's image, with its engine options (D366).
            profile = None
            for_this_host: tuple[str, ...] = tuple(chosen_group.models)
            builds = dict(chosen_group.builds)
            shaped_by = self.workload_profile(spec, builds)
            cards_per_copy = chosen_group.cards_per_copy
            if kind is None and offer_id is None:
                kind = self.kinds_rented_for(workload)
        else:
            # Which profile and models this machine is bought for, decided before the search: what
            # it will hold sets the least card and disk worth looking at (D94, D111).
            # An offer the operator named is that machine, not a replacement: holds are left alone.
            if for_model is not None:
                # For the model asked for, and nothing else (D315).
                profile, for_this_host = self.machine_for_model(for_model, lease.lease_id)
            else:
                profile = self.profile_for_new_host(lease.lease_id, holds=offer_id is None)
                for_this_host = (tuple(self.rented.model_profiles[profile]) if profile is not None
                                 else self.models_for_new_host())
            builds = dict(self.rented.model_profiles[profile]) if profile is not None else {}
            cards_per_copy = self.rented.cards_per_copy(profile)
            shaped_by = profile
        # The offer policy it is searched for by and held to: the search in force, with what the
        # profile — a workload's, the one it names — states for itself (D393).
        held_to = self.rented.policy_of(self.policy_profile_of_workload(spec) if spec is not None else profile)
        # The platforms the machine is searched for on, in turn (D303, D328): the shared
        # lease's machine of a profile by the profile's own list too. A workload's machine is
        # searched for on the one its plan priced it on, as before.
        platforms, skipped = self.platforms_searched(for_this_host, builds, held_to, profile=profile,
                                                     cards_per_copy=cards_per_copy)
        if spec is not None:
            platforms, skipped = platforms[:1], {}
        unsized = self.unsized_refusal(for_this_host, builds, cards_per_copy, next(iter(platforms), None))
        # Said per machine asked for — a workload's group, or the shared lease's profile — so one
        # that cannot be sized is not written down again because another's rental went ahead.
        subject = (workload, chosen_group.key if chosen_group is not None else profile)
        if unsized is not None:
            # Stay paused, before any market is asked (D301): no card size to search for. Written
            # down when it changes, like "nothing passed the policy" (D82): the pass asks again
            # every few seconds, and the same line each time is one nobody reads.
            self.last_refusal = unsized
            reasons.append(unsized)
            if self._said_unsized.get(subject) != unsized:
                self._said_unsized[subject] = unsized
                self.events.record("rent_refused", unsized,
                                   numbers={"cannot_size": list(for_this_host), "workload": workload,
                                            "profile": profile},
                                   lease_id=lease.lease_id)
            return None
        # Asked as the search was, so it says why wherever the search found no platform — and
        # never lets a search of no platform through, should the two ever disagree.
        no_platform = None if platforms else (
            self.no_platform_refusal(for_this_host, builds, held_to, profile=profile, cards_per_copy=cards_per_copy)
            or "no machine is searched for: no accelerator platform is left to search for")
        if no_platform is not None:
            # Stay paused, before any market is asked (D303): no offer's cards could pass. Written
            # down when it changes, as the refusal above is.
            self.last_refusal = no_platform
            reasons.append(no_platform)
            if self._said_unsized.get(subject) != no_platform:
                self._said_unsized[subject] = no_platform
                self.events.record("rent_refused", no_platform,
                                   numbers={"no_platform": list(for_this_host), "workload": workload,
                                            "profile": profile},
                                   lease_id=lease.lease_id)
            return None
        failed_image = self.failed_image_refusal(for_this_host, builds)
        if failed_image is not None:
            # Stay paused, before any market is asked (D331): its image failed on a rented
            # machine, and every machine would pull the same bytes. Written down when it changes.
            self.last_refusal = failed_image
            reasons.append(failed_image)
            if self._said_unsized.get(subject) != failed_image:
                self._said_unsized[subject] = failed_image
                container = self.container_build_for(builds or None)
                self.events.record("rent_refused", failed_image,
                                   numbers={"failed_image": container.tag if container is not None else None,
                                            "workload": workload, "profile": profile},
                                   lease_id=lease.lease_id)
            return None
        no_hub_token = self.hub_token_refusal(for_this_host, builds)
        if no_hub_token is not None:
            # Stay paused, before any market is asked (D395): the machine would be refused a build's
            # files. Written down when it changes.
            self.last_refusal = no_hub_token
            reasons.append(no_hub_token)
            if self._said_unsized.get(subject) != no_hub_token:
                self._said_unsized[subject] = no_hub_token
                self.events.record("rent_refused", no_hub_token,
                                   numbers={"no_hub_token": list(for_this_host), "workload": workload,
                                            "profile": profile},
                                   lease_id=lease.lease_id)
            return None
        architecture = self.architecture_refusal(for_this_host, builds, shaped_by, next(iter(platforms), None))
        if architecture is not None:
            # Stay paused, before any market is asked (D366): every image the machine could
            # start from is known not to load a build's architecture, and the machine would download
            # the build before failing. Written down when it changes.
            self.last_refusal = architecture
            reasons.append(architecture)
            if self._said_unsized.get(subject) != architecture:
                self._said_unsized[subject] = architecture
                self.events.record("rent_refused", architecture,
                                   numbers={"architecture": list(for_this_host), "workload": workload,
                                            "profile": profile},
                                   lease_id=lease.lease_id)
            return None
        self._said_unsized.pop(subject, None)
        stopped = self.renting_stopped_for(
            (lease.lease_id, workload, chosen_group.key) if chosen_group is not None
            else self.shared_stop_key(lease.lease_id, profile, for_this_host))
        if stopped is not None:
            # Stay paused, before any market is asked (D313): machine after machine failed
            # the same way, and another would. Said once, when it stopped.
            self.last_refusal = stopped
            reasons.append(stopped)
            return None
        searchable = self.searchable()
        unended = {n: refusal for n in searchable if (refusal := self.unended_refusal(n)) is not None}
        for name, refusal in unended.items():
            self._say_unended(name, refusal, lease)
        clear = [n for n in searchable if n not in unended]
        if unended and not clear:
            self.last_refusal = next(iter(unended.values()))
            reasons.append(self.last_refusal)
            if chosen_group is not None:
                self.why_none[(spec.name, chosen_group.key)] = video_jobs.NONE_POOL_LIMIT
            return None
        affordable = [n for n in clear if self.balance_refusal(n, 0.0) is None]
        if clear and not affordable:
            # No account the pool may rent on would cover anything more (D188): its market is not
            # asked — a search spends the provider's daily quota for offers that could not be rented.
            for name in clear:
                self._say_balance_refusal(name, self.balance_refusal(name, 0.0) or "", lease)
            self.last_refusal = self.balance_refusal(clear[0], 0.0)
            reasons.append(self.last_refusal)
            if chosen_group is not None:
                self.why_none[(spec.name, chosen_group.key)] = video_jobs.NONE_POOL_LIMIT
            return None

        kept_here = self._volumes_here(spec, builds) if spec is not None else {}
        every: list[PlatformSearch] = []  # each platform searched in this pass, in order

        async def search(platform: str) -> PlatformSearch:
            policy = self.policy_for(for_this_host, builds, held_to, cards_per_copy=cards_per_copy, profile=shaped_by,
                                     platform=platform)
            if spec is not None:
                policy = policy.model_copy(
                    update={"min_reliability": max(policy.min_reliability, self.config.workloads.min_reliability)}
                )
            found = await self._offers(policy, kinds=kind or ("both" if offer_id else None),
                                       connections=affordable if len(affordable) < len(searchable) else None)
            # A connection with no dead-man timer serves only short leases (spec §7): for a longer
            # one, its offers are not among those this lease may rent (D129).
            too_long = {(o.connection, o.offer_id) for o in found
                        if (self.lease_hours_on(o.connection) or float("inf")) < lease.max_hours}
            offers = [o for o in found if (o.connection, o.offer_id) not in too_long]
            ranked, rejected = rank_offers(
                offers,
                self._policy_with_avoided(policy),
                self.rented.bidding,
                lease.hours_left(),
                self.model_set_gb(for_this_host, builds, platform),
                history=self.machine_history(),
                history_cfg=self.rented.history,
            )
            passed = len(ranked)
            ranked = self.in_time(
                ranked, rejected, self.model_set_gb(for_this_host, builds, platform),
                *((lease.hours_left(), lambda offer: self.copies_models(offer, spec, builds, kept_here))
                  if spec is not None else ()))
            if chosen_group is not None and passed and not ranked:
                self.why_none[(spec.name, chosen_group.key)] = (
                    video_jobs.NONE_IN_TIME if any(r.startswith("time left") for rs in rejected.values() for r in rs)
                    else video_jobs.NONE_READY_SOON_ENOUGH)
            done = PlatformSearch(platform, policy, found, offers, ranked, rejected, too_long)
            every.append(done)
            return done

        def named_offer_found(done: PlatformSearch) -> tuple[bool, str]:
            """An offer the operator named is looked for on the platform it is of (D55): the pass ends
            where it was found as of the platform searched — passed, refused, or on a connection the
            lease is too long for, each said in its own words below."""
            if any(o.offer_id == offer_id and connection in (None, o.connection) and o.accelerator == done.platform
                   for o in done.found):
                return True, f"offer {offer_id} was found among the {done.platform} offers"
            return False, f"offer {offer_id} was not among the {done.platform} offers"

        searched, by_platform = await self.search_platforms(
            platforms, skipped, search, affordable if len(affordable) < len(searchable) else None,
            named_offer_found if offer_id is not None else None)
        assert searched is not None  # a platform is left: the refusal above returned otherwise
        platform, policy, offers, ranked, rejected, too_long = (
            searched.platform, searched.policy, searched.offers, searched.ranked, searched.rejected, searched.extra)
        # What this search did, read off its own answer (D317): another search run meanwhile — a
        # preview, a plan — replaces what the fleet last kept.
        found = searched.found
        not_asked, none_asked = not_asked_of(found), bool(getattr(found, "none_asked", False))
        filters = list(getattr(found, "filters", None) or self.last_query_filters)
        failed = list(getattr(found, "failed", None) or [])
        error = found.error if isinstance(found, Found) else self.last_offer_error
        if spec is None and offer_id is None and any(line.get("asked") for line in by_platform):
            self._use_hold(profile, lease.lease_id)  # a market was asked for it (D211)
        # Which platforms were searched, and why, where more than one was a candidate (D328).
        platforms_line = platforms_said(by_platform)
        if offer_id is not None:
            chosen = [pair for pair in ranked if pair[0].offer_id == offer_id
                      and (connection is None or pair[0].connection == connection)]
            if len({pair[0].connection for pair in chosen}) > 1:
                why = (f"offer {offer_id} is listed by more than one provider "
                       f"({', '.join(sorted({p[0].connection for p in chosen}))}); say which")
                self.last_refusal = why
                self.events.record("chosen_offer_unavailable", why, numbers={"offer": offer_id}, lease_id=lease.lease_id)
                return None
            stopped = next((name for name, oid in too_long if oid == offer_id and connection in (None, name)), None)
            if not chosen and stopped is not None:
                why = (f"{stopped} cannot arm a dead-man timer, so it serves leases of at most "
                       f"{self.lease_hours_on(stopped):g}h, and this one is {lease.max_hours:g}h")
                self.last_refusal = why
                self.events.record("chosen_offer_unavailable", why, numbers={"offer": offer_id}, lease_id=lease.lease_id)
                return None
            if not chosen:
                # Say exactly why, from the same filters — gone, or refused and by which rule.
                if offer_id in rejected:
                    why = f"that offer no longer passes: {'; '.join(rejected[offer_id])}"
                elif any(o.offer_id == offer_id for o in offers):
                    why = "that offer is no longer acceptable"
                else:
                    why = f"offer {offer_id} is gone from the market, or no longer passes the pool's filters; refresh and choose again"
                self.last_refusal = why
                self.events.record("chosen_offer_unavailable", why, numbers={"offer": offer_id}, lease_id=lease.lease_id)
                return None
            ranked = chosen  # that host, or nothing: never a substitute
        if not ranked:
            # A provider not asked because it sells none of the listings searched for is named,
            # with why, wherever the empty answer is said (D317): "no offers" alone reads as no
            # stock, where the provider's market was never asked.
            said_not_asked = not_asked_said(not_asked)
            besides = f"; {said_not_asked}" if said_not_asked else ""
            # And which platforms were searched, where a machine could be of more than one.
            besides += f"; {platforms_line}" if platforms_line else ""
            if error and not_asked and len(failed) == 1 and not error.startswith(f"{failed[0]}: "):
                error = f"{failed[0]}: {error}"  # beside one named as not asked, the one that failed is named too
            # Every platform searched in this pass is said, never the last alone (D328): each
            # offer seen counted once, and why each was refused on each platform.
            if len(every) > 1:
                offers = list({(o.connection, o.offer_id): o for done in every for o in done.offers}.values())
                by_platform_rejected = {done.platform: done.rejected for done in every}
                rejected = {}
                for done in every:
                    for offer, reasons in done.rejected.items():
                        rejected[offer] = list(dict.fromkeys([*rejected.get(offer, []), *reasons]))
            self.last_refusal = (
                f"{len(offers)} offers seen, none passed the policy{_most_often(rejected)}" if offers
                else error or ("nothing was searched" if none_asked else "the market returned no offers")
            ) + besides
            # A market that refuses everything refuses it again ten seconds later, and a
            # decision log filling with the same line is one an operator stops reading. Said
            # when it changes — a different count, or a different set of reasons (D82) — for this
            # demand: another demand searching otherwise does not make it news (D317).
            # What the provider was asked to filter is part of what was said: a policy changed
            # to one the provider answers with nothing is news, though nothing came back twice;
            # and so is which providers were not asked, and why, and which platforms were searched.
            fingerprint = (len(offers), repr(sorted({r for rs in rejected.values() for r in rs})),
                           tuple(filters), tuple(sorted(not_asked.items())), platforms_line)
            if fingerprint != self._said_nothing_passed.get((lease.lease_id, *subject)):
                self._said_nothing_passed[(lease.lease_id, *subject)] = fingerprint
                asked = f" (asked of the provider: {'; '.join(filters)})" if filters else ""
                numbers = {"seen": len(offers), "rejected": rejected, "asked_of_provider": filters,
                           "not_asked": not_asked}
                if platforms_line:
                    numbers["platforms"] = by_platform
                if len(every) > 1:
                    numbers["rejected_by_platform"] = by_platform_rejected
                self.events.record(
                    "no_offer",
                    (f"{len(offers)} offers seen, none passed the policy; staying paused rather "
                     "than relaxing a filter"
                     if offers
                     else (
                         f"the market could not be asked: {error}"
                         if error
                         else "nothing was searched" if none_asked
                         else f"no offer matches the search{asked}"
                     )) + besides,
                    numbers=numbers,
                    lease_id=lease.lease_id,
                )
            return None
        # Rented on a platform searched after the first found nothing that passes: said with the
        # rental's reasons, and on the event that names the machine (D328).
        after_the_first = sum(1 for line in by_platform if line["searched"]) > 1
        if after_the_first:
            reasons = [*reasons, platforms_line]

        # The market is offering something again, so the next dry spell is news once more.
        self._said_nothing_passed.pop((lease.lease_id, *subject), None)

        if chosen_group is not None and len(chosen_group.models) > 1:
            # Every host of a group of several models runs the same split (D118): a card that
            # cannot hold it within every model's target is not rented for it.
            fitting = [pair for pair in ranked if self.split_fits_on(pair[0], spec, chosen_group)]
            if not fitting:
                self.last_refusal = (f"none of {len(ranked)} accepted offers holds {', '.join(chosen_group.models)} "
                                     f"at {chosen_group.caps} within their targets")
                # Said when it changes, like "nothing passed the policy" (D82): a group stuck short
                # of its start must show in the decision log, not only in a field the next call
                # overwrites.
                said = (workload, chosen_group.key)
                if self._said_unfit.get(said) != len(ranked):
                    self._said_unfit[said] = len(ranked)
                    self.events.record("split_unfit", self.last_refusal,
                                       numbers={"workload": workload, "models": list(chosen_group.models),
                                                "caps": chosen_group.caps, "accepted": len(ranked)},
                                       lease_id=lease.lease_id)
                return None
            self._said_unfit.pop((workload, chosen_group.key), None)
            ranked = fitting

        if offer_id is None:
            # Every rental — the shared pool's and each workload's, of any kind — takes the offer
            # expected to cost least per worker-hour over the hours its lease has left, across
            # every provider: a bid, a spot price or on demand, each with what its interruptions
            # cost (D115, D131). Deterministic, with its reasons; every cap still applies.
            ranked, kind_reasons = self._by_rental_kind(
                ranked, lease, spec, for_this_host, builds,
                fixed_workers=(chosen_group.workers_per_host
                               if chosen_group is not None and len(chosen_group.models) > 1 else None), policy=policy)
            reasons = [*reasons, *kind_reasons[:1]]
        here = kept_here
        if here and offer_id is None:
            # An offer whose host would copy its models from the workload's volume is preferred
            # by no more than the download it saves (D139).
            ranked, kept_why = self._prefer_kept_models(ranked, here, lease, for_this_host, builds)
            reasons = [*reasons, *kept_why]

        unaffordable_offers, created = 0, False
        for offer, offer_score in ranked[: self.rented.bidding.attempts]:
            elsewhere = country_refusal(offer.country, policy)
            if elsewhere is not None:
                # Checked again after the strategy (D392), as every ceiling is.
                self.last_refusal = elsewhere
                self.events.record("offer_refused", f"{offer.machine_id}: {elsewhere}", lease_id=lease.lease_id)
                continue
            bid = price_bid(offer, self.rented.bidding, policy, lease.max_all_in_hourly)
            capped = self._cap_bid(bid.hourly, lease, offer, policy)
            if capped is None:
                continue

            refusal = self._refuse_bid_for_burn(
                capped, also_hourly=self._new_volume_hourly(spec, offer, here, for_this_host, builds))
            if refusal is not None:
                self.last_refusal = refusal
                self.events.record(
                    "rent_refused", refusal, numbers={"bid": capped}, lease_id=lease.lease_id
                )
                continue
            broke = self.balance_refusal(offer.connection, capped)
            if broke is not None:
                # The account would not cover it (D188): never rented, said once in a while.
                self.last_refusal = broke
                self._say_balance_refusal(offer.connection, broke, lease)
                continue
            if spec is not None:
                unaffordable = self._refuse_for_workload_budget(
                    offer, capped, lease, workload, also_hourly=self._new_volume_hourly(spec, offer, here, for_this_host, builds),
                    burst=burst, download=0.0 if self.copies_models(offer, spec, builds, here)
                    else offer.download_per_gb * self.model_set_gb(for_this_host, builds, platform))
                if unaffordable is not None:
                    unaffordable_offers += 1
                    self.last_refusal = unaffordable
                    self.events.record("rent_refused", unaffordable,
                                       numbers={"offer": offer.offer_id, "workload": workload}, lease_id=lease.lease_id)
                    continue

            image, image_why = self.image_for(
                offer, list(self.builds_of(for_this_host, builds, platform=platform).values()), builds, platform,
                shaped_by)
            if image is None:
                # Refused *before* the bid: renting a machine whose driver cannot run any build
                # of the engine buys a host that can never answer, and pays for it until the
                # give-up window closes (D92).
                self.events.record(
                    "offer_refused", f"{offer.machine_id}: {image_why}", lease_id=lease.lease_id
                )
                continue

            provider = self.provider_for(offer)
            try:
                login = self.registry_login_for(image, builds)
            except Exception as exc:  # noqa: BLE001 — said, and nothing rented this round
                # The saved logins cannot be read (D183): an image needing one, rented without it,
                # would bill until it is given up, never having pulled.
                self.last_refusal = f"the registry logins could not be read: {exc}"
                self.events.record("rent_refused", self.last_refusal, lease_id=lease.lease_id)
                return None
            if login is not None and not getattr(provider.capabilities, "private_images", False):
                # Its registry needs a login, and this provider takes none (D183): a machine bought
                # here could never pull the image.
                self.events.record(
                    "offer_refused",
                    f"{offer.machine_id}: its provider takes no registry login, and {login.registry} needs one for {image}",
                    lease_id=lease.lease_id,
                )
                self.last_refusal = (f"no provider rented from takes a registry login, and {login.registry} needs one "
                                     f"for {image}")
                continue
            blocked = self.unreachable(offer.connection or self.connection)
            if blocked is not None:
                # The last guard (D210): an offer from before the key went missing, or one handed in.
                self.last_refusal = blocked
                continue
            # The lease as it is now, not as the caller read it: the searches above take a while, and
            # what closed it meanwhile — an operator, or its last host's release — ended what it
            # may spend. Nothing is awaited from here to the create.
            now_held = self.leases.get(lease.lease_id)
            if now_held is None or not now_held.is_open or not now_held.allow_rent:
                self.last_refusal = f"{lease.lease_id} is no longer an open lease that may rent; nothing is rented under it"
                self.events.record("rent_refused", self.last_refusal, lease_id=lease.lease_id)
                return None
            created = True
            host_id = f"rented-{uuid.uuid4().hex[:6]}"
            workers, workers_why = self.workers_for(offer, workload, tuple(for_this_host) if spec is not None else None)
            launch_workers = self.launch_workers_for(workers, workload)
            if chosen_group is not None and len(chosen_group.models) > 1:
                # Launched with room for the card's whole split, so a group left short of its
                # plan can widen its shares on this host without relaunching the engine (D128).
                whole = workload_math.split_short(
                    {m: spec.target(m).parallel for m in chosen_group.models},
                    self.per_model_on(offer, spec, chosen_group.models, chosen_group.builds), 1, 10**6)
                if whole:
                    launch_workers = max(launch_workers, sum(whole.values()))
            instance_spec = InstanceSpec(
                # A workload's name sits in the label, under the pool's one prefix, so the one
                # sweep still finds every instance the pool owns (workloads.md §1).
                label=f"{self.label_prefix}{workload + '/' if workload else ''}{host_id}",
                image=image,
                disk_gb=policy.min_disk_gb,
                # Launched at what it may be asked for, used at what it is given (D68).
                env=self.instance_env(launch_workers, for_this_host, builds),
                # Armed before anything else runs, and carrying no account credential.
                onstart=self.deadman_onstart(for_this_host, offer.connection, builds, shaped_by),
                volume=self._volume_for(spec, offer, here, for_this_host, builds) if spec is not None else None,
                # Placed on a host at the CUDA and with the memory the offer was searched at (D301),
                # where the provider places by them: the offer said them on that word. A machine
                # whose offer said no driver was judged — its image chosen — by the CUDA it said, so
                # it is held to that (D339).
                min_cuda_version=cuda_held_for(offer, policy),
                min_ram_gb=policy.min_ram_gb,
                # What lies outside the models directory — the engine its agent installs and the free
                # disk it keeps there, or an engine's own store of models — kept on a split disk's
                # part beside its volume (D300, D313).
                outside_models_gb=self._outside_models_gb(policy, for_this_host, builds, cards_per_copy, platform),
            )
            # Whatever this create does to the offer — takes it, or finds it gone — the last
            # search's answer there no longer stands (D206).
            self.forget_offers(offer.connection or self.connection)
            try:
                # No price on an on-demand rental: the provider's listed rate is what is paid. A spot
                # rental is told the most the pool pays, which a provider that takes a maximum price
                # holds it to (D132).
                try:
                    instance = await provider.create(offer, instance_spec, self._price_for_create(offer, capped, lease, policy),
                                                     **({"registry_login": login} if login is not None else {}))
                except BaseException as failed:
                    if login is not None:
                        _scrub_exception(failed, login)  # a provider's words may quote what it was sent
                    raise
            except (BidLost, OfferGone) as exc:
                numbers = {"bid": capped, "offer": offer.offer_id, "score": offer_score}
                response = getattr(exc, "response", None)
                if response is not None:
                    # Kept whole beside the summary, so a refusal can be read later in the
                    # provider's own terms rather than reconstructed from the market — with
                    # any credential in it replaced first, whichever provider raised it.
                    numbers["provider_response"] = redacted(response)
                created = getattr(exc, "instance_state", None)
                if created is not None:
                    numbers["created_instance"] = redacted(created)
                self.events.record(
                    "bid_failed",
                    f"bid ${capped:.3f} on {offer.machine_id} did not take: {exc}",
                    numbers=numbers,
                    lease_id=lease.lease_id,
                )
                self.last_refusal = f"the bid on {offer.machine_id} did not take: {exc}"
                if isinstance(exc, LandedElsewhere):
                    # The provider placed it where the search does not allow (D392). The same create may
                    # be placed there again, each one billed, so it is not asked for a while — said
                    # first, whatever becomes of the machine — and what this one cost is its lease's.
                    self._avoid_misplaced(offer.machine_id)
                    if exc.instance is not None:
                        if exc.still_there:
                            self._ended(offer.connection, exc.instance, False)
                        self.await_charges(offer.connection, exc.instance, host_id, lease.lease_id)
                # A bid is not failed until nothing is running under its label. Bidding on the
                # next offer while a machine from this one bills is how one lease ends up
                # paying for three hosts (D43) — so this is checked here, in the pool, and not
                # left to a plug-in's own discipline. Unprovable means stop, not carry on.
                stray: list[str] = []
                if not await self._left_nothing_behind(instance_spec.label, lease, offer.connection, stray):
                    return None
                machines_are_machines = getattr(self.provider_for(offer).capabilities, "machine_ids_are_machines", True)
                if stray and not isinstance(exc, (BidLost, LandedElsewhere)) and machines_are_machines:
                    # Refused, yet a machine was made and billing (the D43 pattern, from a provider
                    # that says "gone" rather than "lost"): the same create would do it again. Not
                    # where an id names a class of machine (a GPU type in a cloud): that would bar the
                    # whole class, and those plug-ins give up a misplaced instance themselves.
                    self.avoid(offer.machine_id, "refused a create yet made an instance")
                if isinstance(exc, LandedElsewhere):
                    return None  # avoided above; this round stops here
                if isinstance(exc, BidLost):
                    # Lost: someone holds the machine above the listed least bid, and the same bid
                    # loses again. Avoided for a while, and this round stops here — firing the next
                    # create at once, and the next, tripped the provider's request limits (D124).
                    self.avoid(offer.machine_id, f"a bid of ${capped:.3f} on it lost",
                               minutes=self.rented.teardown.avoid_lost_bid_minutes)
                    return None
                continue
            except ProviderError as exc:
                self.events.record(
                    "provider_error",
                    f"create failed: {exc}",
                    numbers={"offer": offer.offer_id},
                    lease_id=lease.lease_id,
                )
                return None

            if not await self._landed_where_allowed(instance, offer, policy, host_id, lease):
                return None
            if instance.country is not None and instance.country != offer.country:
                offer = dataclasses.replace(offer, country=instance.country)  # where it is, not where it was offered

            host = RentedHost(
                host_id=host_id,
                instance=instance,
                offer=offer,
                bid_hourly=capped,
                lease_id=lease.lease_id,
                workers=workers,
                launch_workers=launch_workers,
                interruptible=offer.interruptible,
                models=for_this_host,
                profile=profile,
                builds=builds,
                cards_per_copy=cards_per_copy,
                workload=workload,
                burst=burst,
                disk_gb=policy.min_disk_gb,
                engine=self.engine_name_for(builds),
                engine_port=self.port_for(builds),
                # Its offer's, which the search and the image choice held to its engine's (D303).
                platform=offer.accelerator or "",
                image=image,
            )
            if instance.volume_id is not None and spec is not None and instance_spec.volume is not None:
                self._record_volume(host, instance, instance_spec.volume, offer, lease, for_this_host, builds)
            connection = await self.provider_for(offer).connection(instance)
            host.connection = connection
            host.dial_url = connection.public_url or await self._open_tunnel(host_id, connection, host.engine_port)
            host.mark_preparing()
            self.hosts[host_id] = host
            self._replaced(profile)
            self.events.record(
                "rented",
                (f"bid ${capped:.3f}/h" if offer.interruptible else f"on demand at ${capped:.3f}/h, not outbiddable")
                + f" on {offer.machine_id} ({offer.hardware}{f', in {offer.country}' if offer.country else ''}), "
                + f"{workers} workers: {workers_why}"
                + (f"; assumed, as the provider does not report them: {', '.join(_ASSUMED_WORDS.get(a, a) for a in offer.assumed)}"
                   if offer.assumed else ""),
                numbers={
                    "workers": workers,
                    "assumed": list(offer.assumed),
                    # Named here as data, not only in the sentence: the machine history is a
                    # view over this log, and a view should not have to parse prose (D69).
                    "machine": offer.machine_id,
                    "hardware": offer.hardware,
                    "country": offer.country,
                    "bid": capped,
                    "floor": offer.min_bid_hourly,
                    "all_in": offer.all_in_hourly,
                    "score": offer_score,
                    "reasons": reasons + bid.reasons,
                    "rejected": rejected,
                    # Which workload, and whether beyond its base: a burst's budget is counted
                    # from the hosts this names, released ones too (D165).
                    "workload": workload,
                    "burst": burst,
                    # The model of the set it was rented for, asked for and served by no ready
                    # machine (D315); None for the lease's own demand.
                    "for_model": for_model,
                    # Which platforms were searched, and why, where it could be of more than one
                    # (D328).
                    **({"platforms": by_platform} if after_the_first else {}),
                },
                host_id=host_id,
                lease_id=lease.lease_id,
            )
            return host
        self.last_budget_bound = unaffordable_offers > 0 and not created
        if self.last_budget_bound and chosen_group is not None:
            self.why_none[(spec.name, chosen_group.key)] = video_jobs.NONE_WITHIN_BUDGET
        return None

    def _avoid_misplaced(self, machine_id: str) -> None:
        """Not asked for again for an hour at least by a search that limits countries, whatever the
        operator's own figure: each such machine is billed for the moment it lives (D392). Any other
        search may still rent it: it may be a whole class of machine, and nothing is wrong with it."""
        self.avoid(machine_id, "was placed in a country its search does not allow",
                   minutes=max(self.rented.teardown.avoid_failed_machine_minutes, 60.0), for_countries=True)

    async def _landed_where_allowed(self, instance: Instance, offer: Offer, policy: OfferPolicy, host_id: str,
                                    lease: Lease) -> bool:
        """Is the machine just created in a country its search allows (D392)? As its provider says
        of the machine itself; where it does not say, a single listed machine is where its listing
        said, and one the provider placed by itself is not taken on its offer's word. Otherwise it is
        destroyed at once, and never a host of the pool's: no request reaches it, though its start-up
        script may have run for the seconds before."""
        landed = instance.country
        if landed is None and getattr(self.provider_for(offer).capabilities, "machine_ids_are_machines", True):
            landed = offer.country
        elsewhere = country_refusal(landed, policy)
        if elsewhere is None:
            return True
        self._avoid_misplaced(offer.machine_id)
        ended = await self._destroy_instance(instance, elsewhere, offer.connection)
        self.last_refusal = f"the machine rented on {offer.machine_id} landed elsewhere — {elsewhere}"
        self.events.record(
            "country_refused",
            f"{self.last_refusal}; " + ("it has been destroyed" if ended else
                                        "it could not be destroyed yet, and is ended by the next pass"),
            numbers={"machine": offer.machine_id, "offered_in": offer.country, "country": landed,
                     "instance": instance.instance_id},
            lease_id=lease.lease_id,
        )
        self.await_charges(offer.connection, instance, host_id, lease.lease_id)  # what it cost, once posted
        return False

    # --- a new host's models without the hub (D116) ---

    def _sources(self) -> list[str]:
        return list(self.config.workloads.model_sources)

    def _models_dir(self, host: RentedHost) -> str:
        """Where this host's engine keeps its models: its own engine's, whatever the pool rents now."""
        return getattr(self.engine_of(host), "models_dir", "") or ""

    def _group_volumes(self, spec: Any, builds: dict[str, str]) -> list[Volume]:
        """This group's volumes (D118). One made before groups belongs to the workload's only group."""
        return [v for v in self.workload_store.volumes(spec.name)
                if (v.builds == builds) or (v.builds is None and len(spec.groups) == 1)]

    def keeps_models(self, connection: str) -> bool:
        """Is "Keep models between hosts" on for this provider account, and can it be (D139)?
        Only where its volumes reach a data center; set on any other, it does nothing."""
        named = connection or self.legacy_connection
        name = self.resolve(named) or named
        settings, provider = self.rented.providers.get(name), self.providers.get(name)
        return bool(settings is not None and settings.keep_models and provider is not None
                    and provider.capabilities.reach == "data_center" and "volume" in self._sources())

    def _volumes_here(self, spec: Any, builds: Optional[dict[str, str]] = None) -> dict[str, Volume]:
        """This group's model volumes, by the connection each is on (D139). A volume whose filler
        has gone without filling it is left empty, for the next host there to fill — named only
        now, once the pool holds that host no more."""
        if spec is None:
            return {}
        builds = builds if builds is not None else dict(spec.groups[0].builds)
        found: dict[str, Volume] = {}
        for volume in self._group_volumes(spec, builds):
            if volume.location is None:
                continue  # bound to a machine (D116): kept until its workload ends, never used
            filler = self.hosts.get(volume.filler) if volume.filler else None
            held_back = bool(volume.filler) and any(r.host_id == volume.filler for r in self.held_back_rows())
            gone = bool(volume.filler) and filler is None and not held_back
            late = (filler is not None and filler.ready_at is not None
                    and time.time() - filler.ready_at > _fill_deadline_s(volume.size_gb))
            if volume.state == "filling" and (gone or late):
                # Another filler is named only once the first is gone — a host held back at a
                # restart may still be writing — or has had its time (the code review's finding).
                self.workload_store.volume_state(volume.volume_id, "empty")
                self.events.record(
                    "volume_not_filled",
                    f"model volume {volume.volume_id} at {volume.location}: {volume.filler} "
                    + ("went before filling it" if gone else
                       f"did not say it filled it within {_fill_deadline_s(volume.size_gb) / 60:.0f} minutes of being ready")
                    + "; the next host there fills it",
                    numbers={"volume": volume.volume_id, "workload": spec.name},
                )
                volume = dataclasses.replace(volume, state="empty", filler=None)
            named = volume.connection or self.legacy_connection
            found[self.resolve(named) or named] = volume
        return found

    def _volume_role(self, offer: Offer, here: dict[str, Volume]) -> Optional[tuple[str, Optional[Volume]]]:
        """What a new host from this offer does with its group's volume (D139): copy from it
        ("read"), fill it ("fill"), make it ("new") — or nothing: models not kept here, the offer
        cannot land in the volume's data center, or another host is filling it."""
        if not offer.locations or not self.keeps_models(offer.connection):
            return None
        if offer.volume_per_gb_hourly is None:
            # A volume whose price the plug-in does not state would be free to every budget, burn
            # and spend check: none is made (the security review's finding).
            return None
        named = offer.connection or self.legacy_connection
        volume = here.get(self.resolve(named) or named)
        if volume is None:
            return ("new", None)
        if volume.location not in offer.locations:
            return None
        if volume.state == "ready":
            return ("read", volume)
        if volume.state in ("empty", "stale"):
            return ("fill", volume)
        return None

    def _volume_size(self, models: Sequence[str], builds: dict[str, str]) -> int:
        return max(10, math.ceil(self.model_set_gb(models, builds, images=False) * 1.1) + 1)

    def _new_volume_hourly(self, spec: Any, offer: Offer, here: dict[str, Volume],
                           models: Sequence[str], builds: dict[str, str]) -> float:
        """What a volume this host would make costs per hour, for the budget check (D139)."""
        role = self._volume_role(offer, here) if spec is not None else None
        if role is None or role[0] != "new":
            return 0.0
        return self._volume_size(models, builds) * (offer.volume_per_gb_hourly or 0.0)

    def _prefer_kept_models(self, ranked: list, here: dict[str, Volume], lease: Lease,
                            models: Sequence[str], builds: dict[str, str]) -> tuple[list, list[str]]:
        """Put first an offer whose host would copy its models from the volume — but only while
        what it costs more over the lease's hours is no more than the download it saves, priced at
        its own hourly rate (D139). Estimated until the pool has its own times for both ways."""
        reaching = [pair for pair in ranked if (self._volume_role(pair[0], here) or ("",))[0] == "read"]
        if not reaching:
            return ranked, []
        top, best = ranked[0][0], reaching[0][0]
        volume = self._volume_role(best, here)[1]
        gigabytes = self.model_set_gb(models, builds, images=False)  # what the volume holds: no image
        download_s = gigabytes * 8000 / max(top.download_mbps or 0.0, 100.0)
        copy_s = gigabytes * 1000 / VOLUME_COPY_MB_PER_S
        saved_h = max(0.0, download_s - copy_s) / 3600
        worth = saved_h * best.all_in_hourly
        extra = max(0.0, best.all_in_hourly - top.all_in_hourly) * lease.hours_left()
        if reaching[0] is ranked[0]:
            return ranked, [f"its models are kept at {volume.location}: this host copies ~{gigabytes:.0f} GB "
                            f"instead of downloading (≈{saved_h * 60:.0f} min saved, estimate)"]
        if extra <= worth:
            return ([reaching[0], *[p for p in ranked if p is not reaching[0]]],
                    [f"its models are kept at {volume.location}: a host there copies ~{gigabytes:.0f} GB instead "
                     f"of downloading — ≈{saved_h * 60:.0f} min, worth ${worth:.2f}, for ${extra:.2f} more over the "
                     "lease (estimate)"])
        return ranked, [f"a host at {volume.location} would copy its models (≈{saved_h * 60:.0f} min, ${worth:.2f}) "
                        f"but costs ${extra:.2f} more over the lease: not preferred"]

    def _volume_for(self, spec: Any, offer: Offer, here: dict[str, Volume],
                    models: Sequence[str], builds: dict[str, str]) -> Optional[VolumeSpec]:
        """The volume a workload's new host is created with (D139): its group's, mounted for the
        agent to copy from, or to fill; or — for its first host where models are kept — a new one
        to fill. Mounted at the agent's own paths, which the pool never sends to the agent."""
        role = self._volume_role(offer, here) if spec is not None else None
        if role is None:
            return None
        kind, volume = role
        index = next((i for i, g in enumerate(spec.groups) if g.builds == builds), 0)
        label = f"{self.label_prefix}{spec.name}/models" + (f"-{index}" if len(spec.groups) > 1 else "")
        if kind == "read":
            return VolumeSpec(mount=str(model_volume.READ_PATH), label=label,
                              volume_id=volume.volume_id, location=volume.location)
        if kind == "fill":
            return VolumeSpec(mount=str(model_volume.FILL_PATH), label=label,
                              volume_id=volume.volume_id, location=volume.location)
        return VolumeSpec(mount=str(model_volume.FILL_PATH), label=label,
                          size_gb=float(self._volume_size(models, builds)))

    def _record_volume(self, host: RentedHost, instance: Instance, asked: VolumeSpec, offer: Offer,
                       lease: Lease, models: Sequence[str], builds: dict[str, str]) -> None:
        host.volume_id = instance.volume_id
        location = instance.location or asked.location or ""
        if asked.volume_id is None:
            size = asked.size_gb
            hourly = round(size * (offer.volume_per_gb_hourly or 0.0), 6)
            self.workload_store.add_volume(Volume(
                volume_id=instance.volume_id, workload=host.workload or "", machine_id=location, size_gb=size,
                hourly=hourly, lease_id=lease.lease_id, created_at=time.time(), builds=dict(builds),
                connection=offer.connection or self.connection, location=location, state="filling",
                filler=host.host_id,
            ))
            self.events.record(
                "volume_created",
                f"model volume {instance.volume_id} ({size:g} GB) made at {location} for workload {host.workload}'s "
                f"models, at ${hourly:.4f}/h while it exists; {host.host_id} fills it, and later hosts there copy "
                "from it",
                numbers={"volume": instance.volume_id, "location": location, "size_gb": size, "hourly": hourly,
                         "workload": host.workload},
                host_id=host.host_id, lease_id=lease.lease_id,
            )
        elif asked.mount == str(model_volume.READ_PATH):
            host.models_source = "volume"
            self.events.record(
                "volume_attached",
                f"{host.host_id} at {location} copies {', '.join(models)} from model volume {instance.volume_id}, "
                "each file checked against the hub",
                numbers={"volume": instance.volume_id, "location": location, "workload": host.workload},
                host_id=host.host_id, lease_id=lease.lease_id,
            )
        else:
            self.workload_store.volume_state(instance.volume_id, "filling", host.host_id)
            self.events.record(
                "volume_filling",
                f"{host.host_id} at {location} fills model volume {instance.volume_id} with {', '.join(models)}",
                numbers={"volume": instance.volume_id, "location": location, "workload": host.workload},
                host_id=host.host_id, lease_id=lease.lease_id,
            )

    def _models_kept(self, host: RentedHost) -> bool:
        """Are this host's models kept on its workload's data-center volume (D139)?"""
        return bool(host.volume_id and self._capability(host, "reach", None) == "data_center")

    def _capability(self, host: RentedHost, name: str, otherwise: Any) -> Any:
        """A capability of a host's provider — or `otherwise` where its provider is no longer configured."""
        try:
            return getattr(self.provider_for(host).capabilities, name)
        except ProviderError:
            return otherwise

    def _volume_news(self, host: RentedHost) -> None:
        """What a host's agent says it did with its volume, taken in once every model is fetched
        (D139): a filler's volume is ready, or empty again; a reader's copy is put on record —
        how much, how long, and any file that did not match — and a volume that holds nothing of
        the hub's current build is marked stale, for the next host there to fill."""
        if host.volume_id is None or host.volume_reported or not host.agent_facts or not host.workload:
            return
        engine = host.agent_facts.get("engine")
        sources = engine.get("model_sources") if isinstance(engine, dict) else None
        if not isinstance(sources, dict):
            return
        tags = [(host.builds or {}).get(model) or model for model in host.models]
        reports = [sources.get(tag) for tag in tags]
        if not reports or any(not isinstance(r, dict) for r in reports):
            return
        volume = next((v for v in self.workload_store.volumes(host.workload) if v.volume_id == host.volume_id), None)
        if volume is None or volume.location is None:
            return
        # Only short text from a host reaches the log (the security review's finding).
        fills = [str(r.get("fill") or "")[:200] for r in reports]
        if volume.filler == host.host_id and any(f in ("", "filling") for f in fills):
            return  # it serves while it fills the volume behind it: ready only once it says so
        host.volume_reported = True
        where = {"volume": volume.volume_id, "location": volume.location, "workload": host.workload}
        if volume.filler == host.host_id:
            if all(f == "already there" or f.startswith("filled") for f in fills):
                self.workload_store.volume_state(volume.volume_id, "ready")
                self.events.record(
                    "volume_filled",
                    f"model volume {volume.volume_id} at {volume.location} holds {', '.join(host.models)}: later hosts "
                    "there copy from it", numbers=where, host_id=host.host_id, lease_id=host.lease_id)
            else:
                self.workload_store.volume_state(volume.volume_id, "empty")
                self.events.record(
                    "volume_not_filled",
                    f"{host.host_id} did not fill model volume {volume.volume_id}: "
                    + "; ".join(f for f in fills if not (f == "already there" or f.startswith("filled")))
                    + "; the next host there fills it", numbers=where, host_id=host.host_id, lease_id=host.lease_id)
            return
        copied = sum(_count(r.get("bytes_from_volume")) for r in reports)
        files = sum(_count(r.get("files_from_volume")) for r in reports)
        mismatched = sum(_count(r.get("files_mismatched")) for r in reports)
        missing = sum(_count(r.get("files_missing")) for r in reports)
        seconds = sum(_count(r.get("seconds_from_volume"), whole=False) for r in reports)
        self.events.record(
            "models_from_volume",
            f"{host.host_id} copied {files} file(s), {copied / 1e9:.1f} GB of {', '.join(host.models)}, from the model "
            f"volume at {volume.location} in {seconds:.0f} s"
            + (f"; {missing} file(s) were not there and came from the hub" if missing else ""),
            numbers={**where, "files": files, "bytes": copied, "seconds": round(seconds, 1),
                     "missing": missing, "mismatched": mismatched},
            host_id=host.host_id, lease_id=host.lease_id,
        )
        if mismatched:
            self.events.record(
                "volume_mismatch",
                f"{host.host_id}: {mismatched} file(s) in the model volume at {volume.location} did not match the "
                "hub; it downloaded them instead", numbers={**where, "mismatched": mismatched},
                host_id=host.host_id, lease_id=host.lease_id)
        # A file that did not match, or a volume holding none of the build, is not to be steered to
        # again: the next host there fills it afresh (the reviews' finding — a poisoned volume
        # must not keep drawing hosts to its data center).
        if (mismatched or (files == 0 and missing)) and volume.state == "ready":
            self.workload_store.volume_state(volume.volume_id, "stale")
            self.events.record(
                "volume_stale",
                f"model volume {volume.volume_id} at {volume.location} holds nothing of the hub's current build of "
                f"{', '.join(host.models)}; the next host there fills it", numbers=where,
                host_id=host.host_id, lease_id=host.lease_id)

    async def models_from_sibling_pending(self, host: RentedHost) -> bool:
        """Is a copy of this host's models from a ready sibling still running? (D116)

        Started the first time a new workload host is prepared, where a sibling holds the same
        builds; the host's own fetch waits for it, then finds the files already there. A copy
        that fails or takes too long falls through to the hub, said in the log. False when there
        is nothing to wait for."""
        if host.workload is None or host.models_source == "volume" or host.copy_state in ("done", "failed", "none"):
            return False
        if ("sibling" not in self._sources() or not self.provider_for(host).capabilities.copies
                or not self._models_dir(host)):
            host.copy_state = "none"
            return False
        if host.copy_task is None:
            sibling = next(
                (other for other in self.hosts_of(host.workload)
                 if other is not host and other.state == "ready" and other.builds == host.builds
                 and other.connection_name == host.connection_name),
                None,
            )
            if sibling is None:
                host.copy_state = "none"
                return False
            host.copy_state, host.copy_started_at = "copying", time.time()

            async def copy(source=sibling.instance, destination=host.instance) -> None:
                # The provider is asked only once the task runs: one cancelled first asks nothing.
                await asyncio.wait_for(
                    self.provider_for(host).copy_between(source, destination, self._models_dir(host)),
                    timeout=self.config.workloads.copy_timeout_s,
                )

            host.copy_task = asyncio.create_task(copy(), name=f"gpm:copy:{host.host_id}")
            self.events.record(
                "models_copy_started",
                f"{host.host_id}: copying its models from {sibling.host_id}, which already holds them",
                numbers={"from": sibling.host_id, "workload": host.workload},
                host_id=host.host_id, lease_id=host.lease_id,
            )
            return True
        if not host.copy_task.done():
            return True
        took = time.time() - (host.copy_started_at or time.time())
        failure = None if host.copy_task.cancelled() else host.copy_task.exception()
        if isinstance(failure, (asyncio.TimeoutError, TimeoutError)):
            # Not waited for any longer, and not known to have stopped: fetching into the same
            # directory now could race it. The host is given up; the floor rents another.
            host.copy_state = "failed"
            self.events.record(
                "models_copy_failed",
                f"{host.host_id}: the copy from a sibling did not finish in "
                f"{self.config.workloads.copy_timeout_s:g}s; giving the host up rather than fetch over it",
                numbers={"seconds": round(took, 1), "workload": host.workload},
                host_id=host.host_id, lease_id=host.lease_id,
            )
            await self.destroy(host, "its models copy did not finish in time")
            return True
        if host.copy_task.cancelled() or failure is not None:
            host.copy_state = "failed"
            why = "cancelled" if failure is None else (str(failure) or type(failure).__name__)
            self.events.record(
                "models_copy_failed",
                f"{host.host_id}: the copy from a sibling did not finish ({why}); fetching from the hub",
                numbers={"seconds": round(took, 1), "workload": host.workload},
                host_id=host.host_id, lease_id=host.lease_id,
            )
            return False
        host.copy_state, host.models_source = "done", "sibling"
        self.events.record(
            "models_copied",
            f"{host.host_id}: its models were copied from a sibling in {took:.0f}s",
            numbers={"seconds": round(took, 1), "workload": host.workload},
            host_id=host.host_id, lease_id=host.lease_id,
        )
        return False

    def expected_costs(
        self, ranked: list[tuple[Offer, float]], hours: float, spec: Any,
        models: Sequence[str], builds: dict[str, str], max_all_in_hourly: Optional[float] = None,
        fixed_workers: Optional[int] = None, have: Optional[float] = None, policy: Optional[OfferPolicy] = None,
    ) -> tuple[list[workload_math.KindCost], list[str]]:
        """What each accepted offer is expected to cost a workload per worker-hour over `hours`
        (D115, workloads.md §5), cheapest first, with the line that says why. A bid's expected
        evictions come from the machine's own history where it has an hour or more of it, else
        the configured prior; each costs the time to get a replacement ready, paid and not
        serving, and this host's share of the workload's capacity meanwhile, priced at what that
        capacity costs on demand. Used by the creation plan and by every rental alike. `policy`: the
        search's, whose ceiling a bid stops at — a profile's own where it states one (D393)."""
        policy = policy or self.rented.policy_in_force
        hours = max(hours, 1e-6)
        size = self.model_set_gb(models, builds)
        record_of = self.machine_history()
        name = spec.name if spec is not None else None
        if have is None:
            have = sum(h.workers for h in self.hosts_of(name, group_key(models) if spec is not None else None)
                       if h.state != "draining")
        on_demand = [o.all_in_hourly for o, _ in ranked if not o.interruptible]
        costs = []
        for offer, _ in ranked:
            # A group of several models runs its fixed split on whatever card it is rented (D118):
            # a bigger card is not more capacity to it, only more cost.
            workers = (fixed_workers if fixed_workers is not None
                       else self.capacity_on(offer, spec, models, builds) if spec is not None
                       else self.workers_for(offer)[0])  # the shared pool: what the card runs
            if workers <= 0:
                continue  # holds the models, but not every one within its target at once
            if offer.interruptible:
                bid = price_bid(offer, self.rented.bidding, policy, max_all_in_hourly)
                hourly = bid.hourly + offer.storage_hourly
            else:
                hourly = offer.all_in_hourly
            record = record_of.get(offer.machine_id)
            rate = getattr(record, "evictions_per_hour", None)
            if rate is None:
                # The machine has no history: its connection's prior, where it has one — a bid
                # market's hosts are outbid, a spot market's reclaimed, at their own rates (D131).
                conn = self.rented.providers.get(offer.connection)
                rate = (conn.interruption_prior_per_hour
                        if conn is not None and conn.interruption_prior_per_hour is not None
                        else self.config.workloads.eviction_prior_per_hour)
            costs.append(workload_math.expected_cost(
                offer_id=offer.offer_id, machine_id=offer.machine_id, interruptible=offer.interruptible,
                connection=offer.connection, bidding=offer.bidding,
                hourly=hourly, hours=hours, workers=workers, evictions_per_hour=rate,
                ready_hours=workload_math.time_to_ready_hours(size, offer.download_mbps, self.config.workloads.engine_load_s),
                lost_capacity_hourly=offer.on_demand_hourly or (min(on_demand) if on_demand else hourly),
                share_of_workload=workers / max(1, have + workers),
                download=round(offer.download_per_gb * size, 4),
            ))
            # The machine's own record, as the score weighed it (D69): one that failed to come up
            # here, or served slowly, costs more per worker-hour than its price says; one that
            # served fast, less.
            factor, why = history_adjustment(record, self.rented.history)
            if factor != 1.0:
                cost = costs[-1]
                costs[-1] = dataclasses.replace(cost, per_worker_hour=round(cost.per_worker_hour / factor, 5),
                                                reasons=[*cost.reasons, f"its record here: {why} (x{1 / factor:.2f})"])
        return workload_math.order_by_expected_cost(costs)

    def not_in_time(self, offer: Offer, model_gb: float, hours_left: Optional[float] = None) -> Optional[str]:
        """Why a machine from this offer is not expected to be ready in time, or None: by the plan's own
        estimate (`time_to_ready_hours`), past `max_preparing_minutes` it would be given up, billed and
        never having served, and the next one rented; past the hours a workload has left (`hours_left`)
        it would never serve it. A size or a speed not known is not guessed at: only the engine's
        load is counted, and only against the hours."""
        load_s, limit = self.config.workloads.engine_load_s, self.rented.teardown.max_preparing_minutes
        known = model_gb > 0 and (offer.download_mbps or 0) > 0
        hours = workload_math.time_to_ready_hours(model_gb, offer.download_mbps, load_s) if known else load_s / 3600
        if known and hours * 60 > limit:
            for_download = limit * 60 - load_s
            return (f"time to be ready: ~{hours * 60:.0f} min to download {model_gb:g}GB at {offer.download_mbps:.0f}Mbps "
                    f"and load it, over the {limit:g} min a machine may take (rented.teardown.max_preparing_minutes)"
                    + (f"; it would need {model_gb * 8000 / for_download:.0f}Mbps" if for_download > 0 else ""))
        if hours_left is not None and hours > hours_left:
            return f"time left: ~{hours * 60:.0f} min to be ready, longer than what is left of the workload's hours"
        return None

    def in_time(self, ranked: list[tuple[Offer, float]], rejected: dict[str, list[str]], model_gb: float,
                hours_left: Optional[float] = None, copies: Callable[[Offer], bool] = lambda offer: False,
                ) -> list[tuple[Offer, float]]:
        """The accepted offers expected to be ready in time (`not_in_time`), the others added to `rejected`
        with why. `copies`: whether a machine there copies its models from one the workload keeps or
        holds, at a speed no offer says."""
        kept = []
        for offer, points in ranked:
            why = self.not_in_time(offer, 0.0 if copies(offer) else model_gb, hours_left)
            if why is None:
                kept.append((offer, points))
            else:
                rejected[offer.offer_id] = [why]
        return kept

    def copies_models(self, offer: Offer, spec: Any, builds: dict[str, str], here: dict[str, Volume]) -> bool:
        """Whether a workload's machine from this offer would copy its models rather than download them:
        from the workload's model volume (D139), or from a ready machine of its own (D116)."""
        if (self._volume_role(offer, here) or ("",))[0] == "read":
            return True
        return ("sibling" in self._sources() and self.provider_for(offer).capabilities.copies
                and any(h.state == "ready" and h.builds == builds and h.connection_name == offer.connection
                        for h in self.hosts_of(spec.name)))

    def capacity_on(self, offer: Offer, spec: Any, models: Sequence[str], builds: dict[str, str]) -> float:
        """Answers at once one host from this offer gives the workload, for pricing it per
        worker-hour: one model's measured number; for several on one host, the answers of the
        workload's own mix it holds within every target, `P / Σ p_m / w_m` (D118). Zero where
        one answer of each already fills the card."""
        per_model = self.per_model_on(offer, spec, models, builds)
        if len(models) == 1:
            return float(per_model[models[0]])
        parallel = {m: (spec.target(m).parallel if spec.target(m) else 1) for m in models}
        share = sum(parallel[m] / per_model[m] for m in models if per_model[m] > 0)
        if any(per_model[m] < 1 for m in models) or sum(1 / per_model[m] for m in models) > 1 + 1e-9:
            return 0.0
        return sum(parallel.values()) / share if share else 0.0

    def _by_rental_kind(
        self, ranked: list[tuple[Offer, float]], lease: Lease, spec: Any,
        models: Sequence[str], builds: dict[str, str], fixed_workers: Optional[int] = None,
        policy: Optional[OfferPolicy] = None,
    ) -> tuple[list[tuple[Offer, float]], list[str]]:
        """The accepted offers in the rental-kind rule's order, over the hours the lease has left."""
        ordered, why = self.expected_costs(ranked, lease.hours_left(), spec, models, builds, lease.max_all_in_hourly,
                                           fixed_workers=fixed_workers, policy=policy)
        # By id and kind: a provider may list one machine's bid and its fixed price under the same
        # id, and keyed by id alone the second overwrote the first — the rule chose a bid and the
        # pool rented the same machine on demand, at twice the price (D127).
        # And by connection: two providers may number their offers alike (D129).
        by_id = {(offer.connection, offer.offer_id, offer.interruptible): (offer, points) for offer, points in ranked}
        said = (ordered[0].connection, ordered[0].offer_id, ordered[0].interruptible) if ordered else None
        name = spec.name if spec is not None else None
        # Per group (D118): two groups choosing differently must not flip the one note.
        if self._said_kind.get((name, group_key(models))) == said:
            return [by_id[(c.connection, c.offer_id, c.interruptible)] for c in ordered], why
        self._said_kind[(name, group_key(models))] = said
        self.events.record(
            "rental_kind", why[0],
            numbers={"workload": name, "hours_left": round(lease.hours_left(), 3),
                     "candidates": [dataclasses.asdict(c) for c in ordered[:5]]},
            lease_id=lease.lease_id,
        )
        return [by_id[(c.connection, c.offer_id, c.interruptible)] for c in ordered], why

    def _price_for_create(self, offer: Offer, capped: float, lease: Lease,
                          policy: Optional[OfferPolicy] = None) -> Optional[float]:
        """What `create` is told: the bid for a bid; for a spot rental, the most the pool pays for
        the machine (its all-in ceiling less storage), which a provider that takes a maximum
        price holds it to (D132); nothing for an on-demand rental, whose price is fixed."""
        if not offer.interruptible:
            return None
        if offer.bidding:
            return capped
        ceiling, _which = all_in_ceiling(offer, policy or self.rented.policy_in_force, lease.max_all_in_hourly)
        return round(ceiling - offer.storage_hourly, 4)

    async def _past_its_timerless_hours(self, host: RentedHost) -> bool:
        """A host on a connection with no dead-man timer is ended once it has run as long as a
        lease there may (spec §7) — however its lease came to be longer: restarted from a park,
        extended, amended. Nothing on the machine could stop it billing (D129)."""
        limit = self.lease_hours_on(host.connection_name) if host.connection_name in self.providers else None
        if limit is None or host.state in ("draining", "parked") or host.hours_held < limit:
            return False
        self.events.record(
            "timerless_limit",
            f"{host.host_id} has run {host.hours_held:.2f}h on {host.connection_name}, which cannot arm a dead-man "
            f"timer; hosts there run at most {limit:g}h, so it is released",
            numbers={"hours": round(host.hours_held, 3), "limit": limit},
            host_id=host.host_id, lease_id=host.lease_id,
        )
        await self.drain(host, f"{host.connection_name} cannot arm a dead-man timer, and its {limit:g}h are up")
        return True

    async def _spot_moved(self, host: RentedHost, status: Any) -> bool:
        """A spot host whose price moved, or that the provider is about to take back (D132). Its
        spend is settled at the old price and carries on at the new; past the all-in ceiling it is
        drained and released, as no bid can bring it back under; warned of an interruption, it is
        drained at once, so what it has finishes or is sent elsewhere. True when it was drained."""
        if status.interrupting and host.state not in ("draining", "parked"):
            self.events.record(
                "interruption_warned",
                f"{host.host_id}: the provider is taking it back; draining it now",
                numbers={"machine": host.offer.machine_id},
                host_id=host.host_id, lease_id=host.lease_id,
            )
            await self.drain(host, "the provider is taking it back")
            return True
        if not host.interruptible or host.offer.bidding or status.bid_hourly is None:
            return False
        price = float(status.bid_hourly)
        if abs(price - host.bid_hourly) < 1e-9:
            return False
        was = host.bid_hourly
        host.settle()
        host.bid_hourly = price
        lease = self.leases.get(host.lease_id)
        ceiling, which = all_in_ceiling(host.offer, self.policy_of_host(host),
                                        lease.max_all_in_hourly if lease is not None else None)
        over = price + host.offer.storage_hourly > ceiling
        self.events.record(
            "spot_price_moved",
            f"{host.host_id}'s spot price moved from ${was:.3f}/h to ${price:.3f}/h"
            + (f", past {which} (${ceiling:.3f}/h all-in); releasing it" if over else ""),
            numbers={"machine": host.offer.machine_id, "was": was, "now": price, "ceiling": ceiling},
            host_id=host.host_id, lease_id=host.lease_id,
        )
        if over and host.state not in ("draining", "parked"):
            await self.drain(host, f"its spot price passed {which}")
            return True
        refused = self._refuse_rebid(host, price, lease) if lease is not None else None
        if refused is not None and host.state not in ("draining", "parked"):
            # The same test a re-bid passes (D45): the burn cap and what the lease has left.
            self.events.record("spot_price_refused", f"{host.host_id}: at its new spot price, {refused}; releasing it",
                               numbers={"machine": host.offer.machine_id, "now": price},
                               host_id=host.host_id, lease_id=host.lease_id)
            await self.drain(host, f"at its new spot price, {refused}")
            return True
        return False

    def _cap_bid(self, bid: float, lease: Lease, offer: Offer, policy: Optional[OfferPolicy] = None) -> Optional[float]:
        """The supervisor's own clamp, applied after the strategy returns — a faulty or
        hostile strategy cannot spend past the ceilings. The ceiling is all-in (D108): a bid
        may rise to it less the storage the host is billed beside the bid; a fixed price is
        all-in already. `policy`: the one the machine is held to, its profile's (D393)."""
        all_in, _which = all_in_ceiling(offer, policy or self.rented.policy_in_force, lease.max_all_in_hourly)
        ceiling = all_in - offer.storage_hourly if offer.interruptible else all_in
        if bid > ceiling:
            self.events.record(
                "bid_clamped",
                f"a strategy returned ${bid:.3f}/h, above the ${ceiling:.3f} ceiling; clamped",
                numbers={"returned": bid, "ceiling": ceiling},
                lease_id=lease.lease_id,
            )
            bid = ceiling
        return bid if bid > 0 else None

    # --- tear down ---

    async def tear_down(
        self,
        open_leases: list[Lease],
        idle_seconds: dict[str, float],
        ready_workers_higher_tiers: int = 0,
        workload: Optional[str] = None,
        group: Optional[tuple[str, ...]] = None,
        load: Optional[Load] = None,
    ) -> None:
        unit = self.unit(workload, group)
        live = [h for h in self.hosts_of(workload, unit.group) if h.state != "parked"]
        if not live:
            unit.overflow_gone_since = None
            return
        lease = self.lease_of(open_leases, workload)
        spec = self.group_spec(workload, unit.group)
        now = time.time()

        # A host that is not ready yet is neither idle nor surplus: it is capacity on its
        # way, and billing while it comes. It is only given up on when it takes too long.
        # Only a host actually on its way counts: one that is draining is finishing its work
        # and ends when that is done (found live: a host drained at its lease's end was taken
        # for one "never ready", destroyed a second later with four answers in flight, and its
        # good machine avoided for an hour).
        preparing = [h for h in live if h.state in ("scheduling", "preparing")]
        ready = [h for h in live if h.state == "ready"]
        for host in preparing:
            since = host.preparing_since or host.created_at
            starting_for = (now - since) / 60
            if host.engine_seen_at is None and starting_for >= self.rented.teardown.max_starting_minutes:
                # Stuck before it ever served anything: the provider is still scheduling or
                # starting it. Waiting the full preparing window would bill three times as long.
                self.avoid(host.offer.machine_id, "never started")
                self.image_tracker.outcome(host.image, served=False)  # a release on trial counts it (D177)
                said = await self.why_it_never_started(host)
                self.events.record(
                    "host_stuck_starting",
                    f"{host.host_id} has not started after {starting_for:.0f} minutes "
                    f"(limit {self.rented.teardown.max_starting_minutes:g}); giving it up"
                    + (f". Its own boot output says: {said}" if said else ""),
                    numbers={"minutes": round(starting_for, 1), "machine": host.offer.machine_id},
                    host_id=host.host_id, lease_id=host.lease_id,
                )
                await self.destroy(host, f"never started within {self.rented.teardown.max_starting_minutes:g} minutes",
                                   failed_preparing=self.given_up_unready(host))
                continue
            if (now - since) / 60 >= self.rented.teardown.max_preparing_minutes:
                self.avoid(host.offer.machine_id, "never became ready")
                if host.engine_seen_at is None:
                    self.image_tracker.outcome(host.image, served=False)
                await self.destroy(
                    host,
                    f"not ready after {self.rented.teardown.max_preparing_minutes:g} minutes",
                    failed_preparing=self.given_up_unready(host),
                )

        wanted = self.group_ceiling(lease, workload, unit.group) if lease else 0
        if any(h.burst for h in ready) and load is not None:
            # While it holds burst hosts, what its load wants decides what is surplus — never
            # less than its base (D165). Measured against the base alone, every burst host
            # would be surplus while the burst it was bought for still runs.
            wanted = max(wanted, load.wanted(self.rented.dynamic.target_utilisation))
        covered = ready_workers_higher_tiers + sum(h.workers for h in ready)
        if lease is not None and covered >= wanted and wanted > 0:
            unit.overflow_gone_since = unit.overflow_gone_since or now
        else:
            unit.overflow_gone_since = None
        gone_for = (now - unit.overflow_gone_since) if unit.overflow_gone_since else 0.0

        views = [
            HostView(
                host_id=h.host_id,
                priority=20,
                busy_workers=0,
                total_workers=h.workers,
                idle_seconds=idle_seconds.get(h.host_id, 0.0),
                bid_hourly=h.bid_hourly,
                machine_id=h.offer.machine_id,
                hours_held=h.hours_held,
            )
            # Burst hosts go first: while it holds one, no base host is surplus (D165).
            for h in ([b for b in ready if b.burst] or ready)
        ]
        # "Overflow gone" is only surplus if demand stays covered *without* the host being
        # reaped, and only once it has stayed gone for the scale-down window.
        surplus_workers = covered - wanted
        # Only surplus if losing *any* ready host would still cover demand — with hosts of
        # different sizes, the largest is the one to measure against.
        largest = max((h.workers for h in ready), default=self.rented.workers)
        overflow_gone = gone_for >= self.rented.scale.scale_down_after_s and surplus_workers >= largest
        demand = Demand(
            wanted_workers=wanted,
            ready_workers_higher_tiers=ready_workers_higher_tiers,
            rented_workers=sum(h.workers for h in ready),
            overflow_age_s=0.0 if overflow_gone else 1.0,
        )
        held = {
            h.host_id for h in live if h.hold_until is not None and h.hold_until > now
        }
        reaped_for_overflow = 0
        # One that serves without a model of its own goes before one that has them all (D395): the
        # other way round, another would be rented for that model again.
        goes_first = {h.host_id for h in ready if self.short_of_a_model(h) and not self.alone_serving(h)}
        for action in decide_teardown(
            views, demand, self._lease_view(lease) if lease else None, self.rented.teardown, lease is not None
        ):
            host = self.hosts.get(action.host_id)
            if host is None or host.released:
                continue
            if (spec is not None and lease is not None and not host.burst
                    and (len([h for h in ready if not h.burst]) <= spec.hosts_at_start
                         or (self._of_kind_in_force(host) and len(
                             [h for h in ready if not h.burst and self._of_kind_in_force(h)]) <= spec.hosts_at_start))):
                # A workload keeps the hosts it starts with for its whole lease: they were
                # reserved for the run, and reaping one only rents it again next pass (D115). While
                # a steady switch hands over (S19 5b), those of the kind in force are the ones kept.
                continue
            idle = action.reasons[0].startswith("idle")
            if "overflow" in action.reasons[0] and goes_first and host.host_id not in goes_first:
                continue
            alone = self.alone_serving(host)
            if alone and "overflow" in action.reasons[0]:
                # The only machine serving a model no machine of the operator's in service holds
                # (D315): the pool-wide overflow says nothing of that model, so it is not surplus.
                # Unused, it goes by D64's limits, and the model's next request rents a machine back.
                if host.host_id not in self._said_kept_alone:
                    self._said_kept_alone.add(host.host_id)
                    self.events.record(
                        "teardown_declined",
                        f"{host.host_id}: kept — the only machine serving {', '.join(alone)}, which no machine "
                        "of the operator's in service holds; it goes once unused",
                        numbers={"models": alone},
                        host_id=host.host_id,
                    )
                continue
            if self.last_host_serving(host, but_not=self.only_rented if host.workload is None else frozenset()):
                # Taking it would leave a model with nowhere to go, and every request for it
                # would be refused until another machine was bought and prepared — minutes at
                # best (D95). A host doing nothing is cheaper than a model that cannot be
                # served at all; the lease's caps still bound what this costs. Not for a model
                # only a rented machine serves: its next request rents one (D315) — but the host
                # is still kept for any other model of it that it alone serves.
                self.events.record(
                    "teardown_declined",
                    f"{host.host_id}: kept — the only host serving {', '.join(host.models)}",
                    host_id=host.host_id,
                )
                continue
            if action.host_id in held and not idle:
                continue  # prepared and inside its hold: not surplus yet. Unused is another matter (D64)
            if idle:
                unit.idle_gate = True
            if "overflow" in action.reasons[0]:
                if reaped_for_overflow >= 1:
                    continue  # one host at a time (spec §9)
                reaped_for_overflow += 1
            if action.action == "park" and self.provider_for(host).capabilities.parkable:
                if idle:
                    host.idle_since = now - idle_seconds.get(host.host_id, 0.0)
                await self.park(host, "; ".join(action.reasons))
            elif action.action == "park" and idle:
                continue  # cannot be paused here: it runs on until the destroy limit
            else:
                await self.destroy(host, "; ".join(action.reasons))

    async def down_all(self, reason: str = "gpm down --all") -> list[str]:
        """The panic button: destroy everything rented, now, verified — and close every open
        lease, so nothing is rented straight back (spec §9)."""
        released = []
        for lease in self.leases.open_leases():
            self.leases.close(lease.lease_id, reason)
        for host in list(self.hosts.values()):
            if host.released:
                continue
            await self.destroy(host, reason)
            released.append(host.host_id)
        return released

    async def park(self, host: RentedHost, reason: str) -> None:
        if self._models_kept(host):
            # Its models are on its workload's volume, so a stopped host would keep nothing the
            # next host lacks, and would bill for it (D139).
            await self.destroy(host, f"{reason}; released rather than parked: its models are kept on its model volume")
            return
        slowed = self.put_aside_for_its_card(host)
        if slowed is not None:
            await self.destroy(host, f"{reason}; released rather than parked: {slowed}")  # (D396)
            return
        try:
            await self.provider_for(host).stop(host.instance)
        except ProviderError as exc:
            log.warning("park of %s failed: %s", host.host_id, exc)
            return
        host.settle()  # what it cost running, before it bills only its disk
        host.state = "parked"
        host.parked_at = time.time()
        parked_hourly = host.offer.parked_hourly
        break_even_hours = host.refetch_cost() / parked_hourly if parked_hourly else None
        self.events.record(
            "parked",
            f"{host.host_id} parked: {reason}",
            numbers={
                "storage_hourly": parked_hourly,
                "download_cost": host.download_cost,
                "break_even_hours": break_even_hours,
            },
            host_id=host.host_id,
            lease_id=host.lease_id,
        )

    async def destroy(self, host: RentedHost, reason: str, failed_preparing: Optional[str] = None) -> None:
        """Release the machine, once its provider no longer lists it. `failed_preparing`: it never
        served, released for a failure its agent or engine said in these words — counted for the
        demand it was rented for once it is gone (`preparation_failed`, D313)."""
        self.record_download(host, "when it was released")  # whatever it was released for
        if host.copy_task is not None and not host.copy_task.done():
            host.copy_task.cancel()  # a copy to a host that is going is work for nobody
        # One not serving when it is given up had already lost its clip, and that run counts.
        served = host.state in ("ready", "draining")
        ok = await self._destroy_instance(host.instance, reason, host.connection_name)
        if ok or host.state != "ready":  # one still up and published ready keeps its clip until it is gone
            self._taken_from_its_job(host, no_fault=served)
        if ok:
            released_at = time.time()
            estimated = host.estimate(released_at)  # at the rate it billed: a parked one's, its disk's
            host.released = True
            host.state = "released"
            self.hosts.pop(host.host_id, None)
            await self.close_tunnel(host.host_id)
            self.events.record(
                "released",
                f"{host.host_id} destroyed and verified: {reason}",
                numbers={"estimated_spend": estimated},
                host_id=host.host_id,
                lease_id=host.lease_id,
            )
            if failed_preparing:
                self.preparation_failed(host, failed_preparing)
            self._end_prepare_lease(host, reason)
            self._after_release(host, estimated, released_at)

    def _end_prepare_lease(self, host: RentedHost, why: str) -> None:
        """A prepare lease exists to get *one* host ready; when that host is gone, so is the
        lease (D47).

        Left open, it is still spending authority, and its workers still count as demand — so
        the pool may rent a replacement nobody asked for, quite possibly on the machine that
        just failed. Found live: four prepare leases outlived their hosts tonight, one by 18
        minutes, each until the operator closed it by hand. An overflow lease is a different
        thing — standing demand, deliberately kept open after an eviction so capacity is
        recovered — and is left alone.
        """
        if not host.prepared:
            return
        if any(h.lease_id == host.lease_id and not h.released for h in self.hosts.values()):
            return
        lease = self.leases.get(host.lease_id)
        if lease is None or not lease.is_open:
            return  # already closed, and its reason (a cap, an expiry) is the one to keep
        self.leases.close(host.lease_id, f"its host {host.host_id} is gone: {why}")
        self.events.record(
            "lease_closed",
            f"{host.lease_id} closed with its prepared host {host.host_id} ({why}); prepare "
            "again for another — nothing is rented in its place",
            host_id=host.host_id,
            lease_id=host.lease_id,
        )

    def _ended(self, connection: Optional[str], instance: Instance, ended: bool) -> None:
        """Keep, by connection, what could not be ended yet: `unended_refusal` rents nothing beside it."""
        named = connection or self.legacy_connection
        held = self._unended.setdefault(self.resolve(named) or named, set())
        (held.discard if ended else held.add)(instance.instance_id)

    def unended_refusal(self, connection: str) -> Optional[str]:
        """Why nothing new is rented on this connection while a machine the pool has given up there
        still bills, or None (D392): a stray is no host of the pool's, so no cap counts it, and a
        provider that ends nothing would be handed one more every pass. A host the pool still means
        to keep is not one: its own caps count it. Lifts once the provider no longer lists it."""
        kept = {h.instance.instance_id for h in self.hosts.values()
                if h.must_end is None and h.state != "draining" and self.resolve(h.connection_name) == connection}
        left = sorted(self._unended.get(connection, set()) - kept)
        if not left:
            self._said_unended = {said for said in self._said_unended if said[0] != connection}
            return None
        named = ", ".join(left[:3]) + (f" and {len(left) - 3} more" if len(left) > 3 else "")
        return (f"{connection} has not ended {len(left)} machine(s) the pool has given up ({named}): nothing new is "
                "rented there until they are gone")

    def _say_unended(self, connection: str, refusal: str, lease: Lease) -> None:
        """Said once to each lease it holds back, until it lifts."""
        if (connection, lease.lease_id) not in self._said_unended:
            self._said_unended.add((connection, lease.lease_id))
            self.events.record("rent_refused", refusal, lease_id=lease.lease_id,
                               numbers={"connection": connection, "unended": len(self._unended.get(connection, ()))})

    async def _destroy_instance(self, instance: Instance, reason: str, connection: Optional[str] = None) -> bool:
        """End it, and keep whether that is proved (`unended_refusal`)."""
        ended = await self._destroy_and_verify(instance, connection)
        self._ended(connection, instance, ended)
        return ended

    async def _destroy_and_verify(self, instance: Instance, connection: Optional[str] = None) -> bool:
        """A release counts only once the provider's listing no longer shows it."""
        try:
            provider = self.provider_for(connection or self.legacy_connection)
            await provider.destroy(instance)
        except ProviderError as exc:
            log.warning("destroy of %s failed (%s); will retry next pass", instance.instance_id, exc)
            self.events.record(
                "destroy_failed",
                f"destroy of {instance.instance_id} failed: {exc}",
                numbers={"instance": instance.instance_id},
            )
            return False
        try:
            remaining = await provider.list_instances(self.label_prefix)
        except ProviderError:
            return False
        if any(i.instance_id == instance.instance_id for i in remaining):
            self.events.record(
                "destroy_unverified",
                f"{instance.instance_id} still listed after destroy; retrying next pass",
                numbers={"instance": instance.instance_id},
            )
            return False
        return True

    # --- helpers ---

    #: Which listings each choice searches: (interruptible, on_demand).
    _KINDS = SEARCH_KINDS

    def not_searched(self, name: str, bids: bool, fixed: bool, kinds: Optional[str] = None) -> Optional[str]:
        """Why a search for these listings does not ask this connection — its provider, by what it
        declares, sells none of them — or None (D317)."""
        provider = self.providers.get(name)
        if provider is None:
            return None
        return not_searched_why(listings_sold(getattr(provider, "capabilities", None)), bids, fixed, kinds,
                                self.rented.mode)

    def platform_not_sold(self, name: str, platforms: Optional[Sequence[str]]) -> Optional[str]:
        """Why a search for a machine of these platforms does not ask this connection — its provider,
        by what it declares, rents none of them — or None (D328, D317's rule)."""
        provider = self.providers.get(name)
        if provider is None:
            return None
        return platform_not_sold_why(platforms_sold(getattr(provider, "capabilities", None)), platforms)

    async def search_platforms(
        self, platforms: Sequence[str], skipped: Mapping[str, str],
        search: Callable[[str], Awaitable["PlatformSearch"]],
        connections: Optional[Sequence[str]] = None,
        settled: Optional[Callable[["PlatformSearch"], tuple[bool, str]]] = None,
    ) -> tuple[Optional["PlatformSearch"], list[dict[str, Any]]]:
        """Search the market for a machine of each platform in turn, within one pass (D328):
        the first, and each next only where the search before found no offer that passes — and was
        answered: a market that could not be asked says nothing of the platform, and the next search
        would fail alike. A provider's search quota (D121) is spent on a second platform only where
        the first found nothing, and a provider that rents none of a platform is not asked for it
        (`platform_not_sold`): where none of those searched (`connections`, else every one the pool
        searches) rents one, a next platform is not searched at all, and the search before stays
        the one said. `settled`: whether a search ends the pass, and why it does or does not — by
        default, whether an offer of it passed (`offers_passed`); the why becomes the next
        platform's. Returns the last search, and a line per platform — searched or not, and why —
        for the market view, the plan and the events."""
        lines: list[dict[str, Any]] = []
        last: Optional[PlatformSearch] = None
        names = list(connections) if connections is not None else self.searchable()
        settled = settled or offers_passed
        why = "the first its builds run on that the lists leave"
        for platform in platforms:
            if last is not None:
                ends, why = settled(last)
                if ends:
                    lines.append({"platform": platform, "searched": False, "after_a_pass": True, "why": why})
                    continue
            error = getattr(last.found, "error", None) if last is not None else None
            if last is not None and error:
                lines.append({"platform": platform, "searched": False,
                              "why": f"the market could not be asked for {last.platform} machines: {error}"})
                continue
            unsold = {name: self.platform_not_sold(name, [platform]) for name in names}
            if last is not None and names and all(unsold.values()):
                lines.append({"platform": platform, "searched": False,
                              "why": "; ".join(f"{name} {said}" for name, said in unsold.items())})
                continue
            last = await search(platform)
            lines.append({"platform": platform, "searched": True, "why": why,
                          "asked": bool(getattr(last.found, "asked", False)),
                          "seen": len(last.offers), "passed": len(last.ranked)})
        lines += [{"platform": platform, "searched": False, "why": why} for platform, why in skipped.items()]
        return last, lines

    def kinds_rented_for(self, workload: Optional[str], burst: bool = False) -> Optional[str]:
        """The listings a demand's rental asks for: a workload's burst's kind where its serving
        plan names one, else the kind its steady rents now; None for the shared lease's, which
        the pool's `rented.mode` decides (D55, D115)."""
        if workload is None:
            return None
        return (self.burst_kind_of(workload) if burst else None) or {
            "on_demand": "on_demand", "interruptible": "interruptible"}.get(self.kind_in_force(workload), "both")

    def query_for(self, policy: Optional[OfferPolicy], bids: bool, fixed: bool,
                  held_to: Optional[OfferPolicy] = None) -> OfferQuery:
        """The provider's query for a search: the listings asked for, and — with a policy — every
        filter of it that a provider can apply without hiding an offer the pool would take (D123).
        Without one, the machine a host is on is looked for, `held_to` the host's own (D393)."""
        if policy is None:
            broad = held_to or self.rented.policy_in_force
            return OfferQuery(verified_only=broad.verified_only, min_gpus=broad.gpus_multiple_of,
                              interruptible=bids, on_demand=fixed)
        return OfferQuery(
            verified_only=policy.verified_only,
            min_gpus=policy.gpus_multiple_of,
            min_gpu_memory_gb=policy.min_gpu_memory_gb,
            min_disk_gb=policy.min_disk_gb,
            max_all_in_hourly=policy.max_all_in_hourly,
            min_download_mbps=policy.min_download_mbps,
            max_download_per_gb=policy.max_download_per_gb,
            min_reliability=policy.min_reliability,
            exclude_hardware=tuple(policy.exclude_hardware),
            avoid_machines=tuple(policy.avoid_machines),
            interruptible=bids,
            on_demand=fixed,
            max_gpus=policy.max_gpus,
            whole_cards=policy.whole_cards,
            min_compute_capability=policy.min_compute_capability,
            # The policy's floor, or the CUDA a machine is placed at for its image (D339),
            # whichever is higher: a provider that places by CUDA scopes its offers to it and says
            # it; one that reports each machine's driver leaves it to the pool.
            min_cuda_version=_higher_cuda(policy.min_cuda_version, policy.placement_cuda_version),
            min_ram_gb=policy.min_ram_gb,
            # The cards' platform (D303): a provider may leave the others out at the source — one
            # that counts a search's rows against a quota (D121) spends none on rows the pool
            # refuses — and the pool checks it again on every offer returned, a provider that
            # ignores it included.
            accelerators=tuple(policy.accelerators) if policy.accelerators is not None else None,
            # Where the machine may be (D392), the European Union as its member states.
            allowed_countries=expanded(policy.allowed_countries) if policy.allowed_countries is not None else None,
            excluded_countries=expanded(policy.excluded_countries) if policy.excluded_countries is not None else None,
        )

    # --- the provider's daily search quota (D121) ---

    async def _counted(self, search: Any, connection: Optional[str] = None) -> Any:
        """Run a search, then add what it returned to the day's count — refused or not."""
        try:
            return await search
        finally:
            self.note_search_usage(connection)

    @staticmethod
    def _utc_day(now: float) -> str:
        return time.strftime("%Y-%m-%d", time.gmtime(now))

    def note_search_usage(self, connection: Optional[str] = None) -> None:
        """Take the rows the provider counted since last asked, and its last refusal, into the
        day's row. A provider without a search quota has nothing to take."""
        connection = connection or self.connection
        take = getattr(self.providers.get(connection), "take_search_usage", None)
        if take is None:
            return
        usage = take()
        refusal = usage.get("refusal")
        if not usage.get("rows") and refusal is None:
            return
        now = time.time()
        day = self._utc_day(now)
        db = self.events.db
        key = (connection, day)
        db.execute("INSERT INTO provider_search_usage (connection, day, rows, updated_at) VALUES (?, ?, 0, ?) "
                   "ON CONFLICT(connection, day) DO NOTHING", (*key, now))
        db.execute("UPDATE provider_search_usage SET rows = rows + ?, quota = ?, updated_at = ? "
                   "WHERE connection = ? AND day = ?", (int(usage.get("rows") or 0), usage.get("limit"), now, *key))
        if refusal is not None:
            # The provider's own count beats ours: other tools on the same key spend it too.
            spent = int(refusal["limit"]) - int(refusal.get("remaining") or 0)
            db.execute(
                "UPDATE provider_search_usage SET rows = MAX(rows, ?), quota = ?, exhausted_at = ?, resets_at = ? "
                "WHERE connection = ? AND day = ?",
                (spent, int(refusal["limit"]), refusal["at"], refusal["at"] + float(refusal.get("retry_after_s") or 0), *key),
            )

    def search_quota(self, connection: Optional[str] = None) -> Optional[dict]:
        """Today's use of the provider's search quota, for the console: what the pool's own
        searches returned (other tools on the same key are not seen until the provider refuses),
        the quota, and when it resets. None for a provider without one."""
        connection = connection or self.connection
        limit = getattr(self.providers.get(connection), "daily_search_rows", None)
        if limit is None:
            return None
        now = time.time()
        rows = self.events.db.query("SELECT * FROM provider_search_usage WHERE connection = ? AND day = ?",
                                    (connection, self._utc_day(now)))
        row = rows[0] if rows else None
        quota = int((row["quota"] if row and row["quota"] else None) or limit)
        used = int(row["rows"]) if row else 0
        midnight = (int(now // 86400) + 1) * 86400
        exhausted = bool(row and row["exhausted_at"] and (row["resets_at"] or midnight) > now)
        return {
            "used": min(used, quota) if not exhausted else quota,
            "limit": quota,
            "remaining": 0 if exhausted else max(0, quota - used),
            "exhausted": exhausted,
            "resets_at": (row["resets_at"] if row and row["resets_at"] else None) or midnight,
            "source": "provider" if exhausted else "counted",
        }

    async def _offers(self, policy: Optional[OfferPolicy] = None, kinds: Optional[str] = None,
                      connections: Optional[Sequence[str]] = None, fresh: bool = False,
                      held_to: Optional[OfferPolicy] = None) -> "Found":
        """Ask the market — every enabled connection at once, or the ones named — then filter here.

        The same question asked of the same connection within `offer_reuse_s` is answered from
        its last search (D206); `fresh` asks the provider regardless — for a price the pool is
        about to bid on, such as winning back the machine a host was just outbid on.

        With a `policy`, the filters it implies are also asked of each provider (D123): every
        offer a search returns counts against the provider's daily quota, so what the pool would
        only throw away is better never returned. The pool still applies every filter itself,
        and what it says was rejected, and why, is what came back. Without a policy — finding the
        very machine a host is on, to re-bid or restart it — the market is asked broadly, as a
        machine already held need not pass today's search; `held_to` is then that host's policy.

        Each connection has its own back-off, quota and errors (D129): one that refuses or fails
        leaves the others' offers standing, and says why in `searching`."""
        asked = [n for n in (connections if connections is not None else self.searchable()) if n in self.providers]
        # The pool's mode decides what it rents *by itself*. One request — a preview, or an
        # operator preparing a particular host — may name its own (D55).
        bids, fixed = self._KINDS[kinds or self.rented.mode]
        # A provider that sells none of the listings asked for is not asked (D317): it could only
        # answer nothing, and an empty answer reads as no stock. Why is said in its place.
        # Nor one that rents none of the platform searched for (D328), by the same rule.
        searched_for = policy.accelerators if policy is not None else None
        not_asked = {name: why for name in asked
                     if (why := self.not_searched(name, bids, fixed, kinds)
                         or self.platform_not_sold(name, searched_for)) is not None}
        none_asked = bool(not_asked) and len(not_asked) == len(asked)
        asked = [n for n in asked if n not in not_asked]
        names = []
        for name in asked:
            blocked = self.unreachable(name)
            if blocked is None:
                names.append(name)
                continue
            # Not asked: whatever it offers could not be reached (D210). Said where a provider's
            # error is, and nothing it answered before is handed out once a key is set.
            state = self.searching.setdefault(name, SearchState())
            state.error = blocked
            state.kept.clear()
        query = self.query_for(policy, bids, fixed, held_to)
        filters = describe_query(query)
        self.last_query_filters = filters
        searched: list[str] = []
        found = await asyncio.gather(*(self._search_one(name, query, fresh, searched) for name in names))
        failed = [n for n in asked if self.searching[n].error]
        if asked and len(failed) == len(asked):
            # Nobody answered: an empty list here is indistinguishable from a market with
            # nothing in it, and "0 offers seen" is a very different thing to tell an operator
            # than "the provider would not answer" (D44).
            self.last_offer_error = (self.searching[asked[0]].error if len(asked) == 1
                                     else "; ".join(f"{n}: {self.searching[n].error}" for n in failed))
        else:
            self.last_offer_error = None
        # Priced for the disk the host would be rented with, so the all-in the filters and
        # the bid compare is what it would be billed (D108).
        disk_gb = (policy or held_to or self.rented.policy_in_force).min_disk_gb
        # Judged by the download speed measured, not the one advertised (D208).
        return Found((self.with_measured_download(dataclasses.replace(offer.priced_for(disk_gb), connection=name))
                      for name, offers in zip(names, found, strict=True) for offer in offers), asked=bool(searched),
                     not_asked=not_asked, none_asked=none_asked, failed=failed, error=self.last_offer_error,
                     filters=filters)

    async def _search_one(self, name: str, query: OfferQuery, fresh: bool = False,
                          asked: Optional[list[str]] = None) -> list[Offer]:
        state = self.searching.setdefault(name, SearchState())
        now = time.monotonic()
        platform = tuple(query.accelerators) if query.accelerators is not None else None
        if not fresh and platform in state.kept:
            at, question, answer = state.kept[platform]
            if question == query and now - at < self.offer_reuse_s:
                if asked is not None:
                    asked.append(name)  # the market's own answer, from a moment ago (D206)
                return list(answer)
        if now < state.retry_at:
            # The reason is the provider's, said once; only the remaining wait moves. Nesting
            # this produced "… — not asking again for 60s — not asking again for 44s" live.
            state.error = f"{state.refusal or 'the provider refused'} — not asking again for {state.retry_at - now:.0f}s"
            return []
        # Asked again: whatever this search answers replaces what was kept for its platform — and a
        # failure, everything kept, so a kept answer is never handed out beside the error of a later
        # search.
        state.kept.pop(platform, None)
        if asked is not None:
            asked.append(name)
        try:
            offers = await self._counted(self.providers[name].search_offers(query), name)
        except ProviderRateLimited as exc:
            # Asking again on the next pass is what earned the refusal: wait a minute instead, and
            # again after every refusal (D44, D119 — a flat minute, the owner's choice: no longer
            # doubling to fifteen).
            state.backoff_s = OFFER_RATE_LIMIT_WAIT_S
            state.retry_at = now + state.backoff_s
            log.warning("%s's offer search rate limited; not asking again for %.0fs", name, state.backoff_s)
            state.refusal = str(exc)
            state.error = f"{exc} — not asking again for {state.backoff_s:.0f}s"
            state.kept.clear()
            return []
        except ProviderError as exc:
            log.warning("%s's offer search failed: %s", name, exc)
            state.error = str(exc)
            state.kept.clear()
            return []
        except Exception as exc:  # noqa: BLE001 - a plug-in's bug must not take the other providers' offers with it
            log.exception("%s's offer search raised", name)
            state.error = f"the provider plug-in failed: {type(exc).__name__}: {exc}"
            state.kept.clear()
            return []
        state.backoff_s, state.retry_at, state.error = 0.0, 0.0, None
        if self.offer_reuse_s > 0:
            state.kept[platform] = (now, query, list(offers))
        return offers

    def forget_offers(self, name: str) -> None:
        """What was found on this connection no longer stands (D206): a rental was just tried
        there, so the offer it took — or found gone — is not offered again from memory."""
        state = self.searching.get(name)
        if state is not None:
            state.kept.clear()  # every platform's: the offer was one of them

    def _lease_view(self, lease: Optional[Lease]) -> Optional[LeaseView]:
        if lease is None:
            return None
        return LeaseView(
            lease_id=lease.lease_id,
            allow_rent=lease.allow_rent,
            hours_left=lease.hours_left(),
            # The strategies read whether any is left, the same on every connection (D318).
            dollars_left=self.budget_left(lease),
            max_all_in_hourly=lease.max_all_in_hourly,
        )
