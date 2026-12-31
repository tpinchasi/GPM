"""The provider plug-in interface.

docs/spec/plugin-interfaces.md §1. A provider is an **HTTP API client** with typed errors,
timeouts and retries — never a wrapper around a command-line tool, because output formats churn
between versions, errors arrive as prose, and none of that is acceptable in an unattended
service that spends money.

A provider states what it can do; the pool adapts rather than assumes.
"""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar, Iterable, Optional, Protocol, runtime_checkable


class ProviderError(Exception):
    """Base for everything a provider raises. Never a bare HTTP error."""


class ProviderAuthError(ProviderError):
    """The account credential was refused."""


class ProviderRateLimited(ProviderError):
    """Back off and try the next pass."""


class ProviderUnavailable(ProviderError):
    """The provider's API is not answering."""


class OfferGone(ProviderError):
    """The offer disappeared between search and create — normal in a live market.

    `response` is the provider's own answer where it gave one (its credential taken out by the
    plug-in, credential-named fields redacted by the pool before it is written down), so a refusal
    is read later in its own terms, as a lost bid's is.
    """

    def __init__(self, message: str, response: Any = None):
        super().__init__(message)
        self.response = response


class LandedElsewhere(OfferGone):
    """The provider placed the machine in another country than its offer said, or does not say where
    (D392), and the plug-in has destroyed it — or, `still_there`, could not: the pool ends it by its
    label, as anything a failed create leaves. The pool does not ask for the like again for a while.

    `instance` is the machine that was made: what it cost is read and charged to its lease (D323)."""

    def __init__(self, message: str, response: Any = None, instance: Optional["Instance"] = None,
                 still_there: bool = False):
        super().__init__(message, response)
        self.instance = instance
        self.still_there = still_there


def answer_of(response: Any, quiet: Any = None) -> Any:
    """A provider's answer as data to keep beside a refusal: its JSON where it is JSON, else its
    first kilobyte of text — every string passed through `quiet`, the plug-in's own removal of
    its credential, should the answer echo it."""
    try:
        data: Any = response.json()
    except Exception:  # noqa: BLE001 — not JSON: kept as the text it was, its first kilobyte
        text = getattr(response, "text", "") or ""
        # Quieted whole, then cut: a credential echoed across the cut would keep its first part.
        return (quiet(text) if quiet is not None else text)[:1024]

    def clean(value: Any) -> Any:
        if isinstance(value, str):
            return quiet(value) if quiet is not None else value
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value

    return clean(data)


#: The accelerator platform a card maker's cards run (D301), by the maker as a provider names it —
#: `Offer.accelerator`. A maker not here is not guessed.
ACCELERATOR_OF_MAKER = {"nvidia": "cuda", "amd": "rocm"}


def accelerator_of(maker: Any) -> Optional[str]:
    """The accelerator platform of a card maker's name ("NVIDIA", "amd"), or None for one unknown."""
    return ACCELERATOR_OF_MAKER.get(str(maker or "").strip().lower())


def makers_of(accelerators: Iterable[str]) -> list[str]:
    """The card makers whose cards run these platforms, as `ACCELERATOR_OF_MAKER` names them
    (lower case) — what a provider whose search filters by maker is asked for (D303)."""
    wanted = set(accelerators)
    return [maker for maker, platform in ACCELERATOR_OF_MAKER.items() if platform in wanted]


#: Fields of a provider's answer that are credentials, by name. Anything the pool writes down
#: from an answer — an event, a log line, a message — has these replaced first: an instance key
#: was found live in the event log, inside the answer to a bid that did not take.
CREDENTIAL_FIELD = ("key", "token", "secret", "password", "credential", "login")


def redacted(answer: Any) -> Any:
    """`answer` with every credential-named field replaced, however deep it sits."""
    if isinstance(answer, dict):
        return {
            name: ("[redacted]" if isinstance(name, str) and any(w in name.lower() for w in CREDENTIAL_FIELD)
                   else redacted(value))
            for name, value in answer.items()
        }
    if isinstance(answer, list):
        return [redacted(item) for item in answer]
    return answer


class BidLost(ProviderError):
    """The bid was placed and did not win.

    `response` is the provider's own answer, as it gave it (credentials redacted), where it gave
    one: found live, a refusal whose only recorded word was "refused" left the reason to be
    reconstructed by hand from the market afterwards. `instance_state` is what the provider said
    about the instance the attempt created, read before it was destroyed — for a bid that was
    created and did not start, the only record of why.
    """

    def __init__(self, message: str, response: Any = None, instance_state: Any = None):
        super().__init__(message)
        self.response = response
        self.instance_state = instance_state


@dataclasses.dataclass(frozen=True)
class ProviderCapabilities:
    """What this provider can do. Each absent capability removes a behaviour rather than
    silently degrading one."""

    #: Instances can be taken away — outbid, or reclaimed at a spot price (D132). Without it,
    #: every offer is on demand. Whether the pool sets the price is each offer's `bidding`.
    interruptible: bool = False
    #: An instance can be stopped with its disk kept. Without it, tear-down is always destroy.
    parkable: bool = False
    #: A stopped instance can be restarted by raising its bid.
    same_machine_rebid: bool = False
    #: An instance-scoped credential lets an instance end itself. Without it there is no
    #: dead-man timer, and the pool refuses leases longer than a short maximum.
    self_terminate: bool = False
    #: The provider says what an instance has cost. Without it, spend is estimate-only and the
    #: cap safety margin is widened.
    reports_charges: bool = False
    #: `account()`'s `credit_remaining` is the account's own balance in dollars, as the provider's
    #: API documents it (D188). With it, the pool reads it on a slow schedule and rents nothing new
    #: on this account once it would not cover an hour of what the pool runs there; without it, a
    #: figure the plug-in returns is shown but never acted on, and the operator may type one.
    reports_balance: bool = False
    price_history: bool = False
    #: A public port can be mapped to the engine. Without it, rented hosts are tunnel-only.
    direct_port_mapping: bool = False
    #: The provider will hand back an instance's own boot output. Without it, a host that
    #: never answers is given up knowing only that it never answered (D78).
    reports_instance_logs: bool = False
    #: A volume can be made with an instance and attached to a later one (D116, D139). Without
    #: it, a workload's next host always fetches.
    volumes: bool = False
    #: `create` takes `registry_login=` — a private image's registry login, passed only in the
    #: provider's own create call, never in the instance spec (D183). Without it, an image whose
    #: registry the operator saved a login for is not rented from this provider.
    private_images: bool = False
    #: How far a volume reaches (D139): `"machine"` — only a later instance on the machine it was
    #: made on — or `"data_center"` — any later instance in its data center, several at once.
    #: Unset with `volumes`: `"machine"`. Only a data-center volume is offered to the operator
    #: ("Keep models between hosts"); a machine-bound one helps only when that machine is free
    #: again, while it bills the whole time. A plug-in may state it without `volumes`, for storage
    #: the provider sells but the plug-in does not use, so the console can say why it is not offered.
    volume_reach: Optional[str] = None

    @property
    def reach(self) -> Optional[str]:
        """How far this provider's volumes reach, or None without volumes."""
        return (self.volume_reach or "machine") if self.volumes else None
    #: The provider copies a directory from one of its instances to another (D116). Without it,
    #: a new host never takes its models from a sibling.
    copies: bool = False
    #: An offer's `machine_id` names one machine, so an offer listing a machine the pool already
    #: rents is that very machine. False where it names a class — a GPU type in a cloud — that
    #: many instances share: then a live host never keeps another of its class from being rented.
    machine_ids_are_machines: bool = True
    #: The provider warns before it takes an instance away, and `status` says so (`interrupting`).
    #: With it, the pool drains the host at once (D132).
    interruption_notice: bool = False
    #: The provider puts none of the account's SSH keys on an instance, so the pool reaches one
    #: only with its own key — `rented.ssh_key`, whose public half the start-up script installs
    #: (D210). With it, the connection is refused, and never searched, while the pool has none.
    needs_pool_ssh_key: bool = False
    #: The accelerator platforms whose machines it rents, in an offer's words — `cuda` (NVIDIA's
    #: cards), `rocm` (AMD's) (D328). A search for a machine of a platform it names none of
    #: is not sent to it — it could only answer nothing, and its search may be counted against a
    #: quota (D121) — and the market view says why. None: not said, and it is asked for any platform,
    #: as every provider was before.
    accelerators: Optional[tuple[str, ...]] = None


@dataclasses.dataclass(frozen=True)
class Offer:
    """One rentable machine, carrying everything ranking and the ceilings need."""

    offer_id: str
    machine_id: str
    hardware: str
    gpus: int
    gpu_memory_gb: float
    disk_gb: float
    #: The lowest bid that currently wins this machine.
    min_bid_hourly: float
    #: The all-in hourly figure the provider quotes, including its own overheads.
    all_in_hourly: float
    on_demand_hourly: Optional[float] = None
    #: The storage inside `all_in_hourly`, per hour.
    storage_hourly: float = 0.0
    #: What each gigabyte of disk costs per hour on this machine, where the provider says —
    #: so the offer can be priced for the disk the pool will actually rent (D108).
    storage_per_gb_hourly: float = 0.0
    #: Disk the provider bills beside the disk asked for, in GB (D300): a part every machine is given
    #: on top of it — RunPod's container disk, beside the volume the disk asked for becomes. Priced
    #: with it, so the price compared is never below the price billed.
    storage_beside_gb: float = 0.0
    #: The least of the disk asked for the provider bills, in GB (D300): RunPod's volume floor.
    storage_least_gb: float = 0.0
    #: What each GB of the disk asked for costs an hour while the machine is stopped, where that is
    #: not what it costs running (D300): RunPod bills a stopped pod's volume at twice the running
    #: rate, and its container disk not at all. None: as it runs.
    parked_storage_per_gb_hourly: Optional[float] = None
    #: The storage a stopped machine bills an hour, for the disk priced; None: `storage_hourly`.
    parked_storage_hourly: Optional[float] = None
    download_per_gb: float = 0.0
    download_mbps: float = 0.0
    #: The provider's own figure, where the pool judges the offer by a measured one instead (D208):
    #: `download_mbps` then holds what was measured, and `download_basis` says on what it rests.
    advertised_download_mbps: Optional[float] = None
    download_basis: str = ""
    #: The accelerator platform its cards run (D301), in the words of the agent's facts and the
    #: catalog's platforms: `cuda` for NVIDIA's, `rocm` for AMD's (`accelerator_of`). None where the
    #: provider does not say who made them: refused wherever the pool asks for a platform — every
    #: search for a machine to rent (D303). It is also the platform of the host rented from it:
    #: what its builds are resolved against, kept with the host's record.
    accelerator: Optional[str] = None
    #: Its card is a slice of a physical card (NVIDIA's Multi-Instance GPU), where the provider names
    #: it so (D301): memory and compute fenced off on a card the machine's tools may still show
    #: whole. Refused where whole cards are asked for (`OfferPolicy.whole_cards`).
    card_slice: bool = False
    #: The machine's accelerator driver, as the provider reports it ("595.84"), in its cards' maker's
    #: own numbering. None where a provider does not say. An engine image needs a floor, and a
    #: machine below it runs on the CPU instead of the accelerator being paid for (D81) — each maker's
    #: by its own floor (`min_driver_version`, `min_rocm_driver_version`, D309).
    driver_version: Optional[str] = None
    #: A CUDA version the machine's driver is known to run, `major.minor`, where the provider says
    #: (D301): the newest its driver runs (Vast's `cuda_max_good`), or — where the provider places a
    #: machine by CUDA version and the search asked for one (`OfferQuery.min_cuda_version`) — the
    #: least it would be placed at (RunPod's catalog, the pod created with `minCudaVersion`). None
    #: where it says neither. What a machine whose driver is not reported is judged by.
    cuda_version: Optional[str] = None
    #: Its card's compute capability, `major.minor` ("8.6"), where the provider says it (Vast's
    #: `compute_cap`) or its plug-in knows it by the card's name from NVIDIA's own table (RunPod's).
    #: None where neither: refused wherever a capability floor applies (D301).
    compute_capability: Optional[str] = None
    #: The machine's own memory in GB, where the provider says (Vast's `cpu_ram`), or — where the
    #: provider places a machine by its memory and the search asked for some (`OfferQuery.min_ram_gb`)
    #: — the least it would be placed with (RunPod's catalog, the pod created with `minRamPerGpu`).
    #: None where neither: refused wherever a floor on it applies (D301).
    ram_gb: Optional[float] = None
    reliability: float = 0.0
    verified: bool = False
    #: A rough throughput proxy for ranking — never presented as a benchmark.
    throughput_proxy: float = 0.0
    #: Whether this offer is bid for and can be outbid. False is an on-demand rental: it costs
    #: `all_in_hourly`, there is nothing to bid, and nobody can take it away (D52).
    interruptible: bool = True
    #: For an interruptible offer, whether the pool sets the price — a bid, from
    #: `min_bid_hourly` up — or the provider does: a **spot** price, `min_bid_hourly` paid as
    #: listed, which may change while the host runs (D132). Bid strategies and re-bidding apply
    #: only where it is True. Meaningless for an on-demand offer.
    bidding: bool = True
    #: The provider connection it was found through (D129) — stamped by the pool, never by a
    #: plug-in, which does not know the name it was configured under. A machine identifier is
    #: unique only within its connection.
    connection: str = ""
    #: Fields the provider does not report, filled with a stated default (providers.md §6): by
    #: name — `download_mbps`, `reliability`, `verified`, `download_per_gb`. The value is used
    #: like any other, and every place that shows or decides by it says it was assumed.
    assumed: tuple[str, ...] = ()
    #: Where this offer can land now that a data-center volume can follow it (D139): the
    #: provider's own names for its data centers, those with this offer in stock *and* taking a
    #: volume. Empty where the provider has no such volumes or does not say. A search never
    #: narrows to one: an offer elsewhere stays an offer (D123).
    locations: tuple[str, ...] = ()
    #: A data-center volume's price, per GB per hour, where this offer lands (D139).
    volume_per_gb_hourly: Optional[float] = None
    #: The country the machine is in, as an ISO 3166-1 two-letter code (D392) — read from the
    #: provider's own words by its plug-in (`countries.country_code`), None where it does not say or
    #: says something else. Refused wherever the search limits countries.
    country: Optional[str] = None
    raw: dict[str, Any] = dataclasses.field(default_factory=dict, repr=False)

    @property
    def parked_hourly(self) -> float:
        """What the machine bills an hour while parked: its storage, as a stopped machine is billed."""
        return self.storage_hourly if self.parked_storage_hourly is None else self.parked_storage_hourly

    def priced_for(self, disk_gb: float) -> "Offer":
        """This offer as it would be billed with `disk_gb` of disk (D108).

        A provider quotes an all-in price for some storage of its own choosing — a few GB, or
        the whole listing's disk — and neither is what the pool rents. The price the search
        compares must be the price the host is billed, so the storage in it is replaced by the
        storage for the disk requested. A provider that does not price storage per GB leaves
        the quote as it is.
        """
        if not self.storage_per_gb_hourly:
            return self
        billed = max(disk_gb, self.storage_least_gb)
        storage = self.storage_per_gb_hourly * (billed + self.storage_beside_gb)
        all_in = self.all_in_hourly - self.storage_hourly + storage
        return dataclasses.replace(
            self,
            all_in_hourly=all_in,
            storage_hourly=storage,
            parked_storage_hourly=(self.parked_storage_hourly if self.parked_storage_per_gb_hourly is None
                                   else self.parked_storage_per_gb_hourly * billed),
            # A fixed price has no floor apart from itself.
            min_bid_hourly=self.min_bid_hourly if self.interruptible else all_in,
        )


@dataclasses.dataclass(frozen=True)
class VolumeSpec:
    """A volume to attach at creation (D116): one already on the machine (`volume_id`), or a new
    one of `size_gb`, labelled so the pool's sweep can find it. Mounted where the host keeps its
    models, so a host created with a warm one finds them there."""

    mount: str
    label: str
    size_gb: float = 0.0
    volume_id: Optional[str] = None
    #: For a data-center volume (D139): the data center it is in — an existing one's, which the
    #: instance must land in, or where a new one is made (one of the offer's `locations`; unset,
    #: the plug-in chooses among them). A create that cannot put the instance there fails as
    #: `OfferGone`, leaving nothing behind — never an instance elsewhere without its volume.
    location: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class VolumeInfo:
    volume_id: str
    machine_id: str
    label: str
    size_gb: float
    #: What it costs per hour, where the provider says.
    hourly: float = 0.0
    #: A data-center volume's data center (D139).
    location: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class InstanceSpec:
    """What to create. Nothing secret goes in here: the host can read its own environment."""

    label: str
    image: str
    disk_gb: float
    env: dict[str, str] = dataclasses.field(default_factory=dict)
    onstart: Optional[str] = None
    ports: tuple[int, ...] = ()
    #: Only where `capabilities.volumes` is set (D116).
    volume: Optional[VolumeSpec] = None
    #: The least CUDA version the machine's driver must run, `major.minor` (D301): a provider that
    #: places a machine by CUDA version holds the create to it (RunPod's `gpu.minCudaVersion`); one
    #: whose offers are single machines with their driver reported was chosen by that driver already.
    min_cuda_version: Optional[str] = None
    #: The least memory of the machine's own, in GB (D301): a provider that places a machine by its
    #: memory holds the create to it (RunPod's `gpu.minRamPerGpu`, per card); one whose offers are
    #: single machines with their memory reported was chosen by it already. 0: no floor.
    min_ram_gb: float = 0.0
    #: Of `disk_gb`, what the machine needs outside the pool's models directory (D300,
    #: D313): the engine its agent installs there, at the need its installer states, and
    #: the free disk the agent keeps beside it; and the models of an engine that keeps them in a store
    #: of its own (Ollama's, ONNX's). A provider that splits the disk into a part a stop wipes and a
    #: kept volume, where the models directory is, gives the former at least this and room for the
    #: image beside it, raising the total where it must, and the volume the rest; one with a single
    #: disk has it counted in `disk_gb` already. 0: nothing beyond the image.
    outside_models_gb: float = 0.0


@dataclasses.dataclass(frozen=True)
class Instance:
    instance_id: str
    label: Optional[str] = None
    machine_id: Optional[str] = None
    raw: dict[str, Any] = dataclasses.field(default_factory=dict, repr=False)
    #: The volume it was created with, where one was asked for (D116).
    volume_id: Optional[str] = None
    #: The data center it landed in, where the provider says (D139).
    location: Optional[str] = None
    #: The country it landed in, where the provider says (D392), as `Offer.country`.
    country: Optional[str] = None


class InstanceState(str):
    """Coarse states every provider must be able to report."""

    RUNNING = "running"
    SCHEDULING = "scheduling"
    STOPPED = "stopped"
    GONE = "gone"


@dataclasses.dataclass(frozen=True)
class SelfTerminateRequest:
    """How one instance ends itself: the call, not a command line (D71).

    The provider says *what* to ask for; the host's script decides *how* to ask, with whatever
    HTTP client that machine turns out to have. A command line naming one client is a
    dependency on a binary the engine image may not carry — the first one carries neither curl
    nor wget.

    A header value may name an environment variable the provider injects
    (`$CONTAINER_API_KEY`), expanded on the host. The account credential never appears here
    (threat model T5).
    """

    method: str
    url: str
    headers: dict[str, str] = dataclasses.field(default_factory=dict)
    body: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class InstanceStatus:
    state: str
    #: True when the provider stopped it — outbid — rather than the pool asking for it.
    #: Providers rarely say this outright; the supervisor also compares against its own
    #: record of intent (docs/spec/supervisor.md §1.2).
    stopped_by_provider: Optional[bool] = None
    bid_hourly: Optional[float] = None
    detail: Optional[str] = None
    #: Does the instance carry the start-up material it was created with? False when the
    #: provider reports it absent; None when the provider cannot say. A host without it has no
    #: dead-man timer and no way in for the pool, and can never join (D65).
    startup_material: Optional[bool] = None
    #: The provider has warned that it is about to take the instance away (D132), where it can
    #: say (`interruption_notice`). None where it cannot.
    interrupting: Optional[bool] = None
    #: The provider's own words for the instance's state, on one line, recorded whenever the pool
    #: acts on it. Found live: four machines dropped in an evening as stopped or outbid, and
    #: nothing kept said what the provider had reported for any of them.
    reported: Optional[str] = None
    #: The country it is in now, where the provider says (D392), as `Offer.country`: a machine
    #: found in one its search does not allow is destroyed.
    country: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class ConnectionInfo:
    ssh_host: Optional[str] = None
    ssh_port: Optional[int] = None
    ssh_user: str = "root"
    #: Set only where `direct_port_mapping` applies.
    public_url: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class Charges:
    """What the provider says an instance has cost so far."""

    total: float
    currency: str = "USD"
    as_of: Optional[float] = None
    #: The provider says this is the instance's whole charge — nothing more will be added to it.
    #: Set only where its API says so: the pool then stops asking for an instance it released
    #: (D323). Left False, the pool keeps asking for CHARGES_AFTER_RELEASE_S after the release.
    final: bool = False


@dataclasses.dataclass(frozen=True)
class AccountStatus:
    credential_valid: bool
    credit_remaining: Optional[float] = None
    detail: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class OfferQuery:
    min_gpu_memory_gb: float = 0.0
    #: The fewest cards a machine may have (D114). Asked of the provider rather than filtered
    #: after: a search that returns its first hundred listings, nearly all of one card, may
    #: hold no machine with two.
    min_gpus: int = 1
    min_disk_gb: float = 0.0
    max_all_in_hourly: Optional[float] = None
    verified_only: bool = False
    #: The most offers to return per listing. A provider that bills searches by the row may cap
    #: it lower by a setting of its own, and should then return the best first by its own
    #: throughput per dollar, as the pool ranks (D206) — never the first rows in whatever order.
    limit: int = 100
    #: Which rentals to look at: interruptible ones to bid for, non-interruptible ones at the
    #: listed price, or both and let ranking choose.
    interruptible: bool = True
    on_demand: bool = False
    #: More of the search, for a provider to apply where it can (D123): each is a condition the
    #: pool's own filters would also impose, so a provider that applies it returns fewer rows
    #: and never hides an offer the pool would take; one that ignores it loses nothing, as the
    #: pool filters every offer again. A provider that bills searches by the row (Vast: a daily
    #: quota of offers returned) should apply all it can.
    min_download_mbps: float = 0.0
    max_download_per_gb: Optional[float] = None
    min_reliability: float = 0.0
    #: Hardware names to leave out — only exact names, so never stricter than the pool's own
    #: substring match — and machines the operator listed to avoid.
    exclude_hardware: tuple[str, ...] = ()
    avoid_machines: tuple[str, ...] = ()
    #: The most cards a machine may have (D301): one, for an engine that runs on one card.
    max_gpus: Optional[int] = None
    #: Whole cards only (D301): a provider that lists slices of cards leaves them out.
    whole_cards: bool = False
    #: The least compute capability, `major.minor` (D301): a provider that knows its cards' leaves
    #: out those below it and those it does not know, which the pool would refuse.
    min_compute_capability: Optional[str] = None
    #: The least CUDA version the machine's driver must run, `major.minor` (D301). A provider that
    #: places a machine by CUDA version scopes its offers to what it would place at this version or
    #: later, and says so in each offer's `cuda_version`: without it, such an offer says nothing of
    #: its driver and is refused. One that reports each machine's driver leaves it to the pool, which
    #: judges the driver.
    min_cuda_version: Optional[str] = None
    #: The least machine memory in GB (D301). A provider that places a machine by its memory scopes
    #: its offers to it and says so in each offer's `ram_gb`; one that reports each machine's leaves
    #: out those below it. An offer that says no memory is refused where this is set.
    min_ram_gb: float = 0.0
    #: The accelerator platforms a machine's cards may run (D303), as `Offer.accelerator` says them
    #: (`cuda`, `rocm`): a provider that knows who made each offer's cards leaves out another
    #: maker's, and those whose maker it does not know — the pool refuses both. One whose search
    #: filters by maker asks for these alone (`makers_of`), so rows the pool would only refuse are
    #: never returned against a quota. None: not asked — the search for a machine already held.
    #: Empty: no platform is allowed, and nothing can pass.
    accelerators: Optional[tuple[str, ...]] = None
    #: The countries a machine may be in, or those it may not (D392), as ISO 3166-1 two-letter
    #: codes, one of the two at most. A provider whose search filters by country asks for them; one
    #: that places the machine itself scopes its offers to the allowed places, says the country in
    #: each, and creates the machine there alone. The pool refuses an offer that says no country.
    allowed_countries: Optional[tuple[str, ...]] = None
    excluded_countries: Optional[tuple[str, ...]] = None

    def allows_country(self, country: Optional[str]) -> bool:
        """May a machine in this country pass (D392)? One not said may not, where a limit is set."""
        if self.allowed_countries is not None:
            return country in self.allowed_countries
        return self.excluded_countries is None or (country is not None and country not in self.excluded_countries)

    @property
    def limits_countries(self) -> bool:
        return self.allowed_countries is not None or self.excluded_countries is not None


@runtime_checkable
class Provider(Protocol):
    interface_version: ClassVar[str]
    name: ClassVar[str]
    capabilities: ProviderCapabilities

    async def list_instances(self, label_prefix: str) -> list[Instance]:
        """**Every** instance carrying the prefix, in any state, including stopped ones that
        still bill storage. The orphan sweep and crash recovery rest on this."""

    async def search_offers(self, query: OfferQuery) -> list[Offer]: ...

    async def create(self, offer: Offer, spec: InstanceSpec, bid: Optional[float]) -> Instance:
        """Either returns a running-or-scheduling instance, or raises and **leaves nothing
        behind**. A bid that loses must fail, not leave a parked instance.

        A plug-in declaring `capabilities.private_images` also takes `registry_login=` (a
        `RegistryLogin`, or absent): the image's registry login, for the provider's own create call
        alone — never written down, logged or put on the machine by the plug-in (D183)."""

    async def set_bid(self, instance: Instance, bid: float) -> None: ...

    async def start(self, instance: Instance) -> None: ...

    async def stop(self, instance: Instance) -> None:
        """Keep the disk."""

    async def destroy(self, instance: Instance) -> None:
        """Idempotent. The pool verifies by listing again; it never trusts a return value."""

    async def status(self, instance: Instance) -> InstanceStatus: ...

    async def connection(self, instance: Instance) -> ConnectionInfo: ...

    async def reported_charges(self, instance: Instance) -> Optional[Charges]:
        """What the provider says the instance has cost so far, or None where it has no figure.

        Asked every pass while the instance is the pool's, and — where `capabilities.reports_charges`
        is set — at a slow cadence for CHARGES_AFTER_RELEASE_S after it was released (D323), since
        a provider's billing can lag a machine's use. An instance asked about after its release
        carries `instance_id`, `label` and `machine_id` alone. Many instances may be asked in a row:
        a provider that bills them in one list should fetch it once and answer each from it. No
        figure is None, never zero; raise only when the read itself failed."""

    async def instance_logs(self, instance: Instance, tail: int = 60) -> Optional[str]:
        """The instance's own boot output, newest `tail` lines, or None where there is none.

        Read when a host is given up for never answering, so the pool records *why* rather
        than only that it happened (D78). Never on the request path, never required: a
        provider without `capabilities.reports_instance_logs` simply has none, and a host is
        given up exactly as before. The text is a machine's output and is treated as data —
        recorded and shown, never executed, never parsed for anything the pool then acts on.
        """
        return None

    async def account(self) -> AccountStatus: ...

    # --- optional: models on a new host without the hub (D116) ---

    async def list_volumes(self, label_prefix: str) -> list[VolumeInfo]:
        """Every volume carrying the prefix. Only where `capabilities.volumes` is set; raises
        rather than answers empty when it cannot ask — "could not list" is never "none" (D61)."""
        raise ProviderError("this provider has no volumes")

    async def delete_volume(self, volume_id: str) -> None:
        """Idempotent; the pool verifies by listing again."""
        raise ProviderError("this provider has no volumes")

    async def copy_between(self, source: Instance, destination: Instance, path: str) -> None:
        """Copy `path` on `source` to the same path on `destination`, as the provider's own
        operation between its instances — never with an account credential on either host.
        Only where `capabilities.copies` is set; returns when the copy has finished. **Raises only
        once the copy has stopped**: the pool then fetches into the same place, and must not race
        a copy still running. A copy the pool stops waiting for is never trusted to have stopped:
        its host is given up instead."""
        raise ProviderError("this provider does not copy between instances")

    def self_terminate_request(self, action: str = "destroy") -> SelfTerminateRequest:
        """The call an instance makes to end **itself**, with the provider's instance-scoped
        credential as the instance already holds it (D71).

        A request, not a command line: the host script picks a client that exists on that
        machine. Only meaningful where `capabilities.self_terminate` is set. It must never
        embed the account credential — this is written to a file on a machine the pool does not
        trust (threat model T5).
        """


class ProviderNotFound(Exception):
    """Configuration named a provider that is not installed."""


# --- interface version 2: the credential handed in, and how the plug-in presents itself (D134) ---
#
# Optional members, read with `getattr`, so a version-1 plug-in still loads and runs: it reads
# its own credential, the console says so and offers no field for one, and it is drawn with the
# mark the console carries for its type, else a lettermark (D276).
#
#   display_name: ClassVar[str]           — "Vast.ai"; the entry-point name where absent.
#   icon: ClassVar[Optional[str]]         — a small SVG document, drawn as an image, never as markup;
#                                           drawn before any mark the console carries for the type.
#   icon_url: ClassVar[Optional[str]]     — an https address of the provider's logo: still reported
#                                           to API clients, but the console never loads it (D276).
#   endpoint_settings: ClassVar[tuple]    — the settings that decide where the credential is sent
#                                           (a `base_url`). A change to any clears a stored credential.
#   credential_env: str                   — the environment variable read when nothing else is
#                                           given (`VAST_API_KEY`); may be an instance attribute.
#   offered: ClassVar[bool]               — False keeps it off the console's Add provider (a test double).
#   set_credential(credential)            — hand the plug-in its credential, or None for none.
#                                           Replaces the one it holds at once, for the next call.

#: The most an icon may be: a lettermark is drawn instead of a larger one.
MAX_ICON_BYTES = 16_384


def _https_or_none(url: Any) -> Optional[str]:
    """An icon address fit to report: https, and short — never anything a page could be pointed
    at otherwise. The console itself loads none (D276)."""
    if isinstance(url, str) and url.startswith("https://") and len(url) <= 300 and not any(c in url for c in "\"'<> "):
        return url
    return None


def takes_credential(provider: Any) -> bool:
    """A version-2 plug-in is handed its credential; a version-1 one reads its own."""
    return callable(getattr(provider, "set_credential", None))


def presentation(plugin: Any, type_name: str) -> dict[str, Any]:
    """How the console draws a plug-in: its name, its icon where it has a usable one, and what it
    can do. Never anything the plug-in holds — only what its class declares."""
    icon = getattr(plugin, "icon", None)
    usable = isinstance(icon, str) and icon.lstrip().startswith("<svg") and len(icon.encode()) <= MAX_ICON_BYTES
    capabilities = getattr(plugin, "capabilities", None)
    return {
        "type": type_name,
        "display_name": str(getattr(plugin, "display_name", "") or type_name),
        "icon": icon if usable else None,
        "icon_url": _https_or_none(getattr(plugin, "icon_url", None)),
        "interface_version": str(getattr(plugin, "interface_version", "1")),
        "takes_credential": callable(getattr(plugin, "set_credential", None)),
        "endpoint_settings": list(getattr(plugin, "endpoint_settings", ()) or ()),
        "offered": bool(getattr(plugin, "offered", True)),
        "capabilities": dataclasses.asdict(capabilities) if dataclasses.is_dataclass(capabilities) else {},
        # Keeping models between hosts (D139): what a volume costs, and the one thing to know about
        # where it works — said by the plug-in, so the core names no provider.
        "volume_price_per_gb_month": _number_or_none(getattr(plugin, "volume_price_per_gb_month", None)),
        "volume_note": _short_text_or_none(getattr(plugin, "volume_note", None)),
        # What the credential is, where it is more than one key — shown under the field.
        "credential_format": _short_text_or_none(getattr(plugin, "credential_format", None)),
    }


def _number_or_none(value: Any) -> Optional[float]:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0 else None


def _short_text_or_none(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and 0 < len(value) <= 200 else None


#: The group third-party providers register under. The ones shipped here use it too: there is
#: no privileged path for first-party plug-ins.
ENTRY_POINT_GROUP = "gpm.providers"


def available_providers() -> dict[str, Any]:
    from importlib.metadata import entry_points

    return {point.name: point for point in entry_points(group=ENTRY_POINT_GROUP)}


#: The distribution whose plug-ins are the framework's own, loaded like any of its modules.
FRAMEWORK = "gpm-server"


def installed_plugins() -> dict[str, dict[str, Any]]:
    """Every installed provider plug-in, by name, for the console to offer — **without loading
    another package's code** (T14): a plug-in runs only once configuration names it or an
    operator chooses it. The framework's own are loaded, for their names and icons; another
    package's are listed from its metadata, with `loaded` false."""
    found: dict[str, dict[str, Any]] = {}
    for name, point in sorted(available_providers().items()):
        dist = getattr(point, "dist", None)
        package = getattr(dist, "name", None) or "?"
        entry: dict[str, Any] = {"package": package, "version": getattr(dist, "version", None), "loaded": False}
        if package == FRAMEWORK:
            try:
                entry.update(presentation(point.load(), name), loaded=True)
            except Exception:  # a broken plug-in is left as metadata, never fatal to the console
                pass
        found[name] = entry
    return found


def plugin_presentation(name: str) -> dict[str, Any]:
    """Load one plug-in an operator chose, and say how it presents itself. Raises
    ProviderNotFound for one that is not installed."""
    found = available_providers()
    if name not in found:
        raise ProviderNotFound(f"unknown provider {name!r}")
    point = found[name]
    dist = getattr(point, "dist", None)
    return {"package": getattr(dist, "name", None) or "?", "version": getattr(dist, "version", None),
            "loaded": True, **presentation(point.load(), name)}


def get_provider(name: str, settings: dict[str, Any]) -> Provider:
    """Nothing is loaded that configuration does not name.

    A plug-in runs inside the supervisor with its full authority, including the account
    credential, so installing one is a trust decision equal to installing the framework
    (threat model T14).
    """
    found = available_providers()
    if name not in found:
        raise ProviderNotFound(
            f"unknown provider {name!r}; installed: {sorted(found) or 'none'}"
        )
    return found[name].load()(**settings)
