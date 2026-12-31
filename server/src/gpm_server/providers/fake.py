"""The fake provider: the full interface, in memory, scriptable.

docs/spec/plugin-interfaces.md §1 and supervisor.md §10. **The entire supervisor test suite runs
against this** — floors that move, a bid lost between search and create, an instance parked by
the provider, an eviction at a chosen moment, a `destroy` that fails the first time, charges that
drift from the estimate. No test needs a cloud account.

It ships with the framework rather than living in the test tree: an adopter writing a provider
plug-in tests it against the same scripts.
"""

from __future__ import annotations

import asyncio
import dataclasses
import itertools
import time
from typing import Any, ClassVar, Optional

from .base import (
    AccountStatus,
    BidLost,
    Charges,
    ConnectionInfo,
    Instance,
    InstanceSpec,
    InstanceState,
    InstanceStatus,
    Offer,
    OfferGone,
    OfferQuery,
    ProviderAuthError,
    ProviderCapabilities,
    ProviderError,
    ProviderUnavailable,
    SelfTerminateRequest,
    VolumeInfo,
)


@dataclasses.dataclass
class FakeInstance:
    instance_id: str
    label: str
    machine_id: str
    bid_hourly: float
    offer: Offer
    spec: InstanceSpec
    engine_url: Optional[str] = None
    state: str = InstanceState.SCHEDULING
    stopped_by_provider: bool = False
    created_at: float = dataclasses.field(default_factory=time.time)
    running_since: Optional[float] = None
    billed: float = 0.0
    #: What the provider *says* it cost — may deliberately drift from the pool's estimate.
    charge_multiplier: float = 1.0
    #: The provider's own words for the instance's state, where a test gives it some.
    reported: Optional[str] = None
    #: Scripted: an interruption warning has been given (D132).
    interrupting: bool = False
    #: The most the pool said it would pay for a spot instance, where it said (D132).
    max_price: Optional[float] = None
    #: Where it is (D392): its offer's country, or where a test landed or moved it.
    country: Optional[str] = None


#: A machine lands in the country its offer said, unless a test says another (`lands_in`).
_AS_OFFERED = object()


class FakeProvider:
    """A market you can script.

    Everything that happens to an instance happens because a test asked for it, so a drill
    reads as a sequence of events rather than a sleep.
    """

    interface_version: ClassVar[str] = "2"
    name: ClassVar[str] = "fake"
    display_name: ClassVar[str] = "Fake market"
    #: Installed with the framework for tests; never offered on the console's Add provider.
    offered: ClassVar[bool] = False
    icon: ClassVar[Optional[str]] = None
    endpoint_settings: ClassVar[tuple[str, ...]] = ("endpoint",)
    credential_env: ClassVar[str] = "GPM_FAKE_PROVIDER_KEY"

    def __init__(
        self,
        offers: Optional[list[Offer]] = None,
        capabilities: Optional[ProviderCapabilities] = None,
        engine_urls: Optional[list[str]] = None,
        **_: Any,
    ):
        #: Engines a created instance is pointed at, so a rented host can actually serve in a
        #: test. Empty means an instance with nothing behind it, which is also worth testing.
        self.engine_urls: list[str] = list(engine_urls or [])
        self.capabilities = capabilities or ProviderCapabilities(
            interruptible=True,
            parkable=True,
            same_machine_rebid=True,
            self_terminate=True,
            reports_charges=True,
            direct_port_mapping=False,
            reports_instance_logs=True,
            private_images=True,
        )
        self.offers: list[Offer] = list(offers or [default_offer()])
        #: What `account()` says is left, in dollars (D188); a test sets it.
        self.credit: Optional[float] = 100.0
        #: The registry login each create was handed, by instance id (D183) — for a test to read.
        self.registry_logins: dict[str, Any] = {}
        self.instances: dict[str, FakeInstance] = {}
        #: What a test says a machine wrote to its own boot output, by instance id (D78).
        self.boot_output: dict[str, str] = {}
        self._ids = itertools.count(1)

        # --- the script ---
        #: Offer ids whose bid will be lost at create time.
        self.lose_bid_on: set[str] = set()
        #: Listings the search does not return because someone else holds the machine — the one
        #: that just outbid the pool, say — but whose price can still be asked (D109).
        self.held_by_others: list[Offer] = []
        #: Offer ids that vanish between search and create.
        self.offer_gone_on: set[str] = set()
        #: How many more times destroy() should fail before working.
        self.destroy_failures = 0
        #: Where a fired dead-man timer reports to, so a test can watch it happen.
        self.self_terminate_url = "http://127.0.0.1:9/fake-terminate"
        #: Raise ProviderUnavailable from every call while set.
        self.unavailable = False
        #: Scripted: the account credential is missing or refused.
        self.credential_refused = False
        #: Scripted accounts (D134): None takes any credential, or none — as every test before
        #: credentials were handed in. Otherwise the credentials it accepts, each to its account;
        #: only `home_account`'s credential sees the instances.
        self.accepted_credentials: Optional[dict[str, str]] = None
        self.home_account = "home"
        self.credential: Optional[str] = None
        self.credentials_handed: list[Optional[str]] = []
        #: Scripted: the market leaves out, at the source, offers whose cards are not of a platform
        #: the search asks for (`OfferQuery.accelerators`, D303) — as a provider that filters by
        #: card maker does. Off: every maker's offers are returned, and the pool refuses them.
        self.filters_by_maker = False
        #: Scripted: the market leaves out, at the source, offers of countries the search does not
        #: allow (D392) — as a provider that filters by country does. Off: the pool refuses them.
        self.filters_by_country = False
        #: Scripted: this market places its machines itself (D392) — the next ones land in the
        #: country named here, whatever their offer said, or in one it does not say.
        self.lands_in: Any = _AS_OFFERED
        #: Every query a search was asked with, for a test to read what the pool asked for.
        self.queries: list[OfferQuery] = []
        #: Scripted: the next instance comes up without the start-up material it was given.
        self.drop_startup_material = False
        #: Hand the same engines out again rather than running out of them, for a long run.
        self.reuse_engine_urls = False
        self._engine_turn = 0
        self.calls: list[str] = []
        #: Volumes on machines (D116), by id.
        self.volumes: dict[str, VolumeInfo] = {}
        self._volume_ids = itertools.count(1)
        #: Copies asked for, as (source instance, destination instance, path).
        self.copies: list[tuple[str, str, str]] = []
        #: Scripted: the next copies fail, or take this long.
        self.copy_fails = False
        self.copy_delay_s = 0.0
        #: Scripted: what a finished copy does — a test puts the files where the host looks.
        self.on_copy: Optional[Any] = None
        #: Scripted: charges posted late, as RunPod's billing records are (D318, D323). None — as
        #: every test before — reports a running instance's charge at once and nothing once it is
        #: gone. Seconds: nothing for an instance, running or not, until that long after it ended;
        #: then what it cost over its whole life.
        self.charges_posted_after_s: Optional[float] = None
        #: Scripted: a charge posted after an instance ended says it is whole (`Charges.final`).
        self.posted_charges_final = False
        #: What each ended instance cost over its life, and when it ended, by instance id.
        self.ended: dict[str, tuple[float, float]] = {}

    # --- scripting helpers ---

    def set_floor(self, machine_id: str, floor: float) -> None:
        self.offers = [
            dataclasses.replace(offer, min_bid_hourly=floor)
            if offer.machine_id == machine_id
            else offer
            for offer in self.offers
        ]

    def evict(self, instance_id: str, said: Optional[str] = None) -> None:
        """The provider outbids the pool: the instance stops without being asked to — saying
        `said` about it, where a test gives the provider words."""
        instance = self.instances[instance_id]
        instance.state = InstanceState.STOPPED
        instance.stopped_by_provider = True
        instance.running_since = None
        instance.reported = said

    def set_spot_price(self, instance_id: str, price: float) -> None:
        """The provider moves a spot instance's price while it runs (D132)."""
        self.instances[instance_id].bid_hourly = price

    def warn_interruption(self, instance_id: str) -> None:
        """The provider says it is about to take a spot instance back (D132)."""
        self.instances[instance_id].interrupting = True

    def bring_up(self, instance_id: str) -> None:
        instance = self.instances[instance_id]
        instance.state = InstanceState.RUNNING
        instance.running_since = time.time()

    def strand(self, label: str, machine_id: str = "m-stray") -> str:
        """An instance the pool never intended — what the orphan sweep must catch."""
        instance_id = f"i-{next(self._ids)}"
        self.instances[instance_id] = FakeInstance(
            instance_id=instance_id,
            label=label,
            machine_id=machine_id,
            bid_hourly=0.1,
            offer=default_offer(),
            spec=InstanceSpec(label=label, image="x", disk_gb=10),
            state=InstanceState.RUNNING,
            running_since=time.time(),
        )
        return instance_id

    def set_reported_charges(self, instance_id: str, multiplier: float) -> None:
        """Make the provider's figure run ahead of the pool's estimate."""
        self.instances[instance_id].charge_multiplier = multiplier

    def end(self, instance_id: str) -> None:
        """The instance ends without the pool asking — its dead-man timer fired, or the provider
        took it: gone from the listing, its cost kept for `charges_posted_after_s`."""
        found = self.instances.pop(instance_id, None)
        if found is not None:
            self.ended[instance_id] = (self._charged(found), time.time())

    @staticmethod
    def _charged(found: FakeInstance) -> float:
        hours = (time.time() - found.created_at) / 3600
        return hours * found.bid_hourly * found.charge_multiplier

    # --- the interface ---

    def _next_engine_url(self) -> Optional[str]:
        if not self.engine_urls:
            return None
        if self.reuse_engine_urls:
            url = self.engine_urls[self._engine_turn % len(self.engine_urls)]
            self._engine_turn += 1
            return url
        return self.engine_urls.pop(0)

    def set_credential(self, credential: Optional[str]) -> None:
        self.credential = credential or None
        self.credentials_handed.append(self.credential)

    def twin(self) -> "FakeProvider":
        """Another client of the same market — its offers, instances and accounts — holding its
        own credential: what a fresh plug-in built for a test call is (D134)."""
        other = FakeProvider.__new__(FakeProvider)
        other.__dict__.update(self.__dict__)
        other.calls = []
        other.credential = None
        other.credentials_handed = []
        return other

    def _account(self) -> Optional[str]:
        if self.accepted_credentials is None:
            return self.home_account
        return self.accepted_credentials.get(self.credential or "")

    def _guard(self, call: str) -> None:
        self.calls.append(call)
        if self.credential_refused or self._account() is None:
            raise ProviderAuthError("fake provider is scripted to refuse the credential")
        if self.unavailable:
            raise ProviderUnavailable("fake provider is scripted unavailable")

    async def list_instances(self, label_prefix: str) -> list[Instance]:
        self._guard("list_instances")
        return [
            Instance(
                instance_id=i.instance_id,
                label=i.label,
                machine_id=i.machine_id,
                raw={"state": i.state},
                country=i.country,
            )
            for i in self.instances.values()
            if i.label.startswith(label_prefix) and self._account() == self.home_account
        ]

    async def search_offers(self, query: OfferQuery) -> list[Offer]:
        self._guard("search_offers")
        self.queries.append(query)
        found = [
            offer
            for offer in self.offers
            if offer.gpu_memory_gb >= query.min_gpu_memory_gb
            and offer.gpus >= query.min_gpus
            and offer.disk_gb >= query.min_disk_gb
            and (query.max_all_in_hourly is None or offer.all_in_hourly <= query.max_all_in_hourly)
            and (offer.verified or not query.verified_only)
            # As a provider that applies the whole query would (D123).
            and offer.download_mbps >= query.min_download_mbps
            and (query.max_download_per_gb is None or offer.download_per_gb <= query.max_download_per_gb)
            and offer.reliability >= query.min_reliability
            and offer.hardware.split("x ", 1)[-1] not in query.exclude_hardware
            and offer.machine_id not in query.avoid_machines
            and (query.max_gpus is None or offer.gpus <= query.max_gpus)
            and (offer.ram_gb is None or offer.ram_gb >= query.min_ram_gb)
            # Only where a test says this market filters by card maker (D303): by default every
            # maker's offers come back, so the pool's own refusal of them is what a test sees.
            and (not self.filters_by_country or query.allows_country(offer.country))
            and (not self.filters_by_maker or query.accelerators is None or offer.accelerator in query.accelerators)
            # Two listings, as on a real marketplace: a query gets only the ones it asked for.
            and (query.interruptible if offer.interruptible else query.on_demand)
        ]
        return found[: query.limit]

    async def offer_for_machine(self, machine_id: str, gpus: int) -> Optional[Offer]:
        """This machine's current bid listing, whether or not the search would show it."""
        self._guard("search_offers")
        return next(
            (o for o in self.offers + self.held_by_others
             if o.machine_id == machine_id and o.gpus == gpus and o.interruptible),
            None,
        )

    async def create(self, offer: Offer, spec: InstanceSpec, bid: Optional[float], *,
                     registry_login: Any = None) -> Instance:
        self._guard("create")
        if registry_login is not None and not self.capabilities.private_images:
            raise AssertionError("handed a registry login without declaring private_images (D183)")
        if offer.offer_id in self.offer_gone_on:
            raise OfferGone(f"offer {offer.offer_id} is no longer available")
        if offer.offer_id in self.lose_bid_on:
            # A losing bid must fail and leave nothing behind.
            raise BidLost(f"bid {bid} did not win machine {offer.machine_id}",
                          response={"success": False, "msg": "outbid", "offer": offer.offer_id})

        volume_id, location = None, None
        if spec.volume is not None and self.capabilities.reach == "data_center":
            # A data-center volume (D139): the instance lands in the volume's data center, or the
            # create fails and leaves nothing behind.
            if spec.volume.volume_id is not None:
                held = self.volumes.get(spec.volume.volume_id)
                if held is None:
                    raise ProviderError(f"volume {spec.volume.volume_id} does not exist")
                location = held.location
            else:
                location = spec.volume.location or (offer.locations[0] if offer.locations else None)
            if location is None or location not in offer.locations:
                raise OfferGone(f"offer {offer.offer_id} cannot land in data center {location}")
            if spec.volume.volume_id is not None:
                volume_id = spec.volume.volume_id
            else:
                volume_id = f"v-{next(self._volume_ids)}"
                self.volumes[volume_id] = VolumeInfo(
                    volume_id=volume_id, machine_id=location, label=spec.volume.label,
                    size_gb=spec.volume.size_gb,
                    hourly=round(spec.volume.size_gb * (offer.volume_per_gb_hourly or 0.0001), 6),
                    location=location,
                )
        elif spec.volume is not None:
            if not self.capabilities.volumes:
                raise ProviderError("this provider has no volumes")
            if spec.volume.volume_id is not None:
                held = self.volumes.get(spec.volume.volume_id)
                if held is None or held.machine_id != offer.machine_id:
                    raise ProviderError(f"volume {spec.volume.volume_id} is not on machine {offer.machine_id}")
                volume_id = held.volume_id
            else:
                volume_id = f"v-{next(self._volume_ids)}"
                self.volumes[volume_id] = VolumeInfo(
                    volume_id=volume_id, machine_id=offer.machine_id, label=spec.volume.label,
                    size_gb=spec.volume.size_gb,
                    hourly=round(spec.volume.size_gb * (offer.storage_per_gb_hourly or 0.0002), 6),
                )
        instance_id = f"i-{next(self._ids)}"
        if registry_login is not None:
            self.registry_logins[instance_id] = registry_login
        self.instances[instance_id] = FakeInstance(
            instance_id=instance_id,
            label=spec.label,
            machine_id=offer.machine_id,
            # A spot instance is billed the provider's price; the pool's figure is only its maximum.
            bid_hourly=(offer.min_bid_hourly if offer.interruptible and not offer.bidding
                        else bid if bid is not None else offer.all_in_hourly),
            max_price=bid if offer.interruptible and not offer.bidding else None,
            offer=offer,
            spec=dataclasses.replace(spec, onstart=None) if self.drop_startup_material else spec,
            state=InstanceState.RUNNING,
            running_since=time.time(),
            # Handed out in turn and put back, so a long run does not exhaust the market's
            # engines and start creating hosts that can never answer.
            engine_url=self._next_engine_url(),
            country=offer.country if self.lands_in is _AS_OFFERED else self.lands_in,
        )
        return Instance(instance_id=instance_id, label=spec.label, machine_id=offer.machine_id, volume_id=volume_id,
                        location=location, country=self.instances[instance_id].country)

    async def list_volumes(self, label_prefix: str) -> list[VolumeInfo]:
        self._guard("list_volumes")
        return [v for v in self.volumes.values() if v.label.startswith(label_prefix)]

    async def delete_volume(self, volume_id: str) -> None:
        self._guard("delete_volume")
        self.volumes.pop(volume_id, None)

    async def copy_between(self, source: Instance, destination: Instance, path: str) -> None:
        self._guard("copy_between")
        if not self.capabilities.copies:
            raise ProviderError("this provider does not copy between instances")
        self.copies.append((source.instance_id, destination.instance_id, path))
        if self.copy_delay_s:
            await asyncio.sleep(self.copy_delay_s)
        if self.copy_fails:
            raise ProviderUnavailable("the copy did not finish")
        if self.on_copy is not None:
            self.on_copy(source, destination, path)

    async def set_bid(self, instance: Instance, bid: float) -> None:
        self._guard("set_bid")
        if not self.instances[instance.instance_id].offer.bidding:
            raise ProviderError("a spot instance's price is the provider's: there is no bid to set")
        self.instances[instance.instance_id].bid_hourly = bid

    async def start(self, instance: Instance) -> None:
        self._guard("start")
        found = self.instances[instance.instance_id]
        found.state = InstanceState.RUNNING
        found.stopped_by_provider = False
        found.running_since = time.time()
        found.reported = None

    async def stop(self, instance: Instance) -> None:
        self._guard("stop")
        found = self.instances[instance.instance_id]
        found.state = InstanceState.STOPPED
        found.running_since = None

    async def destroy(self, instance: Instance) -> None:
        self._guard("destroy")
        if self.destroy_failures > 0:
            self.destroy_failures -= 1
            raise ProviderUnavailable("destroy failed; the pool must verify and retry")
        self.end(instance.instance_id)

    async def status(self, instance: Instance) -> InstanceStatus:
        self._guard("status")
        found = self.instances.get(instance.instance_id)
        if found is None:
            return InstanceStatus(state=InstanceState.GONE)
        return InstanceStatus(
            state=found.state,
            stopped_by_provider=found.stopped_by_provider,
            bid_hourly=found.bid_hourly,
            startup_material=bool(found.spec.onstart),
            interrupting=found.interrupting if self.capabilities.interruption_notice else None,
            reported=found.reported,
            country=found.country,
        )

    async def connection(self, instance: Instance) -> ConnectionInfo:
        self._guard("connection")
        found = self.instances[instance.instance_id]
        return ConnectionInfo(
            ssh_host="127.0.0.1",
            ssh_port=22000 + int(found.instance_id[2:]),
            public_url=found.engine_url,
        )

    async def instance_logs(self, instance: Instance, tail: int = 60) -> Optional[str]:
        """Whatever a test said this machine wrote as it came up (D78)."""
        if not self.capabilities.reports_instance_logs:
            return None
        text = self.boot_output.get(instance.instance_id)
        if text is None:
            return None
        return "\n".join(text.splitlines()[-tail:])

    async def reported_charges(self, instance: Instance) -> Optional[Charges]:
        self._guard("reported_charges")
        if not self.capabilities.reports_charges:
            return None
        if self.charges_posted_after_s is not None:
            ended = self.ended.get(instance.instance_id)
            if ended is None or time.time() - ended[1] < self.charges_posted_after_s:
                return None  # not posted yet
            return Charges(total=ended[0], as_of=time.time(), final=self.posted_charges_final)
        found = self.instances.get(instance.instance_id)
        if found is None:
            return None
        return Charges(total=self._charged(found), as_of=time.time())

    async def account(self) -> AccountStatus:
        self._guard("account")
        return AccountStatus(credential_valid=True, credit_remaining=self.credit, detail=f"account {self._account()}")

    def self_terminate_request(self, action: str = "destroy") -> SelfTerminateRequest:
        # Instance-scoped credential only, exactly as a real provider's would be.
        return SelfTerminateRequest(
            method="DELETE" if action == "destroy" else "PUT",
            url=f"{self.self_terminate_url}?instance=$CONTAINER_ID",
            headers={"Authorization": "Bearer $CONTAINER_API_KEY"},
            body=None if action == "destroy" else '{"state": "stopped"}',
        )


def default_offer(
    offer_id: str = "o-1",
    machine_id: str = "m-1",
    min_bid_hourly: float = 0.10,
    **overrides: Any,
) -> Offer:
    base = dict(
        offer_id=offer_id,
        machine_id=machine_id,
        hardware="FakeGPU 48GB",
        gpus=1,
        gpu_memory_gb=48.0,
        disk_gb=100.0,
        # A fake NVIDIA card, as a provider says its maker (D301); `accelerator=None` for one that
        # does not, or "rocm" for another maker's.
        accelerator="cuda",
        min_bid_hourly=min_bid_hourly,
        all_in_hourly=min_bid_hourly + 0.05,
        on_demand_hourly=0.50,
        storage_hourly=0.005,
        download_per_gb=0.01,
        download_mbps=500.0,
        reliability=0.99,
        verified=True,
        throughput_proxy=100.0,
    )
    base.update(overrides)
    return Offer(**base)  # type: ignore[arg-type]
