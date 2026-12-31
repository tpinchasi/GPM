"""RunPod — on-demand pods, through the provider's REST API (v2).

An HTTP API client with typed errors and bounded timeouts, never a CLI wrapper
(docs/spec/plugin-interfaces.md §1). The account credential is handed in by the supervisor (or,
outside a pool, read from the environment) and **never leaves this process**: what a pod holds is
the pod-scoped key the provider injects there itself (`RUNPOD_API_KEY` *on the pod*).

Endpoint and field shapes come from the provider's published OpenAPI document for
`https://api.runpod.io/v2` and its documentation pages (read 2026-10-07). What they leave open
is said where it is decided:

- **No machine before renting.** The catalog lists GPU types per cloud, not machines, so an
  offer is one GPU type, in one cloud, at one card count, and its `machine_id` is
  `CLOUD:gpu-type:count`. Machine history therefore rates a GPU type in a cloud, not a host.
- **No bidding.** Interruptible pods are gone from the API: every offer is on demand, at the
  catalog price, and `create` takes no price.
- **The container disk is wiped when a pod stops** (pricing and storage pages). What must survive
  a park — the models — goes on the pod's persistent volume, mounted at `volume_path`; the disk
  the pool asks for becomes the volume, less what the pool says lies outside the models directory —
  an environment the machine's agent installs on the container disk and the free disk it keeps there
  (D300, D313) — and the container disk is given on top of it; where all of it lies outside,
  nothing would land on a volume and the pod gets none (D365); an offer is priced with
  both (`Offer.storage_beside_gb`), the volume never below its floor, so the price compared is
  never below the storage billed for a disk asked for in whole GB — and a stopped pod's at its own
  rate, its volume alone (`Offer.parked_storage_hourly`).
- **The balance is not in v2.** It is read from the provider's GraphQL API (`myself {
  clientBalance }`), only there, and a failure to read it never marks the credential invalid.
- **A model volume is a network volume** (D139): it belongs to one data center, mounts only on a
  Secure Cloud pod and only when the pod is created, and any number of pods there can mount it.
  A pod is asked for in the volume's data center, but the API calls that only a preference
  (`dataCenterIds`), so where the pod landed is read back, and a pod elsewhere is given up.
"""

from __future__ import annotations

import asyncio
import dataclasses
import datetime
import hashlib
import json
import logging
import math
import os
import re
import time
from typing import Any, ClassVar, Optional

import httpx

from ..countries import country_code
from .base import (
    AccountStatus,
    Charges,
    ConnectionInfo,
    Instance,
    InstanceSpec,
    InstanceState,
    InstanceStatus,
    LandedElsewhere,
    Offer,
    OfferGone,
    OfferQuery,
    ProviderAuthError,
    ProviderCapabilities,
    ProviderError,
    ProviderRateLimited,
    ProviderUnavailable,
    SelfTerminateRequest,
    VolumeInfo,
    accelerator_of,
    answer_of,
    redacted,
)
from .hostscript import SSH_DAEMON

log = logging.getLogger("gpm.runpod")

_BASE_URL = "https://api.runpod.io/v2"
_GRAPHQL_URL = "https://api.runpod.io/graphql"
_CLOUDS = ("SECURE", "COMMUNITY")
#: Container and volume disk on a running pod, per GB per month (pricing page, 2026-10-07). A
#: stopped pod bills its volume disk at $0.20 and its container disk not at all.
_DISK_PER_GB_MONTH = 0.10
#: A stopped pod's volume disk, per GB per month (the same page); its container disk bills nothing.
_STOPPED_VOLUME_PER_GB_MONTH = 0.20
#: The provider bills storage per second at a monthly rate and does not say how many hours its
#: month has. 720 is the shorter month, so the hourly figure is never below what is billed.
_HOURS_PER_MONTH = 720.0
#: The provider's own floor on a persistent volume (`PersistentMount.size`), and a network
#: volume's (`CreateNetworkVolumeRequest.size`).
_MIN_VOLUME_GB = 10
#: Room on the container disk beside an environment the agent installs there (D300): the image's
#: own files, the SSH daemon the start-up script adds, the agent and its logs. A plain Python image
#: is a fraction of a GB; this is a margin, not a measurement, and `container_disk_gb` (20 by
#: default) stays the floor above it.
_IMAGE_ROOM_GB = 2
#: The most a network volume may be (`CreateNetworkVolumeRequest.size`).
_MAX_NETWORK_VOLUME_GB = 4096
#: A network volume, per GB per month, billed whether or not anything has it mounted (pricing
#: page, 2026-10-07): $0.07 up to 1 TB, $0.05 beyond. The higher rate is used throughout, so
#: the figure is never below what is billed.
_NETWORK_VOLUME_PER_GB_MONTH = 0.07
#: Each NVIDIA GPU type's compute capability, by the id RunPod's catalog gives it (D301): the
#: catalog says none, and a card whose capability is unknown is refused wherever a floor applies.
#: Source: NVIDIA's own table, "CUDA GPUs — Compute Capability" (https://developer.nvidia.com/cuda-gpus),
#: and for Volta its legacy table (https://developer.nvidia.com/cuda-legacy-gpus), read 2026-12-07.
#: NVIDIA names a family once ("NVIDIA H100", "RTX 6000 Ada"); each of RunPod's form factors of it
#: (SXM, PCIe, NVL, "Generation") is that family's. Two types are on neither page and are taken by
#: their generation, every card of which NVIDIA lists at one capability: the RTX A4500 (Ampere
#: workstation, 8.6 as every RTX A card listed) and the GeForce RTX 4080 SUPER (Ada, 8.9 as every
#: GeForce RTX 40 listed). A type not here — a new one — has no capability, and is refused where
#: one is asked for until it is added. A MIG slice (`… MIG 1g.24gb`) is its card's.
_COMPUTE_CAPABILITY = {
    "Tesla V100-PCIE-16GB": "7.0", "Tesla V100-SXM2-16GB": "7.0",
    "NVIDIA A100 80GB PCIe": "8.0", "NVIDIA A100-SXM4-40GB": "8.0", "NVIDIA A100-SXM4-80GB": "8.0",
    "NVIDIA A40": "8.6",
    "NVIDIA RTX A2000": "8.6", "NVIDIA RTX A4000": "8.6", "NVIDIA RTX A4500": "8.6", "NVIDIA RTX A5000": "8.6",
    "NVIDIA RTX A6000": "8.6",
    "NVIDIA GeForce RTX 3070": "8.6", "NVIDIA GeForce RTX 3080": "8.6", "NVIDIA GeForce RTX 3080 Ti": "8.6",
    "NVIDIA GeForce RTX 3090": "8.6", "NVIDIA GeForce RTX 3090 Ti": "8.6",
    "NVIDIA L4": "8.9", "NVIDIA L40": "8.9", "NVIDIA L40S": "8.9",
    "NVIDIA RTX 2000 Ada Generation": "8.9", "NVIDIA RTX 4000 Ada Generation": "8.9",
    "NVIDIA RTX 4000 SFF Ada Generation": "8.9", "NVIDIA RTX 5000 Ada Generation": "8.9",
    "NVIDIA RTX 6000 Ada Generation": "8.9",
    "NVIDIA GeForce RTX 4070 Ti": "8.9", "NVIDIA GeForce RTX 4080": "8.9", "NVIDIA GeForce RTX 4080 SUPER": "8.9",
    "NVIDIA GeForce RTX 4090": "8.9",
    "NVIDIA H100 80GB HBM3": "9.0", "NVIDIA H100 NVL": "9.0", "NVIDIA H100 PCIe": "9.0",
    "NVIDIA H200": "9.0", "NVIDIA H200 NVL": "9.0",
    "NVIDIA B200": "10.0",
    "NVIDIA B300 SXM6 AC": "10.3",
    "NVIDIA GeForce RTX 5080": "12.0", "NVIDIA GeForce RTX 5090": "12.0",
    "NVIDIA RTX PRO 4000 Blackwell": "12.0", "NVIDIA RTX PRO 4500 Blackwell": "12.0",
    "NVIDIA RTX PRO 4500 Blackwell Server Edition": "12.0", "NVIDIA RTX PRO 5000 Blackwell": "12.0",
    "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition": "12.0",
    "NVIDIA RTX PRO 6000 Blackwell Server Edition": "12.0",
    "NVIDIA RTX PRO 6000 Blackwell Workstation Edition": "12.0",
}
#: How the catalog names a slice of a card (NVIDIA's Multi-Instance GPU): the card's own id, then
#: ` MIG ` and the slice's profile (`NVIDIA B300 SXM6 AC MIG 1g.34gb`).
_MIG_SLICE = re.compile(r"\sMIG\s")
#: How the provider names its data centers, `EU-RO-1`, `US-KS-2`, `EUR-IS-1`: it gives their country
#: in no field of its own (D392), so it is read from the name, in these two forms alone — a country
#: and a place in it, or a region and a country. Any other name says no country.
_DATA_CENTER = re.compile(r"^([A-Z]+)-([A-Z]+)-\d+$")
_PLACE_MAX = 40
_DC_COUNTRIES = frozenset({"US", "CA"})
_DC_REGIONS = frozenset({"EU", "EUR", "AP", "OC", "SEA"})
#: RunPod runs the image as it is, and starts no SSH daemon of its own: the start-up script does.
_SSH_DAEMON = SSH_DAEMON
#: A 400 on create means either "this request breaks a rule" or "no capacity", told apart only by
#: its human-readable `detail` (the create operation's own documentation). These are the words a
#: capacity refusal is read from; anything else is a rule the request broke, which no other
#: offer would fix. Unverified against a live refusal.
_NO_CAPACITY = re.compile(
    r"capacity|no longer available|not available|unavailable|no (?:free |available )?(?:gpu|machine|instance|host)s?\b"
    r"|out of stock|sold out|could not be placed|cannot be placed|could not find|no .*\bavailable",
    re.IGNORECASE,
)


def _version_key(version: Any) -> tuple[int, ...]:
    """A "major.minor" version as numbers, compared numerically as the provider compares them; ()
    where it is not one."""
    found = re.findall(r"\d+", str(version or ""))
    return tuple(int(n) for n in found) if found else ()


def _version_at_least(version: Any, least: str) -> bool:
    got, want = _version_key(version), _version_key(least)
    if not got:
        return False
    width = max(len(got), len(want))
    return got + (0,) * (width - len(got)) >= want + (0,) * (width - len(want))


def _compute_capability(gpu_id: str) -> Optional[str]:
    """A GPU type's compute capability from NVIDIA's table (`_COMPUTE_CAPABILITY`), a slice's its
    card's; None for a type not in it."""
    return _COMPUTE_CAPABILITY.get(_MIG_SLICE.split(gpu_id, maxsplit=1)[0])


def _data_center_country(name: Any) -> Optional[str]:
    """The country a data center's name says (D392): `US-KS-2` US, `EU-RO-1` RO — or None."""
    found = _DATA_CENTER.match(name) if isinstance(name, str) else None
    if found is None:
        return None
    first, second = found.groups()
    return first if first in _DC_COUNTRIES else country_code(second) if first in _DC_REGIONS else None


def _place(name: Any) -> Optional[str]:
    """A data center as the provider named it, kept to one short printable word: it is written to the
    log, the events and the database."""
    return "".join(c for c in str(name) if c.isprintable())[:_PLACE_MAX] or None if name else None


def _stocked_by_country(row: dict[str, Any]) -> dict[Optional[str], list[str]]:
    """The data centers this GPU type is free in now, by country; under None, those whose name says
    none (D392)."""
    places: dict[Optional[str], list[str]] = {}
    for entry in row.get("dataCenters") or []:
        if isinstance(entry, dict) and entry.get("id") and str(entry.get("availability") or "NONE").upper() != "NONE":
            places.setdefault(_data_center_country(str(entry["id"])), []).append(str(entry["id"]))
    return places


def _problem(response: httpx.Response) -> str:
    """An RFC 9457 problem's own words: its `detail`, with each validation failure listed."""
    try:
        said = response.json()
    except ValueError:
        return response.text[:200]
    if not isinstance(said, dict):
        return json.dumps(said)[:200]
    words = str(said.get("detail") or said.get("title") or "").strip()
    errors = said.get("errors")
    if isinstance(errors, list) and errors:
        words = f"{words} ({'; '.join(str(e) for e in errors[:5])})" if words else "; ".join(str(e) for e in errors[:5])
    return words[:300] or f"HTTP {response.status_code}"


class RunPodProvider:
    interface_version: ClassVar[str] = "2"
    name: ClassVar[str] = "runpod"
    display_name: ClassVar[str] = "RunPod"
    #: None: the console carries RunPod's own mark by this type (provider-icons.js, D276) and
    #: loads nothing from RunPod's site.
    icon: ClassVar[Optional[str]] = None
    icon_url: ClassVar[Optional[str]] = None
    #: Where the credential is sent. A stored credential is bound to them: changed, it is cleared.
    endpoint_settings: ClassVar[tuple[str, ...]] = ("base_url", "graphql_url")
    offered: ClassVar[bool] = True
    #: Keeping models between hosts (D139), as the console shows it beside the checkbox.
    volume_price_per_gb_month: ClassVar[float] = _NETWORK_VOLUME_PER_GB_MONTH
    volume_note: ClassVar[str] = "Only Secure Cloud hosts use it: RunPod mounts a network volume on Secure Cloud pods only."

    capabilities = ProviderCapabilities(
        #: Spot ("interruptible") pods are no longer offered: every pod is on demand.
        interruptible=False,
        #: A private image's login is saved with RunPod (`POST /v2/registries`) and named on the pod
        #: (`registry`), so it is RunPod's to use when it pulls (D183).
        private_images=True,
        #: `stop` releases the GPU and keeps the volume disk; `start` boots the pod back on the
        #: same machine — and fails if its GPU has been taken meanwhile.
        parkable=True,
        same_machine_rebid=False,
        #: Checked live (2026-10-07): the pod-scoped key RunPod puts in every pod (`RUNPOD_API_KEY`)
        #: deleted its own pod through v2 (`DELETE /v2/pods/$RUNPOD_POD_ID`, 204), and was refused
        #: listing the account's pods, its volumes and creating a pod (403).
        self_terminate=True,
        #: `GET /v2/billing/pods`: per-pod amounts in time buckets, over a window given both its
        #: ends — RunPod refuses a start alone (found live 2026-12-09, D318).
        reports_charges=True,
        #: GraphQL's `myself { clientBalance }` — the only balance RunPod's APIs answer (D138, D188).
        reports_balance=True,
        #: Seen live (live checks 10 and 12): the pods the pool started held none of the
        #: account's SSH keys, and every one refused the pool until `rented.ssh_key` was set (D210).
        needs_pool_ssh_key=True,
        price_history=False,
        direct_port_mapping=True,
        #: `GET /v2/pods/{id}/logs`: the container's and the system's output, as server-sent events.
        reports_instance_logs=True,
        #: Network volumes (D139): one data center's, mounted at creation by any Secure Cloud pod
        #: there — several at once. Never on a Community Cloud pod.
        volumes=True,
        #: An offer is a GPU type in a cloud: no machine is shown before renting (D138), and two
        #: pods of one type are two machines under one id.
        machine_ids_are_machines=False,
        volume_reach="data_center",
        copies=False,
        interruption_notice=False,
        #: Its catalog lists AMD's types beside NVIDIA's (an MI300X was rented on 2026-12-08, D309).
        accelerators=("cuda", "rocm"),
    )

    def __init__(
        self,
        api_key_env: str = "RUNPOD_API_KEY",
        base_url: str = _BASE_URL,
        graphql_url: str = _GRAPHQL_URL,
        timeout: float = 30.0,
        clouds: tuple[str, ...] | list[str] = _CLOUDS,
        assumed_download_mbps: float = 1000.0,
        assumed_reliability: float = 0.99,
        max_disk_gb: float = 1000.0,
        container_disk_gb: float = 20.0,
        volume_path: Optional[str] = "/opt/gpm/models",
        client: Optional[httpx.AsyncClient] = None,
        **_: Any,
    ):
        self.api_key_env = api_key_env
        self.base_url = base_url.rstrip("/")
        self.graphql_url = graphql_url
        self.clouds = tuple(str(c).upper() for c in clouds if str(c).upper() in _CLOUDS)
        #: Neither is reported by the provider; each offer says it was assumed.
        self.assumed_download_mbps = float(assumed_download_mbps)
        self.assumed_reliability = float(assumed_reliability)
        #: The catalog states no disk limit per GPU type; this is the most an offer claims.
        self.max_disk_gb = float(max_disk_gb)
        #: Of the disk the pool asks for, what the container keeps — wiped at every stop. The rest
        #: is the persistent volume at `volume_path`, which a park keeps.
        self.container_disk_gb = float(container_disk_gb)
        self.volume_path = volume_path or None
        if self.volume_path is None:
            # Everything on the container disk, which a stop wipes: nothing to park with.
            self.capabilities = dataclasses.replace(type(self).capabilities, parkable=False)
        #: The credential the supervisor handed in (D134); until it does, the environment's — a
        #: provider built by hand, outside a pool, still works.
        self._credential: Optional[str] = None
        self._handed = False
        self._client = client
        self._timeout = timeout
        #: Pod payloads seen recently, by id: status and connection come from the same payload,
        #: and within one control-loop pass the answer does not change.
        self._instances: dict[str, tuple[float, dict[str, Any]]] = {}
        self.instance_cache_s = 10.0
        #: The account's pod billing, fetched once per pass and shared by every pod.
        self._charges: Optional[tuple[float, dict[str, float]]] = None
        self.charges_window_days = 45
        #: A guard on the paginated pod listing: better to refuse than to act on half of it.
        self.max_instance_pages = 50
        #: Registry credentials this plug-in saved with RunPod, by the name it gave each (D183): one
        #: per login, made once and named on every pod that pulls from that registry.
        self._registries: dict[str, str] = {}
        #: The provider's `Retry-After`, honoured: until then no call is made.
        self._quiet_until = 0.0
        #: How long a log read listens: the stream stays open after its backfill.
        self.logs_window_s = 5.0
        #: The data centers that take a network volume, read at most once an hour: they change
        #: when the provider builds one, not between passes. A failed read is tried again sooner,
        #: since until it succeeds no offer says where a volume can follow it.
        self._volume_dcs: Optional[tuple[float, Optional[frozenset[str]]]] = None
        self.datacenters_cache_s = 3600.0
        self.datacenters_retry_s = 300.0
        #: Where a limit on countries is set (D392), how often a new pod is read again for the data
        #: center it was given, and how long between: one that still says none is destroyed.
        self.landing_reads = 5
        self.landing_wait_s = 2.0
        #: After a create that made a volume and then failed, how long the provider's Retry-After
        #: may hold up deleting it: waited out, rather than leave a volume billing behind.
        self.cleanup_wait_s = 30.0

    # --- plumbing ---

    def _key(self) -> Optional[str]:
        return self._credential if self._handed else os.environ.get(self.api_key_env)

    def _quiet(self, text: str) -> str:
        """The provider's own words, with the credential taken out should an answer echo it."""
        key = self._key()
        return text.replace(key, "[credential]") if key and len(key) >= 4 else text

    @property
    def credential_env(self) -> str:
        return self.api_key_env

    def set_credential(self, credential: Optional[str]) -> None:
        """Use this credential from the next call on (D134). A client built with the old one is
        dropped — closed once whatever is using it has finished, never mid-call."""
        if self._handed and (credential or None) == self._credential:
            return
        self._credential = credential or None
        self._handed = True
        old, self._client = self._client, None
        if old is not None:
            try:
                asyncio.get_running_loop().call_later(60, lambda: asyncio.ensure_future(old.aclose()))
            except RuntimeError:
                pass

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            key = self._key()
            if not key:
                raise ProviderAuthError(
                    "no credential is set for this provider: type one in on the Providers screen, or set "
                    f"{self.api_key_env} in the supervisor's environment"
                )
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
                timeout=httpx.Timeout(self._timeout),
                follow_redirects=False,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _rate_limited(self, method: str, path: str, response: httpx.Response) -> ProviderRateLimited:
        try:
            wait = max(0.0, float(response.headers.get("retry-after") or 0))
        except ValueError:
            wait = 0.0
        self._quiet_until = max(self._quiet_until, time.monotonic() + wait)
        exc = ProviderRateLimited(
            f"{method} {path}: rate limited ({self._quiet(_problem(response))})"
            + (f"; the provider asks for {wait:.0f}s before the next call" if wait else "")
        )
        exc.retry_after_s = wait  # type: ignore[attr-defined]
        return exc

    async def _send(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        """One request, its transport failures and the provider's typed answers raised; any other
        status is handed back for the caller to read."""
        wait = self._quiet_until - time.monotonic()
        if wait > 0:
            exc = ProviderRateLimited(f"{method} {path}: the provider asked for {wait:.0f}s more before the next call")
            exc.retry_after_s = wait  # type: ignore[attr-defined]
            raise exc
        try:
            response = await self.client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(f"{method} {path}: {self._quiet(str(exc))}") from exc
        if 300 <= response.status_code < 400:
            # Never quietly read a redirect's own body as the answer (D43).
            raise ProviderUnavailable(
                f"{method} {path}: unexpected redirect to {response.headers.get('location', '?')}"
            )
        if response.status_code == 401:
            raise ProviderAuthError(f"{method} {path}: the account credential was refused")
        if response.status_code == 429:
            raise self._rate_limited(method, path, response)
        return response

    def _fail(self, method: str, path: str, response: httpx.Response) -> ProviderError:
        words = self._quiet(_problem(response))
        if response.status_code == 403:
            return ProviderAuthError(f"{method} {path}: the credential does not allow this ({words})")
        if response.status_code >= 500:
            return ProviderUnavailable(f"{method} {path}: {response.status_code} {words}")
        return ProviderError(f"{method} {path}: {response.status_code} {words}")

    async def _call(self, method: str, path: str, *, missing_ok: bool = False, **kwargs: Any) -> Any:
        """A JSON answer, or a typed error. With `missing_ok`, a 404 is None."""
        response = await self._send(method, path, **kwargs)
        if response.status_code == 404 and missing_ok:
            return None
        if response.status_code >= 400:
            raise self._fail(method, path, response)
        if not response.content:
            return {}
        try:
            return response.json()
        except ValueError as exc:
            raise ProviderUnavailable(f"{method} {path}: response was not JSON") from exc

    async def _all_pages(self, path: str, field: str, params: Optional[dict[str, Any]] = None) -> list[dict[str, Any]]:
        """Every entry of a listing, over all its pages. A listing that does not end, or a page
        that is not a list, is refused rather than half believed: "could not list" is never
        "none" (D61). An answer without `pagination` is one page."""
        entries: list[dict[str, Any]] = []
        params = dict(params or {})
        for _ in range(self.max_instance_pages):
            payload = await self._call("GET", path, params=params or None)
            rows = payload.get(field) if isinstance(payload, dict) else None
            if not isinstance(rows, list):
                raise ProviderUnavailable(f"GET {path}: the answer carries no `{field}` list; refusing to read it as none")
            entries.extend(r for r in rows if isinstance(r, dict))
            page = payload.get("pagination") or {}
            if not page.get("hasNextPage"):
                return entries
            cursor = page.get("nextCursor")
            if not cursor:
                raise ProviderUnavailable(f"GET {path}: more pages are said to follow, with no cursor to them")
            params = {**params, "cursor": cursor}
        raise ProviderUnavailable(
            f"GET {path}: the listing did not end after {self.max_instance_pages} pages; "
            "refusing to act on a partial list"
        )

    # --- offers ---

    async def search_offers(self, query: OfferQuery) -> list[Offer]:
        """One offer per GPU type and cloud that can be rented now with the cards asked for.

        Asked once per cloud: the catalog's `availability` is computed for one cloud and one
        card count (`cloud`, `count`), so a single answer cannot speak for the other cloud.
        """
        if not query.on_demand:
            return []  # nothing here can be bid for
        if query.accelerators is not None and not query.accelerators:
            return []  # no cards' platform is allowed (D303): nothing could pass, so nothing is asked
        gpus = max(1, int(query.min_gpus))
        if query.max_gpus is not None and gpus > query.max_gpus:
            return []
        params: dict[str, Any] = {"include": "AVAILABILITY", "product": "POD", "count": gpus}
        if query.min_cuda_version is not None:
            # Stock and price scoped to hosts whose CUDA is this or later (D301): the pod is then
            # created held to it (`gpu.minCudaVersion`), so each offer can say it.
            params["minCudaVersion"] = query.min_cuda_version
        ram_per_card = self._ram_per_card(query.min_ram_gb, gpus)
        if ram_per_card is not None:
            # Stock scoped to hosts with this much of their own memory per card, as the pod is then
            # created held to (`gpu.minRamPerGpu`, the catalog multiplying it by `count` as the
            # create does), so each offer can say it (D301).
            params["minRamPerGpu"] = ram_per_card
        if query.allowed_countries is not None:
            # Stock, price and `dataCenters` scoped to these countries, by the catalog's own field for
            # it (D392). It has none for countries to leave out: those go by each data center's own.
            params["countryCodes"] = ",".join(query.allowed_countries)
        answers: list[tuple[str, list[Any]]] = []
        for cloud in self.clouds:
            if query.verified_only and cloud != "SECURE":
                continue
            payload = await self._call("GET", "/catalog/gpus", params={**params, "cloud": cloud})
            rows = payload.get("gpus") if isinstance(payload, dict) else None
            if not isinstance(rows, list):
                raise ProviderUnavailable("GET /catalog/gpus: the answer carries no `gpus` list")
            answers.append((cloud, rows))
        # Read after the catalog, so that its failure — even a rate limit — costs this search its
        # locations and never the search itself.
        volume_dcs = await self._volume_data_centers() if any(c == "SECURE" for c, _ in answers) else frozenset()
        found: list[Offer] = []
        for cloud, rows in answers:
            for row in rows:
                offer = self._to_offer(row, cloud, gpus, query, volume_dcs)
                if offer is not None:
                    found.extend(self._by_country(offer, query))
        found.sort(key=lambda o: (o.all_in_hourly, o.offer_id))
        return found[: max(0, int(query.limit))]

    async def _volume_data_centers(self) -> frozenset[str]:
        """The data centers that take a network volume (`networkVolumeTypes` not empty), or none
        when they cannot be read — a search goes on without them, its offers saying nowhere."""
        now = time.monotonic()
        cached = self._volume_dcs
        if cached is not None:
            fresh_for = self.datacenters_cache_s if cached[1] is not None else self.datacenters_retry_s
            if now - cached[0] < fresh_for:
                return cached[1] or frozenset()
        try:
            payload = await self._call("GET", "/catalog/datacenters")
            rows = payload.get("dataCenters") if isinstance(payload, dict) else None
            if not isinstance(rows, list):
                raise ProviderUnavailable("GET /catalog/datacenters: the answer carries no `dataCenters` list")
        except ProviderError as exc:
            log.warning("the data centers that take a network volume were not read (%s): "
                        "no offer says where a volume can follow it until they are", exc)
            self._volume_dcs = (now, None)
            return frozenset()
        found = frozenset(str(r["id"]) for r in rows
                          if isinstance(r, dict) and r.get("id") and r.get("networkVolumeTypes"))
        self._volume_dcs = (now, found)
        return found

    @staticmethod
    def _by_country(offer: Offer, query: OfferQuery) -> list[Offer]:
        """The offer, or — where the search limits countries (D392) — one for each allowed country
        it is in stock in, which says that country and is created only in its data centers. One in
        stock nowhere it can say (a Community type lists no data center) stays as one offer that
        says no country, for the pool to refuse in words; one in stock elsewhere alone is not offered."""
        if not query.limits_countries:
            return [offer]
        places = _stocked_by_country(offer.raw)
        allowed = [c for c in places if c is not None and query.allows_country(c)]
        if not allowed:
            return [offer] if None in places or not places else []
        return [dataclasses.replace(offer, offer_id=f"{offer.offer_id}@{country}", country=country,
                                    locations=tuple(dc for dc in offer.locations if dc in places[country]))
                for country in sorted(allowed)]

    @staticmethod
    def _locations(row: dict[str, Any], volume_dcs: frozenset[str]) -> tuple[str, ...]:
        """Where this GPU type is in stock — the catalog's `dataCenters`, computed for the cloud
        and card count asked — and a network volume can be made, sorted."""
        found = set()
        for entry in row.get("dataCenters") or []:
            if not isinstance(entry, dict) or not entry.get("id"):
                continue
            if str(entry.get("availability") or "NONE").upper() == "NONE":
                continue  # listed, but none free there now
            if str(entry["id"]) in volume_dcs:
                found.add(str(entry["id"]))
        return tuple(sorted(found))

    def _to_offer(self, row: dict[str, Any], cloud: str, gpus: int, query: OfferQuery,
                  volume_dcs: frozenset[str] = frozenset()) -> Optional[Offer]:
        side = cloud.lower()
        gpu_id = str(row.get("id") or "")
        name = str(row.get("name") or gpu_id)
        if not gpu_id or not row.get(side):
            return None
        if int((row.get("maxCount") or {}).get(side) or 0) < gpus:
            return None
        if str(row.get("availability") or "NONE").upper() == "NONE":
            return None  # absent is read as none: availability was asked for
        price = float((row.get("price") or {}).get(side) or 0)
        memory = float(row.get("memory") or 0)
        if price <= 0 or memory < query.min_gpu_memory_gb:
            return None
        hardware = f"{gpus}x {name}"
        if name in query.exclude_hardware or gpu_id in query.exclude_hardware:
            return None
        machine = f"{cloud}:{gpu_id}:{gpus}"
        if machine in query.avoid_machines:
            return None
        # A slice of a card (MIG), by its name: left out where whole cards are asked — an engine
        # whose server is sized by its card's memory, as `nvidia-smi` reads it, is not known to read
        # a slice's there rather than the whole card's (D301).
        card_slice = bool(_MIG_SLICE.search(gpu_id) or _MIG_SLICE.search(f" {name} "))
        if card_slice and query.whole_cards:
            return None
        # Who made the cards, as the catalog says (`manufacturer`): `UNKNOWN` is not guessed.
        accelerator = accelerator_of(row.get("manufacturer"))
        if query.accelerators is not None and accelerator not in query.accelerators:
            # Another maker's cards, or a type whose maker the catalog does not say (D303): the
            # pool would refuse it, so it is not offered.
            return None
        cuda = None
        if query.min_cuda_version is not None:
            # CUDA runs on NVIDIA's cards alone: another maker's — or one unknown — is never one,
            # whatever its stock was scoped to; nor is a type that lists no CUDA versions.
            if accelerator != "cuda":
                return None
            cuda = self._least_cuda(row, query.min_cuda_version)
            if cuda is None:
                return None  # none of this type free now on a host that new, or none said
        capability = _compute_capability(gpu_id) if accelerator == "cuda" else None
        if query.min_compute_capability is not None and (
                capability is None or _version_key(capability) < _version_key(query.min_compute_capability)):
            return None  # below the floor, or not known to be at it: the pool would refuse it (D301)
        ram_per_card = self._ram_per_card(query.min_ram_gb, gpus)
        per_gb_hourly = _DISK_PER_GB_MONTH / _HOURS_PER_MONTH
        # As `_split_disk` bills it: the volume, never below its floor, and the container disk on top
        # — at the most a pod is given beside the disk asked for, what lies outside the models
        # directory only taking from the volume. Where all of it does (an engine's own store of
        # models, D313), the container disk is the whole disk and the image's room, and the pod has
        # no volume (D365) — priced as if one were at its floor beside it, since the
        # offer does not know: so never less than what is billed beside the disk asked for.
        # Stopped, the volume alone bills, at its own rate. Without a volume, the disk asked for is
        # all container disk, and a pod is never stopped to keep it.
        kept = self.volume_path is not None
        beside = float(max(math.ceil(self.container_disk_gb), _IMAGE_ROOM_GB + _MIN_VOLUME_GB)) if kept else 0.0
        least = float(_MIN_VOLUME_GB) if kept else 0.0
        billed = max(float(query.min_disk_gb or 0), least)
        storage = per_gb_hourly * (billed + beside)
        parked_per_gb = _STOPPED_VOLUME_PER_GB_MONTH / _HOURS_PER_MONTH if kept else None
        all_in = price * gpus + storage
        if query.max_all_in_hourly is not None and all_in > query.max_all_in_hourly:
            return None
        # A network volume mounts only on a Secure Cloud pod: a Community offer can take none.
        secure = cloud == "SECURE"
        return Offer(
            offer_id=machine,
            machine_id=machine,
            hardware=hardware,
            gpus=gpus,
            gpu_memory_gb=memory,
            disk_gb=self.max_disk_gb,
            # On demand: the price is the price, and its own ceiling.
            min_bid_hourly=all_in,
            all_in_hourly=all_in,
            on_demand_hourly=all_in,
            storage_hourly=storage,
            storage_per_gb_hourly=per_gb_hourly,
            storage_beside_gb=beside,
            storage_least_gb=least,
            parked_storage_per_gb_hourly=parked_per_gb,
            parked_storage_hourly=parked_per_gb * billed if parked_per_gb is not None else None,
            # "No fees for data ingress or egress" (pricing and billing pages).
            download_per_gb=0.0,
            download_mbps=self.assumed_download_mbps,
            # The catalog reports CUDA versions per GPU type (in `raw`), not a driver. Where the
            # search asked for a least CUDA, the least the pod would be placed at (D301).
            accelerator=accelerator,
            card_slice=card_slice,
            driver_version=None,
            cuda_version=cuda,
            # Not in the catalog: NVIDIA's own table, by the type's id (`_COMPUTE_CAPABILITY`).
            compute_capability=capability,
            # The machine's own memory only where the search asked for some: the least the pod would
            # be placed with. None otherwise — the pool does not guess it.
            ram_gb=float(ram_per_card * gpus) if ram_per_card is not None else None,
            reliability=self.assumed_reliability,
            # Secure cloud is the provider's own data-centre hardware; community is hosted by
            # others. Read as "verified" — an interpretation, so it is said to be assumed.
            verified=secure,
            throughput_proxy=float(gpus),
            interruptible=False,
            bidding=False,
            assumed=("download_mbps", "reliability", "verified"),
            locations=self._locations(row, volume_dcs) if secure else (),
            volume_per_gb_hourly=_NETWORK_VOLUME_PER_GB_MONTH / _HOURS_PER_MONTH if secure else None,
            raw=row,
        )

    @staticmethod
    def _least_cuda(row: dict[str, Any], least: str) -> Optional[str]:
        """The least CUDA version, `least` or later, this GPU type is free on now — from the catalog's
        `cudaVersions`, asked with `minCudaVersion` — or None where it is free on none (D301). A row
        that lists none says nothing of the CUDA its hosts run — the catalog's AMD and `unknown`
        rows list none — and is None too: a scoped stock is no word that the type runs CUDA."""
        listed = row.get("cudaVersions")
        if not isinstance(listed, list):
            return None
        found = [str(v.get("version")) for v in listed
                 if isinstance(v, dict) and v.get("available") and _version_at_least(v.get("version"), least)]
        return min(found, key=_version_key) if found else None

    @staticmethod
    def _ram_per_card(least_gb: float, cards: int) -> Optional[int]:
        """The machine memory asked per card, in whole GB, so `cards` of it are at least `least_gb`
        — what the catalog's and the create's `minRamPerGpu` take — or None where none is asked."""
        if not least_gb or least_gb <= 0:
            return None
        return max(1, math.ceil(float(least_gb) / max(1, int(cards))))

    # --- creating ---

    def _split_disk(self, disk_gb: float, outside_gb: float = 0.0) -> tuple[int, Optional[int]]:
        """The disk asked for, as (container disk, persistent volume) in whole GB.

        The volume, at `volume_path` — where the pool's models directory is — is the disk asked for:
        the weights and their headroom, as the pool sized it. Less what the pool says lies outside the
        models directory (`outside_gb`, D300, D313) — an environment the machine's agent
        installs and the free disk it keeps there, an engine's own store of models — which the
        container disk then holds. The container disk is given on top: `container_disk_gb`, and at
        least that and the image's room — never taken from the volume. The volume once got the disk
        asked for less the container's 20 GB, smaller than the weights it was sized to hold.

        Where all of the disk lies outside the models directory — an engine's own store of models
        (Ollama's, ONNX Runtime's), a container build whose weights are in its image — nothing would
        land on a volume: the pod gets none, rather than one at the provider's floor, billed and never
        written to (found live, 2026-12-12). A stop then keeps nothing of it, as the volume kept
        nothing."""
        total = max(1, math.ceil(disk_gb))
        least_container = math.ceil(outside_gb + _IMAGE_ROOM_GB) if outside_gb > 0 else 1
        if self.volume_path is None:
            return max(total, least_container), None
        container = max(math.ceil(self.container_disk_gb), least_container)
        if outside_gb > 0 and math.ceil(outside_gb) >= total:
            return container, None
        return container, max(_MIN_VOLUME_GB, total - math.ceil(outside_gb))

    async def create(self, offer: Offer, spec: InstanceSpec, bid: Optional[float], *,
                     registry_login: Any = None) -> Instance:
        if bid is not None:
            raise ProviderError("RunPod rents on demand only: a pod is created at its listed price, never with a bid")
        cloud, _, rest = offer.offer_id.partition(":")
        gpu_id, _, count = rest.rpartition(":")
        count, _, country = count.partition("@")  # the one country it was offered in (D392)
        if cloud not in _CLOUDS or not gpu_id or not count.isdigit() or (country and country != offer.country):
            raise ProviderError(f"not an offer from this provider: {offer.offer_id!r}")
        registry = await self._registry_for(registry_login) if registry_login is not None else None
        try:
            if spec.volume is None:
                pod = await self._create_pod(offer, spec, cloud, gpu_id, int(count), registry=registry)
                return Instance(instance_id=str(pod["id"]), label=spec.label, machine_id=offer.machine_id, raw=pod,
                                location=_place(pod.get("dataCenterId")),
                                country=_data_center_country(pod.get("dataCenterId")))
            return await self._create_with_volume(offer, spec, cloud, gpu_id, int(count), registry=registry)
        except ProviderError:
            if registry is not None:
                # A credential deleted in the account since it was saved would fail every create:
                # its id is asked for again at the next.
                self._registries = {n: i for n, i in self._registries.items() if i != registry}
            raise

    async def _registry_for(self, login: Any) -> str:
        """The id of the registry credential RunPod keeps for `login`, saved with it the first time
        this plug-in needs it (D183). Named by the random key the pool gave the login when it was
        saved — nothing of the password shows in the name, and a login saved again is a new
        credential; the password is sent in this call alone, and taken out of any error."""
        name = "gpm-" + (login.key or hashlib.sha256(f"{login.registry}\n{login.username}".encode()).hexdigest()[:20])
        if name in self._registries:
            return self._registries[name]
        response = await self._send("POST", "/registries",
                                    json={"name": name, "username": login.username, "password": login.password})
        if response.status_code < 400:
            try:
                answer = response.json() if response.content else {}
            except ValueError:
                answer = None
            found = answer.get("id") if isinstance(answer, dict) else None
        elif response.status_code in (400, 409):
            # Saved before, by an earlier run of the pool: found by its name.
            listed = await self._call("GET", "/registries", missing_ok=True)
            rows = listed if isinstance(listed, list) else (listed or {}).get("registries") or []
            found = next((r.get("id") for r in rows if isinstance(r, dict) and r.get("name") == name), None)
            if found is None:
                raise ProviderError(f"RunPod would not keep the login for {login.registry}: "
                                    f"{login.scrub(self._quiet(_problem(response)))}")
        else:
            failed = self._fail("POST", "/registries", response)
            raise type(failed)(login.scrub(str(failed))) from None
        if not isinstance(found, str) or not found:
            raise ProviderError(f"RunPod kept the login for {login.registry} and gave no id for it")
        self._registries[name] = found
        return found

    async def _create_with_volume(self, offer: Offer, spec: InstanceSpec, cloud: str, gpu_id: str,
                                  count: int, registry: Optional[str] = None) -> Instance:
        """A pod with a network volume mounted (D139): the one named, or a new one made for it in
        a data center the offer can land in. Either the pod is in the volume's data center, or
        nothing this call made is left — never a pod elsewhere without its volume."""
        volume = spec.volume
        assert volume is not None
        if cloud != "SECURE":
            raise ProviderError(
                f"{offer.hardware} in {cloud} cloud cannot take a volume: RunPod mounts a network volume "
                "only on a Secure Cloud pod"
            )
        made = False
        if volume.volume_id:
            volume_id = volume.volume_id
            where = volume.location or await self._volume_location(volume_id)
            if offer.country is not None and _data_center_country(where) != offer.country:
                raise OfferGone(f"{offer.hardware} was offered in {offer.country}, and volume {volume_id} is in {_place(where)!r}")
            if offer.locations and where not in offer.locations:
                # The catalog says this GPU is not free there now: a pod asked for would be
                # refused, or placed elsewhere and given up — a rental for nothing.
                raise OfferGone(f"{offer.hardware} is not in stock in {where}, where volume {volume_id} is "
                                f"(in stock with a volume in: {', '.join(offer.locations)})")
        else:
            if volume.location and volume.location in offer.locations:
                where = volume.location
            elif offer.locations:
                where = offer.locations[0]
            else:
                raise OfferGone(f"{offer.hardware} is in stock in no data center that takes a network volume")
            size = max(_MIN_VOLUME_GB, math.ceil(volume.size_gb))
            if size > _MAX_NETWORK_VOLUME_GB:
                raise ProviderError(f"a network volume is at most {_MAX_NETWORK_VOLUME_GB} GB; {size} GB was asked for")
            volume_id = await self._create_volume(volume.label, size, where)
            made = True

        try:
            pod = await self._create_pod(offer, spec, cloud, gpu_id, count, network=(volume_id, volume.mount, where),
                                         registry=registry)
            pod_id = str(pod["id"])
            landed = _place(pod.get("dataCenterId"))
            if landed is None:
                # Created with its volume mounted, which the API places only in the volume's data
                # center; nothing contradicts that, but the answer did not confirm it either.
                log.warning("pod %s was created with volume %s and the answer does not say which data center "
                            "it is in; taken to be %s, where the volume is", pod_id, volume_id, where)
            elif landed != where:
                try:
                    await self.destroy(Instance(pod_id, label=spec.label))
                except ProviderError as exc:
                    raise ProviderUnavailable(
                        f"pod {pod_id} landed in {landed!r}, not in {where} where volume {volume_id} is, "
                        f"and could not be destroyed: {exc}"
                    ) from exc
                raise OfferGone(f"{offer.hardware} landed in {landed!r}, not in {where} where volume {volume_id} is: "
                                f"pod {pod_id} has been destroyed")
        except (Exception, asyncio.CancelledError) as exc:
            if made:
                left = await self._delete_new_volume(volume_id)
                if left is not None:
                    log.error("volume %s, made for a pod that was not created, could not be deleted: %s",
                              volume_id, left)
                    said = f"{exc}; and volume {volume_id}, made for it in {where}, could not be deleted: {left}"
                    if isinstance(exc, LandedElsewhere):
                        # Still what it is (D392): the pool must not ask for the like again at once.
                        raise LandedElsewhere(said, instance=exc.instance, still_there=exc.still_there) from exc
                    if not isinstance(exc, asyncio.CancelledError):
                        raise ProviderUnavailable(said) from exc
            raise
        return Instance(instance_id=pod_id, label=spec.label, machine_id=offer.machine_id, raw=pod,
                        volume_id=volume_id, location=landed or where, country=_data_center_country(landed or where))

    async def _create_pod(self, offer: Offer, spec: InstanceSpec, cloud: str, gpu_id: str, count: int,
                          network: Optional[tuple[str, str, str]] = None,
                          registry: Optional[str] = None) -> dict[str, Any]:
        """The pod itself, created and starting, or an error with nothing left behind. `network`
        is (volume, mount path, data center) for a pod that mounts a network volume."""
        if network is not None:
            # The volume holds what is kept; the pod has no persistent volume of its own (the two
            # are exclusive), so all of the disk asked for is container disk.
            container_gb, volume_gb = max(1, math.ceil(spec.disk_gb)), None
            if spec.outside_models_gb > 0:
                container_gb = max(container_gb, math.ceil(spec.outside_models_gb + _IMAGE_ROOM_GB))
        else:
            container_gb, volume_gb = self._split_disk(spec.disk_gb, spec.outside_models_gb)
        ports = [f"{int(p)}/tcp" for p in spec.ports]
        if "22/tcp" not in ports:
            ports.append("22/tcp")  # the pool reaches the host over SSH
        body: dict[str, Any] = {
            "name": spec.label,
            "image": spec.image,
            "cloud": cloud,
            "gpu": {"id": gpu_id, "count": count},
            "disk": container_gb,
            "ports": ports,
        }
        if spec.min_cuda_version is not None:
            # Placed only on a host whose CUDA is this or later (D301), as the offer was scoped.
            body["gpu"]["minCudaVersion"] = spec.min_cuda_version
        ram_per_card = self._ram_per_card(spec.min_ram_gb, count)
        if ram_per_card is not None:
            # Placed only on a host with this much memory of its own per card (D301): a placement
            # filter, not what the pod is given, which may be more.
            body["gpu"]["minRamPerGpu"] = ram_per_card
        if network is not None:
            volume_id, mount, where = network
            body["mounts"] = {"network": [{"volumeId": volume_id, "path": mount}]}
            body["dataCenterIds"] = [where]
        elif volume_gb is not None:
            body["mounts"] = {"persistent": {"size": volume_gb, "path": self.volume_path}}
        if offer.country is not None and network is None:
            # Only this country's data centers, by the create's own field for it (D392) — which the
            # provider calls preferred, so where the pod landed is read back below.
            allowed = sorted(_stocked_by_country(offer.raw).get(offer.country, ()))
            if not allowed:
                raise OfferGone(f"{offer.hardware} is in stock in no data center in {offer.country}")
            body["dataCenterIds"] = allowed
        if spec.env:
            body["env"] = {str(k): str(v) for k, v in spec.env.items()}
        if registry is not None:
            body["registry"] = registry  # the saved login's id: RunPod pulls the private image with it (D183)
        if spec.onstart:
            # The start-up script is the container's command. Its last line keeps the container
            # alive: a pod whose command returns is `EXITED`, and the script's work (the timer,
            # the engine) runs in the background.
            body["entrypoint"] = ["/bin/sh", "-c"]
            body["cmd"] = [f"{_SSH_DAEMON}\n{spec.onstart}\nwhile :; do sleep 3600; done"]
        place = f"{offer.hardware} in {cloud} cloud" + (f", {network[2]}" if network is not None else "")

        path = "/pods"
        try:
            response = await self._send("POST", path, json=body)
        except ProviderUnavailable as exc:
            # No answer is not a refusal: the pod may exist. Nothing may be left behind.
            raise await self._after_unclear(spec.label, exc) from exc

        if response.status_code == 400:
            words = self._quiet(_problem(response))
            if _NO_CAPACITY.search(words):
                raise OfferGone(f"{place}: no capacity now ({words})", response=answer_of(response, self._quiet))
            raise ProviderError(f"POST {path}: the provider refused the request ({words})")
        if response.status_code == 402:
            raise ProviderError(
                f"insufficient balance: the provider will not create a pod ({self._quiet(_problem(response))})"
            )
        if response.status_code == 403:
            # The create operation's own documentation: this account cannot use that GPU pool —
            # skip it and keep going. A credential without write access answers the same way.
            raise OfferGone(
                f"{place}: this account may not create it "
                f"({self._quiet(_problem(response))}; a read-only credential is also refused this way)",
                response=answer_of(response, self._quiet),
            )
        if response.status_code >= 500:
            raise await self._after_unclear(spec.label, self._fail("POST", path, response))
        if response.status_code >= 400:
            raise self._fail("POST", path, response)

        try:
            pod = response.json()
        except ValueError:
            pod = None
        if not isinstance(pod, dict) or not pod.get("id"):
            raise await self._after_unclear(spec.label, ProviderUnavailable(f"POST {path}: the answer names no pod"))
        pod_id = str(pod["id"])
        status = str(pod.get("status") or "").upper()
        if status in ("ERROR", "TERMINATED", "EXITED"):
            # Created and not starting: ended now, rather than handed back half-made.
            try:
                await self.destroy(Instance(pod_id, label=spec.label))
            except ProviderError as exc:
                raise ProviderUnavailable(
                    f"pod {pod_id} was created {status.lower()} and could not be destroyed: {exc}"
                ) from exc
            raise ProviderError(f"pod {pod_id} was created {status.lower()}, and has been destroyed")
        self._remember(pod)
        if offer.country is not None:
            await self._landed_in_country(pod, spec.label, offer)
        return pod

    async def _landed_in_country(self, pod: dict[str, Any], label: str, offer: Offer) -> None:
        """The provider chose the pod's data center: read which it was, and destroy a pod in another
        country than its offer said, or one that does not say (D392) — never handed back."""
        pod_id = str(pod["id"])
        try:
            for _ in range(self.landing_reads):
                if pod.get("dataCenterId"):
                    break
                await asyncio.sleep(self.landing_wait_s)
                self._instances.pop(pod_id, None)
                try:
                    pod.update(await self._pod(pod_id))
                except ProviderError as exc:
                    log.warning("pod %s: its data center could not be read yet: %s", pod_id, exc)
            where = pod.get("dataCenterId")
            country = _data_center_country(where)
            if country == offer.country:
                return
            said = f"landed in {_place(where)!r}" if where else "does not say which data center it is in"
            said += f", and its offer was for {offer.country}"
        except asyncio.CancelledError:
            try:
                await self.destroy(Instance(pod_id, label=label))
            except ProviderError as exc:
                log.error("pod %s, given up while its data center was read, could not be destroyed: %s", pod_id, exc)
            raise
        made = Instance(pod_id, label=label, machine_id=offer.machine_id, location=_place(where), country=country)
        try:
            await self.destroy(made)
        except ProviderError as exc:
            raise LandedElsewhere(f"{offer.hardware}: pod {pod_id} {said}: it is still there, as it could not be "
                                  f"destroyed: {exc}", instance=made, still_there=True) from exc
        raise LandedElsewhere(f"{offer.hardware}: pod {pod_id} {said}: it has been destroyed", instance=made)

    async def _after_unclear(self, label: str, cause: ProviderError) -> ProviderError:
        """After a create whose outcome is not known: end whatever the label names, then report
        the cause. If that cannot be proved, say so — "could not check" is never "nothing there"."""
        try:
            ended = await self._destroy_by_label(label)
        except ProviderError as exc:
            return ProviderUnavailable(f"{cause}; and whether a pod was left behind could not be checked: {exc}")
        if ended:
            return type(cause)(f"{cause} — but created {', '.join(ended)}, which has been destroyed")
        return cause

    async def _destroy_by_label(self, label: str) -> list[str]:
        ended = []
        for instance in await self.list_instances(label):
            if instance.label == label:
                await self.destroy(instance)
                ended.append(instance.instance_id)
        return ended

    # --- state ---

    def _remember(self, entry: dict[str, Any]) -> None:
        if entry.get("id") is not None:
            self._instances[str(entry["id"])] = (time.monotonic(), entry)

    async def _pod(self, instance_id: str) -> dict[str, Any]:
        cached = self._instances.get(instance_id)
        if cached is not None and time.monotonic() - cached[0] < self.instance_cache_s:
            return cached[1]
        entry = await self._call("GET", f"/pods/{instance_id}", missing_ok=True)
        if not isinstance(entry, dict) or not entry.get("id"):
            self._instances.pop(instance_id, None)
            return {}
        self._remember(entry)
        return entry

    @staticmethod
    def _machine_of(entry: dict[str, Any]) -> Optional[str]:
        gpu = entry.get("gpu") or {}
        if not entry.get("cloud") or not gpu.get("id"):
            return None
        return f"{entry['cloud']}:{gpu['id']}:{int(gpu.get('count') or 1)}"

    async def list_instances(self, label_prefix: str) -> list[Instance]:
        """Every pod on the account whose name carries this prefix, running or stopped.

        The listing has no name filter, so every page is read and filtered here; a listing that
        does not end, or a page that is not a list of pods, is refused rather than half believed.
        A `TERMINATED` pod is gone and is not listed: the pool verifies a destroy by listing again.
        """
        found = []
        for entry in await self._all_pages("/pods", "pods", {"limit": 1000}):
            label = str(entry.get("name") or "")
            if not label.startswith(label_prefix) or str(entry.get("status") or "").upper() == "TERMINATED":
                continue
            self._remember(entry)
            found.append(Instance(instance_id=str(entry.get("id")), label=label,
                                  machine_id=self._machine_of(entry), raw=entry,
                                  location=_place(entry.get("dataCenterId")),
                                  country=_data_center_country(entry.get("dataCenterId"))))
        return found

    async def status(self, instance: Instance) -> InstanceStatus:
        entry = await self._pod(instance.instance_id)
        if not entry:
            return InstanceStatus(state=InstanceState.GONE)
        said = str(entry.get("status") or "").upper()
        if said == "RUNNING":
            state = InstanceState.RUNNING
        elif said in ("EXITED", "ERROR"):
            state = InstanceState.STOPPED
        elif said == "TERMINATED":
            state = InstanceState.GONE
        else:  # PROVISIONING, STARTING, or a word this client does not know yet
            state = InstanceState.SCHEDULING
        cost = entry.get("cost")
        return InstanceStatus(
            state=state,
            # The provider keeps no record of intent: whether the pool or the provider stopped it
            # is the supervisor's own record to say (supervisor.md §1.2).
            stopped_by_provider=None,
            bid_hourly=float(cost) if cost else None,
            detail=f"status {said or '?'}",
            # `args` is the container's command as stored: the start-up script, where one was given.
            startup_material=bool(entry["args"]) if "args" in entry else None,
            country=_data_center_country(entry.get("dataCenterId")),
        )

    async def connection(self, instance: Instance) -> ConnectionInfo:
        """SSH straight to the pod's published `22/tcp` — never the provider's SSH proxy, which
        carries an interactive shell only and no forwarding."""
        entry = await self._pod(instance.instance_id)
        direct = (entry.get("ssh") or {}).get("direct") or {}
        if direct.get("host") and direct.get("port"):
            return ConnectionInfo(ssh_host=str(direct["host"]), ssh_port=int(direct["port"]),
                                  ssh_user=str(direct.get("username") or "root"))
        for port in (entry.get("runtime") or {}).get("ports") or []:
            if port.get("private") == 22 and port.get("public") and port.get("ip"):
                return ConnectionInfo(ssh_host=str(port["ip"]), ssh_port=int(port["public"]), ssh_user="root")
        return ConnectionInfo()

    async def set_bid(self, instance: Instance, bid: float) -> None:
        raise ProviderError("RunPod rents on demand only: there is no bid to change")

    async def _action(self, instance: Instance, action: str) -> httpx.Response:
        path = f"/pods/{instance.instance_id}/action"
        response = await self._send("POST", path, json={"action": action})
        self._instances.pop(instance.instance_id, None)
        return response

    async def start(self, instance: Instance) -> None:
        path = f"/pods/{instance.instance_id}/action"
        response = await self._action(instance, "start")
        if response.status_code in (400, 409, 422):
            raise ProviderError(
                f"POST {path}: the pod could not be started ({self._quiet(_problem(response))}) — "
                "its machine may no longer have a free GPU"
            )
        if response.status_code >= 400:
            raise self._fail("POST", path, response)

    async def stop(self, instance: Instance) -> None:
        path = f"/pods/{instance.instance_id}/action"
        response = await self._action(instance, "stop")
        if response.status_code == 409:
            # Not a valid action now — fine if that is because it is already stopped.
            if (await self.status(instance)).state == InstanceState.STOPPED:
                return
        if response.status_code >= 400:
            raise self._fail("POST", path, response)

    async def destroy(self, instance: Instance) -> None:
        """Idempotent: a pod the provider no longer knows is already gone."""
        path = f"/pods/{instance.instance_id}"
        response = await self._send("DELETE", path)
        self._instances.pop(instance.instance_id, None)
        if response.status_code == 404:
            return
        if response.status_code >= 400:
            raise self._fail("DELETE", path, response)

    async def instance_logs(self, instance: Instance, tail: int = 60) -> Optional[str]:
        """The pod's own output, newest `tail` lines (D78), from its server-sent event stream.

        The stream stays open after its backfill, so it is read for a bounded time. Each event's
        `data:` is the provider's `{"source", "line", "ts"}`; the line is kept, as text.
        """
        lines: list[str] = []
        path = f"/pods/{instance.instance_id}/logs"

        async def read() -> bool:
            async with self.client.stream(
                "GET", path, params={"tail": max(0, min(int(tail), 5000))},
                headers={"Accept": "text/event-stream"},
            ) as response:
                if response.status_code != 200:
                    return False
                async for raw in response.aiter_lines():
                    if not raw.startswith("data:"):
                        continue
                    data = raw[5:].strip()
                    try:
                        event = json.loads(data)
                    except ValueError:
                        lines.append(data)
                        continue
                    if isinstance(event, dict):
                        text = str(event.get("line") or "")
                        lines.append(f"[system] {text}" if event.get("source") == "system" else text)
                    else:
                        lines.append(data)
            return True

        try:
            if time.monotonic() < self._quiet_until:
                return None
            ok = await asyncio.wait_for(read(), timeout=self.logs_window_s)
        except asyncio.TimeoutError:
            ok = True  # the backfill came, and the stream stayed open — as it does
        except (httpx.HTTPError, ProviderError):
            return None
        if not ok or not lines:
            return None
        return self._quiet("\n".join(lines[-tail:]))

    # --- volumes (D139) ---

    async def _network_volumes(self) -> list[dict[str, Any]]:
        return await self._all_pages("/network-volumes", "networkVolumes")

    async def list_volumes(self, label_prefix: str) -> list[VolumeInfo]:
        """Every network volume whose name carries this prefix. A network volume is in one data
        center and on no machine, so its `machine_id` is that data center too."""
        found = []
        for entry in await self._network_volumes():
            name = str(entry.get("name") or "")
            if not entry.get("id") or not name.startswith(label_prefix):
                continue
            size = float(entry.get("size") or 0)
            where = str(entry.get("dataCenter") or "") or None
            found.append(VolumeInfo(
                volume_id=str(entry["id"]), machine_id=where or "", label=name, size_gb=size,
                hourly=size * _NETWORK_VOLUME_PER_GB_MONTH / _HOURS_PER_MONTH, location=where,
            ))
        return found

    async def delete_volume(self, volume_id: str) -> None:
        """Idempotent: a volume the provider no longer knows is already gone."""
        path = f"/network-volumes/{volume_id}"
        response = await self._send("DELETE", path)
        if response.status_code == 404:
            return
        if response.status_code >= 400:
            raise self._fail("DELETE", path, response)

    async def _volume_location(self, volume_id: str) -> str:
        """The data center of a volume the pool names without saying where it is."""
        entry = await self._call("GET", f"/network-volumes/{volume_id}", missing_ok=True)
        if not isinstance(entry, dict) or not entry.get("id"):
            raise ProviderError(f"volume {volume_id} does not exist")
        if not entry.get("dataCenter"):
            raise ProviderUnavailable(f"GET /network-volumes/{volume_id}: the answer says no data center")
        return str(entry["dataCenter"])

    async def _create_volume(self, name: str, size_gb: int, where: str) -> str:
        """A new network volume, or an error with nothing left behind.

        Names need not be unique, so after a create whose outcome is not known, a volume is
        ended only if it was not there before: what is there before is read first."""
        before = {str(v.get("id")) for v in await self._network_volumes()}
        path = "/network-volumes"
        try:
            response = await self._send("POST", path, json={"name": name, "size": size_gb, "dataCenter": where})
        except ProviderUnavailable as exc:
            raise await self._after_unclear_volume(name, where, before, exc) from exc
        if response.status_code in (400, 422):
            words = self._quiet(_problem(response))
            if _NO_CAPACITY.search(words):
                raise OfferGone(f"no network volume can be made in {where} now ({words})")
            raise ProviderError(f"POST {path}: the provider refused the volume ({words})")
        if response.status_code == 402:
            raise ProviderError(
                f"insufficient balance: the provider will not create a volume ({self._quiet(_problem(response))})"
            )
        if response.status_code >= 500:
            raise await self._after_unclear_volume(name, where, before, self._fail("POST", path, response))
        if response.status_code >= 400:
            raise self._fail("POST", path, response)
        try:
            entry = response.json()
        except ValueError:
            entry = None
        if not isinstance(entry, dict) or not entry.get("id"):
            raise await self._after_unclear_volume(
                name, where, before, ProviderUnavailable(f"POST {path}: the answer names no volume"))
        return str(entry["id"])

    async def _after_unclear_volume(self, name: str, where: str, before: set[str],
                                    cause: ProviderError) -> ProviderError:
        """After a volume create whose outcome is not known: delete any volume of that name in
        that data center that was not there before, then report the cause."""
        try:
            ended = []
            for entry in await self._network_volumes():
                volume_id = str(entry.get("id") or "")
                if (volume_id and volume_id not in before and str(entry.get("name") or "") == name
                        and str(entry.get("dataCenter") or "") == where):
                    await self.delete_volume(volume_id)
                    ended.append(volume_id)
        except ProviderError as exc:
            return ProviderUnavailable(f"{cause}; and whether a volume was left behind could not be checked: {exc}")
        if ended:
            return type(cause)(f"{cause} — but created volume {', '.join(ended)}, which has been deleted")
        return cause

    async def _delete_new_volume(self, volume_id: str) -> Optional[str]:
        """Delete a volume this create made, and check it is gone. None when it is; otherwise
        why not, for the error to say."""
        wait = self._quiet_until - time.monotonic()
        if 0 < wait <= self.cleanup_wait_s:
            # The pod create was rate limited: the delete would be refused the same way.
            await asyncio.sleep(wait)
        try:
            await self.delete_volume(volume_id)
            still = await self._call("GET", f"/network-volumes/{volume_id}", missing_ok=True)
        except ProviderError as exc:
            return str(exc)
        if isinstance(still, dict) and still.get("id"):
            return "the provider still lists it after its delete"
        return None

    # --- money ---

    async def _charges_by_pod(self) -> dict[str, float]:
        cached = self._charges
        if cached is not None and time.monotonic() - cached[0] < self.instance_cache_s:
            return cached[1]
        today = datetime.datetime.now(datetime.timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        start = today - datetime.timedelta(days=self.charges_window_days)
        # The window's end with its start, always: RunPod refuses a start without an end (`400
        # startTime and endTime must be provided together`, found live 2026-12-09, D318). The
        # start of tomorrow, so today's records are in it.
        end = today + datetime.timedelta(days=1)
        payload = await self._call(
            "GET", "/billing/pods",
            params={"bucketSize": "day", "startTime": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "endTime": end.strftime("%Y-%m-%dT%H:%M:%SZ")},
        )
        records = payload.get("records") if isinstance(payload, dict) else None
        if not isinstance(records, list):
            raise ProviderUnavailable("GET /billing/pods: the answer carries no `records` list")
        totals: dict[str, float] = {}
        for row in records:
            pod = str((row or {}).get("podId") or "")
            if pod:
                totals[pod] = totals.get(pod, 0.0) + float(row.get("totalAmount") or 0.0)
        self._charges = (time.monotonic(), totals)
        return totals

    async def reported_charges(self, instance: Instance) -> Optional[Charges]:
        """What the provider has billed this pod so far, over its daily records.

        One request serves every pod in a pass. No record at all is None, not zero, so the cap
        margin does not narrow on a figure that has not arrived — and records lag: a pod held for
        eleven minutes had none five minutes after its release (found live 2026-12-09, D318).
        """
        totals = await self._charges_by_pod()
        if instance.instance_id not in totals:
            return None
        return Charges(total=totals[instance.instance_id], as_of=time.time())

    async def account(self) -> AccountStatus:
        """The credential checked with a cheap v2 read; the balance from GraphQL, where it can be
        read — its failure leaves the credit unknown, never the credential invalid."""
        await self._call("GET", "/pods", params={"limit": 1})
        credit, why = await self._balance()
        return AccountStatus(credential_valid=True, credit_remaining=credit,
                             detail=None if credit is not None else f"balance not read: {why}")

    async def _balance(self) -> tuple[Optional[float], str]:
        try:
            response = await self.client.post(
                self.graphql_url, json={"query": "query { myself { clientBalance } }"},
            )
        except httpx.HTTPError as exc:
            return None, self._quiet(str(exc))[:200]
        if response.status_code != 200:
            return None, f"GraphQL answered {response.status_code}"
        try:
            said = response.json()
            balance = ((said.get("data") or {}).get("myself") or {}).get("clientBalance")
        except (ValueError, AttributeError):
            return None, "GraphQL answered something that is not JSON"
        if balance is None:
            errors = said.get("errors") if isinstance(said, dict) else None
            words = json.dumps(redacted(errors))[:200] if errors else "no clientBalance in the answer"
            return None, self._quiet(words)
        try:
            return float(balance), ""
        except (TypeError, ValueError):
            return None, "clientBalance is not a number"

    def self_terminate_request(self, action: str = "destroy") -> SelfTerminateRequest:
        """Made *on the pod*, with the pod-scoped key the provider put there — never the account
        key. Both names are the pod's own environment, expanded on the host."""
        if action == "destroy":
            return SelfTerminateRequest(
                method="DELETE",
                url=f"{self.base_url}/pods/$RUNPOD_POD_ID",
                headers={"Authorization": "Bearer $RUNPOD_API_KEY"},
            )
        return SelfTerminateRequest(
            method="POST",
            url=f"{self.base_url}/pods/$RUNPOD_POD_ID/action",
            headers={"Authorization": "Bearer $RUNPOD_API_KEY", "Content-Type": "application/json"},
            body='{"action": "stop"}',
        )
