"""The supervisor: the half of the pool that is allowed to be slow.

docs/spec/supervisor.md §1 and §3. It does the blocking, failure-prone work — tunnels, probes,
and from stage 2b providers, bidding and tear-down — and publishes the host table the router
reads. The two processes never call each other.

Stage 2a is the split itself: no provider, no lease, nothing that can spend. Every host here
comes from configuration.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import os
import socket
import statistics
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import httpx

from .. import hosted_credentials, hub_access, strategies, video_jobs, voices, whole_answer
from ..catalog import ResolvedVariant, literal_variants_for_host, variants_for_host
from ..config import (
    AUTO_ENGINE,
    AUTO_ENGINES,
    AgentConfig,
    ConfigError,
    HostConfig,
    PoolConfig,
    load_config,
    rented_profile_models,
)
from ..configplan import ConfigStore
from ..db import Database, HostCounters, HostRow, HostTable, SupervisorLock
from ..directory import Directory, machine_platform, record_measurements, with_memory_figures
from ..engines import SOURCE_VIDEO, VIDEO, Engine, get_engine, takes_models_by_restart
from ..ledger import EventLog, LeaseStore, SpendLedger
from ..models import RENTED_KINDS, HostState
from ..providers.base import ProviderAuthError, ProviderError, takes_credential
from ..transports import SshTunnel, tunnel_maker
from ..uploads import UploadStore, digest_of
from . import agents
from .card_watch import BEGAN, CardWatch
from .make_room import RoomMaker
from .renting import Fleet
from .upgrades import EngineUpgrades

log = logging.getLogger("gpm.supervisor")
#: Programs' requests answered per look of the watcher, and per pass (D117).
REQUESTS_PER_LOOK = 4
#: How often the voices whose key reaches nothing any more are removed, and stray files swept (S24).
VOICES_SWEEP_S = 30.0


#: A queued video job that does not ask for a clip without sound (D376), by its row's
#: inputs as the router wrote them, unparsed: the rows may hold megabytes of pictures or a clip.
_NOT_SILENT = "(request IS NULL OR instr(request, '\"sound\": false') = 0)"


def _job_inputs(request: Any) -> dict[str, Any]:
    """A queued job's inputs, as the router wrote them; nothing where they cannot be read."""
    try:
        inputs = json.loads(request or "{}")
    except ValueError:
        return {}
    return inputs if isinstance(inputs, dict) else {}


def _size_words(size: int) -> str:
    """A size in words: gigabytes, or megabytes or kilobytes under one."""
    if size >= 10**9:
        return f"{size / 1e9:.1f} GB"
    if size >= 10**6:
        return f"{size / 1e6:.1f} MB"
    return f"{size / 1e3:.0f} kB"


def _duration_words(seconds: float) -> str:
    """A time still to go, roughly."""
    if seconds >= 5400:
        return f"{seconds / 3600:.1f} hours"
    if seconds >= 90:
        return f"{seconds / 60:.0f} minutes"
    return f"{max(seconds, 1):.0f} seconds"

class ProviderCredentialMissing(Exception):
    """Rented capacity is configured and the provider will not accept this process's credential.
    Raised at start, before anything is adopted, swept or published."""


@dataclasses.dataclass
class SupervisedHost:
    """What the supervisor knows about one host. The router has its own view."""

    config: HostConfig
    client: httpx.AsyncClient
    variants: dict[str, tuple[ResolvedVariant, ...]]
    dial_url: str
    tunnel: Optional[SshTunnel] = None
    state: HostState = HostState.UNREACHABLE
    resident: frozenset[str] = frozenset()
    available: frozenset[str] = frozenset()
    #: What each build accepts, as the engine reported it (D143), and for which builds, when.
    observed: dict[str, frozenset[str]] = dataclasses.field(default_factory=dict)
    observed_for: frozenset[str] = frozenset()
    observed_at: float = 0.0
    #: The last answer from this host's agent, if it has one (docs/spec/host-agent.md).
    agent: Optional[agents.AgentView] = None
    #: The forward to an agent that sits on the far side of this host's SSH tunnel.
    agent_tunnel: Optional[SshTunnel] = None
    last_error: Optional[str] = None
    last_probe_at: Optional[float] = None
    #: The builds of its set it could not serve at the last probe whose engine answered — still
    #: being fetched or loaded, or failed (D277). A host serves its others meanwhile; said per model
    #: in its status, never as its `last_error`. Empty while its engine does not answer.
    not_ready: frozenset[str] = frozenset()
    #: Its pinned builds on disk and not loaded yet that it serves meanwhile (D283): its engine
    #: loads a model on first use, and its agent's report lists them held pinned with no failure —
    #: routed as on demand until loaded, the agent still told to pin them. Empty while its engine
    #: does not answer.
    pinned_loading: frozenset[str] = frozenset()
    #: What of it the decision log was last told while the host was ready (D277); None where it was
    #: not ready since, so each model is said again when it is.
    not_ready_said: Optional[frozenset[str]] = None
    #: Where the engine versions its agent installs stand (S9, D153): `engine.install`.
    install: Optional[dict[str, Any]] = None
    #: Whether the engine answered at the last probe — what an upgrade's check reads.
    engine_answers: bool = False
    #: The engine its agent chose from the machine (`engine.choice`, D161) — None until it has
    #: said, or where it names its engine itself; kept while the agent is silent, since the machine
    #: has not changed by that. The host's engine under `auto`; elsewhere only compared with the
    #: one configured.
    chosen_engine: Optional[str] = None
    #: An engine its owner installed, started by its agent once its models are on disk (D160):
    #: the set it was last asked to start on, when, and when the same set may be asked for again
    #: (None: never — it was started, or is being asked for now).
    restarted_for: Optional[frozenset[str]] = None
    restart_asked_at: Optional[float] = None
    restart_again_at: Optional[float] = None
    #: A restart through the agent in flight — the pool's (D160) or an operator's: one at a time.
    restart_task: Optional[asyncio.Task] = None
    #: The platform its agent last found on the machine (`apple-silicon`, `cuda`, `rocm`), kept
    #: while its answers name none: a machine does not lose its cards between two looks, and an
    #: answer of "none" during a driver fault must not narrow its set (D289). Since this start.
    platform_found: frozenset[str] = frozenset()
    #: Whether its set is held back because its agent cannot read its cards (D289), so the event
    #: is said once, not every pass.
    held_for_cards: bool = False
    #: When the host table first said it out of service since it last served (D306): its agent is
    #: told to unload once the router has read the table after that and has no request on it.
    out_of_service_since: Optional[float] = None
    #: Where its memory stands while out of service (D306) — `{memory, detail, loaded}` — as the last
    #: pass found it; None in service.
    memory: Optional[dict[str, Any]] = None
    #: What of that the decision log was last told, so each change is said once, never each pass.
    memory_said: Optional[str] = None
    #: Whether its agent last said it keeps its models unloaded as out of service — in its facts at
    #: every look, or its answer to a set (D306): a host returned whose agent has not taken its set
    #: again says so, since its agent keeps its engine stopped. Kept only while the agent is silent.
    agent_left_out: bool = False

    @property
    def host_id(self) -> str:
        return self.config.id

    @property
    def agent_endpoint(self) -> Optional[AgentConfig]:
        """The agent as it is actually dialled: where configuration gave a port on the far
        side of the tunnel, the pool's own forwarded loopback port."""
        agent = self.config.agent
        if agent is None or self.agent_tunnel is None:
            return agent
        return agent.model_copy(update={"url": self.agent_tunnel.local_url, "remote_port": None})

    @property
    def capabilities(self) -> frozenset[str]:
        """The configured list, with the platform the agent found where it names none."""
        return agents.effective_capabilities(self.config.capabilities, self.agent, self.platform_found)

    @property
    def required_tags(self) -> frozenset[str]:
        """Its preferred variant of every model in the pool's set (spec §3)."""
        return frozenset(variants[0].tag for variants in self.variants.values() if variants)

    def _residency_by_tag(self) -> dict[str, str]:
        """Each build's residency, by tag (D272): as its model's `models` entry says, else as the
        host's `residency` says. One build two models name, held two ways, is held pinned: the
        operator asked for it kept, and nothing unloads it."""
        found: dict[str, str] = {}
        for name, variants in self.variants.items():
            said = self.config.residency_of(name)
            for variant in variants:
                if found.get(variant.tag) != "pinned":
                    found[variant.tag] = said
        return found

    def residency_of(self, tag: str) -> str:
        """How this host holds one of its builds (D272)."""
        return self._residency_by_tag().get(tag, self.config.residency)

    @property
    def model_residency(self) -> dict[str, str]:
        """Each build held otherwise than the host's `residency` says, by tag (D272) — what the
        router routes it by and what the agent is told."""
        return {tag: said for tag, said in self._residency_by_tag().items() if said != self.config.residency}

    @property
    def routing_residency(self) -> dict[str, str]:
        """`model_residency` as the router is to route by it: a pinned build its agent is loading
        on an engine that loads on first use is routed as on demand until it is loaded (D283). The
        agent is told `model_residency`, never this."""
        by_tag = {**self._residency_by_tag(), **{tag: "on_demand" for tag in self.pinned_loading}}
        return {tag: said for tag, said in by_tag.items() if said != self.config.residency}

    @property
    def servable(self) -> frozenset[str]:
        """The tags a request may be routed here for, as the router reads them (`Host.servable`):
        a pinned build while loaded, an on-demand one while on disk (D272), a pinned one its agent
        is loading while on disk too (D283)."""
        by_tag = self._residency_by_tag()
        return self.resident | self.pinned_loading | {tag for tag in self.available
                                                      if by_tag.get(tag, self.config.residency) == "on_demand"}

    @property
    def covers_its_set(self) -> bool:
        """Ready and serving every model it holds — what the pool's capacity counts (D277): a host
        still fetching one of them is counted as before it served any, so the capacity measured
        against a lease, and a rented host's tear-down as surplus, never lean on a model it lacks."""
        return self.state is HostState.READY and not self.not_ready

    def serves(self, model: str) -> bool:
        """Whether a request for `model` may be routed here now (D277): a host is ready while any
        of its models is, so being ready no longer says this one is."""
        servable = self.servable
        return any(variant.tag in servable for variant in self.variants.get(model, ()))


class Supervisor:
    #: After a restart request that did not take, how long before asking again (D160, as D97).
    RESTART_RETRY_S = 120.0
    #: After one whose outcome is not known — the engine not answering yet, another restart in
    #: progress there, or no answer in time — how long before the same set is asked for again,
    #: if its models still wait. As long as an agent gives its own vLLM to serve what it was
    #: started with (30 minutes): asking sooner would cut off an engine still loading, and one that
    #: loads for longer than the pause would be started over and over and never serve.
    RESTART_UNCONFIRMED_S = 1800.0

    def __init__(
        self,
        config: PoolConfig,
        database: Database,
        provider: Optional[object] = None,
        config_path: Optional[str] = None,
    ):
        self.config = config
        self.config_path = Path(config_path) if config_path else None
        #: Present only when the pool was started from a file — the console edits it *through*
        #: the API and holds no settings of its own.
        self.store = ConfigStore(self.config_path) if self.config_path else None
        self._config_mtime = self.config_path.stat().st_mtime if self.config_path else None
        self.db = database
        #: The models no machine is rented for, for want of a hub token, as last published (D395).
        self._not_rented_said: Optional[dict[str, str]] = None
        # Every engine this pool runs (D93); `self.engine` stays the pool's own, for the
        # questions that are not about one host.
        self.engines: dict[str, Engine] = {
            name: get_engine(name) for name in config.engines_in_use()
        }
        self.engine: Engine = self.engines[config.engine]
        self.table = HostTable(database)
        self.counters = HostCounters(database)
        #: Engine upgrades on hosts whose agent installs the engine (S9, D153).
        self.upgrades = EngineUpgrades()
        #: A host that has served nothing since the supervisor started is quiet from then, not
        #: for ever: an upgrade never follows a start-up at once.
        self._started_at = time.time()
        self.lock = SupervisorLock(
            database,
            pool=config.pool.name,
            owner=f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}",
        )
        self.leases = LeaseStore(database)
        self.events = EventLog(database)
        self.spend = SpendLedger(database)
        self.hosts: dict[str, SupervisedHost] = {}
        # The model directory (D101), refreshed from here and read by both processes.
        self.directory = Directory(database, lambda: self.config)
        self.passes = 0
        #: True while the provider could not be asked which rented hosts still exist (D61).
        self._adoption_pending = False
        self._saturated_passes = 0
        #: Saturated passes in a row, per demand (D115); None is the shared workload.
        self._saturated_by: dict[Optional[str], int] = {}
        self._stopping = False
        #: How a forward is opened: by the forwarder, where the pool has one (D110), else here.
        self.make_tunnel = tunnel_maker(config, database)
        #: When the forwarder was last started from here, so a missing one is not started every
        #: pass while it is still coming up.
        self._forwarder_started_at = 0.0
        #: Tests replace how the forwarder is started; nothing else does.
        self.spawn_forwarder = self._spawn_forwarder
        for host_config in config.hosts:
            self.hosts[host_config.id] = self._build(host_config)

        #: Absent `rented` means the pool has no way to spend at all.
        self.fleet: Optional[Fleet] = None
        #: Each connection's credential, and connections changing while it runs (D130, D135).
        from .connections import ProviderAccounts

        self.accounts = ProviderAccounts(self)
        #: What is left in each provider account, read or typed, counted down (D188).
        from .balances import Balances

        self.balances = Balances(self)
        #: A hosted budget nearly spent, and spent, said once a period in the event log (D375).
        from .budget_alerts import BudgetAlerts

        self.budget_alerts = BudgetAlerts(self)
        #: Why renting added to the file while the pool ran could not start, or None (D173).
        self.renting_problem: Optional[str] = None
        if config.rented is not None:
            # Given one — a test's — it is the first connection's.
            given = provider if isinstance(provider, dict) else (
                {config.rented.connection_name: provider} if provider is not None else None)
            self._build_fleet(config, given)
        #: Workloads inside the pool (D115): created from the control API, moved along each pass.
        from .provisioning import Provisioning
        from .workloads import Workloads

        self.workloads = Workloads(self)
        #: Programs asking for their own workloads (D117): their requests are answered between
        #: passes, never during one, under the same lock.
        self.provisioning = Provisioning(self)
        self.pass_lock = asyncio.Lock()
        self._request_watcher: Optional[asyncio.Task] = None
        #: The registry being asked for the rented engine's newest release (D177), while it is.
        self._image_refresh: Optional[asyncio.Task] = None
        #: The hub and the engine's registry being read for what rented builds need and their images
        #: load (D366), while they are; and when the file was last looked over for it.
        self._architecture_refresh: Optional[asyncio.Task] = None
        self._architectures_checked_at = 0.0
        #: How the hub and the engine's registry are reached for it — only ever replaced by a test.
        self._architecture_transport: Optional[httpx.AsyncBaseTransport] = None
        #: What a pool renting nothing yet keeps of it between validates.
        self._architectures_alone: Optional[tuple[Any, Any]] = None
        self._requests_revision: Optional[float] = None
        #: Clients for hosts the pool rented, keyed by host id.
        self._rented_clients: dict[str, httpx.AsyncClient] = {}
        #: Model-set preparations in flight, keyed by host id.
        self._preparing: dict[str, asyncio.Task[None]] = {}
        #: Tests substitute a transport that answers as an agent would.
        self._agent_transport: Optional[httpx.AsyncBaseTransport] = None
        #: Uploaded files on their way to a host's agent (D182), by host and digest: one at a time each.
        self._sending: dict[tuple[str, str], asyncio.Task[None]] = {}
        #: A send that failed waits before the next: (when it may be tried again, the last wait, why).
        self._send_after: dict[tuple[str, str], tuple[float, float, str]] = {}
        #: How the model hub is reached for relayed uploads (D182) — only ever replaced by a test.
        self._hub_transport: Optional[httpx.AsyncBaseTransport] = None
        #: How a container image's registry is reached for its check (D331) — only ever
        #: replaced by a test.
        self._registry_transport: Optional[httpx.AsyncBaseTransport] = None
        #: Each rented container machine's check that it serves, in flight, by host id (D331).
        self._serving_checks: dict[str, asyncio.Task] = {}
        #: Stats kept, and the raw logs pruned (D194, D195): folded here, never in the router — on
        #: a connection of their own, so a long read in their thread never holds the one the passes
        #: and the control API use.
        from ..stats import Stats

        self.stats = Stats(Database(database.path), lambda: self.config)
        self._stats_task: Optional[asyncio.Task] = None
        self._voices_task: Optional[asyncio.Task] = None
        #: The voices' sweep reads and writes on a connection of its own, as the stats do (S24).
        self._voices_db = Database(database.path)
        #: The wait for a whole answer, learned from the request log every `whole_answer.LEARN_EVERY_S`
        #: and published for the router (D321): on a connection of its own, as the stats are. What was
        #: learned last, for the control API to say; None until the first learning is published.
        self._waits_db = Database(database.path)
        self._waits_task: Optional[asyncio.Task] = None
        self.learned: whole_answer.Learned = whole_answer.Learned()
        self._published: Optional[whole_answer.Learned] = None
        #: Room made on a machine several hosts share, after an engine there refused a request
        #: `does_not_fit` (D273): read from the request log every `pool.make_room.look_every_s`.
        self.room = RoomMaker(
            db=database, events=self.events, settings=lambda: self.config.pool.make_room,
            hosts=lambda: self.hosts,
            busy=lambda: {host_id: counter.busy for host_id, counter in self.counters.all().items()},
            unload=lambda host, tag: agents.unload_model(host.agent_endpoint, tag, transport=self._agent_transport),
        )
        self._room_task: Optional[asyncio.Task] = None
        #: The machines' cards, watched for one that has slowed itself down (D396).
        self.cards = CardWatch(self.events, lambda: self.config.pool.slowed_cards)

    def _build_fleet(self, config: PoolConfig, given: Optional[dict] = None) -> None:
        """The rented half of the pool, from the file's `rented` section: one plug-in per
        configured connection, enabled or not — a disabled one's hosts are still watched and swept
        (D129) — each handed its credential (D134), for a plug-in reads none itself."""
        providers = given if given is not None else {
            name: self.accounts.factory(conn.type, dict(conn.settings)) for name, conn in config.rented.providers.items()
        }
        for name, built in providers.items():
            if name in config.rented.providers:
                self.accounts.install(name, config.rented.providers[name], built)
        self.fleet = Fleet(config, config.rented, providers, self.leases, self.events, self.spend)
        self.fleet.lease_closed = lambda workload, reason: self.workloads.lease_closed(workload, reason)
        self.fleet.make_tunnel = self.make_tunnel
        self.fleet.deliver_uploads = self.deliver_uploads_to
        self.fleet.hub_read_token = self.hub_read_token
        self.fleet.hub_access.pace = self.directory._paced
        self.fleet.hub_access.transport = lambda: self._hub_transport
        self.fleet.registry_login = self.registry_login_for

    def _start_renting(self, new: PoolConfig) -> None:
        """The file gained its first provider account while the pool runs: renting starts now,
        as at a start, with no restart (D173). Nothing is rented by it — that still needs renting
        set up (D172) and a lease that may rent. The pool held nothing rented a moment ago (a
        start without `rented` drops any such record), so there is nothing to take back. A
        plug-in that cannot be built leaves the pool as it was and says why."""
        try:
            self._build_fleet(new)
            for name, built in self.fleet.providers.items():
                conn = new.rented.providers.get(name)
                if conn is not None and conn.settings and not takes_credential(built):
                    # As for any account added while the pool runs (D135): a plug-in that reads its
                    # own credential, given settings, could be pointed anywhere — built at a start.
                    raise RuntimeError(f"{name!r}'s plug-in reads its own credential: it starts when the supervisor restarts")
            self.fleet.claim_records()  # under the pool lock, which this running supervisor holds
        except Exception as exc:  # noqa: BLE001 - a plug-in's failure must not take the pool down
            for built in (self.fleet.providers.values() if self.fleet is not None else ()):
                self.accounts.retire(built)
            self.fleet = None
            self.renting_problem = f"renting could not start: {exc}"
            self.events.record("renting_refused", f"{self.renting_problem}. The pool runs as before; it is tried "
                               "again when the file changes or the pool restarts")
            log.error("renting could not start: %s", exc)
            return
        self.renting_problem = None
        names = sorted(new.rented.providers)
        self.events.record(
            "renting_started",
            f"provider account(s) {', '.join(names)} in use at once, with no restart"
            + ("" if new.rented.set_up else "; nothing is rented until renting is set up"),
            numbers={"connections": names})
        log.info("renting started for %s", ", ".join(names))

    def _build(self, host_config: HostConfig) -> SupervisedHost:
        capabilities = frozenset(host_config.capabilities)
        tunnel = (
            self.make_tunnel(host_config.id, host_config.transport)
            if host_config.transport.type == "tunnel"
            else None
        )
        dial_url = tunnel.local_url if tunnel else (host_config.transport.base_url or "")
        return SupervisedHost(
            config=host_config,
            client=hosted_credentials.client(self.config, host_config, dial_url),
            variants=self._variants_of(self.config, host_config, capabilities, self._configured_engine(host_config)),
            dial_url=dial_url,
            tunnel=tunnel,
            state=HostState.DISABLED if host_config.disabled else HostState.UNREACHABLE,
        )

    def _sync_agent_tunnel(self, host: SupervisedHost, previous: Optional[AgentConfig] = None) -> Optional[SshTunnel]:
        """Make the agent's forward match configuration, without touching the engine's: adding,
        moving or removing an agent must not interrupt the traffic the host is serving. Returns
        a tunnel that now needs starting."""
        agent = host.config.agent
        wanted = agent.remote_port if agent is not None else None
        running = host.agent_tunnel.transport.remote_port if host.agent_tunnel is not None else None
        if wanted == running:
            return None
        if host.agent_tunnel is not None:
            asyncio.create_task(host.agent_tunnel.stop())
            host.agent_tunnel = None
        if wanted is None:
            return None
        forward = host.config.transport.model_copy(
            update={"remote_host": "127.0.0.1", "remote_port": wanted, "local_port": None}
        )
        host.agent_tunnel = self.make_tunnel(f"{host.host_id}:agent", forward)
        return host.agent_tunnel

    # --- lifecycle ---

    # --- the forwarder (D110) ---

    #: A forwarder whose heartbeat is older than this is taken for gone.
    FORWARDER_STALE_S = 15.0
    #: And one started from here is given this long to come up before it is started again.
    FORWARDER_GRACE_S = 30.0

    def forwarder_running(self) -> bool:
        from ..forwarder import lock_name

        rows = self.db.query(
            "SELECT heartbeat FROM supervisor_lock WHERE pool = ?", (lock_name(self.config.pool.name),)
        )
        return bool(rows) and time.time() - rows[0]["heartbeat"] < self.FORWARDER_STALE_S

    def ensure_forwarder(self) -> None:
        """Start the forwarder when the pool has one and none is running. It is started detached
        — a session of its own — so it outlives this supervisor, which is its whole purpose."""
        forwarder = self.config.forwarder
        if not forwarder.enabled or not forwarder.start_automatically or self.forwarder_running():
            return
        if time.monotonic() - self._forwarder_started_at < self.FORWARDER_GRACE_S and self._forwarder_started_at:
            return
        self._forwarder_started_at = time.monotonic()
        self.spawn_forwarder()

    def _spawn_forwarder(self) -> None:
        if self.config_path is None:
            log.warning("the forwarder is on, but this pool was not started from a file to start it with")
            return
        import subprocess

        from ..processes import detached, pool_command
        from ..tls import startup as startup_tls

        state_dir = Path(self.config.request_log).expanduser().resolve().parent
        out = open(state_dir / "gpm-forwarder.log", "ab")
        child = subprocess.Popen(
            # With the certificates given at startup: the file it reads may need them to load.
            pool_command("forwarder", "-c", str(self.config_path), *startup_tls().flags),
            stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, **detached(),
        )
        out.close()
        self.events.record("forwarder_started", f"the forwarder was not running; started it (pid {child.pid})",
                           numbers={"pid": child.pid})

    async def start(self) -> None:
        self.lock.acquire()
        if self.fleet is not None:
            self.fleet.claim_records()
        self.ensure_forwarder()
        for host in self.hosts.values():
            if host.tunnel is not None:
                await host.tunnel.start()
            forward = self._sync_agent_tunnel(host)
            if forward is not None:
                await forward.start()
        self.accounts.store.check()  # owner-only, like the pool's key files (T19)
        hosted_credentials.HostedKeys(self.config).check()  # and the hosted APIs' keys in it (D171)
        await self._refuse_without_a_credential()
        if self.config.provisioning.enabled:
            _ = self.provisioning.ca  # a bad client CA stops the start, not a program's first create
        await self.adopt_rented()
        await self.pass_once()
        if self.config.provisioning.enabled and self._request_watcher is None:
            self._request_watcher = asyncio.create_task(self._watch_requests(), name="gpm:provisioning")
        if self._stats_task is None:
            self._stats_task = asyncio.create_task(self._keep_stats(), name="gpm:stats")
        if self._voices_task is None:
            self._voices_task = asyncio.create_task(self._keep_voices(), name="gpm:voices")
        if self._room_task is None:
            self._room_task = asyncio.create_task(self._make_room(), name="gpm:make-room")
        if self._waits_task is None:
            self._waits_task = asyncio.create_task(self._learn_waits(), name="gpm:whole-answer-waits")

    def learn_whole_answer_waits(self) -> whole_answer.Learned:
        """Read the request log for each build's slowest recent whole answer on each host, and
        publish it for the router where it changed (D321). The router never reads the log for it:
        it reads the number published here, with the host table."""
        learned = whole_answer.Learned(whole_answer.learn(self._waits_db))
        if learned != self._published:
            whole_answer.publish(self._waits_db, learned.pairs)
            self._published = learned
        self.learned = learned
        return learned

    async def _learn_waits(self) -> None:
        """`learn_whole_answer_waits` every `whole_answer.LEARN_EVERY_S`, in a thread, beside the
        passes and never inside one."""
        while not self._stopping:
            try:
                await asyncio.to_thread(self.learn_whole_answer_waits)
            except Exception:  # noqa: BLE001 - never worth stopping the supervisor for; learned next time
                log.exception("learning the wait for whole answers failed; tried again next time")
            await asyncio.sleep(whole_answer.LEARN_EVERY_S)

    async def _make_room(self) -> None:
        """Look for new `does_not_fit` refusals every `look_every_s`, and make room for them on
        their machine (D273) — beside the passes, never inside one: the engine's own wait for room
        has already run (D222), and the app's retry is seconds behind it, where a pass may be ten
        away. It reads what the last pass learned of each host, and holds no lock."""
        while not self._stopping:
            await asyncio.sleep(self.config.pool.make_room.look_every_s)
            try:
                await self.room.look()
            except Exception:  # noqa: BLE001 - never worth stopping the supervisor for; looked again
                log.exception("making room after a refusal failed; looked again next time")

    def voices(self, database: Optional[Database] = None) -> "voices.VoiceStore":
        """The voices apps registered (S24), where the configuration says they are kept now."""
        database = database or self.db
        return voices.VoiceStore(database, voices.directory_for(self.config.pool.voices.directory, database.path))

    def forget_unreached_voices(self) -> list[str]:
        """Remove the voices whose key reaches nothing now — revoked, past its time, its workload
        ended (D255) — and sweep files no voice owns. Whether registering is on or not: what is
        sealed under a key that is gone can never be opened again. A key store that cannot be read
        removes nothing. On a connection of its own, as the stats are: a wait for the router's write
        lock here never holds up a pass or the control API."""
        store = self.voices(self._voices_db)
        try:
            # The counts of samples sent with speech, past the days kept (D319): whatever else is read.
            store.prune_inline()
        except Exception:  # noqa: BLE001 - pruned at the next sweep, or as the next request is counted
            log.exception("old counts of samples sent with speech could not be pruned; tried again next time")
        try:
            reaching = voices.reaching_keys(self.config, self._voices_db)
            revoked = voices.revoked_keys(self._voices_db)
        except Exception:  # noqa: BLE001 - a part of the keys is never judged against
            log.exception("the keys could not be read; no voice is removed this time")
            return []
        gone = store.forget_unreached(reaching, revoked)
        if gone:
            self.events.record("voices_removed", f"{len(gone)} voice(s) removed: the key that registered them "
                                                 "reaches nothing any more", numbers={"voice_ids": gone})
        store.sweep()
        return gone

    async def _keep_voices(self) -> None:
        """`forget_unreached_voices` every `VOICES_SWEEP_S`, in a thread, beside the passes."""
        while not self._stopping:
            try:
                await asyncio.to_thread(self.forget_unreached_voices)
            except Exception:  # noqa: BLE001 - never worth stopping the supervisor for; tried again
                log.exception("removing voices whose key is gone failed; tried again next time")
            await asyncio.sleep(VOICES_SWEEP_S)

    async def _keep_stats(self) -> None:
        """Fold the request log and the spend ledger into the hourly stats, and prune what retention
        lets go (D194, D195): in a thread, beside the passes and never inside one — the pass lock is
        not taken, as nothing here decides anything. A failure is logged and tried again next time."""
        while not self._stopping:
            try:
                await asyncio.to_thread(self.stats.run_once)
            except Exception:  # noqa: BLE001 - stats are never worth stopping the supervisor for
                log.exception("keeping the stats failed; tried again next time")
            await asyncio.sleep(self.config.stats.rollup_interval_s)

    async def _watch_requests(self) -> None:
        """Answer programs' requests within a second or so, rather than a pass (D117): a cheap
        look at the table's revision, and work only when it moved. Never during a pass."""
        while not self._stopping:
            await asyncio.sleep(self.config.provisioning.request_poll_s)
            try:
                revision = await asyncio.to_thread(self.provisioning.store.requests_revision)
                if revision == self._requests_revision:
                    continue
                # Remembered as read *before* answering: a request arriving while these are
                # answered moves the revision again, and is answered on the next look. Reading it
                # after would count that request as seen, and it would wait for ever.
                self._requests_revision = revision
                # One request per hold of the lock, a few per look: a pass — and the lock's
                # heartbeat, refreshed between passes — never waits behind a queue of them.
                for _ in range(REQUESTS_PER_LOOK):
                    async with self.pass_lock:
                        if not await self.provisioning.answer_pending(limit=1):
                            break
                else:
                    self._requests_revision = None  # more may be waiting: look again next time
            except Exception:  # noqa: BLE001 - the watcher must outlive a bad request
                log.exception("answering provisioning requests failed")

    async def _refuse_without_a_credential(self) -> None:
        """A pool configured to rent must be able to ask its provider what exists. One that
        cannot — no credential, or a refused one — can neither adopt its hosts nor verify a
        destroy, so it does not start (D61). A provider that is merely unreachable is a
        different case: the supervisor starts, and adoption waits.

        A connection holding nothing has nothing to adopt or verify: the pool starts, says so,
        and that connection waits for a credential — typed into the console, say (D130)."""
        if self.fleet is None:
            return
        for name, provider in self.fleet.providers.items():
            if name not in self.config.rented.enabled_connections:
                continue  # a disabled connection's hosts are still watched, as far as it answers
            try:
                await provider.account()
            except ProviderAuthError as exc:
                if not self._records_at(name):
                    self.events.record(
                        "credential_missing",
                        f"provider connection {name!r} has no usable credential ({exc}); it holds nothing, so the "
                        "pool starts, and nothing is searched or rented there until one is set",
                        numbers={"connection": name})
                    log.warning("provider connection %s has no usable credential; it holds nothing, so it waits for one", name)
                    continue
                raise ProviderCredentialMissing(
                    f"rented capacity is configured but provider connection {name!r}'s credential is not "
                    f"usable: {exc}, and the pool holds hosts or volumes there. Set it in this process's environment, "
                    "or remove the `rented` section. Nothing was changed: every rented host's record is as it was."
                ) from exc
            except ProviderError:
                continue

    def _records_at(self, name: str) -> bool:
        """Does the database say the pool holds anything at this connection — a published rented
        host, or a kept volume? Asked before adoption, so from the records alone."""
        fleet = self.fleet
        for row in self.table.all():
            if row.kind not in RENTED_KINDS:
                continue
            ref = row.provider_ref or {}
            named = ref.get("connection") or (ref.get("offer") or {}).get("connection") or fleet.legacy_connection
            if fleet.resolve(named) == name or named == name:
                return True
        return any(fleet.resolve(v.connection or fleet.legacy_connection) == name for v in fleet.workload_store.volumes())

    async def adopt_rented(self) -> None:
        """Before the first pass — and so before the first sweep — take back the rented hosts
        the last supervisor published, and drop the rows of hosts the provider no longer has."""
        rows = [row for row in self.table.all() if row.kind in RENTED_KINDS]
        if self.fleet is not None:
            rows = [row for row in rows if row.host_id not in self.fleet.hosts]  # taken back already
        if not rows:
            if self.fleet is not None:
                self.fleet.pending_adoption = {}
            return
        if self.fleet is None:
            for row in rows:
                self.table.remove(row.host_id)
            return
        answer = await self.fleet.adopt(rows)
        if answer is None:
            # The provider could not be asked, so nothing is known about these hosts: their
            # rows are kept exactly as found, and nothing is swept, rented or pruned until a
            # later pass can ask (D61).
            if not self._adoption_pending:
                self.events.record(
                    "adoption_deferred",
                    f"the provider could not be asked about {len(rows)} rented host(s); their "
                    "records are kept and nothing is swept or rented until it can be",
                    numbers={"hosts": sorted(row.host_id for row in rows)},
                )
            self._adoption_pending = True
            return
        self._adoption_pending = False
        adopted = set(answer)
        pending = {r.host_id for held in self.fleet.pending_adoption.values() for r in held}
        for row in rows:
            if row.host_id not in adopted and row.host_id not in pending:
                self.table.remove(row.host_id)
        if adopted:
            log.info("adopted %d rented host(s) from the previous supervisor: %s", len(adopted), sorted(adopted))

    async def run_forever(self) -> None:
        while not self._stopping:
            await asyncio.sleep(self.config.pool.probe_interval_s)
            if self._stopping:
                return
            # The heartbeat says "this process is alive and looping", so it is refreshed here
            # and not at the end of a pass. Found live: a pass that raised every time never
            # reached its heartbeat, the lock went stale under a running supervisor, a second
            # one took it, and the two ran side by side. And a supervisor that finds the lock
            # is no longer its own stops: two of them acting on one pool is the thing the lock
            # exists to prevent.
            if not self.lock.beat():
                log.error("another supervisor has taken this pool's lock; stopping this one")
                self._stopping = True
                return
            try:
                await self.pass_once()
            except Exception:  # a bad pass must never take the supervisor down
                log.exception("control loop pass failed")
            # In the background: a refresh reads hundreds of pages and must never hold a pass.
            self.directory.maybe_start()
            # The pool's own builds' sizes (D207): a page per model, when one has none.
            self.directory.maybe_look_up_sizes()

    async def aclose(self) -> None:
        self._stopping = True
        if self._request_watcher is not None:
            self._request_watcher.cancel()
        if self._room_task is not None:
            self._room_task.cancel()
            with contextlib.suppress(BaseException):
                await self._room_task
        if self._stats_task is not None:
            self._stats_task.cancel()
            with contextlib.suppress(BaseException):
                await self._stats_task
        if self._voices_task is not None:
            self._voices_task.cancel()
            with contextlib.suppress(BaseException):
                await self._voices_task
        if self._waits_task is not None:
            self._waits_task.cancel()
            with contextlib.suppress(BaseException):
                await self._waits_task
        self._voices_db.close()
        self._waits_db.close()
        self.stats.db.close()
        await self.directory.aclose()
        await self.balances.aclose()
        for host in self.hosts.values():
            # Detached, not stopped: with the forwarder (D110) the forwards outlive this
            # process, and the next supervisor finds them on the same ports.
            if host.tunnel is not None:
                await host.tunnel.detach()
            if host.agent_tunnel is not None:
                await host.agent_tunnel.detach()
            await host.client.aclose()
            if host.restart_task is not None:
                host.restart_task.cancel()  # the agent carries the restart on; only the wait ends
        for task in [*self._preparing.values(), *self._serving_checks.values()]:
            task.cancel()
        if self._architecture_refresh is not None and not self._architecture_refresh.done():
            self._architecture_refresh.cancel()
        if self.fleet is not None:
            self.fleet.hub_access.cancel()
        for client in self._rented_clients.values():
            await client.aclose()
        if self.fleet is not None:
            await self.fleet.detach_tunnels()
        self.lock.release()

    # --- the control loop ---

    async def pass_once(self) -> None:
        """Observe → update host states → compare demand → act → record (spec §3).

        Acting is strictly ordered inside the fleet: release what should not exist, recover
        what is broken, then acquire what is missing. Programs' requests are answered first,
        under the same lock the request watcher takes (D117).
        """
        self._refresh_images()
        self._refresh_architectures()
        self._refresh_hub_access()
        if self.fleet is not None and self.config.rented is not None:
            self.fleet.say_profile_images_unneeded()  # said once; never acted on (D366)
        async with self.pass_lock:
            if self.config.provisioning.enabled:
                await self.provisioning.answer_pending(limit=REQUESTS_PER_LOOK)
            await self._pass()

    def _refresh_images(self) -> None:
        """Ask the registry for the rented engine's newest release when it is due (D177): in the
        background, never on a pass's way, never twice at once; only where the pool names no image."""
        fleet = self.fleet
        if fleet is None or self.config.rented is None:
            return
        if self._image_refresh is not None and not self._image_refresh.done():
            return
        # Every engine the pool rents machines of whose setup names no image (D177, D211); another
        # engine's container profiles start from their builds' images, which have no releases.
        engines = [e for e in self.config.rented_engines() if self.config.rented_setup(e).tracks_latest
                   and (e != "container" or e == self.config.rented_engine())]
        if not engines:
            return
        # The other platforms a search may rent the engine's machines on whose image it publishes
        # apart (D309), each followed as a line of its own (D316) — by its tag's suffix, or as a
        # line of its own repository (D332): asked of the pool's file.
        also = {e: self.config.rented_image_suffixes(e) for e in engines}
        platforms = {e: self.config.rented_platforms_apart(e) for e in engines}
        if fleet.image_tracker.due(engines, also, platforms):
            self._image_refresh = asyncio.create_task(fleet.image_tracker.refresh(engines, also, platforms),
                                                      name="gpm:engine-images")

    #: How often the file is looked over for an architecture fact not yet read (D366).
    ARCHITECTURES_CHECK_S = 60.0

    def _refresh_architectures(self) -> None:
        """Read what the rented builds need and what their images load where not yet known
        (D366): in the background, never on a pass's way, never twice at once — the hub
        at the pool's pace, each release's registry once (its file never changes)."""
        from .. import architectures, hubbuilds

        fleet = self.fleet
        if fleet is None or self.config.rented is None:
            return
        if self._architecture_refresh is not None and not self._architecture_refresh.done():
            return
        if self._architectures_checked_at and time.monotonic() - self._architectures_checked_at < self.ARCHITECTURES_CHECK_S:
            return
        self._architectures_checked_at = time.monotonic()
        try:
            releases, repos = architectures.to_read(self.config, fleet.image_tracker, fleet.architectures,
                                                    also=fleet.workload_builds())
        except Exception:  # noqa: BLE001 - a pass must never stop over a lookup
            log.exception("the rented builds could not be looked over for their architectures")
            return
        if not releases and not repos:
            return
        self._architecture_refresh = asyncio.create_task(
            fleet.architectures.refresh(releases, repos, hub=hubbuilds.hub_url(), transport=self._architecture_transport,
                                        pace=self.directory._paced),
            name="gpm:architectures")

    def _refresh_hub_access(self) -> None:
        """Ask the hub which of the rented builds' repositories anyone can read, where no recent
        answer is kept (D395): each a task of its own, at the pool's pace, never on a pass's way."""
        if self.fleet is None or self.config.rented is None:
            return
        try:
            self.fleet.ask_hub_access()
        except Exception:  # noqa: BLE001 - a pass must never stop over a lookup
            log.exception("the rented builds could not be looked over for their hub repositories")
        try:
            not_rented = self.fleet.models_no_machine_can_fetch()
            if not_rented != self._not_rented_said:
                hub_access.publish_not_rented(self.db, not_rented)
                self._not_rented_said = not_rented
        except Exception:  # noqa: BLE001 - nor over what the router is told of them
            log.exception("the models no machine could fetch could not be published")

    async def architecture_warnings(self, candidate: Any) -> list[str]:
        """What `gpm config validate`, `plan` and a model's Add say of a file's rented builds whose
        image is known not to load their architecture (D366) — never a refusal — reading
        first, briefly, what is not yet known; and what could not be checked."""
        from .. import architectures, hubbuilds
        from ..engine_images import ImageTracker

        if candidate.rented is None:
            return []
        if self.fleet is not None:
            known, tracker = self.fleet.architectures, self.fleet.image_tracker
        else:
            if self._architectures_alone is None:
                self._architectures_alone = (architectures.Architectures(self.db), ImageTracker(self.db, self.events))
            known, tracker = self._architectures_alone
        try:
            releases, repos = architectures.to_read(candidate, tracker, known)
            try:
                # 8 s for the whole read, whatever the pace: what is left is read in the background.
                await asyncio.wait_for(known.refresh(releases, repos, hub=hubbuilds.hub_url(),
                                                     transport=self._architecture_transport,
                                                     pace=self.directory._paced, timeout_s=8.0), 8.0)
            except asyncio.TimeoutError:
                pass
            return architectures.warnings_for(candidate, tracker, known)
        except Exception as exc:  # noqa: BLE001 - a check that broke only warns: its kind is said
            return [f"architecture not checked: the check failed ({exc.__class__.__name__})"]

    async def _pass(self) -> None:
        self._follow_config_file()
        if self.fleet is not None and self.config.rented is not None:
            # Under the pass's lock, before anything uses them: a connection gone from the file
            # that holds nothing now is dropped here, never in the middle of a pass (D135).
            self.accounts.sync(self.config, self.config, drop=True)
        self.ensure_forwarder()
        if self._adoption_pending or (self.fleet is not None and self.fleet.adoption_retry_due):
            await self.adopt_rented()
        await asyncio.gather(*(self._ask_agent(host) for host in self.hosts.values()))
        self.room.note_loaded()  # when each model was first seen loaded (D273)
        await asyncio.gather(*(self._probe(host) for host in self.hosts.values()))
        for host in self.hosts.values():
            # After the probe, so what it reads of the host is this pass's: one found serving its
            # set is never restarted — on a supervisor's first pass every host is still unprobed.
            try:
                self._start_when_on_disk(host)
            except Exception:  # noqa: BLE001 - what one agent said must not stop the pass
                log.exception("starting %s's engine failed", host.host_id)
        try:
            await self._upgrade_engines()
        except Exception:  # noqa: BLE001 - an upgrade must never stop the pass that enforces leases
            log.exception("advancing engine upgrades failed; the pass goes on")
        try:
            await self._probe_rented()
        except Exception:  # noqa: BLE001
            # A rented host is not trusted: nothing it says may stop this pass before the leases
            # are enforced and hosts are torn down below (the security review's finding).
            log.exception("probing rented hosts failed; the pass goes on")
        self.cards.keep([*self.hosts, *(self.fleet.hosts if self.fleet is not None else ())])
        self._publish_all()
        try:
            # After the publish, so a hosted API it would take out is in the table; before renting,
            # so an account that would not cover a machine rents none this pass (D188).
            await self.balances.pass_once()
        except Exception:  # noqa: BLE001 - a balance must never stop the pass that enforces leases
            log.exception("counting provider balances failed; the pass goes on")
        try:
            await asyncio.to_thread(self.budget_alerts.pass_once)
        except Exception:  # noqa: BLE001 - an alert must never stop the pass that enforces leases
            log.exception("looking over the hosted budgets failed; the pass goes on")

        if self.fleet is not None and not self._adoption_pending:
            active = await self.workloads.advance()
            only_rented = frozenset(self.config.models_only_rented())
            await self.fleet.pass_once(
                ready_workers_higher_tiers=self._ready_workers(),
                idle_seconds=self._idle_seconds(),
                busy={host_id: counter.busy for host_id, counter in self.counters.all().items()},
                pressure=self._pressure(),
                load=self._load() if self.config.rented.allocation == "dynamic" else None,
                waiting_by_model=self._waiting_by_model(),
                workloads=active,
                # Per group of each workload's hosts (D118); a one-group workload's is its own —
                # unless it also serves models by hosted APIs alone, whose waiting is no machine's
                # to meet (D165).
                loads={(w.name, g.key): self._load(w.name, g.key if len(w.groups) > 1 or len(w.targets) > len(g.models)
                                                   else None)
                       for w in active for g in w.groups},
                pressures={(w.name, g.key): self._pressure(w.name, g.key if len(w.groups) > 1
                                                           or len(w.targets) > len(g.models) else None)
                           for w in active for g in w.groups},
                # A model of the set no machine of the operator's in service holds, and what asks
                # for it: the shared lease rents a machine for it when asked (D315).
                only_rented=only_rented,
                asked_unserved=self._asked_unserved(only_rented),
            )
            if self.config.rented and self.config.rented.workers_auto.enabled:
                await self._adjust_workers()
                if self.config.rented.workers_auto.replace_bad_value:
                    await self._replace_bad_value()
            self._publish_rented()
            self.fleet.give_back_taken()
            self.workloads.note_machines()

        self.lock.beat()
        self.passes += 1

    # --- following the configuration file (spec §1) ---

    def _follow_config_file(self) -> None:
        """Editing the file by hand keeps working: the supervisor notices and reloads."""
        if self.config_path is None:
            return
        try:
            mtime = self.config_path.stat().st_mtime
        except OSError:
            return
        if mtime == self._config_mtime:
            return
        self._config_mtime = mtime
        self.reload_config()

    def reload_config(self) -> None:
        """Take the file as it is now. A file that does not load leaves the running pool
        exactly as it was — a bad edit must never take a gpm down."""
        if self.config_path is None:
            return
        try:
            new = load_config(self.config_path)
        except ConfigError as exc:
            self.events.record("config_invalid", f"the configuration file does not load, so nothing changed: {exc}")
            log.error("configuration did not load; keeping the running one: %s", exc)
            return
        try:
            self._config_mtime = self.config_path.stat().st_mtime
        except OSError:
            pass
        refused = self.accounts.refuse(new)
        if refused is not None:
            self.events.record("config_refused", f"the configuration file was not applied: {refused}")
            log.error("configuration not applied; keeping the running one: %s", refused)
            return
        self.apply_config(new)

    def apply_config(self, new: PoolConfig) -> None:
        old = self.config
        self.config = new
        self.app_keys_changed = old.auth != new.auth
        if old.containers.enabled != new.containers.enabled:
            # Whoever turned it on, and however: the file by hand, the console or the API (D180).
            self.events.record(
                "containers_enabled" if new.containers.enabled else "containers_disabled",
                "containers are on: a container build's image runs its own code on the machines that hold it"
                if new.containers.enabled else "containers are off: no container build may be catalogued",
            )

        before = {host.id: host for host in old.hosts}
        after = {host.id: host for host in new.hosts}

        for host_id in before.keys() - after.keys():
            self._retire_host(host_id)
        for host_id, host_config in after.items():
            existing = self.hosts.get(host_id)
            rebuild = (
                existing is None
                or existing.config.transport != host_config.transport
                or existing.config.capabilities != host_config.capabilities
                # a hosted API's typed key (D171) is no longer sent where the host now points
                or hosted_credentials.stamp(old, existing.config) != hosted_credentials.stamp(new, host_config)
            )
            if rebuild:
                if existing is not None:
                    self._retire_host(host_id, remove_row=False)
                self.hosts[host_id] = self._build(host_config)
                tunnel = self.hosts[host_id].tunnel
                if tunnel is not None:
                    asyncio.create_task(tunnel.start())
            else:
                # The agent's choice is kept whatever the host's engine becomes: it is what the
                # machine runs, which a change of configuration does not change (D161).
                existing.config = host_config
                existing.variants = self._variants_of(
                    new, host_config, existing.capabilities, self.engine_name_of(existing, new),
                )
                if host_config.disabled and existing.state is not HostState.DISABLED:
                    existing.state = HostState.DISABLED
                    existing.not_ready, existing.not_ready_said = frozenset(), None
                elif not host_config.disabled and existing.state is HostState.DISABLED:
                    existing.state = HostState.UNREACHABLE
            forward = self._sync_agent_tunnel(self.hosts[host_id])
            if forward is not None:
                asyncio.create_task(forward.start())

        if self.fleet is not None and new.rented is not None:
            self.fleet.config = new
            self.fleet.rented = new.rented
            # Connections added, changed or removed take effect now (D135).
            self.accounts.sync(old, new)
        elif self.fleet is None and new.rented is not None:
            # The first provider account: renting starts now, not at the next start (D173).
            self._start_renting(new)
        self.events.record(
            "config_applied",
            f"configuration reloaded: {len(after)} configured host(s)",
            numbers={"hosts": sorted(after)},
        )
        log.info("configuration reloaded")

    def rekey_hosted(self, host_id: str) -> None:
        """A hosted API's key was typed in, replaced or removed (D171): its client is built again
        with the key as it is now, and the host is asked again on the next pass."""
        host = self.hosts.get(host_id)
        if host is None:
            return
        retired = host.client
        host.client = hosted_credentials.client(self.config, host.config, host.dial_url)
        if not host.config.disabled:
            host.state = HostState.UNREACHABLE
        asyncio.create_task(retired.aclose())

    def _retire_host(self, host_id: str, remove_row: bool = True) -> None:
        host = self.hosts.pop(host_id, None)
        if host is None:
            return
        if host.restart_task is not None:
            # Removed or rebuilt: nothing waits on its agent's restart any more, and nothing it
            # answers is recorded against a host that is no longer this one.
            host.restart_task.cancel()
        if host.agent_tunnel is not None:
            asyncio.create_task(host.agent_tunnel.stop())
        if host.tunnel is not None:
            asyncio.create_task(host.tunnel.stop())
        asyncio.create_task(host.client.aclose())
        if remove_row:
            self.table.remove(host_id)

    def _ready_workers(self) -> int:
        """Capacity above the rented tier — what the overflow is measured against."""
        return sum(
            host.config.workers
            for host in self.hosts.values()
            if host.covers_its_set
        )

    def _worker_readings(self) -> list:
        """What each rented host has just done, for deciding its worker count (D67).

        Read from the request log the router already writes — tokens generated, service time,
        per host and per model — so nothing is asked of a host to produce it.
        """
        from ..strategies import WorkerReading

        if self.fleet is None or not self.config.rented or not self.config.rented.workers_auto.enabled:
            return []
        window = self.config.rented.workers_auto.window_s
        now = time.time()
        counters = self.counters.all()
        rows = self.db.query(
            # Chat only (D145): a transcription's latency grows with the recording, and says
            # nothing of how many requests the host can take at once.
            "SELECT host_id, model_served, tokens_out, generate_ms, latency_ms, ts "
            # Never an answer the pool gave from what it kept (D248): no host's time.
            "FROM request_log WHERE outcome = 'ok' AND ts > ? AND (kind IS NULL OR kind = 'chat') "
            "AND (cache IS NULL OR cache != 'hit')",
            (now - window * 2,),
        )
        waiting = len(
            self.db.query(
                "SELECT 1 FROM request_log WHERE ts > ? AND (queue_wait_ms >= 1000 OR reason = 'queue_timeout') LIMIT 50",
                (now - window,),
            )
        )
        recent = [r for r in rows if r["ts"] > now - window]
        before = [r for r in rows if r["ts"] <= now - window]

        def throughput(rows_in: list, host_id: str) -> Optional[float]:
            tokens = sum(r["tokens_out"] or 0 for r in rows_in if r["host_id"] == host_id)
            return (tokens / window) if tokens else None

        # The pool's own median for a model is the yardstick: a pool where everything is slow
        # has no slow host, only slower hardware.
        by_model: dict[str, list[float]] = {}
        for row in recent:
            if row["latency_ms"] is not None:
                by_model.setdefault(row["model_served"], []).append(row["latency_ms"] / 1000)

        readings = []
        for host_id, host in self.fleet.hosts.items():
            if host.released or host.state != "ready":
                continue
            if self.fleet.makes_only_clips(host):
                continue  # one clip at a time, whatever it measures (D394)
            if host.workload is not None and len(host.models) > 1:
                # Runs a fixed split of its models (D118): slower than the pool's median for a
                # model by design, since it shares the card, and never to be stepped down —
                # the split's shares are what keep each model within its target.
                continue
            mine = [r for r in recent if r["host_id"] == host_id and r["latency_ms"] is not None]
            busiest = max(
                ({r["model_served"] for r in mine} or {""}),
                key=lambda model: sum(1 for r in mine if r["model_served"] == model),
            )
            service = [r["latency_ms"] / 1000 for r in mine if r["model_served"] == busiest]
            pool_service = by_model.get(busiest) or []
            counter = counters.get(host_id)
            readings.append(
                WorkerReading(
                    host_id=host_id,
                    workers=host.workers,
                    launch_workers=host.launch_workers or host.workers,
                    busy_workers=counter.busy if counter else 0,
                    waiting=waiting,
                    throughput=throughput(recent, host_id),
                    throughput_before=throughput(before, host_id),
                    service_s=statistics.median(service) if service else None,
                    pool_service_s=statistics.median(pool_service) if pool_service else None,
                    evicted_a_model=host.lost_a_model,
                    last_change=host.last_worker_change,
                )
            )
        return readings

    async def _adjust_workers(self) -> None:
        """Move each host toward the count its own measurements ask for (D67, D68)."""
        from ..strategies import decide_workers

        assert self.fleet is not None
        cfg = self.config.rented.workers_auto
        for reading in self._worker_readings():
            decision = decide_workers(reading, cfg)
            if not decision.changed:
                continue
            host = self.fleet.hosts.get(reading.host_id)
            if host is None:
                continue
            done, why = await self.fleet.resize(host, decision.workers)
            if done:
                host.last_worker_change = decision.workers - reading.workers
                host.lost_a_model = False
                self.events.record(
                    "workers_auto",
                    f"{reading.host_id}: {decision.reasons[0]}",
                    numbers={"workers": decision.workers, "was": reading.workers},
                    host_id=reading.host_id,
                )
            else:
                log.info("not resizing %s: %s", reading.host_id, why)

    async def _replace_bad_value(self) -> None:
        """Give up a host whose cost per unit of work stays far worse than the others' (D75).

        Measured from the request log the router already writes — tokens served per host, per
        model, over the time it had an answer in hand within `workers_auto.window_s`; judged by
        a pure function; acted on within D75's bounds, one host a pass at most."""
        from ..strategies import ValueReading, busy_seconds, judge_value

        assert self.fleet is not None
        cfg = self.config.rented.workers_auto
        now = time.time()
        # Answers that generated something: an engine's error passes through as `ok` (D28), and
        # an answer with no tokens reported says nothing of speed.
        rows = self.db.query(
            "SELECT host_id, model_served, tokens_out, latency_ms, ts FROM request_log "
            "WHERE outcome = 'ok' AND ts > ? AND latency_ms IS NOT NULL AND tokens_out > 0 "
            "AND (status_code IS NULL OR status_code < 400) AND (kind IS NULL OR kind = 'chat')",
            (now - cfg.window_s,),
        )
        readings = []
        for host_id, host in self.fleet.hosts.items():
            # Several models on one host share its card, each slowed by the others' work as the
            # mix of the moment has it; such a host is not judged (a D118 split least of all).
            if host.released or host.state != "ready" or len(host.models) > 1:
                host.bad_value_since = None  # a timer runs only while it is judged
                continue
            settled_since = max(host.ready_at or 0.0, host.workers_changed_at or 0.0)
            settled = now - settled_since >= cfg.replace_after_s
            kind = host.workload or ""
            # All-in: a bid is the card's price, its disk billed beside it.
            hourly = host.bid_hourly + (host.offer.storage_hourly if host.offer.interruptible else 0.0)
            mine = [r for r in rows if r["host_id"] == host_id]
            if not mine:
                readings.append(ValueReading(host_id, "", hourly, None, 0, host.bad_value_since, settled, kind))
                continue
            busiest = max({r["model_served"] for r in mine},
                          key=lambda model: sum(1 for r in mine if r["model_served"] == model))
            served = [r for r in mine if r["model_served"] == busiest]
            tokens = sum(r["tokens_out"] or 0 for r in served)
            busy = busy_seconds([(r["ts"] - r["latency_ms"] / 1000, r["ts"]) for r in served])
            readings.append(ValueReading(host_id, busiest, hourly, tokens / busy if tokens and busy > 0 else None,
                                         len(served), host.bad_value_since, settled, kind))
        acted = False
        for verdict in judge_value(readings, cfg, now):
            host = self.fleet.hosts.get(verdict.host_id)
            if host is None:
                continue
            if not verdict.worse:
                host.bad_value_since = None
                continue
            if host.bad_value_since is None:
                host.bad_value_since = now
            if not verdict.replace or acted:
                continue
            refused = self.fleet.may_replace(host)
            if refused is not None:
                log.info("not giving %s up for bad value: %s", host.host_id, refused)
                continue
            await self.fleet.give_up_for_value(host, verdict.reasons[0], verdict.ratio)
            acted = True

    def _own_busy(self, counter: Any) -> int:
        """A host's busy workers that are its own demand's: lent ones are the borrower's (D115)."""
        return (counter.busy - counter.borrowed) if counter else 0

    def _in_group(self, models: Optional[tuple]) -> tuple[str, tuple]:
        """The request-log condition for one group's models (D118): its waiting only."""
        if not models:
            return "", ()
        return f" AND model_requested IN ({','.join('?' * len(models))})", tuple(models)

    def _load(self, workload: Optional[str] = None, group: Optional[tuple] = None) -> "strategies.Load":
        """What one demand's traffic is asking of it, from what the router already writes (D66,
        D115). The shared workload's configured hosts, and its rented ones; a workload's own —
        one group of them where it has several (D118)."""
        counters = self.counters.all()
        busy = ready = 0
        if workload is None:
            for host in self.hosts.values():
                if host.covers_its_set:
                    ready += host.config.workers
                    busy += self._own_busy(counters.get(host.host_id))
        if self.fleet is not None:
            for rented in self.fleet.hosts_of(workload, group):
                if rented.state == "ready":
                    ready += rented.workers
                    busy += self._own_busy(counters.get(rented.host_id))
        only, models = self._in_group(group)
        window = (
            self.config.rented.dynamic.window_s
            if self.config.rented
            else 120.0
        )
        waiting = len(
            self.db.query(
                "SELECT 1 FROM request_log WHERE ts > ? AND (queue_wait_ms >= 1000 OR reason = 'queue_timeout') "
                f"AND workload IS ?{only} LIMIT 200",
                (time.time() - min(window, 60.0), workload, *models),
            )
        )
        return strategies.Load(busy_workers=busy, ready_workers=ready, waiting=waiting)

    def _waiting_by_model(self) -> dict[str, int]:
        """Which models the waiting is for (D95), over the same window and the same test as the
        pool's own decision to rent at all — so "we need more" and "more of what" cannot
        disagree about what waiting means."""
        window = self.config.rented.dynamic.window_s if self.config.rented else 120.0
        rows = self.db.query(
            "SELECT model_requested AS model, COUNT(*) AS n FROM request_log "
            "WHERE ts > ? AND (queue_wait_ms >= 1000 OR reason = 'queue_timeout') "
            "AND model_requested IS NOT NULL AND workload IS NULL GROUP BY model_requested",
            (time.time() - min(window, 60.0),),
        )
        return {row["model"]: int(row["n"]) for row in rows}

    #: How far back a request refused `machine_starting` still asks for its model (D315): longer
    #: than the `Retry-After` it was sent (30 s) and a pass, so an app still waiting keeps asking.
    MACHINE_ASKED_WINDOW_S = 60.0

    def _asked_unserved(self, only_rented: frozenset[str]) -> dict[str, tuple[int, int]]:
        """What asks for each model only a rented machine could serve (D315), read from what the
        router already writes, as the load is: its requests the router refused `machine_starting`
        in the last minute — the shared workload's, which it told a machine is coming — and its
        clip jobs queued now. A request names a model, or one of its builds' tags."""
        if not only_rented:
            return {}
        models_of_tag: dict[str, set[str]] = {}
        for name, entry in self.config.catalog.items():
            for variant in entry.variants:
                models_of_tag.setdefault(variant.tag, set()).add(name)

        def models(named: str) -> set[str]:
            return {named} & only_rented or models_of_tag.get(named, set()) & only_rented

        asked: dict[str, list[int]] = {}
        refused = self.db.query(
            "SELECT model_requested AS model, COUNT(*) AS n FROM request_log WHERE ts > ? "
            "AND reason = 'machine_starting' AND workload IS NULL AND model_requested IS NOT NULL "
            "GROUP BY model_requested",
            (time.time() - self.MACHINE_ASKED_WINDOW_S,),
        )
        for row in refused:
            for model in models(row["model"]):
                asked.setdefault(model, [0, 0])[0] += int(row["n"])
        # A job carrying a speech track — its row records an attestation (D337) — asks for no
        # machine: only an engine says a build follows one, which no machine to be rented has said.
        # Nor does one asking a clip without sound (D376), for the same reason: its
        # inputs as the router wrote them (`json.dumps`) hold the key `"sound": false`, which no
        # text inside them can, its quotes escaped there. Nor a workload's (D394): its own machines run it.
        queued = self.db.query("SELECT model, COUNT(*) AS n FROM video_jobs WHERE status = 'queued' "
                               "AND workload IS NULL AND consent IS NULL AND " + _NOT_SILENT + " GROUP BY model")
        for row in queued:
            for model in models(row["model"]):
                # Only where every machine the lease could rent for it makes clips — as the router
                # tells a request only where every one would serve it — so no machine is rented,
                # given up and rented again for a job it can never run.
                if not self.config.every_rented_machine_does(model, VIDEO, row["model"]):
                    continue
                n = int(row["n"])
                if self.config.video_to_audio(row["model"]):
                    # A job giving a finished clip sound carries its source clip and nothing else
                    # (D354): asked once for them all, its row's clip — megabytes — never read.
                    if not self.config.every_rented_machine_does(model, VIDEO, row["model"], frozenset({SOURCE_VIDEO})):
                        continue
                elif not self.config.every_rented_machine_does(model, VIDEO, row["model"], video_jobs.CARRIED):
                    # And takes what each job carries, where a build's entry says it refuses some of
                    # it (D143, D326): a job its machine would only refuse asks for none. What
                    # the jobs carry is read only for such a model; any other takes all a job may.
                    n = sum(
                        1 for job in self.db.query(
                            "SELECT request FROM video_jobs WHERE status = 'queued' AND workload IS NULL AND consent IS NULL "
                            "AND " + _NOT_SILENT + " AND model = ?", (row["model"],))
                        if self.config.every_rented_machine_does(
                            model, VIDEO, row["model"], video_jobs.carried(_job_inputs(job["request"]))))
                if n:
                    asked.setdefault(model, [0, 0])[1] += n
        return {model: (counts[0], counts[1]) for model, counts in asked.items()}

    def _pressure(self, workload: Optional[str] = None, group: Optional[tuple] = None) -> bool:
        """Is load asking for more than the ready hosts give? (D64)

        Two measurements, both written by the router off the request path: every ready worker
        busy on two passes running — a client sized to capacity builds no queue, but saturation
        shows — or a request that waited, or was refused for waiting, in the last half minute.
        """
        counters = self.counters.all()
        ready: list[tuple[str, int]] = [
            (host.host_id, host.config.workers) for host in self.hosts.values() if host.covers_its_set
        ] if workload is None else []
        if self.fleet is not None:
            ready += [(h.host_id, h.workers) for h in self.fleet.hosts_of(workload, group) if h.state == "ready"]
        saturated = bool(ready) and all(
            self._own_busy(counters.get(host_id)) >= workers for host_id, workers in ready
        )
        passes = self._saturated_by.get((workload, group) if group else workload, 0)
        passes = passes + 1 if saturated else 0
        self._saturated_by[(workload, group) if group else workload] = passes
        if workload is None:
            self._saturated_passes = passes
        if passes >= 2:
            return True
        only, models = self._in_group(group)
        waited = self.db.query(
            "SELECT 1 FROM request_log WHERE ts > ? AND (queue_wait_ms >= 1000 OR reason = 'queue_timeout') "
            f"AND workload IS ?{only} LIMIT 1",
            (time.time() - 30, workload, *models),
        )
        return bool(waited)

    def _idle_seconds(self) -> dict[str, float]:
        """How long each rented host has had nothing routed to it, from the counters the
        router writes (spec §1)."""
        now = time.time()
        counters = self.counters.all()
        idle: dict[str, float] = {}
        if self.fleet is None:
            return idle
        for host_id, host in self.fleet.hosts.items():
            counter = counters.get(host_id)
            if host.ready_at is None:
                idle[host_id] = 0.0  # not serving yet, so not idle either
            elif counter is None or counter.last_request_at is None:
                idle[host_id] = now - host.ready_at
            elif counter.busy > 0:
                idle[host_id] = 0.0
            else:
                idle[host_id] = max(0.0, now - max(counter.last_request_at, host.ready_at))
        return idle

    def _keep_measurements(self, host_id: str, facts: Optional[dict]) -> None:
        """What the host's engine says each build it holds takes, kept by digest (D207) — what
        the next machine for that build is sized from — and a `pytorch` build's by the machine's
        platform too, read from the same facts (D299)."""
        try:
            record_measurements(self.db, (facts or {}).get("engine"), host_id, machine_platform(facts))
        except Exception:  # noqa: BLE001 — what a host says must never stop a pass
            log.exception("%s: what its engine said about its builds' sizes could not be kept", host_id)

    def _look_at_cards(self, host_id: str, facts: Optional[dict], rented: Any = None) -> None:
        """What an agent's answer says of its machine's cards — None where it did not answer — and
        what follows a card that has slowed itself down (D396): an event, and a rented machine put
        aside for the next time one is rented. The host itself serves on, as it did."""
        try:
            # Hosts of the operator's on one machine say its cards once (D273); what a rented machine
            # calls itself is never held against another.
            shares = (facts or {}).get("machine_id") if rented is None else None
            begun = self.cards.look(host_id, facts, shares if isinstance(shares, str) else None)
            if rented is not None:
                rented.card_slowed = self.cards.slowed(host_id)
            if begun is None:
                return
            summary, numbers = f"{host_id}: {begun.why}", dict(begun.numbers)
            if rented is not None:
                until = self.fleet.avoid_slowed_machine(rented, numbers["why"])
                numbers.update(machine=rented.offer.machine_id, hardware=rented.offer.hardware, avoid_until=until)
                summary += (f"; it works on, and machine {rented.offer.machine_id} is not rented again for "
                            f"{(until - time.time()) / 86400:.3g} days" if until is not None else
                            "; it works on, and its machine is not put aside: " + (
                                "avoid_slowed_machine_days is 0" if self.config.rented.teardown.avoid_slowed_machine_days <= 0
                                else "its provider's id names a class of machine, not this one"))
            self.events.record(BEGAN, summary, numbers=numbers, host_id=host_id,
                               lease_id=rented.lease_id if rented is not None else None)
        except Exception:  # noqa: BLE001 — what a host says must never stop a pass
            log.exception("%s: what its agent said of its cards could not be read", host_id)

    async def _ask_agent(self, host: SupervisedHost) -> None:
        """Before the probe, so a platform the agent found decides which build the probe looks
        for. A silent agent changes nothing: the host is judged by its engine, as ever.

        A host out of service is asked too (D306): once no request is on it, its agent is told to
        unload every model of its set and keep each on disk — and nothing else is asked of it."""
        if not host.config.disabled and (host.memory is not None or host.memory_said is not None):
            host.memory = host.memory_said = None  # back in service: its agent holds its set again
        if host.config.agent is None:
            if host.config.disabled and host.config.kind != "hosted":
                self._say_memory(host, None)  # a machine nothing on it can be asked to unload
            return
        before = host.capabilities
        was_reachable = host.agent.reachable if host.agent else None
        models_before = host.agent.models if host.agent else None
        host.agent = await agents.ask(host.agent_endpoint, transport=self._agent_transport)
        if host.agent.derived_capabilities:
            # Kept while its answers name none (D289), and each platform of it kept beside what
            # an answer names until that answer says its driver is gone (D302): see
            # `agents.platform_of`.
            host.platform_found = agents.platform_of(host.agent, host.platform_found) or host.platform_found
        if host.agent.reachable:
            self._keep_measurements(host.host_id, host.agent.facts)
        self._look_at_cards(host.host_id, host.agent.facts if host.agent.reachable else None)
        if host.agent.reachable is not was_reachable:
            self.events.record(
                "agent_reachable" if host.agent.reachable else "agent_unreachable",
                f"host {host.host_id}: " + ("its agent answers" if host.agent.reachable else host.agent.detail or "agent silent"),
                host_id=host.host_id,
            )
        chosen = self._note_engine_choice(host)
        if host.capabilities != before or chosen:
            host.variants = self._variants_of(self.config, host.config, host.capabilities, self.engine_name_of(host))
        if host.capabilities != before:
            self.events.record(
                "capabilities_derived",
                f"host {host.host_id}: the agent found {sorted(host.capabilities - before)}; builds re-resolved",
                host_id=host.host_id,
                numbers={"capabilities": sorted(host.capabilities)},
            )
        held = self._held_for_cards(host)
        if (held is not None) is not host.held_for_cards:
            host.held_for_cards = held is not None
            if held is not None:
                self.events.record("set_held_for_cards", f"host {host.host_id}: {held}", host_id=host.host_id)
        out = host.config.disabled
        if host.agent.reachable and isinstance(host.agent.facts, dict) and "out_of_service" in host.agent.facts:
            # Whether it keeps its models unloaded as out of service, as it says at every look (D306):
            # an agent left so after its host returned is seen from its answer, a supervisor
            # restarted meanwhile too.
            host.agent_left_out = host.agent.facts["out_of_service"] is True
        # Out of service, the requests on it finish first: told once the router routes none there (D306).
        waiting = self._still_routed(host) if out else None
        if (host.agent.reachable and host.config.agent.manage_models and self._engine_unsettled(host) is None
                and held is None and waiting is None
                # An agent older than the word would take the set for one in service — loading,
                # fetching and deleting by it — so it is sent none while out, as before (D306).
                and not (out and agents.older_than_out_of_service(host.agent))):
            # Never before an `auto` host's engine is known: its set would be empty, and an agent
            # told to hold nothing may remove what it has. Nor while the machine runs another
            # engine than the configuration names: those builds would be the wrong engine's. Nor
            # while its platform is unknown for cards its agent cannot read (D289).
            # After the platform is known, so the machine is asked for the right builds. Out of
            # service, the same set, said out of service: its agent unloads it and keeps it on disk —
            # a set the pool shrank instead would have its agent delete what left it (D289).
            models, refused = await agents.hold_answer(
                host.agent_endpoint, host.required_tags, host.config.residency, transport=self._agent_transport,
                specs=self.with_memory_figures(self.config.trained_build_specs(sorted(host.required_tags)),
                                               machine_platform(host.agent.facts)),
                residency_of={tag: said for tag, said in host.model_residency.items() if tag in host.required_tags},
                out_of_service=out,
            )
            host.agent = dataclasses.replace(host.agent, models=models, refused=refused)
            if isinstance(models, dict):
                host.agent_left_out = models.get("out_of_service") is True
            if not out:
                self._deliver_uploads(host, models)
            for kind, summary, numbers in agents.model_events(models_before, models):
                self.events.record(kind, f"host {host.host_id}: {summary}", host_id=host.host_id, numbers=numbers)
        elif host.agent.reachable is False and models_before is not None:
            host.agent = dataclasses.replace(host.agent, models=None)
        elif out and host.agent.reachable and models_before is not None:
            # Out of service and not told — a request still on it, or an agent older than the word:
            # it holds what it last said it did, which make-room counts (D273) until its agent has
            # unloaded it.
            host.agent = dataclasses.replace(host.agent, models=models_before)
        if out:
            # Nothing more is asked of a host out of service: no engine version, no file sent.
            self._say_memory(host, waiting)
            return
        if host.agent_left_out:
            # Returned, and its agent not sent its set since, or refusing it: it keeps its models
            # unloaded and its engine stopped until it takes it — said, with why, rather than taken
            # for an engine down.
            why = ("its agent does not answer" if not host.agent.reachable
                   else "its agent does not manage its models (manage_models: false)" if not host.config.agent.manage_models
                   else self._engine_unsettled(host) or held
                   or (f"its agent refused it: {host.agent.refused}" if host.agent.refused
                       else "its agent did not answer it"))
            host.memory = {"memory": "left_out", "loaded": [],
                           "detail": "its agent still keeps its models unloaded and its engine stopped, as out of "
                                     f"service, until it is sent its set again: {why}"}
        await self._say_engine_version(host)

    def _still_routed(self, host: SupervisedHost) -> Optional[str]:
        """Why a host out of service may still have a request on it, in words — None once it has none
        and the router sends it none (D306). The router stops routing to it once it reads the host
        table saying so, and writes its count of each host's requests after every read: a count it
        wrote two of its looks after the table first said so is one taken after it read that; a
        request already on the host is in it, and is waited for."""
        since = host.out_of_service_since
        counter = self.counters.all().get(host.host_id)
        if (since is None or counter is None or counter.updated_at is None
                or counter.updated_at < since + 2 * self.config.pool.host_table_poll_s):
            stale = time.time() - counter.updated_at if counter is not None and counter.updated_at is not None else None
            if stale is not None and stale > max(30.0, 10 * self.config.pool.host_table_poll_s):
                return (f"waiting for the router to stop sending it requests — its counts were last written "
                        f"{agents.duration_words(stale)} ago: is the router running?")
            return "waiting for the router to stop sending it requests"
        if counter.busy:
            return f"waiting for the {counter.busy} request{'s' if counter.busy != 1 else ''} on it to finish"
        return None

    def _say_memory(self, host: SupervisedHost, waiting: Optional[str]) -> None:
        """Where an out-of-service host's memory stands (D306), kept for its status and said in the
        decision log when it changes — never once per pass."""
        found = agents.memory_out_of_service(
            host.config.agent, host.agent, waiting=waiting,
            unsettled=self._engine_unsettled(host) if host.config.agent is not None else None,
            held_for_cards=self._held_for_cards(host) if host.config.agent is not None else None,
        )
        host.memory = found
        # Said when it comes to be so — not again after an agent that flapped, or a request waited for.
        if found["memory"] not in agents.MEMORY_SAID or found["memory"] == host.memory_said:
            return
        host.memory_said = found["memory"]
        self.events.record("out_of_service_memory", f"host {host.host_id}: out of service — {found['detail']}",
                           host_id=host.host_id, numbers={"memory": found["memory"], "loaded": found.get("loaded") or []})

    def with_memory_figures(self, specs: dict[str, dict[str, Any]],
                            platform: Optional[str] = None) -> dict[str, dict[str, Any]]:
        """Each `pytorch` build's declarations with the memory it needs loaded (D215 (2)), for a
        machine of `platform` (D299): `directory.with_memory_figures`."""
        sizes = {v.tag: v.size_gb for entry in self.config.catalog.values() for v in entry.variants}
        return with_memory_figures(self.db, specs, sizes, platform)

    # --- files uploaded to the pool, sent to the hosts that hold them (D182) ---

    def uploads(self) -> UploadStore:
        return UploadStore(self.config.uploads_dir(), self.config.models.max_upload_mb * 2**20)

    def _deliver_uploads(self, host: Any, report: Optional[dict[str, Any]]) -> None:
        self.deliver_uploads_to(host.host_id, host.agent_endpoint, sorted(host.required_tags), report)

    def registry_logins(self) -> Any:
        """The operator's logins to private registries (D183), in the credential store."""
        from ..registry_logins import RegistryLogins

        return RegistryLogins(self.config.credentials_dir() / "registries")

    def registry_login_for(self, image: str) -> Any:
        """The saved login for `image`'s registry, or None — raising where the store cannot be read,
        which stops renting rather than renting a private image without its login (D183)."""
        return self.registry_logins().for_image(image)

    async def check_container_image(self, build: Any, *, rented: bool, timeout_s: Optional[float] = None) -> Any:
        """A container build's image, checked against its registry with the login the pool keeps for
        it (D331): `image_check.check_image`, kept by image where the registry answered.
        `rented`: the build is to run on rented machines, so what they could not run is a problem."""
        from .. import image_check
        from ..config import CONTAINER_ENGINE
        from ..engines import get_engine

        try:
            login = self.registry_login_for(build.tag)
        except Exception as exc:  # noqa: BLE001 — a store that cannot be read is said, never a traceback
            return image_check.ImageCheck(
                image=build.tag, why_not=f"the pool's registry logins could not be read ({exc.__class__.__name__})")
        try:
            check = await image_check.check_image(
                build.tag, login=login, rented=rented,
                accelerator=image_check.rented_accelerator(build, get_engine(CONTAINER_ENGINE)),
                needs_card=bool(build.needs is not None and build.needs.card), transport=self._registry_transport,
                timeout_s=timeout_s or image_check.TIMEOUT_S)
            image_check.remember(self.db, check)
        except Exception as exc:  # noqa: BLE001 — a check that broke only warns: its kind is said
            return image_check.ImageCheck(image=build.tag, why_not=f"the check failed ({exc.__class__.__name__})")
        return check

    async def image_check_warnings(self, candidate: Any) -> list[str]:
        """What `gpm config validate` and `plan` say of a file's container images (D331): each
        not yet checked is checked — briefly, all at once — and one that could not be reached is said
        not checked; one whose registry refuses it, or that rented machines could not run, is said
        with why. Never a refusal: the file is the operator's last word. An image checked before and
        found good is not asked again — a digest's bytes do not change."""
        from .. import image_check
        from ..config import CONTAINER_ENGINE

        rented_tags = candidate.rented_container_tags()
        builds = {v.tag: v for entry in candidate.catalog.values() for v in entry.variants
                  if v.engine == CONTAINER_ENGINE}
        if not builds or not candidate.containers.enabled:
            return []
        asked = {}
        for tag, build in builds.items():
            kept = image_check.remembered(self.db, tag)
            if kept is not None and kept.get("ok") and (kept.get("rented") or tag not in rented_tags):
                continue
            asked[tag] = build
        answers = await asyncio.gather(*(self.check_container_image(b, rented=t in rented_tags, timeout_s=8.0)
                                         for t, b in asked.items()), return_exceptions=True)
        # A check that broke is that image not checked, never the validate or plan failing (D317).
        checks = [answer if isinstance(answer, image_check.ImageCheck) else image_check.ImageCheck(
                      image=tag, why_not=f"the check failed ({answer.__class__.__name__})")
                  for tag, answer in zip(asked, answers, strict=True)]
        said = []
        for check in checks:
            if not check.checked:
                said.append(check.warning())
            for problem in check.problems:
                said.append(f"{check.image}: {problem}")
        return said

    def hub_read_token(self) -> Optional[str]:
        """The hub's read-only token the operator saved (D182), for a rented machine (D184): only the
        one saved as read-only, only for the hub it was saved for — never the write token."""
        from .. import hubbuilds
        from ..credentials import CredentialStore

        try:
            found = CredentialStore(self.config.credentials_dir() / "hub").get("read")
        except Exception:  # noqa: BLE001 — a store that cannot be read holds no token
            return None
        return found.value if found is not None and found.bound_to({"hub": hubbuilds.hub_url()}) else None

    def deliver_uploads_to(self, host_id: str, agent: Any, tags: list[str], report: Optional[dict[str, Any]]) -> None:
        """Send each uploaded build a host holds and does not have yet, in the background: a large
        file never holds up the pass. One send per file and host at a time — owned or rented."""
        if report is None or agent is None:
            return
        live = set(self.hosts) | (set(self.fleet.hosts) if self.fleet is not None else set())
        for gone in [k for k in self._send_after if k[0] not in live]:
            del self._send_after[gone]  # a host that left the pool keeps no wait
        on_disk = {m.get("tag") for m in report.get("models") or [] if isinstance(m, dict) and m.get("on_disk")}
        for tag in tags:
            digest = digest_of(tag)
            if digest is None or tag in on_disk:
                continue
            key = (host_id, digest)
            if key in self._sending and not self._sending[key].done():
                continue
            waiting = self._send_after.get(key)
            if waiting is not None and time.monotonic() < waiting[0]:
                if waiting[2] != "missing" or self.uploads().path_of(digest) is None:
                    continue  # it failed lately: a multi-gigabyte file is not sent again every pass
                # Uploaded again since: the cause is gone, and the wait with it.
            self._sending[key] = asyncio.create_task(self._send_upload(host_id, agent, digest), name=f"gpm:send:{host_id}")

    async def _send_upload(self, host_id: str, agent: Any, digest: str) -> None:
        key = (host_id, digest)
        store = self.uploads()
        path = store.path_of(digest)
        failed: Optional[str]
        cause = "missing"
        if path is None:
            failed = f"upload/{digest} is not in the pool's store ({store.directory}); upload it again"
        else:
            cause = "send"
            try:
                size = path.stat().st_size
                failed = await agents.send_file(agent, digest, size, store.chunks(digest), transport=self._agent_transport)
            except (OSError, ValueError) as exc:  # the file went, or could not be read, mid-send
                failed = f"the pool's copy could not be read: {exc}"
            if failed is None:
                self._send_after.pop(key, None)
                self.events.record("upload_sent", f"host {host_id}: upload/{digest[:12]} sent ({size} bytes)",
                                   host_id=host_id, numbers={"bytes": size})
                return
        # Tried again after a minute, doubling to ten; each failure said once, not every pass. A
        # file missing from the store is tried again as soon as it is uploaded again.
        waited = self._send_after.get(key, (0.0, 0.0, cause))[1]
        wait = min(max(60.0, waited * 2), 600.0)
        self._send_after[key] = (time.monotonic() + wait, wait, cause)
        self.events.record("upload_failed", f"host {host_id}: upload/{digest[:12]}: {failed} — tried again in {wait:.0f}s",
                           host_id=host_id)

    # --- which engine a configured host runs (D93, D161) ---

    def _configured_engine(self, host_config: HostConfig) -> Optional[str]:
        """The engine configuration names for a host — None under `auto`, which its agent says."""
        name = self.config.engine_of(host_config)
        return None if name == AUTO_ENGINE else name

    def engine_name_of(self, host: SupervisedHost, config: Optional[PoolConfig] = None) -> Optional[str]:
        """The engine this configured host runs: the one it names or inherits, or under `auto` the
        one its agent chose (D161) — None until the agent has said."""
        name = (config or self.config).engine_of(host.config)
        return host.chosen_engine if name == AUTO_ENGINE else name

    @staticmethod
    def _variants_of(
        config: PoolConfig, host_config: HostConfig, capabilities: frozenset[str], engine: Optional[str],
    ) -> dict[str, tuple[ResolvedVariant, ...]]:
        """The builds of each model this host holds, for its engine — none while it has no engine yet."""
        if engine is None:
            return {}
        return variants_for_host(config.models_held_by(host_config), config.catalog, capabilities, engine)

    def _note_engine_choice(self, host: SupervisedHost) -> bool:
        """Take the engine its agent chose from its facts (`engine.choice`, D161) — on any host, so
        one configured with another engine is caught. An agent that answers without a choice names
        its engine itself, and has chosen nothing; one that is silent keeps its last. True when an
        `auto` host's engine changed — the builds it holds then change with it."""
        if host.agent is None or not host.agent.reachable:
            return False
        engine = (host.agent.facts or {}).get("engine") or {}
        choice = engine.get("choice") if isinstance(engine, dict) else None
        chosen = choice.get("engine") if isinstance(choice, dict) else None
        chosen = chosen if chosen in AUTO_ENGINES else None
        if chosen == host.chosen_engine:
            return False
        before, host.chosen_engine = host.chosen_engine, chosen
        configured = self.config.engine_of(host.config)
        if configured != AUTO_ENGINE:
            if chosen is not None and chosen != configured:
                self.events.record("engine_mismatch", f"host {host.host_id}: {self._engine_unsettled(host)}",
                                   host_id=host.host_id, numbers={"engine": chosen, "configured": configured})
            return False
        if chosen is not None:
            reasons = [agents.printable(r) for r in (choice.get("reasons") or []) if isinstance(r, str) and r][:6]
            self.events.record(
                "engine_chosen",
                f"host {host.host_id}: its agent runs {chosen}"
                + (f" (was {before})" if before else "")
                + (f" — not vLLM: {'; '.join(reasons)}" if chosen != "vllm" and reasons else ""),
                host_id=host.host_id,
                numbers={"engine": chosen, "previous": before, "reasons": reasons},
            )
        return True

    @staticmethod
    def _held_for_cards(host: SupervisedHost) -> Optional[str]:
        """Why a host's set is not sent its agent, or None: its agent names no platform while it
        says it cannot read the NVIDIA or AMD cards it has read on this machine before, and no
        platform is known otherwise — not typed in its configuration, not found by its agent since
        this supervisor started (D289 (7), D302). Its platform is then unknown, not "none": a set
        resolved without the cards would drop the builds that need them, and its agent would delete
        them. Sent again once the cards are read."""
        if (host.config.agent is None or not host.config.agent.manage_models
                or frozenset(host.config.capabilities) & agents.PLATFORM_CAPABILITIES or host.platform_found
                or not agents.cards_unread(host.agent)):
            return None
        makers = agents.unread_cards_of(host.agent)
        amd = ""
        if "AMD" in makers:
            # AMD's tools on the PATH are what says its driver is installed where the module is not
            # loaded. And an AMD card may be left unused on purpose while it stays on the machine —
            # a processor's own graphics, a card no longer given to a container — where there is no
            # driver to repair and no card to take out: the operator's own list is the way out.
            amd = (" (AMD's `amd-smi` and `rocm-smi` with it); or, where an AMD card is left unused on purpose — "
                   "a processor's graphics whose driver was unloaded, a card this agent is no longer given — "
                   "type this host's capabilities in the configuration, which then stand")
        return (f"its agent cannot read the {makers} cards it has read on this machine before, so its models are not "
                "sent to it until it can — taking that for no card would drop, and its agent delete, the builds "
                f"that need them; repair the driver — or, where the card was taken out, remove the driver too{amd}")

    def _engine_unsettled(self, host: SupervisedHost) -> Optional[str]:
        """Why the pool cannot yet say which engine this host runs, or None when it can: an
        `auto` host whose agent has not chosen (D161), or a host configured with one engine whose
        agent chose another. Such a host holds nothing, is not upgraded, and stays `preparing`."""
        configured = self.config.engine_of(host.config)
        if configured != AUTO_ENGINE:
            if host.chosen_engine is None or host.chosen_engine == configured:
                return None
            return (f"its agent chose {host.chosen_engine} from the machine (it is set to `engine: auto` there), "
                    f"but the pool names {configured} for this host — set `engine: auto` on the host, or run "
                    f"`gpm-agent init --engine {configured} --install-engines` there; it holds nothing until "
                    "the two agree")
        if host.chosen_engine is not None:
            return None
        facts = (host.agent.facts or {}) if host.agent is not None and host.agent.reachable else None
        if facts is None:
            if host.agent is None:
                return "choosing its engine: its agent runs vLLM or Ollama by the machine (engine: auto), and has not said which"
            return f"choosing its engine: {host.agent.detail or 'its agent is silent'}"
        engine = facts.get("engine") if isinstance(facts.get("engine"), dict) else {}
        install, named = engine.get("install"), engine.get("name")
        # Only an agent that installs engines chooses one: this one never will.
        never = (" and does not install engines, so nothing on the machine chooses one"
                 if isinstance(install, dict) and install.get("allowed") is False else "")
        if isinstance(named, str) and named and named != AUTO_ENGINE:
            # An agent set up with an engine of its own answers without a choice, and runs that
            # one: said, rather than waited on for ever.
            runs = f"its agent runs {agents.printable(named, 40)}{never}"
        elif never:
            runs = "its agent" + never
        else:
            return "choosing its engine: its agent runs vLLM or Ollama by the machine (engine: auto), and has not said which"
        return (f"the pool names `auto`, and {runs} — run `gpm-agent init --engine auto --install-engines` there, "
                "or name this host's engine")

    def _start_when_on_disk(self, host: SupervisedHost) -> None:
        """Start an engine its owner installed once every model the host holds is on disk (D160),
        as the pool does on a host it rents (D97): a vLLM started by the owner's script serves
        only what it was started with, and its agent fetched the models without starting it. Never
        where the agent runs the engine itself (D150, D159) — it starts it on its own. Asked in the
        background: a restart waits for the engine to answer."""
        engine_name = self.engine_name_of(host)
        if host.config.disabled or host.agent is None or not host.agent.reachable or engine_name is None:
            return  # a host out of service is asked only to unload its models (D306), never to start
        try:
            engine = self.engine_for(host)
        except Exception:  # noqa: BLE001 - an engine that cannot be loaded is reported elsewhere
            return
        if not getattr(engine, "loads_by_restart", False):
            return
        facts = host.agent.facts or {}
        allows = facts.get("allows") if isinstance(facts.get("allows"), dict) else {}
        if not allows.get("restart"):
            return  # no restart command: nothing the pool could ask for
        install = ((facts.get("engine") or {}).get("install") or {}) if isinstance(facts.get("engine"), dict) else {}
        if isinstance(install, dict) and install.get("allowed"):
            return  # the agent runs this engine itself
        tags = sorted(host.required_tags)
        held = {m["tag"]: m for m in self._agent_models(host)}
        if not tags or not all(held.get(tag, {}).get("on_disk") for tag in tags):
            return
        if any(held.get(tag, {}).get("pulling") for tag in tags):
            return
        if not any(held.get(tag, {}).get("awaiting_restart") for tag in tags):
            return
        # D41 held a restart to an operator's act because it cuts off the requests in flight. This
        # one (D160, amending D41) cuts off none: the engine does not serve the set it was asked
        # to hold — the host is out of routing for it — and it waits until the requests already
        # sent to it have ended.
        if host.state is HostState.READY:
            return
        counter = self.counters.all().get(host.host_id)
        if counter is not None and counter.busy:
            return
        on_disk = frozenset(tags)
        now = time.time()
        if host.restarted_for == on_disk and (host.restart_again_at is None or now < host.restart_again_at):
            return  # asked for this set already: started, or perhaps still starting
        if host.restart_asked_at is not None and now - host.restart_asked_at < self.RESTART_RETRY_S:
            return
        if host.restart_task is not None and not host.restart_task.done():
            return  # one restart through the agent at a time, the pool's or an operator's
        host.restarted_for, host.restart_asked_at, host.restart_again_at = on_disk, now, None
        self.events.record(
            "engine_restart",
            f"host {host.host_id}: every model it holds is on disk ({', '.join(tags)}); starting its engine on them",
            host_id=host.host_id,
        )
        # Numbers only where the owner said where they go (`engine_env_file`): the agent refuses
        # them otherwise, and the owner's command starts the engine as the owner set it up.
        settings = (agents.wanted_engine_settings(host.config.workers, len(tags))
                    if allows.get("engine_settings") else None)

        async def ask() -> None:
            status, answer = await agents.restart_engine(
                host.agent_endpoint, settings, read_s=agents.restart_read_s(host.install),
                transport=self._agent_transport,
            )
            outcome, words = agents.restart_outcome(status, answer)
            if outcome == "done":
                return
            if outcome == "failed":
                # Asked again after the pause, not waited on: nothing is starting.
                host.restarted_for, host.restart_asked_at = None, time.time()
                self.events.record(
                    "engine_restart_failed",
                    f"host {host.host_id}: its agent did not start the engine — {words}; asked again in "
                    f"{self.RESTART_RETRY_S:g}s",
                    host_id=host.host_id,
                )
                return
            # Not known to have failed — the engine may be loading still, or another restart is
            # under way there: asking again soon would cut it off. Asked again only after a long
            # pause, and only if its models are still waiting for a start then.
            host.restart_again_at = time.time() + self.RESTART_UNCONFIRMED_S
            self.events.record(
                "engine_restart_unconfirmed",
                f"host {host.host_id}: "
                + ("another restart of the engine was under way there" if outcome == "busy" else words)
                + f"; asked again in {self.RESTART_UNCONFIRMED_S:g}s if its models are still waiting for a start",
                host_id=host.host_id,
            )

        host.restart_task = asyncio.create_task(ask(), name=f"gpm:restart:{host.host_id}")

    def restart_for_operator(self, host: SupervisedHost, settings: Optional[dict[str, int]]) -> None:
        """An operator's restart of a configured host's engine through its agent (D41), carried out
        in the background: a vLLM its agent runs takes many minutes to start, longer than any
        request should be held open. Its outcome is an event. The caller checks nothing is in
        flight (`restart_task`): one restart at a time, the operator's or the pool's (D160)."""

        async def ask() -> None:
            status, answer = await agents.restart_engine(
                host.agent_endpoint, settings, read_s=agents.restart_read_s(host.install),
                transport=self._agent_transport,
            )
            outcome, words = agents.restart_outcome(status, answer)
            if outcome in ("done", "unknown") and status == 200:
                self.events.record(
                    "agent_engine_restarted",
                    f"host {host.host_id}: engine restarted on the operator's instruction"
                    + (" with the pool's settings" if settings else "")
                    + ("" if outcome == "done" else f" — and it is NOT answering: {words}"),
                    host_id=host.host_id,
                    numbers={**(settings or {}), "exit_code": answer.get("restart_exit_code"),
                             "settings_written": answer.get("settings_written")},
                )
                return
            self.events.record(
                "agent_engine_restart_failed",
                f"host {host.host_id}: the operator's restart of its engine "
                + ("may still be running there" if outcome == "unknown" else "did not happen") + f" — {words}",
                host_id=host.host_id,
                numbers={"status": status},
            )

        host.restart_task = asyncio.create_task(ask(), name=f"gpm:restart:{host.host_id}")

    async def _say_engine_version(self, host: SupervisedHost) -> None:
        """Tell an agent that installs its engine which version this host should run (D151) —
        it stages a newer one in the background — and keep where its versions stand. Never a
        switch: that is `_upgrade_engines`, after a drain."""
        engine = ((host.agent.facts or {}).get("engine") or {}) if host.agent and host.agent.reachable else {}
        install = engine.get("install") if isinstance(engine, dict) else None
        if not isinstance(install, dict):
            host.install = None
            return
        if not install.get("allowed") or self._engine_unsettled(host) is not None:
            # Nothing said to an agent whose engine is not the one the pool takes this host to run:
            # it would stage versions of an engine the pool does not use there.
            host.install = install
            return
        status, answer = await agents.set_engine_version(
            host.agent_endpoint, host.config.engine_version, transport=self._agent_transport
        )
        host.install = answer if status == 200 and answer is not None else install

    async def _upgrade_engines(self) -> None:
        """Advance each host's engine upgrade by one step (docs/spec/supervisor.md §3.1)."""
        counters = self.counters.all()
        now = time.time()
        pool = self.config.pool
        # A host gone from the pool, disabled or without its agent holds nothing back: whatever
        # was in progress for it is dropped, and said so (D153). So is one whose engine the pool
        # cannot say (D161): its versions are of an engine it does not take that host to run, and
        # its check would read an engine it never probes.
        why_not = {
            h.host_id: ("the host was taken out of service or lost its agent"
                        if h.config.agent is None or h.config.disabled else self._engine_unsettled(h))
            for h in self.hosts.values()
        }
        for host_id in {*self.upgrades.active, *self.upgrades.asked}:
            because = why_not[host_id] if host_id in why_not else "the host left the pool"
            if not because:
                continue
            asked = self.upgrades.asked.get(host_id)
            gone = self.upgrades.forget(host_id)
            if gone is not None:
                self.events.record("engine_upgrade_abandoned", f"host {host_id}: {gone.reason('the engine')} "
                                   f"given up: {because}", host_id=host_id)
            elif asked:
                self.events.record("engine_upgrade_not_possible", f"host {host_id}: the operator's {asked} was "
                                   f"dropped: {because}", host_id=host_id)
        for host in self.hosts.values():
            if why_not[host.host_id]:
                continue
            try:
                await self._upgrade_one(host, counters.get(host.host_id), now, pool)
            except Exception:  # noqa: BLE001 - one host's answer must not stop the others'
                log.exception("advancing %s's engine upgrade failed", host.host_id)

    async def _upgrade_one(self, host: SupervisedHost, counter: Any, now: float, pool: Any) -> None:
        for news in self.upgrades.news(host.host_id, host.install):
            self.events.record(news.event, f"host {host.host_id}: {news.summary}", host_id=host.host_id,
                               numbers={"version": news.version} if news.version else None)
        last = counter.last_request_at if counter is not None else None
        # Only what the pool asked the host to hold counts: a model its owner loaded by hand, or
        # one the configuration dropped, is not the new version's to hold.
        # A pinned build is held while loaded, an on-demand one while on disk (D272).
        holds = host.resident | {tag for tag in host.available if host.residency_of(tag) == "on_demand"}
        step = self.upgrades.next_step(
            host.host_id, host.install,
            busy=counter.busy if counter is not None else 0,
            idle_s=max(0.0, now - (last if last is not None else self._started_at)),
            held=holds & host.required_tags,
            engine_answers=host.engine_answers,
            idle_needed_s=pool.engine_upgrade_idle_s,
            drain_s=pool.engine_upgrade_drain_s,
            check_s=pool.engine_upgrade_check_s,
            another_upgrading=any(other != host.host_id for other in self.upgrades.active),
            pinned=None if host.config.engine_version == "latest" else host.config.engine_version,
            now=now,
        )
        if step.event:
            self.events.record(step.event, f"host {host.host_id}: {step.summary}", host_id=host.host_id,
                               numbers={"version": step.version} if step.version else None)
        if step.action in ("switch", "rollback") and step.version:
            status, answer = await agents.set_engine_version(
                host.agent_endpoint, step.version, switch=True, transport=self._agent_transport
            )
            if status == 200 and answer is not None:
                host.install = answer  # a refusal's body is not where the versions stand
            if status != 200 and step.action == "switch":
                self.upgrades.active.pop(host.host_id, None)
                detail = (answer or {}).get("detail") or (answer or {}).get("error") or f"the agent answered {status}"
                self.events.record("engine_upgrade_failed", f"host {host.host_id}: the switch to {step.version} "
                                   f"was refused: {detail}", host_id=host.host_id)
            # A refused rollback is asked again on the next pass, the host still out of routing.
        upgrade = self.upgrades.active.get(host.host_id)
        if upgrade is not None:
            # Out of routing for the whole of it: draining, switching, checking, rolling back.
            host.state = HostState.PREPARING
            host.last_error = upgrade.reason(str((host.install or {}).get("engine") or "the engine"))

    async def _probe_rented(self) -> None:
        """A rented host is verified exactly like any other: only `ready` hosts are routed to,
        and only when the pool's whole model set is resident."""
        if self.fleet is None:
            return
        for host_id in [h for h in self._serving_checks if h not in self.fleet.hosts]:
            self._serving_checks.pop(host_id).cancel()  # its machine is gone: nothing to check
        for host_id, host in list(self.fleet.hosts.items()):
            if host.released or not host.dial_url:
                continue
            if host.state == "parked":
                # Its engine is stopped because the pool stopped it (D64). Probing a parked
                # host finds nothing answering and marks it `preparing`, which the eviction
                # handler then reads as "stopped, and we did not ask" — an eviction — and the
                # host is destroyed seconds after being parked. Found by the simulation:
                # parking had never once saved a download.
                continue
            if host.state == "draining":
                # The drain owns it until its work is done or its time is up. Probed, a host
                # still holding its models was set back to `ready` — so the router sent it new
                # work, and tear-down, seeing a ready host under no lease, destroyed it with
                # answers in flight. Found live: 18 seconds into a drain at a lease's end.
                continue
            client = self._rented_clients.get(host_id)
            if client is None or str(client.base_url).rstrip("/") != host.dial_url.rstrip("/"):
                if client is not None:
                    await client.aclose()
                client = httpx.AsyncClient(
                    base_url=host.dial_url,
                    timeout=httpx.Timeout(
                        connect=self.config.pool.upstream_connect_timeout_s,
                        read=self.config.pool.upstream_read_timeout_s,
                        write=self.config.pool.upstream_read_timeout_s,
                        pool=self.config.pool.upstream_connect_timeout_s,
                    ),
                )
                self._rented_clients[host_id] = client

            await self.fleet.ask_agent(host)
            if host.agent is not None:
                self._look_at_cards(host_id, host.agent_facts, host)
            short = self.fleet.image_falls_short(host)
            if short is not None:
                # Chosen because it claimed to carry what this host's builds need, and its agent
                # found otherwise (D146): it would start and refuse every request of that kind. The
                # image's fault, not the machine's: the next would say the same (D313).
                await self.fleet.destroy(host, short, failed_preparing=short)
                continue

            health = await self.engine_for(host).health(client)
            if not health.ok:
                # An engine whose server only its agent can start (S15) is brought up the same way
                # as one that starts only once its models are here (D97): the agent first.
                if self.fleet.prepared_by_agent(host):
                    await self._bring_up_through_its_agent(host_id, host, client)
                else:
                    host.mark_preparing()
                    # Servers per card whose router is not running are started again (D190).
                    self.fleet.recover_per_card(host)
                continue

            if host.agent is None and not self.fleet.agent_lost(host):
                # Only now: an engine that answers is proof the image is up and its filesystem
                # is usable. SSH answers long before that — seen live, a host rented at 12:01:13
                # had spent all three of its attempts by 12:01:47, concluding "no python3" from
                # an image that had not finished starting, and so ran without an agent for its
                # whole life. The install is still never allowed to fail the preparation, and
                # the model download carries on regardless (D63).
                await self.fleet.install_agent(host)
                await self.fleet.ask_agent(host)
            if host.engine_seen_at is None:
                host.engine_seen_at = time.time()  # it has started; "stuck starting" is over
            try:
                resident = await self.engine_for(host).models_resident(client)
            except httpx.HTTPError:
                host.mark_preparing()
                continue
            heard = True
            if getattr(self.engine_for(host), "residency_from_agent", False):
                if self.engine_for(host).name == "container" and host.agent is None:
                    # A rented container host is its one image (D183): its server answering is
                    # that build up — there is no agent there to say so, and nothing else it holds.
                    resident = frozenset(self.fleet.tags_for(host))
                elif host.agent is None:
                    # Its agent stopped as it was put on again (D395): its server runs on by itself, and
                    # answers, so it holds what it was last said to — nothing, where none ever said.
                    resident = host.last_held
                else:
                    # Its server cannot be trusted to say what it holds; its agent, which started it, says.
                    said = ((host.agent_facts or {}).get("engine") or {}).get("models_loaded")
                    resident = frozenset(t for t in said if isinstance(t, str)) if isinstance(said, list) else frozenset()
                    heard = isinstance(said, list)

            # A rented host whose engine is serving from the processor is worthless at an
            # accelerator's price, and looks healthy by every other measure (D81). The driver
            # floor refuses that machine before it is rented; this is the same fault arriving
            # any other way, on a host already being paid for.
            on_cpu = await self.engine_for(host).serving_from_cpu(client)
            if on_cpu:
                self.fleet.avoid(host.offer.machine_id, "its engine ran on the processor")
                self.fleet.events.record(
                    "engine_without_accelerator",
                    f"{host.host_id} is serving {', '.join(sorted(on_cpu))} from the processor, "
                    "not the accelerator it is paid for; giving it up",
                    numbers={"machine": host.offer.machine_id, "models": sorted(on_cpu)},
                    host_id=host.host_id,
                    lease_id=host.lease_id,
                )
                await self.fleet.destroy(host, "its engine could not use the accelerator")
                continue
            # What *this* host was bought for — not everything the pool rents for. With a model
            # to a host (D94), no single host holds the whole rented set, and judging each by it
            # would leave every one of them preparing for ever.
            if heard:
                host.last_held = resident  # not where its agent did not answer: that says nothing of it (D395)
            required = self.fleet.builds_wanted(host)
            if host.state == "ready" and (required & host.resident) - resident:
                # It held the set and no longer does: the engine ran out of memory for what it
                # was asked to keep, which is the clearest evidence a host has too many
                # workers (D67). Cleared when the count is changed on the strength of it.
                host.lost_a_model = True
            host.resident = resident
            if required <= resident and host.state != "ready" and not await self._serves_as_built(host_id, host, client):
                # Its server answers and holds its build, and has not yet shown it serves it
                # (D331): asked off the pass, and asked again until its preparing limit.
                if not host.released:
                    host.mark_preparing()
                continue
            if required <= resident:
                if host.state != "ready" or host.agent_models is None:
                    await self.fleet.ask_inputs(host)
                if host.state != "ready":
                    host.ready_at = time.time()
                    # Its demand's machines are no longer failing in a row (D313).
                    self.fleet.preparation_succeeded(host)
                    self.fleet.image_tracker.outcome(host.image, served=True)  # a release on trial is proven (D177)
                    if not host.ready_recorded:
                        # Once per rental: its time to ready, for the machine history (D69) the plan's
                        # timeline reads (S19, D203). Re-verified after a restart, it is not new.
                        host.ready_recorded = True
                        created = host.created_at
                        self.fleet.events.record(
                            "host_ready",
                            f"{host.host_id} holds its models and serves"
                            + (f", {(host.ready_at - created) / 60:.1f} min after it was rented" if created else ""),
                            numbers={"minutes": round((host.ready_at - created) / 60, 2) if created else None},
                            host_id=host.host_id, lease_id=host.lease_id,
                        )
                host.state = "ready"
                host.agent_silent = 0
                if self.fleet.token_try_wanted(host) and host_id not in self._preparing:
                    # It serves on without a build that needs the hub's token (D395); off the pass.
                    self._preparing[host_id] = asyncio.create_task(self._give_hub_token(host_id, host),
                                                                   name=f"hub-token:{host_id}")
                continue
            host.mark_preparing()
            # A host the pool created is the pool's to configure (spec §1.2): pull the set
            # and pin it, once, off the pass — a download takes minutes and must not stall
            # the loop. The next probes find the set resident and mark the host ready.
            if host_id not in self._preparing:
                self._preparing[host_id] = asyncio.create_task(
                    self._prepare_rented(host_id, client), name=f"prepare:{host_id}"
                )

    #: How long between agent install attempts on a host whose engine cannot answer yet (D97).
    AGENT_SPACING_S = 30.0
    #: How long between checks that a rented container machine serves, while it has not yet (D331).
    SERVING_SPACING_S = 15.0

    async def _serves_as_built(self, host_id: str, host: Any, client: httpx.AsyncClient) -> bool:
        """Whether a rented container machine, its server answering `/health`, has shown it serves
        its build (D331): `/v1/models` lists a model, and its build's example input, where it
        gives one, is answered with outputs — asked off the pass, since a model's first answer may take
        minutes. A server that answers what the predict contract does not is its image's fault, the
        same on every machine: the machine is given up and the image remembered, by digest — and by
        the example, where it failed on that — as not to be rented for again. A server error answering
        the example may be the machine's: that machine is given up and avoided, and only a second,
        other machine saying it remembers the image. A machine that serves clears what was remembered
        of its image. A machine of another engine, or one that served before (adopted after a restart),
        is not asked."""
        from ..engines.trained import EXAMPLE_FAILED, FAILED, SERVES, SUSPECT

        engine = self.engine_for(host)
        if host.serving_proven or host.ready_recorded or not hasattr(engine, "serves"):
            return True
        task = self._serving_checks.get(host_id)
        if task is not None:
            if not task.done():
                return False
            self._serving_checks.pop(host_id, None)
            try:
                verdict, words, example = task.result()
            except Exception as exc:  # noqa: BLE001 — a check that broke is asked again, never a crash
                verdict, words, example = "not_yet", f"the check could not be made ({exc.__class__.__name__})", None
            host.serving_said = words
            if verdict == SERVES:
                host.serving_proven = True
                host.stage = ""
                self.fleet.image_served(host)
                return True
            if verdict in (FAILED, EXAMPLE_FAILED):
                self.fleet.image_failed(host, f"did not serve: {words}",
                                        example=example if verdict == EXAMPLE_FAILED else None)
                await self.fleet.destroy(host, f"its image did not serve: {words}", failed_preparing=words)
                return False
            if verdict == SUSPECT:
                remembered = self.fleet.image_suspected(host, words, example)
                await self.fleet.destroy(
                    host, f"its {'image' if remembered else 'server'} answered its example input with a server error: "
                          f"{words}", failed_preparing=words)
                return False
            host.stage = f"checking it serves: {words}"
            return False
        now = time.time()
        if host.serving_asked_at is not None and now - host.serving_asked_at < self.SERVING_SPACING_S:
            return False
        host.serving_asked_at = now
        container = self.fleet.container_build_for(host.builds or None)
        tag = self.fleet.image_of(host) or (container.tag if container is not None else "")
        example = container.example if container is not None else None
        host.stage = "checking it serves: /v1/models" + (", then its example input" if example is not None else "")

        async def ask() -> tuple[str, str, Any]:
            verdict, words = await engine.serves(client, tag, example)
            return verdict, words, example  # judged by the example it was asked with

        self._serving_checks[host_id] = asyncio.create_task(ask(), name=f"serves:{host_id}")
        return False

    async def _bring_up_through_its_agent(self, host_id: str, host: Any, client: httpx.AsyncClient) -> None:
        """Prepare a host whose engine cannot answer until its models are on disk (D97).

        Every other host is proven up by its engine answering: that is when the pool installs
        its agent and starts preparing. An engine that serves only what it was started with
        answers nothing until the agent has fetched its weights — so waiting for it would wait
        for ever, and the host would be given up as never having started. Here the **agent**
        answering is the proof: it only runs once the image is up and its filesystem usable.
        """
        host.mark_preparing()
        if host.agent is None:
            if self.fleet.agent_never_coming(host):
                # Nothing else can prepare it, so it is given up now, saying why — not left to the
                # start limit, which would blame the machine ("never started") and avoid it (D208).
                said = (f"no agent could be installed ({host.agent_detail or 'agents are off for rented hosts'}), "
                        "and only an agent can prepare this host")
                await self.fleet.destroy(host, said, failed_preparing=said)
                return
            now = time.time()
            if host.agent_tried_at is not None and now - host.agent_tried_at < self.AGENT_SPACING_S:
                return  # a machine still settling is given time, not every attempt at once
            host.agent_tried_at = now
            await self.fleet.install_agent(host)
            if host.agent is None:
                return
            await self.fleet.ask_agent(host)
        if host.engine_seen_at is None:
            # It has started: its agent answers from it. "Never started" is over.
            host.engine_seen_at = time.time()
        if host_id not in self._preparing:
            self._preparing[host_id] = asyncio.create_task(
                self._prepare_rented(host_id, client), name=f"prepare:{host_id}"
            )

    async def _give_hub_token(self, host_id: str, host: Any) -> None:
        try:
            await self.fleet.give_hub_token_late(host)
        except Exception:  # noqa: BLE001 - recorded; tried again in its turn
            log.exception("giving %s's agent the hub's token failed", host_id)
        finally:
            self._preparing.pop(host_id, None)

    #: How many preparations in a row an agent may leave unanswered, each asking several times,
    #: before the machine is prepared, and judged, as one without an agent.
    AGENT_SILENCES = 3

    async def _prepare_rented(self, host_id: str, client: httpx.AsyncClient) -> None:
        assert self.fleet is not None
        host = self.fleet.hosts.get(host_id)
        if host is None:
            return
        try:
            if await self.fleet.models_from_sibling_pending(host):
                return  # a copy from a sibling is still coming (D116); the next pass looks again
            # An Ollama host with several cards runs a server on each once its agent's launcher
            # is there (D190): started again so, before anything is pulled — once.
            await self.fleet.start_per_card(host)
            if await self.fleet.give_hub_token_late(host):
                return  # its agent was put on again with the hub's token, or the hub is being asked (D395)
            # A host with an agent is fetched by its agent: one pull at a time, each model
            # loaded as its own download finishes (D57). Without one, the pool does it the way
            # it always has, over the engine's own API.
            through_agent = await self.fleet.load_model_set_through_agent(host)
            host.agent_silent = host.agent_silent + 1 if through_agent is None and host.agent is not None else 0
            if through_agent is False:
                errors = [
                    f"{model.get('tag')}: {model.get('error')}"
                    for model in (host.agent_models or {}).get("models", [])
                    if (model or {}).get("error")
                ]
                if errors and await self.fleet.give_hub_token_late(host, refused=True):
                    return  # a repository gated since it was asked about: fetched with the token now (D395)
                if errors:
                    if host.token_tries >= self.config.rented.agent_attempts and not self.fleet.serving(host):
                        errors.append(str((host.hub_token or {}).get("why")))  # why it has no token (D395)
                    # Only now: a machine recovered above did nothing wrong, and its history says so.
                    if not host.released:
                        self.fleet.events.record(
                            "prepare_failed",
                            f"{host.host_id}: its agent could not hold the model set — {'; '.join(errors)}",
                            host_id=host.host_id, lease_id=host.lease_id,
                        )
                    # The reason the machine gave, not a summary of it: "could not hold the
                    # model set" told the operator nothing about a process that had died.
                    said = f"could not serve the model set — {'; '.join(errors)}"
                    await self.fleet.destroy(host, said[:len("could not serve the model set — ") + 400],
                                             failed_preparing=said)
                return  # still coming; the next pass asks again
            if through_agent:
                return
            engine = self.engine_for(host)
            needs_agent = engine.loads_by_restart or self.fleet.weights_through_agent(host)
            if needs_agent or (self.fleet.prepared_by_agent(host)
                               and (host.agent is None or host.agent_silent < self.AGENT_SILENCES)):
                # Nothing but the agent can fetch for this engine (D90): its own API has no pull.
                # An agent not answering yet is waited for; one the pool has stopped trying to
                # install means this host can never serve, and is given up saying why. One that
                # stays silent where the engine answers for itself is not waited for past a few tries.
                if self.fleet.agent_never_coming(host):
                    said = (f"no agent could be installed ({host.agent_detail or 'it was not said why'}), and "
                            "nothing else can fetch this engine's models")
                    await self.fleet.destroy(host, said, failed_preparing=said)
                return
            # The host's own engine, not the pool's default (D93): the two can differ.
            loaded = await self.fleet.load_model_set(host, engine, client)
            if not loaded:
                await self.fleet.destroy(host, "could not hold the pool's model set",
                                         failed_preparing=host.failed_preparing)
        except Exception:  # noqa: BLE001 - recorded; the host stays preparing and is retried
            log.exception("preparing %s failed", host_id)
        finally:
            self._preparing.pop(host_id, None)

    def engine_for(self, host: Any) -> Engine:
        """The engine on that machine (D93).

        Two kinds of host reach this. A configured one carries its `HostConfig` and names its
        own engine or inherits the pool's; a rented one has no such config and runs whatever
        the rented configuration says.
        """
        config = getattr(host, "config", None)
        if config is None and self.fleet is not None:
            # What the machine was rented to run, not what the pool rents now (D98): a switch
            # of engine must not make a running host look like the other one.
            return self.fleet.engine_of(host)
        if config is not None:
            # Under `auto`, the engine its agent chose — the pool's own until it has said (D161).
            name = self.engine_name_of(host) or self.config.engine
        else:
            name = self.config.rented_engine()
        if name not in self.engines:
            # An engine the file started naming after this process began — loaded on first use
            # rather than silently answered by the pool's default adapter.
            self.engines[name] = get_engine(name)
        return self.engines[name]

    def _rented_models(self) -> list[str]:
        """What a rented host is asked to hold (D89). With `all`, the pool's whole set; with
        `declared`, what the rented configuration names, or anything the pool still needs."""
        rented = self.config.rented
        if rented is not None and rented.rent_profiles:
            return rented_profile_models(rented)
        if self.config.pool.models_per_host == "all" or rented is None or rented.models is None:
            return list(self.config.pool.model_set)
        return list(rented.models)

    def _rented_required_tags(self) -> frozenset[str]:
        rented = self.config.rented
        if rented is not None and rented.rent_profiles:
            return frozenset(tag for models in rented.profiles_rented().values() for tag in models.values())
        engine = self.config.rented_engine()
        # As on the machine a search is for (D303): the platform its engine's machines run on.
        variants = variants_for_host(
            self._rented_models(), self.config.catalog, self.config.rented_capabilities(engine), engine
        )
        return frozenset(v[0].tag for v in variants.values() if v)

    def _publish_rented(self) -> None:
        if self.fleet is None or self.config.rented is None:
            return
        by_engine: dict[tuple[str, frozenset[str]], dict] = {}

        def shared(engine: str, capabilities: frozenset[str]) -> dict:
            # What a shared host of this engine may be asked for (D211): each engine's own builds,
            # resolved for a machine of this platform (D303).
            key = (engine, capabilities)
            if key not in by_engine:
                by_engine[key] = variants_for_host(self._rented_models(), self.config.catalog, capabilities, engine)
            return by_engine[key]

        live = set()
        for host_id, host in self.fleet.hosts.items():
            if host.released or not host.dial_url:
                continue
            live.add(host_id)
            engine = self.fleet.engine_of(host).name
            # What this machine has (D303): `rented.capabilities`' own labels and the platform its
            # offer said its cards run — never one typed in the configuration, so a build that
            # requires another platform's cards is not resolved on it.
            capabilities = self.fleet.capabilities_of(host)
            self.table.publish(
                HostRow(
                    host_id=host_id,
                    kind="rented-interruptible" if host.interruptible else "rented-on-demand",
                    transport_type="http",
                    priority=20,
                    dial_url=host.dial_url,
                    state=host.state if host.state in ("ready", "preparing", "draining") else "preparing",
                    workers=host.workers,
                    capabilities=tuple(sorted(capabilities)),
                    # A workload's host advertises its own model and nothing else; a shared host never
                    # advertises a workload's (D115, the review's finding 7).
                    variants=self._rented_variants_of(
                        host, shared(engine, capabilities) if not host.workload else variants_for_host(
                            list(host.builds or {}), self.config.catalog, capabilities, engine),
                        engine, capabilities),
                    resident=getattr(host, "resident", frozenset()),
                    # The engine this machine was rented to run (D93, D211), whatever the pool buys now.
                    engine=engine,
                    lease_id=host.lease_id,
                    provider_ref=self.fleet.published_ref(host),
                    hourly_rate=host.bid_hourly,
                    workload=host.workload,
                    burst=host.burst,
                    # What a workload's machine says its build takes besides text (D143, D394): a job of
                    # the workload's waits for no other machine.
                    observed={tag: tuple(sorted(found)) for tag, found in self.fleet.inputs_said(host).items()},
                )
            )
        # A row held back at a restart is a host the pool may still hold: kept until its
        # connection can be asked, or the next supervisor would sweep it as a stray (D61, D129).
        held_back = {r.host_id for rows in self.fleet.pending_adoption.values() for r in rows}
        for row in self.table.all():
            if row.kind in RENTED_KINDS and row.host_id not in live and row.host_id not in held_back:
                self.table.remove(row.host_id)

    def _rented_variants_of(self, host: Any, variants: dict, engine: Optional[str] = None,
                            capabilities: Optional[frozenset[str]] = None) -> dict:
        """What the router may resolve each model to on this rented host: the build its profile
        named, where it was bought as one (D111) — the same model may be a different build on
        another host — and otherwise every build the catalog offers rented hosts. `capabilities`:
        the machine's own (D303); a machine of its engine's platform where none is given."""
        builds = getattr(host, "builds", None) or {}
        runs = engine or self.config.rented_engine()
        if capabilities is None:
            capabilities = self.config.rented_capabilities(runs)
        # A machine bought for one model of a set spread across machines (D94) holds that one and
        # no other: published as holding the rest, a request for another would read it as theirs
        # — as on its way, or ready and holding it (D315 reads both).
        bought_for = (set(getattr(host, "models", None) or ()) if not builds and self.fleet is not None
                      and self.fleet.one_model_per_host else set())
        published = {}
        # What it does without (D395): never offered there, nor a model it holds no build of.
        set_aside = self.fleet.set_aside(host) if self.fleet is not None else {}
        models_aside = self.fleet.models_aside(host) if set_aside else frozenset()
        for name, group in variants.items():
            if builds:
                if name not in builds:
                    continue
                group = tuple(v for v in group if v.tag == builds[name]) or tuple(
                    # A build the profile has since dropped: still what this machine holds.
                    v for v in literal_variants_for_host([name], self.config.catalog, capabilities, runs).values()
                    if v.tag == builds[name]
                )
            elif bought_for and name not in bought_for:
                continue
            if name in models_aside:
                continue
            group = tuple(v for v in group if v.tag not in set_aside)
            published[name] = tuple((v.tag, v.runtime_class, v.enforces_schema) for v in group)
        return published

    async def _probe(self, host: SupervisedHost) -> None:
        """The pool verifies a host's engine; it never configures it, and never triggers a
        pull or a load."""
        if host.state is HostState.DISABLED:
            host.not_ready, host.not_ready_said = frozenset(), None
            return

        previous = host.state
        unsettled = self._engine_unsettled(host)
        if unsettled is not None:
            # `auto`, and its agent has not said which engine it runs — or the machine runs another
            # engine than the one configured (D161): nothing to probe, and nothing to route to.
            host.state = HostState.PREPARING
            host.last_error = unsettled
            host.engine_answers = False
            host.resident = host.available = host.not_ready = host.pinned_loading = frozenset()
            host.last_probe_at = time.monotonic()
            return
        engine = self.engine_for(host)
        from_agent = bool(getattr(engine, "residency_from_agent", False))
        health = await engine.health(host.client)
        if not health.ok:
            host.resident = frozenset()
            host.available = frozenset()
            host.not_ready = host.pinned_loading = frozenset()
            # An engine that went away may come back another version, taking other inputs: its
            # builds are asked again on the first probe that finds it (D143).
            host.observed_for = frozenset()
            starting = self._agent_is_installing(host) or (self._agent_is_starting_it(host) if from_agent else None)
            if starting:
                # Its agent fetches the model and starts the server with it (D148): a server not
                # answering yet is one being brought up, not a host that went away.
                host.state = HostState.PREPARING
                host.last_error = starting
            else:
                host.state = HostState.UNREACHABLE
                host.last_error = health.detail
        else:
            try:
                if from_agent:
                    # The server cannot say what it holds; the agent that started it does (D148).
                    resident, available = self._agent_holds(host)
                else:
                    resident = await engine.models_resident(host.client)
                    available = await engine.models_available(host.client)
            except httpx.HTTPError as exc:
                host.state = HostState.UNREACHABLE
                host.last_error = str(exc)
                host.resident = frozenset()
                host.available = frozenset()
                host.not_ready = host.pinned_loading = frozenset()
                host.observed_for = frozenset()
            else:
                host.resident = resident
                host.available = available
                # A pinned build serves only while it is loaded; an on-demand one while it is on
                # disk, and the engine loads it on first use — each as its own residency says
                # (D272). Neither ever downloads.
                on_demand = {tag for tag in host.required_tags if host.residency_of(tag) == "on_demand"}
                # A pinned build on disk that its agent is still loading is served meanwhile where
                # the engine would load it on first use anyway (D283): the request that finds it
                # cold pays the load, as an on-demand one's does. Not one the agent failed to load.
                host.pinned_loading = self._pinned_loading(host, engine, host.required_tags - on_demand,
                                                           resident, available)
                missing = (on_demand - available) | (host.required_tags - on_demand - resident - host.pinned_loading)
                what = ("not on disk" if missing <= on_demand else "not resident" if not missing & on_demand
                        else "not on disk or not resident")
                # Ready while any of its models can be served, each routed only while it can be
                # (D277): one still downloading, or failed, no longer takes the others out. Not so
                # where bringing a model in restarts what serves the others (vLLM, D160; ONNX's one
                # server): that restart would cut off the others' requests.
                host.not_ready = frozenset(missing)
                if missing and (missing == host.required_tags or takes_models_by_restart(engine)):
                    host.state = HostState.PREPARING
                    # The agent's own words, while it fails to fetch or hold one — and how often it
                    # has tried — rather than only that something is missing.
                    said = host.agent.models if host.agent else None
                    # Held for its cards (D289 (7)): what is missing was never asked of its agent.
                    host.last_error = self._held_for_cards(host) or agents.model_trouble(said, missing) or (
                        f"model set {what}: missing {sorted(missing)}")
                    own = {tag: r for tag, r in host.model_residency.items() if tag in host.required_tags}
                    if agents.residency_unheard(said, own):
                        host.last_error += ("; its agent does not take a model's own residency (gpm-agent older than "
                                            "0.43.0 holds every model as the host's residency says, D272): "
                                            "upgrade gpm-agent on that machine")
                else:
                    host.state = HostState.READY
                    host.last_error = None
                await self._observe_inputs(host)

        host.engine_answers = health.ok
        upgrade = self.upgrades.active.get(host.host_id)
        if upgrade is not None:
            # An upgrade owns the host until it is done: the router must not send it work.
            host.state = HostState.PREPARING
            host.last_error = upgrade.reason(str((host.install or {}).get("engine") or "the engine"))
        if host.state is HostState.READY:
            # What was said is kept while the host is out of routing — a missed health check, an
            # upgrade, its only model evicted and loaded again — so a model failed for days is not
            # said again after each; only disabling or reconfiguring the host forgets it.
            self._say_models_not_ready(host)
        host.last_probe_at = time.monotonic()
        if host.state is not previous:
            log.info(
                "host %s: %s -> %s (%s)",
                host.host_id,
                previous.value,
                host.state.value,
                host.last_error or "ok",
            )

    @staticmethod
    def _pinned_loading(host: SupervisedHost, engine: Any, pinned: frozenset[str],
                        resident: frozenset[str], available: frozenset[str]) -> frozenset[str]:
        """The pinned builds served while their agent loads them (D283): on disk and not loaded, on
        an engine that loads a model on first use — not one that takes a model only by restarting
        (vLLM, ONNX), nor one whose server serves the one model it was started with (whisper.cpp,
        a container) — and listed in the agent's own report on its models as held pinned, with no
        failure. That report is the agent saying it holds them pinned: there is none where the agent
        does not manage the host's models (`manage_models: false`), nor for a pass whose report did
        not come, and an agent older than 0.43.0 does not say a model's own residency — none of
        those has an agent loading the build, so it waits to be loaded, as before."""
        if host.agent is None or not host.agent.reachable or takes_models_by_restart(engine):
            return frozenset()
        if getattr(engine, "residency_from_agent", False) and not getattr(engine, "loads_on_request", False):
            return frozenset()
        said = host.agent.models
        if not isinstance(said, dict) or not isinstance(said.get("models"), list):
            return frozenset()
        held_pinned = {m["tag"] for m in said["models"]
                       if isinstance(m, dict) and isinstance(m.get("tag"), str)
                       and m.get("residency") == "pinned" and not m.get("error")}
        return frozenset(((pinned & available) - resident) & held_pinned)

    def _say_models_not_ready(self, host: SupervisedHost) -> None:
        """A ready host's models, one by one (D277): an event when one cannot be served there — on
        becoming ready without it, or dropping out while the host serves the rest — and when it can
        again; once per change. What was said is kept while the host is out of routing (a missed health
        check, an engine upgrade), which does not change its models. The agent's own events say how its
        downloads and failures go."""
        before = host.not_ready_said
        host.not_ready_said = host.not_ready
        said = host.agent.models if host.agent else None
        for tag in sorted(host.not_ready - (before or frozenset())):
            words = ("the provider does not offer it" if host.config.kind == "hosted" else agents.model_not_ready_words(
                said, tag, on_disk=tag in host.available, on_demand=host.residency_of(tag) == "on_demand"))
            self.events.record(
                "model_not_servable",
                f"host {host.host_id}: {tag} cannot be served there now ({words}); the host serves its other models",
                host_id=host.host_id, numbers={"tag": tag},
            )
        for tag in sorted((before or frozenset()) - host.not_ready):
            if tag in host.required_tags:
                self.events.record("model_servable", f"host {host.host_id}: {tag} can be served there now",
                                   host_id=host.host_id, numbers={"tag": tag})

    @staticmethod
    def _agent_models(host: SupervisedHost) -> list[dict[str, Any]]:
        report = (host.agent.models if host.agent is not None and host.agent.reachable else None) or {}
        return [m for m in report.get("models") or [] if isinstance(m, dict) and isinstance(m.get("tag"), str)]

    def _agent_holds(self, host: SupervisedHost) -> tuple[frozenset[str], frozenset[str]]:
        """What the agent says its engine serves, and what it has on disk — only for the model
        set it was asked to hold, which is all it reports on."""
        models = self._agent_models(host)
        return (
            frozenset(m["tag"] for m in models if m.get("loaded")),
            frozenset(m["tag"] for m in models if m.get("on_disk")),
        )

    def _agent_is_installing(self, host: SupervisedHost) -> Optional[str]:
        """Why the engine is not answering, where its agent is installing it (S9): what it is
        doing, how far, how fast — a download of an engine can take an hour on a slow line, and
        "unreachable" would read as a failure. None where the agent says nothing of the kind."""
        if host.agent is None or not host.agent.reachable:
            return None
        engine = (host.agent.facts or {}).get("engine") or {}
        install = engine.get("install") if isinstance(engine, dict) else None
        if not isinstance(install, dict) or not install.get("allowed"):
            return None
        name = str(install.get("engine") or "its engine")[:40]
        working = install.get("working")
        if isinstance(working, dict):
            step, version = str(working.get("step") or "working")[:40], str(working.get("version") or "")[:40]
            done, total, rate = working.get("done"), working.get("total"), working.get("bytes_per_s")
            said = f"its agent is installing {agents.printable(name, 40)} {agents.printable(version, 40)}: {agents.printable(step, 40)}"
            if isinstance(done, int) and isinstance(total, int) and total > 0:
                said += f" {_size_words(done)} of {_size_words(total)} ({min(done * 100 // total, 100)}%)"
            elif isinstance(done, int) and done > 0:
                said += f" {_size_words(done)}"
            if isinstance(rate, int) and rate > 0:
                said += f" at {_size_words(rate)}/s"
                if isinstance(done, int) and isinstance(total, int) and total > done:
                    said += f", about {_duration_words((total - done) / rate)} left"
            return said
        if install.get("running") is None and install.get("error"):
            return f"its agent has not installed {name} yet: {agents.printable(install['error'])}"
        return None

    def _agent_is_starting_it(self, host: SupervisedHost) -> Optional[str]:
        """Why the server is not answering, as its agent tells it — or None when the agent says
        nothing that explains it, and the host is unreachable like any other."""
        trouble = agents.model_trouble(host.agent.models if host.agent else None, host.required_tags)
        if trouble:
            return trouble
        for model in self._agent_models(host):
            pulling = model.get("pulling")
            if isinstance(pulling, dict):
                done, total = pulling.get("completed_bytes"), pulling.get("total_bytes")
                share = f" ({done * 100 // total}%)" if isinstance(done, int) and isinstance(total, int) and total else ""
                return f"its agent is fetching {model['tag']}{share}"
            if not model.get("on_disk"):
                return f"its agent has yet to fetch {model['tag']}"
            if not model.get("loaded"):
                return f"its agent is starting the server with {model['tag']}"
        return None

    async def _observe_inputs(self, host: SupervisedHost) -> None:
        """Ask the engine what each of this host's builds takes, where it can say (D143) — when
        the builds change, and every ten minutes, which is how an engine upgraded in place is
        noticed. Never on the request path: the router reads what is published here. An engine
        whose agent says what it holds says this too, where it can (D282): taken from the agent's
        last report on every probe, as what it holds is."""
        engine = self.engine_for(host)
        ask = getattr(engine, "observed_inputs", None)
        tags = frozenset(v.tag for variants in host.variants.values() for v in variants) & (host.available | host.resident)
        if ask is None:
            if getattr(engine, "residency_from_agent", False):
                host.observed = agents.inputs_said(host.agent.models if host.agent else None, tags)
            return
        if tags == host.observed_for and time.monotonic() - host.observed_at < 600:
            return
        try:
            host.observed = await ask(host.client, set(tags))
        except httpx.HTTPError:
            return
        host.observed_for, host.observed_at = tags, time.monotonic()

    def _publish_all(self) -> None:
        for host in self.hosts.values():
            self.table.publish(
                HostRow(
                    host_id=host.host_id,
                    kind=host.config.kind,
                    transport_type=host.config.transport.type,
                    priority=host.config.routing_priority,
                    dial_url=host.dial_url,
                    state=host.state.value,
                    workers=host.config.workers,
                    capabilities=tuple(sorted(host.capabilities)),
                    variants={
                        name: tuple(
                            (v.tag, v.runtime_class, v.enforces_schema) for v in variants
                        )
                        for name, variants in host.variants.items()
                    },
                    resident=host.resident,
                    available=host.available,
                    observed={tag: tuple(sorted(found)) for tag, found in host.observed.items()},
                    residency=host.config.residency,
                    model_residency=host.routing_residency,
                    engine=self.engine_name_of(host) or self.config.engine,
                    last_error=host.last_error,
                    # The builds it cannot serve now because its engine moves to a version that
                    # serves them, in its agent's words, for the router's 503 (D367).
                    waiting=agents.waiting_said(host.agent.models if host.agent and host.agent.reachable else None,
                                                host.required_tags - host.resident),
                )
            )
            # When the table first said it out of service — after the row is written, so the router
            # cannot have read it out of service earlier than this (D306).
            if host.state is not HostState.DISABLED:
                host.out_of_service_since = None
            elif host.out_of_service_since is None:
                host.out_of_service_since = time.time()

    def tunnel_status(self, host_id: str) -> Optional[dict[str, object]]:
        tunnel = self.hosts[host_id].tunnel
        if tunnel is None:
            return None
        return {
            "up": tunnel.up,
            "local_port": tunnel.local_port,
            "restarts": tunnel.restarts,
            "last_error": tunnel.last_error,
        }


async def run(config: PoolConfig, database: Database, config_path: Optional[str] = None) -> None:
    """Run a supervisor until cancelled, with the control API beside it when a key exists."""
    import uvicorn

    from ..tls import path as tls_path
    from ..tls import read_password
    from .control import create_control_app

    supervisor = Supervisor(config, database, config_path=config_path)
    server: Optional[uvicorn.Server] = None
    serving: Optional[asyncio.Task[None]] = None
    try:
        await supervisor.start()

        if config.auth.admin_hashes():
            server = uvicorn.Server(
                uvicorn.Config(
                    create_control_app(supervisor, config),
                    host=config.control.host,
                    port=config.control.port,
                    ssl_certfile=tls_path(config.control.tls_certfile),
                    ssl_keyfile=tls_path(config.control.tls_keyfile),
                    ssl_keyfile_password=read_password(config.control.tls_keyfile_password_file),
                    # Its own scheme and client, never a proxy's say-so: a plain-HTTP proxy on this
                    # machine could otherwise claim HTTPS for a credential sent in clear (T26).
                    proxy_headers=False,
                    log_level="warning",
                )
            )
            serving = asyncio.create_task(server.serve())
            log.info("control API on %s:%d", config.control.host, config.control.port)
        else:
            log.warning(
                "no admin key configured, so the control API is not served. Create one with "
                "`gpm key create --role admin` — leases cannot be opened without it."
            )

        await supervisor.run_forever()
    finally:
        if server is not None:
            server.should_exit = True
        if serving is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(serving, timeout=10)
        await supervisor.aclose()
