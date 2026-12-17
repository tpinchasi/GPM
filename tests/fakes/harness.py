"""A pool running for real: fake engines and the router, each on its own port.

Tests drive it with ordinary synchronous clients, so what they exercise is the same path a
real app takes — real sockets, real streaming, real disconnects.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Optional

import httpx
import uvicorn
from gpm_server.config import PoolConfig
from gpm_server.db import Database
from gpm_server.router.app import create_app
from gpm_server.supervisor import Supervisor

from .fake_ollama import FakeOllama, unused_port

APP_KEY = "test-app-key"
STUB_FORWARDER = Path(__file__).parent / "stub_forwarder.py"


def stub_ssh_command(transport: Any, local_port: int) -> list[str]:
    """What the tunnel supervisor runs instead of `ssh -N -L` in tests."""
    return [
        sys.executable,
        str(STUB_FORWARDER),
        str(local_port),
        transport.remote_host,
        str(transport.remote_port),
    ]


class BackgroundLoop:
    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        while not self.loop.is_running():
            time.sleep(0.005)

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def run(self, coro: Any) -> Any:
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout=30)

    def spawn(self, coro: Any) -> Any:
        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    def stop(self) -> None:
        if not self.loop.is_running():
            return  # stopped already: nothing would run what is queued
        # What is still pending is cancelled and let finish, as `asyncio.run` does at its end: a
        # task cancelled just before the stop (a request's disconnect watcher, say) would
        # otherwise be destroyed while still pending.
        with contextlib.suppress(Exception):
            self.run(_cancel_the_rest())
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout=5)


async def _cancel_the_rest() -> None:
    rest = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
    for task in rest:
        task.cancel()
    await asyncio.wait_for(asyncio.gather(*rest, return_exceptions=True), timeout=5)


class PromptServer(uvicorn.Server):
    """uvicorn's server, stopping as soon as it is told.

    Stock uvicorn notices `should_exit` on its next 0.1 s tick and then pauses a fixed 0.1 s in
    its shutdown; a suite that starts and stops thousands of servers spends minutes on those
    waits. Here the main loop wakes when `wake()` is called and the shutdown polls instead of
    pausing. Nothing else changes: the listener closes first, requests in flight finish, and the
    app's lifespan shutdown runs, as in `uvicorn.Server.shutdown` (whose order this follows).
    Copied from uvicorn 0.53.0: re-check `shutdown` against uvicorn's own on an upgrade.
    """

    POLL_S = 0.005

    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self._woken = asyncio.Event()

    def wake(self, loop: asyncio.AbstractEventLoop) -> None:
        """Tell the main loop, from any thread, to look at `should_exit` now."""
        loop.call_soon_threadsafe(self._woken.set)

    async def main_loop(self) -> None:
        counter = 0
        while not await self.on_tick(counter):
            counter = (counter + 1) % 864000
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._woken.wait(), 0.1)

    async def shutdown(self, sockets: Optional[list[Any]] = None) -> None:
        for server in self.servers:
            server.close()
        for sock in sockets or []:
            sock.close()
        for connection in list(self.server_state.connections):
            connection.shutdown()
        # An idle connection closes on the next turn of the loop; one with a response in flight
        # once that response is sent. uvicorn sleeps 0.1 s, then polls each 0.1 s; this polls.
        while (self.server_state.connections or self.server_state.tasks) and not self.force_exit:
            await asyncio.sleep(self.POLL_S)
        for server in self.servers:
            await server.wait_closed()
        if not self.force_exit:
            await self.lifespan.shutdown()


class ServerHandle:
    def __init__(self, app: Any, loop: BackgroundLoop, port: Optional[int] = None):
        self.port = port or unused_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._loop = loop
        self._server = PromptServer(
            uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning")
        )
        self._future = loop.spawn(self._server.serve())
        deadline = time.monotonic() + 10
        while not self._server.started:
            if time.monotonic() > deadline:
                raise RuntimeError(f"server on port {self.port} did not start")
            time.sleep(0.01)

    def begin_stop(self) -> None:
        """Ask the server to stop, without waiting for it to finish."""
        self._server.should_exit = True
        self._server.wake(self._loop.loop)

    def wait_stopped(self) -> None:
        with contextlib.suppress(Exception):
            self._future.result(timeout=10)

    def stop(self) -> None:
        self.begin_stop()
        self.wait_stopped()


def stop_all(servers: Any) -> None:
    """Stop several servers at once: each drains as `ServerHandle.stop` does, side by side."""
    servers = list(servers)
    for server in servers:
        server.begin_stop()
    for server in servers:
        server.wait_stopped()


@dataclasses.dataclass
class EngineSpec:
    id: str
    resident: set[str]
    kind: str = "local"
    workers: int = 1
    capabilities: list[str] = dataclasses.field(default_factory=list)
    priority: Optional[int] = None
    chunk_delay_s: float = 0.0
    chunks: int = 3
    #: "http" or "tunnel" — how the router reaches this engine.
    transport: str = "http"
    #: Tags on this engine's disk but not loaded; `resident` tags are on disk as well.
    available: set[str] = dataclasses.field(default_factory=set)
    #: "pinned" or "on_demand" — the host's residency policy in the pool's configuration.
    residency: str = "pinned"
    #: Which engine this machine runs: "ollama", or "vllm" for one that serves nothing until it
    #: is started with models on disk (D97). Only for machines the pool rents.
    engine: str = "ollama"


@dataclasses.dataclass
class RunningEngine:
    spec: EngineSpec
    fake: Any
    server: ServerHandle

    @property
    def base_url(self) -> str:
        return self.server.base_url


class PoolHarness:
    def __init__(
        self,
        engines: list[EngineSpec],
        *,
        model_set: list[str],
        catalog: Optional[dict[str, Any]] = None,
        queue_timeout_s: float = 30.0,
        probe_interval_s: float = 3600.0,
        upstream_connect_timeout_s: float = 2.0,
        upstream_read_timeout_s: float = 300.0,
        extra_hosts: Optional[list[dict[str, Any]]] = None,
        host_overrides: Optional[dict[str, dict[str, Any]]] = None,
        rentable: Optional[list[EngineSpec]] = None,
        rented: Optional[dict[str, Any]] = None,
        pool_settings: Optional[dict[str, Any]] = None,
        delivery: Optional[dict[str, Any]] = None,
        extra_config: Optional[dict[str, Any]] = None,
        raw_config: Optional[dict[str, Any]] = None,
    ):
        """`raw_config`: a whole pool file as read, run as it is — but for its database, which is
        this test's own; the other arguments then say nothing of the configuration."""
        self.loop = BackgroundLoop()
        self._tmp = tempfile.TemporaryDirectory()
        self.engines: dict[str, RunningEngine] = {}

        host_entries = []
        for spec in engines:
            if spec.engine == "vllm":
                from .fake_vllm import FakeVllm

                fake = FakeVllm()
                fake.start(spec.resident)  # a machine someone else started, serving its models
            elif spec.engine == "whisper-cpp":
                from .fake_whisper_cpp import FakeWhisperCpp

                fake = FakeWhisperCpp()
                fake.start(spec.resident)  # started by its agent, which the test stands in for
            elif spec.engine in ("onnx", "container", "pytorch"):
                from .fake_predict_server import FakePredictServer

                fake = FakePredictServer()
                fake.start(spec.resident)  # started by its agent, which the test stands in for
            else:
                fake = FakeOllama(
                    resident=spec.resident, available=spec.available,
                    chunk_delay_s=spec.chunk_delay_s, chunks=spec.chunks,
                )
            server = ServerHandle(fake.app, self.loop)
            self.engines[spec.id] = RunningEngine(spec=spec, fake=fake, server=server)
            if spec.transport == "tunnel":
                dialled: dict[str, Any] = {
                    "type": "tunnel",
                    "ssh_host": "127.0.0.1",
                    "remote_host": "127.0.0.1",
                    "remote_port": server.port,
                    "known_hosts": str(Path(self._tmp.name) / "known_hosts"),
                }
            else:
                dialled = {"type": "http", "base_url": server.base_url}
            entry: dict[str, Any] = {
                "id": spec.id,
                "kind": spec.kind,
                "workers": spec.workers,
                "capabilities": spec.capabilities,
                "transport": dialled,
            }
            if spec.engine != "ollama":
                entry["engine"] = spec.engine
            if spec.priority is not None:
                entry["priority"] = spec.priority
            if spec.residency != "pinned":
                entry["residency"] = spec.residency
            for key, value in (host_overrides or {}).get(spec.id, {}).items():
                if isinstance(value, dict) and isinstance(entry.get(key), dict):
                    entry[key].update(value)
                else:
                    entry[key] = value
            host_entries.append(entry)
        # Hosts the harness does not run — a real engine someone else started.
        host_entries.extend(extra_hosts or [])

        # Engines the pool can *rent*: started here, but not configured as hosts. The fake
        # provider hands one out when it creates an instance.
        self.rentable: dict[str, RunningEngine] = {}
        rentable_urls: list[str] = []
        for spec in rentable or []:
            if spec.engine == "vllm":
                from .fake_vllm import FakeVllm

                fake = FakeVllm()
            elif spec.engine in ("onnx", "container", "pytorch"):
                from .fake_predict_server import FakePredictServer

                fake = FakePredictServer()  # started by its agent, which the test stands in for
            else:
                fake = FakeOllama(
                    resident=spec.resident, available=spec.available,
                    chunk_delay_s=spec.chunk_delay_s, chunks=spec.chunks,
                )
            server = ServerHandle(fake.app, self.loop)
            self.rentable[spec.id] = RunningEngine(spec=spec, fake=fake, server=server)
            rentable_urls.append(server.base_url)

        rented_section = dict(rented) if rented else None
        if rented_section is not None and "engine" not in rented_section:
            # Rented hosts run vLLM unless told otherwise (D147); the hosts a test can rent run
            # what their specs say, so the configuration says the same.
            rented_engines = {spec.engine for spec in rentable or []}
            rented_section["engine"] = "vllm" if rented_engines == {"vllm"} else "ollama"
        if rented_section is not None and "providers" in rented_section:
            connections = {name: dict(conn) for name, conn in rented_section["providers"].items()}
            for conn in connections.values():
                conn["settings"] = {"engine_urls": rentable_urls, **(conn.get("settings") or {})}
            rented_section["providers"] = connections
        elif rented_section is not None:
            settings = dict(rented_section.get("provider_settings") or {})
            settings.setdefault("engine_urls", rentable_urls)
            rented_section["provider_settings"] = settings

        self.config = PoolConfig.model_validate(
            {**raw_config, "request_log": str(Path(self._tmp.name) / "gpm.sqlite3")}
        ) if raw_config is not None else PoolConfig.model_validate(
            {
                "pool": {
                    "name": "test",
                    "model_set": model_set,
                    "queue_timeout_s": queue_timeout_s,
                    "probe_interval_s": probe_interval_s,
                    "upstream_connect_timeout_s": upstream_connect_timeout_s,
                    "upstream_read_timeout_s": upstream_read_timeout_s,
                    **({"delivery": delivery} if delivery else {}),
                    **(pool_settings or {}),
                },
                "auth": {"app_keys": [APP_KEY]},
                # The database the harness opens below: what the pool keeps beside it — uploads,
                # credentials — lands in this test's own directory, never where the tests run.
                "request_log": str(Path(self._tmp.name) / "gpm.sqlite3"),
                "catalog": catalog or {},
                "hosts": host_entries,
                **({"rented": rented_section} if rented_section else {}),
                **(extra_config or {}),
            }
        )
        # Tests never touch real ssh: every forward the pool opens runs the stand-in, and
        # every command it would run on a rented host is recorded instead.
        import gpm_server.transports.tunnel as tunnel_module

        self._real_ssh_command = tunnel_module.build_ssh_command
        tunnel_module.build_ssh_command = stub_ssh_command
        self.commands_on_hosts: list[tuple[str, str]] = []

        # Two halves sharing one database, as they are in production. The supervisor runs as
        # a task here rather than a second process; what the router depends on is the table.
        self.database = Database(Path(self._tmp.name) / "gpm.sqlite3")
        self.supervisor = Supervisor(self.config, self.database)
        if self.supervisor.fleet is not None:
            async def record(host, command):
                self.commands_on_hosts.append((host.host_id, command))
                return 0, ""

            self.supervisor.fleet.run_on_host = record
        self.loop.run(self.supervisor.start())
        self._supervisor_task = self.loop.spawn(self.supervisor.run_forever())

        self.app = create_app(self.config, database=self.database)
        self.server = ServerHandle(self.app, self.loop)
        self.url = self.server.base_url
        self._await_host_table()

    def _await_host_table(self, timeout: float = 15.0) -> None:
        """The router has seen the supervisor's first publish, so a test never races it."""
        deadline = time.monotonic() + timeout
        while len(self.state.hosts) < len(self.config.hosts):
            if time.monotonic() > deadline:
                raise RuntimeError("the router never picked up the published host table")
            time.sleep(0.02)

    # --- control ---

    @property
    def state(self) -> Any:
        return self.app.state.pool

    def reprobe(self) -> None:
        """One supervisor pass, then wait for the router to read the result."""
        self.loop.run(self.supervisor.pass_once())
        self.loop.run(self.state.registry.refresh())

    @property
    def rentable_urls(self) -> list[str]:
        """Every engine the market can hand out, whether or not it has been handed out yet."""
        return [engine.server.base_url for engine in self.rentable.values()]

    def restart_supervisor(self) -> None:
        """What `gpm restart` does: the process is replaced, the hosts stay rented.

        The new supervisor adopts what the old one published, as a fresh process does — this
        is where a restart under load is actually exercised (D61).
        """
        provider = self.supervisor.fleet.provider if self.supervisor.fleet else None
        # A real restart ends the old process, which releases the single-instance lock and
        # leaves the rented hosts alone. Stopping the task without closing the supervisor
        # would leave the lock held, and the new one would refuse to start — correctly.
        self.stop_supervisor()
        self.loop.run(self.supervisor.aclose())
        self.supervisor = Supervisor(self.config, self.database, provider=provider)
        if self.supervisor.fleet is not None:
            async def record(host, command):
                self.commands_on_hosts.append((host.host_id, command))
                return 0, ""

            self.supervisor.fleet.run_on_host = record
            self.supervisor.fleet.provider.reuse_engine_urls = True
        self.loop.run(self.supervisor.start())
        self._supervisor_task = self.loop.spawn(self.supervisor.run_forever())

    def stop_supervisor(self) -> None:
        """Leave the router serving from the last table it saw."""
        self.supervisor._stopping = True
        self._supervisor_task.cancel()

    def stop_engine(self, engine_id: str) -> None:
        self.engines[engine_id].server.stop()

    def request_log(self, limit: int = 100) -> list[dict[str, Any]]:
        return [dict(row) for row in self.state.log.rows(limit)]

    def wait_for_log(self, count: int = 1, timeout: float = 5.0) -> list[dict[str, Any]]:
        """The log is written off the request path, so it lands just after the response."""
        deadline = time.monotonic() + timeout
        while True:
            rows = self.request_log()
            if len(rows) >= count or time.monotonic() > deadline:
                return rows
            time.sleep(0.02)

    # --- clients ---

    def client(self, *, key: Optional[str] = APP_KEY, timeout: float = 30.0) -> httpx.Client:
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        return httpx.Client(base_url=self.url, headers=headers, timeout=timeout)

    def direct_client(self, engine_id: str, timeout: float = 30.0) -> httpx.Client:
        """A client straight to one fake engine — the other half of a fidelity comparison."""
        return httpx.Client(base_url=self.engines[engine_id].base_url, timeout=timeout)

    def close(self) -> None:
        import gpm_server.transports.tunnel as tunnel_module

        tunnel_module.build_ssh_command = self._real_ssh_command
        self.server.stop()
        stop_all(engine.server for engine in self.rentable.values())
        self._supervisor_task.cancel()
        with contextlib.suppress(Exception):
            self.loop.run(self.supervisor.aclose())
        self.database.close()
        stop_all(engine.server for engine in self.engines.values())
        self.loop.stop()
        self._tmp.cleanup()


@contextlib.contextmanager
def pool_harness(engines: list[EngineSpec], **kwargs: Any) -> Iterator[PoolHarness]:
    harness = PoolHarness(engines, **kwargs)
    try:
        yield harness
    finally:
        harness.close()
