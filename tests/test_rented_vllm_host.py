"""Rented vLLM hosts, from an empty disk to serving, with every step in between (D97).

Every piece of this had its own tests, and the path as a whole had none — which is how five
faults survived to the point where the owner asked how to switch his pool to vLLM:

1. the agent would not fetch anything while the engine was not answering, and vLLM cannot
   answer until the weights are there;
2. the pool would not install the agent until the engine answered — the same wait, from the
   other side — and would have given the machine up as never having started;
3. a model downloaded and waiting for its engine was reported as a failure, and the pool
   destroyed the host for it;
4. nothing ever started the engine again once the weights were down;
5. with a model to a host, a host was only called ready when it held *every* rented model — so
   none ever would be.

Each one alone meant a rented machine downloading its model, never serving, and being paid for
until it was given up. So these drive the whole sequence: the real supervisor and router, the
real agent application, the real hub fetch over real HTTP, the real launcher choosing what to
start — with fake vLLM engines behind it and a fake hub in front of it. Two things are replaced:
the SSH install (each host is handed the agent it would have installed) and the starting of an
operating-system process (the launcher's process starter starts the fake engine instead).

Both of the owner's placements are driven: a model to a host, and every model on one host
behind the router.
"""

import io
import json
import time
from pathlib import Path

import httpx
import pytest
from fakes.fake_vllm import FakeHub
from fakes.harness import EngineSpec, ServerHandle, pool_harness
from gpm_agent import engine_control, vllm_launch
from gpm_agent.app import create_app
from gpm_agent.settings import Settings, fingerprint
from gpm_server.providers import default_offer
from gpm_server.supervisor import hostagent

BIG = "gemma4:26b"
EMBED = "an-embed-model"
BIG_REPO = "nvidia/Gemma-4-26B-A4B-NVFP4"
EMBED_REPO = "nomic-ai/nomic-embed-text-v1.5"
AGENT_KEY = "gpmg_" + "b" * 64

HUB = {
    BIG_REPO: {
        "config.json": b'{"architectures": ["Gemma4ForCausalLM"]}',
        "model-00001-of-00002.safetensors": b"w" * 40_000,
        "model-00002-of-00002.safetensors": b"w" * 30_000,
        "tokenizer.json": b"{}",
        "README.md": b"not weights",
    },
    EMBED_REPO: {
        "config.json": b'{"architectures": ["NomicBertModel"]}',
        "model.safetensors": b"e" * 3_000,
    },
}

CATALOG = {
    BIG: {"variants": [{"tag": "gemma4:26b", "engine": "ollama"}, {"tag": BIG_REPO, "engine": "vllm"}]},
    EMBED: {"variants": [{"tag": EMBED, "engine": "ollama"}, {"tag": EMBED_REPO, "engine": "vllm"}]},
}


def rented(**overrides):
    base = {
        "provider": "fake", "engine": "vllm", "image": "vastai/vllm:v0.29.0-cuda-12.9",
        "workers": 2,
        "offer_policy": {"min_disk_gb": 10, "max_all_in_hourly": 0.60}, "bidding": {"premium": 0.02},
        "scale": {"scale_up_after_s": 0},
        "teardown": {"idle_minutes": 10},
    }
    base.update(overrides)
    return base


class Machines:
    """The rented machines' side: one agent per machine, each on its own disk, each in front of
    its own fake vLLM — reached by the pool as it would reach them, one agent URL per host."""

    def __init__(self, pool, tmp_path: Path, monkeypatch):
        self.pool = pool
        self.fleet = pool.supervisor.fleet
        self.fleet.agent_hold_retry_s = 0.01
        self.agents: dict[str, object] = {}          # agent hostname -> agent app
        self.disks: dict[str, Path] = {}             # agent hostname -> its models directory
        self.engines: dict[str, object] = {}         # agent hostname -> its fake vLLM
        self.launches: list[tuple[str, list[str], list[str], bool]] = []
        #: Models whose vLLM process "dies at start": started with a pid nothing answers to,
        #: and never served by the fake engine — what a real crash looks like from outside.
        self.crashes: set[str] = set()
        #: The cards each machine's driver lists; none means one card, placed where CUDA puts it.
        self.devices: list[str] = []
        #: Every vLLM command line the launcher built, with the card it was pinned to.
        self.commands: list[tuple[list[str], str | None]] = []
        #: How long each machine's agent waits for its engine to answer after a restart.
        self.restart_timeout_s = 10
        by_url = {engine.server.base_url.rstrip("/"): engine for engine in pool.rentable.values()}

        async def by_hostname(scope, receive, send):
            name = dict(scope["headers"]).get(b"host", b"").decode().split(":")[0]
            await self.agents[name](scope, receive, send)

        self.fleet._agent_transport = httpx.ASGITransport(app=by_hostname)

        async def installed(host):
            if host.agent is not None:
                return
            engine = by_url.get((host.dial_url or "").rstrip("/"))
            if engine is None:
                return  # a machine this test did not set up (rented after one was given up)
            name = f"agent-{engine.spec.id}"
            disk = tmp_path / engine.spec.id / "models"
            self.disks[name], self.engines[name] = disk, engine.fake
            self.agents[name] = create_app(
                # What the pool tells a vLLM host's agent: its engine, where its models go, and
                # the restart script the machine was booted with.
                Settings(
                    key_hash=fingerprint(AGENT_KEY), engine="vllm", engine_url="http://engine",
                    models_path=str(disk), restart_command=["/var/run/gpm/restart-engine.sh"],
                    engine_env_file=str(tmp_path / engine.spec.id / "engine.env"),
                    restart_timeout_s=self.restart_timeout_s,
                ),
                engine_transport=httpx.ASGITransport(app=engine.fake.app),
            )
            host.agent = hostagent.RentedAgent(url=f"http://{name}", secret=AGENT_KEY)

        monkeypatch.setattr(self.fleet, "install_agent", installed)

        machines = self

        # The machine's restart script runs the agent's real launcher, with the `--proxy` the
        # pool's own start command carries; only the operating-system processes are replaced.
        async def restart(control):
            name = next(n for n, disk in machines.disks.items() if str(disk) == control.settings.models_path)
            disk, engine = machines.disks[name], machines.engines[name]
            # The start command the machine was created with: the router follows what it holds.
            bought = next((h for h in machines.fleet.hosts.values()
                           if h.agent is not None and h.agent.url == f"http://{name}"), None)
            proxy = "--proxy" in (machines.fleet.engine_start_command(bought.models if bought else None) or "")
            on_disk = sorted(p.name for p in vllm_launch.complete_models(disk))
            names: list[str] = []

            def popen(argv, **kwargs):
                if "--served-model-name" in argv:
                    name_started = argv[argv.index("--served-model-name") + 1]
                    if name_started in machines.crashes:
                        kwargs["stdout"].write(b"(APIServer pid=1) INFO loading\n(APIServer pid=1) "
                                               b"ValueError: 2.14 GiB KV cache is needed, larger than the available 1.83 GiB\n")
                        return type("Process", (), {"pid": 2**22 + 7})()  # no such process
                    names.append(name_started)
                    machines.commands.append((argv, (kwargs.get("env") or {}).get("CUDA_VISIBLE_DEVICES")))
                process = type("Process", (), {"pid": None})()
                if "vllm-in-turn" in argv:
                    process.stdin = handed = io.BytesIO()
                    handed.close = lambda: None  # read back below, as the helper would
                    helpers.append(handed)
                return process

            helpers: list[io.BytesIO] = []
            env = engine_control.read_applied(control.settings.engine_env_file) or {}
            vllm_launch.launch(
                disk, 8000, proxy=proxy, popen=popen, alive=lambda pid: False, env=env,
                agent="/var/run/gpm/gpm-agent.pyz", probe_card=lambda: None,
                probe_devices=lambda env: list(machines.devices),
            )
            # The rest of each card's models, started in turn (D155) by the helper the launcher
            # started — here at once, as if each answered the moment it was asked.
            for handed in helpers:
                vllm_launch.run_in_turn(disk, json.loads(handed.getvalue()), env=env, popen=popen,
                                        ready=lambda port: True, alive=lambda pid: False,
                                        sleep=lambda s: None, say=lambda line: None)
            # One port in front of whatever was started — the router's job when there are several.
            engine.start(names)
            machines.launches.append((name, on_disk, names, proxy))
            return 0, "started"

        monkeypatch.setattr(engine_control.EngineControl, "_restart", restart)

        self.raised: list[str] = []
        real_pass = pool.supervisor.pass_once

        async def watched():
            try:
                await real_pass()
            except Exception as exc:  # noqa: BLE001 - the point is to see it, not to hide it
                self.raised.append(repr(exc))
                raise

        monkeypatch.setattr(pool.supervisor, "pass_once", watched)

    def until_ready(self, count: int, within_s: float = 40.0):
        deadline = time.monotonic() + within_s
        while time.monotonic() < deadline:
            self.pool.reprobe()
            live = [h for h in self.fleet.hosts.values() if not h.released]
            if len(live) >= count and all(h.state == "ready" for h in live):
                return live
            time.sleep(0.1)
        states = {h.host_id: (h.state, h.models) for h in self.fleet.hosts.values()}
        recent = [e["summary"] for e in self.pool.supervisor.events.recent(20)]
        raise AssertionError(f"not {count} ready within {within_s}s: {states}; recent: {recent}")

    def check_no_failures(self):
        kinds = [e["kind"] for e in self.pool.supervisor.events.recent(limit=300)]
        assert not self.raised, f"a control-loop pass raised: {self.raised[:2]}"
        assert "prepare_failed" not in kinds, [
            e["summary"] for e in self.pool.supervisor.events.recent(50) if e["kind"] == "prepare_failed"
        ]
        return kinds


# --- a model to a host (D94) ---


def test_a_model_to_a_host_downloads_starts_and_serves(monkeypatch, tmp_path):
    hub = FakeHub(HUB)
    with pool_harness(
        [EngineSpec(id="laptop", resident={EMBED}, kind="local", workers=1)],
        host_overrides={"laptop": {"models": [EMBED]}},
        rentable=[EngineSpec(id="market-1", resident=set(), workers=2, engine="vllm")],
        model_set=[BIG, EMBED], catalog=CATALOG,
        rented=rented(models=[BIG]),
        pool_settings={"models_per_host": "declared"},
    ) as pool:
        hub_server = ServerHandle(hub.app, pool.loop)
        monkeypatch.setenv("HF_ENDPOINT", hub_server.base_url)
        try:
            machines = Machines(pool, tmp_path, monkeypatch)
            machines.fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)
            (host,) = machines.until_ready(1)
            kinds = machines.check_no_failures()

            # Bought for the one model; fetched from the hub while the engine was not running.
            assert host.models == (BIG,)
            assert f"list {BIG_REPO}" in hub.requests
            assert f"get {BIG_REPO}/README.md" not in hub.requests, "a readme is not weights"

            # Into the directory the engine's start reads, complete — and started once, after the
            # download had finished, on exactly that model, with the pool saying why.
            disk = machines.disks["agent-market-1"]
            assert (disk / "nvidia__Gemma-4-26B-A4B-NVFP4" / "model-00001-of-00002.safetensors").stat().st_size == 40_000
            assert machines.launches == [("agent-market-1", ["nvidia__Gemma-4-26B-A4B-NVFP4"], [BIG_REPO], False)]
            vllm = pool.rentable["market-1"].fake
            assert vllm.starts == [{BIG_REPO}]
            assert kinds.count("engine_restart") == 1

            # More passes do not start it again: asking every pass would only interrupt it.
            for _ in range(3):
                pool.reprobe()
            assert len(vllm.starts) == 1

            with pool.client() as client:
                # It serves, under the build that engine knows the pool's model by.
                answer = client.post("/v1/chat/completions", json={
                    "model": BIG, "messages": [{"role": "user", "content": "hello"}],
                })
                assert answer.status_code == 200, answer.text
                assert answer.headers["X-GPM-Host"] == host.host_id
                assert answer.json()["choices"][0]["message"]["content"] == "served by vllm"
                assert vllm.received[-1][1]["model"] == BIG_REPO

                # The laptop still serves what it holds, on the same pool, through the same API.
                embedded = client.post("/v1/embeddings", json={"model": EMBED, "input": ["x"]})
                assert embedded.status_code == 200, embedded.text
                assert embedded.headers["X-GPM-Host"] == "laptop"

                # Ollama's own API for the big model has nowhere to go: the laptop does not hold
                # it and the vLLM host does not serve that path (D93). Refused, not misrouted.
                native = client.post("/api/chat", json={
                    "model": BIG, "messages": [{"role": "user", "content": "hi"}], "stream": False,
                })
                assert native.status_code == 503, native.text
                assert all(path.startswith("/v1/") for path, _ in vllm.received)
        finally:
            hub_server.stop()


def test_the_restart_once_the_weights_land_keeps_the_pools_context(monkeypatch, tmp_path):
    """The restart that starts the engine on the downloaded weights carries the pool's
    `rented.context_length`, as the host's creation did. Found live: without it the agent wrote
    no length, vLLM started at the model's own 262,144 tokens, needed more cache than the 48 GB
    card had, and exited — on a machine with every weight safely downloaded."""
    hub = FakeHub(HUB)
    with pool_harness(
        [EngineSpec(id="laptop", resident={EMBED}, kind="local", workers=1)],
        host_overrides={"laptop": {"models": [EMBED]}},
        rentable=[EngineSpec(id="market-1", resident=set(), workers=2, engine="vllm")],
        model_set=[BIG, EMBED], catalog=CATALOG,
        rented=rented(models=[BIG], context_length=12288),
        pool_settings={"models_per_host": "declared"},
    ) as pool:
        hub_server = ServerHandle(hub.app, pool.loop)
        monkeypatch.setenv("HF_ENDPOINT", hub_server.base_url)
        try:
            machines = Machines(pool, tmp_path, monkeypatch)
            # What the pool asks of the agent's restart verb, read on its way to the real agent.
            asked: list = []
            to_agents = machines.fleet._agent_transport

            async def watching(scope, receive, send):
                if scope["type"] == "http" and scope["path"] == "/agent/v1/engine":
                    body = b""
                    while True:
                        message = await receive()
                        body += message.get("body", b"")
                        if not message.get("more_body"):
                            break
                    asked.append(json.loads(body))
                    sent = False

                    async def replay():
                        nonlocal sent
                        if sent:
                            return {"type": "http.disconnect"}
                        sent = True
                        return {"type": "http.request", "body": body, "more_body": False}

                    return await to_agents.app(scope, replay, send)
                return await to_agents.app(scope, receive, send)

            machines.fleet._agent_transport = httpx.ASGITransport(app=watching)
            machines.fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)
            machines.until_ready(1)
            machines.check_no_failures()

            assert asked == [{"settings": {"workers": 2, "models_held": 1, "context": 12288}}]
            written = engine_control.read_applied(str(tmp_path / "market-1" / "engine.env"))
            assert written["GPM_VLLM_MAX_MODEL_LEN"] == "12288"
            ((argv, _card),) = machines.commands
            assert argv[argv.index("--max-model-len") + 1] == "12288"
        finally:
            hub_server.stop()


def test_two_models_are_bought_a_host_each_and_each_host_is_ready_on_its_own(monkeypatch, tmp_path):
    """With a model to a host, no host holds the whole rented set. Judging each by it — as the
    readiness check did — would leave every one of them preparing for ever."""
    hub = FakeHub(HUB)
    with pool_harness(
        [EngineSpec(id="laptop", resident={EMBED}, kind="local", workers=1)],
        host_overrides={"laptop": {"models": [EMBED]}},
        rentable=[
            EngineSpec(id="market-1", resident=set(), workers=2, engine="vllm"),
            EngineSpec(id="market-2", resident=set(), workers=2, engine="vllm"),
        ],
        model_set=[BIG, EMBED], catalog=CATALOG,
        rented=rented(models=[BIG, EMBED]),
        pool_settings={"models_per_host": "declared"},
        extra_config={"limits": {"max_rented_hosts": 2}},
    ) as pool:
        hub_server = ServerHandle(hub.app, pool.loop)
        monkeypatch.setenv("HF_ENDPOINT", hub_server.base_url)
        try:
            machines = Machines(pool, tmp_path, monkeypatch)
            # Two machines on the market: the pool never bids again on one it already rents (D59).
            machines.fleet.provider.offers = [default_offer("o-1", "m-1"), default_offer("o-2", "m-2")]
            machines.fleet.open_lease(workers=4, max_hours=2, max_spend=4.00, allow_rent=True)
            hosts = machines.until_ready(2, within_s=60)
            machines.check_no_failures()

            assert sorted(h.models for h in hosts) == sorted([(BIG,), (EMBED,)]), "a different model each"
            served = sorted(tuple(sorted(e.fake.starts[-1])) for e in pool.rentable.values())
            assert served == sorted([(BIG_REPO,), (EMBED_REPO,)]), "each engine started on its own model"
            # And each fetched only its own: nothing downloaded twice, nothing downloaded for nothing.
            for name, disk in machines.disks.items():
                assert len(vllm_launch.complete_models(disk)) == 1, name
        finally:
            hub_server.stop()


def test_a_resize_whose_engine_reloads_past_the_agents_wait_serves_at_the_new_count(monkeypatch, tmp_path):
    """Found live (2026-12-12, a 31B model on vLLM): raising a host's workers relaunched its engine,
    the model took longer to load than the agent waits for it, and the pool recorded the resize as
    failed — the engine came back running seven at once and the pool routed one. The relaunch is
    taken as made: the host prepares while its engine loads, and serves at the new count once it
    holds its model again — relaunched once, not again on every pass."""
    hub = FakeHub(HUB)
    with pool_harness(
        [EngineSpec(id="laptop", resident={EMBED}, kind="local", workers=1)],
        host_overrides={"laptop": {"models": [EMBED]}},
        rentable=[EngineSpec(id="market-1", resident=set(), workers=2, engine="vllm")],
        model_set=[BIG, EMBED], catalog=CATALOG,
        rented=rented(models=[BIG]),
        pool_settings={"models_per_host": "declared"},
    ) as pool:
        hub_server = ServerHandle(hub.app, pool.loop)
        monkeypatch.setenv("HF_ENDPOINT", hub_server.base_url)
        try:
            machines = Machines(pool, tmp_path, monkeypatch)
            machines.restart_timeout_s = 1
            machines.fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)
            (host,) = machines.until_ready(1)
            assert host.workers == 2
            vllm = pool.rentable["market-1"].fake
            # From now on the model takes longer to load than the agent waits for it.
            vllm.load_delay_s = 3.0

            done, why = pool.loop.run(machines.fleet.resize(host, 6))

            assert done and "still loading" in why, why
            assert host.workers == 6 and host.launch_workers == 6 and host.state == "preparing"
            written = engine_control.read_applied(str(tmp_path / "market-1" / "engine.env"))
            assert written["GPM_VLLM_MAX_NUM_SEQS"] == "6", "the engine was relaunched for the new count"

            (host,) = machines.until_ready(1, within_s=30)
            kinds = machines.check_no_failures()
            assert host.workers == 6 and host.launch_workers == 6
            assert len(vllm.starts) == 2, "relaunched once by the resize, never again while it loaded"
            assert "host_resize_failed" not in kinds
            published = machines.fleet.published_ref(host)
            assert published["workers"] == 6 and published["launch_workers"] == 6

            with pool.client() as client:
                answer = client.post("/v1/chat/completions", json={
                    "model": BIG, "messages": [{"role": "user", "content": "hello"}],
                })
                assert answer.status_code == 200, answer.text
                assert answer.headers["X-GPM-Host"] == host.host_id
            routed = next(h for h in pool.state.hosts if h.host_id == host.host_id)
            assert len(routed.workers) == 6, "the router gives it six at once"
        finally:
            hub_server.stop()


# --- a machine with two cards (D107) ---


def test_a_two_card_machine_runs_twice_the_work_with_a_copy_on_each_card(monkeypatch, tmp_path):
    """Found live: a 2x H100 host was given the one-card default of six workers, and every model
    ran on card 0 while card 1 sat empty. Rented with two cards, it is given twice the workers,
    runs a copy of its model on each card, and each copy is given half."""
    hub = FakeHub(HUB)
    with pool_harness(
        [EngineSpec(id="laptop", resident={EMBED}, kind="local", workers=1)],
        host_overrides={"laptop": {"models": [EMBED]}},
        rentable=[EngineSpec(id="market-1", resident=set(), workers=2, engine="vllm")],
        model_set=[BIG, EMBED], catalog=CATALOG,
        rented=rented(models=[BIG], workers=3),
        pool_settings={"models_per_host": "declared"},
    ) as pool:
        hub_server = ServerHandle(hub.app, pool.loop)
        monkeypatch.setenv("HF_ENDPOINT", hub_server.base_url)
        try:
            machines = Machines(pool, tmp_path, monkeypatch)
            machines.devices = ["0", "1"]
            machines.fleet.provider.offers = [default_offer(hardware="2x FakeGPU 48GB", gpus=2)]
            machines.fleet.open_lease(workers=6, max_hours=2, max_spend=2.00, allow_rent=True)
            (host,) = machines.until_ready(1)
            machines.check_no_failures()

            assert host.workers == 6, "three per card, two cards"
            assert [card for _, card in machines.commands] == ["0", "1"], "a copy pinned to each card"
            for argv, _ in machines.commands:
                assert argv[argv.index("--served-model-name") + 1] == BIG_REPO
                assert argv[argv.index("--max-num-seqs") + 1] == "3", "each copy runs its half"
            ((_, _, _, proxy),) = machines.launches
            assert proxy is False, "the pool placed one model; the router came with the copies"
            disk = machines.disks["agent-market-1"]
            upstreams = (vllm_launch.state_dir_for(disk) / vllm_launch.UPSTREAMS_FILE).read_text()
            assert "8001" in upstreams and "8002" in upstreams

            with pool.client() as client:
                answer = client.post("/v1/chat/completions", json={
                    "model": BIG, "messages": [{"role": "user", "content": "hello"}],
                })
                assert answer.status_code == 200, answer.text
                assert answer.headers["X-GPM-Host"] == host.host_id
        finally:
            hub_server.stop()


# --- a model split across a group of cards (D114) ---


def test_a_model_split_across_pairs_of_cards_is_searched_started_and_served(monkeypatch, tmp_path):
    """A profile split across two cards: the pool searches for whole pairs, the host keeps the
    split, the agent writes it for the launcher, and the machine runs one copy per pair."""
    hub = FakeHub(HUB)
    with pool_harness(
        [EngineSpec(id="laptop", resident={EMBED}, kind="local", workers=1)],
        host_overrides={"laptop": {"models": [EMBED]}},
        rentable=[EngineSpec(id="market-1", resident=set(), workers=2, engine="vllm")],
        model_set=[BIG, EMBED], catalog=CATALOG,
        rented=rented(model_profiles={"big": {BIG: BIG_REPO}}, rent_profiles=["big"],
                      split_across_cards={"big": 2}, workers=3),
        pool_settings={"models_per_host": "declared"},
    ) as pool:
        hub_server = ServerHandle(hub.app, pool.loop)
        monkeypatch.setenv("HF_ENDPOINT", hub_server.base_url)
        try:
            machines = Machines(pool, tmp_path, monkeypatch)
            machines.devices = ["0", "1", "2", "3"]
            # A one-card machine at a lower price is never asked about; a four-card one is rented.
            machines.fleet.provider.offers = [
                default_offer("o-1", "m-1", min_bid_hourly=0.05),
                default_offer("o-4", "m-4", hardware="4x FakeGPU 48GB", gpus=4),
            ]
            machines.fleet.open_lease(workers=12, max_hours=2, max_spend=2.00, allow_rent=True)
            (host,) = machines.until_ready(1)
            machines.check_no_failures()

            assert host.offer.machine_id == "m-4" and host.cards_per_copy == 2
            env_file = tmp_path / "market-1" / "engine.env"
            assert "GPM_VLLM_CARDS_PER_COPY=2" in env_file.read_text()
            assert [card for _, card in machines.commands] == ["0,1", "2,3"], "a copy on each pair"
            for argv, _ in machines.commands:
                assert argv[argv.index("--tensor-parallel-size") + 1] == "2"
                assert argv[argv.index("--served-model-name") + 1] == BIG_REPO

            with pool.client() as client:
                answer = client.post("/v1/chat/completions", json={
                    "model": BIG, "messages": [{"role": "user", "content": "hello"}],
                })
                assert answer.status_code == 200, answer.text
                assert answer.headers["X-GPM-Host"] == host.host_id
        finally:
            hub_server.stop()


# --- every model on one host, behind the router (D96) ---


ADMIN_KEY = "gpmx_sequence_admin"
MODEL_STATES = {"not here yet", "downloading", "on disk", "loading", "loaded", "failed"}


def watched_until_ready(machines, http, within_s: float = 40.0):
    """`until_ready`, reading the host's detail through the control API at every step — what
    an operator watching the console sees while the host is prepared (D105)."""
    seen: list[dict] = []
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        machines.pool.reprobe()
        live = [h for h in machines.fleet.hosts.values() if not h.released]
        for h in live:
            answer = http.get(f"/pool/hosts/{h.host_id}")
            if answer.status_code == 200:
                seen.append(answer.json())
        if live and all(h.state == "ready" for h in live):
            return live, seen
        time.sleep(0.1)
    raise AssertionError(f"not ready within {within_s}s: {[(s['state'], s['stage_detail']) for s in seen[-5:]]}")


def test_every_model_on_one_host_starts_an_engine_each_behind_the_router(monkeypatch, tmp_path):
    from gpm_server.supervisor.control import create_control_app

    hub = FakeHub(HUB)
    with pool_harness(
        [EngineSpec(id="laptop", resident={"gemma4:26b", EMBED}, kind="local", workers=1)],
        rentable=[EngineSpec(id="market-1", resident=set(), workers=2, engine="vllm")],
        model_set=[BIG, EMBED], catalog=CATALOG,
        rented=rented(engine_proxy=True),
        extra_config={"auth": {"app_keys": ["test-app-key"], "admin_keys": [ADMIN_KEY]}},
    ) as pool:
        hub_server = ServerHandle(hub.app, pool.loop)
        control = ServerHandle(create_control_app(pool.supervisor, pool.supervisor.config), pool.loop)
        monkeypatch.setenv("HF_ENDPOINT", hub_server.base_url)
        try:
            machines = Machines(pool, tmp_path, monkeypatch)
            machines.fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)
            with httpx.Client(base_url=control.base_url, headers={"Authorization": f"Bearer {ADMIN_KEY}"}, timeout=10) as http:
                (host,), seen = watched_until_ready(machines, http)
                final = http.get(f"/pool/hosts/{host.host_id}").json()
            machines.check_no_failures()

            # What the operator saw on the way (D105): every model with a state at every step,
            # never a word outside the known ones; the engine's silence while the agent was
            # fetching reported as the plan, never as a fault; and the preparation visible as
            # something other than "loaded" before it was.
            assert seen, "the detail was never readable while the host was prepared"
            for snapshot in seen:
                assert [m["tag"] for m in snapshot["models"]] == sorted(snapshot["required_tags"])
                assert {m["state"] for m in snapshot["models"]} <= MODEL_STATES
                if snapshot["agent"]["installed"] and not snapshot["engine"]["answers"]:
                    assert snapshot["engine"].get("expected") is True, snapshot["engine"]
                    assert snapshot["stage_detail"].startswith(("fetching models", "every model is on disk")), snapshot["stage_detail"]
            assert any({m["state"] for m in s["models"]} != {"loaded"} for s in seen), "never seen preparing"
            assert {m["state"] for m in final["models"]} == {"loaded"}
            assert final["stage_detail"] == "ready — serving requests"

            # Both fetched, then one start — after both had landed — with the router, one engine
            # per model, memory split between them.
            ((name, on_disk, started, proxy),) = machines.launches
            assert proxy is True
            assert on_disk == sorted(["nvidia__Gemma-4-26B-A4B-NVFP4", "nomic-ai__nomic-embed-text-v1.5"])
            assert sorted(started) == sorted([BIG_REPO, EMBED_REPO])
            assert (vllm_launch.state_dir_for(machines.disks[name]) / vllm_launch.UPSTREAMS_FILE).exists(), "the router's map"

            with pool.client() as client:
                for model in (BIG, EMBED):
                    path = "/v1/embeddings" if model == EMBED else "/v1/chat/completions"
                    body = {"model": model, "input": ["x"]} if model == EMBED else {
                        "model": model, "messages": [{"role": "user", "content": "hi"}]}
                    # The rented machine's class: its platform is the one its offer said its cards
                    # run (D303) — `unknown-vllm` while a rented machine's platform was whatever
                    # `rented.capabilities` typed, here nothing.
                    answer = client.post(path, json=body, headers={"X-GPM-Runtime-Class": "cuda-vllm"})
                    assert answer.status_code == 200, (model, answer.text)
                    assert answer.headers["X-GPM-Host"] == host.host_id
        finally:
            control.stop()
            hub_server.stop()


# --- model profiles (D111) ---

BIG_FP8 = "org/Gemma-4-26B-FP8"


def test_a_host_bought_as_a_profile_fetches_and_serves_the_build_it_names(monkeypatch, tmp_path):
    """The profile names the catalog's *second* vLLM build of the model. Resolved by catalog
    order, the machine would fetch the first and the router would ask for it; bought as the
    profile, both follow the profile."""
    hub = FakeHub(HUB | {BIG_FP8: {
        "config.json": b'{"architectures": ["Gemma4ForCausalLM"]}',
        "model.safetensors": b"f" * 20_000,
    }})
    catalog = CATALOG | {BIG: {"variants": CATALOG[BIG]["variants"] + [{"tag": BIG_FP8, "engine": "vllm"}]}}
    with pool_harness(
        [EngineSpec(id="laptop", resident={EMBED}, kind="local", workers=1)],
        host_overrides={"laptop": {"models": [EMBED]}},
        rentable=[EngineSpec(id="market-1", resident=set(), workers=2, engine="vllm")],
        model_set=[BIG, EMBED], catalog=catalog,
        rented=rented(model_profiles={"chat-fp8": {BIG: BIG_FP8}}, rent_profiles=["chat-fp8"]),
        pool_settings={"models_per_host": "declared"},
    ) as pool:
        hub_server = ServerHandle(hub.app, pool.loop)
        monkeypatch.setenv("HF_ENDPOINT", hub_server.base_url)
        try:
            machines = Machines(pool, tmp_path, monkeypatch)
            machines.fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)
            (host,) = machines.until_ready(1)
            machines.check_no_failures()

            assert (host.profile, host.models, host.builds) == ("chat-fp8", (BIG,), {BIG: BIG_FP8})
            assert f"list {BIG_FP8}" in hub.requests
            assert f"list {BIG_REPO}" not in hub.requests, "the catalog's first build was not fetched"
            ((_, on_disk, started, proxy),) = machines.launches
            assert (on_disk, started, proxy) == (["org__Gemma-4-26B-FP8"], [BIG_FP8], False)

            with pool.client() as client:
                answer = client.post("/v1/chat/completions", json={
                    "model": BIG, "messages": [{"role": "user", "content": "hello"}],
                })
                assert answer.status_code == 200, answer.text
                assert answer.headers["X-GPM-Host"] == host.host_id
                assert pool.rentable["market-1"].fake.received[-1][1]["model"] == BIG_FP8
        finally:
            hub_server.stop()


def test_a_profile_of_two_models_runs_the_router_without_a_pool_wide_switch(monkeypatch, tmp_path):
    hub = FakeHub(HUB)
    with pool_harness(
        [EngineSpec(id="laptop", resident={EMBED}, kind="local", workers=1)],
        host_overrides={"laptop": {"models": [EMBED]}},
        rentable=[EngineSpec(id="market-1", resident=set(), workers=2, engine="vllm")],
        model_set=[BIG, EMBED], catalog=CATALOG,
        rented=rented(model_profiles={"both": {BIG: BIG_REPO, EMBED: EMBED_REPO}}, rent_profiles=["both"]),
        pool_settings={"models_per_host": "declared"},
    ) as pool:
        hub_server = ServerHandle(hub.app, pool.loop)
        monkeypatch.setenv("HF_ENDPOINT", hub_server.base_url)
        try:
            machines = Machines(pool, tmp_path, monkeypatch)
            machines.fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)
            (host,) = machines.until_ready(1)
            machines.check_no_failures()
            ((_, _, started, proxy),) = machines.launches
            assert proxy is True and sorted(started) == sorted([BIG_REPO, EMBED_REPO])
            assert host.models == (BIG, EMBED)
            with pool.client() as client:
                answer = client.post("/v1/chat/completions", json={
                    "model": BIG, "messages": [{"role": "user", "content": "hi"}],
                })
                assert answer.status_code == 200, answer.text
                assert answer.headers["X-GPM-Host"] == host.host_id
        finally:
            hub_server.stop()


# --- switching engine on a running supervisor (D98) ---


def switched_to(pool, engine: str, **rented_changes):
    """What the console's engine editor does to a running pool: a new configuration, applied."""
    config = pool.supervisor.config
    new = config.model_copy(update={
        "rented": config.rented.model_copy(update={"engine": engine, **rented_changes}),
    })
    pool.supervisor.apply_config(new)
    return new


def test_a_pool_switched_to_vllm_while_running_rents_a_vllm_host(monkeypatch, tmp_path):
    """Found on the owner's first vLLM rental: the supervisor had started on Ollama and was
    switched from the console. The configuration changed and the fleet's engine — fixed when the
    supervisor started — did not, so the machine was rented with vLLM's image and Ollama's
    start, and prepared as an Ollama host: waiting for an engine to answer, which a vLLM host
    cannot do until its agent has fetched its weights. It could never have become ready."""
    hub = FakeHub(HUB)
    with pool_harness(
        [EngineSpec(id="laptop", resident={EMBED}, kind="local", workers=1)],
        host_overrides={"laptop": {"models": [EMBED]}},
        rentable=[EngineSpec(id="market-1", resident=set(), workers=2, engine="vllm")],
        model_set=[BIG, EMBED], catalog=CATALOG,
        rented=rented(engine="ollama", image="vastai/ollama:0.34.2", models=[BIG]),
        pool_settings={"models_per_host": "declared"},
    ) as pool:
        hub_server = ServerHandle(hub.app, pool.loop)
        monkeypatch.setenv("HF_ENDPOINT", hub_server.base_url)
        try:
            machines = Machines(pool, tmp_path, monkeypatch)
            assert machines.fleet.engine.name == "ollama"
            switched_to(pool, "vllm", image="vastai/vllm:v0.29.0-cuda-12.9")

            # What the next machine is rented with follows the switch.
            assert machines.fleet.engine.name == "vllm"
            assert machines.fleet.engine_port == 8000
            assert "vllm-start" in (machines.fleet.engine_start_command() or "")

            machines.fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)
            (host,) = machines.until_ready(1)
            machines.check_no_failures()
            assert (host.engine, host.engine_port) == ("vllm", 8000)
            assert pool.supervisor.engine_for(host).name == "vllm"
            assert pool.rentable["market-1"].fake.starts == [{BIG_REPO}]
        finally:
            hub_server.stop()


def test_a_host_rented_before_the_switch_keeps_being_what_it_is():
    """A machine started for Ollama does not become a vLLM machine because the pool will rent
    vLLM next: it is still probed, dialled and prepared as Ollama."""
    with pool_harness(
        [],
        rentable=[EngineSpec(id="market-1", resident={BIG}, workers=2)],
        model_set=[BIG],
        rented=rented(engine="ollama", image="vastai/ollama:0.34.2", engine_proxy=False),
    ) as pool:
        fleet = pool.supervisor.fleet
        fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            pool.reprobe()
            live = [h for h in fleet.hosts.values() if not h.released]
            if live and live[0].state == "ready":
                break
            time.sleep(0.1)
        (host,) = [h for h in fleet.hosts.values() if not h.released]
        assert host.state == "ready" and (host.engine, host.engine_port) == ("ollama", 11434)

        switched_to(pool, "vllm", image="vastai/vllm:v0.29.0-cuda-12.9")
        assert fleet.engine.name == "vllm", "the next one is vLLM"
        assert pool.supervisor.engine_for(host).name == "ollama", "this one is still Ollama"
        assert fleet.port_of(host) == 11434

        for _ in range(3):
            pool.reprobe()
        assert host.state == "ready", "and it still serves"
        assert fleet.published_ref(host)["engine"] == "ollama", "and a successor would know it"


# --- a vLLM process that dies is a failure, not a host still preparing (D104) ---


def test_a_process_that_dies_at_start_gives_the_host_up_with_the_reason(monkeypatch, tmp_path):
    """Found live: two of three processes died at start, the third served, and the host sat
    "preparing" — billing — until its hold ran out, because nothing looked at the processes."""
    hub = FakeHub(HUB)
    with pool_harness(
        [EngineSpec(id="laptop", resident={"gemma4:26b", EMBED}, kind="local", workers=1)],
        rentable=[EngineSpec(id="market-1", resident=set(), workers=2, engine="vllm")],
        model_set=[BIG, EMBED], catalog=CATALOG,
        rented=rented(engine_proxy=True),
    ) as pool:
        hub_server = ServerHandle(hub.app, pool.loop)
        monkeypatch.setenv("HF_ENDPOINT", hub_server.base_url)
        try:
            machines = Machines(pool, tmp_path, monkeypatch)
            machines.crashes = {BIG_REPO}
            machines.fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)

            # Given up, saying why — with the reason from the process's own log, not a summary.
            deadline = time.monotonic() + 40
            failed: list[str] = []
            while time.monotonic() < deadline and not failed:
                pool.reprobe()
                failed = [e["summary"] for e in pool.supervisor.events.recent(100) if "exited before serving it" in e["summary"]]
                time.sleep(0.1)
            assert failed, [e["summary"][:120] for e in pool.supervisor.events.recent(12)]
            assert "2.14 GiB KV cache is needed" in failed[0]
            assert "(APIServer" not in failed[0]
            assert machines.launches, "the engine was started, and only then found to have died"
            kinds = {e["kind"] for e in pool.supervisor.events.recent(100)}
            assert "prepare_failed" in kinds
            released = [e["summary"] for e in pool.supervisor.events.recent(100) if e["kind"] == "released"]
            assert released and "exited before serving it" in released[0], "given up, with the reason on the record"
            assert not machines.raised
        finally:
            hub_server.stop()


@pytest.mark.parametrize("length", [255, 1_048_577])
def test_a_context_length_no_agent_would_take_is_refused_when_the_file_loads(length):
    """Every restart carries `rented.context_length` (an agent takes 256 to 1,048,576 tokens), so a
    length outside that is refused when the file loads rather than dropped from restarts."""
    from gpm_server.config import RentedConfig
    from pydantic import ValidationError

    providers = {"fake": {"type": "fake"}}
    with pytest.raises(ValidationError, match="context_length"):
        RentedConfig(providers=providers, context_length=length)
    assert RentedConfig(providers=providers, context_length=256).context_length == 256
