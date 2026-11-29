"""A container build's weights from the model hub (D208), as the pool sees them: declared on the
build, sent to the agent as data, and on a rented machine that is the image — the agent installed
before the server can answer, given the hub's read-only token, and the server started only once the
agent has marked the weights complete.

The real supervisor, fake provider and router; the machine's agent is a stand-in."""

import json
import subprocess
import time

import httpx
import pytest
from fakes.harness import EngineSpec, pool_harness
from gpm_agent import container_engine, modelhub
from gpm_server.config import PoolConfig
from gpm_server.engines import trained
from gpm_server.supervisor import hostagent
from test_rented_container_host import BUILD, RENTED
from test_trained_models import CHAT, DETECTOR, IMAGE

AGENT_KEY = "gpmg_" + "e" * 64
TOKEN = "hf_not_a_real_read_token"
WEIGHTS = {"hub": "owner/text-to-image", "include": ["model_index.json", "transformer/*"]}
WITH_WEIGHTS = {**BUILD, "weights": WEIGHTS}


def config(build=WITH_WEIGHTS, **rented):
    return PoolConfig.model_validate({
        "pool": {"name": "t", "model_set": [DETECTOR], "models_per_host": "declared"},
        "auth": {"app_keys": ["gpma_t"]},
        "containers": {"enabled": True},
        "catalog": {DETECTOR: {"variants": [build]}},
        "hosts": [],
        "rented": {**RENTED, **rented},
    })


# --- what the file says ---


def test_a_container_builds_weights_are_a_repository_and_patterns_sent_to_its_agent_as_data():
    cfg = config()
    assert cfg.rented_container_build().weights.hub == "owner/text-to-image"
    assert cfg.trained_build_specs([IMAGE])[IMAGE]["weights"] == WEIGHTS
    assert "weights" not in config(BUILD).trained_build_specs([IMAGE])[IMAGE], "a build carrying its own says nothing"


@pytest.mark.parametrize(("weights", "said"), [
    ({"hub": "../etc"}, "not a hub repository id"),
    ({"hub": "owner/repo", "include": []}, "at least 1"),
    ({"hub": "owner/repo", "include": ["a\nb"]}, "one line of text"),
    ({"hub": "owner/repo", "files": ["x"]}, "Extra inputs"),
])
def test_weights_that_are_not_a_repository_and_patterns_are_refused_in_words(weights, said):
    with pytest.raises(ValueError, match=said):
        config({**BUILD, "weights": weights})


def test_only_a_container_build_names_weights():
    for build in ({"tag": "owner/model", "engine": "vllm", "weights": WEIGHTS},
                  {"tag": "chatter:7b", "weights": WEIGHTS}):
        with pytest.raises(ValueError, match="trained model's build"):
            PoolConfig.model_validate({"pool": {"name": "t", "model_set": ["m"]}, "auth": {"app_keys": ["gpma_t"]},
                                       "catalog": {"m": {"variants": [build]}}, "hosts": []})


def test_one_build_named_twice_declares_its_weights_alike():
    from test_trained_models import config as owned

    def host(name, model):
        return {"id": name, "kind": "local", "engine": "container", "models": [model],
                "transport": {"type": "http", "base_url": "http://127.0.0.1:8190"},
                "agent": {"url": "http://127.0.0.1:8096", "bearer_env": "AGENT_KEY"}}

    hosts = [host("box", DETECTOR), host("other", "again")]
    with pytest.raises(ValueError, match="declare it differently"):
        owned({DETECTOR: {"variants": [WITH_WEIGHTS]}, "again": {"variants": [BUILD]}}, hosts,
              containers={"enabled": True})
    owned({DETECTOR: {"variants": [WITH_WEIGHTS]}, "again": {"variants": [dict(WITH_WEIGHTS)]}}, hosts,
          containers={"enabled": True})  # alike: fine


# --- the pool and the agent agree ---


@pytest.mark.parametrize("include", [None, ["b/*", "a.json"], ["a.json", "b/*"]])
def test_the_pool_and_the_agent_name_a_builds_weights_directory_alike(include):
    assert trained.weights_directory("owner/repo", include) == \
        container_engine.weights_directory("owner/repo", include)
    assert trained.WEIGHTS_MOUNT == container_engine.WEIGHTS_MOUNT
    assert trained.WEIGHTS_ENV == container_engine.WEIGHTS_ENV
    assert trained.COMPLETE_MARKER == modelhub.COMPLETE_MARKER


def test_weights_declared_differently_land_in_a_different_directory():
    one = trained.weights_directory("owner/repo", ["a/*"])
    assert one != trained.weights_directory("owner/repo", ["b/*"])
    assert one != trained.weights_directory("owner/other", ["a/*"])
    assert one.startswith("weights-") and len(one) == len("weights-") + 24
    assert one == trained.weights_directory("owner/repo", ["a/*"]), "a new image declaring the same weights reuses them"


# --- the start-up script waits for them ---


def test_the_server_starts_only_once_its_weights_are_marked_complete_and_is_told_where(tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    out = tmp_path / "said"
    start = ["sh", "-c", f'echo "$GPM_WEIGHTS $HF_HUB_OFFLINE $HF_TOKEN" > {out}']
    process = subprocess.Popen(trained.waiting_for_weights(start, str(weights), poll_s=0.1),
                               env={"PATH": "/usr/bin:/bin", "HF_TOKEN": ""})
    try:
        time.sleep(0.5)
        assert not out.exists(), "not started while its weights are still coming"
        (weights / trained.COMPLETE_MARKER).write_text("10\n")
        process.wait(timeout=5)
    finally:
        process.kill()
    assert out.read_text().split() == [str(weights), "1"], "told where, told to stay offline, given no token"


def test_a_rented_hosts_start_line_waits_for_its_weights_under_the_agents_models_path():
    from gpm_server.supervisor.renting import Fleet

    cfg = config()
    fleet = Fleet.__new__(Fleet)
    fleet.config, fleet.rented = cfg, cfg.rented
    directory = fleet.rented_weights_dir()
    assert directory == f"{hostagent.MODELS_DIR}/{trained.weights_directory(WEIGHTS['hub'], WEIGHTS['include'])}"
    line = fleet.engine_start_command()
    assert line.startswith("nohup sh -c ") and directory in line and trained.COMPLETE_MARKER in line
    assert line.endswith("python -m detector --port 8080 >/var/log/gpm-container.log 2>&1 &")
    subprocess.run(["sh", "-n", "-c", line], check=True)
    plain = config(BUILD)
    fleet.config, fleet.rented = plain, plain.rented
    assert fleet.rented_weights_dir() is None
    assert fleet.engine_start_command() == "nohup python -m detector --port 8080 >/var/log/gpm-container.log 2>&1 &"


def test_the_agent_on_a_machine_that_is_the_image_is_set_up_to_fetch_beside_it_and_run_nothing():
    import asyncio
    from pathlib import Path

    ran: list[str] = []

    async def run(command):
        ran.append(command)
        if command.startswith("command -v"):
            return 0, "/usr/bin/python3"
        if " init " in command:
            return 0, "agent key: gpmg_" + "d" * 64
        return 0, "started"

    async def push(data, path):
        return 0, ""

    asyncio.run(hostagent.install(run=run, push=push, archive=Path(__file__), engine_port=8080, engine="container",
                                  models_path=hostagent.MODELS_DIR, in_place=True))
    init = next(c for c in ran if " init " in c)
    assert "--engine container" in init and "--in-place" in init and f"--models-path {hostagent.MODELS_DIR}" in init
    assert "--install-engines" not in init and "--restart-command" not in init


# --- a rented machine, end to end ---


class InPlaceAgent:
    """The rented machine's agent, as the pool hears it: told the build and its weights, it fetches
    them; the start-up script then starts the server, which answers."""

    def __init__(self, server):
        self.server = server
        self.asked: list[tuple[str, dict]] = []
        self.loaded: list[str] = []
        self.transport = httpx.MockTransport(self.answer)

    def answer(self, request):
        body = json.loads(request.content) if request.content else None
        self.asked.append((request.url.path, body))
        if request.url.path.endswith("/facts"):
            return httpx.Response(200, json={"agent": {"version": "t", "protocol": "1"}, "os": "Linux", "arch": "x86_64",
                                             "capabilities": [], "engine": {"name": "container", "in_place": True,
                                                                            "answers": bool(self.loaded),
                                                                            "models_loaded": self.loaded}})
        if request.url.path.endswith("/models"):
            assert body["specs"][IMAGE]["weights"] == WEIGHTS
            # The weights land, the start-up script sees the marker, and the image's server comes up.
            self.server.start(body["tags"])
            self.loaded = list(body["tags"])
            return httpx.Response(200, json={"engine_answers": True, "models": [
                {"tag": t, "on_disk": True, "loaded": True, "size_bytes": 2000} for t in body["tags"]], "surplus": []})
        return httpx.Response(404)


def test_a_rented_machine_gets_its_agent_first_fetches_its_weights_and_serves(monkeypatch):
    with pool_harness(
        [EngineSpec(id="mac", resident={"chatter:7b"})],
        host_overrides={"mac": {"models": [CHAT]}},
        rentable=[EngineSpec(id="market-1", resident=set(), engine="container")],
        model_set=[DETECTOR, CHAT],
        catalog={DETECTOR: {"variants": [WITH_WEIGHTS]}, CHAT: {"variants": [{"tag": "chatter:7b"}]}},
        rented=RENTED,
        pool_settings={"models_per_host": "declared"},
        extra_config={"containers": {"enabled": True}},
    ) as rig:
        fleet = rig.supervisor.fleet
        server = rig.rentable["market-1"].fake
        agent = InPlaceAgent(server)
        fleet._agent_transport = agent.transport
        fleet.agent_hold_retry_s = 0.01
        fleet.hub_read_token = lambda: TOKEN
        given: list[dict] = []

        async def install(**kwargs):
            assert not server.received and not agent.loaded, "installed before its server could answer"
            given.append(kwargs)
            return AGENT_KEY

        async def forward(*_):
            return "http://agent-market-1"

        monkeypatch.setattr(hostagent, "install", install)
        monkeypatch.setattr(fleet, "_open_agent_tunnel", forward)
        fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)

        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            rig.reprobe()
            live = [h for h in fleet.hosts.values() if not h.released]
            if live and all(h.state == "ready" for h in live):
                break
            time.sleep(0.1)
        else:
            raise AssertionError(f"not ready: {[(h.host_id, h.state, h.agent_detail) for h in fleet.hosts.values()]}; "
                                 f"{[e['summary'] for e in rig.supervisor.events.recent(15)]}")

        (host,) = [h for h in fleet.hosts.values() if not h.released]
        (kwargs,) = given
        assert kwargs["in_place"] is True and kwargs["engine"] == "container"
        assert kwargs["models_path"] == hostagent.MODELS_DIR and kwargs["installs_engine"] is False
        assert kwargs["hub_token"] == TOKEN, "the weights are on the hub; its agent fetches them with the read token"
        provider = fleet.provider_for(host.offer)
        (instance,) = list(provider.instances.values())
        assert fleet.rented_weights_dir() in instance.spec.onstart
        assert TOKEN not in (instance.spec.onstart or "") + json.dumps(instance.spec.env)
        summaries = [e["summary"] for e in rig.supervisor.events.recent(60)]
        assert all(TOKEN not in s for s in summaries)
        with rig.client() as client:
            answer = client.post("/v1/predict", json={"model": DETECTOR, "inputs": {"frame": "aGk="}})
        assert answer.status_code == 200, answer.text
        assert answer.headers["X-GPM-Host"] == host.host_id

        monkeypatch.setattr(fleet, "rented_weights_dir", lambda *_: None)
        assert fleet.hub_token_for(host) is None, "a container build carrying its own weights is given no token"


def test_a_rented_weights_build_needs_the_pools_agent_on_rented_hosts():
    with pytest.raises(ValueError, match="agent_on_rented_hosts"):
        config(agent_on_rented_hosts=False)


def test_a_weights_host_whose_agent_cannot_be_installed_is_given_up_saying_so_not_as_never_started(monkeypatch):
    with pool_harness(
        [EngineSpec(id="mac", resident={"chatter:7b"})],
        host_overrides={"mac": {"models": [CHAT]}},
        rentable=[EngineSpec(id="market-1", resident=set(), engine="container")],
        model_set=[DETECTOR, CHAT],
        catalog={DETECTOR: {"variants": [WITH_WEIGHTS]}, CHAT: {"variants": [{"tag": "chatter:7b"}]}},
        rented={**RENTED, "agent_attempts": 1},
        pool_settings={"models_per_host": "declared"},
        extra_config={"containers": {"enabled": True}},
    ) as rig:
        fleet = rig.supervisor.fleet

        async def no_python(host):
            host.agent_attempts += 1
            host.agent_detail = "this host has no python3, so it runs without an agent"

        monkeypatch.setattr(fleet, "install_agent", no_python)
        rig.supervisor.AGENT_SPACING_S = 0.0
        fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)
        deadline = time.monotonic() + 30
        released = []
        while time.monotonic() < deadline and not released:
            rig.reprobe()
            released = [e for e in rig.supervisor.events.recent(60) if e["kind"] == "released"]
            time.sleep(0.1)
        assert released, [e["summary"] for e in rig.supervisor.events.recent(20)]
        assert "no agent could be installed (this host has no python3" in released[0]["summary"]
        kinds = {e["kind"] for e in rig.supervisor.events.recent(60)}
        assert "host_stuck_starting" not in kinds, "not blamed on the machine"
