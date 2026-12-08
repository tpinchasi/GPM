"""Pinning per model (D272), the agent's unload verb (D274), and room made across the engines of one
machine after a `does_not_fit` refusal (D273).

Everything runs against fake engines and agents in-process: no GPU, no cloud.
"""

from __future__ import annotations

import dataclasses
import re
import time
import types
from typing import Any, Optional

import httpx
import pytest
from fakes.fake_ollama import FakeOllama
from fakes.harness import EngineSpec, pool_harness
from gpm_agent import facts as agent_facts
from gpm_agent.app import create_app
from gpm_agent.settings import Settings, fingerprint
from gpm_server import refusal_figures
from gpm_server.config import ConfigError, PoolConfig, load_config
from gpm_server.configplan import plan_changes
from gpm_server.db import Database
from gpm_server.models import Host
from gpm_server.supervisor import agents
from gpm_server.supervisor.agents import AgentView
from gpm_server.supervisor.make_room import RoomMaker

AGENT_KEY = "gpmg_" + "a" * 64
GB = 10**9
NOW = 1_800_000_000.0


# --- the configuration: a model's own residency (D272) ---


def pool_yaml(tmp_path, models: str, *, residency: str = "", engine: str = "", per_host: str = "declared"):
    path = tmp_path / "pool.yaml"
    named = list(dict.fromkeys(re.findall(r"\b([abc])\b", models))) or ["a"]
    path.write_text(
        f"pool: {{name: p, model_set: [{', '.join(named)}], models_per_host: {per_host}}}\n"
        'auth: {app_keys: ["gpma_x"], admin_keys: ["gpmx_x"]}\n'
        "hosts:\n"
        "  - id: mac\n"
        "    kind: local\n"
        '    transport: {type: http, base_url: "http://127.0.0.1:11434"}\n'
        + (f"    residency: {residency}\n" if residency else "")
        + (f"    engine: {engine}\n" if engine else "")
        + (f"    models: {models}\n" if models else ""))
    return load_config(path)


def test_a_models_entry_may_say_its_own_residency_and_the_rest_follow_the_host(tmp_path):
    config = pool_yaml(tmp_path, "[a, {name: b, residency: on_demand}, {name: c}]")
    (host,) = config.hosts
    assert host.models == ["a", "b", "c"]
    assert host.model_residency == {"b": "on_demand"}
    assert [host.residency_of(n) for n in ("a", "b", "c")] == ["pinned", "on_demand", "pinned"]
    # Written back as the file said it: a rewrite of the list keeps each entry's residency.
    assert host.models_as_written(["a", "b"]) == ["a", {"name": "b", "residency": "on_demand"}]

    on_demand = pool_yaml(tmp_path, "[a, {name: b, residency: pinned}]", residency="on_demand").hosts[0]
    assert [on_demand.residency_of(n) for n in ("a", "b")] == ["on_demand", "pinned"]


def test_a_file_with_plain_names_loads_unchanged(tmp_path):
    (host,) = pool_yaml(tmp_path, "[a, b]", residency="on_demand").hosts
    assert host.models == ["a", "b"] and host.model_residency == {}
    assert host.residency_of("a") == "on_demand"
    (twice,) = pool_yaml(tmp_path, "[a, b, a]").hosts
    assert twice.models == ["a", "b", "a"], "a plain name twice loads, as it did before (found in review)"
    (everything,) = pool_yaml(tmp_path, "", per_host="all").hosts
    assert everything.models is None and everything.residency_of("a") == "pinned"


@pytest.mark.parametrize(("models", "said"), [
    ("[{name: b, residency: sometimes}]", "says residency .sometimes.; it is pinned or on_demand"),
    ("[{name: b, pinned: true}]", "pinned is not one of those"),
    ("[{residency: pinned}]", "a model's name"),
    ("[a, {name: a, residency: on_demand}]", "names a twice in `models`, and says its residency"),
])
def test_a_models_entry_that_is_not_a_name_or_a_name_and_a_residency_is_refused(tmp_path, models, said):
    with pytest.raises(ConfigError, match=said):
        pool_yaml(tmp_path, models)


def test_an_engine_that_cannot_load_on_first_use_takes_no_model_on_demand():
    with pytest.raises(ValueError, match="remove `residency: on_demand` from speech's entry"):
        PoolConfig.model_validate({
            "pool": {"name": "p", "model_set": ["speech"], "models_per_host": "declared"},
            "auth": {"app_keys": ["k"]},
            "catalog": {"speech": {"variants": [
                {"tag": "owner/whisper-ggml/model-q5_0.bin", "engine": "whisper-cpp", "serves": ["transcribe"]}]}},
            "hosts": [{"id": "mac-whisper", "kind": "local", "engine": "whisper-cpp", "workers": 1,
                       "transport": {"type": "http", "base_url": "http://127.0.0.1:8178"},
                       "agent": {"url": "http://127.0.0.1:8096", "bearer_env": "WHISPER_AGENT_KEY"},
                       "models": [{"name": "speech", "residency": "on_demand"}]}],
        })


def test_the_plan_says_when_one_models_residency_changes(tmp_path):
    before = pool_yaml(tmp_path, "[a, b]")
    after = pool_yaml(tmp_path, "[a, {name: b, residency: on_demand}]")
    changes = [c for c in plan_changes(before, after) if c.kind == "model_residency"]
    assert len(changes) == 1 and "'b' on demand" in changes[0].detail


def test_a_configuration_read_back_from_what_it_wrote_of_itself_keeps_each_residency(tmp_path):
    config = pool_yaml(tmp_path, "[a, {name: b, residency: on_demand}]")
    again = PoolConfig.model_validate(config.model_dump(mode="json"))
    assert again.hosts[0].model_residency == {"b": "on_demand"}


# --- routing and readiness by each build's own residency (D272) ---


def test_a_router_serves_a_pinned_build_while_loaded_and_an_on_demand_one_while_on_disk():
    host = Host(host_id="mac", kind="local", priority=0, capabilities=frozenset(), client=None, workers=[],
                variants={}, literal_variants={}, resident=frozenset({"a"}), available=frozenset({"a", "b", "c"}),
                residency="pinned", model_residency={"b": "on_demand"})
    assert host.servable == {"a", "b"}, "c is pinned and not loaded; b loads on its first request"
    host.residency, host.model_residency = "on_demand", {"c": "pinned"}
    assert host.servable == {"a", "b"}


def chat(pool, model):
    with pool.client() as http:
        return http.post("/api/chat", json={"model": model, "messages": [{"role": "user", "content": "hi"}],
                                            "stream": False})


def test_one_model_pinned_and_another_on_demand_on_one_host():
    with pool_harness(
        [EngineSpec(id="mac", resident={"a"}, available={"b"})], model_set=["a", "b"],
        pool_settings={"models_per_host": "declared"},
        host_overrides={"mac": {"models": ["a", {"name": "b", "residency": "on_demand"}]}},
    ) as pool:
        host = pool.supervisor.hosts["mac"]
        assert host.state.value == "ready", host.last_error
        response = chat(pool, "b")
        assert response.status_code == 200, response.text
        assert "b" in pool.engines["mac"].fake.resident, "the engine loaded it on its first request"

        pool.engines["mac"].fake.resident.discard("a")  # the pinned one evicted: it is out of routing
        pool.reprobe()
        # The host keeps serving b, on demand and on disk; a alone is out (D277).
        assert host.state.value == "ready" and host.last_error is None
        assert host.not_ready == {"a"}
        assert chat(pool, "a").status_code == 503
        assert chat(pool, "b").status_code == 200

        pool.engines["mac"].fake.resident.discard("b")
        pool.engines["mac"].fake.available.discard("b")  # and b gone from disk: nothing left to serve
        pool.reprobe()
        assert host.state.value == "preparing" and "not on disk or not resident" in host.last_error


# --- the agent: each build held as its own residency says, and the unload verb (D274) ---


class Machine:
    """An agent app over a fake engine, called the way the pool calls it."""

    def __init__(self, fake: Optional[Any] = None, *, probes: Optional[Any] = None, **settings):
        self.engine = fake or FakeOllama(resident=set(), available=set())
        self.app = create_app(Settings(key_hash=fingerprint(AGENT_KEY), **settings),
                              probes=probes or linux_probes(), engine_transport=httpx.ASGITransport(app=self.engine.app))
        self.transport = httpx.ASGITransport(app=self.app)

    async def call(self, method, path, body):
        async with httpx.AsyncClient(transport=self.transport, base_url="http://agent") as http:
            return await http.request(method, f"/agent/v1{path}", json=body,
                                      headers={"Authorization": f"Bearer {AGENT_KEY}"})

    async def hold(self, tags, residency="pinned", residency_of=None):
        body = {"tags": tags, "residency": residency, **({"residency_of": residency_of} if residency_of else {})}
        answer = await self.call("PUT", "/models", body)
        assert answer.status_code == 200, answer.text
        await self.app.state.work._task
        return (await self.call("PUT", "/models", body)).json()

    async def unload(self, tag):
        return await self.call("POST", "/models/unload", {"tag": tag})


def linux_probes(machine_id: str = "0123456789abcdef0123456789abcdef", boot: str = ""):
    files = {"/proc/meminfo": "MemTotal: 8000000 kB\nMemAvailable: 4000000 kB\n", "/etc/machine-id": machine_id + "\n"}
    if boot:
        files["/proc/sys/kernel/random/boot_id"] = boot + "\n"
    return agent_facts.Probes(system=lambda: "Linux", machine=lambda: "x86_64", run=lambda command: None,
                              read=files.get,
                              disk_usage=lambda path: types.SimpleNamespace(total=500 * GB, used=0, free=500 * GB))


def mac_probes(platform_uuid: str = "4C4C4544-0042-3010-8052-B4C04F4E4B31"):
    """An Apple-silicon Mac: unified memory, its platform UUID and a boot session."""
    said = {"ioreg": f'  "IOPlatformUUID" = "{platform_uuid}"\n'}
    sysctl = {"kern.bootsessionuuid": "1A2B3C4D-0000-1111-2222-333344445555\n", "hw.memsize": str(48 * GB) + "\n",
              "machdep.cpu.brand_string": "Apple M4 Pro\n"}

    def run(command):
        if command[0] == "sysctl":
            return sysctl.get(command[-1])
        return said.get(command[0])
    return agent_facts.Probes(system=lambda: "Darwin", machine=lambda: "arm64", run=run, read=lambda path: None,
                              disk_usage=lambda path: types.SimpleNamespace(total=500 * GB, used=0, free=500 * GB))


async def test_the_agent_pins_the_pinned_build_and_leaves_the_on_demand_one_to_its_engine():
    machine = Machine(FakeOllama(resident=set(), available={"a", "b"}))
    state = await machine.hold(["a", "b"], "pinned", {"b": "on_demand"})
    by_tag = {m["tag"]: m for m in state["models"]}
    assert by_tag["a"]["loaded"] and by_tag["a"]["pinned_by_agent"] and by_tag["a"]["residency"] == "pinned"
    assert not by_tag["b"]["loaded"] and by_tag["b"]["residency"] == "on_demand"
    assert machine.engine.pinned == {"a"}
    # b turned pinned and a on demand: a's pin is released, b loaded and pinned.
    await machine.hold(["a", "b"], "on_demand", {"b": "pinned"})
    assert machine.engine.pinned == {"b"}
    # The answer says the residencies back, so the pool can tell an agent that did not take them.
    state = await machine.hold(["a", "b"], "on_demand", {"b": "pinned"})
    assert not agents.residency_unheard(state, {"b": "pinned"})
    older = {k: v for k, v in state.items() if k != "residency_of"}
    assert agents.residency_unheard(older, {"b": "pinned"}), "an agent older than 0.43.0 (found in review)"
    assert not agents.residency_unheard(older, {}), "nothing of its own said, nothing missed"


@pytest.mark.parametrize("residency_of", [{"z": "pinned"}, {"a": "sometimes"}, ["a"]])
async def test_a_residency_for_a_build_outside_the_set_or_of_no_known_kind_is_refused(residency_of):
    answer = await Machine().call("PUT", "/models", {"tags": ["a"], "residency": "pinned", "residency_of": residency_of})
    assert answer.status_code == 400 and answer.json()["error"] == "bad_residency"


async def test_the_unload_verb_unloads_an_idle_on_demand_model_and_deletes_nothing():
    engine = FakeOllama(resident={"a"}, available={"a"})
    engine.sizes["a"] = 7 * GB
    machine = Machine(engine)
    await machine.hold(["a"], "on_demand")
    answer = await machine.unload("a")
    assert answer.status_code == 200, answer.text
    assert answer.json() == {"tag": "a", "unloaded": True, "freed_bytes": 7 * GB, "freed_from": "engine"}
    assert engine.unloaded == ["a"] and "a" not in engine.resident
    assert "a" in engine.available, "nothing leaves the disk"
    again = await machine.unload("a")
    assert again.status_code == 200 and again.json()["unloaded"] is False


async def test_a_model_its_engine_says_holds_under_half_its_files_is_counted_at_its_size_on_disk():
    """Ollama's `llama-server` runner said 0.97 GB in `/api/ps` for a Gemma 4 build of 15.6 GB on
    disk whose runner held 17.9 GB (D288): the facts and the unload count it at its files, and say
    so. Its own runner said 22.3 GB for Qwen4 35B-A3B, 37.0 GB on disk, and held 22.6 GB: a figure
    over half the files is taken as said."""
    engine = FakeOllama(resident={"a", "b", "c"}, available={"a", "b", "c"})
    engine.sizes.update(a=970_000_000, b=22_300_000_000, c=22_400_000_000)  # what /api/ps says
    engine.disk_sizes.update(a=15_600_000_000, b=36_981_026_162, c=19_900_000_000)  # what /api/tags says
    machine = Machine(engine)
    await machine.hold(["a", "b", "c"], "on_demand")
    facts = (await machine.call("GET", "/facts", None)).json()
    counted = {m["tag"]: (m["size_bytes"], m["size_from"], m["reported_bytes"])
               for m in facts["engine"]["models_loaded_sizes"]}
    assert counted == {"a": (15_600_000_000, "disk", 970_000_000),
                       "b": (22_300_000_000, "engine", 22_300_000_000),
                       "c": (22_400_000_000, "engine", 22_400_000_000)}
    answer = await machine.unload("a")
    assert answer.json() == {"tag": "a", "unloaded": True, "freed_bytes": 15_600_000_000, "freed_from": "disk"}
    assert (await machine.unload("b")).json() == {"tag": "b", "unloaded": True, "freed_bytes": 22_300_000_000,
                                                  "freed_from": "engine"}


async def test_an_unload_whose_engine_does_not_list_its_files_in_time_counts_its_own_figure():
    from gpm_agent.engines import OllamaFacts

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": "a", "size": 970_000_000,
                                                         "expires_at": "2026-12-06T12:05:00Z"}]})
        if request.url.path == "/api/tags":
            return httpx.Response(500, json={"error": "busy"})
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(answer), base_url="http://engine") as client:
        done = await OllamaFacts().unload(client, "a")
    assert done == {"unloaded": True, "freed_bytes": 970_000_000, "freed_from": "engine"}


async def test_on_a_mac_the_facts_and_the_unload_verb_count_a_model_at_its_runners_footprint(tmp_path, monkeypatch):
    """Gemma 4 E4B as seen live under Ollama 0.40.21 (D288): 0.65 GB said, 5.2 GB on disk, and its
    runner's physical footprint 2.08 GB — the weights it maps from the file given back on demand.
    The facts count it at the footprint and the verb says so; `b`, whose runner is not found, is
    counted as Ollama says, not at its files."""
    from test_runner_memory import FOOTPRINT, StandInRunners, runner_argv, stored

    blob = stored(tmp_path, "a", "d")
    engine = FakeOllama(resident={"a", "b"}, available={"a", "b"})
    engine.sizes.update(a=650_000_000, b=650_000_000)
    engine.disk_sizes.update(a=5_207_249_170, b=5_207_249_170)
    runners = StandInRunners({64387: (1, runner_argv(blob))}, {64387: FOOTPRINT},
                             alive=lambda pid: "a" in engine.resident)
    monkeypatch.setattr("gpm_agent.runner_memory.for_this_system", lambda sys_platform=None: runners)
    machine = Machine(engine, models_path=str(tmp_path))
    await machine.hold(["a", "b"], "on_demand")
    facts = (await machine.call("GET", "/facts", None)).json()
    assert {m["tag"]: (m["size_bytes"], m["size_from"]) for m in facts["engine"]["models_loaded_sizes"]} == \
        {"a": (FOOTPRINT, "footprint"), "b": (650_000_000, "engine")}
    answer = await machine.unload("a")
    assert answer.json() == {"tag": "a", "unloaded": True, "freed_bytes": FOOTPRINT, "freed_from": "footprint"}


@pytest.mark.parametrize(("body", "status", "error"), [
    ({"tag": "http://evil.example/model"}, 400, "bad_tag"),
    ({"tag": "a", "path": "/etc"}, 400, "bad_tag"),
    ({"tag": "elsewhere"}, 404, "not_in_set"),  # a tag the pool has not named for this machine
    ({"tag": "pinned-one"}, 409, "model_pinned"),
])
async def test_the_unload_verb_refuses_a_bad_tag_one_not_in_the_set_and_a_pinned_one(body, status, error):
    engine = FakeOllama(resident={"a", "pinned-one", "elsewhere"}, available={"a", "pinned-one", "elsewhere"})
    machine = Machine(engine)
    await machine.hold(["a", "pinned-one"], "on_demand", {"pinned-one": "pinned"})
    answer = await machine.call("POST", "/models/unload", body)
    assert answer.status_code == status and answer.json()["error"] == error
    assert engine.unloaded == []


async def test_a_model_its_owner_holds_for_ever_is_not_unloaded():
    engine = FakeOllama(resident={"a"}, available={"a"})
    engine.pinned.add("a")  # keep_alive -1, by the machine's owner
    machine = Machine(engine)
    await machine.hold(["a"], "on_demand")
    answer = await machine.unload("a")
    assert answer.status_code == 409 and answer.json()["error"] == "model_pinned"
    assert "a" in engine.resident


async def test_an_engine_that_cannot_unload_one_model_alone_says_so():
    from fakes.fake_whisper_cpp import FakeWhisperCpp
    from gpm_agent.whisper_cpp import WhisperCppFacts

    machine = Machine(FakeWhisperCpp(), engine="whisper-cpp", engine_url="http://127.0.0.1:8178")
    assert isinstance(machine.app.state.work.engine, WhisperCppFacts)
    machine.app.state.work.desired = machine.app.state.work.desired.__class__(("org/repo/model.bin",), "pinned")
    answer = await machine.unload("org/repo/model.bin")
    assert answer.status_code == 409 and answer.json()["error"] == "cannot_unload_alone"
    assert "pinned" in answer.json()["detail"]


async def test_a_model_is_not_unloaded_while_the_agent_loads():
    engine = FakeOllama(resident={"a"}, available={"a", "b"})
    machine = Machine(engine)
    await machine.hold(["a", "b"], "on_demand")
    work = machine.app.state.work
    import asyncio

    work._loading = asyncio.get_running_loop().create_future()  # a load in flight
    try:
        answer = await machine.unload("a")
    finally:
        work._loading.cancel()
    assert answer.status_code == 409 and answer.json()["error"] == "model_busy"


def test_the_machine_identity_is_a_hash_the_same_for_every_agent_on_the_machine():
    one = agent_facts.machine_identity(linux_probes(boot="11111111-2222-3333-4444-555555555555"))
    assert one is not None and len(one) == 16 and int(one, 16) >= 0
    assert one == agent_facts.machine_identity(linux_probes(boot="11111111-2222-3333-4444-555555555555"))
    assert "0123456789abcdef" not in one, "the machine's own id is never reported"
    # A clone with the same id, booted on its own, is another machine.
    assert one != agent_facts.machine_identity(linux_probes(boot="99999999-2222-3333-4444-555555555555"))
    assert agent_facts.machine_identity(linux_probes(machine_id="")) is None
    mac = agent_facts.Probes(system=lambda: "Darwin", machine=lambda: "arm64", read=lambda path: None,
                             run=lambda command: {"ioreg": '  "IOPlatformUUID" = "4C4C4544-0042-3010-8052-B4C04F4E4B31"\n',
                                                  "sysctl": "1A2B3C4D-0000-1111-2222-333344445555\n"}.get(command[0]))
    assert agent_facts.machine_identity(mac) is not None


async def test_the_facts_carry_the_machine_identity():
    machine = Machine()
    async with httpx.AsyncClient(transport=machine.transport, base_url="http://agent") as http:
        facts = (await http.get("/agent/v1/facts", headers={"Authorization": f"Bearer {AGENT_KEY}"})).json()
    assert facts["machine_id"] == agent_facts.machine_identity(linux_probes())


# --- the supervisor's rounds (D273), against stand-in hosts ---


@dataclasses.dataclass
class StandInHost:
    """What the room maker reads of a configured host after a pass."""

    host_id: str
    machine: Optional[str]
    loaded: dict[str, int]
    residency: dict[str, str]
    disabled: bool = False
    #: Its accelerators: one Apple-silicon pool of unified memory unless a test says otherwise.
    cards: tuple = ({"kind": "apple-silicon", "unified": True},)

    @property
    def agent(self) -> AgentView:
        return AgentView(
            True, facts={"machine_id": self.machine, "accelerators": list(self.cards),
                         "engine": {"models_loaded_sizes": [{"tag": t, "size_bytes": s} for t, s in self.loaded.items()]}},
            models={"models": [{"tag": t, "loaded": True} for t in self.loaded]})

    @property
    def config(self):
        return types.SimpleNamespace(disabled=self.disabled, agent=types.SimpleNamespace(manage_models=True))

    def residency_of(self, tag: str) -> str:
        return self.residency.get(tag, "on_demand")


MAC = "a1b2c3d4e5f60718"
OTHER = "ffffeeeeddddcccc"


class Rounds:
    """A room maker over a real request log, stand-in hosts and a recorded unload."""

    def __init__(self, tmp_path, hosts, *, busy=None, refuse=(), **settings):
        self.db = Database(tmp_path / "gpm.sqlite3")
        self.clock = types.SimpleNamespace(now=NOW)
        self.hosts = {h.host_id: h for h in hosts}
        self.settings = types.SimpleNamespace(enabled=True, look_every_s=2.0, cooldown_s=60.0, recently_loaded_s=120.0,
                                              refusal_max_age_s=120.0, max_unloads=4)
        for key, value in settings.items():
            setattr(self.settings, key, value)
        self.asked: list[tuple[str, str]] = []
        self.events: list[tuple[str, str]] = []
        self.numbers: list[dict] = []
        self.refuse = set(refuse)
        #: What an agent's answer adds for a tag: `freed_bytes`, `freed_from`; none given otherwise.
        self.answers: dict[str, dict] = {}

        async def unload(host, tag):
            self.asked.append((host.host_id, tag))
            if (host.host_id, tag) in self.refuse:
                return 409, {"error": "model_busy"}
            host.loaded.pop(tag, None)
            return 200, {"tag": tag, "unloaded": True, "freed_bytes": None, **self.answers.get(tag, {})}

        def record(kind, summary, numbers=None, **_):
            self.events.append((kind, summary))
            self.numbers.append(numbers or {})

        self.room = RoomMaker(
            db=self.db, events=types.SimpleNamespace(record=record),
            settings=lambda: self.settings, hosts=lambda: self.hosts,
            busy=lambda: dict((busy() if callable(busy) else busy) or {}),
            unload=unload, clock=lambda: self.clock.now)
        self.clock.now = NOW - 1000
        self.room.note_loaded()  # every model first seen loaded long ago
        self.clock.now = NOW
        self.room.new_refusals()  # the first look: from now on

    def used(self, host_id, tag, ago):
        self.db.execute("INSERT INTO request_log (ts, request_id, host_id, model_served, outcome, status_code) "
                        "VALUES (?, 'r', ?, ?, 'ok', 200)", (self.clock.now - ago, host_id, tag))

    def refused(self, host_id, *, need, available, reserve=2 * GB, kept=0, ago=1.0):
        detail = refusal_figures.written({"need_bytes": need, "available_bytes": available, "reserve_bytes": reserve,
                                          "kept_bytes": kept})
        self.db.execute("INSERT INTO request_log (ts, request_id, host_id, model_served, outcome, status_code, reason, "
                        "detail) VALUES (?, 'r', ?, 'pic', 'ok', 503, 'does_not_fit', ?)",
                        (self.clock.now - ago, host_id, detail))

    async def look(self):
        return await self.room.look()


def test_the_figures_the_log_writes_are_read_back_and_say_the_shortfall():
    detail = refusal_figures.written({"need_bytes": 30_700_000_000, "available_bytes": 24_000_000_000,
                                      "reserve_bytes": 2_000_000_000, "kept_bytes": 1_000_000_000})
    assert detail == "needs 30.70 GB; available 24.00 GB; reserved 2.00 GB; kept for other requests 1.00 GB"
    figures = refusal_figures.read(detail)
    assert refusal_figures.shortfall(figures) == 9_700_000_000
    assert refusal_figures.shortfall(refusal_figures.read("needs 3.00 GB")) is None


async def test_the_least_recently_used_idle_model_on_the_same_machine_goes_first_and_no_more_than_covers_it(tmp_path):
    rounds = Rounds(tmp_path, [
        StandInHost("pictures", MAC, {}, {}),
        StandInHost("chat", MAC, {"recent": 5 * GB, "old": 5 * GB, "older": 5 * GB}, {}),
    ])
    rounds.used("chat", "recent", 10)
    rounds.used("chat", "old", 500)
    rounds.used("chat", "older", 900)
    rounds.refused("pictures", need=10 * GB, available=4 * GB)  # 8 GB short, beyond the reserve
    unloaded = await rounds.look()
    assert rounds.asked == [("chat", "older"), ("chat", "old")], "least recently used first, stopping once covered"
    assert [u["tag"] for u in unloaded] == ["older", "old"]
    assert [kind for kind, _ in rounds.events] == ["model_unloaded_for_room"] * 2
    assert "pictures refused" in rounds.events[0][1] and "8.0 GB short" in rounds.events[0][1]


async def test_the_event_says_which_figure_an_agent_counted_a_freed_model_at(tmp_path):
    """An Ollama agent's unload says which figure its `freed_bytes` is (D288): its runner's
    footprint on a Mac, or its size on disk; its engine's own goes unsaid, and an answer that gives
    no figure, or names one the pool does not know, says nothing of where it came from."""
    rounds = Rounds(tmp_path, [
        StandInHost("pictures", MAC, {}, {}),
        StandInHost("chat", MAC, {"m1": GB, "m2": GB, "m3": GB, "m4": GB, "m5": GB, "m6": GB}, {}),
    ], max_unloads=6)
    for ago, tag in enumerate(["m1", "m2", "m3", "m4", "m5", "m6"]):
        rounds.used("chat", tag, 900 - ago)
    rounds.answers = {"m1": {"freed_bytes": 2_080_003_448, "freed_from": "footprint"},
                      "m2": {"freed_bytes": 3 * GB, "freed_from": "disk"},
                      "m3": {"freed_bytes": GB, "freed_from": "engine"},
                      "m4": {"freed_from": "footprint"},  # no figure: the pool's own stands in
                      "m5": {"freed_bytes": GB, "freed_from": "a guess"},
                      "m6": {"freed_bytes": GB, "freed_from": ["footprint"]}}  # not a word at all
    rounds.refused("pictures", need=12 * GB, available=4 * GB)
    unloaded = await rounds.look()
    assert [u.get("freed_from") for u in unloaded] == ["footprint", "disk", None, None, None, None]
    summaries = [summary for kind, summary in rounds.events if kind == "model_unloaded_for_room"]
    assert len(summaries) == 6
    assert "(2.1 GB, its runner's physical footprint, last used" in summaries[0]
    assert "(3.0 GB, its size on disk: its engine said less, last used" in summaries[1]
    assert all("footprint" not in s and "size on disk" not in s for s in summaries[2:])
    assert [n.get("freed_from") for n in rounds.numbers[:6]] == ["footprint", "disk", None, None, None, None]


async def test_another_machine_a_pinned_model_a_busy_host_and_a_model_just_loaded_are_left_alone(tmp_path):
    rounds = Rounds(tmp_path, [
        StandInHost("pictures", MAC, {}, {}),
        StandInHost("chat", MAC, {"pinned-one": 9 * GB}, {"pinned-one": "pinned"}),
        StandInHost("speech", MAC, {"busy-one": 9 * GB}, {}),
        StandInHost("far", OTHER, {"far-one": 9 * GB}, {}),
        StandInHost("unknown", None, {"no-id": 9 * GB}, {}),
    ], busy={"speech": 1})
    rounds.hosts["chat"].loaded["fresh"] = 9 * GB  # loaded a moment ago
    rounds.room.note_loaded()
    rounds.refused("pictures", need=10 * GB, available=4 * GB)
    assert await rounds.look() == []
    assert rounds.asked == []
    (kind, summary), = rounds.events
    assert kind == "room_not_made"
    assert "pinned-one on chat (pinned)" in summary and "busy-one on speech (its host is serving a request)" in summary
    assert "fresh on chat (loaded 0 s ago)" in summary and "far-one" not in summary and "no-id" not in summary


async def test_a_host_out_of_service_counts_what_it_still_holds_and_nothing_once_it_has_unloaded(tmp_path):
    """D306: its agent gives its memory back once no request is on it; until then what it holds is
    the machine's, an idle model held on demand there unloaded for room as any other."""
    rounds = Rounds(tmp_path, [
        StandInHost("pictures", MAC, {}, {}),
        StandInHost("chat", MAC, {"old": 9 * GB, "kept": 9 * GB}, {"kept": "pinned"}, disabled=True),
    ])
    rounds.used("chat", "old", 900)
    rounds.refused("pictures", need=10 * GB, available=4 * GB)
    assert [u["tag"] for u in await rounds.look()] == ["old"] and rounds.asked == [("chat", "old")]

    rounds.clock.now += 61
    rounds.refused("pictures", need=10 * GB, available=4 * GB)
    assert await rounds.look() == []
    (kind, summary), = [(k, s) for k, s in rounds.events if k == "room_not_made"]
    assert "kept on chat (pinned; its host is out of service, whose agent gives back what it can unload)" in summary

    rounds.hosts["chat"].loaded.clear()  # its agent has unloaded what it held
    rounds.clock.now += 61
    rounds.refused("pictures", need=10 * GB, available=4 * GB)
    asked, said, cooling = list(rounds.asked), list(rounds.events), dict(rounds.room.rounds_at)
    assert await rounds.look() == [] and rounds.asked == asked, "nothing counted after"
    assert rounds.events == said and rounds.room.rounds_at == cooling, "no sibling: no round, no event, no cool-down"


async def test_a_host_whose_agent_names_no_machine_is_never_taken_to_share_one(tmp_path):
    rounds = Rounds(tmp_path, [StandInHost("pictures", None, {}, {}), StandInHost("chat", None, {"old": 9 * GB}, {})])
    rounds.refused("pictures", need=10 * GB, available=4 * GB)
    assert await rounds.look() == [] and rounds.asked == []


async def test_one_round_per_refusal_and_a_cool_down_per_machine(tmp_path):
    rounds = Rounds(tmp_path, [
        StandInHost("pictures", MAC, {}, {}),
        StandInHost("chat", MAC, {"a": 5 * GB, "b": 5 * GB, "c": 5 * GB}, {}),
    ])
    rounds.refused("pictures", need=6 * GB, available=4 * GB)  # 4 GB short: one model covers it
    await rounds.look()
    assert rounds.asked == [("chat", "a")]
    await rounds.look()
    assert rounds.asked == [("chat", "a")], "a refusal read once gets one round"
    rounds.clock.now += 30
    rounds.refused("pictures", need=6 * GB, available=4 * GB)
    await rounds.look()
    assert rounds.asked == [("chat", "a")], "within the cool-down"
    rounds.clock.now += 31
    rounds.refused("pictures", need=6 * GB, available=4 * GB)
    await rounds.look()
    assert rounds.asked == [("chat", "a"), ("chat", "b")]


async def test_a_refusal_for_the_engines_own_budget_or_without_figures_unloads_nothing(tmp_path):
    rounds = Rounds(tmp_path, [StandInHost("pictures", MAC, {}, {}), StandInHost("chat", MAC, {"a": 9 * GB}, {})])
    rounds.refused("pictures", need=5 * GB, available=30 * GB)  # memory was there: the budget refused it
    rounds.db.execute("INSERT INTO request_log (ts, request_id, host_id, outcome, reason) "
                      "VALUES (?, 'r', 'pictures', 'ok', 'does_not_fit')", (NOW,))
    assert await rounds.look() == [] and rounds.asked == []


def test_the_shortfall_is_memory_alone_and_none_where_the_budget_refused_even_with_idle_builds_gone():
    memory = {"need_bytes": 20 * GB, "available_bytes": 30 * GB, "reserve_bytes": 6 * GB, "kept_bytes": 8 * GB}
    assert refusal_figures.shortfall(memory) == 4 * GB
    budget = {**memory, "budget_bytes": 36 * GB, "counted_bytes": 18 * GB}
    assert refusal_figures.shortfall(budget) == 0, \
        "the budget has 12 GB left: no other engine's memory would make it fit (found in review)"
    short = {**budget, "available_bytes": 18 * GB, "kept_bytes": 2 * GB, "yielding_bytes": 8 * GB}
    assert refusal_figures.shortfall(short) == 2 * GB, \
        "with its own idle builds gone the budget has 20 GB: memory is what is short, less what they give back"
    assert refusal_figures.shortfall({**budget, "yielding_bytes": 4 * GB}) == 0
    figures = refusal_figures.read(refusal_figures.written(short))
    assert figures["yielding_bytes"] == 8 * GB and refusal_figures.shortfall(figures) == 2 * GB, \
        "the figures go through the request log's words and back"


def test_the_shortfall_nets_out_what_the_engines_own_idle_builds_give_back():
    """D305: a `pytorch` refusal whose own idle builds may yield is short only of what they would not
    give back; the engine unloads them itself once the rest is there. Netted out at their figures —
    what they hold and their requests' share — not at what the kernel may also count used."""
    refused = {"need_bytes": 29_400_000_000, "available_bytes": 2_760_000_000, "reserve_bytes": 2 * GB,
               "kept_bytes": 0, "budget_bytes": 38_600_000_000, "counted_bytes": 12_700_000_000,
               "yielding_bytes": 12_700_000_000}
    assert refusal_figures.shortfall(refusal_figures.read(refusal_figures.written(refused))) == 15_940_000_000, \
        "not the 28.64 GB short it said before, which counted the idle build as staying"
    assert refusal_figures.shortfall({**refused, "available_bytes": 20 * GB}) == 0, "its own builds would cover it"


async def test_each_look_reads_only_the_rows_written_since_the_last_and_takes_a_burst_in_turns(tmp_path):
    rounds = Rounds(tmp_path, [StandInHost("pictures", MAC, {}, {}), StandInHost("chat", MAC, {}, {})])
    for _ in range(5):
        rounds.used("chat", "a", ago=1)
    rounds.room.new_refusals()
    assert rounds.room.last_id == 5, "past rows that are no refusal, so the next look starts after them (found in review)"
    for _ in range(60):
        rounds.refused("pictures", need=6 * GB, available=4 * GB)
    first, second = rounds.room.new_refusals(), rounds.room.new_refusals()
    assert (len(first), len(second)) == (50, 10) and first[-1].row_id < second[0].row_id
    assert rounds.room.new_refusals() == [] and rounds.room.last_id == 65


async def test_a_refused_unload_is_passed_over_for_the_next(tmp_path):
    rounds = Rounds(tmp_path, [
        StandInHost("pictures", MAC, {}, {}),
        StandInHost("chat", MAC, {"a": 5 * GB, "b": 5 * GB}, {}),
    ], refuse={("chat", "a")})
    rounds.refused("pictures", need=6 * GB, available=4 * GB)
    unloaded = await rounds.look()
    assert rounds.asked == [("chat", "a"), ("chat", "b")] and [u["tag"] for u in unloaded] == ["b"]


async def test_a_round_its_agents_refused_says_so_in_its_event(tmp_path):
    rounds = Rounds(tmp_path, [StandInHost("pictures", MAC, {}, {}), StandInHost("chat", MAC, {"a": 5 * GB}, {})],
                    refuse={("chat", "a")})
    rounds.refused("pictures", need=6 * GB, available=4 * GB)
    assert await rounds.look() == []
    (kind, summary), = rounds.events
    assert kind == "room_not_made" and "a on chat (its agent refused: model_busy)" in summary, \
        "a refusal is said with what was left loaded (found in review)"


async def test_an_old_refusal_from_before_the_supervisor_started_is_left_alone(tmp_path):
    rounds = Rounds(tmp_path, [StandInHost("pictures", MAC, {}, {}), StandInHost("chat", MAC, {"a": 9 * GB}, {})])
    rounds.refused("pictures", need=10 * GB, available=4 * GB, ago=600)
    fresh = RoomMaker(db=rounds.db, events=types.SimpleNamespace(record=lambda *a, **k: None),
                      settings=lambda: rounds.settings, hosts=lambda: rounds.hosts, busy=dict,
                      unload=None, clock=lambda: rounds.clock.now)
    assert fresh.new_refusals() == []


async def test_hosts_of_one_machine_with_discrete_cards_do_not_share_memory(tmp_path):
    """Two engines on one Linux machine, each on its own card: unloading one card's models frees
    nothing on the other (found in review)."""
    cards = ({"kind": "cuda", "unified": False}, {"kind": "cuda", "unified": False})
    rounds = Rounds(tmp_path, [StandInHost("pictures", MAC, {}, {}, cards=cards),
                               StandInHost("chat", MAC, {"old": 9 * GB}, {}, cards=cards)])
    rounds.refused("pictures", need=10 * GB, available=4 * GB)
    assert await rounds.look() == [] and rounds.asked == []
    rounds.hosts["pictures"].cards = rounds.hosts["chat"].cards = ()
    rounds.clock.now += 61
    rounds.refused("pictures", need=10 * GB, available=4 * GB)
    assert await rounds.look() == [] and rounds.asked == [], "no accelerators said: not taken to share memory"


async def test_a_host_that_began_serving_after_the_candidates_were_chosen_is_passed_over(tmp_path):
    counts: dict[str, int] = {}

    def busy():
        return dict(counts)
    rounds = Rounds(tmp_path, [StandInHost("pictures", MAC, {}, {}),
                               StandInHost("chat", MAC, {"a": 5 * GB}, {}),
                               StandInHost("speech", MAC, {"b": 5 * GB}, {})], busy=busy)
    rounds.used("chat", "a", 900)
    rounds.used("speech", "b", 10)
    real = rounds.room.unload

    async def unload_then_a_request_arrives(host, tag):
        counts["speech"] = 1  # a request reaches speech while chat's model is unloaded
        return await real(host, tag)
    rounds.room.unload = unload_then_a_request_arrives
    rounds.refused("pictures", need=12 * GB, available=4 * GB)  # 10 GB short: both would be asked
    await rounds.look()
    assert rounds.asked == [("chat", "a")], "busy is asked again before each unload (found in review)"
    (_, summary), = [e for e in rounds.events if e[0] == "room_not_made"]
    assert "b on speech (its host began serving a request)" in summary


def test_one_build_two_models_name_held_two_ways_is_held_pinned():
    """`a` pinned and `b` on demand, both the build x:1: the build is pinned, whichever the
    catalogue lists first (found in review)."""
    from gpm_server.supervisor.service import SupervisedHost
    for order in (("a", "b"), ("b", "a")):
        variant = types.SimpleNamespace(tag="x:1")
        host = types.SimpleNamespace(
            variants={name: [variant] for name in order},
            config=types.SimpleNamespace(residency="on_demand",
                                         residency_of=lambda name: {"a": "pinned"}.get(name, "on_demand")))
        host._residency_by_tag = lambda host=host: SupervisedHost._residency_by_tag(host)
        assert SupervisedHost.residency_of(host, "x:1") == "pinned"
        assert SupervisedHost.model_residency.fget(host) == {"x:1": "pinned"}


# --- end to end: a supervisor, two agents on one machine and one on another ---


class ByPort(httpx.AsyncBaseTransport):
    """Each agent at its own port, answered in-process."""

    def __init__(self, apps: dict[int, Any]):
        self.transports = {port: httpx.ASGITransport(app=app) for port, app in apps.items()}

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self.transports[request.url.port].handle_async_request(request)


@pytest.mark.parametrize(("big_said", "big_on_disk"), [
    (8 * GB, None),
    # The engine says far less than the model holds, as Ollama's `llama-server` runner does for a
    # Gemma 4 build (D288): counted at its 8 GB on disk, it covers the shortfall alone — counted as
    # said, the round would go on to unload `small` too, and still call itself short.
    (GB // 2, 8 * GB),
])
def test_the_supervisor_frees_memory_on_another_host_of_the_same_machine_after_a_refusal(
        monkeypatch, big_said, big_on_disk):
    monkeypatch.setenv("TEST_AGENT_KEY", AGENT_KEY)

    def agent(port):
        return {"agent": {"url": f"http://127.0.0.1:{port}", "bearer_env": "TEST_AGENT_KEY"}}

    with pool_harness(
        [EngineSpec(id="chat", resident={"small", "big"}, residency="on_demand"),
         EngineSpec(id="pictures", resident={"pic"}),
         EngineSpec(id="far", resident={"far-one"}, residency="on_demand")],
        model_set=["small", "big", "pic", "far-one"],
        pool_settings={"models_per_host": "declared", "make_room": {"recently_loaded_s": 0, "look_every_s": 60}},
        host_overrides={"chat": {"models": ["small", "big"], **agent(8095)}, "pictures": {"models": ["pic"], **agent(8096)},
                        "far": {"models": ["far-one"], **agent(8097)}},
    ) as pool:
        chat_engine, far_engine = pool.engines["chat"].fake, pool.engines["far"].fake
        chat_engine.sizes.update(small=2 * GB, big=big_said)
        if big_on_disk:
            chat_engine.disk_sizes["big"] = big_on_disk
        far_engine.sizes["far-one"] = 20 * GB
        same, other = "4C4C4544-0042-3010-8052-B4C04F4E4B31", "4C4C4544-0042-3010-8052-000000000000"
        pool.supervisor._agent_transport = ByPort({
            8095: Machine(chat_engine, probes=mac_probes(same)).app,
            8096: Machine(pool.engines["pictures"].fake, probes=mac_probes(same)).app,
            8097: Machine(far_engine, probes=mac_probes(other)).app,
        })
        pool.reprobe()
        room = pool.supervisor.room
        assert room.loaded_since, "the pass noted what each agent holds loaded"
        db = pool.database
        now = time.time()
        db.execute("INSERT INTO request_log (ts, request_id, host_id, model_served, outcome) VALUES (?, 'r', 'chat', 'small', 'ok')",
                   (now - 5,))
        db.execute("INSERT INTO request_log (ts, request_id, host_id, model_served, outcome) VALUES (?, 'r', 'chat', 'big', 'ok')",
                   (now - 900,))
        pool.loop.run(room.look())  # the first look: refusals from now on
        db.execute("INSERT INTO request_log (ts, request_id, host_id, model_served, outcome, status_code, reason, detail) "
                   "VALUES (?, 'r', 'pictures', 'pic', 'ok', 503, 'does_not_fit', ?)",
                   (time.time(), "needs 10.00 GB; available 6.00 GB; reserved 2.00 GB"))

        unloaded = pool.loop.run(room.look())

        assert [(u["host_id"], u["tag"]) for u in unloaded] == [("chat", "big")]
        assert chat_engine.unloaded == ["big"] and "small" in chat_engine.resident
        assert far_engine.unloaded == [], "another machine's memory is not this one's"
        assert "big" in chat_engine.available, "nothing leaves the disk"
        (event,) = pool.supervisor.events.recent(20, kind="model_unloaded_for_room")
        assert event["host_id"] == "chat" and "pictures refused" in event["summary"]
        assert event["numbers"]["freed_bytes"] == 8 * GB
        assert ("its size on disk" in event["summary"]) == bool(big_on_disk)
        assert event["numbers"].get("freed_from") == ("disk" if big_on_disk else None)
        assert pool.supervisor.events.recent(20, kind="room_not_made") == []
        assert pool.supervisor.hosts["chat"].state.value == "ready", "an on-demand host stays in routing"
