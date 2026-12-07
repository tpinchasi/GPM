"""A host taken out of service gives its machine's memory back (D2ii).

The owner, 2026-12-07: taking a local host out of service should give the machine its memory back.
The pool stops routing to it at once, as before; once the requests on it have finished, it tells the
host's agent — through the hold verb it already sends, its set unchanged and said out of service —
to unload every model of that set and keep each on disk. Returned to service, the same verb without
the word loads its pinned models again. Nothing is deleted meanwhile, and the agent's record of what
it fetched is unchanged: out of service is not removal (D289).

Against the fake Ollama and the agent's own app, the supervisor in this process and the router's
counters written as the router writes them; nothing reaches the network, needs a GPU, or touches an
agent or engine outside the test's own folder. Each engine kind's own way of giving it back — a
server stopped and kept stopped by its keeper, and started again on return — is in that engine's
test file.
"""

from __future__ import annotations

import json
import textwrap
import time

import httpx
import pytest
from fakes.fake_ollama import FakeOllama
from gpm_agent import models as model_work
from gpm_agent.app import create_app
from gpm_agent.settings import Settings, fingerprint
from gpm_server.config import AgentConfig, load_config
from gpm_server.supervisor import agents
from gpm_server.supervisor.agents import AgentView
from test_agent import AGENT_KEY, Machine, probes


def deleted(engine: FakeOllama) -> list[str]:
    return [json.loads(body)["model"] for path, body, _ in engine.received if path == "/api/delete"]


def pulled(engine: FakeOllama) -> list[str]:
    return [json.loads(body)["model"] for path, body, _ in engine.received if path == "/api/pull"]


async def out_of_service(machine: Machine, tags, residency="pinned", **more) -> dict:
    """Say the host out of service, as the pool does, and let the agent give the memory back."""
    answer = await machine.call("PUT", {"tags": tags, "residency": residency, "out_of_service": True, **more})
    assert answer.status_code == 200, answer.text
    await machine.app.state.work._giving_back
    again = await machine.call("PUT", {"tags": tags, "residency": residency, "out_of_service": True, **more})
    await machine.app.state.work._giving_back
    return again.json()


# --- the agent, over Ollama ---


async def test_out_of_service_every_model_of_the_set_is_unloaded_and_kept_on_disk(tmp_path):
    machine = Machine(state_path=tmp_path / "agent.state.json")
    await machine.hold(["chat:4b", "chat:12b"], "pinned")
    work = machine.app.state.work
    assert machine.engine.pinned == {"chat:4b", "chat:12b"} and work.fetched_by_agent == {"chat:4b", "chat:12b"}
    machine.engine.available.add("owners:7b")
    machine.engine.resident.add("owners:7b")  # the machine owner's own, outside the set: not the pool's
    record = json.loads((tmp_path / "agent.state.ollama.json").read_text())

    state = await out_of_service(machine, ["chat:4b", "chat:12b"])

    assert machine.engine.resident == {"owners:7b"}, "the set's models unloaded; the owner's left alone"
    assert machine.engine.pinned == set() and sorted(machine.engine.unloaded) == ["chat:12b", "chat:4b"]
    assert {"chat:4b", "chat:12b", "owners:7b"} <= machine.engine.available, "every one still on disk"
    assert deleted(machine.engine) == [], "out of service is not removal"
    assert work.fetched_by_agent == {"chat:4b", "chat:12b"}, "the record of what it fetched is unchanged"
    now = json.loads((tmp_path / "agent.state.ollama.json").read_text())
    assert now["fetched_by_agent"] == record["fetched_by_agent"] and now["out_of_service"] is True
    assert state["out_of_service"] is True and "left_loaded" not in state
    assert all(m["on_disk"] and not m["loaded"] and m["fetched_by_agent"] for m in state["models"])
    assert state["surplus"] == [] or all(s["tag"] == "owners:7b" for s in state["surplus"])


async def test_returned_to_service_its_pinned_models_are_loaded_again_and_nothing_was_fetched_anew():
    machine = Machine()
    await machine.hold(["chat:4b"], "pinned")
    await out_of_service(machine, ["chat:4b"])
    assert machine.engine.resident == set()
    machine.app.state.work._fail("chat:4b", "its engine was down")  # a failure's wait, left from before

    state = await machine.hold(["chat:4b"], "pinned")

    assert machine.engine.pinned == {"chat:4b"} and machine.model(state, "chat:4b")["loaded"], "at once, no wait"
    assert state["out_of_service"] is False
    assert pulled(machine.engine) == ["chat:4b"], "loaded from disk: never fetched again"


async def test_a_set_that_shrinks_while_out_of_service_deletes_nothing_until_it_returns():
    """No deletion wait runs out of service: one the set leaves meanwhile begins its wait on return,
    and is deleted only once that wait has passed in service."""
    machine = Machine()
    work = machine.app.state.work
    now = [1000.0]
    work.clock = lambda: now[0]
    await machine.hold(["chat:4b", "chat:12b"], "pinned")
    await out_of_service(machine, ["chat:4b"])  # chat:12b leaves the set while the host is out
    assert machine.engine.resident == set(), "its memory given back too: the pool put it there"
    now[0] += model_work.DELETE_AFTER_S + 100
    await out_of_service(machine, ["chat:4b"])
    assert deleted(machine.engine) == [] and {"chat:4b", "chat:12b"} <= machine.engine.available
    assert work.fetched_by_agent == {"chat:4b", "chat:12b"}

    await machine.hold(["chat:4b"], "pinned")  # returned: the wait begins now
    await work._task
    assert deleted(machine.engine) == [], "its wait begins on return"
    now[0] += model_work.DELETE_AFTER_S + 1
    await machine.hold(["chat:4b"], "pinned")
    await work._task
    assert deleted(machine.engine) == ["chat:12b"], "back in service, as any model that left the set"


async def test_out_of_service_nothing_is_fetched_or_loaded():
    machine = Machine()
    state = await out_of_service(machine, ["chat:4b"])
    assert pulled(machine.engine) == [] and machine.engine.resident == set()
    assert state["out_of_service"] is True and not machine.model(state, "chat:4b")["on_disk"]


async def test_a_model_the_machines_owner_holds_for_ever_is_left_loaded_and_said_why():
    machine = Machine(available={"chat:4b"})
    await machine.hold(["chat:4b"])
    machine.engine.resident.add("chat:4b")
    machine.engine.pinned.add("chat:4b")  # keep_alive -1, by the machine's owner, not this agent

    state = await out_of_service(machine, ["chat:4b"], residency="on_demand")

    assert machine.engine.resident == {"chat:4b"}, "never the owner's pin"
    assert "held" in state["left_loaded"]["chat:4b"] or "for ever" in state["left_loaded"]["chat:4b"]
    said = agents.memory_out_of_service(AGENT, AgentView(True, models=state))
    assert said["memory"] == "kept" and "chat:4b" in said["detail"] and said["loaded"] == ["chat:4b"]


async def test_out_of_service_is_true_or_false():
    machine = Machine()
    refused = await machine.call("PUT", {"tags": ["chat:4b"], "residency": "pinned", "out_of_service": "yes"})
    assert refused.status_code == 400 and refused.json()["error"] == "bad_request"


async def test_an_agent_restarted_out_of_service_stays_out_until_the_pool_returns_it(tmp_path):
    """Remembered beside its settings: a restart loads nothing before the pool says the host is back —
    and once it has, the word is gone from the file, so a restart after that holds the set as ever."""
    state_path = tmp_path / "agent.state.json"
    first = Machine(state_path=state_path)
    await first.hold(["chat:4b"], "pinned")
    await out_of_service(first, ["chat:4b"])

    engine = FakeOllama(available={"chat:4b"})
    second = Machine(state_path=state_path, engine=engine)
    assert second.app.state.work.out_of_service is True
    state = await out_of_service(second, ["chat:4b"])
    assert engine.resident == set() and state["out_of_service"] is True

    state = await second.hold(["chat:4b"], "pinned")  # returned to service
    assert engine.pinned == {"chat:4b"} and state["out_of_service"] is False
    assert "out_of_service" not in json.loads((tmp_path / "agent.state.ollama.json").read_text())
    third = Machine(state_path=state_path, engine=engine)
    assert third.app.state.work.out_of_service is False, "the word does not outlive the return"


# --- where its memory stands, as the pool says it (pure) ---

AGENT = AgentConfig(url="http://127.0.0.1:8095", bearer_env="K")


def report(**said):
    return {"out_of_service": True, "engine_answers": True, "models": [], **said}


def test_the_memory_of_a_host_out_of_service_is_said_in_one_word_and_plain_words():
    given = agents.memory_out_of_service(AGENT, AgentView(True, models=report(models=[{"tag": "a", "loaded": False}])))
    assert given["memory"] == "given_back" and "stays on disk" in given["detail"]
    stopped = agents.memory_out_of_service(AGENT, AgentView(True, models=report(engine_answers=False)))
    assert "its engine's server is stopped" in stopped["detail"]
    giving = agents.memory_out_of_service(AGENT, AgentView(True, models=report(models=[{"tag": "a", "loaded": True}])))
    assert giving == {"memory": "giving_back", "detail": "its agent is unloading a", "loaded": ["a"]}
    waiting = agents.memory_out_of_service(AGENT, AgentView(True, models=report()), waiting="waiting for the 1 request on it to finish")
    assert waiting["memory"] == "waiting" and waiting["detail"] == "waiting for the 1 request on it to finish"
    older = agents.memory_out_of_service(AGENT, AgentView(True, models={"models": [{"tag": "a", "loaded": True}]}))
    assert older["memory"] == "kept" and "upgrade gpm-agent" in older["detail"]
    assert agents.memory_out_of_service(None, None)["memory"] == "kept"
    hands_off = AgentConfig(url="http://127.0.0.1:8095", bearer_env="K", manage_models=False)
    assert "manage_models: false" in agents.memory_out_of_service(hands_off, AgentView(True))["detail"]
    held = agents.memory_out_of_service(AGENT, AgentView(True), held_for_cards="its cards cannot be read")
    assert held["memory"] == "kept" and "its cards cannot be read" in held["detail"]
    # An engine that could not be stopped yet — a vLLM still starting, its model not served yet — is
    # not memory given back.
    starting = agents.memory_out_of_service(AGENT, AgentView(True, models=report(
        models=[{"tag": "a", "loaded": False}], left_loaded={"a": "vllm is being started; it is stopped once that is done"})))
    assert starting["memory"] == "kept" and "being started" in starting["detail"] and starting["loaded"] == ["a"]
    # Some unloading, one kept: each said as it is.
    both = agents.memory_out_of_service(AGENT, AgentView(True, models=report(
        models=[{"tag": "a", "loaded": True}, {"tag": "b", "loaded": True}], left_loaded={"b": "held for ever"})))
    assert both["memory"] == "giving_back" and both["detail"] == "its agent is unloading a; its agent could not unload b: held for ever"
    # One of the pool's that left the set, still loaded, counts too.
    outside = agents.memory_out_of_service(AGENT, AgentView(True, models=report(left_loaded={"old": "still loaded"})))
    assert outside["memory"] == "giving_back" and outside["loaded"] == ["old"]


async def test_an_engine_that_cannot_be_stopped_yet_is_said_left_loaded_though_nothing_is_loaded():
    """A vLLM whose start is under way refuses the stop: said, so the pool does not call it given back."""
    from gpm_agent.engines import EngineRefused
    from gpm_agent.models import ModelWork

    class Starting:
        name = "vllm"

        def __init__(self):
            self.stopped = False

        async def describe(self, client):
            return {"answers": False, "models_on_disk": [{"tag": "a", "size_bytes": 1}], "models_loaded": []}

        async def keep_only(self, client, tags):
            if not self.stopped:
                raise EngineRefused("vllm is being started or switched; it is stopped once that is done")

    engine = Starting()
    work = ModelWork(engine, None, free_disk_bytes=lambda: 10**12, min_free_disk_gb=0, allow_delete=True)
    await work.apply({"tags": ["a"], "residency": "pinned", "out_of_service": True})
    await work._giving_back
    assert work.left_loaded == {"a": "vllm is being started or switched; it is stopped once that is done"}
    engine.stopped = True
    await work.apply({"tags": ["a"], "residency": "pinned", "out_of_service": True})
    await work._giving_back
    assert work.left_loaded == {}


def test_an_agent_that_does_not_answer_is_said_with_how_to_bring_it_back():
    down = AgentView(False, "agent unreachable: All connection attempts failed")
    said = agents.memory_out_of_service(AGENT, down)
    assert said["memory"] == "unknown" and "unloaded once it answers" in said["detail"]
    assert "gpm-agent startup add" in said["detail"] and "cannot start it" in said["detail"]
    assert "gpm-agent serve" in agents.bring_back(down)
    # Not an agent that is down: nothing to start.
    assert agents.bring_back(AgentView(False, "agent key missing: environment variable K is not set")) is None
    assert agents.bring_back(AgentView(True)) is None and agents.bring_back(None) is None


# --- the supervisor and an agent over the fake Ollama, end to end ---


class OutPool:
    """A supervisor, its control API, the router's counters as the router writes them, and one
    machine's agent over the fake Ollama."""

    def __init__(self, tmp_path, monkeypatch, residency="pinned"):
        from fakes.harness import BackgroundLoop, ServerHandle
        from gpm_server.db import Database, HostCounters
        from gpm_server.supervisor import Supervisor
        from gpm_server.supervisor.control import create_control_app

        monkeypatch.setenv("GPM_TEST_AGENT_KEY", AGENT_KEY)
        path = tmp_path / "pool.yaml"
        path.write_text(textwrap.dedent(f"""
            pool: {{name: p, model_set: [small, big], models_per_host: declared, probe_interval_s: 3600,
                    host_table_poll_s: 0.05}}
            auth: {{app_keys: ["gpma_x"], admin_keys: ["gpmx_admin"]}}
            catalog:
              small: {{variants: [{{tag: "small:4b", size_gb: 3.3}}]}}
              big: {{variants: [{{tag: "big:27b", size_gb: 17.0}}]}}
            hosts:
              - id: mac
                kind: local
                residency: {residency}
                models: [small, big]
                transport: {{type: http, base_url: "http://127.0.0.1:1"}}
                agent: {{url: "http://127.0.0.1:8095", bearer_env: GPM_TEST_AGENT_KEY}}
            request_log: {tmp_path / 'gpm.sqlite3'}
        """))
        self.engine = FakeOllama()
        self.agent = create_app(Settings(key_hash=fingerprint(AGENT_KEY)), probes=probes("Linux", "x86_64"),
                                engine_transport=httpx.ASGITransport(app=self.engine.app),
                                state_path=tmp_path / "agent.state.json")
        self.loop, self.database = BackgroundLoop(), Database(tmp_path / "gpm.sqlite3")
        self.supervisor = Supervisor(load_config(path), self.database, config_path=str(path))
        self.supervisor._agent_transport = httpx.ASGITransport(app=self.agent)
        self.counters = HostCounters(self.database)
        self.server = ServerHandle(create_control_app(self.supervisor, self.supervisor.config), self.loop)
        self.http = httpx.Client(base_url=self.server.base_url, headers={"Authorization": "Bearer gpmx_admin"}, timeout=30)

    @property
    def host(self):
        return self.supervisor.hosts["mac"]

    def a_pass(self):
        """The supervisor's pass as far as this needs: its agent asked, then the host table written."""
        work = self.agent.state.work

        async def run():
            await self.supervisor._ask_agent(self.host)
            for task in (work._task, work._giving_back):
                if task is not None:
                    await task
            self.supervisor._publish_all()

        self.loop.run(run())

    def router_counts(self, busy: int):
        """What the router writes after each look at the host table: its requests on each host."""
        from gpm_server.db import CounterRow

        async def write():
            await self.counters.publish([CounterRow(host_id="mac", busy=busy, total=4, requests_served=0,
                                                    failures=0, last_request_at=None)])

        self.loop.run(write())

    def service(self, disabled: bool):
        answer = self.http.patch("/pool/config/hosts/mac", json={"disabled": disabled})
        assert answer.status_code == 200, answer.text
        return answer.json()

    def memory(self):
        status = self.http.get("/pool/status").json()
        return next(h for h in status["hosts"] if h["host_id"] == "mac")["memory_out_of_service"]

    def said(self):
        return [e for e in reversed(self.supervisor.events.recent(kind="out_of_service_memory"))]

    def close(self):
        self.http.close()
        self.server.stop()
        self.loop.stop()
        self.database.close()


@pytest.fixture
def pool(tmp_path, monkeypatch):
    made = OutPool(tmp_path, monkeypatch)
    yield made
    made.close()


def test_the_agent_is_told_only_once_no_request_is_on_the_host_and_then_gives_its_memory_back(pool):
    pool.a_pass()  # the agent pulls both and loads them, pinned
    pool.a_pass()
    assert pool.engine.pinned == {"small:4b", "big:27b"} and pool.engine.resident == {"small:4b", "big:27b"}

    plan = pool.service(disabled=True)
    assert any("its agent unloads its models — each stays on disk" in c["detail"] for c in plan["changes"]), plan
    pool.a_pass()  # the table now says it out of service
    pool.router_counts(busy=1)  # written before the router can have read that
    pool.a_pass()
    assert pool.engine.resident == {"small:4b", "big:27b"}, "not told while the router may still send it requests"
    assert pool.memory() == {"memory": "waiting", "detail": "waiting for the router to stop sending it requests",
                             "loaded": []}

    time.sleep(0.15)  # two of the router's looks
    pool.router_counts(busy=1)
    pool.a_pass()
    assert pool.engine.resident == {"small:4b", "big:27b"}, "a request still on it finishes first"
    assert pool.memory()["detail"] == "waiting for the 1 request on it to finish"

    pool.router_counts(busy=0)
    pool.a_pass()
    pool.a_pass()
    assert pool.engine.resident == set() and pool.engine.pinned == set(), "its memory given back"
    assert pool.engine.available == {"small:4b", "big:27b"} and deleted(pool.engine) == []
    assert pool.memory()["memory"] == "given_back" and "stays on disk" in pool.memory()["detail"]
    words = [e["numbers"]["memory"] for e in pool.said()]
    pool.a_pass()
    pool.a_pass()
    assert [e["numbers"]["memory"] for e in pool.said()] == words, "said when it changes, never each pass"
    assert words[-1] == "given_back" and "waiting" not in words

    plan = pool.service(disabled=False)
    assert any("its agent loads its pinned models again" in c["detail"] for c in plan["changes"]), plan
    pool.a_pass()
    assert pool.engine.pinned == {"small:4b", "big:27b"}, "back in service: its pinned models loaded again"
    assert pool.memory() is None and sorted(pulled(pool.engine)) == ["big:27b", "small:4b"], "nothing fetched anew"


def test_an_agent_that_does_not_answer_out_of_service_is_said_so_once_and_told_when_it_answers(pool):
    pool.a_pass()
    pool.a_pass()
    pool.service(disabled=True)
    pool.a_pass()
    time.sleep(0.15)
    pool.router_counts(busy=0)
    answering = pool.supervisor._agent_transport

    def down(request):
        raise httpx.ConnectError("All connection attempts failed")

    pool.supervisor._agent_transport = httpx.MockTransport(down)
    for _ in range(3):
        pool.a_pass()
    memory = pool.memory()
    assert memory["memory"] == "unknown" and "gpm-agent startup add" in memory["detail"]
    status = pool.http.get("/pool/status").json()
    agent = next(h for h in status["hosts"] if h["host_id"] == "mac")["agent"]
    assert agent["reachable"] is False and "gpm-agent serve" in agent["bring_back"]
    assert len(pool.supervisor.events.recent(kind="agent_unreachable")) == 1, "said once, not every pass"
    assert pool.said() == [], "an agent's silence has its own event"
    assert pool.engine.resident == {"small:4b", "big:27b"}

    pool.supervisor._agent_transport = answering
    pool.a_pass()
    pool.a_pass()
    assert pool.engine.resident == set() and pool.memory()["memory"] == "given_back"
    said = len(pool.said())
    for _ in range(2):  # the agent stops answering for a while, and answers again
        pool.supervisor._agent_transport = httpx.MockTransport(down)
        pool.a_pass()
        pool.supervisor._agent_transport = answering
        pool.a_pass()
    assert len(pool.said()) == said, "given back once: not said again after each silence"


def test_a_host_returned_whose_agent_is_not_sent_its_set_says_its_agent_keeps_it_out(pool):
    pool.a_pass()
    pool.a_pass()
    pool.service(disabled=True)
    pool.a_pass()
    time.sleep(0.15)
    pool.router_counts(busy=0)
    pool.a_pass()
    pool.a_pass()
    assert pool.engine.resident == set()

    unsettled = pool.supervisor._engine_unsettled
    pool.supervisor._engine_unsettled = lambda host: "its agent has not said which engine it runs"
    pool.service(disabled=False)
    pool.a_pass()
    memory = pool.memory()
    assert memory["memory"] == "left_out" and "its agent has not said which engine it runs" in memory["detail"]
    assert pool.engine.resident == set() and pool.agent.state.work.out_of_service is True

    pool.supervisor._engine_unsettled = unsettled
    pool.a_pass()
    assert pool.memory() is None and pool.engine.pinned == {"small:4b", "big:27b"}
    assert pool.agent.state.work.out_of_service is False


def test_the_plan_of_leaving_an_agent_out_of_service_for_good_says_so(tmp_path):
    from gpm_server.configplan import plan_changes

    def config(name, host):
        path = tmp_path / name
        path.write_text(textwrap.dedent(f"""
            pool: {{name: p, model_set: [small]}}
            auth: {{app_keys: ["gpma_x"], admin_keys: ["gpmx_admin"]}}
            catalog:
              small: {{variants: [{{tag: "small:4b"}}]}}
            hosts:
              - id: other
                kind: local
                transport: {{type: http, base_url: "http://127.0.0.1:2"}}
            {host}
            request_log: {tmp_path / 'gpm.sqlite3'}
        """))
        return load_config(path)

    out = """  - id: mac
                kind: local
                disabled: true
                transport: {type: http, base_url: "http://127.0.0.1:1"}
                agent: {url: "http://127.0.0.1:8095", bearer_env: K%s}"""
    before = config("before.yaml", out % "")
    removed = {c.kind: c.detail for c in plan_changes(before, config("removed.yaml", ""))}
    assert "its agent keeps its models unloaded and its engine stopped" in removed["host_removed"]
    hands_off = {c.kind: c.detail for c in plan_changes(before, config("off.yaml", out % ", manage_models: false"))}
    assert "return the host to service first" in hands_off["host_agent"]


def test_make_room_counts_a_host_out_of_service_until_it_has_unloaded_and_nothing_after(pool):
    """Its agent's answers are still read every pass (D273): what it holds counts while it holds it."""
    from gpm_server.supervisor.make_room import loaded_tags

    pool.a_pass()
    pool.a_pass()
    pool.service(disabled=True)
    pool.a_pass()
    assert loaded_tags(pool.host) == {"small:4b", "big:27b"}, "still holding: counted"
    time.sleep(0.15)
    pool.router_counts(busy=0)
    pool.a_pass()
    pool.a_pass()
    assert loaded_tags(pool.host) == set(), "unloaded: nothing counted"
