"""A host taken out of service gives its machine's memory back (D306).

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

import asyncio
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


async def until(check, seconds=0.3):
    """Whether `check` comes true within `seconds`, looked at every 10 ms."""
    for _ in range(int(seconds / 0.01)):
        if check():
            return True
        await asyncio.sleep(0.01)
    return check()


async def test_returned_while_a_download_from_before_goes_on_its_models_on_disk_are_loaded_at_once():
    """Found in review: a return started no pass while one from before still ran — a download, which
    may take hours — so the host served nothing it had on disk until that download ended. The
    download goes on beside; what is on disk is loaded at once."""
    machine = Machine(available={"a"})
    work = machine.app.state.work
    await machine.hold(["a"], "pinned")
    machine.engine.pull_delay_s = 0.4  # b's download: three frames, a little over a second
    await machine.call("PUT", {"tags": ["a", "b"], "residency": "pinned"})
    assert await until(lambda: work.pulling is not None and work.pulling["tag"] == "b")
    answer = await machine.call("PUT", {"tags": ["a", "b"], "residency": "pinned", "out_of_service": True})
    assert answer.status_code == 200
    await work._giving_back
    assert machine.engine.resident == set() and work.pulling is not None, "given back; the download goes on"

    await machine.call("PUT", {"tags": ["a", "b"], "residency": "pinned"})  # returned to service

    assert await until(lambda: "a" in machine.engine.resident), "loaded at once, not after b's download"
    assert work.pulling is not None and work.pulling["tag"] == "b", "while b still downloads"
    await work._task
    assert machine.engine.pinned == {"a", "b"}, "and b loaded once it is on disk, as ever"


async def test_a_return_loads_what_is_on_disk_while_its_pass_downloads_what_is_not():
    """Found in review: the pass started on return waited for every load of the return before it
    fetched anything, losing the overlap of a load and the next download (D83)."""
    machine = Machine(available={"a"})
    work = machine.app.state.work
    await machine.hold(["a"], "pinned")
    await out_of_service(machine, ["a", "b"])  # b added while out: nothing fetched
    machine.engine.load_delay_s = machine.engine.pull_delay_s = 0.3

    await machine.call("PUT", {"tags": ["a", "b"], "residency": "pinned"})  # returned to service
    await work._returning
    await work._task

    assert machine.engine.both_at_once, "a loaded while b downloaded"
    assert machine.engine.pinned == {"a", "b"} and pulled(machine.engine) == ["b"]


async def test_a_second_return_while_the_first_is_still_at_work_waits_for_it_and_ends_with_it():
    """Found in review: out and back again while a return was still at work started a second beside
    it, and lost the first — which then ran on after the agent closed."""
    from gpm_agent.models import ModelWork

    class Engine:
        name = "fake"

        def __init__(self):
            self.loaded = set()

        async def describe(self, client):
            return {"answers": True, "models_on_disk": [{"tag": "a", "size_bytes": 1}],
                    "models_loaded": sorted(self.loaded)}

        async def hold(self, client, tag, *, pinned):
            (self.loaded.add if pinned else self.loaded.discard)(tag)

        async def unload(self, client, tag):
            self.loaded.discard(tag)
            return {"unloaded": True}

    gate = asyncio.Event()
    gate.set()

    async def keeper():  # the engine's keeper, slow to look this time
        await gate.wait()

    body = {"tags": ["a"], "residency": "pinned"}
    work = ModelWork(Engine(), None, free_disk_bytes=lambda: 10**12, min_free_disk_gb=0, allow_delete=True,
                     before_pass=keeper)
    await work.apply(body)
    await work._task
    await work.apply({**body, "out_of_service": True})
    await work._giving_back
    gate.clear()
    await work.apply(body)  # returned: its return waits on the keeper
    first = work._returning
    await work.apply({**body, "out_of_service": True})
    await work.apply(body)  # and returned again while the first is still at work
    assert work._returning is not first and not first.done()

    await work.aclose()

    assert first.done(), "closed with the return that waited for it"


async def test_a_set_sent_to_an_agent_with_no_key_is_none_and_says_why(monkeypatch):
    """Found in review: with no key the answer was not a pair, and `hold` raised where it answered None."""
    monkeypatch.delenv("GPM_TEST_NO_SUCH_KEY", raising=False)
    keyless = AgentConfig(url="http://127.0.0.1:8095", bearer_env="GPM_TEST_NO_SUCH_KEY")
    assert await agents.hold(keyless, ["a"], "pinned") is None
    models, refused = await agents.hold_answer(keyless, ["a"], "pinned")
    assert models is None and "GPM_TEST_NO_SUCH_KEY is not set" in refused


async def test_a_load_under_way_when_the_word_arrives_is_given_back_with_the_rest():
    """Found in review: the pass's second load ran outside the one load in flight that the give-back
    waits for, so a model it was loading as the host was taken out stayed loaded until the next pass."""
    machine = Machine(available={"a", "b"})
    work = machine.app.state.work
    machine.engine.load_delay_s = 1.0  # long enough that b's load is surely still under way at the word
    await machine.call("PUT", {"tags": ["a", "b"], "residency": "pinned"})
    # a loaded first, beside nothing to download; b then loaded by the pass's second loop.
    assert await until(lambda: "a" in machine.engine.resident and machine.engine.loading_now == 1, 3.0)
    machine.engine.load_delay_s = 0.0  # b's load keeps its second; the unloads after it take none

    await machine.call("PUT", {"tags": ["a", "b"], "residency": "pinned", "out_of_service": True})
    assert machine.engine.loading_now == 1, "the word arrived while b was loading"
    await work._giving_back
    await work._task

    assert machine.engine.resident == set() and machine.engine.pinned == set(), "b too, not at the next pass"
    assert work.left_loaded == {}


async def test_nothing_loaded_is_not_memory_given_back_until_a_give_back_has_run():
    """Found in review: the answer to the word came before the give-back ran, so an engine still
    starting — a vLLM, holding the card before it says it serves anything — read as given back."""
    from gpm_agent.models import ModelWork

    class Starting:
        name = "vllm"

        def __init__(self):
            self.stop = asyncio.Event()

        async def describe(self, client):
            return {"answers": False, "models_on_disk": [{"tag": "a", "size_bytes": 1}], "models_loaded": []}

        async def keep_only(self, client, tags):
            await self.stop.wait()

    engine = Starting()
    work = ModelWork(engine, None, free_disk_bytes=lambda: 10**12, min_free_disk_gb=0, allow_delete=True)
    first = await work.apply({"tags": ["a"], "residency": "pinned", "out_of_service": True})
    assert first["given_back"] is False
    said = agents.memory_out_of_service(AGENT, AgentView(True, facts=FACTS, models=first))
    assert said["memory"] == "giving_back" and "giving its models' memory back" in said["detail"]

    engine.stop.set()
    await work._giving_back
    again = await work.apply({"tags": ["a"], "residency": "pinned", "out_of_service": True})
    assert again["given_back"] is True
    assert agents.memory_out_of_service(AGENT, AgentView(True, facts=FACTS, models=again))["memory"] == "given_back"
    returned = await work.apply({"tags": ["a"], "residency": "pinned"})
    assert "given_back" not in returned, "said only out of service"
    await work.aclose()


# --- where its memory stands, as the pool says it (pure) ---

AGENT = AgentConfig(url="http://127.0.0.1:8095", bearer_env="K")
#: What an agent that knows out of service's word says of it at every look (D306).
FACTS = {"out_of_service": True}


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
    by_its_facts = agents.memory_out_of_service(AGENT, AgentView(True, facts={}, models=report()))
    assert by_its_facts["memory"] == "kept" and "upgrade gpm-agent" in by_its_facts["detail"]
    # Upgraded since it last answered a set, which said nothing of the word: its facts say it knows it.
    upgraded = agents.memory_out_of_service(AGENT, AgentView(True, facts={"out_of_service": False}, models={"models": []}),
                                            waiting="waiting for the 1 request on it to finish")
    assert upgraded["memory"] == "waiting"
    assert agents.memory_out_of_service(None, None)["memory"] == "kept"
    hands_off = AgentConfig(url="http://127.0.0.1:8095", bearer_env="K", manage_models=False)
    assert "manage_models: false" in agents.memory_out_of_service(hands_off, AgentView(True))["detail"]
    held = agents.memory_out_of_service(AGENT, AgentView(True), held_for_cards="its cards cannot be read")
    assert held["memory"] == "kept" and "its cards cannot be read" in held["detail"]
    # An engine that could not be stopped yet — a vLLM still starting, its model not served yet — is
    # not memory given back, nor kept: being given back, and why it is not yet.
    starting = agents.memory_out_of_service(AGENT, AgentView(True, models=report(
        models=[{"tag": "a", "loaded": False}], given_back=False,
        left_loaded={"a": "vllm is being started; it is stopped once that is done"})))
    assert starting["memory"] == "giving_back" and "being started" in starting["detail"] and starting["loaded"] == ["a"]
    # One that cannot be stopped at all — a vLLM its owner runs — is kept, with why.
    owners = agents.memory_out_of_service(AGENT, AgentView(True, models=report(
        models=[{"tag": "a", "loaded": True}], given_back=True, left_loaded={"a": "the machine's owner runs vLLM here"})))
    assert owners["memory"] == "kept" and "owner runs vLLM" in owners["detail"] and owners["loaded"] == ["a"]
    # Some unloading, one kept: each said as it is.
    both = agents.memory_out_of_service(AGENT, AgentView(True, models=report(
        models=[{"tag": "a", "loaded": True}, {"tag": "b", "loaded": True}], left_loaded={"b": "held for ever"})))
    assert both["memory"] == "giving_back" and both["detail"] == "its agent is unloading a; its agent could not unload b: held for ever"
    # One of the pool's that left the set, still loaded, counts too.
    outside = agents.memory_out_of_service(AGENT, AgentView(True, models=report(left_loaded={"old": "still loaded"})))
    assert outside["memory"] == "giving_back" and outside["loaded"] == ["old"]


async def test_an_engine_that_cannot_be_stopped_yet_is_said_left_loaded_though_nothing_is_loaded():
    """A vLLM whose start is under way refuses the stop for now: said, with why, and not given back yet
    — nor kept, which would say nothing will unload it."""
    from gpm_agent.engines import EngineBusy
    from gpm_agent.models import ModelWork

    class Starting:
        name = "vllm"

        def __init__(self):
            self.stopped = False

        async def describe(self, client):
            return {"answers": False, "models_on_disk": [{"tag": "a", "size_bytes": 1}], "models_loaded": []}

        async def keep_only(self, client, tags):
            if not self.stopped:
                raise EngineBusy("vllm is being started or switched; it is stopped once that is done")

    engine = Starting()
    work = ModelWork(engine, None, free_disk_bytes=lambda: 10**12, min_free_disk_gb=0, allow_delete=True)
    await work.apply({"tags": ["a"], "residency": "pinned", "out_of_service": True})
    await work._giving_back
    assert work.left_loaded == {"a": "vllm is being started or switched; it is stopped once that is done"}
    said = await work.snapshot()
    assert said["given_back"] is False
    assert agents.memory_out_of_service(AGENT, AgentView(True, facts=FACTS, models=said))["memory"] == "giving_back"
    engine.stopped = True
    await work.apply({"tags": ["a"], "residency": "pinned", "out_of_service": True})
    await work._giving_back
    assert work.left_loaded == {} and (await work.snapshot())["given_back"] is True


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
            for task in (work._returning, work._task, work._giving_back):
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


def given_back(pool):
    """Take the host out of service and let its agent give its memory back."""
    pool.a_pass()
    pool.a_pass()
    pool.service(disabled=True)
    pool.a_pass()
    time.sleep(0.15)
    pool.router_counts(busy=0)
    pool.a_pass()
    pool.a_pass()
    assert pool.engine.resident == set() and pool.memory()["memory"] == "given_back"


def test_a_returned_host_left_out_is_seen_from_its_agents_answer_by_a_supervisor_that_restarted(pool):
    """Found in review: whether the agent still keeps it out lived only in the supervisor's memory. The
    agent says it at every look, so a supervisor restarted meanwhile sees it too."""
    given_back(pool)
    pool.supervisor._engine_unsettled = lambda host: "its agent has not said which engine it runs"
    pool.service(disabled=False)
    # A supervisor started afresh knows nothing of the host but what its agent says.
    pool.host.agent, pool.host.agent_left_out, pool.host.memory = None, False, None

    pool.a_pass()

    memory = pool.memory()
    assert memory["memory"] == "left_out" and "its agent has not said which engine it runs" in memory["detail"]


def restart_agent(pool, tmp_path):
    """The machine's agent restarted: a new one over the same engine, reading the same state file."""
    pool.agent = create_app(Settings(key_hash=fingerprint(AGENT_KEY)), probes=probes("Linux", "x86_64"),
                            engine_transport=httpx.ASGITransport(app=pool.engine.app),
                            state_path=tmp_path / "agent.state.json")
    pool.supervisor._agent_transport = httpx.ASGITransport(app=pool.agent)


def agent_status(pool):
    status = pool.http.get("/pool/status").json()
    return next(h for h in status["hosts"] if h["host_id"] == "mac")["agent"]


def no_room(work):
    """A state file that cannot be written — a full disk — until the returned function is called."""
    writes = work._write_state

    def full():
        raise OSError(28, "No space left on device", str(work.state_path))

    work._write_state = full

    def room_again():
        work._write_state = writes

    return room_again


def test_a_host_returns_though_its_agent_cannot_write_its_state_file_and_says_so_until_it_can(pool, tmp_path):
    """The owner: "it needs to be fault tolerant… if i pull it back to the pool… it should start". A full
    disk does not keep a host out of service: the return is taken, said, and written once it can be."""
    given_back(pool)
    work = pool.agent.state.work
    room_again = no_room(work)
    pool.service(disabled=False)

    pool.a_pass()

    assert work.out_of_service is False and pool.engine.pinned == {"small:4b", "big:27b"}, "returned all the same"
    assert pool.memory() is None
    said = agent_status(pool)["state_not_written"]
    assert "No space left on device" in said and "in service all the same" in said
    file = tmp_path / "agent.state.ollama.json"
    assert json.loads(file.read_text())["out_of_service"] is True, "the file still says the word before"

    room_again()  # written at the next set
    pool.a_pass()
    assert agent_status(pool)["state_not_written"] is None
    assert "out_of_service" not in json.loads(file.read_text())


def test_an_agent_restarted_on_a_state_file_left_out_of_service_is_returned_by_the_pools_next_set(pool, tmp_path):
    """The file's older word, read by an agent restarted before it could be written, is corrected by the
    pool's next set — the word is sent at every pass."""
    given_back(pool)
    no_room(pool.agent.state.work)
    pool.service(disabled=False)
    pool.a_pass()
    assert pool.engine.pinned == {"small:4b", "big:27b"}

    restart_agent(pool, tmp_path)
    assert pool.agent.state.work.out_of_service is True, "the word the file still holds"
    pool.a_pass()

    assert pool.agent.state.work.out_of_service is False and pool.memory() is None
    assert pool.engine.pinned == {"small:4b", "big:27b"}
    assert "out_of_service" not in json.loads((tmp_path / "agent.state.ollama.json").read_text())


def test_an_agent_that_cannot_write_its_state_file_out_of_service_gives_its_memory_back_and_says_so(pool):
    pool.a_pass()
    pool.a_pass()
    work = pool.agent.state.work
    no_room(work)
    pool.service(disabled=True)
    pool.a_pass()
    time.sleep(0.15)
    pool.router_counts(busy=0)
    pool.a_pass()
    pool.a_pass()

    assert work.out_of_service is True and pool.engine.resident == set()
    memory = pool.memory()
    assert memory["memory"] == "given_back" and "No space left on device" in memory["detail"]
    assert "out of service all the same" in memory["detail"]


def test_an_agent_restarted_out_of_service_is_not_said_again_once_its_memory_is_given_back(pool, tmp_path):
    """Found in review: an agent restarted while out reads the word from its file and gives its memory
    back again — said once more as being given back, then given back, though nothing changed. The
    decision log is told where it ends, once (D306 (5))."""
    given_back(pool)
    said = len(pool.said())
    restart_agent(pool, tmp_path)
    assert pool.agent.state.work.out_of_service is True

    pool.a_pass()
    pool.a_pass()

    assert pool.memory()["memory"] == "given_back" and len(pool.said()) == said


class OlderAgent(httpx.AsyncBaseTransport):
    """An agent older than out of service's word, in front of today's: it says nothing of the word,
    and takes a set said out of service for one in service — as gpm-agent 0.59.0 does."""

    def __init__(self, inner):
        self.inner, self.sets = inner, []

    async def handle_async_request(self, request):
        if request.method == "PUT" and request.url.path.endswith("/models"):
            body = json.loads(request.content)
            self.sets.append(dict(body))
            body.pop("out_of_service", None)
            headers = {k: v for k, v in request.headers.items() if k.lower() != "content-length"}
            request = httpx.Request("PUT", request.url, headers=headers, json=body)
        response = await self.inner.handle_async_request(request)
        content = await response.aread()
        try:
            said = json.loads(content)
        except ValueError:
            return httpx.Response(response.status_code, content=content)
        if isinstance(said, dict):
            for word in ("out_of_service", "given_back", "left_loaded"):
                said.pop(word, None)
        return httpx.Response(response.status_code, json=said)


def test_an_agent_older_than_the_word_is_sent_nothing_while_its_host_is_out(pool):
    """Found in review: an older agent takes the set said out of service for one in service — it would
    fetch what was added, load what is pinned, and delete what left (D289) — so, as before the word,
    it is sent nothing while its host is out, and said kept, with what to do."""
    older = OlderAgent(pool.supervisor._agent_transport)
    pool.supervisor._agent_transport = older
    pool.a_pass()
    pool.a_pass()
    sent = len(older.sets)
    assert sent == 2 and pool.engine.resident == {"small:4b", "big:27b"}

    pool.service(disabled=True)
    pool.a_pass()
    time.sleep(0.15)
    pool.router_counts(busy=0)
    for _ in range(3):
        pool.a_pass()

    assert len(older.sets) == sent, "sent nothing while out"
    memory = pool.memory()
    assert memory["memory"] == "kept" and "upgrade gpm-agent there" in memory["detail"]
    assert memory["loaded"] == ["big:27b", "small:4b"]
    assert pool.engine.resident == {"small:4b", "big:27b"}, "what it held, it holds"

    pool.service(disabled=False)
    pool.a_pass()
    assert len(older.sets) == sent + 1 and "out_of_service" not in older.sets[-1], "sent its set again on return"
    assert pool.memory() is None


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
