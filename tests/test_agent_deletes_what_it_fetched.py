"""A model the agent fetched itself is deleted once the pool no longer names it (D289).

The owner, 2026-12-06: "When i remove a model from UI, does the model file behind it is deleted? or
do i need to remove it manually? i want it automatically". The agent keeps a record of what it
fetched — pulled, or was sent by the pool — beside its settings, and deletes from that record alone:
a model on disk before the pool named it, or one the machine's owner fetched into the same store, is
listed as surplus and never touched. Never before the pool has said its set, nor before every set
has left it out for ten minutes, never one loaded or being fetched, never where the machine's owner
set `allow_delete: false`; and the pool's plan says what will be deleted, with its size, before it is.

Against the fake Ollama, stand-in hubs and the agent's own engines on the test's directory; nothing
reaches the network, needs a GPU, or deletes outside the test's own folder.
"""

from __future__ import annotations

import hashlib
import json
import textwrap

import httpx
import pytest
from fakes.fake_ollama import FakeOllama
from gpm_agent import modelhub
from gpm_agent import models as model_work
from gpm_agent.app import create_app
from gpm_agent.container_engine import ContainerFacts
from gpm_agent.engines import EngineRefused, VllmFacts
from gpm_agent.models import Desired, ModelWork
from gpm_agent.pytorch_engine import OWN_MARKER, PytorchFacts, checked_spec, directory_name
from gpm_agent.settings import Settings, fingerprint
from gpm_agent.whisper_cpp import WhisperCppFacts, build_of
from gpm_server.config import load_config
from gpm_server.configplan import MachineNow, plan_changes
from test_agent import AGENT_KEY, Machine, probes


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    """Delete as soon as a model leaves the set: the wait itself is pinned by its own test below."""
    monkeypatch.setattr(model_work, "DELETE_AFTER_S", 0.0)


def deleted(engine: FakeOllama) -> list[str]:
    """What the agent asked Ollama to delete, in order."""
    return [json.loads(body)["model"] for path, body, _ in engine.received if path == "/api/delete"]


async def settle(machine: Machine) -> None:
    """Let the pass the last answer started finish."""
    await machine.app.state.work._task


# --- Ollama, through the agent's own verbs ---


async def test_a_model_the_agent_pulled_is_deleted_through_ollama_once_the_pool_no_longer_names_it():
    machine = Machine()
    state = await machine.hold(["chat:4b"])
    assert machine.model(state, "chat:4b")["fetched_by_agent"] is True
    assert state["deletes_what_it_fetched"] is True

    await machine.hold(["chat:12b"])
    await settle(machine)

    assert "chat:4b" not in machine.engine.available and "chat:12b" in machine.engine.available
    assert deleted(machine.engine) == ["chat:4b"], "through Ollama's own delete, which keeps blobs another model uses"
    assert machine.app.state.work.fetched_by_agent == {"chat:12b"}
    assert (await machine.hold(["chat:12b"]))["surplus"] == []


async def test_a_model_the_agent_did_not_fetch_is_listed_and_never_deleted():
    """On disk before the pool named it — the machine's owner pulled it into the same store."""
    machine = Machine(available={"owners:7b"})
    state = await machine.hold(["owners:7b", "chat:4b"])
    assert machine.model(state, "owners:7b")["fetched_by_agent"] is False
    assert machine.model(state, "chat:4b")["fetched_by_agent"] is True

    await machine.hold(["chat:12b"])  # both leave the set
    state = await machine.hold(["chat:12b"])
    await settle(machine)

    assert deleted(machine.engine) == ["chat:4b"], "only the one the agent pulled"
    assert "owners:7b" in machine.engine.available
    assert state["surplus"] == [{"tag": "owners:7b", "size_bytes": 1, "loaded": False, "fetched_by_agent": False}]
    # The operator's button still deletes it, as before (D40).
    assert (await machine.call("DELETE", {"tag": "owners:7b"})).status_code == 200
    assert "owners:7b" not in machine.engine.available


async def test_a_model_in_use_or_held_by_the_owner_is_kept_until_nothing_holds_it_loaded():
    machine = Machine()
    await machine.hold(["chat:4b"])
    machine.engine.resident.add("chat:4b")  # serving a request
    machine.engine.pinned.add("chat:4b")  # and held for ever by the machine's owner (keep_alive -1)

    state = await machine.hold([])
    await settle(machine)
    assert "chat:4b" in machine.engine.available and deleted(machine.engine) == []
    assert state["surplus"][0]["loaded"] and state["surplus"][0]["fetched_by_agent"]

    machine.engine.resident.discard("chat:4b")  # the owner's Ollama let it go
    machine.engine.pinned.discard("chat:4b")
    await machine.hold([])
    await settle(machine)
    assert deleted(machine.engine) == ["chat:4b"] and "chat:4b" not in machine.engine.available


async def test_a_model_the_agent_pinned_is_released_first_and_deleted_once_unloaded():
    machine = Machine()
    await machine.hold(["chat:4b"], "pinned")
    assert machine.engine.pinned == {"chat:4b"}

    await machine.hold([], "pinned")
    await settle(machine)
    assert machine.engine.pinned == set(), "its pin released"
    assert "chat:4b" in machine.engine.available, "still loaded: kept"

    machine.engine.resident.discard("chat:4b")  # Ollama unloads it, its keep-alive over
    await machine.hold([], "pinned")
    await settle(machine)
    assert "chat:4b" not in machine.engine.available


async def test_where_the_owner_forbids_deleting_nothing_is_deleted_and_the_answer_says_so():
    machine = Machine(allow_delete=False)
    await machine.hold(["chat:4b"])
    await machine.hold([])
    state = await machine.hold([])
    await settle(machine)
    assert "chat:4b" in machine.engine.available and deleted(machine.engine) == []
    assert state["deletes_what_it_fetched"] is False
    assert state["surplus"] == [{"tag": "chat:4b", "size_bytes": 1, "loaded": False, "fetched_by_agent": True}]


async def test_the_record_survives_a_restart_and_nothing_is_deleted_before_the_pool_says_its_set(tmp_path):
    state_file = tmp_path / "agent.state.json"
    # Kept per engine, beside the settings (D214 (5)).
    engines_file = tmp_path / "agent.state.ollama.json"
    first = Machine(state_path=state_file)
    await first.hold(["chat:4b"])
    assert json.loads(engines_file.read_text())["fetched_by_agent"] == ["chat:4b"]

    restarted = Machine(engine=first.engine, state_path=state_file)  # a new agent process, same machine
    async with httpx.AsyncClient(transport=restarted.transport, base_url="http://agent") as http:
        assert (await http.get("/agent/v1/facts", headers={"Authorization": f"Bearer {AGENT_KEY}"})).status_code == 200
    assert restarted.app.state.work.fetched_by_agent == {"chat:4b"}
    assert "chat:4b" in first.engine.available, "the pool has said nothing yet: nothing is deleted"

    await restarted.hold(["chat:12b"])
    await settle(restarted)
    assert "chat:4b" not in first.engine.available
    assert json.loads(engines_file.read_text())["fetched_by_agent"] == ["chat:12b"]


async def test_a_model_pulled_before_the_record_existed_is_not_deleted(tmp_path):
    """An agent before 0.50.0 wrote its pins alone: what it pulled is not known, so it is kept."""
    state_file = tmp_path / "agent.state.json"
    state_file.write_text('{"pinned_by_agent": []}')
    machine = Machine(available={"chat:4b"}, state_path=state_file)
    await machine.hold([])
    await settle(machine)
    assert "chat:4b" in machine.engine.available


async def test_a_model_deleted_by_hand_is_forgotten_so_one_the_owner_pulls_again_is_theirs():
    machine = Machine()
    await machine.hold(["chat:4b"])
    machine.engine.available.discard("chat:4b")  # `ollama rm` by the machine's owner
    await machine.hold(["chat:12b"])
    await settle(machine)
    assert machine.app.state.work.fetched_by_agent == {"chat:12b"}

    machine.engine.available.add("chat:4b")  # `ollama pull` by the machine's owner
    await machine.hold(["chat:12b"])
    await settle(machine)
    assert "chat:4b" in machine.engine.available and deleted(machine.engine) == []


async def test_a_delete_the_engine_refuses_is_shown_with_the_model_and_tried_again(caplog):
    machine = Machine()
    await machine.hold(["chat:4b"])
    refusing = machine.engine.app.router.routes
    original = next(r for r in refusing if r.path == "/api/delete")
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    async def no(request):
        return JSONResponse({"error": "busy"}, status_code=500)

    refusing[refusing.index(original)] = Route("/api/delete", no, methods=["DELETE"])
    await machine.hold([])
    await settle(machine)
    await machine.hold([])
    state = await machine.hold([])
    await settle(machine)
    (left,) = state["surplus"]
    assert left["fetched_by_agent"] and "500" in left["delete_error"]
    assert sum("could not delete chat:4b" in r.getMessage() for r in caplog.records) == 1, "said once, not every pass"

    refusing[refusing.index(next(r for r in refusing if r.path == "/api/delete"))] = original
    await machine.hold([])
    await settle(machine)
    assert "chat:4b" not in machine.engine.available


# --- the guards, against a stand-in engine ---


class Engine:
    """An engine that keeps its record: what is on disk, loaded, loaded on any one of its servers
    (Ollama per card, D192) or starting (vLLM), as a test sets them."""

    name = "stand-in"
    fetches_without_engine = True
    loads_by_restart = False
    records_what_it_fetched = True

    def __init__(self, on_disk=(), **said):
        self.on_disk, self.said, self.deleted = set(on_disk), said, []

    async def describe(self, client):
        return {"answers": True, "models_on_disk": [{"tag": t, "size_bytes": 5} for t in sorted(self.on_disk)],
                "models_loaded": [], **self.said}

    async def pull(self, client, tag):
        self.on_disk.add(tag)
        yield 5, 5

    async def delete(self, client, tag):
        self.deleted.append(tag)
        self.on_disk.discard(tag)


def work_on(engine, **more):
    return ModelWork(engine, None, free_disk_bytes=lambda: None, min_free_disk_gb=0, allow_delete=True, **more)


@pytest.mark.parametrize("said", [{"models_loaded_anywhere": ["old"]}, {"models_loading": ["old"]}])
async def test_a_model_loaded_on_any_server_or_starting_is_kept(said):
    engine = Engine(**said)
    work = work_on(engine)
    await work.apply({"tags": ["old"], "residency": "on_demand"})
    await work._task
    await work.apply({"tags": [], "residency": "on_demand"})
    await work._task
    assert engine.deleted == [] and work.fetched_by_agent == {"old"}


async def test_a_model_being_pulled_is_never_deleted():
    engine = Engine(on_disk={"old"})
    work = work_on(engine)
    work.fetched_by_agent = {"old"}
    work.desired = work.desired.__class__(tags=("new",))
    work.pulling = {"tag": "old", "completed_bytes": 0, "total_bytes": None}
    await work._delete_what_left()
    assert engine.deleted == []
    work.pulling = None
    await work._delete_what_left()
    assert engine.deleted == ["old"]


async def test_an_engine_that_does_not_answer_says_nothing_of_its_disk_and_nothing_is_forgotten():
    engine = Engine(on_disk={"old"})
    engine.fetches_without_engine = False
    work = work_on(engine)
    work.fetched_by_agent = {"old"}
    await work._delete_what_left({"answers": False})
    assert work.fetched_by_agent == {"old"} and engine.deleted == []


async def test_a_model_this_agent_still_holds_pinned_is_not_deleted():
    """Released first (D272), deleted only in a later pass once the pin is gone."""
    engine = Engine(on_disk={"old"})
    work = work_on(engine)
    work.fetched_by_agent, work.pinned_by_agent = {"old"}, {"old"}
    work.desired = Desired(tags=("new",))
    await work._delete_what_left()
    assert engine.deleted == []
    work.pinned_by_agent = set()
    await work._delete_what_left()
    assert engine.deleted == ["old"]


async def test_nothing_is_deleted_while_one_of_the_servers_per_card_does_not_say_what_it_holds():
    """Ollama per card (D192): a silent server may hold the model, loaded for ever."""
    engine = Engine(on_disk={"old"}, copies=[{"answers": True}, {"answers": False}])
    work = work_on(engine)
    work.fetched_by_agent = {"old"}
    work.desired = Desired(tags=("new",))
    await work._delete_what_left()
    assert engine.deleted == [] and work.fetched_by_agent == {"old"}
    engine.said["copies"] = [{"answers": True}, {"answers": True}]
    await work._delete_what_left()
    assert engine.deleted == ["old"]


async def test_a_model_is_deleted_only_once_it_has_been_out_of_every_set_for_the_wait(monkeypatch):
    """A set that shrinks by no one's choice — a card probe failing, a change undone — and grows back
    within the wait deletes nothing; the wait starts again each time the set names it."""
    monkeypatch.setattr(model_work, "DELETE_AFTER_S", 600.0)
    now = [1000.0]
    engine = Engine()
    work = work_on(engine, clock=lambda: now[0])

    async def told(tags):
        await work.apply({"tags": tags, "residency": "on_demand"})
        await work._task
        return await work.snapshot()

    await told(["old"])
    assert work.fetched_by_agent == {"old"}
    state = await told([])
    assert engine.deleted == [] and state["deletes_after_s"] == 600.0
    assert state["surplus"][0]["delete_in_s"] == 600
    now[0] += 300
    await told(["old"])  # named again before its time: the wait ends
    await told([])  # and starts again from here
    now[0] += 599
    assert (await told([]))["surplus"][0]["delete_in_s"] == 1 and engine.deleted == []
    now[0] += 1
    await told([])
    assert engine.deleted == ["old"] and work.fetched_by_agent == set()


async def test_a_model_the_owner_fetched_while_the_pass_ran_is_not_pulled_or_recorded():
    """The pass found it missing; by the time its turn came the machine's owner had fetched it."""

    class OwnerPullsMeanwhile(Engine):
        looked = 0

        async def describe(self, client):
            self.looked += 1
            if self.looked == 2:
                self.on_disk.add("shared")  # `ollama pull shared`, by hand, during the pass
            return await super().describe(client)

        async def pull(self, client, tag):
            raise AssertionError("pulled what was already on disk")
            yield  # pragma: no cover

    engine = OwnerPullsMeanwhile()
    work = work_on(engine)
    work.desired = Desired(tags=("shared",))
    await work._work()  # one pass alone: its first look finds nothing, the second the owner's copy
    assert "shared" in engine.on_disk and work.fetched_by_agent == set() and work.errors == {}
    await work.apply({"tags": [], "residency": "on_demand"})
    await work._task
    assert engine.deleted == [], "the owner's, not the agent's"


@pytest.mark.parametrize("written", ['["chat:4b"]', '{"fetched_by_agent": "chat:4b"}', "{not json",
                                     '{"fetched_by_agent": ["../../etc", "http://x/y", "chat:4b"]}'])
def test_a_state_file_of_the_wrong_shape_vouches_for_nothing_but_plain_tags(tmp_path, written):
    state_file = tmp_path / "agent.state.json"
    state_file.write_text(written)
    work = work_on(Engine(), state_path=state_file)
    assert work.fetched_by_agent == ({"chat:4b"} if "../../etc" in written else set())
    assert work.pinned_by_agent == set()


class StoppedHalfway(Engine):
    """A removal that fails partway: the model no longer listed (not all there), files left."""

    def __init__(self, *args, fails=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.fails = fails

    async def delete(self, client, tag):
        self.deleted.append(tag)
        self.on_disk.discard(tag)
        if self.fails:
            self.fails -= 1
            raise EngineRefused(f"could not remove {tag} from disk: device busy")


async def test_a_removal_stopped_halfway_is_tried_again_though_the_model_is_no_longer_listed():
    engine = StoppedHalfway(on_disk={"old"})
    work = work_on(engine)
    work.fetched_by_agent = {"old"}
    work.desired = Desired(tags=("new",))
    await work._delete_what_left()
    assert work.fetched_by_agent == {"old"} and "device busy" in work.delete_errors["old"]
    await work._delete_what_left()  # not listed now, and still removed: what was left goes
    assert engine.deleted == ["old", "old"] and work.fetched_by_agent == set() and work.delete_errors == {}


async def test_a_removal_that_fails_again_on_a_model_no_longer_listed_is_forgotten_and_logged(caplog):
    engine = StoppedHalfway(on_disk={"old"}, fails=2)
    work = work_on(engine)
    work.fetched_by_agent = {"old"}
    work.desired = Desired(tags=("new",))
    await work._delete_what_left()
    await work._delete_what_left()
    assert work.fetched_by_agent == set() and work.delete_errors == {}
    assert any("could not finish deleting old" in r.getMessage() for r in caplog.records)
    await work._delete_what_left()
    assert engine.deleted == ["old", "old"], "not tried for ever"


def test_removing_a_build_takes_its_complete_marker_first(tmp_path, monkeypatch):
    """A removal cut short leaves a directory nothing reads as a whole model — not an engine
    starting, not the agent saying what is on disk."""
    directory = tmp_path / "models" / "org__old"
    directory.mkdir(parents=True)
    (directory / "model.safetensors").write_bytes(b"w" * 10)
    (directory / modelhub.COMPLETE_MARKER).write_text("10")
    assert modelhub.is_complete(directory)

    def cut_short(path, *args, **kwargs):
        raise OSError("device busy")

    monkeypatch.setattr(modelhub.shutil, "rmtree", cut_short)
    with pytest.raises(OSError):
        modelhub.remove(directory)
    assert directory.is_dir() and not modelhub.is_complete(directory)


# --- the engines that keep the record, and the two that do not ---


WHISPER_REPO = "someone/whisper-builds"
WHISPER_FILES = {"ggml-small.bin": b"s" * 3000, "ggml-base.bin": b"b" * 1000}


def whisper_hub() -> httpx.MockTransport:
    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"/api/models/{WHISPER_REPO}/tree/main":
            return httpx.Response(200, json=[{"type": "file", "path": n, "size": len(b)} for n, b in WHISPER_FILES.items()])
        name = request.url.path.split("/resolve/main/", 1)[-1]
        return httpx.Response(200, content=WHISPER_FILES[name]) if name in WHISPER_FILES else httpx.Response(404)

    return httpx.MockTransport(answer)


async def test_whisper_cpp_removes_the_build_it_fetched_and_leaves_one_put_there_by_hand(tmp_path):
    settings = Settings(key_hash="x", engine="whisper-cpp", engine_url="http://127.0.0.1:1",
                        models_path=str(tmp_path / "models"))
    engine = WhisperCppFacts(settings, hub_transport=whisper_hub())
    small, base = f"{WHISPER_REPO}/ggml-small.bin", f"{WHISPER_REPO}/ggml-base.bin"
    by_hand = tmp_path / "models" / build_of(f"{WHISPER_REPO}/ggml-large.bin").directory
    by_hand.mkdir(parents=True)
    (by_hand / "ggml-large.bin").write_bytes(b"l")
    (by_hand / modelhub.COMPLETE_MARKER).write_text("1")
    async with httpx.AsyncClient(base_url=settings.engine_url) as client:
        work = ModelWork(engine, client, free_disk_bytes=lambda: None, min_free_disk_gb=0, allow_delete=True)
        await work.apply({"tags": [small], "residency": "on_demand"})
        await work._task
        await work.apply({"tags": [base], "residency": "on_demand"})
        await work._task
    assert not (tmp_path / "models" / build_of(small).directory).exists()
    assert (tmp_path / "models" / build_of(base).directory).is_dir() and by_hand.is_dir()


class FetchingVllm(VllmFacts):
    """vLLM's own describe and delete over the test's directory; its fetch writes what the hub's would."""

    async def pull(self, client, tag):
        into = modelhub.directory_for(self._models_dir, tag)
        into.mkdir(parents=True, exist_ok=True)
        (into / "model.safetensors").write_bytes(b"w" * 2048)
        (into / modelhub.COMPLETE_MARKER).write_text("2048\n")
        yield 2048, 2048


async def test_vllm_removes_a_model_it_fetched_once_no_process_serves_it(tmp_path):
    serving: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": tag} for tag in serving]})
        return httpx.Response(200, json={"version": "0.11.0"})

    engine = FetchingVllm(type("S", (), {"models_path": str(tmp_path / "models")})())
    async with httpx.AsyncClient(transport=httpx.MockTransport(answer), base_url="http://engine") as client:
        work = ModelWork(engine, client, free_disk_bytes=lambda: None, min_free_disk_gb=0, allow_delete=True)
        await work.apply({"tags": ["org/old"], "residency": "pinned"})
        await work._task
        serving.append("org/old")  # the engine started with it
        await work.apply({"tags": ["org/new"], "residency": "pinned"})
        await work._task
        assert modelhub.directory_for(tmp_path / "models", "org/old").is_dir(), "still served: kept"
        serving.clear()  # started again without it
        await work.apply({"tags": ["org/new"], "residency": "pinned"})
        await work._task
    assert not modelhub.directory_for(tmp_path / "models", "org/old").exists()
    assert modelhub.directory_for(tmp_path / "models", "org/new").is_dir()


async def test_an_onnx_file_the_pool_sent_is_recorded_and_removed_once_its_build_leaves(tmp_path):
    body = b"an onnx file, as bytes"
    digest = hashlib.sha256(body).hexdigest()
    tag = f"upload/{digest}"
    spec = {"engine": "onnx", "spec": {"inputs": {"t": {"as": "tensor", "input": "t"}},
                                       "outputs": {"v": {"output": "v", "as": "tensor"}}}}
    app = create_app(Settings(key_hash=fingerprint(AGENT_KEY), engine="onnx", engine_url="http://127.0.0.1:1",
                              models_path=str(tmp_path / "models")), probes=probes("Linux", "x86_64"))
    headers = {"Authorization": f"Bearer {AGENT_KEY}"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://agent") as http:
        sent = await http.put("/agent/v1/model-file", content=body, headers={**headers, "X-GPM-SHA256": digest})
        assert sent.status_code == 200, sent.text
        assert app.state.work.fetched_by_agent == {tag}
        put = {"tags": [tag], "residency": "on_demand", "specs": {tag: spec}}
        assert (await http.put("/agent/v1/models", json=put, headers=headers)).status_code == 200
        await app.state.work._task
        assert (tmp_path / "models" / f"upload__{digest}").is_dir()
        assert (await http.put("/agent/v1/models", json={"tags": [], "residency": "on_demand"},
                               headers=headers)).status_code == 200
        await app.state.work._task
    assert not (tmp_path / "models" / f"upload__{digest}").exists()


async def test_a_file_the_pool_sends_that_is_on_disk_already_is_not_recorded(tmp_path):
    """Put there before — by another agent, or by hand: not this agent's to delete."""
    body = b"an onnx file, already here"
    digest = hashlib.sha256(body).hexdigest()
    headers = {"Authorization": f"Bearer {AGENT_KEY}"}

    def agent():
        return create_app(Settings(key_hash=fingerprint(AGENT_KEY), engine="onnx", engine_url="http://127.0.0.1:1",
                                   models_path=str(tmp_path / "models")), probes=probes("Linux", "x86_64"))

    first, second = agent(), agent()
    for app in (first, second):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://agent") as http:
            sent = await http.put("/agent/v1/model-file", content=body, headers={**headers, "X-GPM-SHA256": digest})
            assert sent.status_code == 200, sent.text
    assert first.state.work.fetched_by_agent == {f"upload/{digest}"}
    assert second.state.work.fetched_by_agent == set()


def test_pytorch_says_what_it_made_by_its_marker_and_removes_it_itself(tmp_path):
    settings = Settings(key_hash="x", engine="pytorch", engine_url="http://127.0.0.1:1",
                        models_path=str(tmp_path / "models"))
    spec = checked_spec("drawer", {"engine": "pytorch", "task": "text-to-image", "dtype": "float16", "weights": [
        {"hub": "owner/drawer", "revision": "0123456789abcdef0123456789abcdef01234567", "include": None, "role": "main"}]})
    engine = PytorchFacts(settings)
    engine.set_specs({"drawer": spec})
    work = work_on(engine)
    assert work._fetched("drawer") is False
    made = tmp_path / "models" / directory_name(spec)
    made.mkdir(parents=True)
    (made / OWN_MARKER).write_text("{}")
    assert work._fetched("drawer") is True, "its marker is its record (D216 (2))"
    assert work._deletes_what_it_fetched() is True
    assert not work._keeps_record(), "it removes its own directories itself, not through the record"
    assert ModelWork(engine, None, free_disk_bytes=lambda: None, min_free_disk_gb=0,
                     allow_delete=False)._deletes_what_it_fetched() is False


def test_a_container_build_is_not_deleted_on_its_own_and_the_answer_says_so():
    work = work_on(ContainerFacts(type("S", (), {"models_path": "/nowhere", "engine_url": "http://127.0.0.1:1"})()))
    assert work._deletes_what_it_fetched() is False and work._fetched("registry.example/a@sha256:" + "0" * 64) is None


async def test_a_failed_delete_from_the_system_is_kept_for_the_next_pass():
    class Refusing(Engine):
        async def delete(self, client, tag):
            raise EngineRefused("could not remove it from disk: permission denied")

    engine = Refusing(on_disk={"old"})
    work = work_on(engine)
    work.fetched_by_agent = {"old"}
    await work.apply({"tags": [], "residency": "on_demand"})
    await work._task
    assert work.fetched_by_agent == {"old"} and "permission denied" in work.delete_errors["old"]
    (left,) = (await work.snapshot())["surplus"]
    assert left["delete_error"] == work.delete_errors["old"]


# --- the plan says it before it happens ---

PLAN_YAML = textwrap.dedent("""
    pool: {name: p, model_set: [small, big, owners], models_per_host: declared}
    auth: {app_keys: ["gpma_x"], admin_keys: ["gpmx_x"]}
    catalog:
      small: {variants: [{tag: "small:4b", size_gb: 3.3}]}
      big: {variants: [{tag: "big:27b", size_gb: 17.0}]}
      owners: {variants: [{tag: "owners:7b", size_gb: 4.1}]}
    hosts:
      - id: mac
        kind: local
        models: [%s]
        transport: {type: http, base_url: "http://127.0.0.1:1"}
        agent: {url: "http://127.0.0.1:8095", bearer_env: K}%s
      - id: other
        kind: local
        models: [small, big, owners]
        transport: {type: http, base_url: "http://127.0.0.1:2"}
""")


def config_of(tmp_path, models, more=""):
    path = tmp_path / "pool.yaml"
    path.write_text(PLAN_YAML % (models, more))
    return load_config(path)


def holding(**said):
    """The agent's answer about the set it holds now: three models on disk."""
    return {"deletes_what_it_fetched": True, **said, "models": [
        {"tag": "small:4b", "on_disk": True, "size_bytes": 3_300_000_000, "fetched_by_agent": True},
        {"tag": "big:27b", "on_disk": True, "size_bytes": 17_000_000_000, "fetched_by_agent": True},
        {"tag": "owners:7b", "on_disk": True, "size_bytes": 4_100_000_000, "fetched_by_agent": False},
    ]}


def plan_for(tmp_path, before, after, models, allows_delete=True, more="", chosen_engine=None):
    machine = MachineNow(frozenset(), frozenset({"small:4b", "big:27b", "owners:7b"}), 100 * 10**9,
                         chosen_engine=chosen_engine, models=models, allows_delete=allows_delete)
    return {c.kind: c.detail for c in plan_changes(config_of(tmp_path, before), config_of(tmp_path, after, more),
                                                   machines={"mac": machine})}


def test_the_plan_lists_what_the_agent_will_delete_with_its_size_and_what_it_keeps(tmp_path):
    plan = plan_for(tmp_path, "small, big, owners", "small", holding())
    said = plan["agent_delete"]
    assert "its agent will delete ['big:27b'] (about 17.0 GB)" in said, said
    assert "['owners:7b'] was not downloaded by its agent, so it stays on the machine" in said, said
    assert "delete by hand" in said
    assert "deletes the files of one it downloaded itself" in plan["host_models"]


def test_the_plan_says_how_long_the_agent_waits_before_deleting(tmp_path):
    said = plan_for(tmp_path, "small, big", "small", holding(deletes_after_s=600.0))["agent_delete"]
    assert "each once it has been out of its set for 10 minutes and nothing holds it loaded" in said, said
    at_once = plan_for(tmp_path, "small, big", "small", holding(deletes_after_s=0))["agent_delete"]
    assert "each once nothing holds it loaded" in at_once, at_once


def test_the_plan_names_no_deletion_where_the_machine_runs_another_engine(tmp_path):
    """The pool sends such a machine no set until the two agree, so its agent deletes nothing."""
    assert "agent_delete" not in plan_for(tmp_path, "small, big", "small", holding(), chosen_engine="vllm")
    assert "agent_delete" in plan_for(tmp_path, "small, big", "small", holding(), chosen_engine="ollama")


def test_the_plan_names_nothing_to_delete_when_nothing_leaves(tmp_path):
    assert "agent_delete" not in plan_for(tmp_path, "small, big, owners", "small, big, owners", holding())


def test_the_plan_says_the_files_stay_where_the_owner_forbids_it_or_the_agent_is_older(tmp_path):
    forbidden = plan_for(tmp_path, "small, big", "small", holding(deletes_what_it_fetched=False), allows_delete=False)
    assert "files stay on the machine" in forbidden["agent_delete"] and "allow_delete: false" in forbidden["agent_delete"]
    older = {"models": holding()["models"]}  # an agent before 0.50.0 says neither
    said = plan_for(tmp_path, "small, big", "small", older)["agent_delete"]
    assert "older than gpm-agent 0.50.0" in said and "by hand" in said


def test_a_machine_taken_out_of_service_deletes_nothing_meanwhile(tmp_path):
    assert "agent_delete" not in plan_for(tmp_path, "small, big", "small", holding(), more="\n    disabled: true")


# --- end to end: the console's Take off, planned and then carried out ---


def test_taking_a_model_off_a_machine_plans_its_deletion_and_its_agent_deletes_it(tmp_path, monkeypatch):
    from fakes.harness import BackgroundLoop, ServerHandle
    from gpm_server.db import Database
    from gpm_server.supervisor import Supervisor
    from gpm_server.supervisor.control import create_control_app

    monkeypatch.setenv("GPM_TEST_AGENT_KEY", AGENT_KEY)
    path = tmp_path / "pool.yaml"
    path.write_text(textwrap.dedent(f"""
        pool: {{name: p, model_set: [small, big], models_per_host: declared, probe_interval_s: 3600}}
        auth: {{app_keys: ["gpma_x"], admin_keys: ["gpmx_admin"]}}
        catalog:
          small: {{variants: [{{tag: "small:4b", size_gb: 3.3}}]}}
          big: {{variants: [{{tag: "big:27b", size_gb: 17.0}}]}}
        hosts:
          - id: mac
            kind: local
            residency: on_demand
            models: [small, big]
            transport: {{type: http, base_url: "http://127.0.0.1:1"}}
            agent: {{url: "http://127.0.0.1:8095", bearer_env: GPM_TEST_AGENT_KEY}}
        request_log: {tmp_path / 'gpm.sqlite3'}
    """))
    engine = FakeOllama()
    engine.sizes["big:27b"] = 17_000_000_000
    agent = create_app(Settings(key_hash=fingerprint(AGENT_KEY)), probes=probes("Linux", "x86_64"),
                       engine_transport=httpx.ASGITransport(app=engine.app))
    loop, database = BackgroundLoop(), Database(tmp_path / "gpm.sqlite3")
    supervisor = Supervisor(load_config(path), database, config_path=str(path))
    supervisor._agent_transport = httpx.ASGITransport(app=agent)
    server = ServerHandle(create_control_app(supervisor, supervisor.config), loop)

    async def finished():
        await agent.state.work._task

    def a_pass():
        loop.run(supervisor._ask_agent(supervisor.hosts["mac"]))
        loop.run(finished())

    try:
        a_pass()  # the agent pulls both
        a_pass()  # and says so
        assert engine.available == {"small:4b", "big:27b"}
        with httpx.Client(base_url=server.base_url, headers={"Authorization": "Bearer gpmx_admin"}, timeout=30) as http:
            plan = http.put("/pool/config/hosts/mac/models", json={"models": ["small"], "plan_only": True}).json()
            said = [c["detail"] for c in plan["changes"] if c["kind"] == "agent_delete"]
            assert said and "its agent will delete ['big:27b'] (about 17.0 GB)" in said[0], plan
            assert http.put("/pool/config/hosts/mac/models", json={"models": ["small"]}).status_code == 200
        a_pass()
        assert engine.available == {"small:4b"}, "deleted once the pool's set no longer named it"
    finally:
        server.stop()
        loop.stop()
        database.close()


# --- a machine whose cards cannot be read for a while: its set does not narrow (D289) ---

CARDS = "NVIDIA RTX A6000, 49140\n"
DRIVER_FILE = "/proc/driver/nvidia/version"


class CardPool:
    """A supervisor and one machine's agent over the fake Ollama, the machine described by what its
    commands and files say — which a test changes between passes, as a driver fault would."""

    def __init__(self, tmp_path, monkeypatch, *, outputs, files):
        from fakes.harness import BackgroundLoop
        from gpm_server.db import Database

        monkeypatch.setenv("GPM_TEST_AGENT_KEY", AGENT_KEY)
        self.path = tmp_path / "pool.yaml"
        self.path.write_text(textwrap.dedent(f"""
            pool: {{name: p, model_set: [chat], models_per_host: declared, probe_interval_s: 3600}}
            auth: {{app_keys: ["gpma_x"], admin_keys: ["gpmx_admin"]}}
            catalog:
              chat: {{variants: [{{tag: "chat-cuda:8b", requires: [cuda]}}, {{tag: "chat:8b"}}]}}
            hosts:
              - id: box
                kind: local
                residency: on_demand
                models: [chat]
                transport: {{type: http, base_url: "http://127.0.0.1:1"}}
                agent: {{url: "http://127.0.0.1:8095", bearer_env: GPM_TEST_AGENT_KEY}}
            request_log: {tmp_path / 'gpm.sqlite3'}
        """))
        self.engine = FakeOllama()
        self.agent = create_app(Settings(key_hash=fingerprint(AGENT_KEY)),
                                probes=probes("Linux", "x86_64", outputs, files),
                                engine_transport=httpx.ASGITransport(app=self.engine.app))
        self.loop, self.database = BackgroundLoop(), Database(tmp_path / "gpm.sqlite3")
        self.supervisor = self.fresh_supervisor()

    def fresh_supervisor(self):
        from gpm_server.supervisor import Supervisor

        supervisor = Supervisor(load_config(self.path), self.database, config_path=str(self.path))
        supervisor._agent_transport = httpx.ASGITransport(app=self.agent)
        return supervisor

    def a_pass(self):
        self.loop.run(self.supervisor._ask_agent(self.supervisor.hosts["box"]))

        async def finished():
            task = self.agent.state.work._task
            if task is not None:
                await task

        self.loop.run(finished())

    def pulls(self):
        return sum(1 for path, _, _ in self.engine.received if path == "/api/pull")

    def close(self):
        self.loop.stop()
        self.database.close()


def test_a_machine_whose_cards_cannot_be_read_keeps_its_set_and_deletes_nothing(tmp_path, monkeypatch):
    """`nvidia-smi` fails during a driver fault and the agent says "no accelerator": taken for a
    change, the set would fall to the build without the cards and the agent delete the one it
    fetched for them once the wait is over (none, here)."""
    outputs, files = {"nvidia-smi": CARDS}, {DRIVER_FILE: "NVRM version: 580.0"}
    pool = CardPool(tmp_path, monkeypatch, outputs=outputs, files=files)
    try:
        pool.a_pass()
        pool.a_pass()
        host = pool.supervisor.hosts["box"]
        assert host.required_tags == {"chat-cuda:8b"} and pool.engine.available == {"chat-cuda:8b"}
        pulls = pool.pulls()

        del outputs["nvidia-smi"]  # the driver fault: nvidia-smi answers nothing
        for _ in range(3):
            pool.a_pass()
        assert host.agent.facts["capabilities"] == [] and host.agent.facts["cards_unread"] is True
        assert host.required_tags == {"chat-cuda:8b"}, "a platform found is not lost to an answer of none"
        assert host.agent.models is not None, "its set still sent, unchanged"
        assert pool.engine.available == {"chat-cuda:8b"} and pool.pulls() == pulls, "nothing deleted or fetched"

        # The supervisor restarted during the fault: no platform known to it, and none it can trust.
        pool.supervisor = pool.fresh_supervisor()
        for _ in range(2):
            pool.a_pass()
        restarted = pool.supervisor.hosts["box"]
        assert restarted.agent.models is None and restarted.held_for_cards, "no set sent while the cards are unread"
        assert pool.engine.available == {"chat-cuda:8b"} and pool.pulls() == pulls
        held = [e for e in pool.supervisor.events.recent(20) if e["kind"] == "set_held_for_cards"]
        assert len(held) == 1 and "cannot read the NVIDIA cards" in held[0]["summary"], held

        outputs["nvidia-smi"] = CARDS  # the driver back
        pool.a_pass()
        assert restarted.required_tags == {"chat-cuda:8b"} and restarted.agent.models is not None
        assert not restarted.held_for_cards and pool.engine.available == {"chat-cuda:8b"}
    finally:
        pool.close()


def test_a_machine_with_no_accelerator_from_the_start_is_given_the_build_without_one(tmp_path, monkeypatch):
    pool = CardPool(tmp_path, monkeypatch, outputs={}, files={})  # no nvidia-smi, no NVIDIA driver
    try:
        pool.a_pass()
        pool.a_pass()
        host = pool.supervisor.hosts["box"]
        assert host.agent.facts["cards_unread"] is False and not host.held_for_cards
        assert host.required_tags == {"chat:8b"} and pool.engine.available == {"chat:8b"}
    finally:
        pool.close()


def test_a_driver_on_a_machine_with_no_card_is_not_taken_for_unread_cards(tmp_path, monkeypatch):
    """NVIDIA's driver installed on a machine without a card — a cloud image on a machine without
    one: `nvidia-smi` fails from the start. Its agent never read a card there, so the machine has
    none, and is given the build without one, as before."""
    pool = CardPool(tmp_path, monkeypatch, outputs={}, files={DRIVER_FILE: "NVRM version: 580.0"})
    try:
        pool.a_pass()
        pool.a_pass()
        host = pool.supervisor.hosts["box"]
        assert host.agent.facts["cards_unread"] is False and not host.held_for_cards
        assert host.required_tags == {"chat:8b"} and pool.engine.available == {"chat:8b"}
    finally:
        pool.close()


def test_that_the_agent_has_read_cards_here_survives_its_restart(tmp_path):
    state_file = tmp_path / "agent.state.json"
    first = work_on(Engine(), state_path=state_file)
    assert first.cards_read is False
    first.note_cards_read()
    assert json.loads(state_file.read_text())["cards_read"] is True
    assert work_on(Engine(), state_path=state_file).cards_read is True


def test_a_platform_found_is_kept_through_answers_that_name_none_and_another_platform_is_added_to_it():
    """An older agent says nothing of unread cards; a machine's own answer of "none" after "cuda" is
    still taken for unknown. Another platform named is added to the one found, which only an answer
    that says its driver is gone gives up (D302, amending D289); a silent agent is as before."""
    from gpm_server.supervisor.agents import AgentView, effective_capabilities, platform_of

    cuda = frozenset({"cuda"})
    said = lambda found: AgentView(True, facts={"agent": {}, "capabilities": found})  # noqa: E731
    assert platform_of(said([]), cuda) == cuda and platform_of(said(None), cuda) == cuda
    assert platform_of(said(["rocm"]), cuda) == {"cuda", "rocm"}
    assert platform_of(AgentView(False, "silent"), cuda) is None
    assert platform_of(said([])) == frozenset(), "none found before: none it is"
    assert effective_capabilities(["fp8"], said([]), cuda) == {"fp8", "cuda"}
    assert effective_capabilities(["rocm"], said([]), cuda) == {"rocm"}, "a typed platform stands"

    # A 0.50.0 agent on Linux says outright that no driver is left whose cards it read: taken.
    linux = lambda found, unread: AgentView(True, facts={"agent": {}, "os": "Linux", "capabilities": found,  # noqa: E731
                                                          "cards_unread": unread})
    assert platform_of(linux([], False), cuda) == frozenset(), "the driver was removed"
    assert platform_of(linux([], True), cuda) == cuda, "a fault, not a change"
    assert platform_of(linux([], False), frozenset({"cuda", "rocm"})) == {"rocm"}, "NVIDIA's alone is said gone"
    assert platform_of(linux(["rocm"], False), cuda) == {"rocm"}, "gone, beside another platform named"
    windows = AgentView(True, facts={"agent": {}, "os": "Windows", "capabilities": None, "cards_unread": False})
    assert platform_of(windows, cuda) == cuda, "the flag is read on Linux only"


def test_the_plan_names_no_deletion_for_a_machine_whose_cards_cannot_be_read(tmp_path):
    machine = MachineNow(frozenset(), frozenset({"small:4b", "big:27b", "owners:7b"}), 100 * 10**9,
                         models=holding(), allows_delete=True, held_for_cards=True)
    plan = plan_changes(config_of(tmp_path, "small, big"), config_of(tmp_path, "small"), machines={"mac": machine})
    assert "agent_delete" not in {c.kind for c in plan}
