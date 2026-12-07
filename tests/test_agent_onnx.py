"""The host agent's `onnx` engine (S15, D179): it fetches an ONNX build from the hub, runs the pool's
own server on loopback with every build it holds, and reports what is loaded and why not.

The server is the real one, run with this test's own Python — which has ONNX Runtime — as an owner
would name it (`engine_binary`); the hub is a stand-in serving a real model file.
"""

import asyncio
import hashlib
import json
import socket
import sys

import httpx
import pytest

pytest.importorskip("onnxruntime")
onnx = pytest.importorskip("onnx")

from gpm_agent import onnx_install  # noqa: E402
from gpm_agent.models import ModelWork, Refused  # noqa: E402
from gpm_agent.onnx_engine import OnnxFacts, build_of  # noqa: E402
from gpm_agent.settings import Settings  # noqa: E402
from onnx import TensorProto, helper  # noqa: E402

DOUBLER, ADDER = "owner/doubler/model.onnx", "owner/adder/model.onnx"


def model_bytes(op: str) -> bytes:
    nodes = [helper.make_node(op, ["t", "t"], ["v"])]
    graph = helper.make_graph(nodes, op, [helper.make_tensor_value_info("t", TensorProto.FLOAT, ["N", 2])],
                              [helper.make_tensor_value_info("v", TensorProto.FLOAT, ["N", 2])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    return model.SerializeToString()


FILES = {"owner/doubler": {"model.onnx": model_bytes("Add")}, "owner/adder": {"model.onnx": model_bytes("Mul")},
         # The layout most hub exports use: the file in a folder (D205).
         "owner/nested": {"onnx/model.onnx": model_bytes("Add"), "README.md": b"x"}}
SPEC = {"engine": "onnx", "spec": {"inputs": {"t": {"as": "tensor", "input": "t"}},
                                   "outputs": {"v": {"as": "vector", "output": "v"}}}, "max_batch": 4}


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def hub() -> httpx.MockTransport:
    def answer(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        for repo, files in FILES.items():
            if path == f"/api/models/{repo}/tree/main":
                return httpx.Response(200, json=[{"type": "file", "path": n, "size": len(b)} for n, b in files.items()])
            if path.startswith(f"/{repo}/resolve/main/"):
                body = files.get(path.split("/resolve/main/", 1)[1])
                return httpx.Response(200, content=body) if body is not None else httpx.Response(404)
        return httpx.Response(404)

    return httpx.MockTransport(answer)


@pytest.fixture
def machine(tmp_path):
    settings = Settings(key_hash="x", engine="onnx", engine_url=f"http://127.0.0.1:{free_port()}",
                        models_path=str(tmp_path / "models"), engine_binary=sys.executable)
    settings.check()
    engine = OnnxFacts(settings, hub_transport=hub())
    yield engine
    asyncio.run(engine._stop())


def client(engine: OnnxFacts) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=engine.settings.engine_url, timeout=30)


async def fetched(engine, *tags):
    async with client(engine) as c:
        for tag in tags:
            async for _ in engine.pull(c, tag):
                pass


async def ask(engine, tag, values):
    async with client(engine) as c:
        answer = await c.post("/v1/predict", json={"model": tag, "inputs": {"t": values}})
    return answer.json()


def test_a_build_is_fetched_served_and_reported_loaded(machine):
    async def scenario():
        await fetched(machine, DOUBLER)
        machine.set_specs({DOUBLER: OnnxFacts.checked_spec(DOUBLER, SPEC)})
        async with client(machine) as c:
            await machine.hold(c, DOUBLER, pinned=True)
            facts = await machine.describe(c)
        assert facts["answers"] and facts["models_loaded"] == [DOUBLER]
        assert [m["tag"] for m in facts["models_on_disk"]] == [DOUBLER]
        assert (await ask(machine, DOUBLER, [1.5, 2]))["outputs"] == {"v": [3.0, 4.0]}

    asyncio.run(scenario())


def test_one_server_holds_every_build_and_is_started_again_when_the_set_changes(machine):
    async def scenario():
        await fetched(machine, DOUBLER, ADDER)
        machine.set_specs({tag: OnnxFacts.checked_spec(tag, SPEC) for tag in (DOUBLER, ADDER)})
        async with client(machine) as c:
            await machine.hold(c, DOUBLER, pinned=True)
            both = machine._current()
            # Found in review: one start per build reloaded every earlier one. Every build the pool
            # declared and that is on disk is started at once.
            assert both["tags"] == sorted([DOUBLER, ADDER])
            await machine.hold(c, ADDER, pinned=True)
            assert machine._current()["pid"] == both["pid"], "nothing new to serve: not started again"
            assert sorted((await machine.describe(c))["models_loaded"]) == sorted([DOUBLER, ADDER])
            assert (await ask(machine, ADDER, [3, 4]))["outputs"] == {"v": [9.0, 16.0]}
            await machine.hold(c, ADDER, pinned=True)
            assert machine._current()["pid"] == both["pid"], "the same set: the same server"
            await machine.keep_only(c, [ADDER])
            assert machine._current()["tags"] == [ADDER]
            await machine.keep_only(c, [])
            assert machine._current() is None, "nothing to serve: stopped"

    asyncio.run(scenario())


def test_a_build_that_does_not_match_its_declarations_is_that_builds_failure(machine):
    async def scenario():
        await fetched(machine, DOUBLER)
        wrong = {**SPEC, "spec": {"inputs": {"t": {"as": "tensor", "input": "x"}}, "outputs": SPEC["spec"]["outputs"]}}
        machine.set_specs({DOUBLER: OnnxFacts.checked_spec(DOUBLER, wrong)})
        async with client(machine) as c:
            with pytest.raises(Exception, match="names 'x', which the file has not"):
                await machine.hold(c, DOUBLER, pinned=True)
            facts = await machine.describe(c)
        assert facts["models_loaded"] == [] and "'x'" in facts["models_failed"][DOUBLER]

    asyncio.run(scenario())


def test_nothing_runs_without_a_program_and_it_says_what_to_set(tmp_path):
    settings = Settings(key_hash="x", engine="onnx", engine_url=f"http://127.0.0.1:{free_port()}",
                        models_path=str(tmp_path / "models"))
    engine = OnnxFacts(settings, hub_transport=hub())

    async def scenario():
        await fetched(engine, DOUBLER)
        engine.set_specs({DOUBLER: OnnxFacts.checked_spec(DOUBLER, SPEC)})
        async with client(engine) as c:
            with pytest.raises(Exception, match="install_engines"):
                await engine.hold(c, DOUBLER, pinned=True)

    asyncio.run(scenario())


def test_an_uploaded_build_waits_for_the_pool_to_send_it(machine):
    tag = "upload/" + "c" * 64
    assert build_of(tag).uploaded

    async def scenario():
        async with client(machine) as c:
            with pytest.raises(Exception, match="has not arrived"):
                async for _ in machine.pull(c, tag):
                    pass

    asyncio.run(scenario())


@pytest.mark.parametrize("specs, said", [
    ({DOUBLER: {"engine": "container", "port": 1}}, "not an ONNX build"),
    ({DOUBLER: {**SPEC, "max_batch": 0}}, "max_batch"),
    ({DOUBLER: {**SPEC, "command": "rm -rf /"}}, "not an ONNX build"),
    ({ADDER: SPEC}, "not in the desired set"),
    ("not an object", "specs are an object"),
])
def test_declarations_the_agent_is_sent_are_checked_as_data(machine, specs, said):
    work = ModelWork(machine, httpx.AsyncClient(base_url=machine.settings.engine_url),
                     free_disk_bytes=lambda: 10**12, min_free_disk_gb=1, allow_delete=False)

    async def scenario():
        with pytest.raises(Refused) as refused:
            await work.apply({"tags": [DOUBLER], "residency": "pinned", "specs": specs})
        assert refused.value.error == "bad_specs" and said in refused.value.detail

    asyncio.run(scenario())


def test_an_engine_without_declarations_refuses_them(tmp_path):
    from gpm_agent.engines import engine_facts

    ollama = engine_facts("ollama", Settings(key_hash="x", engine="ollama"))
    work = ModelWork(ollama, httpx.AsyncClient(base_url="http://127.0.0.1:1"),
                     free_disk_bytes=lambda: 10**12, min_free_disk_gb=1, allow_delete=False)

    async def scenario():
        with pytest.raises(Refused) as refused:
            await work.apply({"tags": ["llama:7b"], "residency": "pinned", "specs": {"llama:7b": SPEC}})
        assert "takes no declarations" in refused.value.detail

    asyncio.run(scenario())


def test_the_registry_knows_the_onnx_engine():
    from gpm_agent.engines import engine_facts

    assert isinstance(engine_facts("onnx", Settings(key_hash="x", engine="onnx", engine_url="http://127.0.0.1:8190")), OnnxFacts)
    assert json.dumps(OnnxFacts.checked_spec(DOUBLER, SPEC))  # plain data, all the way down


def test_a_build_the_pool_sends_is_waited_for_never_pulled_and_never_a_failure(machine):
    """Found in review: a pull refused while the file travelled backed the build off for minutes."""
    tag = "upload/" + "d" * 64
    work = ModelWork(machine, httpx.AsyncClient(base_url=machine.settings.engine_url),
                     free_disk_bytes=lambda: 10**12, min_free_disk_gb=1, allow_delete=False)

    async def scenario():
        await work.apply({"tags": [tag], "residency": "pinned", "specs": {tag: SPEC}})
        await work._task
        return await work.snapshot()

    snapshot = asyncio.run(scenario())
    (model,) = snapshot["models"]
    assert model["tag"] == tag and not model["on_disk"] and model["error"] is None and model["attempts"] == 0


def test_a_released_build_is_not_brought_back_by_another_builds_hold(machine):
    """Found in the second review: holding one build re-added every declared build, released ones too."""
    async def scenario():
        await fetched(machine, DOUBLER, ADDER)
        machine.set_specs({tag: OnnxFacts.checked_spec(tag, SPEC) for tag in (DOUBLER, ADDER)})
        async with client(machine) as c:
            await machine.hold(c, DOUBLER, pinned=True)
            await machine.hold(c, ADDER, pinned=False)
            assert machine._current()["tags"] == [DOUBLER]
            await machine.hold(c, DOUBLER, pinned=True)
            assert machine._current()["tags"] == [DOUBLER], "released, and stays released"
            await machine.hold(c, ADDER, pinned=True)
            assert machine._current()["tags"] == sorted([DOUBLER, ADDER]), "held again when the pool holds it"

    asyncio.run(scenario())


def test_out_of_service_the_server_is_stopped_its_builds_kept_and_served_again_on_return(machine):
    """D2ii: the ONNX server holds every build it was started with, so out of service it stops, and
    nothing it would start again names one until the pool returns the host."""
    async def scenario():
        await fetched(machine, DOUBLER)
        body = {"tags": [DOUBLER], "residency": "pinned", "specs": {DOUBLER: SPEC}}
        async with client(machine) as c:
            work = ModelWork(machine, c, free_disk_bytes=lambda: 10**12, min_free_disk_gb=0, allow_delete=True)
            await work.apply(body)
            await work._task
            assert (await machine.describe(c))["models_loaded"] == [DOUBLER]

            await work.apply({**body, "out_of_service": True})
            await work._giving_back
            out = await machine.describe(c)
            assert machine._current() is None and machine._plan() == {}, "stopped, and nothing to start"
            assert not out["answers"] and [m["tag"] for m in out["models_on_disk"]] == [DOUBLER]

            await work.apply(body)  # returned to service
            await work._task
            assert (await machine.describe(c))["models_loaded"] == [DOUBLER]
            await work.aclose()
        assert (await ask(machine, DOUBLER, [1.5, 2]))["outputs"] == {"v": [3.0, 4.0]}

    asyncio.run(scenario())


def test_out_of_service_a_server_that_dies_before_the_give_back_is_not_started_again_by_its_keeper(machine, tmp_path):
    """Between the word and the give-back, the builds the server was held with are still wanted: a
    server that dies then is not started again with them by its keeper, which starts it from its plan."""
    from gpm_agent.onnx_engine import InstalledServer
    from gpm_agent.platform import Ran

    # An installed version's interpreter: this test's own Python, which has ONNX Runtime.
    program = onnx_install.program_in(tmp_path / "versions" / "1.0")
    program.parent.mkdir(parents=True)
    program.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    program.chmod(0o755)

    async def imports(argv, **_):
        return Ran(0, "")

    async def scenario():
        await fetched(machine, DOUBLER)
        machine.set_specs({DOUBLER: OnnxFacts.checked_spec(DOUBLER, SPEC)})
        async with client(machine) as c:
            await machine.hold(c, DOUBLER, pinned=True)
            pid = machine._current()["pid"]
            machine.set_out_of_service(True)  # the word, as the model work tells the engine when it arrives
            machine._process.kill()
            machine._process.wait()

            said = await InstalledServer(machine, c, run=imports).start(program, "1.0", 30)

            assert machine._current()["pid"] == pid and not (await machine.describe(c))["answers"], "nothing started"
            assert said is None, said
            assert machine._wanted == {DOUBLER}, "still wanted: the give-back has not run"

    asyncio.run(scenario())


def test_a_file_in_a_folder_of_its_repository_is_fetched_and_served(machine):
    """Most ONNX exports on the hub keep the file under `onnx/` (D205)."""
    tag = "owner/nested/onnx/model.onnx"
    build = build_of(tag)
    assert (build.repo, build.file) == ("owner/nested", "onnx/model.onnx")

    async def scenario():
        await fetched(machine, tag)
        machine.set_specs({tag: OnnxFacts.checked_spec(tag, SPEC)})
        async with client(machine) as c:
            await machine.hold(c, tag, pinned=True)
            facts = await machine.describe(c)
        assert facts["models_loaded"] == [tag] and [m["tag"] for m in facts["models_on_disk"]] == [tag]
        assert (await ask(machine, tag, [1, 2]))["outputs"] == {"v": [2.0, 4.0]}

    asyncio.run(scenario())
    for refused in ("owner/nested/../x.onnx", "owner/nested/a__b/model.onnx", "owner/r/" + "f/" * 9 + "model.onnx"):
        with pytest.raises(Exception, match="not an ONNX build"):
            build_of(refused)


# --- an agent's upgrade reaches the server it starts (D221) ---


def test_a_versions_copy_of_the_server_is_made_the_agents_own_and_left_alone_when_it_is(tmp_path):
    from gpm_agent.onnx_install import made_current

    copy = tmp_path / "onnx_server.py"
    copy.write_bytes(b"# an older agent's server")
    digest = made_current(copy, b"# this agent's server")
    assert copy.read_bytes() == b"# this agent's server" and not list(tmp_path.glob("*.new"))
    assert digest == hashlib.sha256(b"# this agent's server").hexdigest()
    stamp = copy.stat().st_mtime_ns
    assert made_current(copy, b"# this agent's server") == digest
    assert copy.stat().st_mtime_ns == stamp, "the same: not written again"
    gone = tmp_path / "missing" / "onnx_server.py"
    gone.parent.mkdir()
    made_current(gone, b"# this agent's server")
    assert gone.read_bytes() == b"# this agent's server"


def test_a_running_server_started_from_another_server_file_is_started_again(machine):
    async def scenario():
        await fetched(machine, DOUBLER)
        machine.set_specs({DOUBLER: OnnxFacts.checked_spec(DOUBLER, SPEC)})
        async with client(machine) as c:
            await machine.hold(c, DOUBLER, pinned=True)
            first = machine._current()
            assert first["server"] == hashlib.sha256(onnx_install.server_source()).hexdigest()
            await machine.hold(c, DOUBLER, pinned=True)
            assert machine._current()["pid"] == first["pid"], "its own server: kept"
            older = {k: v for k, v in first.items() if k != "server"}  # an older agent's record says none
            machine._remember(older)
            await machine.hold(c, DOUBLER, pinned=True)
            assert machine._current()["pid"] != first["pid"], "an older agent's server: started again"
            assert (await ask(machine, DOUBLER, [1.5, 2]))["outputs"] == {"v": [3.0, 4.0]}

    asyncio.run(scenario())
