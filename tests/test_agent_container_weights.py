"""The agent fetching a container build's weights from the model hub (D208): the files the build's
patterns match, resumed where a transfer was cut, kept in a directory named for the build, and given
to its container read-only — or, on a rented machine that is the image, fetched beside its server
with Docker never touched. Against stand-ins for Docker and the hub."""

import asyncio
import json
import threading
from http.server import ThreadingHTTPServer

import httpx
import pytest
from gpm_agent import modelhub
from gpm_agent.container_engine import WEIGHTS_MOUNT, ContainerFacts, weights_directory
from gpm_agent.settings import Settings, SettingsError
from test_agent_container import IMAGE, FakeDocker, Predictor, engine_on, free_port

REPO = "owner/text-to-image"
FILES = {"model_index.json": b'{"a": 1}', "transformer/one.safetensors": b"x" * 3000,
         "transformer/two.safetensors": b"y" * 2000, "README.md": b"docs", "vae/v.safetensors": b"z" * 500}
WEIGHTS = {"hub": REPO, "include": ["model_index.json", "transformer/*"]}


class FakeHub:
    """The hub's listing and files, honouring a range; `cut_after` ends one response early without an
    error — what a signed link that expires mid-transfer does."""

    def __init__(self, cut_after=None):
        self.cut_after = cut_after
        self.ranges: list[str] = []

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.answer)

    def answer(self, request):
        path = request.url.path
        if path == f"/api/models/{REPO}/tree/main":
            return httpx.Response(200, json=[{"type": "file", "path": p, "size": len(b)} for p, b in FILES.items()])
        prefix = f"/{REPO}/resolve/main/"
        if path.startswith(prefix):
            body = FILES[path[len(prefix):]]
            asked = request.headers.get("range")
            self.ranges.append(asked or "")
            start = int(asked.split("=")[1].rstrip("-")) if asked else 0
            part = body[start:]
            if self.cut_after is not None:
                part, self.cut_after = part[:self.cut_after], None
            return httpx.Response(206 if asked else 200, content=part)
        return httpx.Response(404)


def spec(weights=WEIGHTS):
    return ContainerFacts.checked_spec(IMAGE, {"engine": "container", "port": 8080, "weights": weights})


def run(coroutine):
    return asyncio.run(coroutine)


@pytest.fixture
def docker():
    fake = FakeDocker(private={"registry.example/me/detector"})
    yield fake
    fake.close()


def with_hub(engine, hub, tmp_path):
    engine.hub_transport = hub.transport()
    engine.settings.models_path = str(tmp_path / "models")
    return engine


def test_a_builds_weights_are_fetched_from_the_hub_and_given_to_its_container_read_only(docker, tmp_path):
    engine = with_hub(engine_on(docker, tmp_path), FakeHub(), tmp_path)
    engine.set_specs({IMAGE: spec()})

    async def scenario():
        async with httpx.AsyncClient(base_url=engine.settings.engine_url, timeout=10) as client:
            before = await engine.describe(client)
            progress = [step async for step in engine.pull(client, IMAGE)]
            await engine.hold(client, IMAGE, pinned=True)
            return before, progress, await engine.describe(client)

    before, progress, after = run(scenario())
    directory = tmp_path / "models" / weights_directory(REPO, WEIGHTS["include"])
    assert sorted(str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file()) == \
        [".gpm-complete", "model_index.json", "transformer/one.safetensors", "transformer/two.safetensors"]
    assert progress[-1] == (1000 + 5008, 1000 + 5008), "the image, then its weights"
    host = docker.created[-1]["HostConfig"]
    assert host["Mounts"] == [{"Type": "bind", "Source": str(directory), "Target": WEIGHTS_MOUNT, "ReadOnly": True}]
    assert host["Binds"] == [] and host["Privileged"] is False and "no-new-privileges:true" in host["SecurityOpt"]
    assert docker.created[-1]["Env"] == ["GPM_WEIGHTS=/gpm/weights", "HF_HUB_OFFLINE=1"], "and nothing of the agent's"
    assert before["models_on_disk"] == [] and after["models_on_disk"] == [{"tag": IMAGE, "size_bytes": 1000 + 5008}]
    assert after["models_loaded"] == [IMAGE]


def test_a_transfer_cut_partway_is_resumed_where_it_stopped(docker, tmp_path):
    hub = FakeHub(cut_after=1200)
    engine = with_hub(engine_on(docker, tmp_path), hub, tmp_path)
    engine.set_specs({IMAGE: spec({"hub": REPO, "include": ["transformer/one.safetensors"]})})

    async def fetch():
        async with httpx.AsyncClient(base_url=engine.settings.engine_url, timeout=10) as client:
            return [step async for step in engine.pull(client, IMAGE)]

    with pytest.raises(Exception, match="stopped at 1200 of 3000 bytes"):
        run(fetch())
    run(fetch())
    directory = tmp_path / "models" / weights_directory(REPO, ["transformer/one.safetensors"])
    assert (directory / "transformer" / "one.safetensors").read_bytes() == FILES["transformer/one.safetensors"]
    assert hub.ranges == ["", "bytes=1200-"], "the second try asked for the rest, not the whole file again"


def test_a_pattern_that_matches_nothing_is_refused_rather_than_fetching_too_little(docker, tmp_path):
    engine = with_hub(engine_on(docker, tmp_path), FakeHub(), tmp_path)
    engine.set_specs({IMAGE: spec({"hub": REPO, "include": ["transfomer/*"]})})

    async def fetch():
        async with httpx.AsyncClient(base_url=engine.settings.engine_url, timeout=10) as client:
            return [step async for step in engine.pull(client, IMAGE)]

    with pytest.raises(Exception, match="no file in the hub's listing of owner/text-to-image matches 'transfomer/\\*'"):
        run(fetch())


def test_without_patterns_the_usual_choice_is_fetched(docker, tmp_path):
    engine = with_hub(engine_on(docker, tmp_path), FakeHub(), tmp_path)
    engine.set_specs({IMAGE: spec({"hub": REPO})})

    async def fetch():
        async with httpx.AsyncClient(base_url=engine.settings.engine_url, timeout=10) as client:
            return [step async for step in engine.pull(client, IMAGE)]

    run(fetch())
    directory = tmp_path / "models" / weights_directory(REPO, None)
    assert not (directory / "README.md").exists() and (directory / "vae" / "v.safetensors").exists()


def test_on_a_machine_that_is_the_image_the_agent_fetches_and_never_calls_docker(tmp_path):
    def no_docker(request):
        raise AssertionError(f"Docker was called on a machine that is the image: {request.url}")

    port = free_port()
    settings = Settings(key_hash="x", engine="container", engine_url=f"http://127.0.0.1:{port}",
                        models_path=str(tmp_path / "models"), container_in_place=True)
    settings.check()
    engine = ContainerFacts(settings, docker_transport=httpx.MockTransport(no_docker), hub_transport=FakeHub().transport())
    engine.set_specs({IMAGE: spec()})

    async def scenario():
        async with httpx.AsyncClient(base_url=settings.engine_url, timeout=10) as client:
            before = await engine.describe(client)
            moved = [step async for step in engine.pull(client, IMAGE)]
            await engine.hold(client, IMAGE, pinned=True)
            waiting = await engine.describe(client)
            await engine.keep_only(client, [])
            return before, moved, waiting

    before, moved, waiting = run(scenario())
    assert before["models_on_disk"] == [] and before["in_place"] is True
    assert moved[-1] == (5008, 5008), "the weights alone: the image is the machine itself"
    assert waiting["models_on_disk"] == [{"tag": IMAGE, "size_bytes": 5008}]
    assert waiting["models_loaded"] == [], "loaded only once its server, started by the start-up script, answers"

    server = ThreadingHTTPServer(("127.0.0.1", port), Predictor)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        async def answered():
            async with httpx.AsyncClient(base_url=settings.engine_url, timeout=10) as client:
                return await engine.describe(client)
        assert run(answered())["models_loaded"] == [IMAGE]
    finally:
        server.shutdown()
        server.server_close()


def test_a_builds_weights_go_with_it_when_it_is_deleted(docker, tmp_path):
    engine = with_hub(engine_on(docker, tmp_path, allow_delete=True), FakeHub(), tmp_path)
    engine.set_specs({IMAGE: spec()})

    async def scenario():
        async with httpx.AsyncClient(base_url=engine.settings.engine_url, timeout=10) as client:
            async for _ in engine.pull(client, IMAGE):
                pass
            await engine.delete(client, IMAGE)

    run(scenario())
    assert not (tmp_path / "models" / weights_directory(REPO, WEIGHTS["include"])).exists()
    assert IMAGE not in docker.images


@pytest.mark.parametrize(("weights", "said"), [
    ({"hub": "../../etc"}, "repository id"),
    ({"hub": "owner/repo", "path": "/etc"}, "hub repository and the files"),
    ({"hub": "owner/repo", "include": []}, "1 to 64 patterns"),
    ({"hub": "owner/repo", "include": ["a\nb"]}, "one line of text"),
    ({"hub": "owner/repo", "include": ["x"] * 65}, "1 to 64 patterns"),
    ("owner/repo", "hub repository and the files"),
])
def test_weights_the_pool_sends_are_a_repository_and_patterns_or_refused(weights, said):
    with pytest.raises(ValueError, match=said):
        spec(weights)


def test_a_machine_that_is_the_image_is_a_container_machine_that_installs_nothing():
    with pytest.raises(SettingsError, match="container_in_place"):
        Settings(key_hash="x", engine="onnx", engine_url="http://127.0.0.1:8190", container_in_place=True).check()


def test_init_sets_up_a_machine_that_is_the_image(tmp_path):
    from gpm_agent.cli import main

    path = tmp_path / "agent.json"
    assert main(["-c", str(path), "init", "--engine", "container", "--in-place",
                 "--models-path", str(tmp_path / "models")]) == 0
    saved = json.loads(path.read_text())
    assert saved["container_in_place"] is True and saved["engine"] == "container"


def test_patterns_choose_among_what_the_hub_lists_and_never_name_a_place():
    listed = [modelhub.RemoteFile(path=p, size=len(b), sha256=None, git_sha1=None) for p, b in FILES.items()]
    chosen = modelhub.matching(listed, REPO, ["transformer/*", "*.json"])
    assert sorted(f.path for f in chosen) == ["model_index.json", "transformer/one.safetensors",
                                              "transformer/two.safetensors"]
    with pytest.raises(modelhub.HubRefused):
        modelhub.matching(listed, REPO, ["../*"])


def test_a_file_named_like_the_agents_own_marker_is_never_fetched_over_it(docker, tmp_path):
    FILES[".gpm-complete"] = b"999999"
    try:
        engine = with_hub(engine_on(docker, tmp_path), FakeHub(), tmp_path)
        engine.set_specs({IMAGE: spec({"hub": REPO, "include": ["*"]})})

        async def fetch():
            async with httpx.AsyncClient(base_url=engine.settings.engine_url, timeout=10) as client:
                return [step async for step in engine.pull(client, IMAGE)]

        run(fetch())
    finally:
        del FILES[".gpm-complete"]
    directory = tmp_path / "models" / weights_directory(REPO, ["*"])
    assert (directory / ".gpm-complete").read_text().strip() == str(sum(len(b) for b in FILES.values()))
