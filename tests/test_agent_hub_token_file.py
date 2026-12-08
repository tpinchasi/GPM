"""The hub's token from a file the machine's owner names (D307): `hub_token_file` in the agent's
settings, read at each use where the agent's environment has no `HF_TOKEN` — the case of an agent
started with the machine, which is given only `PATH` (D154).

No network: the hub is a stand-in that answers as a gated repository does. Every token here is a
made-up one.
"""

from __future__ import annotations

import json
import logging
import os

import httpx
import pytest
from fakes.harness import EngineSpec, pool_harness
from gpm_agent import modelhub
from gpm_agent.app import create_app
from gpm_agent.settings import Settings, SettingsError, as_file, fingerprint, load, save
from test_agent import AGENT_KEY, MAC

REPO = "owner/gated"
TOKEN = "hf_test_token"
ROTATED = "hf_test_token_two"


@pytest.fixture(autouse=True)
def no_environment_token(monkeypatch):
    """The machine's environment holds no hub token unless a test puts one there."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)


def token_file(tmp_path, content=f"{TOKEN}\n", mode=0o600):
    path = tmp_path / "hub-token"
    path.write_text(content)
    path.chmod(mode)
    return path


class Hub:
    """The hub's listing of a gated repository: what each request carried as its Authorization,
    and a 401 to any but the token it lets in (`accepts`; None lets every request in)."""

    def __init__(self, accepts=None):
        self.accepts = accepts
        self.seen: list = []

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self.answer))

    def answer(self, request: httpx.Request) -> httpx.Response:
        said = request.headers.get("authorization")
        self.seen.append(said)
        if self.accepts is not None and said != f"Bearer {self.accepts}":
            return httpx.Response(401)
        return httpx.Response(200, json=[{"type": "file", "path": "model.safetensors", "size": 1}])


async def list_with(hub: Hub):
    async with hub.client() as client:
        return await modelhub.listing(REPO, client=client)


def said_of(caplog, words: str) -> list[str]:
    return [record.getMessage() for record in caplog.records if words in record.getMessage()]


# --- where the token comes from ---


async def test_the_file_is_read_where_the_environment_has_no_token(tmp_path):
    modelhub.use_token_file(str(token_file(tmp_path, f"  {TOKEN}  \nhf_test_second_line\n")))
    hub = Hub(accepts=TOKEN)
    await list_with(hub)
    assert hub.seen == [f"Bearer {TOKEN}"], "its first line, stripped"


async def test_a_path_under_the_home_directory_is_read_there(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    token_file(tmp_path)
    modelhub.use_token_file("~/hub-token")
    hub = Hub(accepts=TOKEN)
    await list_with(hub)
    assert hub.seen == [f"Bearer {TOKEN}"]


@pytest.mark.parametrize("name", ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"])
async def test_the_environment_wins_and_the_file_is_then_not_read(tmp_path, monkeypatch, caplog, name):
    monkeypatch.setenv(name, "hf_test_from_environment")
    missing = tmp_path / "no-such-file"
    with caplog.at_level(logging.INFO, logger="gpm_agent"):
        modelhub.use_token_file(str(missing))
        hub = Hub()
        await list_with(hub)
    assert hub.seen == ["Bearer hf_test_from_environment"]
    assert said_of(caplog, "is not read while this agent's environment holds a hub token")
    assert not said_of(caplog, "does not exist"), "the file is not read at all"

    token_file(tmp_path)
    modelhub.use_token_file(str(tmp_path / "hub-token"))
    await list_with(hub)
    assert hub.seen[-1] == "Bearer hf_test_from_environment"


async def test_a_token_rotated_in_the_file_is_used_without_a_restart(tmp_path):
    path = token_file(tmp_path)
    modelhub.use_token_file(str(path))
    hub = Hub()
    await list_with(hub)
    path.write_text(f"{ROTATED}\n")
    await list_with(hub)
    assert hub.seen == [f"Bearer {TOKEN}", f"Bearer {ROTATED}"]


# --- a file that gives no token ---


@pytest.mark.parametrize(("make", "said"), [
    (lambda path: None, "does not exist"),
    (lambda path: path.write_text(""), "holds no token on its first line"),
    (lambda path: path.write_text(f"\n{TOKEN}\n"), "holds no token on its first line"),
    (lambda path: path.write_text(f"HF_TOKEN = {TOKEN}\n"), "does not hold a token on its first line"),
    (lambda path: path.write_bytes(b"\xff\xfe" + TOKEN.encode()), "does not hold a token on its first line"),
    (lambda path: path.write_text("h" * 5000), "does not hold a token on its first line"),
    (lambda path: path.mkdir(), "is not a file"),
    (lambda path: os.mkfifo(path), "is not a file"),  # never opened to wait for a writer
])
async def test_without_a_token_in_the_file_nothing_is_sent_it_is_said_once_and_the_refusal_names_the_setting(
        tmp_path, caplog, make, said):
    path = tmp_path / "hub-token"
    make(path)
    hub = Hub(accepts=TOKEN)
    with caplog.at_level(logging.WARNING, logger="gpm_agent"):
        modelhub.use_token_file(str(path))
        for _ in range(2):
            with pytest.raises(modelhub.HubRefused) as refused:
                await list_with(hub)
            assert "needs HF_TOKEN in this machine's environment, or a readable hub_token_file in the agent's settings" \
                in str(refused.value)
    assert hub.seen == [None, None], "no Authorization header"
    (line,) = said_of(caplog, "hub_token_file")
    assert line.startswith(f"hub_token_file {path} {said}"), "said as the agent starts, and once"
    assert "a gated repository is refused" in line
    assert TOKEN not in caplog.text, "never what the file holds"


async def test_a_file_put_right_is_used_at_once_and_a_problem_after_it_is_said_again(tmp_path, caplog):
    path = tmp_path / "hub-token"
    hub = Hub()
    with caplog.at_level(logging.WARNING, logger="gpm_agent"):
        modelhub.use_token_file(str(path))
        token_file(tmp_path)
        await list_with(hub)
        path.unlink()
        await list_with(hub)
    assert hub.seen == [f"Bearer {TOKEN}", None]
    assert len(said_of(caplog, "does not exist")) == 2


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="a mode that keeps its owner out")
async def test_a_file_that_cannot_be_read_is_no_token_and_said_once(tmp_path, caplog):
    path = token_file(tmp_path, mode=0o000)
    hub = Hub()
    with caplog.at_level(logging.WARNING, logger="gpm_agent"):
        modelhub.use_token_file(str(path))
        await list_with(hub)
    assert hub.seen == [None]
    (line,) = said_of(caplog, "hub_token_file")
    assert line.startswith(f"hub_token_file {path} could not be read (")


def fetched_with(tmp_path, answer):
    async def fetch():
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            async for _ in modelhub.fetch(REPO, tmp_path, client=client):
                pass
    return fetch()


async def test_a_file_the_hubs_host_refuses_says_what_is_needed_and_one_its_storage_refuses_does_not(tmp_path):
    """Past the listing: the hub's own host refusing a file says what the listing would; the hub's
    storage, after a redirect, never had a token to refuse, and is not blamed on one."""
    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/api/models/"):
            return httpx.Response(200, json=[{"type": "file", "path": "model.safetensors", "size": 4}])
        return httpx.Response(403)

    with pytest.raises(modelhub.HubRefused, match="or a readable hub_token_file in the agent's settings"):
        await fetched_with(tmp_path, answer)

    def to_storage(request: httpx.Request) -> httpx.Response:
        if request.url.host == "storage.example":
            return httpx.Response(403)
        if request.url.path.startswith("/api/models/"):
            return httpx.Response(200, json=[{"type": "file", "path": "model.safetensors", "size": 4}])
        return httpx.Response(302, headers={"Location": "https://storage.example/signed"})

    with pytest.raises(modelhub.HubRefused) as refused:
        await fetched_with(tmp_path, to_storage)
    assert "returned 403" in str(refused.value) and "hub_token_file" not in str(refused.value)


async def test_a_token_sent_and_refused_is_said_so_rather_than_missing(tmp_path, caplog):
    modelhub.use_token_file(str(token_file(tmp_path)))
    hub = Hub(accepts="hf_test_other_token")
    with pytest.raises(modelhub.HubRefused) as refused:
        await list_with(hub)
    assert hub.seen == [f"Bearer {TOKEN}"]
    assert "this machine's hub token was sent and refused" in str(refused.value)
    assert TOKEN not in str(refused.value) and TOKEN not in caplog.text


# --- a file other users can reach ---


@pytest.mark.skipif(os.name == "nt", reason="a file's permission bits mean nothing on Windows")
async def test_a_file_others_can_read_is_used_and_said_once(tmp_path, caplog):
    path = token_file(tmp_path, mode=0o644)
    hub = Hub(accepts=TOKEN)
    with caplog.at_level(logging.WARNING, logger="gpm_agent"):
        modelhub.use_token_file(str(path))
        await list_with(hub)
        await list_with(hub)
        assert hub.seen == [f"Bearer {TOKEN}"] * 2, "still used"
        (line,) = said_of(caplog, "other users of this machine")
        assert str(path) in line and "mode 644" in line and "chmod 600" in line
        assert TOKEN not in caplog.text

        path.chmod(0o600)
        caplog.clear()
        await list_with(hub)
        path.chmod(0o640)
        await list_with(hub)
    assert len(said_of(caplog, "other users of this machine")) == 1, "said again once it is open again"


async def test_on_windows_a_file_outside_the_profile_is_used_and_said_once(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(modelhub, "WINDOWS", True)
    monkeypatch.setattr(modelhub, "outside_profile", lambda path, environ: "is outside your profile")
    hub = Hub(accepts=TOKEN)
    with caplog.at_level(logging.WARNING, logger="gpm_agent"):
        modelhub.use_token_file(str(token_file(tmp_path)))
        await list_with(hub)
    assert hub.seen == [f"Bearer {TOKEN}"]
    (line,) = said_of(caplog, "is not known to be under your profile")
    assert "keep it under your profile" in line and TOKEN not in caplog.text


# --- the setting ---


@pytest.mark.parametrize("value", ["hub-token", "./hub-token", "~no-such-user-here/hub-token", "", 7, "/home/a\x00b"])
def test_a_token_file_that_is_not_an_absolute_path_refuses_the_settings(value):
    with pytest.raises(SettingsError, match="hub_token_file must be the absolute path"):
        Settings(key_hash="x", hub_token_file=value).check()


def test_the_setting_is_the_machines_kept_by_the_settings_file_and_left_out_unset(tmp_path):
    Settings(key_hash="x", hub_token_file="~/.cache/huggingface/token").check()
    path = tmp_path / "agent.json"
    save(Settings(key_hash="x", hub_token_file="/home/owner/hub-token"), path)
    assert load(path).hub_token_file == "/home/owner/hub-token"
    assert "hub_token_file" not in as_file(Settings(key_hash="x")), "unset, a file keeps its shape"

    path.write_text(json.dumps({"key_hash": "x", "hub_token_file": "hub-token"}))
    with pytest.raises(SettingsError, match="hub_token_file must be the absolute path"):
        load(path)
    path.write_text(json.dumps({"key_hash": "x", "engines": {"ollama": {"hub_token_file": "/home/owner/hub-token"}}}))
    with pytest.raises(SettingsError, match="not an engine's"):
        load(path)
    path.write_text(json.dumps({"key_hash": "x", "hub_token_file": "/home/owner/hub-token",
                                "engines": {"ollama": {}, "pytorch": {}}}))
    loaded = load(path)
    assert {loaded.for_engine(name).hub_token_file for name in ("ollama", "pytorch")} == {"/home/owner/hub-token"}


# --- where the token never goes ---


async def test_the_agent_reads_the_setting_as_it_starts_and_the_token_is_in_no_answer_log_or_environment(
        tmp_path, caplog):
    path = token_file(tmp_path, mode=0o644)
    with pool_harness([EngineSpec(id="e", resident={"m1"})], model_set=["m1"]) as pool:
        with caplog.at_level(logging.DEBUG):
            app = create_app(Settings(key_hash=fingerprint(AGENT_KEY), hub_token_file=str(path)), probes=MAC,
                             engine_transport=httpx.ASGITransport(app=pool.engines["e"].fake.app))
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://agent") as agent:
                facts = await agent.get("/agent/v1/facts", headers={"Authorization": f"Bearer {AGENT_KEY}"})
            hub = Hub(accepts=TOKEN)
            await list_with(hub)
    assert facts.status_code == 200 and TOKEN not in facts.text
    assert hub.seen == [f"Bearer {TOKEN}"], "every engine's fetch reads the file the settings name"
    assert said_of(caplog, f"hub_token_file {path} can be read"), "said as the agent starts"
    assert TOKEN not in caplog.text
    assert not [name for name, value in os.environ.items() if TOKEN in value], \
        "never in the agent's environment, which every program it starts is given from"
