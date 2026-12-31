"""One agent, made per engine inside (S20 stage 3; D214 (1), (4), (5); host-agent §2.1, §7).

An agent of today's shape — `engine: X` — must load and behave exactly as before: its settings, its
protocol 1 paths and facts, its pins. An agent that names its engines keeps each engine's own (its
desired set, its pins file, its keeper and installer, its restart lock, its models path) and shares
the machine's (one pull at a time, the disk floor, the memory reserve, one table of ports). Today's
pool, which speaks protocol 1 alone, drives the first unchanged and refuses the second in its own
words. No engine runs: fakes answer for them, and nothing is fetched or installed.
"""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import hashlib
import json
import logging
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import gpm_agent
import httpx
import pytest
from fakes.fake_ollama import FakeOllama
from gpm_agent import app as agent_app
from gpm_agent import cli, engine_state, installs, modelhub, ports
from gpm_agent import engines as agent_engines
from gpm_agent import facts as agent_facts
from gpm_agent import settings as agent_settings
from gpm_agent.app import CHOICE_FILE, create_app
from gpm_agent.settings import OLLAMA_STORE, Settings, SettingsError, fingerprint, load, save
from gpm_server.config import AgentConfig
from gpm_server.supervisor import agents as pool_agents

AGENT_KEY = "gpmg_" + "a" * 64
HEADERS = {"Authorization": f"Bearer {AGENT_KEY}"}
Usage = collections.namedtuple("Usage", "total used free")

LINUX = agent_facts.Probes(
    system=lambda: "Linux", machine=lambda: "x86_64", run=lambda command: None,
    read=lambda path: {"/proc/meminfo": "MemTotal: 8000000 kB\nMemAvailable: 4000000 kB\n"}.get(path),
    disk_usage=lambda path: Usage(500 * 10**9, 400 * 10**9, 100 * 10**9),
)

#: Every setting gpm-agent 0.55.0 wrote, with its defaults — the shape of every settings file in use
#: before this stage: `save` wrote each field, set or not. Frozen here, not read from the code.
FIELDS_OF_0_55 = {
    "key_hash": fingerprint(AGENT_KEY), "host": "127.0.0.1", "port": 8095, "engine": "ollama",
    "engine_url": "http://127.0.0.1:11434", "models_path": "~/.ollama/models", "tls_certfile": None,
    "tls_keyfile": None, "allow_insecure": False, "min_free_disk_gb": 10.0, "allow_delete": True,
    "restart_command": None, "restart_timeout_s": 120, "engine_env_file": None, "heartbeat_file": None,
    "engine_binary": None, "install_engines": False, "engines_path": None, "run_containers": "follow",
    "docker_socket": None, "container_in_place": False, "reserve_memory_gb": None,
}

#: The shapes the owner's agents and the pool's rented machines use: one engine each, with `port`,
#: `engine_url` and `models_path` written out.
OWNERS_SHAPES = {
    "ollama-installed": {"engine": "ollama", "port": 8095, "engine_url": "http://127.0.0.1:11434",
                         "models_path": "~/.ollama/models", "install_engines": True},
    "whisper-cpp": {"engine": "whisper-cpp", "port": 8096, "engine_url": "http://127.0.0.1:8178",
                    "models_path": "~/gpm-whisper-models", "install_engines": True},
    "pytorch": {"engine": "pytorch", "port": 8097, "engine_url": "http://127.0.0.1:8192",
                "models_path": "~/gpm-pytorch-models", "install_engines": True, "reserve_memory_gb": 2.0},
    "ollama-owners-own": {"engine": "ollama", "port": 8098, "engine_url": "http://127.0.0.1:11434",
                          "models_path": "~/.ollama/models", "restart_command": ["/usr/local/bin/restart-ollama"],
                          "engine_env_file": "~/.config/ollama.env"},
    "vllm-rented": {"engine": "vllm", "port": 8095, "engine_url": "http://127.0.0.1:8000",
                    "models_path": "/opt/gpm/models", "heartbeat_file": "/var/run/gpm/heartbeat"},
}


def write(path: Path, body: dict) -> Path:
    path.write_text(json.dumps(body, indent=2) + "\n")
    path.chmod(0o600)
    return path


def asgi(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://agent", headers=HEADERS)


# =====================================================================================
# An agent of today's shape: unchanged
# =====================================================================================


@pytest.mark.parametrize("shape", sorted(OWNERS_SHAPES))
def test_a_settings_file_of_todays_shape_loads_as_it_did_and_is_written_back_as_it_was(tmp_path, shape):
    body = {**FIELDS_OF_0_55, **OWNERS_SHAPES[shape]}
    path = write(tmp_path / "agent.json", body)

    settings = load(path)
    assert settings.engines is None and settings.engine_names() == (body["engine"],)
    # Its one engine's settings are these very settings: every default as it was (D214 (1)).
    assert settings.for_engine(body["engine"]) is settings
    for name, value in body.items():
        assert getattr(settings, name) == value, name
    # Written back — by `init --rotate`, say — it keeps its shape: no key it did not have.
    save(settings, path)
    assert json.loads(path.read_text()) == body


async def test_an_agent_of_todays_shape_answers_protocol_1_exactly_as_before(monkeypatch):
    """The facts gpm-agent 0.55.0 gave for an Ollama over the fake engine, frozen: the same now,
    with `protocols` and `id` beside `protocol` (D214 (4)), `cards_unread_by_kind` beside
    `cards_unread` (D302), `out_of_service` (D306), and how old the look at the cards is
    (`cards_read_age_s`, D330)."""
    # The machine of the answer has no card maker's tool on its PATH, whatever this one has: a
    # driver there with no card read is said of each kind (D302).
    monkeypatch.setattr(agent_app.shutil, "which", lambda *_, **__: None)
    fake = FakeOllama(resident={"m1"}, available={"m2"})
    app = create_app(Settings(key_hash=fingerprint(AGENT_KEY)), probes=LINUX,
                     engine_transport=httpx.ASGITransport(app=fake.app))
    async with asgi(app) as http:
        body = (await http.get("/agent/v1/facts")).json()
    age = body.pop("cards_read_age_s")
    assert isinstance(age, float) and 0 <= age < 5, "a look begun by this very call"
    unset = None
    install = {"allowed": False, "engine": "ollama", "error": unset, "latest": unset, "latest_checked_at": unset,
               "previous": unset, "running": unset, "signature": unset, "staged": unset,
               "switch_bound_s": unset, "wanted": unset, "working": unset}
    assert body == {
        "accelerators": [], "arch": "x86_64", "capabilities": [], "cards_unread": False, "os": "Linux",
        "cards_unread_by_kind": {"cuda": False, "rocm": False},
        "agent": {"protocol": "1", "version": gpm_agent.__version__, "protocols": ["1", "2"], "id": None},
        "allows": {"delete": True, "engine_settings": False, "restart": False},
        "disk": {"free_bytes": 100000000000, "path": "~/.ollama/models", "total_bytes": 500000000000},
        "engine": {
            "answers": True, "install": install, "name": "ollama", "version": "0.0.0-fake",
            "models_loaded": ["m1"],
            "models_loaded_sizes": [{"context": None, "digest": None, "reported_bytes": 1, "size_bytes": 1,
                                     "size_from": "engine", "tag": "m1", "vram_bytes": 1}],
            "models_on_disk": [{"digest": None, "size_bytes": 1, "tag": "m1"},
                               {"digest": None, "size_bytes": 1, "tag": "m2"}],
        },
        "engine_environment": None, "engine_settings": None, "machine_id": None,
        "memory": {"available_bytes": 4096000000, "total_bytes": 8192000000},
        "min_free_disk_bytes": 10000000000, "out_of_service": False,
    }


@pytest.mark.parametrize("shape", sorted(OWNERS_SHAPES))
async def test_each_of_the_owners_shapes_is_served_on_protocol_1_as_its_one_engine(tmp_path, shape):
    # Its engines directory a test's own, so nothing reads the machine's real one.
    settings = dataclasses.replace(load(write(tmp_path / "agent.json", {**FIELDS_OF_0_55, **OWNERS_SHAPES[shape]})),
                                   engines_path=str(tmp_path / "engines"))
    silent = httpx.MockTransport(lambda request: httpx.Response(503))
    app = create_app(settings, probes=LINUX, engine_transport=silent)
    async with asgi(app) as http:
        v1 = (await http.get("/agent/v1/facts")).json()
        v2 = (await http.get("/agent/v2/facts")).json()
    assert v1["agent"]["protocol"] == "1" and v1["agent"]["protocols"] == ["1", "2"]
    assert v1["engine"]["name"] == settings.engine and v1["disk"]["path"] == settings.models_path
    # The same engine on protocol 2, under its name; nothing else beside it.
    assert v2["agent"]["protocol"] == "2" and list(v2["engines"]) == [settings.engine]
    assert v2["engines"][settings.engine]["engine"]["name"] == settings.engine


async def test_an_agent_of_one_engine_serves_its_verbs_on_both_protocols_alike():
    fake = FakeOllama(available={"m1"})
    app = create_app(Settings(key_hash=fingerprint(AGENT_KEY)), probes=LINUX,
                     engine_transport=httpx.ASGITransport(app=fake.app))
    async with asgi(app) as http:
        first = await http.put("/agent/v1/models", json={"tags": ["m1"], "residency": "on_demand"})
        second = await http.put("/agent/v2/engines/ollama/models", json={"tags": ["m1"], "residency": "on_demand"})
        assert first.status_code == second.status_code == 200
        assert first.json()["models"] == second.json()["models"]
        # The engine's verbs, scoped: the closed list is the engines this agent runs.
        refused = await http.put("/agent/v2/engines/pytorch/models", json={"tags": [], "residency": "on_demand"})
        assert refused.status_code == 404 and refused.json()["error"] == "no_such_engine"
        assert (await http.post("/agent/v2/heartbeat")).json()["error"] == "no_timer"
        assert (await http.post("/agent/v1/heartbeat")).json()["error"] == "no_timer"


# =====================================================================================
# Settings that name their engines (D214 (1))
# =====================================================================================


def test_an_engine_named_under_engines_takes_its_bands_port_and_a_directory_under_the_models_root(tmp_path):
    settings = Settings(key_hash="x", models_root=str(tmp_path / "models"), reserve_memory_gb=3.0, engines={
        "ollama": {}, "pytorch": {"install_engines": True}, "whisper-cpp": {"engine_url": "http://127.0.0.1:18150"},
    })
    settings.check()
    assert settings.engine_names() == ("ollama", "pytorch", "whisper-cpp")
    ollama, torch, whisper = (settings.for_engine(name) for name in settings.engine_names())
    # An Ollama the agent does not start keeps Ollama's own store; its port is Ollama's own.
    assert (ollama.engine, ollama.engine_url, ollama.models_path) == ("ollama", "http://127.0.0.1:11434", "~/.ollama/models")
    assert torch.engine_url == "http://127.0.0.1:18400" and torch.models_path == str(tmp_path / "models" / "pytorch")
    assert torch.install_engines and not ollama.install_engines
    assert whisper.engine_url == "http://127.0.0.1:18150"  # its owner's word, in its band
    # The machine's are every engine's: one reserve, one floor, one key (D215, D214 (5)).
    assert {view.reserve_memory_gb for view in (ollama, torch, whisper)} == {3.0}
    assert all(view.engines is None and view.key_hash == "x" for view in (ollama, torch, whisper))
    # An Ollama this agent starts is started with a store of its own (OLLAMA_MODELS).
    started = Settings(key_hash="x", engines={"ollama": {"install_engines": True}}).for_engine("ollama")
    assert started.models_path == str(Path(agent_settings.DEFAULT_MODELS_ROOT) / "ollama")


def test_the_specifications_example_of_several_engines_loads_as_it_says(tmp_path):
    """host-agent §2.1's example is a settings file this agent accepts, with the defaults it names."""
    spec = (Path(__file__).resolve().parents[1] / "docs" / "spec" / "host-agent.md").read_text()
    example = next(block for block in spec.split("```json\n")[1:] if '"engines"' in block.split("```")[0])
    body = json.loads(example.split("```")[0])
    body.update(key_hash=fingerprint(AGENT_KEY), agent_id="0" * 32)
    settings = load(write(tmp_path / "agent.json", body))
    assert settings.engine_names() == ("ollama", "pytorch", "whisper-cpp")
    ollama, torch, whisper = (settings.for_engine(name) for name in settings.engine_names())
    assert ollama.engine_url == "http://127.0.0.1:11434" and ollama.models_path == "~/gpm-agent-models/ollama"
    assert torch.engine_url == "http://127.0.0.1:18400" and torch.models_path == "~/gpm-agent-models/pytorch"
    assert whisper.engine_url == "http://127.0.0.1:8178" and whisper.models_path == "~/whisper-models"


def test_auto_and_engines_are_exclusive(tmp_path):
    with pytest.raises(SettingsError, match="exclusive"):
        load(write(tmp_path / "agent.json", {"key_hash": "x", "engine": "auto", "install_engines": True,
                                             "engines": {"ollama": {}}}))
    with pytest.raises(SettingsError, match="exclusive"):
        Settings(key_hash="x", engine="auto", engines={"ollama": {}}).check()
    with pytest.raises(SettingsError, match="auto is not an engine"):
        Settings(key_hash="x", engines={"auto": {"install_engines": True}}).check()


def test_an_engines_own_setting_at_the_top_level_beside_engines_is_refused(tmp_path):
    with pytest.raises(SettingsError, match="engine_url belong to one engine"):
        load(write(tmp_path / "agent.json", {"key_hash": "x", "engine_url": "http://127.0.0.1:11434",
                                             "engines": {"ollama": {}}}))
    with pytest.raises(SettingsError, match="both engine and engines"):
        load(write(tmp_path / "agent.json", {"key_hash": "x", "engine": "ollama", "engines": {"ollama": {}}}))
    with pytest.raises(SettingsError, match="restart_command belong to one engine"):
        Settings(key_hash="x", restart_command=["/bin/true"], engines={"ollama": {}}).check()


@pytest.mark.parametrize("engines, words", [
    ({}, "at least one engine"),
    ({"llamacpp": {}}, "does not know"),
    ({"ollama": {"allow_delete": False}}, "not an engine's"),
    ({"ollama": []}, "must be an object"),
    ({"ollama": {"engine_url": 11434}}, "must be text"),
    ({"pytorch": {"engine_url": "http://0.0.0.0:18400"}}, "engines.pytorch: engine_url"),
    ({"ollama": {"restart_command": "systemctl restart ollama"}}, "engines.ollama: restart_command"),
    ({"ollama": {"engine_env_file": 5}}, "engines.ollama.engine_env_file must be text"),
    ({"ollama": {"engine_env_file": 5}, "onnx": {"engine_env_file": 6}}, "engines.ollama.engine_env_file must be text"),
])
def test_what_an_engines_entry_may_say_is_its_own_and_checked_as_today(engines, words):
    with pytest.raises(SettingsError, match=words):
        Settings(key_hash="x", engines=engines).check()


def test_a_machine_setting_is_said_as_the_machines_not_an_engines():
    with pytest.raises(SettingsError, match="^listening on 0.0.0.0 without TLS"):
        Settings(key_hash="x", host="0.0.0.0", engines={"ollama": {}}).check()
    with pytest.raises(SettingsError, match="container_in_place"):
        Settings(key_hash="x", container_in_place=True, engines={"container": {}}).check()


def test_models_root_belongs_only_to_settings_that_name_their_engines(tmp_path):
    with pytest.raises(SettingsError, match="models_root"):
        load(write(tmp_path / "agent.json", {**FIELDS_OF_0_55, "models_root": "/models"}))


@pytest.mark.parametrize("engines, port, words", [
    ({"ollama": {}, "pytorch": {"engine_url": "http://127.0.0.1:11434"}}, 8095, "both answer on port 11434"),
    ({"pytorch": {"engine_url": "http://127.0.0.1:8095"}}, 8095, "this agent's own"),
    ({"ollama": {}, "pytorch": {"engine_url": "http://127.0.0.1:11440"}}, 8095, "in ollama's band"),
    ({"vllm": {}}, 18001, "this agent listens on port 18001, in vllm's band"),
])
def test_the_engines_ports_never_collide(engines, port, words):
    with pytest.raises(SettingsError, match=words):
        Settings(key_hash="x", port=port, engines=engines).check()


@pytest.mark.parametrize("engines, words", [
    ({"vllm": {"models_path": "/m"}, "pytorch": {"models_path": "/m/"}}, "pytorch and vllm keep their models in one directory"),
    ({"vllm": {"models_path": "~/m"}, "onnx": {"models_path": "~/m/onnx"}}, "onnx and vllm keep their models in one"),
    ({"vllm": {"models_path": "/"}, "onnx": {"models_path": "/m"}}, "onnx and vllm keep their models in one"),
    ({"ollama": {"engine_env_file": "/e"}, "onnx": {"engine_env_file": "/x/../e"}}, "ollama and onnx name one engine_env_file"),
])
def test_each_engine_keeps_its_own_models_directory_and_environment_file(engines, words):
    with pytest.raises(SettingsError, match=words):
        Settings(key_hash="x", engines=engines).check()
    # Beside each other, in one root, as the defaults put them: each its own.
    Settings(key_hash="x", models_root="/m", engines={"vllm": {}, "onnx": {}, "pytorch": {}}).check()


def test_one_directory_reached_through_a_link_or_named_in_another_case_is_still_one(tmp_path):
    (tmp_path / "real").mkdir()
    try:
        (tmp_path / "link").symlink_to(tmp_path / "real", target_is_directory=True)
    except OSError:
        pytest.skip("this system makes no links for this user")
    with pytest.raises(SettingsError, match="keep their models in one directory"):
        Settings(key_hash="x", engines={"vllm": {"models_path": str(tmp_path / "real")},
                                        "onnx": {"models_path": str(tmp_path / "link" / "onnx")}}).check()
    # Null, its default, is taken for any engine — and two engines saying null share no file.
    both = Settings(key_hash="x", engines={"ollama": {"engine_env_file": None}, "onnx": {"engine_env_file": None}})
    both.check()
    assert both.for_engine("ollama").engine_env_file is None and both.for_engine("onnx").engine_env_file is None
    with pytest.raises(SettingsError, match="name one engine_env_file"):
        Settings(key_hash="x", engines={"ollama": {"engine_env_file": str(tmp_path / "real" / "env")},
                                        "onnx": {"engine_env_file": str(tmp_path / "link" / "env")}}).check()
    if sys.platform == "darwin" or os.name == "nt":  # names that ignore case, as these systems' volumes usually do
        with pytest.raises(SettingsError, match="keep their models in one directory"):
            Settings(key_hash="x", engines={"vllm": {"models_path": str(tmp_path / "Models")},
                                            "onnx": {"models_path": str(tmp_path / "models")}}).check()


def test_a_port_the_owner_wrote_outside_any_band_is_kept():
    """What an agent of today's shape used, kept where it is when its engines are named together."""
    settings = Settings(key_hash="x", engines={"pytorch": {"engine_url": "http://127.0.0.1:8192"},
                                               "whisper-cpp": {"engine_url": "http://127.0.0.1:8178"}})
    settings.check()
    assert settings.for_engine("pytorch").engine_url == "http://127.0.0.1:8192"


def test_the_bands_are_disjoint_and_clear_of_the_pools_and_the_agents_defaults():
    spans = sorted((ports.band(name) for name in ports.BANDS), key=lambda span: span.start)
    assert all(first.stop <= second.start for first, second in zip(spans, spans[1:], strict=False))
    taken = {8080, 8081, 8095, 8000, 8178, 8190, 8191, 8192}
    assert not any(port in span for port in taken for span in spans)
    assert set(ports.BANDS) == set(agent_settings.KNOWN_ENGINES)


def test_settings_that_name_their_engines_are_written_with_them_and_nothing_of_one_at_the_top(tmp_path):
    settings = Settings(key_hash="x", agent_id="0" * 32, engines={"ollama": {}, "pytorch": {"install_engines": True}})
    path = save(settings, tmp_path / "agent.json")
    written = json.loads(path.read_text())
    assert written["engines"] == {"ollama": {}, "pytorch": {"install_engines": True}}
    assert not {"engine", *agent_settings.ENGINE_FIELDS} & set(written)
    assert load(path) == settings


def test_init_mints_an_agent_id_and_rotate_keeps_it_or_mints_one_where_there_was_none(tmp_path, capsys):
    path = tmp_path / "agent.json"
    assert cli.main(["-c", str(path), "init"]) == 0
    minted = json.loads(path.read_text())["agent_id"]
    assert len(minted) == 32 and int(minted, 16) >= 0
    assert cli.main(["-c", str(path), "init", "--rotate"]) == 0
    assert json.loads(path.read_text())["agent_id"] == minted

    old = write(tmp_path / "old.json", dict(FIELDS_OF_0_55))
    assert load(old).agent_id is None
    assert cli.main(["-c", str(old), "init", "--rotate"]) == 0
    assert len(json.loads(old.read_text())["agent_id"]) == 32
    capsys.readouterr()


async def test_the_agent_id_is_reported_in_its_facts():
    app = create_app(Settings(key_hash=fingerprint(AGENT_KEY), agent_id="ab" * 16), probes=LINUX,
                     engine_transport=httpx.MockTransport(lambda request: httpx.Response(503)))
    async with asgi(app) as http:
        assert (await http.get("/agent/v1/facts")).json()["agent"]["id"] == "ab" * 16
        assert (await http.get("/agent/v2/facts")).json()["agent"]["id"] == "ab" * 16
    with pytest.raises(SettingsError, match="agent_id"):
        Settings(key_hash="x", agent_id="not-one").check()


# =====================================================================================
# Each engine's state file, and today's carried into it (D214 (5))
# =====================================================================================

OLD_STATE = b'{"pinned_by_agent": ["m1"], "fetched_by_agent": ["m1", "m2"], "cards_read": true}'


def carried(path: Path, models_path: str = OLLAMA_STORE) -> bool:
    """Whether `path` holds the old file whole, and where its engine's models are kept now — written
    into it as the agent starts, after the carry-over (D298)."""
    return json.loads(path.read_bytes()) == {**json.loads(OLD_STATE), "models_path": models_path}


def one_engine_app(state_path, fake=None):
    fake = fake or FakeOllama(resident={"m1"}, available={"m2"})
    return create_app(Settings(key_hash=fingerprint(AGENT_KEY)), probes=LINUX, state_path=state_path,
                      engine_transport=httpx.ASGITransport(app=fake.app))


def test_todays_state_file_is_carried_into_its_engines_on_first_start_and_no_pin_is_forgotten(tmp_path):
    old = tmp_path / "agent.state.json"
    old.write_bytes(OLD_STATE)
    app = one_engine_app(old)
    new = tmp_path / "agent.state.ollama.json"
    assert carried(new) and not old.exists()
    assert stat.S_IMODE(new.stat().st_mode) == 0o600
    work = app.state.work
    assert work.pinned_by_agent == {"m1"} and work.fetched_by_agent == {"m1", "m2"} and work.cards_read
    # Again: nothing to carry, nothing changed.
    before = new.read_bytes()
    one_engine_app(old)
    assert new.read_bytes() == before and carried(new) and not old.exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["agent.state.ollama.json"]


def test_a_carry_over_stopped_while_it_writes_leaves_the_old_file_and_is_made_again(tmp_path, monkeypatch):
    old = tmp_path / "agent.state.json"
    old.write_bytes(OLD_STATE)

    def stopped(*args, **kwargs):
        raise OSError("the machine stopped here")

    monkeypatch.setattr(engine_state.os, "replace", stopped)
    with pytest.raises(SettingsError, match="could not be written"):
        one_engine_app(old)
    assert old.read_bytes() == OLD_STATE and not (tmp_path / "agent.state.ollama.json").exists()
    (tmp_path / "agent.state.ollama.json.new").write_bytes(b'{"pinned_by')  # a draft cut short
    monkeypatch.undo()

    app = one_engine_app(old)
    assert carried(tmp_path / "agent.state.ollama.json") and not old.exists()
    assert app.state.work.pinned_by_agent == {"m1"}


def test_a_carry_over_stopped_before_its_last_step_is_finished_on_the_next_start(tmp_path, monkeypatch):
    old = tmp_path / "agent.state.json"
    old.write_bytes(OLD_STATE)

    def stopped(path):
        raise OSError("the machine stopped here")

    monkeypatch.setattr(engine_state, "_remove", stopped)
    with pytest.raises(OSError):
        one_engine_app(old)
    new = tmp_path / "agent.state.ollama.json"
    assert old.read_bytes() == new.read_bytes() == OLD_STATE  # both, alike: nothing lost
    monkeypatch.undo()

    one_engine_app(old)
    assert carried(new) and not old.exists()


def test_an_old_file_written_again_since_the_carry_over_is_merged_into_the_engines_and_no_pin_is_lost(tmp_path, caplog):
    """This agent never writes the old file: one found again beside the engine's was written by an agent
    from before run since — rolled back to, or still running — and both hold pins (D298 (3))."""
    old, new = tmp_path / "agent.state.json", tmp_path / "agent.state.ollama.json"
    old.write_bytes(OLD_STATE)
    one_engine_app(old)  # carried
    old.write_text('{"pinned_by_agent": ["m3"], "fetched_by_agent": ["m3"], "cards_read": false}')  # 0.55 ran again
    with caplog.at_level(logging.WARNING, logger="gpm_agent"):
        app = one_engine_app(old)
    assert app.state.work.pinned_by_agent == {"m1", "m3"} and app.state.work.fetched_by_agent == {"m1", "m2", "m3"}
    assert app.state.work.cards_read and not old.exists() and "written again since" in caplog.text
    assert stat.S_IMODE(new.stat().st_mode) == 0o600

    # Stopped after the merge was written and before the old file went: made again, the same.
    merged = new.read_bytes()
    old.write_text('{"pinned_by_agent": ["m3"]}')
    assert engine_state.merged(merged, old.read_bytes()) == merged
    one_engine_app(old)
    assert new.read_bytes() == merged and not old.exists()

    # A file that is not JSON holds nothing, as the agent reads it: the other's pins are kept.
    old.write_text("not json")
    one_engine_app(old)
    assert json.loads(new.read_bytes())["pinned_by_agent"] == ["m1", "m3"] and not old.exists()


def test_a_carry_over_that_cannot_write_says_so_and_leaves_the_old_file(tmp_path, monkeypatch):
    old = tmp_path / "agent.state.json"
    old.write_bytes(OLD_STATE)

    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(engine_state.os, "fsync", full)
    with pytest.raises(SettingsError, match="agent.state.ollama.json could not be written.*No space left"):
        one_engine_app(old)
    assert old.read_bytes() == OLD_STATE and not (tmp_path / "agent.state.ollama.json").exists()


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="permission bits keep no one out here")
def test_an_old_state_file_that_cannot_be_read_is_refused_in_plain_words(tmp_path):
    old = tmp_path / "agent.state.json"
    old.write_bytes(OLD_STATE)
    old.chmod(0)
    try:
        with pytest.raises(SettingsError) as refused:
            one_engine_app(old)
    finally:
        old.chmod(0o600)
    said = str(refused.value)
    assert str(old) in said and "could not be read" in said and "Let this agent's own user read it" in said
    assert old.read_bytes() == OLD_STATE, "nothing is removed"


def test_an_engine_whose_models_were_kept_elsewhere_is_refused_until_its_owner_names_where(tmp_path):
    """An agent that installed its Ollama, made one of several: under engines:, its models would
    move to <models_root>/ollama — pulled again, the old copies never deleted."""
    (tmp_path / "agent.state.ollama.json").write_text('{"pinned_by_agent": ["chat:4b"], "fetched_by_agent": ["chat:4b"]}')
    (tmp_path / "old-store").mkdir()

    def agent(**ollama):
        settings = Settings(key_hash=fingerprint(AGENT_KEY), models_root=str(tmp_path / "models"),
                            engines={"ollama": {"install_engines": True, **ollama}, "vllm": {}})
        return create_app(settings, probes=LINUX, state_path=tmp_path / "agent.state.json",
                          installer={"ollama": Keeper(), "vllm": None},
                          engine_transport={"ollama": httpx.ASGITransport(app=FakeOllama().app), "vllm": vllm_engine()})

    with pytest.raises(SettingsError, match="engines.ollama names no models_path") as refused:
        agent()
    assert str(tmp_path / "models" / "ollama") in str(refused.value) and "fetch every model again" in str(refused.value)
    assert "is not there" in str(refused.value), "a file from before says nothing of where: the disk is looked at"
    # Its owner names the store it had: taken, and written into the file.
    assert agent(models_path=str(tmp_path / "old-store")).state.engines["ollama"].work.pinned_by_agent == {"chat:4b"}
    # From then on the file says where — the directory it would be given now being there or not.
    (tmp_path / "models" / "ollama").mkdir(parents=True)
    with pytest.raises(SettingsError, match=f"kept in {tmp_path / 'old-store'}") as refused:
        agent()
    assert f"models_path: {tmp_path / 'old-store'}" in str(refused.value)
    # Or the new one, to start afresh: taken, and from then on its default is where they are.
    agent(models_path=str(tmp_path / "models" / "ollama"))
    agent()


def container_and_onnx(tmp_path, **container):
    settings = Settings(key_hash=fingerprint(AGENT_KEY), models_root=str(tmp_path / "models"),
                        engines={"container": container, "onnx": {}})
    return create_app(settings, probes=LINUX, state_path=tmp_path / "agent.state.json",
                      engine_transport=httpx.MockTransport(lambda request: httpx.Response(503)))


async def test_a_restart_is_never_refused_for_where_an_engines_models_are(tmp_path):
    """A reboot, a restart, a models directory deleted to free room — and an engine whose models are
    not files under its models_path — start as they are (D298)."""
    from gpm_agent.container_engine import ContainerFacts
    from gpm_agent.models import ModelWork
    from test_agent_container import IMAGE, FakeDocker

    # A container build, always pinned (D148): an image in Docker's own store, its directory never made.
    docker = FakeDocker()
    view = Settings(key_hash="x", models_root=str(tmp_path / "models"),
                    engines={"container": {}, "onnx": {}}).for_engine("container")
    try:
        async with httpx.AsyncClient(base_url=view.engine_url, timeout=10) as client:
            work = ModelWork(ContainerFacts(view, docker_transport=docker.transport()), client,
                             free_disk_bytes=lambda: 10**12, min_free_disk_gb=1, allow_delete=True,
                             state_path=tmp_path / "agent.state.container.json", models_path=view.models_path)
            await work.apply({"tags": [IMAGE], "residency": "pinned",
                              "specs": {IMAGE: {"engine": "container", "port": 8080, "needs": {}}}})
            await work._task
            await work.aclose()
    finally:
        docker.close()
    assert work.pinned_by_agent == {IMAGE} and not (tmp_path / "models" / "container").exists()
    container_and_onnx(tmp_path)
    container_and_onnx(tmp_path)  # and again: a reboot
    # A file from before the record, holding the same build: an image says nothing of where either.
    (tmp_path / "agent.state.container.json").write_text(json.dumps({"pinned_by_agent": [IMAGE]}))
    container_and_onnx(tmp_path)

    # ONNX keeps its builds under its models_path: what it fetched there is written with where.
    onnx = container_and_onnx(tmp_path).state.engines["onnx"]
    Path(onnx.settings.models_path).mkdir(parents=True)
    onnx.work.fetched_by_agent.add("build-a")
    onnx.work._remember()
    said = json.loads((tmp_path / "agent.state.onnx.json").read_text())
    assert said == {"pinned_by_agent": [], "fetched_by_agent": ["build-a"], "cards_read": False,
                    "amd_cards_read": False, "models_path": str(tmp_path / "models" / "onnx")}
    # Its owner deletes the directory to free room: the restart is taken, and the builds fetched again there.
    Path(onnx.settings.models_path).rmdir()
    assert container_and_onnx(tmp_path).state.engines["onnx"].work.fetched_by_agent == {"build-a"}


def test_an_agent_of_one_engine_made_one_of_several_is_refused_where_its_store_was_elsewhere(tmp_path):
    """The case the check is for, whether the agent of one engine wrote where (since 0.57) or ran
    before that and its file was carried over."""
    old_store = tmp_path / "onnx-models"
    one = Settings(key_hash=fingerprint(AGENT_KEY), engine="onnx", engine_url="http://127.0.0.1:8190",
                   models_path=str(old_store))
    several = Settings(key_hash=fingerprint(AGENT_KEY), models_root=str(tmp_path / "models"),
                       engines={"onnx": {"engine_url": "http://127.0.0.1:8190"}, "ollama": {}})

    def start(settings):
        return create_app(settings, probes=LINUX, state_path=tmp_path / "agent.state.json",
                          engine_transport=httpx.MockTransport(lambda request: httpx.Response(503)))

    # An agent from before 0.57: its one file, carried into its engine's, and where written in as it starts.
    (tmp_path / "agent.state.json").write_text('{"pinned_by_agent": [], "fetched_by_agent": ["build-a"]}')
    alone = start(one)
    assert json.loads((tmp_path / "agent.state.onnx.json").read_text())["models_path"] == str(old_store)
    (tmp_path / "models" / "onnx").mkdir(parents=True)
    with pytest.raises(SettingsError, match="engines.onnx names no models_path") as refused:
        start(several)  # refused by the record, the directory it would be given being there or not
    assert f"kept in {old_store}" in str(refused.value) and "fetch every model again" in str(refused.value)
    alone.state.work.fetched_by_agent.add("build-b")
    alone.state.work._remember()
    with pytest.raises(SettingsError, match=f"kept in {old_store}"):
        start(several)
    # Its owner writes the directory it had: taken.
    moved = dataclasses.replace(several, engines={"onnx": {"engine_url": "http://127.0.0.1:8190",
                                                           "models_path": str(old_store)}, "ollama": {}})
    assert start(moved).state.engines["onnx"].work.fetched_by_agent == {"build-a", "build-b"}


def test_where_an_engines_models_are_is_written_again_at_every_start(tmp_path):
    """An agent of one engine whose owner moved its models from A to B, and restarted it, fetching
    nothing new: made one of several, it is refused naming B, where they are — never A."""
    a, b = tmp_path / "A", tmp_path / "B"

    def start(settings):
        return create_app(settings, probes=LINUX, state_path=tmp_path / "agent.state.json",
                          engine_transport=httpx.MockTransport(lambda request: httpx.Response(503)))

    def onnx_at(path):
        return Settings(key_hash=fingerprint(AGENT_KEY), engine="onnx", engine_url="http://127.0.0.1:8190",
                        models_path=str(path))

    app = start(onnx_at(a))
    a.mkdir()
    app.state.work.fetched_by_agent.add("build-a")
    app.state.work._remember()
    a.rename(b)
    start(onnx_at(b))
    own = tmp_path / "agent.state.onnx.json"
    assert json.loads(own.read_text())["models_path"] == str(b)
    several = Settings(key_hash=fingerprint(AGENT_KEY), models_root=str(tmp_path / "root"),
                       engines={"onnx": {"engine_url": "http://127.0.0.1:8190"}, "ollama": {}})
    with pytest.raises(SettingsError, match=f"kept in {b}") as refused:
        start(several)
    assert f"models_path: {b}" in str(refused.value) and str(a) not in str(refused.value)

    # Settings naming one engine under engines:, with a file from before the record: written as it
    # starts, so its directory deleted to free room is no refusal from then on.
    own.write_text('{"pinned_by_agent": [], "fetched_by_agent": ["build-a"]}')
    one = Settings(key_hash=fingerprint(AGENT_KEY), models_root=str(tmp_path / "root"),
                   engines={"onnx": {"engine_url": "http://127.0.0.1:8190"}})
    (tmp_path / "root" / "onnx").mkdir(parents=True)
    start(one)
    assert json.loads(own.read_text())["models_path"] == str(tmp_path / "root" / "onnx")
    (tmp_path / "root" / "onnx").rmdir()
    start(one)


def test_a_directory_named_through_a_link_or_in_another_case_is_the_same_directory(tmp_path):
    """Where the models are is compared as the system finds it (`settings._place`): a path through a
    link, or a case-only change where names ignore case, is never taken for a move."""
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real, target_is_directory=True)
    assert engine_state._same_place(str(real / "onnx"), str(tmp_path / "link" / "onnx"))
    assert engine_state._same_place(str(real / "onnx") + os.sep, str(real / "onnx"))
    assert engine_state._same_place(str(tmp_path / "Models"), str(tmp_path / "models")) == (
        sys.platform == "darwin" or os.name == "nt")
    assert not engine_state._same_place(str(real / "onnx"), str(real / "vllm"))

    # And so at start: a file written through the link starts an agent given the real directory.
    (tmp_path / "agent.state.onnx.json").write_text(json.dumps(
        {"pinned_by_agent": [], "fetched_by_agent": ["build-a"], "models_path": str(tmp_path / "link" / "onnx")}))
    settings = Settings(key_hash=fingerprint(AGENT_KEY), models_root=str(real),
                        engines={"onnx": {"engine_url": "http://127.0.0.1:8190"}, "ollama": {}})
    create_app(settings, probes=LINUX, state_path=tmp_path / "agent.state.json",
               engine_transport=httpx.MockTransport(lambda request: httpx.Response(503)))


def test_an_ollama_that_keeps_its_own_store_is_never_refused_for_a_file_from_before(tmp_path, monkeypatch):
    """An Ollama its owner runs keeps Ollama's own store under engines: as under engine: — there or
    not on this machine, it is where an agent of one engine kept its models too."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # Ollama's own store, not there here
    (tmp_path / "agent.state.ollama.json").write_text('{"pinned_by_agent": ["chat:4b"], "fetched_by_agent": ["chat:4b"]}')
    app = create_app(two_engines_settings(tmp_path), probes=LINUX, state_path=tmp_path / "agent.state.json",
                     engine_transport={"ollama": httpx.ASGITransport(app=FakeOllama().app), "vllm": vllm_engine()})
    assert app.state.engines["ollama"].work.pinned_by_agent == {"chat:4b"}
    assert not Path(OLLAMA_STORE).expanduser().exists()


def two_engines_settings(tmp_path, **machine) -> Settings:
    return Settings(key_hash=fingerprint(AGENT_KEY), models_root=str(tmp_path / "models"),
                    engines={"ollama": {}, "vllm": {}}, **machine)


def test_settings_of_several_engines_never_guess_whose_the_old_state_file_is(tmp_path):
    old = tmp_path / "agent.state.json"
    old.write_bytes(OLD_STATE)
    with pytest.raises(SettingsError, match="cannot be told") as refused:
        create_app(two_engines_settings(tmp_path), probes=LINUX, state_path=old)
    assert "agent.state.<engine>.json" in str(refused.value)
    assert "where that file is there already, start this agent once with that engine alone" in str(refused.value)
    assert "merges the two" in str(refused.value)
    assert old.read_bytes() == OLD_STATE and sorted(p.name for p in tmp_path.iterdir()) == ["agent.state.json"]

    # Its owner renames it to the engine it ran: carried, and nothing refused.
    old.rename(tmp_path / "agent.state.ollama.json")
    app = create_app(two_engines_settings(tmp_path), probes=LINUX, state_path=old)
    assert app.state.engines["ollama"].work.pinned_by_agent == {"m1"}
    assert app.state.engines["vllm"].work.pinned_by_agent == set()

    # A leftover of a carry-over that stopped before its last step is known by its bytes.
    (tmp_path / "agent.state.ollama.json").write_bytes(OLD_STATE)
    old.write_bytes(OLD_STATE)
    create_app(two_engines_settings(tmp_path), probes=LINUX, state_path=old)
    assert not old.exists()
    # Where its models are kept now is written into the file from before (D298).
    assert json.loads((tmp_path / "agent.state.ollama.json").read_text())["models_path"] == OLLAMA_STORE


def test_an_agent_of_auto_carries_the_old_file_into_the_engine_it_ran_before(tmp_path):
    engines = tmp_path / "engines"
    choice = engines / "auto" / "11434" / CHOICE_FILE
    choice.parent.mkdir(parents=True)
    choice.write_text(json.dumps({"engine": "vllm"}))  # vLLM, the last time it started
    old = tmp_path / "agent.state.json"
    old.write_bytes(OLD_STATE)
    settings = Settings(key_hash=fingerprint(AGENT_KEY), engine="auto", install_engines=True,
                        engines_path=str(engines), models_path=str(tmp_path / "models"))
    app = create_app(settings, probes=LINUX, state_path=old,
                     engine_transport=httpx.MockTransport(lambda request: httpx.Response(503)))
    assert set(app.state.engines) == {"ollama"}  # no card here now: it chose Ollama
    # The old file is the pins of the engine that ran — vLLM's — never handed to the one chosen now.
    assert (tmp_path / "agent.state.vllm.json").read_bytes() == OLD_STATE
    assert not old.exists() and not (tmp_path / "agent.state.ollama.json").exists()
    assert app.state.work.pinned_by_agent == set()


def test_serve_carries_the_state_file_beside_the_settings(tmp_path, monkeypatch, capsys):
    import uvicorn

    served = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: served.append(app))
    path = write(tmp_path / "agent.json", {**FIELDS_OF_0_55, "engines_path": str(tmp_path / "engines")})
    (tmp_path / "agent.state.json").write_bytes(OLD_STATE)
    assert cli.main(["-c", str(path), "serve"]) == 0 and served
    assert carried(tmp_path / "agent.state.ollama.json")

    several = write(tmp_path / "two.json", {"key_hash": "x", "engines": {"ollama": {}, "vllm": {}}})
    (tmp_path / "two.state.json").write_bytes(OLD_STATE)
    assert cli.main(["-c", str(several), "serve"]) == 2
    assert "cannot be told" in capsys.readouterr().err


# =====================================================================================
# Two engines in one agent (D214 (4), (5))
# =====================================================================================


def vllm_engine() -> httpx.MockTransport:
    routes = {"/v1/models": {"data": []}, "/version": {"version": "0.0.0-fake"}}
    return httpx.MockTransport(lambda request: httpx.Response(200, json=routes[request.url.path])
                               if request.url.path in routes else httpx.Response(404))


def landed(models_dir: Path, tag: str) -> None:
    """A vLLM build the hub's fetch finished: its files, and the marker it writes last."""
    from gpm_agent import modelhub

    into = modelhub.directory_for(models_dir, tag)
    into.mkdir(parents=True, exist_ok=True)
    (into / "model.safetensors").write_bytes(b"w" * 16)
    (into / modelhub.COMPLETE_MARKER).write_text("16\n")


def two_engine_agent(tmp_path, **machine):
    fake = FakeOllama(available={"chat:4b"})
    app = create_app(two_engines_settings(tmp_path, **machine), probes=LINUX, state_path=tmp_path / "agent.state.json",
                     engine_transport={"ollama": httpx.ASGITransport(app=fake.app), "vllm": vllm_engine()})
    vllm = app.state.engines["vllm"]

    async def from_the_hub(client, tag):
        """In place of the hub: the build lands at once."""
        landed(Path(vllm.settings.models_path), tag)
        yield 16, 16

    vllm.engine.pull = from_the_hub
    return app, fake


async def settle(app) -> None:
    for unit in app.state.engines.values():
        if unit.work._task is not None:
            await unit.work._task


async def test_two_engines_keep_their_own_desired_sets_and_their_own_pins(tmp_path):
    app, fake = two_engine_agent(tmp_path)
    async with asgi(app) as http:
        ollama = await http.put("/agent/v2/engines/ollama/models", json={"tags": ["chat:4b"], "residency": "pinned"})
        vllm = await http.put("/agent/v2/engines/vllm/models", json={"tags": ["org/model"], "residency": "pinned"})
        assert ollama.status_code == vllm.status_code == 200
        await settle(app)
        ollama = (await http.put("/agent/v2/engines/ollama/models",
                                 json={"tags": ["chat:4b"], "residency": "pinned"})).json()
        vllm = (await http.put("/agent/v2/engines/vllm/models",
                               json={"tags": ["org/model"], "residency": "pinned"})).json()
    assert [m["tag"] for m in ollama["models"]] == ["chat:4b"] and ollama["models"][0]["loaded"]
    assert [m["tag"] for m in vllm["models"]] == ["org/model"] and vllm["models"][0]["on_disk"]
    assert vllm["loads_by_restart"] and not ollama["loads_by_restart"]
    assert fake.pinned == {"chat:4b"}
    # Each in its own file, beside the settings.
    pins = json.loads((tmp_path / "agent.state.ollama.json").read_text())
    fetched = json.loads((tmp_path / "agent.state.vllm.json").read_text())
    assert pins["pinned_by_agent"] == ["chat:4b"] and "org/model" not in pins["fetched_by_agent"]
    assert fetched["fetched_by_agent"] == ["org/model"] and fetched["pinned_by_agent"] == []
    # And each engine's models where its own settings put them.
    assert (tmp_path / "models" / "vllm" / "org__model").is_dir()


async def test_one_pull_at_a_time_across_engines(tmp_path):
    app, _ = two_engine_agent(tmp_path)
    ollama, vllm = app.state.engines["ollama"], app.state.engines["vllm"]
    running, most, release = [], [0], asyncio.Event()

    def gated(name, then):
        async def pull(client, tag):
            running.append(name)
            most[0] = max(most[0], len(running))
            await release.wait()
            async for progress in then(client, tag):
                yield progress
            running.remove(name)
        return pull

    ollama.engine.pull = gated("ollama", ollama.engine.pull)
    vllm.engine.pull = gated("vllm", vllm.engine.pull)
    async with asgi(app) as http:
        await http.put("/agent/v2/engines/ollama/models", json={"tags": ["chat:12b"], "residency": "on_demand"})
        await asyncio.sleep(0.05)
        await http.put("/agent/v2/engines/vllm/models", json={"tags": ["org/model"], "residency": "on_demand"})
        await asyncio.sleep(0.05)
        assert running == ["ollama"], "the second engine's pull waits for the first's"
        waiting = (await http.put("/agent/v2/engines/vllm/models",
                                  json={"tags": ["org/model"], "residency": "on_demand"})).json()
        assert waiting["busy"] and waiting["models"][0]["pulling"] is None
        release.set()
        await settle(app)
    assert most == [1] and running == []
    assert ollama.work.pull_lock is vllm.work.pull_lock


async def test_each_engine_finds_the_disk_floor_as_the_pull_before_left_it(tmp_path):
    """The floor is the machine's: a pull of one engine that brings free disk under it stops the
    next pull, whichever engine's, before it begins."""
    free = [100 * 10**9]
    probes = dataclasses.replace(LINUX, disk_usage=lambda path: Usage(500 * 10**9, 0, free[0]))
    fake = FakeOllama()
    app = create_app(two_engines_settings(tmp_path), probes=probes,
                     engine_transport={"ollama": httpx.ASGITransport(app=fake.app), "vllm": vllm_engine()})
    ollama, vllm = app.state.engines["ollama"], app.state.engines["vllm"]
    vllm_pulled, lands = [], asyncio.Event()

    async def fills_the_disk(client, tag):
        await lands.wait()
        free[0] = 5 * 10**9  # under the 10 GB floor once this lands
        yield 1, 1

    async def from_the_hub(client, tag):
        vllm_pulled.append(tag)
        yield 1, 1

    ollama.engine.pull, vllm.engine.pull = fills_the_disk, from_the_hub
    async with asgi(app) as http:
        await http.put("/agent/v2/engines/ollama/models", json={"tags": ["big:1"], "residency": "on_demand"})
        await asyncio.sleep(0.05)
        # Asked while the first engine's pull runs, with the disk still above the floor.
        await http.put("/agent/v2/engines/vllm/models", json={"tags": ["org/model"], "residency": "on_demand"})
        await asyncio.sleep(0.05)
        lands.set()
        await settle(app)
        state = (await http.put("/agent/v2/engines/vllm/models",
                                json={"tags": ["org/model"], "residency": "on_demand"})).json()
    assert vllm_pulled == [] and "floor" in state["models"][0]["error"]


async def test_a_tag_dropped_from_the_set_while_its_pull_waited_its_turn_is_not_pulled(tmp_path):
    app, _ = two_engine_agent(tmp_path)
    ollama, vllm = app.state.engines["ollama"], app.state.engines["vllm"]
    release, vllm_pulled = asyncio.Event(), []
    ollamas_own = ollama.engine.pull

    async def held(client, tag):
        await release.wait()
        async for progress in ollamas_own(client, tag):
            yield progress

    async def from_the_hub(client, tag):
        vllm_pulled.append(tag)
        landed(Path(vllm.settings.models_path), tag)
        yield 16, 16

    ollama.engine.pull, vllm.engine.pull = held, from_the_hub
    async with asgi(app) as http:
        await http.put("/agent/v2/engines/ollama/models", json={"tags": ["chat:12b"], "residency": "on_demand"})
        await asyncio.sleep(0.05)
        await http.put("/agent/v2/engines/vllm/models", json={"tags": ["org/old"], "residency": "on_demand"})
        await asyncio.sleep(0.05)  # vLLM's pass waits its turn, to pull org/old
        await http.put("/agent/v2/engines/vllm/models", json={"tags": ["org/new"], "residency": "on_demand"})
        release.set()
        await settle(app)
        assert vllm_pulled == [], "org/old left the set while it waited; org/new waits for the next pass"
        await http.put("/agent/v2/engines/vllm/models", json={"tags": ["org/new"], "residency": "on_demand"})
        await settle(app)
        state = (await http.put("/agent/v2/engines/vllm/models", json={"tags": ["org/new"], "residency": "on_demand"})).json()
    assert vllm_pulled == ["org/new"] and state["models"][0]["error"] is None


class Stalls(httpx.AsyncByteStream):
    """A body that sends what it is given, and then nothing, for ever — a laptop asleep mid-download."""

    def __init__(self, first: bytes):
        self.first = first

    async def __aiter__(self):
        yield self.first
        await asyncio.Event().wait()


class OllamaWhosePullsStall(httpx.AsyncBaseTransport):
    """The fake Ollama, but a pull sends its first line and then nothing."""

    def __init__(self, fake: FakeOllama):
        self.fake = httpx.ASGITransport(app=fake.app)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/pull":
            frame = {"status": "pulling", "digest": "sha256:layer", "total": 10**9, "completed": 10**6}
            return httpx.Response(200, stream=Stalls((json.dumps(frame) + "\n").encode()))
        return await self.fake.handle_async_request(request)


class OllamaThatNeverAnswersPulls(OllamaWhosePullsStall):
    """The fake Ollama, but a pull is taken and never answered — not even its headers."""

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/pull":
            await asyncio.Event().wait()
        return await self.fake.handle_async_request(request)


@pytest.mark.parametrize("ollama, said", [(OllamaWhosePullsStall, "moved no further for"),
                                          (OllamaThatNeverAnswersPulls, "did not answer the pull of chat:12b")])
async def test_a_pull_that_stalls_is_stopped_and_the_next_engines_pull_then_runs(tmp_path, monkeypatch, ollama, said):
    monkeypatch.setattr(agent_engines, "OLLAMA_PULL_STALL_S", 0.3)
    app = create_app(two_engines_settings(tmp_path), probes=LINUX,
                     engine_transport={"ollama": ollama(FakeOllama()), "vllm": vllm_engine()})
    vllm = app.state.engines["vllm"]

    async def from_the_hub(client, tag):
        landed(Path(vllm.settings.models_path), tag)
        yield 16, 16

    vllm.engine.pull = from_the_hub
    async with asgi(app) as http:
        await http.put("/agent/v2/engines/ollama/models", json={"tags": ["chat:12b"], "residency": "on_demand"})
        await asyncio.sleep(0.05)
        await http.put("/agent/v2/engines/vllm/models", json={"tags": ["org/model"], "residency": "on_demand"})
        async with asyncio.timeout(10):  # without the deadline, the second pull would wait for ever
            await settle(app)
        ollama_state = (await http.put("/agent/v2/engines/ollama/models",
                                       json={"tags": ["chat:12b"], "residency": "on_demand"})).json()
        vllm_state = (await http.put("/agent/v2/engines/vllm/models",
                                     json={"tags": ["org/model"], "residency": "on_demand"})).json()
    assert said in ollama_state["models"][0]["error"]
    assert ollama_state["models"][0]["retry_in_s"] is not None, "a failure, tried again later"
    assert vllm_state["models"][0]["on_disk"] and not app.state.engines["vllm"].work.pull_lock.locked()


FOREVER = object()


class Said(httpx.AsyncByteStream):
    """Ollama's pull as a script: each step a frame it sends, a pause in seconds, or FOREVER — the
    last frame sent again every 5 ms for ever, as Ollama does while a download does not move."""

    def __init__(self, *steps):
        self.steps = steps

    async def __aiter__(self):
        last = b""
        for step in self.steps:
            if isinstance(step, (int, float)):
                await asyncio.sleep(step)
            elif step is FOREVER:
                while True:
                    yield last
                    await asyncio.sleep(0.005)
            else:
                last = (json.dumps(step) + "\n").encode()
                yield last


async def pulled(tmp_path, *steps):
    """What Ollama's pull of one tag yields, Ollama saying `steps`."""
    ollama = agent_engines.OllamaFacts(Settings(key_hash="x", models_path=str(tmp_path / "ollama")))
    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=Said(*steps)))
    async with httpx.AsyncClient(transport=transport, base_url="http://ollama") as client, asyncio.timeout(10):
        return [step async for step in ollama._pull(client, "chat:12b")]


def layer(done: int, size: int = 10**9) -> dict:
    return {"status": "pulling layer", "digest": "sha256:layer", "total": size, "completed": done}


async def test_an_ollama_pull_that_says_the_same_line_over_and_over_is_stopped(tmp_path, monkeypatch):
    """Ollama sends a line every 60 ms while it downloads, bytes or none — and tries a stalled part again
    for as long as it takes: a pull through a proxy that hangs would hold the machine's turn for ever."""
    monkeypatch.setattr(agent_engines, "OLLAMA_PULL_STALL_S", 0.3)
    # Moving, if slowly — a line each 0.1 s, each with more bytes, longer in all than the limit: kept.
    moving = [step for done in range(1, 7) for step in (layer(done * 10**8), 0.1)]
    assert len(await pulled(tmp_path, *moving, {"status": "success"})) == 6
    # Then the same line again and again: stopped.
    with pytest.raises(agent_engines.EngineRefused, match="pull of chat:12b moved no further for 0 s"):
        await pulled(tmp_path, *moving, FOREVER)
    # A new status is a step too: a pull that has every byte and is writing its manifest is moving.
    steps = (layer(10**9), 0.2, {"status": "writing manifest"}, 0.2, {"status": "success"})
    assert await pulled(tmp_path, *steps) == [(10**9, 10**9)]


async def test_ollamas_check_of_a_models_digest_has_time_by_the_models_size(tmp_path, monkeypatch):
    """Once every byte is here, Ollama reads the model back to check its digest and says nothing
    until it is done: a stop then does not stop Ollama, which may keep a model never recorded."""
    monkeypatch.setattr(agent_engines, "OLLAMA_PULL_STALL_S", 0.2)
    monkeypatch.setattr(agent_engines, "OLLAMA_VERIFY_S_PER_GB", 1.0)
    checked = (layer(10**9), {"status": agent_engines.OLLAMA_VERIFYING}, 0.6, {"status": "writing manifest"},
               {"status": "success"})
    assert await pulled(tmp_path, *checked) == [(10**9, 10**9)], "0.6 s, within 0.2 s and 1 s for its gigabyte"
    # A check that outlasts even that: stopped.
    monkeypatch.setattr(agent_engines, "OLLAMA_VERIFY_S_PER_GB", 0.1)
    with pytest.raises(agent_engines.EngineRefused, match="moved no further"):
        await pulled(tmp_path, layer(10**9), {"status": agent_engines.OLLAMA_VERIFYING}, 30)


async def test_a_transfer_from_the_hub_that_stalls_is_stopped_and_what_arrived_is_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(modelhub, "HUB_STALL_S", 0.3)

    def hub(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/api/models/"):
            return httpx.Response(200, json=[{"type": "file", "path": "model.safetensors", "size": 3 * modelhub._CHUNK}])
        return httpx.Response(200, stream=Stalls(b"w" * modelhub._CHUNK))

    async with httpx.AsyncClient(transport=httpx.MockTransport(hub)) as client:
        with pytest.raises(modelhub.HubRefused, match="nothing came from the hub for .* the next attempt resumes it"):
            async with asyncio.timeout(10):
                async for _ in modelhub.fetch("org/model", tmp_path, client=client):
                    pass
    assert (modelhub.directory_for(tmp_path, "org/model") / "model.safetensors").stat().st_size == modelhub._CHUNK


class Slowly(httpx.AsyncByteStream):
    """A body sent a little at a time, each piece a while after the last."""

    def __init__(self, pieces: list[bytes], pause: float):
        self.pieces, self.pause = pieces, pause

    async def __aiter__(self):
        for piece in self.pieces:
            await asyncio.sleep(self.pause)
            yield piece


def hub_of(file: Callable[[httpx.Request], httpx.Response], size: int) -> httpx.MockTransport:
    def hub(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/api/models/"):
            return httpx.Response(200, json=[{"type": "file", "path": "model.safetensors", "size": size}])
        return file(request)

    return httpx.MockTransport(hub)


async def test_a_slow_transfer_from_the_hub_that_is_moving_is_never_stopped(tmp_path, monkeypatch):
    """The limit is on any byte arriving, not on a whole chunk's: 10 kB over a second, against half a
    second's limit, lands whole."""
    monkeypatch.setattr(modelhub, "HUB_STALL_S", 0.5)
    pieces = [bytes([n]) * 1000 for n in range(10)]
    transport = hub_of(lambda request: httpx.Response(200, stream=Slowly(pieces, 0.1)), 10_000)
    async with httpx.AsyncClient(transport=transport) as client, asyncio.timeout(10):
        async for _ in modelhub.fetch("org/model", tmp_path, client=client):
            pass
    assert (modelhub.directory_for(tmp_path, "org/model") / "model.safetensors").read_bytes() == b"".join(pieces)


async def test_a_transfer_from_the_hub_says_what_moved_once_a_chunk_more_has_and_at_the_end(tmp_path):
    """Each step said is a look at the disk's floor by the caller: one each 1 MiB, not each read."""
    piece = 64 * 1024
    size = 5 * modelhub._CHUNK // 2  # 2.5 MiB, in 40 reads
    transport = hub_of(lambda request: httpx.Response(200, stream=Slowly([b"w" * piece] * (size // piece), 0)), size)
    async with httpx.AsyncClient(transport=transport) as client:
        said = [step async for step in modelhub.fetch("org/model", tmp_path, client=client)]
    assert said == [(modelhub._CHUNK, size), (2 * modelhub._CHUNK, size), (size, size), (size, size)]
    assert (modelhub.directory_for(tmp_path, "org/model") / "model.safetensors").stat().st_size == size


class StopsReading(httpx.AsyncByteStream):
    """A body whose transport gives up a read part-way, as httpx does past its read timeout."""

    def __init__(self, first: bytes):
        self.first = first

    async def __aiter__(self):
        yield self.first
        raise httpx.ReadTimeout("timed out")


@pytest.mark.parametrize("when", ["before the answer", "part-way through the file"])
async def test_a_hub_transfer_whose_transport_times_out_is_said_as_stalled_and_resumed(tmp_path, when):
    def file(request: httpx.Request) -> httpx.Response:
        if when == "before the answer":
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, stream=StopsReading(b"w" * 4096))

    async with httpx.AsyncClient(transport=hub_of(file, 3 * 4096)) as client:
        with pytest.raises(modelhub.HubRefused, match="nothing came from the hub for .* the next attempt resumes it"):
            async for _ in modelhub.fetch("org/model", tmp_path, client=client):
                pass
    if when == "part-way through the file":
        assert (modelhub.directory_for(tmp_path, "org/model") / "model.safetensors").stat().st_size == 4096


@pytest.mark.parametrize("method, path", [
    ("PUT", "models"), ("DELETE", "models"), ("POST", "models/unload"), ("POST", "engine"),
    ("PUT", "engine/version"), ("PUT", "model-file"),
])
async def test_an_engines_verb_under_its_own_name_needs_the_agents_key(tmp_path, method, path):
    app, fake = two_engine_agent(tmp_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://agent") as stranger:
        bare = await stranger.request(method, f"/agent/v2/engines/ollama/{path}", json={"tags": ["chat:4b"]})
        wrong = await stranger.request(method, f"/agent/v2/engines/ollama/{path}", json={"tags": ["chat:4b"]},
                                       headers={"Authorization": "Bearer gpmg_" + "b" * 64})
    assert bare.status_code == wrong.status_code == 401
    assert fake.pulls == 0 and app.state.engines["ollama"].work.desired.tags == ()


class OneRelease:
    """An engine's releases: any version asked for, staged at once — each stage noted."""

    engine, signature = "ollama", "not checked"

    def __init__(self):
        self.stages = []

    async def latest(self, http):
        return installs.Release("1.0.0", "v1.0.0", ())

    async def release(self, http, version):
        return installs.Release(version, f"v{version}", ())

    async def stage(self, http, release, into, progress, room=None):
        self.stages.append(release.version)
        (into / "ollama").write_text("")

    def program(self, version_dir):
        return version_dir / "ollama"


class RunsWhatItIsGiven:
    """A server that starts as the version it is given, and stops."""

    foreign_reason = ""

    def __init__(self):
        self.version = None

    def ours(self, *, fresh=False):
        return self.version is not None

    def running_version(self):
        return self.version

    def unread(self):
        return False

    async def foreign(self):
        return False

    async def start(self, program, version, timeout_s):
        self.version = version
        return None

    async def stop(self):
        self.version = None


async def test_an_engine_is_installed_only_in_the_machines_turn_at_its_disk(tmp_path):
    source = OneRelease()
    installer = installs.Installer(source, tmp_path / "engines" / "ollama" / "11434", RunsWhatItIsGiven())
    settings = Settings(key_hash=fingerprint(AGENT_KEY), models_root=str(tmp_path / "models"),
                        engines={"ollama": {"install_engines": True}, "vllm": {}})
    app = create_app(settings, probes=LINUX, installer={"ollama": installer},
                     engine_transport={"ollama": httpx.ASGITransport(app=FakeOllama().app), "vllm": vllm_engine()})
    turn = app.state.engines["vllm"].work.pull_lock
    assert installer.write_lock is turn is app.state.engines["ollama"].work.pull_lock

    await turn.acquire()  # vLLM's pull has the disk
    await installer.want("1.0.0", False)
    async with asyncio.timeout(10):  # the install starts in the background: wait until it waits its turn
        while (installer.state()["working"] or {}).get("step") != "waiting":
            await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)
    assert source.stages == [] and installer.state()["working"]["step"] == "waiting"
    turn.release()
    async with asyncio.timeout(10):
        await installer.finished()
    assert source.stages == ["1.0.0"] and installer.record.running == "1.0.0"


ONNX_FILE = b"\x08\x08" + bytes(range(256)) * 50


def onnx_and_ollama(tmp_path):
    settings = Settings(key_hash=fingerprint(AGENT_KEY), models_root=str(tmp_path / "models"),
                        engines={"onnx": {}, "ollama": {}})
    return create_app(settings, probes=LINUX, engine_transport={
        "ollama": httpx.ASGITransport(app=FakeOllama().app),
        "onnx": httpx.MockTransport(lambda request: httpx.Response(503)),
    })


async def test_a_file_the_pool_sends_waits_for_no_pull_and_is_refused_as_busy_until_the_turn_is_free(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_app, "UPLOAD_WAITS_S", 0.05)
    app = onnx_and_ollama(tmp_path)
    turn = app.state.engines["ollama"].work.pull_lock
    headers = {"X-GPM-SHA256": hashlib.sha256(ONNX_FILE).hexdigest(), "Content-Length": str(len(ONNX_FILE))}
    async with asgi(app) as http:
        await turn.acquire()  # Ollama's pull has the disk
        busy = await http.put("/agent/v2/engines/onnx/model-file", content=ONNX_FILE, headers=headers)
        turn.release()
        taken = await http.put("/agent/v2/engines/onnx/model-file", content=ONNX_FILE, headers=headers)
    assert busy.status_code == 409 and busy.json()["error"] == "busy" and "writing to this machine's disk" in busy.json()["detail"]
    assert taken.status_code == 200, taken.text
    assert not turn.locked()


def onnx_alone(tmp_path):
    """An agent of one engine, ONNX, as `gpm-agent init --engine onnx` writes it."""
    settings = Settings(key_hash=fingerprint(AGENT_KEY), engine="onnx", engine_url="http://127.0.0.1:8190",
                        models_path=str(tmp_path / "models" / "onnx"))
    return create_app(settings, probes=LINUX, engine_transport=httpx.MockTransport(lambda request: httpx.Response(503)))


@pytest.mark.parametrize("agent", [onnx_and_ollama, onnx_alone])
async def test_a_file_the_pool_sends_that_stalls_is_stopped_and_gives_the_turn_back(tmp_path, monkeypatch, agent):
    monkeypatch.setattr(agent_app, "UPLOAD_STALL_S", 0.2)
    app = agent(tmp_path)
    turn = app.state.engines["onnx"].work.pull_lock

    async def then_nothing():
        yield ONNX_FILE[:100]
        await asyncio.Event().wait()

    headers = {"X-GPM-SHA256": hashlib.sha256(ONNX_FILE).hexdigest(), "Content-Length": str(len(ONNX_FILE))}
    async with asgi(app) as http:
        async with asyncio.timeout(10):
            stalled = await http.put("/agent/v2/engines/onnx/model-file", content=then_nothing(), headers=headers)
    assert stalled.status_code == 408 and stalled.json()["error"] == "upload_stalled"
    assert not turn.locked() and not list((tmp_path / "models" / "onnx").glob(".incoming-*"))


async def test_a_file_whose_sender_goes_away_part_way_gives_the_turn_back(tmp_path):
    app = onnx_and_ollama(tmp_path)
    turn = app.state.engines["onnx"].work.pull_lock
    headers = {**HEADERS, "host": "agent", "x-gpm-sha256": hashlib.sha256(ONNX_FILE).hexdigest(),
               "content-length": str(len(ONNX_FILE))}
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "PUT", "scheme": "http",
             "path": "/agent/v2/engines/onnx/model-file", "raw_path": b"/agent/v2/engines/onnx/model-file",
             "query_string": b"", "root_path": "", "client": ("127.0.0.1", 50000), "server": ("agent", 80),
             "headers": [(name.lower().encode(), value.encode()) for name, value in headers.items()]}
    said = [{"type": "http.request", "body": ONNX_FILE[:100], "more_body": True}, {"type": "http.disconnect"}]
    held = []

    async def receive():
        held.append(turn.locked())
        if said:
            return said.pop(0)
        await asyncio.Event().wait()

    async def send(message):
        pass

    async with asyncio.timeout(10):
        try:
            await app(scope, receive, send)
        except Exception:  # noqa: BLE001 - however the app ends a request whose sender left, the turn is what is asked
            pass
    assert held == [True, True], "the file was read in the machine's turn"
    assert not turn.locked() and not list((tmp_path / "models" / "onnx").glob(".incoming-*"))
    async with asgi(app) as http:
        taken = await http.put("/agent/v2/engines/onnx/model-file", content=ONNX_FILE,
                               headers={"X-GPM-SHA256": headers["x-gpm-sha256"], "Content-Length": str(len(ONNX_FILE))})
    assert taken.status_code == 200, taken.text


async def test_an_agent_of_one_engine_installs_and_takes_files_beside_its_pulls_as_it_always_did(tmp_path):
    """The turn keeps different engines off the disk at once; an agent of one engine has no other, and
    its install and a file the pool sends never wait for its own pulls — on a rented machine, the
    engine and the first models come together, and a file is never refused as busy."""
    source = OneRelease()
    installer = installs.Installer(source, tmp_path / "engines" / "ollama" / "11434", RunsWhatItIsGiven())
    app = create_app(Settings(key_hash=fingerprint(AGENT_KEY), install_engines=True), probes=LINUX,
                     installer=installer, engine_transport=httpx.ASGITransport(app=FakeOllama().app))
    pulls = app.state.work.pull_lock
    assert installer.write_lock is not pulls
    await pulls.acquire()  # a pull runs
    try:
        await installer.want("1.0.0", False)
        async with asyncio.timeout(10):
            await installer.finished()
        assert source.stages == ["1.0.0"] and installer.record.running == "1.0.0", "installed while the pull ran"
    finally:
        pulls.release()

    files = onnx_alone(tmp_path)
    pulls = files.state.work.pull_lock
    headers = {"X-GPM-SHA256": hashlib.sha256(ONNX_FILE).hexdigest(), "Content-Length": str(len(ONNX_FILE))}
    await pulls.acquire()  # a pull runs
    try:
        async with asgi(files) as http, asyncio.timeout(10):
            taken = await http.put("/agent/v1/model-file", content=ONNX_FILE, headers=headers)
    finally:
        pulls.release()
    assert taken.status_code == 200, taken.text


async def test_one_engine_whose_facts_fail_says_so_in_its_own_section_and_the_others_answer(tmp_path, pools_view, caplog):
    app, _ = two_engine_agent(tmp_path)
    vllm = app.state.engines["vllm"]

    async def broken():
        raise RuntimeError("its record could not be read")

    async with asgi(app) as http:
        before = (await http.get("/agent/v2/facts")).json()
        vllm.facts = broken
        with caplog.at_level(logging.WARNING, logger="gpm_agent"):
            answers = [await http.get("/agent/v2/facts"), await http.get("/agent/v2/facts")]
            v1 = await http.get("/agent/v1/facts")
    assert [answer.status_code for answer in answers] == [200, 200] and v1.status_code == 200
    after = answers[-1].json()
    assert after["engines"]["ollama"] == before["engines"]["ollama"], "the engine that works, as it was"
    failed = after["engines"]["vllm"]
    assert failed["engine"] == {"name": "vllm", "answers": False,
                                "detail": "this engine's facts could not be read: its record could not be read"}
    assert failed["error"] == failed["engine"]["detail"] and failed["disk"] is None
    assert v1.json()["engines"]["vllm"]["engine"]["answers"] is False
    assert caplog.text.count("the facts of vllm could not be read") == 1, "said once, not every pass"
    # Today's pool, which speaks protocol 1, still refuses this agent in its own words — never a fault.
    seen = await pool_agents.ask(pools_view, transport=httpx.ASGITransport(app=app))
    assert not seen.reachable and "speaks protocol 2" in seen.detail

    # An agent of one engine answers protocol 1 as it always has: its engine's facts, or no answer.
    alone = create_app(Settings(key_hash=fingerprint(AGENT_KEY)), probes=LINUX,
                       engine_transport=httpx.ASGITransport(app=FakeOllama().app))
    alone.state.engines["ollama"].facts = broken
    with pytest.raises(RuntimeError, match="its record could not be read"):
        async with asgi(alone) as http:
            await http.get("/agent/v1/facts")


async def test_an_agent_of_several_engines_speaks_protocol_2_and_refuses_protocol_1(tmp_path):
    app, _ = two_engine_agent(tmp_path)
    async with asgi(app) as http:
        v1 = await http.get("/agent/v1/facts")
        v2 = (await http.get("/agent/v2/facts")).json()
        refused = [await http.put("/agent/v1/models", json={"tags": [], "residency": "on_demand"}),
                   await http.post("/agent/v1/models/unload", json={"tag": "chat:4b"}),
                   await http.post("/agent/v1/engine", json={"settings": None}),
                   await http.put("/agent/v1/engine/version", json={"version": "latest", "switch": False}),
                   await http.post("/agent/v1/heartbeat"),
                   await http.request("DELETE", "/agent/v1/models", json={"tag": "chat:4b"})]
        unknown = await http.put("/agent/v2/engines/pytorch/models", json={"tags": [], "residency": "on_demand"})
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://agent") as stranger:
            unauthenticated = await stranger.put("/agent/v2/engines/pytorch/models", json={})
    # Its facts still answer on protocol 1, saying 2 — what a pool of protocol 1 refuses it by.
    assert v1.status_code == 200 and v1.json()["agent"]["protocol"] == "2" and v1.json()["agent"]["protocols"] == ["2"]
    assert v1.json()["engines"].keys() == v2["engines"].keys()
    assert all(answer.status_code == 404 and answer.json()["error"] == "several_engines" for answer in refused)
    assert unknown.status_code == 404 and unknown.json()["error"] == "no_such_engine"
    assert unauthenticated.status_code == 401  # which engines it runs is said only to its key
    # The machine's once, each engine's under its name.
    assert sorted(v2["engines"]) == ["ollama", "vllm"] and v2["allows"] == {"delete": True}
    assert v2["engines"]["ollama"]["engine"]["name"] == "ollama" and v2["engines"]["vllm"]["engine"]["name"] == "vllm"
    assert v2["engines"]["vllm"]["disk"]["path"] == str(tmp_path / "models" / "vllm")
    assert {"os", "memory", "accelerators", "machine_id", "cards_unread", "min_free_disk_bytes"} <= set(v2)
    assert "engine" not in v2 and "disk" not in v2


async def test_each_engine_is_reached_on_its_own_port_in_its_band(tmp_path):
    app, _ = two_engine_agent(tmp_path)
    for name, unit in app.state.engines.items():
        port = httpx.URL(str(unit.client.base_url)).port
        assert port == ports.BANDS[name] and port in ports.band(name)


class Keeper:
    """An installer that installs nothing: each look at its engine counted."""

    def __init__(self, closing_fails=False):
        self.server = SimpleNamespace(engine=None, ours=lambda: True, pool_environment=lambda: None)
        self.looks = 0
        self.closing_fails = closing_fails
        self.closed = False

    async def ensure_running(self):
        self.looks += 1

    def state(self):
        return {"allowed": True}

    async def aclose(self):
        self.closed = True
        if self.closing_fails:
            raise RuntimeError("this engine's installer could not close")


async def test_each_engine_has_its_own_keeper_installer_and_restart_lock(tmp_path):
    keepers = {"ollama": Keeper(), "vllm": Keeper()}
    settings = Settings(key_hash=fingerprint(AGENT_KEY), models_root=str(tmp_path / "models"),
                        engines={"ollama": {"install_engines": True}, "vllm": {"install_engines": True}})
    app = create_app(settings, probes=LINUX, installer=keepers,
                     engine_transport={"ollama": httpx.ASGITransport(app=FakeOllama().app), "vllm": vllm_engine()})
    units = app.state.engines
    assert units["ollama"].installer is keepers["ollama"] and units["vllm"].installer is keepers["vllm"]
    assert units["ollama"].control._lock is not units["vllm"].control._lock

    await units["ollama"].look()
    assert (keepers["ollama"].looks, keepers["vllm"].looks) == (1, 0)
    async with app.router.lifespan_context(app):
        for _ in range(50):
            if keepers["vllm"].looks:
                break
            await asyncio.sleep(0.01)
    assert keepers["vllm"].looks >= 1 and keepers["ollama"].looks >= 2


async def test_every_engine_is_closed_when_the_agent_stops_whatever_another_raised(tmp_path):
    keepers = {"ollama": Keeper(closing_fails=True), "vllm": Keeper()}
    settings = Settings(key_hash=fingerprint(AGENT_KEY), models_root=str(tmp_path / "models"),
                        engines={"ollama": {"install_engines": True}, "vllm": {"install_engines": True}})
    app = create_app(settings, probes=LINUX, installer=keepers,
                     engine_transport={"ollama": httpx.ASGITransport(app=FakeOllama().app), "vllm": vllm_engine()})
    with pytest.raises(RuntimeError, match="could not close"):
        async with app.router.lifespan_context(app):
            pass
    assert keepers["ollama"].closed and keepers["vllm"].closed
    assert app.state.engines["vllm"].client.is_closed


# =====================================================================================
# Today's pool against this agent, and a pool against an agent of before
# =====================================================================================


@pytest.fixture
def pools_view(monkeypatch):
    monkeypatch.setenv("STAGE3_AGENT_KEY", AGENT_KEY)
    return AgentConfig(url="http://127.0.0.1:8095", bearer_env="STAGE3_AGENT_KEY")


async def test_todays_pool_drives_an_agent_of_one_engine_as_it_always_did(pools_view):
    fake = FakeOllama(resident={"m1"}, available={"m2"})
    app = create_app(Settings(key_hash=fingerprint(AGENT_KEY)), probes=LINUX,
                     engine_transport=httpx.ASGITransport(app=fake.app))
    to_agent = httpx.ASGITransport(app=app)

    view = await pool_agents.ask(pools_view, transport=to_agent)
    assert view.reachable and view.facts["engine"]["models_loaded"] == ["m1"]
    held = await pool_agents.hold(pools_view, ["m1", "m2"], "on_demand", transport=to_agent)
    assert held is not None and [m["tag"] for m in held["models"]] == ["m1", "m2"]
    await app.state.work._task
    status, answer = await pool_agents.unload_model(pools_view, "m1", transport=to_agent)
    assert status == 200 and answer["unloaded"]
    status, answer = await pool_agents.delete_model(pools_view, "m2", transport=to_agent)
    assert (status, answer["error"]) == (409, "model_required")
    status, answer = await pool_agents.restart_engine(pools_view, None, transport=to_agent)
    assert (status, answer["error"]) == (409, "owner_has_not_enabled_restart")
    assert (await pool_agents.set_engine_version(pools_view, "latest", transport=to_agent))[0] == 403
    assert "409" in await pool_agents.beat(pools_view, transport=to_agent)
    refused = await pool_agents.send_file(pools_view, "0" * 64, 1, b"x", transport=to_agent)
    assert refused == "the agent refused the file (409): ollama takes no files from the pool; its builds come from a hub"


async def test_todays_pool_refuses_an_agent_of_several_engines_in_its_own_words(tmp_path, pools_view):
    app, fake = two_engine_agent(tmp_path)
    to_agent = httpx.ASGITransport(app=app)
    view = await pool_agents.ask(pools_view, transport=to_agent)
    assert not view.reachable and view.detail == "the agent speaks protocol 2; this pool speaks 1"
    # And were it to send a set regardless, nothing is held.
    assert await pool_agents.hold(pools_view, ["chat:4b"], "pinned", transport=to_agent) is None
    assert all(unit.work.desired.tags == () for unit in app.state.engines.values()) and fake.pinned == set()


async def test_a_pool_reads_an_agent_of_before_protocol_2_as_it_always_has(pools_view):
    """An agent of 0.55.0 says no `protocols` and no `id`: read as the protocol 1 it speaks — what
    the pool's side of protocol 2 keeps, choosing 2 only where an agent offers it (D214 (4))."""
    fake = FakeOllama(resident={"m1"})
    app = create_app(Settings(key_hash=fingerprint(AGENT_KEY)), probes=LINUX,
                     engine_transport=httpx.ASGITransport(app=fake.app))

    async def as_before(scope, receive, send):
        if scope["type"] == "http" and scope["path"].startswith("/agent/v2/"):
            await send({"type": "http.response.start", "status": 404, "headers": []})
            await send({"type": "http.response.body", "body": b"Not Found"})
            return
        chunks = []

        async def keep(message):
            chunks.append(message)

        await app(scope, receive, keep)
        start, *bodies = chunks
        body = b"".join(m.get("body", b"") for m in bodies)
        if scope["path"].endswith("/facts"):
            said = json.loads(body)
            said["agent"] = {"version": "0.55.0", "protocol": "1"}
            body = json.dumps(said).encode()
            start = {**start, "headers": [(k, v) for k, v in start["headers"] if k != b"content-length"]
                     + [(b"content-length", str(len(body)).encode())]}
        await send(start)
        await send({"type": "http.response.body", "body": body})

    to_old_agent = httpx.ASGITransport(app=as_before)
    view = await pool_agents.ask(pools_view, transport=to_old_agent)
    assert view.reachable and "protocols" not in view.facts["agent"]
    assert (await pool_agents.hold(pools_view, ["m1"], "on_demand", transport=to_old_agent)) is not None
