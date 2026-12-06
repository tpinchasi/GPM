"""One agent, made per engine inside (S20 stage 3; D214 (1), (4), (5); host-agent §2.1, §7).

An agent of today's shape — `engine: X` — must load and behave exactly as before: its settings, its
protocol 1 paths and facts, its pins. An agent that names its engines keeps each engine's own (its
desired set, its pins file, its keeper and installer, its restart lock, its models path) and shares
the machine's (one pull at a time, the disk floor, the memory reserve, one table of ports). Today's
pool, which speaks protocol 1 alone, drives the first unchanged and refuses the second in its own
words. No engine runs: fakes answer for them, and nothing is fetched or installed.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import httpx
import pytest
from gpm_agent import cli, ports
from gpm_agent import facts as agent_facts
from gpm_agent import settings as agent_settings
from gpm_agent.settings import Settings, SettingsError, fingerprint, load, save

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
