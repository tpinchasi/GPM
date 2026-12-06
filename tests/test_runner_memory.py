"""A loaded Ollama model counted at its runner's physical footprint on a Mac (D288): the runner found
among the server's children or this user's processes by the file it was started on, read from the
system, and Ollama's own figure taken as said where none is found — never its size on disk there.
Against stand-in processes, but for one check of the system's own answers on a Mac."""

import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Optional

import httpx
import pytest
from gpm_agent import ollama_cards, runner_memory
from gpm_agent.engines import OllamaFacts, counted_size, sizes_on_disk
from gpm_agent.runner_memory import for_this_system as system_runners

E4B = "gemma4:e4b-it-qat"
QWEN = "qwen4:35b-a3b"
FOOTPRINT = 2_080_003_448  # what the reader gave for the live E4B runner; vmmap said 1.9 GB (D288)
SAID = 650_000_000          # Ollama 0.40.21's `/api/ps` figure for it
ON_DISK = 5_207_249_170     # its manifest: model 4,215,695,776 + projector 991,552,320


def hexed(seed: str) -> str:
    return (seed * 64)[:64]


def stored(store: Path, tag: str, seed: str) -> Path:
    """`tag`'s manifest in `store`, naming one model layer, and that layer's file."""
    name, _, version = tag.partition(":")
    manifest = store / "manifests" / "registry.ollama.ai" / "library" / name / (version or "latest")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    model = f"sha256:{hexed(seed)}"
    manifest.write_text(json.dumps({"schemaVersion": 2, "layers": [
        {"mediaType": "application/vnd.ollama.image.model", "digest": model, "size": 4_215_695_776},
        {"mediaType": "application/vnd.ollama.image.projector", "digest": f"sha256:{hexed('f')}", "size": 991_552_320},
    ]}))
    blob = store / "blobs" / f"sha256-{hexed(seed)}"
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(b"weights")
    return blob


def runner_argv(blob: Path) -> list[str]:
    return ["/opt/ollama/llama-server", "--model", str(blob), "--port", "50123",
            "--mmproj", str(blob.parent / f"sha256-{hexed('f')}")]


class StandInRunners:
    """This user's processes as a test sets them — by number, its parent and arguments — and what
    each holds; a process `alive` says has ended answers nothing, as the system's would."""

    def __init__(self, processes=None, footprints=None, *, alive=lambda pid: True):
        self.listed: dict[int, tuple[int, list[str]]] = dict(processes or {})
        self.sizes: dict[int, int] = dict(footprints or {})
        self.alive = alive
        self.asked: list[Optional[int]] = []

    def processes(self, parent):
        self.asked.append(parent)
        return [(pid, argv) for pid, (ppid, argv) in self.listed.items()
                if self.alive(pid) and (parent is None or ppid == parent)]

    def footprint(self, pid):
        return self.sizes.get(pid) if self.alive(pid) else None


# --- reading the system's answers ---


def procargs(argv: list[str], environment: list[str] = ()) -> bytes:
    """A `kern.procargs2` answer: the argument count, the program's path and its padding, the
    arguments, then the environment."""
    words = b"".join(word.encode() + b"\0" for word in [*argv, *environment])
    return len(argv).to_bytes(4, sys.byteorder) + b"/opt/ollama/llama-server\0\0\0\0" + words


def test_a_processs_arguments_are_read_without_its_environment():
    argv = ["llama-server", "--model", "/store/blobs/sha256-ab", "--port", "1"]
    assert runner_memory.read_procargs(procargs(argv, ["HOME=/Users/someone", "OLLAMA_HOST=127.0.0.1"])) == argv
    assert runner_memory.read_procargs(b"") is None
    assert runner_memory.read_procargs((0).to_bytes(4, sys.byteorder) + b"/x\0a\0") is None
    assert runner_memory.read_procargs((5).to_bytes(4, sys.byteorder) + b"/x\0\0a\0b") is None, "fewer than it counts"
    assert runner_memory.read_procargs((1).to_bytes(4, sys.byteorder) + b"/x") is None, "no end to the path"


@pytest.mark.parametrize(("argv", "found"), [
    (["llama-server", "--model", "/s/blobs/sha256-a", "--mmproj", "/s/blobs/sha256-b"], "/s/blobs/sha256-a"),
    (["ollama", "runner", "--ollama-engine", "--model=/s/blobs/sha256-a"], "/s/blobs/sha256-a"),
    (["llama-server", "--mmproj", "/s/blobs/sha256-b"], None),
    (["llama-server", "--model"], None),
])
def test_a_runners_model_file_is_what_follows_its_model_flag(argv, found):
    assert runner_memory.model_file(argv) == found


def test_the_store_names_a_models_weights_file_by_its_manifests_model_layer(tmp_path):
    blob = stored(tmp_path, E4B, "d")
    assert ollama_cards.model_file(tmp_path, E4B) == blob
    assert ollama_cards.model_file(tmp_path, "missing:1") is None
    assert ollama_cards.model_file(tmp_path, "../../etc:passwd") is None
    manifest = tmp_path / "manifests" / "registry.ollama.ai" / "library" / "gemma4" / "e4b-it-qat"
    two = json.loads(manifest.read_text())
    two["layers"].append(dict(two["layers"][0], digest=f"sha256:{hexed('e')}"))
    manifest.write_text(json.dumps(two))
    assert ollama_cards.model_file(tmp_path, E4B) is None, "two model layers: which a runner holds cannot be told"
    manifest.write_text(json.dumps({"layers": [{"mediaType": "application/vnd.ollama.image.model",
                                                "digest": "sha256:../../x"}]}))
    assert ollama_cards.model_file(tmp_path, E4B) is None, "a digest that is not one is no file name"


def test_the_kernels_answer_is_read_at_its_own_layout():
    """`struct rusage_info_v2` of `<sys/resource.h>`: a 16-byte UUID, then 18 64-bit counters, the
    physical footprint the eighth."""
    import ctypes

    assert ctypes.sizeof(runner_memory._RusageInfoV2) == 160
    assert runner_memory._RusageInfoV2.ri_phys_footprint.offset == 72


def test_only_a_mac_is_read():
    # The function itself, imported before the suite's stand-in replaced it for every test (conftest).
    assert isinstance(system_runners("darwin"), runner_memory.MacRunners)
    assert system_runners("linux") is None and system_runners("win32") is None


# --- finding the runner ---


def test_the_runner_is_the_servers_child_started_on_the_models_file(tmp_path):
    blob, other = stored(tmp_path, E4B, "d"), stored(tmp_path, QWEN, "c")
    runners = StandInRunners({
        64387: (51552, runner_argv(blob)),         # the agent's server's runner
        70000: (3179, runner_argv(blob)),          # another server on the same store, the owner's app's
        70001: (51552, ["/usr/bin/some-tool", "--model", str(other)]),  # its file, but not loaded here
    }, {64387: FOOTPRINT, 70000: 9_000_000_000, 70001: 1})
    assert runner_memory.footprints(runners, {E4B: blob}, parent=51552) == {E4B: FOOTPRINT}
    assert runners.asked == [51552], "only the server's children are listed where it is known"
    assert runner_memory.footprints(runners, {E4B: blob}) == {}, "two runners on one file: whose cannot be told"
    assert runner_memory.footprints(runners, {E4B: blob}, parent=3179) == {E4B: 9_000_000_000}
    assert runner_memory.footprints(runners, {}, parent=51552) == {}


def test_a_runner_started_through_another_path_to_the_same_store_is_found(tmp_path):
    blob = stored(tmp_path / "real", E4B, "d")
    (tmp_path / "linked").symlink_to(tmp_path / "real")
    runners = StandInRunners({64387: (1, runner_argv(tmp_path / "linked" / "blobs" / blob.name))}, {64387: FOOTPRINT})
    assert runner_memory.footprints(runners, {E4B: blob}, parent=1) == {E4B: FOOTPRINT}


def test_a_runner_whose_footprint_cannot_be_read_is_left_out(tmp_path):
    blob = stored(tmp_path, E4B, "d")
    runners = StandInRunners({64387: (1, runner_argv(blob))}, {})
    assert runner_memory.footprints(runners, {E4B: blob}, parent=1) == {}


@pytest.mark.skipif(sys.platform != "darwin", reason="the system's own answers are read on a Mac only")
def test_the_systems_answers_find_a_child_by_its_model_file_and_read_its_footprint(tmp_path):
    """The reader against this machine itself: a child of the test, started with `--model` on a file
    of the test's own, is found among its children and its footprint read. Nothing else is asked."""
    blob = stored(tmp_path, E4B, "d")
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "--model", str(blob)])
    try:
        system = runner_memory.MacRunners()
        deadline = time.monotonic() + 10
        found: dict = {}
        while not found and time.monotonic() < deadline:
            found = runner_memory.footprints(system, {E4B: blob}, parent=os.getpid())
            if not found:
                time.sleep(0.05)
        assert set(found) == {E4B} and found[E4B] > 0
        assert any(pid == child.pid and runner_memory.model_file(argv) == str(blob)
                   for pid, argv in system.processes(os.getpid()))
        assert system.footprint(os.getpid()) > 0
    finally:
        child.kill()
        child.wait()
    assert runner_memory.MacRunners().footprint(child.pid) is None, "a process that ended answers nothing"


# --- what the agent counts ---


def test_a_footprint_is_counted_where_read_and_no_floor_is_drawn_without_one():
    on_disk = sizes_on_disk([{"name": E4B, "size": ON_DISK}])
    entry = {"name": E4B, "size": SAID}
    assert counted_size(entry, on_disk, FOOTPRINT, floor=False) == (FOOTPRINT, "footprint")
    assert counted_size(entry, on_disk, FOOTPRINT) == (FOOTPRINT, "footprint")
    assert counted_size(entry, on_disk, None, floor=False) == (SAID, "engine"), "a Mac: Ollama's figure as said"
    assert counted_size(entry, on_disk, None) == (ON_DISK, "disk"), "elsewhere: its files"
    assert counted_size(entry, on_disk, 0, floor=False) == (SAID, "engine")


class Engine:
    """An Ollama that holds what a test loads, and lets a model go on `keep_alive: 0`."""

    def __init__(self, loaded: dict[str, int], on_disk: dict[str, int]):
        self.loaded, self.on_disk = dict(loaded), dict(on_disk)
        self.asked: list[str] = []

    def transport(self) -> httpx.MockTransport:
        def answer(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            self.asked.append(path)
            if path == "/api/version":
                return httpx.Response(200, json={"version": "0.40.21"})
            if path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": tag, "size": size, "digest": hexed("9")}
                                                            for tag, size in self.on_disk.items()]})
            if path == "/api/ps":
                return httpx.Response(200, json={"models": [
                    {"name": tag, "size": size, "size_vram": size, "digest": hexed("9"),
                     "expires_at": "2026-12-06T12:05:00Z", "context_length": 8192}
                    for tag, size in self.loaded.items()]})
            body = json.loads(request.content or b"{}")
            if body.get("keep_alive") == 0:
                self.loaded.pop(body.get("model"), None)
            return httpx.Response(200, json={})

        return httpx.MockTransport(answer)


def mac_facts(store: Path, runners: StandInRunners, server_pid: Optional[int] = None) -> OllamaFacts:
    facts = OllamaFacts(types.SimpleNamespace(models_path=str(store), engine_url="http://127.0.0.1:11436"))
    facts.runners = runners
    if server_pid is not None:
        facts.use_installer(types.SimpleNamespace(server=types.SimpleNamespace(pid=lambda: server_pid)))
    return facts


async def test_on_a_mac_a_loaded_model_is_counted_at_its_runners_footprint_and_else_as_ollama_says(tmp_path):
    """E4B as seen live: 0.65 GB said, 5.2 GB on disk, its runner's footprint 2.08 GB (D288). Qwen4
    has no runner found — its server's children hold none on its file — and is taken as Ollama says,
    as is E4B where nothing is read, though under half its files: a Mac's mapped weights are given
    back on demand, so its files would overcount what unloading it frees."""
    blob = stored(tmp_path, E4B, "d")
    stored(tmp_path, QWEN, "c")
    engine = Engine({E4B: SAID, QWEN: 600_000_000}, {E4B: ON_DISK, QWEN: 36_981_026_162})
    runners = StandInRunners({64387: (51552, runner_argv(blob))}, {64387: FOOTPRINT})
    facts = mac_facts(tmp_path, runners, server_pid=51552)
    async with httpx.AsyncClient(transport=engine.transport(), base_url="http://engine") as client:
        described = await facts.describe(client)
        counted = {m["tag"]: (m["size_bytes"], m["size_from"], m["reported_bytes"])
                   for m in described["models_loaded_sizes"]}
        assert counted == {E4B: (FOOTPRINT, "footprint", SAID), QWEN: (600_000_000, "engine", 600_000_000)}
        assert runners.asked == [51552], "its runners looked for among its own server's children"
        runners.sizes.clear()  # the read fails
        described = await facts.describe(client)
        assert {m["tag"]: m["size_from"] for m in described["models_loaded_sizes"]} == {E4B: "engine", QWEN: "engine"}
    elsewhere = OllamaFacts(types.SimpleNamespace(models_path=str(tmp_path), engine_url="http://127.0.0.1:11436"))
    async with httpx.AsyncClient(transport=engine.transport(), base_url="http://engine") as client:
        described = await elsewhere.describe(client)
    assert {m["tag"]: m["size_from"] for m in described["models_loaded_sizes"]} == {E4B: "disk", QWEN: "disk"}


async def test_without_the_servers_process_known_this_users_processes_are_looked_through(tmp_path):
    blob = stored(tmp_path, E4B, "d")
    runners = StandInRunners({64387: (51552, runner_argv(blob))}, {64387: FOOTPRINT})
    facts = mac_facts(tmp_path, runners)
    facts.use_installer(types.SimpleNamespace(server=types.SimpleNamespace(pid=lambda: None)))  # servers per card
    async with httpx.AsyncClient(transport=Engine({E4B: SAID}, {E4B: ON_DISK}).transport(),
                                 base_url="http://engine") as client:
        described = await facts.describe(client)
    assert described["models_loaded_sizes"][0]["size_from"] == "footprint"
    assert runners.asked == [None]


async def test_the_server_the_agents_installer_runs_is_the_parent_its_runners_are_looked_for_under(tmp_path):
    from gpm_agent.app import default_installer
    from gpm_agent.ollama_server import RECORD_FILE
    from gpm_agent.settings import Settings, fingerprint

    settings = Settings(key_hash=fingerprint("gpmg_" + "a" * 64), engine="ollama", install_engines=True,
                        engines_path=str(tmp_path / "engines"), models_path=str(tmp_path / "models"),
                        engine_url="http://127.0.0.1:9555")
    blob = stored(tmp_path / "models", E4B, "d")
    runners = StandInRunners({64387: (os.getpid(), runner_argv(blob))}, {64387: FOOTPRINT})
    facts = OllamaFacts(settings)
    facts.runners = runners
    async with httpx.AsyncClient(base_url=settings.engine_url) as client:
        installer = default_installer(settings, client, facts)
        assert installer is not None and facts.server is installer.server
        # The server this agent started, as its record says: here, a process that is running.
        record = installer.server.single.state_dir / RECORD_FILE
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps({"pid": os.getpid(), "program": "ollama", "port": 9555}))
        assert facts._footprints([E4B]) == {E4B: FOOTPRINT}
        assert runners.asked == [os.getpid()]


async def test_a_server_whose_process_is_gone_or_one_per_card_names_no_parent(tmp_path):
    from gpm_agent.ollama_server import RECORD_FILE

    ended = subprocess.Popen([sys.executable, "-c", "pass"])
    ended.wait()
    models = tmp_path / "models"
    async with httpx.AsyncClient() as client:
        cards = ollama_cards.OllamaCards(tmp_path / "engine", engine_url="http://127.0.0.1:9555",
                                         models_path=str(models), client=client)
        assert cards.pid() is None, "nothing recorded"
        record = tmp_path / "engine" / RECORD_FILE
        record.parent.mkdir(parents=True)
        record.write_text(json.dumps({"pid": ended.pid, "program": "ollama"}))
        gone = ollama_cards.OllamaCards(tmp_path / "engine", engine_url="http://127.0.0.1:9555",
                                        models_path=str(models), client=client)
        assert gone.pid() is None, "a process that ended"
        record.write_text(json.dumps({"pid": os.getpid(), "program": "ollama"}))
        running = ollama_cards.OllamaCards(tmp_path / "engine", engine_url="http://127.0.0.1:9555",
                                           models_path=str(models), client=client)
        assert running.pid() == os.getpid()
        # Servers one per card: each has runners of its own on the same files, so none is the parent.
        state = ollama_cards.state_dir(models, 9555)
        state.mkdir(parents=True)
        (state / "copies.json").write_text(json.dumps({"cards": ["0", "1"], "why": "two cards", "servers": [
            {"card": "0", "url": "http://127.0.0.1:9556"}, {"card": "1", "url": "http://127.0.0.1:9557"}]}))
        assert running.pid() is None


async def test_an_unload_on_a_mac_counts_the_runners_footprint_read_before_it_lets_the_model_go(tmp_path):
    blob = stored(tmp_path, E4B, "d")
    engine = Engine({E4B: SAID}, {E4B: ON_DISK})
    # The runner ends once the engine has let its model go, as Ollama's does.
    runners = StandInRunners({64387: (51552, runner_argv(blob))}, {64387: FOOTPRINT},
                             alive=lambda pid: E4B in engine.loaded)
    async with httpx.AsyncClient(transport=engine.transport(), base_url="http://engine") as client:
        done = await mac_facts(tmp_path, runners, server_pid=51552).unload(client, E4B)
    assert done == {"unloaded": True, "freed_bytes": FOOTPRINT, "freed_from": "footprint"}
    assert E4B not in engine.loaded
    assert "/api/tags" not in engine.asked, "the files' sizes count for nothing on a Mac, so are not asked"


async def test_a_look_at_the_processes_that_fails_leaves_the_facts_and_the_unload_with_ollamas_figures(tmp_path):
    class Broken(StandInRunners):
        def processes(self, parent):
            raise OSError("the system would not say")

    stored(tmp_path, E4B, "d")
    engine = Engine({E4B: SAID}, {E4B: ON_DISK})
    facts = mac_facts(tmp_path, Broken(), server_pid=51552)
    async with httpx.AsyncClient(transport=engine.transport(), base_url="http://engine") as client:
        described = await facts.describe(client)
        assert described["answers"] is True
        assert described["models_loaded_sizes"][0]["size_from"] == "engine"
        assert await facts.unload(client, E4B) == {"unloaded": True, "freed_bytes": SAID, "freed_from": "engine"}


async def test_an_unload_on_a_mac_with_no_runner_found_counts_ollamas_figure_as_said(tmp_path):
    stored(tmp_path, E4B, "d")
    engine = Engine({E4B: SAID}, {E4B: ON_DISK})
    async with httpx.AsyncClient(transport=engine.transport(), base_url="http://engine") as client:
        done = await mac_facts(tmp_path, StandInRunners(), server_pid=51552).unload(client, E4B)
    assert done == {"unloaded": True, "freed_bytes": SAID, "freed_from": "engine"}
