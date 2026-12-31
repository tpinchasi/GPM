"""An agent that restarts keeps the server it started before, however a look at it went (D391).

docs/spec/host-agent.md §2.1, §2.3. Seen live: agents were restarted, a server that had run since the
day before was said to have exited, and then to be "something else" on its own port, until the operator
ended it by hand. What a look at a process says is read here as it is: an answer, or no answer — and a
server lost hold of is taken back by its whole command line, never by a likeness.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
import time

import pytest
from gpm_agent import installs, modelhub, vllm_launch, whisper_cpp
from gpm_agent import platform as host_platform
from gpm_agent.engines import EngineRefused
from gpm_agent.vllm_state import state_dir_for
from test_agent_installs import rig as ollama_rig  # noqa: F401
from test_agent_whisper_cpp import OTHER, TAG, Machine, machine  # noqa: F401
from test_agent_whisper_install import C1, V1, rig  # noqa: F401

#: A process number no system gives: nothing in /proc, so the answer is `ps`'s, stood in for.
NOBODY = 2**22 + 12345
ARGV = ["/opt/engine/server", "--port", "8179"]


def reaped(process: subprocess.Popen) -> None:
    """The agent that started it is gone: what reaps it is the system, a thread standing in."""
    threading.Thread(target=process.wait, daemon=True).start()


# --- what a look says ---


def test_a_warning_beside_the_answer_is_no_part_of_a_command_line(monkeypatch):
    """`ps` prints a process's command line on its standard output; what it warns of on the other
    stream — macOS, when malloc is being logged — made an agent's own server read as another's."""
    def run(argv, **asked):
        return subprocess.CompletedProcess(argv, 0, " ".join(ARGV) + "\n", "ps(1) MallocStackLogging: recording\n")

    monkeypatch.setattr(host_platform, "system", lambda sys_platform=None: "macos")
    monkeypatch.setattr(host_platform.subprocess, "run", run)
    assert host_platform.started_with(NOBODY, ARGV) is True
    assert "MallocStackLogging" in host_platform._run(["ps"]).output, "every other command's words are kept whole"


@pytest.mark.parametrize("said, answer", [
    (host_platform.Ran(0, "(server)\n"), None),  # what macOS's ps prints, exiting 0, for arguments it cannot read
    (host_platform.Ran(0, "\n"), None),
    (host_platform.Ran(None, "it did not finish"), None),
    (host_platform.Ran(1, ""), None),
    (host_platform.Ran(0, "/opt/engine/server --port 8180\n"), False),
    (host_platform.Ran(0, "/opt/engine/server --port 8179\n"), True),
])
def test_a_command_line_that_could_not_be_read_says_nothing(said, answer):
    assert host_platform.started_with(NOBODY, ARGV, os_name="macos", run=lambda argv: said) is answer


def test_only_a_process_started_as_the_agent_starts_its_servers_is_found():
    argv = [sys.executable, "-c", "import time; time.sleep(60)", "--port", "18179"]
    started = []

    def start(command, **how):
        started.append(subprocess.Popen(command, **how))
        return started[-1]

    try:
        start(argv)  # as from a terminal: in the session of what started it
        start([*argv, "--more"], start_new_session=True)
        assert host_platform.find_started(argv) is None
        ours = start(argv, start_new_session=True)
        deadline = 50
        while host_platform.find_started(argv) != ours.pid and deadline:
            deadline -= 1
            threading.Event().wait(0.1)
        assert host_platform.find_started(argv) == ours.pid
        assert host_platform.find_started(argv, os_name="windows") is None
        start(argv, start_new_session=True)
        threading.Event().wait(0.5)
        assert host_platform.find_started(argv) is None, "of two, neither is known to be the one"
    finally:
        for process in started:
            process.kill()
            process.wait()


# --- whisper.cpp's server, which it happened to ---


async def test_a_first_look_that_could_not_be_made_is_not_an_exit(machine, monkeypatch):  # noqa: F811
    await machine.fetch(TAG)
    async with machine.client() as client:
        await machine.engine.hold(client, TAG, pinned=True)
        process = machine.engine._process
        reaped(process)
        look = host_platform.started_with
        monkeypatch.setattr(host_platform, "started_with", lambda pid, argv, **more: None)
        restarted = machine.new_engine()
        described = await restarted.describe(client)
        assert described["models_failed"] == {} and described["models_loaded"] == []
        with pytest.raises(EngineRefused, match="could not be read now"):
            await restarted.hold(client, TAG, pinned=True)
        server = whisper_cpp.InstalledServer(restarted, client)
        assert server.unread() and not server.ours() and not await server.foreign()

        monkeypatch.setattr(host_platform, "started_with", look)
        await restarted.hold(client, TAG, pinned=True)
        assert (await restarted.describe(client))["models_loaded"] == [TAG]
    assert len(machine.started()) == 1 and process.poll() is None, "kept, never started again"


async def test_a_server_disowned_by_a_wrong_look_is_taken_back(machine, monkeypatch):  # noqa: F811
    """As it was live: the look said no, the server was forgotten, and its own port was then said to
    be something else's for ever."""
    await machine.fetch(TAG, OTHER)
    async with machine.client() as client:
        await machine.engine.hold(client, TAG, pinned=True)
        process = machine.engine._process
        reaped(process)
        look = host_platform.started_with
        monkeypatch.setattr(host_platform, "started_with", lambda pid, argv, **more: False)
        restarted = machine.new_engine()
        assert TAG in (await restarted.describe(client))["models_failed"]
        with pytest.raises(EngineRefused, match="something else already answers"):
            await restarted.hold(client, TAG, pinned=True)
        monkeypatch.setattr(host_platform, "started_with", look)

        # The agent restarted once more: the record it kept is enough.
        again = machine.new_engine()
        assert (await again.describe(client))["models_failed"] == {}, "it is not held, and has not failed"
        await again.hold(client, TAG, pinned=True)
        assert (await again.describe(client))["models_loaded"] == [TAG]
        assert len(machine.started()) == 1 and again._current()["pid"] == process.pid

        # And one taken back while another build is wanted is stopped, and replaced.
        monkeypatch.setattr(host_platform, "started_with", lambda pid, argv, **more: False)
        third = machine.new_engine()
        with pytest.raises(EngineRefused):
            await third.hold(client, OTHER, pinned=True)
        monkeypatch.setattr(host_platform, "started_with", look)
        await third.hold(client, OTHER, pinned=True)
        assert (await third.describe(client))["models_loaded"] == [OTHER]
    assert process.poll() is not None and len(machine.started()) == 2


async def test_a_server_recorded_under_another_number_is_found_by_its_whole_command(machine):  # noqa: F811
    await machine.fetch(TAG)
    async with machine.client() as client:
        await machine.engine.hold(client, TAG, pinned=True)
        process = machine.engine._process
        reaped(process)
        path = state_dir_for(machine.root / "models") / whisper_cpp.RECORD_FILE
        path.write_text(json.dumps({**json.loads(path.read_text()), "pid": NOBODY}))
        restarted = machine.new_engine()
        await restarted.hold(client, TAG, pinned=True)
        assert restarted._current()["pid"] == process.pid
    assert len(machine.started()) == 1


async def test_a_server_the_operator_runs_is_left_alone(machine):  # noqa: F811
    """The same program on the same port with the same file, and one argument of its own."""
    await machine.fetch(TAG)
    async with machine.client() as client:
        await machine.engine.hold(client, TAG, pinned=True)
        record = machine.engine._current()
        await machine.engine._stop()
        path = state_dir_for(machine.root / "models") / whisper_cpp.RECORD_FILE
        path.write_text(json.dumps({**record, "disowned": True}))
        theirs = subprocess.Popen([*record["argv"], "--print-progress"], start_new_session=True,
                                  stdout=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 10
            while not await machine.engine._listening(client):
                assert time.monotonic() < deadline, "it never answered"
                await asyncio.sleep(0.05)
            restarted = machine.new_engine()
            with pytest.raises(EngineRefused, match="something else already answers"):
                await restarted.hold(client, TAG, pinned=True)
            assert await whisper_cpp.InstalledServer(restarted, client).foreign()
            assert theirs.poll() is None
        finally:
            theirs.kill()
            theirs.wait()


async def test_the_operators_restart_works_on_a_server_that_was_disowned(rig, monkeypatch):  # noqa: F811
    rig.publish(V1, C1)
    await rig.want("latest")
    await rig.hold()
    process = rig.engine._process
    reaped(process)
    look = host_platform.started_with
    monkeypatch.setattr(host_platform, "started_with", lambda pid, argv, **more: False)
    rig.engine, rig.installer = rig.new_agent()
    with pytest.raises(EngineRefused, match="something else already answers"):
        await rig.hold()
    with pytest.raises(installs.Refused, match="something this agent did not start"):
        await rig.installer.restart()
    assert process.poll() is None

    monkeypatch.setattr(host_platform, "started_with", look)
    assert await rig.installer.restart() is None
    assert rig.installer.record.error is None and (await rig.describe())["models_loaded"] == [TAG_OF_RIG]
    assert process.poll() is not None and len(rig.starts()) == 2, "stopped, and started afresh"


@pytest.mark.parametrize("agent_restarted", [False, True])
async def test_its_keeper_starts_nothing_while_its_server_cannot_be_looked_at(rig, monkeypatch, agent_restarted):  # noqa: F811
    rig.publish(V1, C1)
    await rig.want("latest")
    await rig.hold()
    reaped(rig.engine._process)
    rig.engine, rig.installer = rig.new_agent()
    look = host_platform.started_with
    monkeypatch.setattr(host_platform, "started_with", lambda pid, argv, **more: None)
    await rig.installer.ensure_running()
    assert "could not be read now" in rig.installer.record.error and len(rig.starts()) == 1
    if agent_restarted:  # while the error was saved: it is this one's to take out all the same
        rig.engine, rig.installer = rig.new_agent()
        assert "could not be read now" in rig.installer.record.error
    monkeypatch.setattr(host_platform, "started_with", look)
    await rig.installer.ensure_running()
    assert rig.installer.record.error is None and len(rig.starts()) == 1, "read again: no longer said"


async def test_the_installers_start_replaces_a_server_disowned_and_silent_and_puts_none_beside_it(rig, monkeypatch):  # noqa: F811
    rig.publish(V1, C1)
    await rig.want("latest")
    await rig.hold()
    process = rig.engine._process
    reaped(process)
    look = host_platform.started_with
    rig.engine, rig.installer = rig.new_agent()
    monkeypatch.setattr(host_platform, "started_with", lambda pid, argv, **more: False)
    await rig.engine._stop()
    assert process.poll() is None and rig.engine._current() is None
    monkeypatch.setattr(host_platform, "started_with", look)
    listening = rig.engine._listening

    async def silent(client):
        return process.poll() is not None and await listening(client)

    monkeypatch.setattr(rig.engine, "_listening", silent)
    server = rig.installer.server
    assert await server.start(rig.program(V1), V1, 20.0) is None
    assert process.poll() is not None and len(rig.starts()) == 2, "stopped, and started in its place"
    assert server.ours(fresh=True) and (await rig.describe())["models_loaded"] == [TAG_OF_RIG]


@pytest.mark.parametrize("target", ["ollama", "whisper"])
async def test_a_switch_whose_stop_misread_the_server_never_blames_the_new_version(target, rig, ollama_rig, monkeypatch):  # noqa: F811
    """The stop left the server running, taken for another program's; the next look knew it, and the
    new version was then recorded as failed — never to be tried again — for the old one still running."""
    look = host_platform.started_with
    if target == "ollama":
        from test_agent_installs import V1 as BEFORE
        from test_agent_installs import V2 as AFTER

        made = ollama_rig
        made.release(BEFORE)
        await made.want(BEFORE)
        made.release(AFTER)
        await made.want(AFTER)
        process = made.installer.server._process
        reaped(process)
        installer = made.new_installer()
        server = installer.server
    else:
        from test_agent_whisper_install import C2 as COMMIT
        from test_agent_whisper_install import V2 as AFTER

        BEFORE, made = V1, rig
        made.publish(V1, C1)
        await made.want(V1)
        await made.hold()
        made.publish(AFTER, COMMIT)
        await made.want(AFTER)
        process = made.engine._process
        reaped(process)
        made.engine, made.installer = made.new_agent()
        installer = made.installer
        server = installer.server
    stop, misread = server.stop, [1, 1]

    async def misreading():
        if misread:
            misread.pop()
            monkeypatch.setattr(host_platform, "started_with", lambda pid, argv, **more: False)
        try:
            await stop()
        finally:
            monkeypatch.setattr(host_platform, "started_with", look)

    monkeypatch.setattr(server, "stop", misreading)
    await installer.want(AFTER, True)
    await installer.finished()
    record = installer.record
    assert record.failed == {} and AFTER in record.not_switched and (record.running, record.staged) == (BEFORE, AFTER)
    assert process.poll() is None and server.ours(fresh=True), "it runs still, and is this agent's"

    misread.append(1)  # misread once: taken back, and stopped as its own
    await installer.want(AFTER, True)
    await installer.finished()
    assert record.failed == {} and record.running == AFTER and process.poll() is not None


async def test_a_record_whose_process_is_gone_is_forgotten_not_kept(machine):  # noqa: F811
    await machine.fetch(TAG)
    async with machine.client() as client:
        await machine.engine.hold(client, TAG, pinned=True)
        process = machine.engine._process
        process.kill()
        process.wait()
        restarted = machine.new_engine()
        assert restarted._current() is not None
        await restarted._stop()
        path = state_dir_for(machine.root / "models") / whisper_cpp.RECORD_FILE
        assert restarted._disowned is None and not path.exists()


async def test_a_number_that_went_to_another_users_process_is_not_the_agents(monkeypatch):
    """Where the system hides other users' command lines, such a process could not be looked at, ever:
    nothing was started in the place of a server long gone, and nothing said so."""
    def kill(pid, signum):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(host_platform.os, "kill", kill)
    assert host_platform.alive(1, os_name="linux") is False
    assert await host_platform.end_recorded({"pid": 1, "argv": ARGV}, lambda pid, record: None, "server") is True


async def test_a_disowned_server_silent_for_a_moment_is_kept_not_started_beside(machine, monkeypatch):  # noqa: F811
    await machine.fetch(TAG)
    async with machine.client() as client:
        await machine.engine.hold(client, TAG, pinned=True)
        process = machine.engine._process
        reaped(process)
        look = host_platform.started_with
        monkeypatch.setattr(host_platform, "started_with", lambda pid, argv, **more: False)
        restarted = machine.new_engine()
        await restarted._stop()
        monkeypatch.setattr(host_platform, "started_with", look)
        listening = restarted._listening

        async def silent(client):
            return False

        monkeypatch.setattr(restarted, "_listening", silent)
        await restarted.hold(client, TAG, pinned=True)
        assert restarted._current()["pid"] == process.pid and len(machine.started()) == 1
        monkeypatch.setattr(restarted, "_listening", listening)

        # Disowned again, and its build has left the set: it is stopped, and its memory given back.
        monkeypatch.setattr(host_platform, "started_with", lambda pid, argv, **more: False)
        restarted._confirmed = None
        await restarted._stop()
        assert process.poll() is None
        monkeypatch.setattr(host_platform, "started_with", look)
        await restarted.keep_only(client, [])
        assert process.wait(timeout=10) is not None and restarted._disowned is None


TAG_OF_RIG = "someone/whisper-builds/ggml-small.bin"


# --- the other engines ---


async def test_an_ollama_that_was_disowned_is_taken_back_and_restarts(ollama_rig, monkeypatch):  # noqa: F811
    from test_agent_installs import V1 as OLLAMA_V1

    made = ollama_rig
    made.release(OLLAMA_V1)
    await made.want("latest")
    process = made.installer.server._process
    reaped(process)
    look = host_platform.started_with
    restarted = made.new_installer()
    monkeypatch.setattr(host_platform, "started_with", lambda pid, argv, **more: None)
    assert restarted.server.unread() and not await restarted.server.foreign()
    monkeypatch.setattr(host_platform, "started_with", lambda pid, argv, **more: False)
    await restarted.server.stop()  # the look says it is another's: neither stopped nor lost
    assert process.poll() is None and await restarted.server.foreign()
    monkeypatch.setattr(host_platform, "started_with", look)

    again = made.new_installer()
    assert not await again.server.foreign() and again.server.ours()
    assert await again.restart() is None
    assert process.poll() is not None and len(made.starts()) == 2


@pytest.mark.parametrize("name", ["onnx_engine", "pytorch_engine"])
async def test_the_onnx_and_pytorch_servers_are_taken_back_the_same_way(name, tmp_path, monkeypatch):
    import importlib

    from gpm_agent.settings import Settings
    from test_agent_whisper_cpp import free_port

    module = importlib.import_module(f"gpm_agent.{name}")
    engine_name, facts = ("onnx", "OnnxFacts") if name == "onnx_engine" else ("pytorch", "PytorchFacts")
    settings = Settings(key_hash="x", engine=engine_name, engine_url=f"http://127.0.0.1:{free_port()}",
                        models_path=str(tmp_path / "models"))
    engine = getattr(module, facts)(settings)
    argv = [sys.executable, "-c", "import time; time.sleep(60)", "--port", str(engine._port())]
    process = subprocess.Popen(argv, start_new_session=True)
    reaped(process)
    try:
        engine._state_dir.mkdir(parents=True)
        engine._remember({"pid": process.pid, "tags": ["a/b"], "argv": argv, "version": "1"})
        look = host_platform.started_with
        server = module.InstalledServer(engine, None)

        async def answers(client):
            return True

        monkeypatch.setattr(engine, "_answers", answers)
        monkeypatch.setattr(host_platform, "started_with", lambda pid, argv, **more: None)
        assert engine._alive(engine._current()) is None and server.unread() and not await server.foreign()
        monkeypatch.setattr(host_platform, "started_with", lambda pid, argv, **more: False)
        await engine._stop()
        assert engine._current() is None and process.poll() is None and await server.foreign()
        monkeypatch.setattr(host_platform, "started_with", look)
        assert not await server.foreign() and server.ours() and engine._current()["pid"] == process.pid
        await engine._stop()
        assert process.wait(timeout=10) is not None and not (engine._state_dir / module.RECORD_FILE).exists()
    finally:
        process.kill()


def test_a_vllm_process_that_could_not_be_looked_at_stays_listed_to_stop(tmp_path):
    models = tmp_path / "models"
    chat = modelhub.directory_for(models, "acme/chat")
    state = vllm_launch.state_dir_for(models)
    state.mkdir(parents=True)
    pids = state / vllm_launch.PIDS_FILE
    pids.write_text("[4001, 4002]")
    lines = {4001: f"/usr/bin/python3\0/e/vllm\0serve\0{chat}\0".encode(), 4002: None}
    killed: list[int] = []

    def stop():
        return vllm_launch.stop_previous(models, kill=lambda pid, sig: killed.append(pid),
                                         alive=lambda pid: pid not in killed, cmdline=lines.get, grace_s=0)

    assert stop() == [4001] and json.loads(pids.read_text()) == [4002]
    lines[4002] = lines[4001]
    assert stop() == [4002] and not pids.exists()
