"""The card tools' output read up to a limit, and the cards looked at off the facts call (D-PROBE-LIMIT).

A probe reads at most `OUTPUT_LIMIT_BYTES` of what a program prints, or of a system file, and a
program past that is stopped: its answer is none. The cards are looked at in a thread of their own,
one look at a time; a facts call waits for the look it began at most `CARDS_WAIT_S`, then answers
with the last whole look and its age — the cards and whether each make's went unread, judged
together. Real programs (this interpreter) for the limits; a fake machine whose `nvidia-smi` the
test holds for the rest. No card, no GPU.
"""

from __future__ import annotations

import asyncio
import io
import os
import subprocess
import sys
import threading
import time

import httpx
import pytest
from fakes.fake_ollama import FakeOllama
from gpm_agent import app as agent_app
from gpm_agent import facts as agent_facts
from gpm_agent.settings import Settings, fingerprint
from test_agent import AGENT_KEY

# --- a program's output, and a system file, read up to a limit ---


def ran(source: str, **limits):
    """What `_run` makes of this interpreter running `source` — and the process it started. Each
    with runs of its own (`ToolRuns`): one stopped here holds back no other test's."""
    made: list[subprocess.Popen] = []

    def popen(*args, **kwargs):
        made.append(subprocess.Popen(*args, **kwargs))
        return made[-1]

    limits.setdefault("tools", agent_facts.ToolRuns())
    began = time.monotonic()
    said = agent_facts._run([sys.executable, "-c", source], popen=popen, **limits)
    return said, made[0], time.monotonic() - began


def test_what_a_program_prints_within_the_limit_is_read_whole():
    said, process, _ = ran("import sys\nfor n in range(2000): print(f'card {n}, 24564')")
    assert said.splitlines() == [f"card {n}, 24564" for n in range(2000)]
    assert process.returncode == 0


def test_exactly_the_limit_is_an_answer_and_a_byte_past_it_none():
    assert ran("import sys; sys.stdout.write('x' * 1000)", limit_bytes=1000)[0] == "x" * 1000
    assert ran("import sys; sys.stdout.write('x' * 1001)", limit_bytes=1000)[0] is None


def test_a_program_that_prints_without_end_is_stopped_past_the_limit_not_at_its_time_limit():
    said, process, took = ran("import sys\nwhile True: sys.stdout.write('x' * 65536)", timeout_s=60)
    assert said is None
    assert took < 20, "stopped once past the limit, never left to print for its whole time limit"
    assert process.poll() is not None, "and it is gone"


def test_a_program_that_hangs_silent_is_stopped_at_its_time_limit():
    said, process, took = ran("import time; time.sleep(120)", timeout_s=0.5)
    assert said is None and took < 10 and process.poll() is not None


def test_a_program_that_closes_its_output_and_runs_on_is_stopped_at_its_time_limit():
    said, process, took = ran("import os, time; os.close(1); time.sleep(120)", timeout_s=0.5)
    assert said is None and took < 10 and process.poll() is not None


def test_a_program_that_fails_said_nothing_whatever_it_printed():
    assert ran("print('NVIDIA L4, 23034'); raise SystemExit(3)")[0] is None


def test_what_a_program_prints_on_its_error_stream_is_never_read_nor_holds_it_up():
    said, _, _ = ran("import sys; sys.stderr.write('e' * (3 * 1024 * 1024)); print('ok')")
    assert said == "ok\n"


@pytest.mark.skipif(sys.platform == "win32", reason="a process group is POSIX's")
def test_what_a_program_started_is_killed_with_it_and_holds_up_nothing(tmp_path):
    """A program that started another, which holds its output open: both are killed — the whole
    group — and the answer comes at the time limit, not when the other lets the pipe go."""
    pid_file = tmp_path / "pid"
    source = ("import subprocess, sys, time\n"
              "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
              f"open({str(pid_file)!r}, 'w').write(str(child.pid))\n"
              "time.sleep(120)")
    said, process, took = ran(source, timeout_s=1.0)
    assert said is None and took < 10 and process.poll() is not None
    other = int(pid_file.read_text())
    deadline = time.monotonic() + 10
    while True:
        try:
            os.kill(other, 0)
        except ProcessLookupError:
            break
        assert time.monotonic() < deadline, "what the program started was killed with it"
        time.sleep(0.05)


class Unkillable:
    """A program stuck in the kernel — `nvidia-smi` once its card has fallen off the bus: it prints
    nothing, its output stays open, and no signal ends it. Stubbed: no real process is involved."""

    made: list["Unkillable"] = []

    def __init__(self, argv, **options):
        self.made.append(self)
        read, self._held_open = os.pipe()
        self.stdout = os.fdopen(read, "rb", buffering=0)
        self.pid, self.returncode, self.alive, self.killed = -1, None, True, 0

    def kill(self):
        self.killed += 1

    def poll(self):
        return None if self.alive else 0

    def wait(self, timeout=None):
        if self.alive:
            raise subprocess.TimeoutExpired("nvidia-smi", timeout)
        return 0

    def die(self):
        self.alive = False
        os.close(self._held_open)


class Answers:
    """`nvidia-smi` once it works again."""

    made: list["Answers"] = []

    def __init__(self, argv, **options):
        self.made.append(self)
        self.stdout, self.returncode, self.pid = io.BytesIO(b"NVIDIA L4, 23034\n"), 0, -1

    def wait(self, timeout=None):
        return 0


def stuck_tools(command=None):
    """Runs of their own, with `command` — `nvidia-smi`'s list of cards — stopped before and still
    alive, as after a card fell off the bus."""
    tools = agent_facts.ToolRuns()
    stuck = Unkillable([])
    tools.started(stuck)
    tools.ended(command or agent_facts.NVIDIA_CARDS, stuck, stopped=True)
    return tools, stuck


def test_a_tool_that_cannot_be_killed_is_never_started_twice_while_it_lives():
    Unkillable.made, Answers.made = [], []
    tools = agent_facts.ToolRuns()
    threads = {thread.ident for thread in threading.enumerate()}

    def run(popen, command=agent_facts.NVIDIA_CARDS):
        # "Windows": the stub is killed as a process, never as a group of real processes.
        return agent_facts._run(command, system=lambda: "Windows", which=lambda name: name,
                                popen=popen, timeout_s=0.3, tools=tools)

    assert run(Unkillable) is None
    (stuck,) = Unkillable.made
    assert stuck.killed == 1 and stuck.stdout.closed, "its output closed here, whatever it does"
    assert {thread.ident for thread in threading.enumerate()} <= threads, "no thread left reading it"
    with tools.noting() as withheld:
        assert run(Unkillable) is None
    assert len(Unkillable.made) == 1, "never a second copy while the first lives"
    assert withheld == ["nvidia-smi, stopped before, is still running"]
    assert run(Answers, agent_facts.NVIDIA_DETAILS) == "NVIDIA L4, 23034\n", \
        "the same program with other arguments is another run: only the very command is held"
    stuck.die()
    assert run(Answers) == "NVIDIA L4, 23034\n", "once it has died, asked again at once — nothing held back"


def test_a_run_stopped_at_its_time_that_died_is_asked_again_at_once():
    """An `nvidia-smi` slow after boot, stopped at five seconds: the agent of `auto` asks again,
    patiently, and is not refused for the run before (D-PROBE-LIMIT never holds a command back)."""
    tools = agent_facts.ToolRuns()
    assert ran("import time; time.sleep(120)", timeout_s=0.3, tools=tools)[0] is None
    said, _, _ = ran("import time; time.sleep(120)", timeout_s=0.3, tools=tools)
    assert said is None and len(tools._running) == 0 and tools._stuck == {}


def test_the_patient_asking_waits_for_a_stuck_run_to_end_and_then_asks(monkeypatch):
    command = [sys.executable, "-c", "print('NVIDIA L4, 23034')"]
    tools, stuck = stuck_tools(command)
    monkeypatch.setattr(agent_facts, "TOOLS", tools)
    probes = agent_app._patient(agent_facts.Probes(run=agent_facts._run))
    timer = threading.Timer(1.0, stuck.die)
    timer.start()
    began = time.monotonic()
    try:
        assert probes.run(command) == "NVIDIA L4, 23034\n"
    finally:
        timer.cancel()
    assert 0.9 <= time.monotonic() - began < 10, "waited for it, within its patience — not refused at once"


def test_the_patient_asking_gives_up_at_its_patience(monkeypatch):
    command = [sys.executable, "-c", "print('never')"]
    tools, _ = stuck_tools(command)
    monkeypatch.setattr(agent_facts, "TOOLS", tools)
    monkeypatch.setattr(agent_app, "PATIENT_PROBE_S", 1.5)
    probes = agent_app._patient(agent_facts.Probes(run=agent_facts._run))
    began = time.monotonic()
    assert probes.run(command) is None
    assert time.monotonic() - began < 5


def test_a_withheld_nvidia_smi_is_an_unread_card_list_never_no_card():
    """What PyTorch's and vLLM's lookups read (`facts.nvidia_cards`): None, not answered — which
    neither keeps as the machine's cards — never an empty list."""
    tools, _ = stuck_tools()
    probes = agent_facts.Probes(system=lambda: "Linux", run=lambda command: agent_facts._run(
        command, which=lambda name: name, popen=Answers, tools=tools))
    assert agent_facts.nvidia_cards(probes) is None


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in reads a POSIX pipe")
def test_a_hung_tool_read_by_a_thread_is_killed_at_its_time_not_when_it_ends(monkeypatch):
    """Where output is read by a thread of its own (Windows), the program is killed before its
    output is closed: closing first would wait for the read the thread is blocked in."""
    monkeypatch.setattr(agent_facts, "_READ_BY_THREAD", True)
    said, process, took = ran("import time; time.sleep(30)", timeout_s=1.0)
    assert said is None and took < 6, f"the time limit held: {took:.1f}s"
    assert process.poll() is not None


def test_a_program_that_is_not_there_is_not_run():
    assert agent_facts._run(["gpm-no-such-program-anywhere"]) is None


def test_a_system_file_past_the_limit_or_not_text_is_not_read(tmp_path):
    whole = tmp_path / "whole"
    whole.write_bytes(b"x" * agent_facts.OUTPUT_LIMIT_BYTES)
    assert agent_facts._read(str(whole)) == "x" * agent_facts.OUTPUT_LIMIT_BYTES
    past = tmp_path / "past"
    past.write_bytes(b"x" * (agent_facts.OUTPUT_LIMIT_BYTES + 1))
    assert agent_facts._read(str(past)) is None
    garbled = tmp_path / "garbled"
    garbled.write_bytes(b"\xff\xfe\xfa not text")
    assert agent_facts._read(str(garbled)) is None
    assert agent_facts._read(str(tmp_path / "absent")) is None


# --- the cards, looked at off the facts call ---

DRIVER_FILE = "/proc/driver/nvidia/version"


class Box:
    """A Linux machine with an NVIDIA card and its driver, whose `nvidia-smi` the test holds: it
    answers once `free` is set — or never, within the test — with what `cards` says, or fails."""

    def __init__(self, tmp_path):
        self.free = threading.Event()
        self.free.set()
        self.cards: str | None = "NVIDIA L4, 23034\n"
        self.failing = False
        self.asked = 0
        self._lock = threading.Lock()
        self.probes = agent_facts.Probes(
            system=lambda: "Linux", machine=lambda: "x86_64", run=self.run,
            read=lambda path: "NVRM version: 550.54.15\n" if path == DRIVER_FILE else None,
            sysfs=str(tmp_path / "sys"), dev=str(tmp_path / "dev"),
        )

    def run(self, command):
        if list(command) == agent_facts.NVIDIA_CARDS:
            with self._lock:
                self.asked += 1
            self.free.wait(20)
            if self.failing:
                raise RuntimeError("the tool broke")
            return self.cards
        if list(command) == agent_facts.NVIDIA_DETAILS:
            return "8.9, 550.54.15\n"
        return None


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def box(tmp_path):
    made = Box(tmp_path)
    yield made
    made.free.set()  # a look still held ends with the test


@pytest.fixture
def agent(box, tmp_path):
    app = agent_app.create_app(
        Settings(key_hash=fingerprint(AGENT_KEY), heartbeat_file=str(tmp_path / "beat")),
        probes=box.probes, state_path=tmp_path / "agent.state.json",
        engine_transport=httpx.ASGITransport(app=FakeOllama().app))
    app.state.cards.wait_s = 0.2
    app.state.cards.clock = Clock()
    return app


async def facts_of(app):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://agent", timeout=30) as http:
        answer = await http.get("/agent/v1/facts", headers={"Authorization": f"Bearer {AGENT_KEY}"})
    assert answer.status_code == 200, answer.text
    return answer.json()


def cuda(answer):
    return [card["name"] for card in answer["accelerators"] if card["kind"] == "cuda"]


async def test_the_first_look_is_waited_for_to_its_end_so_no_answer_ever_says_it_could_not_tell(agent, box):
    box.free.clear()
    asyncio.get_running_loop().call_later(0.6, box.free.set)
    answer = await facts_of(agent)
    assert cuda(answer) == ["NVIDIA L4"] and answer["cards_unread"] is False
    assert answer["cards_read_age_s"] == 0.0


async def test_a_tool_that_hangs_is_answered_for_by_the_last_whole_look_and_its_age(agent, box):
    first = await facts_of(agent)
    assert cuda(first) == ["NVIDIA L4"] and first["cards_read_age_s"] == 0.0
    box.free.clear()
    agent.state.cards.clock.now += 42.0
    began = time.monotonic()
    answer = await facts_of(agent)
    assert time.monotonic() - began < 5, "answered at the wait's end, not the tool's"
    assert cuda(answer) == ["NVIDIA L4"] and answer["cards_unread"] is False
    assert answer["cards_unread_by_kind"] == {"cuda": False, "rocm": False}
    assert answer["cards_read_age_s"] == 42.0
    # The look goes on, and the next call takes it once it has ended.
    box.cards = "NVIDIA L4, 23034\nNVIDIA L4, 23034\n"
    box.free.set()
    await asyncio.sleep(0.2)
    agent.state.cards.clock.now += 1.0
    later = await facts_of(agent)
    assert cuda(later) == ["NVIDIA L4", "NVIDIA L4"]


async def test_a_look_that_ends_in_time_is_the_answer_cards_unread_and_all(agent, box):
    """A look that reads no card while the driver is there says so at once — the last whole look
    stands in only for one not ended (D289's meaning is kept)."""
    assert cuda(await facts_of(agent)) == ["NVIDIA L4"]
    box.cards = None
    answer = await facts_of(agent)
    assert cuda(answer) == [] and answer["cards_unread"] is True
    assert answer["cards_unread_by_kind"]["cuda"] is True and answer["cards_read_age_s"] == 0.0


async def test_the_flags_are_the_looks_they_came_with_never_a_later_moments(agent, box):
    """While the tool hangs the answer is the last look's cards with that look's flags — never the
    old cards judged against the driver as it is now, nor the reverse."""
    assert cuda(await facts_of(agent)) == ["NVIDIA L4"]  # read here once: a look reading none is a fault
    box.cards = None
    unread = await facts_of(agent)
    assert unread["cards_unread"] is True
    box.cards = "NVIDIA L4, 23034\n"
    box.free.clear()
    held = await facts_of(agent)
    assert cuda(held) == [] and held["cards_unread"] is True, "the look that read no card, said whole"
    box.free.set()
    await agent.state.cards.aclose()


async def test_one_look_at_a_time_and_the_agents_other_verbs_never_wait_for_it(agent, box, tmp_path):
    await facts_of(agent)
    assert box.asked == 1
    box.free.clear()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=agent), base_url="http://agent") as http:
        beat = await http.post("/agent/v1/heartbeat", headers={"Authorization": f"Bearer {AGENT_KEY}"})
    assert beat.status_code == 200 and (tmp_path / "beat").exists()
    answers = await asyncio.gather(*(facts_of(agent) for _ in range(4)))
    assert all(cuda(answer) == ["NVIDIA L4"] for answer in answers)
    assert box.asked == 2, "the calls while a look is held share it; none starts the tool again"
    box.free.set()


async def test_a_later_look_that_fails_leaves_the_last_whole_one_said_once(agent, box, caplog):
    await facts_of(agent)
    box.failing = True
    for _ in range(3):
        answer = await facts_of(agent)
        assert cuda(answer) == ["NVIDIA L4"]
    said = [record for record in caplog.records if "could not be looked at" in record.getMessage()]
    assert len(said) == 1


async def test_a_first_look_that_fails_is_raised_as_the_facts_call_raised_it(box):
    box.failing = True
    reader = agent_app.CardReader(box.probes, wait_s=0.1)
    with pytest.raises(RuntimeError, match="the tool broke"):
        await reader.latest()
    box.failing = False
    assert (await reader.latest()).accelerators[0]["name"] == "NVIDIA L4", "and the next call looks again"
    await reader.aclose()


async def test_the_agent_begins_its_first_look_as_it_starts_and_waits_for_one_under_way_as_it_stops(box, tmp_path):
    reader = agent_app.CardReader(box.probes)
    box.free.clear()
    looking = reader.begin()
    assert reader.begin() is looking, "never two at once"
    asyncio.get_running_loop().call_later(0.2, box.free.set)
    await reader.aclose()
    assert looking.done() and reader.last is not None


async def test_the_age_is_how_long_ago_the_look_ended_by_a_real_clock(agent, box):
    agent.state.cards.clock = time.monotonic
    box.free.clear()
    asyncio.get_running_loop().call_later(0.8, box.free.set)
    first = await facts_of(agent)
    assert first["cards_read_age_s"] <= 0.2, "a look that ended as the call answered: its own length is no age"
    await asyncio.sleep(0.6)
    box.free.clear()
    held = await facts_of(agent)
    assert held["cards_read_age_s"] >= 0.7, "the last look, ended before the sleep and this call's wait"
    box.free.set()
    await agent.state.cards.aclose()


async def test_a_look_that_could_not_run_a_tool_answers_with_the_last_whole_look(box, caplog):
    tools = agent_facts.ToolRuns()
    reader = agent_app.CardReader(box.probes, wait_s=0.1, tools=tools)
    first = await reader.latest()
    assert first.accelerators[0]["name"] == "NVIDIA L4"
    plain = box.run

    def withheld(command):
        if list(command) == agent_facts.NVIDIA_CARDS:
            tools.note_withheld("nvidia-smi, stopped before, is still running")
            return None
        return plain(command)

    box.probes.run = withheld
    for _ in range(3):
        assert await reader.latest() is first, "not a look that read no card"
    said = [record for record in caplog.records if "still running" in record.getMessage()]
    assert len(said) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="a process group is POSIX's")
async def test_the_agent_stopping_kills_the_tool_a_look_runs_and_starts_no_other(box):
    tools = agent_facts.ToolRuns()
    hung = [sys.executable, "-c", "import time; time.sleep(120)"]
    started = []

    def run(command):
        if list(command) == agent_facts.NVIDIA_CARDS:
            started.append(command)
            return agent_facts._run(hung, timeout_s=60, tools=tools)
        return None

    box.probes.run = run
    reader = agent_app.CardReader(box.probes, tools=tools)
    looking = reader.begin()
    deadline = time.monotonic() + 10
    while not tools._running:
        assert time.monotonic() < deadline
        await asyncio.sleep(0.05)
    (process,) = tools._running
    began = time.monotonic()
    await reader.aclose()
    assert looking.done() and time.monotonic() - began < 5
    assert process.poll() is not None, "killed, not waited for"
    assert agent_facts._run([sys.executable, "-c", "print('again')"], tools=tools) == "again\n", \
        "and the probes run again once the look has ended"


async def test_a_tool_withheld_for_long_has_its_cards_said_unread_not_hidden(agent, box, caplog):
    """A card that died with its tool stuck: the last whole look stands for five minutes, then the
    cards are said as they are — unread — so the pool learns of it."""
    assert cuda(await facts_of(agent)) == ["NVIDIA L4"]
    plain = box.run

    def withheld(command):
        if list(command) == agent_facts.NVIDIA_CARDS:
            agent_facts.TOOLS.note_withheld("nvidia-smi, stopped before, is still running")
            return None
        return plain(command)

    box.probes.run = withheld
    agent.state.cards.clock.now += 200
    held = await facts_of(agent)
    assert cuda(held) == ["NVIDIA L4"] and held["cards_unread"] is False and held["cards_read_age_s"] == 200.0
    agent.state.cards.clock.now += 101
    told = await facts_of(agent)
    assert cuda(told) == [] and told["cards_unread"] is True and told["cards_unread_by_kind"]["cuda"] is True
    assert told["cards_read_age_s"] == 0.0
    assert any("has not answered for 301s" in record.getMessage() for record in caplog.records)
