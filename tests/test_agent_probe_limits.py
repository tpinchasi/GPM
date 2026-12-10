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
    """What `_run` makes of this interpreter running `source` — and the process it started."""
    made: list[subprocess.Popen] = []

    def popen(*args, **kwargs):
        made.append(subprocess.Popen(*args, **kwargs))
        return made[-1]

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
