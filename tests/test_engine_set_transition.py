"""A build its engine's set cannot serve while a newer set can: the engine moves to that set at
once, and the build is answered as one still being made ready meanwhile (D367).

Found live: an agent upgrade moved a network's code out of the server into a package only the
newest locked set pins. The engine was still on the set before; for the whole of the new set's
install (fifteen minutes and more on a slow line) every request for the build failed hard, and
once installed the switch waited for the host to be idle besides. Now the agent stages that set at
once, holds the build back from its server meanwhile and says why; the pool routes nothing to it —
a request is answered `503` with `Retry-After` and the agent's words — and switches as soon as the
set is staged and no request is running, without the idle wait. A failed install refuses the build
with its real reason, and is tried again no sooner than the install's own wait.

No PyTorch, no GPU, no network: the hub is `test_agent_pytorch`'s stand-in, the installer is the
real one over a source and a server stood in for here, and the pool runs on fake engines.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fakes.harness import EngineSpec, pool_harness
from gpm_agent import installs, pytorch_install
from gpm_agent.engines import EngineBusy
from gpm_agent.installs import Installer, InstallRefused, Release
from gpm_agent.models import ModelWork
from gpm_agent.pytorch_builds import Checked
from gpm_agent.pytorch_engine import build_packages
from gpm_server.supervisor import agents
from gpm_server.supervisor.agents import AgentView
from gpm_server.supervisor.upgrades import EngineUpgrades, needed_builds
from test_agent_pytorch import SPEC as PICTURE_SPEC
from test_agent_pytorch import TAG, Hub, client, engine_for, pull
from test_enhance_builds import SPEC as CLEANER_SPEC
from test_enhance_builds import reuse_repository

OLD, NEW = "2.15.0.4", "2.15.0.5"
LIBRARIES = {"torch", "diffusers", "transformers", "safetensors", "accelerate"}
WINDOWS = {"idle_needed_s": 600.0, "drain_s": 300.0, "check_s": 600.0}


class Source:
    """The engine's versions, as the agent carries them: each set's pins, a stage that waits for the
    test's word and may fail, and every stage counted."""

    engine = "pytorch"
    signature = "not checked"

    def __init__(self, sets: dict[str, set[str]]) -> None:
        self.sets = sets
        self.go = asyncio.Event()
        self.fail: str | None = None
        self.stages: list[str] = []

    def latest_here(self) -> str:
        return max(self.sets, key=installs.version_key)

    def packages_of(self, version: str, accelerator: str | None = None) -> frozenset[str] | None:
        return frozenset(self.sets[version]) if version in self.sets else None

    async def latest(self, http):
        return Release(version=self.latest_here(), tag="", assets=())

    async def release(self, http, version):
        return Release(version=version, tag="", assets=())

    async def stage(self, http, release, into, progress, room):
        self.stages.append(release.version)
        progress("downloading", 10, 100)
        await self.go.wait()
        if self.fail:
            raise InstallRefused(self.fail)
        (into / "venv" / "bin").mkdir(parents=True)
        (into / "venv" / "bin" / "python").write_text("")

    def program(self, version_dir: Path) -> Path:
        return version_dir / "venv" / "bin" / "python"


class Server:
    """The engine's server as the installer drives it: which version runs, and every start."""

    foreign_reason = "something else answers on the engine's port"

    def __init__(self, running: str | None) -> None:
        self.running, self.started = running, []

    def ours(self, *, fresh: bool = False) -> bool:
        return self.running is not None

    def running_version(self) -> str | None:
        return self.running

    def unread(self):
        return False

    async def foreign(self) -> bool:
        return False

    async def start(self, program, version, timeout_s):
        self.running = version
        self.started.append(version)
        return None

    async def stop(self) -> None:
        self.running = None


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


def installer_for(tmp_path, *, wanted="latest", new_pins=frozenset({"semamba-torch"}), old_pins=frozenset()):
    """The installer of a machine running the set before — which pins `old_pins` beside the libraries
    — whose pool asks for `wanted`; the newest set pins `new_pins` too."""
    source = Source({OLD: LIBRARIES | set(old_pins), NEW: LIBRARIES | set(new_pins)})
    engine_dir = tmp_path / "engines"
    (engine_dir / OLD / "venv" / "bin").mkdir(parents=True)
    clock = Clock()
    installer = Installer(source, engine_dir, Server(OLD), clock=clock)
    installer.record.running, installer.record.wanted = OLD, wanted
    return installer, source, clock


async def cleaner_on(tmp_path, *, residency="on_demand", **installer):
    """An enhancement build whose network comes from `semamba-torch`, whole on disk, on an engine run
    by the installer above."""
    engine = engine_for(tmp_path, hub=Hub(reuse_repository()), spec=CLEANER_SPEC)
    await pull(engine)
    engine.set_residency(residency)
    engine._wanted = {TAG} if residency == "pinned" else set()
    made, source, clock = installer_for(tmp_path, **installer)
    engine.use_installer(made)
    return engine, made, source, clock


async def staging(installer, source):
    """The installer's background job, let run until its stage has begun."""
    for _ in range(200):
        if source.stages:
            return
        await asyncio.sleep(0.005)
    raise AssertionError(f"nothing staged: {installer.state()}")


async def facts(engine):
    async with client(engine) as c:
        return await engine.describe(c)


def step(upgrades, info, now, *, busy=0, idle_s=0.0, held=frozenset(), another=False):
    """The pool's upgrade step for this host — by default one that served a request a moment ago."""
    return upgrades.next_step("mac", info, busy=busy, idle_s=idle_s, held=held, engine_answers=True,
                              another_upgrading=another, now=now, **WINDOWS)


# --- what a build needs, and what a set pins ---


def test_a_builds_packages_are_its_tasks_and_a_sets_pins_are_read_from_its_requirements():
    network = Checked(task="enhance-audio", class_name="SEMamba", files=("config.json", "model.safetensors"),
                      size_bytes=1)
    assert build_packages(network) == {"semamba-torch"}
    speech = Checked(task="text-to-speech", class_name="VoxCPM2Model",
                     files=("config.json", "model.safetensors", "watermark/config.json"), size_bytes=1)
    assert build_packages(speech) == {"voxcpm", "audioseal"}, "the package's, and its watermark part's"
    picture = Checked(task="text-to-image", class_name="StableDiffusionXLPipeline", files=(), size_bytes=1)
    assert build_packages(picture) == frozenset(), "a pipeline of the libraries alone needs no package"
    assert pytorch_install.normalised("Semamba_Torch") == "semamba-torch"

    mac = pytorch_install.PytorchSource(installs.Target(installs.MACOS, "arm64"), python="3.12", macos=lambda: "15.1")
    assert "semamba-torch" in mac.packages_of(NEW, "mps"), "D363's set pins the network's package"
    assert "semamba-torch" not in mac.packages_of(OLD, "mps") and "torch" in mac.packages_of(OLD, "mps")
    assert mac.packages_of("2.99.0") is None, "a version this agent carries no set for says nothing"


# --- the transition, end to end ---


async def test_the_set_that_pins_the_package_installs_at_once_and_is_switched_to_once_staged_not_before(tmp_path):
    engine, installer, source, _ = await cleaner_on(tmp_path)
    await installer.follow_wanted()
    await staging(installer, source)
    assert installer.busy and source.stages == [NEW], "staged at once, not at the pool's next pass"

    said = await facts(engine)
    assert TAG not in engine._plan()["builds"], "never handed to a server that could only fail it"
    assert TAG not in said["models_failed"]
    assert said["models_waiting"][TAG].startswith(
        f"it needs semamba-torch, which PyTorch {OLD}, the set this engine runs, does not pin: the engine is "
        f"moving to PyTorch {NEW}, which pins it — pytorch {NEW} is being installed (downloading")
    assert installer.state()["needed"] == {"version": NEW, "builds": [TAG]}

    upgrades = EngineUpgrades()
    assert step(upgrades, installer.state(), 0).action == "wait", "nothing staged: nothing to switch to"
    assert installer.server.started == []

    source.go.set()
    await installer.finished()
    assert installer.record.staged == NEW and installer.record.running == OLD
    assert installer.server.started == [], "staged beside the version running; the switch is the pool's"
    said = await facts(engine)
    assert f"pytorch {NEW} is installed, and is switched to as soon as no request is running" in said["models_waiting"][TAG]

    started = step(upgrades, installer.state(), 1)
    assert started.action == "start", "a request a moment ago: no idle period is waited for"
    assert TAG in started.summary and "not waited for to be idle" in started.summary
    switch = step(upgrades, installer.state(), 2)
    assert (switch.action, switch.version) == ("switch", NEW)
    await installer.want(NEW, True)
    await installer.finished()
    assert installer.record.running == NEW and installer.server.started == [NEW]

    said = await facts(engine)
    assert said["models_waiting"] == {} and TAG not in said["models_failed"]
    assert TAG in engine._plan()["builds"] and installer.state()["needed"] is None


async def test_a_new_agents_newly_carried_set_is_staged_at_its_first_look_without_the_pool(tmp_path):
    """The deploy order: an agent upgraded to a release carrying a newer set begins staging it at its
    own first look, from the pool's last word (`latest`) — never a version the pool did not ask for."""
    installer, source, _ = installer_for(tmp_path)
    await installer.follow_wanted()
    await staging(installer, source)
    assert installer.busy and source.stages == [NEW]
    source.go.set()
    await installer.finished()
    assert installer.record.staged == NEW and installer.server.started == []
    await installer.follow_wanted()
    assert source.stages == [NEW], "staged once"

    held, source, _ = installer_for(tmp_path / "held", wanted=OLD)
    await held.follow_wanted()
    assert not held.busy and source.stages == [], "a pool that holds the engine at a version is obeyed"


async def test_the_agents_own_look_stages_it_but_never_out_of_service(tmp_path):
    """The look every 30 s, and at the agent's start, stages it — save on a host out of service,
    where the pool asks for no version (D306)."""
    from gpm_agent.app import EngineUnit
    from test_agent_pytorch import a_mac, settings_for

    for out, staged in ((True, []), (False, [NEW])):
        installer, source, _ = installer_for(tmp_path / str(out))
        unit = EngineUnit(settings_for(tmp_path / str(out)), probes=a_mac(), transport=None, state_path=None,
                          installer=installer, pull_lock=asyncio.Lock())
        unit.work.out_of_service = out
        try:
            await unit.keep()
            if staged:
                await staging(installer, source)
            assert source.stages == staged
        finally:
            source.go.set()
            await installer.finished()
            await unit.aclose()


# --- what an app is answered meanwhile ---


async def test_meanwhile_the_build_is_reported_not_servable_and_never_loaded_or_failed(tmp_path):
    engine, installer, source, _ = await cleaner_on(tmp_path)
    await installer.follow_wanted()
    work = ModelWork(engine, client(engine), free_disk_bytes=lambda: 10**12, min_free_disk_gb=0, allow_delete=True)
    try:
        await work.apply({"tags": [TAG], "residency": "on_demand", "specs": {TAG: CLEANER_SPEC}})
        await work._task
        (row,) = (await work.snapshot())["models"]
        assert row["on_disk"] is False, "no pool — an older one too — routes to it"
        assert row["error"] is None and "moving to PyTorch 2.15.0.5" in row["waiting"]
        assert engine._current() is None, "no server started for a build it cannot serve"
    finally:
        source.go.set()
        await installer.finished()
        await work.aclose()


async def test_a_pinned_build_held_back_is_asked_again_never_waited_out_as_a_failure(tmp_path):
    engine, installer, source, _ = await cleaner_on(tmp_path, residency="pinned")
    await installer.follow_wanted()
    try:
        async with client(engine) as c:
            with pytest.raises(EngineBusy, match="moving to PyTorch 2.15.0.5"):
                await engine.hold(c, TAG, pinned=True)
        work = ModelWork(engine, client(engine), free_disk_bytes=lambda: 10**12, min_free_disk_gb=0, allow_delete=True)
        await work._hold(TAG, pinned=True)
        assert work.errors == {} and TAG not in work.pinned_by_agent, "not a failure, and not held"
        await work.aclose()
    finally:
        source.go.set()
        await installer.finished()


WORDS = (f"it needs semamba-torch, which PyTorch {OLD}, the set this engine runs, does not pin: the engine is "
         f"moving to PyTorch {NEW}, which pins it — pytorch {NEW} is being installed (downloading); ask again shortly")


def declared(models):
    return {"pool_settings": {"models_per_host": "declared"},
            "host_overrides": {host: {"models": names} for host, names in models.items()}}


def test_the_router_answers_a_build_held_back_503_with_retry_after_and_the_agents_words():
    with pool_harness(
        [EngineSpec(id="mac", resident=set(), available={"voice"}, residency="on_demand")],
        model_set=["voice", "cleaner"], **declared({"mac": ["voice", "cleaner"]}),
    ) as pool:
        # What its agent says: the voice on disk, the cleaner held back. The host has no agent
        # configured, so the pass leaves this view as it is.
        pool.supervisor.hosts["mac"].agent = AgentView(True, models={"models": [
            {"tag": "voice", "on_disk": True}, {"tag": "cleaner", "on_disk": False, "waiting": WORDS}]})
        pool.reprobe()
        with pool.client() as http:
            refused = http.post("/api/chat", json={"model": "cleaner", "stream": False,
                                                   "messages": [{"role": "user", "content": "hi"}]})
            served = http.post("/api/chat", json={"model": "voice", "stream": False,
                                                  "messages": [{"role": "user", "content": "hi"}]})
        assert served.status_code == 200, "the host serves its other models meanwhile"
        assert refused.status_code == 503 and refused.headers["Retry-After"] == "30"
        body = refused.json()
        assert body["reason"] == "no_eligible_host" and body["retry_after_s"] == 30
        assert body["detail"] == f"'cleaner' is not ready yet on mac, which serve their other models meanwhile; on mac: {WORDS}"
        said = pool.supervisor.hosts["mac"].agent.models
        assert agents.model_not_ready_words(said, "cleaner", on_disk=False, on_demand=True) == f"waiting — {WORDS}"
        assert agents.model_trouble(said, ["cleaner"]) == f"cleaner: {WORDS}", "a host held preparing says it too"


def test_a_host_whose_only_model_is_held_back_is_preparing_and_says_why():
    with pool_harness(
        [EngineSpec(id="mac", resident=set(), available=set(), residency="on_demand")],
        model_set=["cleaner"], **declared({"mac": ["cleaner"]}),
    ) as pool:
        pool.supervisor.hosts["mac"].agent = AgentView(True, models={"models": [
            {"tag": "cleaner", "on_disk": False, "waiting": WORDS}]})
        pool.reprobe()
        with pool.client() as http:
            refused = http.post("/api/chat", json={"model": "cleaner", "stream": False,
                                                   "messages": [{"role": "user", "content": "hi"}]})
        assert refused.status_code == 503 and "Retry-After" in refused.headers
        assert refused.json()["detail"].endswith(f"; on mac: {WORDS}"), refused.json()


# --- never mid-generation, and within the switch rules ---


def test_the_switch_never_starts_with_a_request_in_flight_and_drains_as_ever():
    staged = {"allowed": True, "engine": "pytorch", "running": OLD, "staged": NEW, "previous": None,
              "working": None, "error": None, "needed": {"version": NEW, "builds": ["cleaner"]}}
    upgrades = EngineUpgrades()
    assert step(upgrades, staged, 0, busy=1).action == "wait", "a request or clip in flight: not started"
    assert step(upgrades, staged, 1, busy=0, another=True).action == "wait", "one host upgrades at a time"
    assert step(upgrades, staged, 2).action == "start"
    assert step(upgrades, staged, 3, busy=1).action == "wait", "a request that came in before the drain ends first"
    assert step(upgrades, staged, 4).action == "switch"

    # Not the version the build needs, or nothing needed: the quiet moment is waited for, as before.
    for said in ({**staged, "needed": None}, {**staged, "needed": {"version": "2.15.0.6", "builds": ["cleaner"]}}):
        assert step(EngineUpgrades(), said, 0).action == "wait"
        assert step(EngineUpgrades(), said, 0, idle_s=900).action == "start"
    pinned = EngineUpgrades().next_step("mac", staged, busy=0, idle_s=0.0, held=frozenset(), engine_answers=True,
                                        another_upgrading=False, pinned=OLD, now=0, **WINDOWS)
    assert pinned.action == "wait", "a host whose configuration holds it to a version keeps it"


def test_only_a_well_formed_need_is_read():
    assert needed_builds({"needed": {"version": NEW, "builds": ["a", 3, "b\nc"]}}, NEW) == ["a"]
    assert needed_builds({"needed": {"version": NEW}}, NEW) == []
    for said in (None, {}, {"needed": "x"}, {"needed": {"version": OLD, "builds": []}}):
        assert needed_builds(said, NEW) is None


# --- a failed install, and builds the set serves ---


async def test_a_failed_install_refuses_the_build_with_its_reason_and_waits_out_the_installs_own_backoff(tmp_path):
    engine, installer, source, clock = await cleaner_on(tmp_path)
    source.fail = f"PyTorch {NEW} is not installed: it needs about 1.2 GB on the engines' volume"
    source.go.set()
    await installer.follow_wanted()
    await installer.finished()
    assert installer.record.error == source.fail

    said = await facts(engine)
    assert said["models_waiting"] == {} and installer.state()["needed"] is None
    assert said["models_failed"][TAG] == (
        f"it needs semamba-torch, which PyTorch {OLD}, the set this engine runs, does not pin; PyTorch {NEW} pins it, "
        f"and its install failed: {source.fail}; it is tried again in about 5 min, the install's own wait")
    assert TAG in engine._plan()["builds"], "refused by the server at its load, as before"

    await installer.follow_wanted()
    await installer.want("latest", False)
    assert source.stages == [NEW], "not again before the install's own wait"
    clock.now += installs.RETRY_AFTER_S
    source.fail = None
    await installer.follow_wanted()
    await installer.finished()
    assert source.stages == [NEW, NEW] and installer.record.staged == NEW
    assert "is installed, and is switched to" in (await facts(engine))["models_waiting"][TAG]


async def test_a_version_that_did_not_start_here_or_a_pinned_older_set_refuses_the_build_in_words(tmp_path):
    engine, installer, _, _ = await cleaner_on(tmp_path, wanted=OLD)
    said = await facts(engine)
    assert said["models_failed"][TAG].endswith(f"does not pin, and the pool holds this engine at PyTorch {OLD}")
    assert said["models_waiting"] == {}

    installer.record.wanted = "latest"
    installer.record.failed[NEW] = "it did not answer"
    said = await facts(engine)
    assert f"pytorch {NEW} did not start here before (it did not answer)" in said["models_failed"][TAG]

    del installer.record.failed[NEW]
    installer.record.previous = NEW
    said = await facts(engine)
    assert f"pytorch {NEW} ran here and was switched away from" in said["models_failed"][TAG], \
        "rolled back from: never waited for for ever"

    installer.record.previous = None
    installer.source.sets[NEW] = set(LIBRARIES)
    said = await facts(engine)
    assert said["models_failed"][TAG].endswith(f"does not pin, nor does PyTorch {NEW}, the version the pool asks for")


async def test_a_switch_that_did_not_happen_refuses_the_build_until_the_set_is_staged_again(tmp_path):
    engine, installer, source, _ = await cleaner_on(tmp_path)
    source.go.set()
    await installer.follow_wanted()
    await installer.finished()
    assert installer.record.staged == NEW

    server, stop = installer.server, installer.server.stop

    async def stopped_and_taken() -> None:  # another program takes the port as the server stops
        await stop()
        server.taken = True

    async def taken() -> bool:
        return getattr(server, "taken", False)

    server.stop, server.foreign = stopped_and_taken, taken
    await installer.want(NEW, True)
    await installer.finished()
    assert installer.record.staged == NEW and installer.server.started == []
    said = await facts(engine)
    assert f"the switch to pytorch {NEW} did not happen: {installer.server.foreign_reason}" in said["models_failed"][TAG]
    assert said["models_waiting"] == {} and installer.state()["needed"] is None, "never waited for for ever"


async def test_builds_the_set_running_serves_are_untouched(tmp_path):
    engine, installer, source, _ = await cleaner_on(tmp_path, old_pins={"semamba-torch"})
    said = await facts(engine)
    assert said["models_waiting"] == {} and TAG not in said["models_failed"] and TAG in engine._plan()["builds"]
    assert installer.state()["needed"] is None

    picture = engine_for(tmp_path / "picture", spec=PICTURE_SPEC)
    await pull(picture)
    picture.set_residency("on_demand")
    made, _, _ = installer_for(tmp_path / "picture")
    picture.use_installer(made)
    said = await facts(picture)
    assert said["models_waiting"] == {} and TAG in picture._plan()["builds"] and made.state()["needed"] is None


async def test_an_owners_own_python_says_nothing_of_sets_and_the_server_refuses_the_build_as_before(tmp_path):
    engine = engine_for(tmp_path, hub=Hub(reuse_repository()), spec=CLEANER_SPEC)
    await pull(engine)
    engine.set_residency("on_demand")
    said = await facts(engine)
    assert said["models_waiting"] == {} and TAG in engine._plan()["builds"]


def test_a_host_without_the_words_keeps_the_general_ones_beside_a_host_with_them():
    with pool_harness(
        [EngineSpec(id="mac", resident=set(), available={"voice"}, residency="on_demand"),
         EngineSpec(id="box", resident={"voice"}, available={"voice"}, kind="fixed-remote")],
        model_set=["voice", "cleaner"], **declared({"mac": ["voice", "cleaner"], "box": ["voice", "cleaner"]}),
    ) as pool:
        pool.supervisor.hosts["mac"].agent = AgentView(True, models={"models": [
            {"tag": "voice", "on_disk": True}, {"tag": "cleaner", "on_disk": False, "waiting": WORDS}]})
        pool.reprobe()
        with pool.client() as http:
            refused = http.post("/api/chat", json={"model": "cleaner", "stream": False,
                                                   "messages": [{"role": "user", "content": "hi"}]})
        assert refused.status_code == 503
        assert refused.json()["detail"] == (
            "'cleaner' is not ready yet on box, mac, which serve their other models meanwhile: its build is still "
            f"being fetched or loaded there, or failed — the host's status in the console says which; on mac: {WORDS}")


def test_the_console_says_a_held_back_build_is_waiting():
    from gpm_server.supervisor.control import _model_states

    (state,) = _model_states({"cleaner"}, progress={}, agent_models={"models": [
        {"tag": "cleaner", "on_disk": False, "waiting": WORDS}]}, resident=frozenset(), available=frozenset(),
        loads_by_restart=False, restart_asked=False)
    assert state == {"tag": "cleaner", "state": "waiting", "detail": WORDS}


def test_the_hosts_table_carries_the_words_to_the_router(tmp_path):
    from gpm_server.db import Database, HostRow, HostTable

    database = Database(tmp_path / "gpm.sqlite3")
    try:
        table = HostTable(database)
        table.publish(HostRow(host_id="mac", kind="local", transport_type="http", priority=0,
                              dial_url="http://127.0.0.1:8192", state="ready", workers=1, capabilities=(),
                              variants={}, resident=frozenset(), waiting={"cleaner": WORDS}))
        (row,) = table.all()
        assert row.waiting == {"cleaner": WORDS}
        table.publish(HostRow(host_id="mac", kind="local", transport_type="http", priority=0,
                              dial_url="http://127.0.0.1:8192", state="ready", workers=1, capabilities=(),
                              variants={}, resident=frozenset()))
        assert table.all()[0].waiting == {}
    finally:
        database.close()



def test_a_switch_that_did_not_happen_is_remembered_across_a_restart_of_the_agent(tmp_path):
    """The pool does not switch to such a version again by itself, so the agent must not forget it
    either: a restart that forgot it would keep a build waiting for a switch that never comes."""

    path = tmp_path / installs.STATE_FILE
    installs.InstallState(running="2.15.0", staged="2.15.0.5",
                          not_switched={"2.15.0.5": "the server could not be stopped", "../x": "no"}).write(path)
    read = installs.InstallState.read(path)
    assert read.not_switched == {"2.15.0.5": "the server could not be stopped"}
    assert installs.InstallState.read(tmp_path / "missing").not_switched == {}
