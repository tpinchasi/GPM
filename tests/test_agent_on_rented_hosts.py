"""The pool puts its own agent on the hosts it rents (D63, D72).

The pool created the host, so the pool configures it: the packed agent goes over the SSH
connection the dead-man timer already needs, the agent mints a key for that host alone, and the
pool reaches it through a second forward.

The rule that shapes every test here: **no agent is never fatal.** A host that cannot take one
is prepared the way it always was and joins the pool.
"""

import subprocess
import zipfile

import pytest
from fakes.harness import BackgroundLoop
from gpm_server import agentpkg
from gpm_server.supervisor import hostagent

MINTED = "gpmg_" + "ab12" * 16


class FakeHost:
    """One rented host as the installer sees it: a shell to run in, and a file to write."""

    def __init__(self, *, python=True, minted=MINTED, start_ok=True):
        self.python = python
        self.minted = minted
        self.start_ok = start_ok
        self.commands: list[str] = []
        self.files: dict[str, bytes] = {}

    async def run(self, command: str):
        self.commands.append(command)
        if "command -v python3" in command:
            return (0, "/usr/bin/python3\n") if self.python else (0, "")
        if " init " in command:
            return 0, f"Agent key (shown once):\n\n  {self.minted}\n"
        if "serve" in command:
            return (0, "started\n") if self.start_ok else (1, "python3: cannot execute")
        return 0, ""

    async def push(self, data: bytes, path: str):
        self.files[path] = data
        return 0, ""


def install(host, archive):
    loop = BackgroundLoop()
    try:
        return loop.run(
            hostagent.install(run=host.run, push=host.push, archive=archive, engine_port=11434)
        )
    finally:
        loop.stop()


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "gpm-agent.pyz"
    path.write_bytes(b"not really a zipapp, but the installer only copies it")
    return path


# --- packing it ---


def test_the_agent_packs_into_one_file_that_runs(tmp_path):
    """Built from what is installed beside the supervisor: no network, no package index."""
    built = agentpkg.build(tmp_path / "gpm-agent.pyz")

    assert built.exists() and built.stat().st_size > 100_000
    inside = {name.split("/")[0] for name in zipfile.ZipFile(built).namelist()}
    assert "gpm_agent" in inside
    assert {"httpx", "starlette", "uvicorn"} <= inside, "its dependencies travel with it"
    assert agentpkg.digest(built) == agentpkg.digest(built)  # the same file names itself the same


def test_a_pool_that_cannot_pack_the_agent_says_so_instead_of_failing(tmp_path):
    assert agentpkg.cached(tmp_path, root="a-distribution-that-is-not-installed") is None


def test_an_archive_an_earlier_run_left_behind_is_never_shipped(tmp_path):
    """The fault this caught live: a supervisor shipping an agent packed weeks earlier.

    Its `init` predated the options the pool had begun sending, so every rented host joined
    agentless with "unrecognized arguments" — and nothing in the pool could tell, because the
    file was there and the pool trusted that it was current.
    """
    stale = tmp_path / "gpm-agent.pyz"
    stale.write_bytes(b"what an older pool packed")

    packed = agentpkg.cached(tmp_path)

    assert packed is not None
    assert packed.read_bytes() != b"what an older pool packed", "the stale file was shipped"
    assert "gpm_agent" in {n.split("/")[0] for n in zipfile.ZipFile(packed).namelist()}


def test_the_agent_is_packed_once_a_run_and_not_once_a_host(tmp_path, monkeypatch):
    """Rebuilding per run is cheap; rebuilding per host would put a build on every rental."""
    agentpkg.cached(tmp_path)

    builds = []
    monkeypatch.setattr(
        agentpkg, "build", lambda destination, root=agentpkg.ROOT_DISTRIBUTION: builds.append(destination)
    )
    agentpkg.cached(tmp_path)
    agentpkg.cached(tmp_path)

    assert builds == [], "packed again for a host that could have had the one from this run"


# --- putting it on a host ---


def test_the_agent_is_copied_started_and_mints_its_own_key(archive):
    host = FakeHost()

    key = install(host, archive)

    assert key == MINTED
    assert host.files[hostagent.ARCHIVE] == archive.read_bytes()
    ordered = " | ".join(host.commands)
    assert ordered.index("command -v python3") < ordered.index(" init ")
    assert ordered.index(" init ") < ordered.index("serve")
    assert "--host 127.0.0.1" in ordered, "the agent listens on loopback only"


@pytest.mark.parametrize("step, stopped", [("command -v", False), (" init ", False), ("pkill", True)])
@pytest.mark.parametrize("how", ["refused", "raised"])
def test_a_failed_install_says_whether_an_agent_running_there_may_be_gone(archive, step, stopped, how):
    """Only its last step stops the one that runs: before it, that one works on, its key good (D395)."""
    class Failing(FakeHost):
        async def run(self, command):
            if step in command:
                if how == "raised":
                    raise OSError("ssh could not be run")
                return 255, "connection closed"
            return await super().run(command)

    with pytest.raises((hostagent.AgentInstallFailed, OSError)) as failed:
        install(Failing(), archive)
    assert getattr(failed.value, "agent_stopped", False) is stopped


def test_a_host_without_an_interpreter_gets_no_agent(archive):
    """The rule that keeps this off the list of ways to lose money."""
    host = FakeHost(python=False)

    with pytest.raises(hostagent.AgentInstallFailed, match="no python3"):
        install(host, archive)

    assert hostagent.ARCHIVE not in host.files, "nothing is copied to a host that cannot run it"


class BootingHost(FakeHost):
    """A machine whose SSH is not accepting yet: every command fails at the connection."""

    async def run(self, command: str):
        self.commands.append(command)
        return 255, "Connection closed by 3.81.94.205 port 27522"


def test_a_machine_not_accepting_ssh_yet_is_not_read_as_one_without_python(archive):
    """Found on the owner's second vLLM rental: the check for an interpreter failed at the
    connection while the machine booted, and was reported as "no python3" — three times, after
    which the pool stopped trying, and a vLLM host that cannot fetch its weights without an
    agent was left to bill until given up."""
    with pytest.raises(hostagent.HostNotReachable, match="SSH did not get through"):
        install(BootingHost(), archive)


class TmuxAtLogin(FakeHost):
    """A machine whose login opens a terminal multiplexer for its `first` to `last` command, none of
    which runs — or, `anyway`, one that says so and runs each."""

    def __init__(self, first=1, last=99, anyway=False):
        super().__init__()
        self.first, self.last, self.anyway, self.asked = first, last, anyway, 0

    async def _through_login(self, answer):
        self.asked += 1
        refused = "open terminal failed: not a terminal\n"
        if self.anyway:
            code, output = await answer
            return code, refused + output
        if self.first <= self.asked <= self.last:
            answer.close()
            return 1, refused
        return await answer

    async def run(self, command: str):
        return await self._through_login(super().run(command))

    async def push(self, data: bytes, path: str):
        return await self._through_login(super().push(data, path))


@pytest.mark.parametrize("at", [1, 2, 3, 4])
def test_a_login_that_opens_a_terminal_is_a_machine_not_ready_yet(archive, at):
    """D391: whichever command it takes, none was run, so nothing was learned about the machine —
    not that its agent cannot be copied, set up or started, which used up an attempt."""
    host = TmuxAtLogin(first=at)
    with pytest.raises(hostagent.HostNotReachable, match="opens a terminal"):
        install(host, archive)
    host.last = 0  # its start-up script has run
    assert install(host, archive) == MINTED


def test_a_login_that_says_so_and_still_runs_the_command_is_no_obstacle(archive):
    assert install(TmuxAtLogin(anyway=True), archive) == MINTED


def test_an_unreachable_machine_does_not_use_up_its_attempts(archive, tmp_path):
    """The pool tries a few times and then leaves a host without an agent — but only counting
    tries that learned something about the machine."""
    from gpm_server.supervisor.renting import Fleet

    host = type("Host", (), {"agent": None, "agent_attempts": 0, "agent_detail": None,
                             "host_id": "rented-x", "engine": "vllm", "engine_port": 8000,
                             "lease_id": "lease-x", "connection": None})()
    fleet = Fleet.__new__(Fleet)
    fleet.rented = type("Rented", (), {"agent_on_rented_hosts": True, "agent_attempts": 3})()
    fleet.state_dir = tmp_path
    fleet._engines = {}
    fleet.config = type("Config", (), {"rented_engine": lambda self: "vllm", "engine_port": lambda self: 8000})()
    fleet.run_on_host = lambda h, command: BootingHost().run(command)
    fleet.push_to_host = lambda h, data, path: BootingHost().push(data, path)
    fleet.events = None
    import gpm_server.supervisor.renting as renting

    loop = BackgroundLoop()
    try:
        original = renting.agentpkg.cached
        renting.agentpkg.cached = lambda state_dir: archive
        for _ in range(5):
            loop.run(fleet.install_agent(host))
    finally:
        renting.agentpkg.cached = original
        loop.stop()
    assert host.agent_attempts == 0
    assert "waiting for the machine to accept SSH" in host.agent_detail


def test_an_agent_that_will_not_start_is_not_pretended_to_be_there(archive):
    with pytest.raises(hostagent.AgentInstallFailed, match="did not start"):
        install(FakeHost(start_ok=False), archive)


def test_a_key_the_pool_cannot_read_is_a_failed_install(archive):
    with pytest.raises(hostagent.AgentInstallFailed, match="did not mint a key"):
        install(FakeHost(minted="(nothing key-shaped here)"), archive)


# --- how the pool then dials it ---


def test_the_installed_agent_is_not_configuration(archive):
    """A key minted minutes ago on a machine the pool created lives in memory, never in the
    operator's file — where a key may only ever be named as an environment variable."""
    agent = hostagent.RentedAgent(url="http://127.0.0.1:1/", secret=MINTED)

    assert agent.key() == MINTED
    assert not hasattr(agent, "model_dump"), "it is deliberately not an AgentConfig"


def test_the_file_copy_carries_no_shell(archive):
    command = hostagent.push_command("/var/run/gpm/x; rm -rf /")
    assert "'/var/run/gpm/x; rm -rf /'" in command  # quoted whole, never split into shell


def test_a_file_copy_never_empties_the_file_a_running_agent_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(hostagent, "REMOTE_DIR", str(tmp_path))
    archive = tmp_path / "gpm-agent.pyz"
    archive.write_bytes(b"old")
    with archive.open("rb") as running:
        subprocess.run(["sh", "-c", hostagent.push_command(str(archive))], input=b"new one", check=True)
        assert running.read() == b"old"
    assert archive.read_bytes() == b"new one" and archive.stat().st_mode & 0o777 == 0o600
    # A copy cut short leaves what was there.
    cut = hostagent.push_command(str(archive)).replace("cat >", "false >")
    assert subprocess.run(["sh", "-c", cut]).returncode != 0 and archive.read_bytes() == b"new one"


# --- changing the worker count while the host runs (D56, stage 5) ---


class StubAgent:
    """An agent that answers a restart the way a real one does."""

    def __init__(self, status=200, engine_answers=True):
        self.status = status
        self.engine_answers = engine_answers
        self.asked: list[dict] = []
        self.manage_models = True

    def key(self):
        return MINTED

    async def restart(self, settings):
        self.asked.append(settings)
        return self.status, {"engine_answers": self.engine_answers, "settings": settings}


def test_an_agent_already_running_is_stopped_before_the_new_one_starts(archive):
    """Found live on an adopted host: the supervisor that restarted had kept no secret, so it
    minted a new key and started a second agent — which never bound the port the old one held.
    The check found the old one, said "started", and the pool was refused for the host's whole
    life. The old agent goes first; and the patterns must not match the shell running them."""
    import re

    host = FakeHost()
    install(host, archive)
    starting = next(c for c in host.commands if " serve" in c)
    pattern = hostagent.AGENT_PROCESS
    assert starting.index(f"pkill -f '{pattern}'") < starting.index("nohup python3")
    assert f"pgrep -f '{pattern}'" in starting
    # The shell running the command carries the whole command — the real `python3 … serve`
    # included — in its own command line, and a Linux `pkill -f` matches its parent. Found
    # live: the shell killed itself, the agent never started, and the install answered with
    # the provider's banner alone. (A BSD `pkill` spares its ancestors, so a test that ran the
    # command on a developer's Mac would have passed.)
    for shell in ("bash -c ", "sh -c ", "/bin/bash -c "):
        assert not re.search(pattern, shell + starting), "the pattern matches the shell running it"
    assert re.search(pattern, f"python3 {hostagent.ARCHIVE} -c {hostagent.SETTINGS} serve")
    assert re.search(pattern, f"/usr/bin/python3 {hostagent.ARCHIVE} -c {hostagent.SETTINGS} serve")
    assert not re.search(pattern, f"python3 {hostagent.ARCHIVE} -c {hostagent.SETTINGS} init --port 1")
