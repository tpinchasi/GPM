import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import gpm_agent.facts
import pytest

#: Every test sees the same machine wherever it runs: facts gathered in a test read no AMD card
#: from this machine's own kernel files (D302), which on a Linux machine with one they otherwise
#: would. The path names nothing — no such directory is kept in the repository, and none is made:
#: a place that is not there reads as a machine whose kernel says nothing. Set here, as this file
#: is imported, and not in a fixture: a test module may make its probes as it is imported, before
#: any fixture runs. A test of AMD's cards hands the facts a tree of its own (`Probes.sysfs`).
gpm_agent.facts.SYSFS = str(Path(__file__).parent / "fixtures" / "no-kernel-files")


def pytest_configure(config):
    """`GPM_TEST_SHARD` read once, at start, where a wrong value stops the run with its reason."""
    shard = os.environ.get("GPM_TEST_SHARD", "").strip()
    config._gpm_shard = None
    if shard:
        number, _, count = shard.partition("/")
        if not (number.isdigit() and count.isdigit() and 1 <= int(number) <= int(count)):
            raise pytest.UsageError(f"GPM_TEST_SHARD={shard!r}: say which share of how many, as 2/16")
        config._gpm_shard = (int(number), int(count))


def pytest_collection_modifyitems(config, items):
    """One share of the suite when `GPM_TEST_SHARD` says which (`2/16`: the second of sixteen), so
    CI runs the shares as parallel jobs. Every collected test lands in exactly one share — dealt in
    turn in collection order, which is the same in every job and every xdist worker — so the
    shares together are the whole suite, and each holds a slice of every file's slow tests."""
    if config._gpm_shard is None:
        return
    index, total = config._gpm_shard
    kept = [item for at, item in enumerate(items) if at % total == index - 1]
    config.hook.pytest_deselected(items=[item for at, item in enumerate(items) if at % total != index - 1])
    items[:] = kept


@pytest.fixture(autouse=True)
def _no_registry(monkeypatch):
    """Every test runs without the network (CLAUDE.md): a pool that tracks its engine's releases
    (D177) finds the registry away and keeps the shipped image. A test of the tracker hands it a
    fake fetch of its own."""
    async def away(url: str) -> bytes:
        raise ConnectionError("no network in tests")

    monkeypatch.setattr("gpm_server.engine_images._fetch", away)


@pytest.fixture(autouse=True)
def _no_image_registry(monkeypatch):
    """Every test runs without the network (CLAUDE.md): a container build's image check (D331)
    finds its registry away, and the image is said not checked. A test of the check hands it a fake
    registry of its own."""
    import httpx

    def away(request):
        raise httpx.ConnectError("no network in tests", request=request)

    monkeypatch.setattr("gpm_server.image_check.default_transport", httpx.MockTransport(away))

    async def on_the_internet(host):
        return ["1.2.3.4"]  # an address on the internet, never dialed: every test's transport is a fake

    monkeypatch.setattr("gpm_server.image_check.addresses_of", on_the_internet)


@pytest.fixture(autouse=True)
def _no_architecture_reads(monkeypatch):
    """Every test runs without the network (CLAUDE.md): the architecture check (D366)
    finds the hub and the engine's registry away, and says it could not check. A test of the check
    hands it a fake transport of its own."""
    import httpx

    def away(request):
        raise httpx.ConnectError("no network in tests", request=request)

    monkeypatch.setattr("gpm_server.architectures.default_transport", httpx.MockTransport(away))


@pytest.fixture(autouse=True)
def _no_hub_access_reads(monkeypatch):
    """Every test runs without the network (CLAUDE.md): whether anyone can read a hub repository
    (D395) is asked of a hub that is away. A test of it hands it a hub of its own."""
    import httpx

    def away(request):
        raise httpx.ConnectError("no network in tests", request=request)

    monkeypatch.setattr("gpm_server.hub_access.default_transport", httpx.MockTransport(away))


@pytest.fixture(autouse=True)
def _no_runner_reading(monkeypatch):
    """Every test sees the same machine wherever it runs: an Ollama agent made in a test reads no
    runner's memory from this machine's processes (D288), which on a Mac it otherwise would. A test
    of that hands the agent stand-ins of its own (`OllamaFacts.runners`)."""
    monkeypatch.setattr("gpm_agent.runner_memory.for_this_system", lambda sys_platform=None: None)


@pytest.fixture(autouse=True)
def _no_hub_token_file(monkeypatch):
    """Every test starts with no hub token file (D307): an agent a test made with one sets it for its
    process, as the agent's start does, and the next test must not read it."""
    from gpm_agent import modelhub

    monkeypatch.setattr(modelhub, "_token_file", modelhub.TokenFile())


@pytest.fixture(autouse=True)
def _no_public_sources(monkeypatch):
    """Every test runs without the network (CLAUDE.md): an agent's setup that tries the public sources
    (D333) finds each of them away — a port on this machine nothing listens on — and asks
    nobody, even under `pytest -s` at a terminal. A test of setup points them, and the terminal, at
    stand-ins of its own."""
    from gpm_agent import sources

    # Nor does the machine's own environment name a source, a CA file or a proxy for any test.
    for name in (*sources.ENVIRONMENT.values(), "https_proxy", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    away = "https://127.0.0.1:9"
    monkeypatch.setattr(sources, "PUBLIC", {field: f"{away}/{field}" for field in sources.PUBLIC})
    monkeypatch.setattr(sources, "OLLAMA_REGISTRY", f"{away}/v2/")
    monkeypatch.setattr(sources, "at_terminal", lambda: False)


@pytest.fixture
def allow_size_lookups():
    """Asked for by a test of the supervisor's own size lookups (D207), which points them at
    stand-ins for Ollama's site and the hub."""


@pytest.fixture(autouse=True)
def _no_size_lookups(request, monkeypatch):
    """Every test runs without the network (CLAUDE.md): the supervisor's lookup of its builds'
    published sizes (D207) is on by default and would read Ollama's site or the hub. A test of
    it asks for `allow_size_lookups` and gives it stand-ins."""
    if "allow_size_lookups" not in request.fixturenames:
        monkeypatch.setattr("gpm_server.directory.Directory.maybe_look_up_sizes", lambda self: False)
    # A supervisor a test starts as its own process does not see the patch above; it inherits
    # these, so whatever it reads is refused on this machine. A test that serves a stand-in
    # site sets its own address over them.
    monkeypatch.setenv("GPM_OLLAMA_SITE", "http://127.0.0.1:9")
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:9")


@pytest.fixture
def no_rocm_sets(monkeypatch):
    """The agent of a release that carries no locked set for AMD's cards for the engines it
    installs from sets (D335, D336) — as every release did before the first ROCm sets were
    committed: the pool refuses, in words, to rent AMD's cards for those engines. Every other
    answer is the agent's own."""
    from gpm_server import sizing

    carried = sizing.agent_carries
    monkeypatch.setattr(sizing, "agent_carries", lambda engine, platform: False if platform.endswith("-rocm")
                        and carried(engine, platform) is not None else carried(engine, platform))


@pytest.fixture(autouse=True)
def _no_startup_tls(monkeypatch):
    """Every test starts with no certificate given at startup (D368): `gpm serve` or
    `gpm supervise` run in a test lays its flags over every later read of a file in the process,
    and the machine's own environment names none for any test."""
    from gpm_server import tls

    for scope in tls._NAMES.values():
        for _, _, env in scope.values():
            monkeypatch.delenv(env, raising=False)
    monkeypatch.delenv("GPM_CA_FILE", raising=False)
    tls.set_startup(None)
    yield
    tls.set_startup(None)
