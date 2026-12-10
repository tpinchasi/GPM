"""One Ollama server per AMD card (D-AMD-CARDS).

A machine of several NVIDIA cards runs an Ollama on each, pinned by `CUDA_VISIBLE_DEVICES` (D190).
A machine of several AMD cards now does too, each pinned by `ROCR_VISIBLE_DEVICES` — the variable
Ollama's ROCm runner is pinned by on Linux — naming the card by its ROCm UUID, or else by its place
in ROCm's own numbering, read from the kernel's compute nodes as ROCm reads it. A processor's own
graphics never gets a server, and never makes a pin name the wrong card.

Every machine here is a tree of files laid out as the kernel lays out `/sys` and `/dev` — the PCI
devices of D302's tests and the compute driver's nodes — with a fake `ollama`; no card, no
driver and no ROCm.
"""

from __future__ import annotations

import errno
import os
import subprocess
import sys

import httpx
import pytest
from gpm_agent import facts as agent_facts
from gpm_agent import ollama_cards, rocm_devices
from gpm_agent import platform as host_platform
from gpm_agent.ollama_cards import AMD_PIN, Cards, OllamaCards
from test_agent_amd_cards import MI300X, PROCESSOR_GRAPHICS, RX_7900_XTX, KernelFiles
from test_ollama_per_card import (
    FAKE_OLLAMA,
    GIB,
    VERSION,
    free_ports,
    manifest,
    own_command,
    program,
    starts,
    version_on,
)

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the kernel's file names cannot be made on Windows")

#: Two MI300X's UUIDs as ROCm prints them (`rocminfo`'s `Uuid`): `GPU-` and the node's `unique_id`.
UNIQUE = (0x4E3F1C2B5A6D7E80, 0x1A2B3C4D5E6F7081)


def location(address: str) -> tuple[int, int]:
    """A PCI address as a compute node says it: its domain, and bus, slot and function packed."""
    domain, bus, rest = address.split(":")
    slot, function = rest.split(".")
    return int(domain, 16), (int(bus, 16) << 8) | (int(slot, 16) << 3) | int(function, 16)


class Machine(KernelFiles):
    """D302's machine of files, with the kernel's compute nodes beside its PCI devices."""

    def __init__(self, top):
        super().__init__(top)
        self.compute = self.root / "class" / "kfd" / "kfd" / "topology" / "nodes"
        self.compute.mkdir(parents=True)

    def processor(self, number: int, *, simds: int = 0) -> None:
        node = self.compute / str(number)
        node.mkdir()
        (node / "gpu_id").write_text("0\n")
        (node / "properties").write_text(f"cpu_cores_count 64\nsimd_count {simds}\nlocation_id 0\ndomain 0\n")

    def card_node(self, number: int, address: str, *, unique: int = 0, simds: int = 1216, offset: int = 0,
                  minor=None) -> None:
        """The compute node of the card at `address` — `offset` added to its place, as the kernel
        does for a partition after the first."""
        domain, place = location(address)
        minor = minor if minor is not None else int(self.nodes[address].removeprefix("renderD"))
        node = self.compute / str(number)
        node.mkdir()
        (node / "gpu_id").write_text(f"{40000 + number}\n")
        (node / "properties").write_text(
            f"cpu_cores_count 0\nsimd_count {simds}\nmem_banks_count 1\nlocation_id {place | offset}\n"
            f"domain {domain}\ndrm_render_minor {minor}\nhive_id 0\nunique_id {unique}\ngfx_target_version 90402\n")


@pytest.fixture
def box(tmp_path):
    return Machine(tmp_path / "machine")


def probes_of(box: Machine, system: str = "Linux") -> agent_facts.Probes:
    return agent_facts.Probes(system=lambda: system, machine=lambda: "x86_64", run=lambda command: None,
                              read=lambda path: None, sysfs=str(box.root), dev=str(box.dev))


def two_instincts(box: Machine, *, unique=UNIQUE) -> None:
    """Two MI300X — listed by PCI address 03 before c1 — whose compute nodes the kernel made in the
    other order, after two processors'."""
    box.device("0000:03:00.0", **MI300X)
    box.device("0000:c1:00.0", **MI300X)
    box.processor(0)
    box.processor(1)
    box.card_node(2, "0000:c1:00.0", unique=unique[0])
    box.card_node(3, "0000:03:00.0", unique=unique[1])


# --- ROCm's numbering, read as ROCm reads it ---


def test_cards_are_numbered_as_rocm_numbers_them_not_by_their_pci_order(box):
    two_instincts(box, unique=(0, 0))
    cards, problem = rocm_devices.numbered(probes_of(box), ["0000:03:00.0", "0000:c1:00.0"])
    assert problem is None
    assert [(card.pci_address, card.index, card.pin) for card in cards] == [
        ("0000:c1:00.0", 0, "0"), ("0000:03:00.0", 1, "1")]


def test_a_card_with_a_unique_id_is_pinned_by_its_uuid(box):
    two_instincts(box)
    cards, _ = rocm_devices.numbered(probes_of(box), ["0000:03:00.0", "0000:c1:00.0"])
    assert [card.pin for card in cards] == ["GPU-4E3F1C2B5A6D7E80", "GPU-1A2B3C4D5E6F7081"]


def test_a_card_this_agent_was_not_given_is_left_out_before_anything_is_numbered(box):
    """A container given the second card alone: ROCm in it numbers that card 0."""
    box.device("0000:03:00.0", **MI300X, given=False)
    box.device("0000:c1:00.0", **MI300X)
    box.card_node(1, "0000:03:00.0")
    box.card_node(2, "0000:c1:00.0")
    cards, problem = rocm_devices.numbered(probes_of(box), ["0000:c1:00.0"])
    assert problem is None and [(card.pci_address, card.index) for card in cards] == [("0000:c1:00.0", 0)]


def test_a_processors_graphics_with_a_compute_node_moves_the_numbers_after_it_as_rocm_does(box):
    """Its node is ROCm's device too: the cards after it are numbered after it — never as if it
    were not there."""
    box.device("0000:03:00.0", **RX_7900_XTX)
    box.device("0000:0c:00.0", **RX_7900_XTX)
    box.device("0000:c5:00.0", **PROCESSOR_GRAPHICS)
    box.processor(0)
    box.card_node(1, "0000:c5:00.0", simds=4)
    box.card_node(2, "0000:03:00.0")
    box.card_node(3, "0000:0c:00.0")
    cards, problem = rocm_devices.numbered(probes_of(box), ["0000:03:00.0", "0000:0c:00.0", "0000:c5:00.0"])
    assert problem is None
    assert [(card.pci_address, card.index) for card in cards] == [
        ("0000:c5:00.0", 0), ("0000:03:00.0", 1), ("0000:0c:00.0", 2)]


def test_a_listed_card_with_no_compute_node_is_left_out_and_moves_no_number(box):
    """A card the compute driver does not take — no node — is one ROCm does not compute on."""
    box.device("0000:03:00.0", **RX_7900_XTX)
    box.device("0000:0c:00.0", **RX_7900_XTX)
    box.device("0000:c5:00.0", **PROCESSOR_GRAPHICS)
    box.card_node(0, "0000:03:00.0")
    box.card_node(1, "0000:0c:00.0")
    cards, problem = rocm_devices.numbered(probes_of(box), ["0000:03:00.0", "0000:0c:00.0", "0000:c5:00.0"])
    assert problem is None and [(card.pci_address, card.index) for card in cards] == [
        ("0000:03:00.0", 0), ("0000:0c:00.0", 1)]


def test_a_card_in_partitions_is_not_numbered(box):
    """A partition after the first is a node of its own, its place offset by its number: no card
    is at that address, so which card is which cannot be told — nothing is numbered."""
    two_instincts(box)
    box.card_node(4, "0000:c1:00.0", offset=1, minor=int(box.nodes["0000:c1:00.0"].removeprefix("renderD")))
    cards, problem = rocm_devices.numbered(probes_of(box), ["0000:03:00.0", "0000:c1:00.0"])
    assert cards == [] and "compute node 4" in problem and "partition" in problem


@pytest.mark.parametrize("damage", ["no list", "gpu_id", "properties", "no render node"])
def test_a_compute_node_that_cannot_be_read_numbers_nothing(box, damage):
    two_instincts(box)
    node = box.compute / "3"
    if damage == "no list":
        os.rename(box.compute, box.compute.with_name("elsewhere"))
    elif damage == "gpu_id":
        (node / "gpu_id").write_text("not a number\n")
    elif damage == "properties":
        (node / "properties").unlink()
    else:
        (node / "properties").write_text("simd_count 1216\nlocation_id 768\ndomain 0\n")
    cards, problem = rocm_devices.numbered(probes_of(box), ["0000:03:00.0", "0000:c1:00.0"])
    assert cards == [] and problem


def test_a_render_node_the_container_is_refused_is_left_out_as_rocm_leaves_it(box):
    """A container whose device rules let it see a card's node but not open it: ROCm, refused with
    `EPERM`, leaves the card out before numbering — so does the agent."""
    two_instincts(box, unique=(0, 0))
    refused = str(box.dev / "dri" / box.nodes["0000:c1:00.0"])

    def open_node(path):
        if path == refused:
            raise PermissionError(errno.EPERM, "Operation not permitted", path)

    cards, problem = rocm_devices.numbered(probes_of(box), ["0000:03:00.0", "0000:c1:00.0"], open_node=open_node)
    assert problem is None and [(card.pci_address, card.index) for card in cards] == [("0000:03:00.0", 0)]


@pytest.mark.parametrize("failure", [errno.EACCES, errno.EIO, errno.ENXIO])
def test_a_render_node_that_cannot_be_opened_for_another_reason_numbers_nothing(box, failure):
    """ROCm fails its whole list then: no card is numbered, and the machine runs one server."""
    two_instincts(box)

    def open_node(path):
        raise OSError(failure, os.strerror(failure), path)

    cards, problem = rocm_devices.numbered(probes_of(box), ["0000:03:00.0", "0000:c1:00.0"], open_node=open_node)
    assert cards == [] and "could not be opened" in problem


@pytest.mark.skipif(os.geteuid() == 0, reason="the superuser opens a file whatever its mode")
def test_the_render_node_is_really_opened(box):
    two_instincts(box)
    (box.dev / "dri" / box.nodes["0000:03:00.0"]).chmod(0)
    cards, problem = rocm_devices.numbered(probes_of(box), ["0000:03:00.0", "0000:c1:00.0"])
    assert cards == [] and "could not be opened" in problem


def test_a_processors_node_with_compute_units_of_its_own_numbers_nothing(box):
    """The runtime may count such a node as a device, and every number after it would be off by one."""
    two_instincts(box)
    box.processor(5, simds=8)
    cards, problem = rocm_devices.numbered(probes_of(box), ["0000:03:00.0", "0000:c1:00.0"])
    assert cards == [] and "compute node 5 is a processor's with compute units" in problem
    found = ollama_cards.amd_cards({}, probes_of(box))
    assert "ROCm's numbering could not be told" in found.why_not


# --- which cards get a server ---


def test_two_cards_of_one_product_get_a_server_each_pinned_by_rocms_variable(box):
    two_instincts(box)
    found = ollama_cards.amd_cards({}, probes_of(box))
    assert found == Cards(("GPU-4E3F1C2B5A6D7E80", "GPU-1A2B3C4D5E6F7081"), AMD_PIN, MI300X["total"])


def test_a_processors_own_graphics_never_gets_a_server(box):
    """Two Radeon cards beside a processor's graphics: not one product, so one server spans them —
    the graphics would serve from the processor, as Ollama leaves such graphics out."""
    box.device("0000:03:00.0", **RX_7900_XTX)
    box.device("0000:0c:00.0", **RX_7900_XTX)
    box.device("0000:c5:00.0", **PROCESSOR_GRAPHICS)
    box.card_node(1, "0000:c5:00.0", simds=4)
    box.card_node(2, "0000:03:00.0")
    box.card_node(3, "0000:0c:00.0")
    found = ollama_cards.amd_cards({}, probes_of(box))
    assert len(found.pins) == 3 and "not all of one product" in found.why_not
    assert "(device ids 0x15bf, 0x744c)" in found.why_not
    layout = ollama_cards.plan(found.pins, {"small:1": GIB}, found.smallest_bytes, variable=found.variable,
                               why_not=found.why_not)
    assert layout.cards == () and layout.why == found.why_not


@pytest.mark.parametrize("name", ollama_cards.AMD_LIMITS)
def test_an_environment_that_already_limits_amds_cards_is_kept_whole(box, name):
    two_instincts(box)
    found = ollama_cards.amd_cards({name: "1"}, probes_of(box))
    assert f"{name}=1" in found.why_not
    assert ollama_cards.plan(found.pins, {}, found.smallest_bytes, why_not=found.why_not).cards == ()


def test_a_card_whose_device_id_was_not_read_is_one_server_as_the_pool_judges_it(box):
    two_instincts(box)
    (box.root / "devices" / "pci0000:00" / "0000:03:00.0" / "device").unlink()
    found = ollama_cards.amd_cards({}, probes_of(box))
    assert "(device ids 0x74a1, not read)" in found.why_not


def test_numbering_that_cannot_be_told_is_one_server_saying_why(box):
    two_instincts(box)
    (box.compute / "2" / "gpu_id").unlink()
    found = ollama_cards.amd_cards({}, probes_of(box))
    assert "ROCm's numbering could not be told" in found.why_not and "gpu_id" in found.why_not


def test_one_amd_card_or_none_and_any_system_but_linux_is_the_one_server(box):
    box.device("0000:03:00.0", **MI300X)
    assert ollama_cards.amd_cards({}, probes_of(box)) == Cards(("0000:03:00.0",), AMD_PIN)
    box.device("0000:c1:00.0", **MI300X)
    assert ollama_cards.amd_cards({}, probes_of(box, system="Darwin")) == Cards((), AMD_PIN)


# --- the agent's own runner and the launcher, on a machine of two AMD cards ---


@pytest.fixture
async def runner(tmp_path, box):
    two_instincts(box)
    port = free_ports(3)
    bin_dir = tmp_path / "bin"
    ollama = program(bin_dir, "ollama", FAKE_OLLAMA)
    client = httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=10)
    made = OllamaCards(
        tmp_path / "engines" / "ollama" / str(port), engine_url=f"http://127.0.0.1:{port}",
        models_path=str(tmp_path / "models"), client=client, cards=lambda: [], command=own_command(),
        amd=lambda: ollama_cards.amd_cards(made.environment(), probes_of(box)),
    )
    made.held = lambda: ["small:1"]
    made.test_program, made.test_bin = ollama, bin_dir
    yield made
    try:
        await made.stop()
    finally:
        for record in starts(bin_dir):
            said = host_platform.command_line(record["pid"]) or b""
            if host_platform.alive(record["pid"]) and str(ollama).encode() in said:
                os.kill(record["pid"], 9)
        await client.aclose()


async def test_the_agents_runner_puts_an_ollama_on_each_amd_card(runner, tmp_path):
    manifest(tmp_path / "models", "small:1", 4 * GIB)
    runner.set_pool_environment({"OLLAMA_NUM_PARALLEL": "8"})
    assert await runner.start(runner.test_program, VERSION, 30) is None
    started = {start["env"]["ROCR_VISIBLE_DEVICES"]: start["env"] for start in starts(runner.test_bin)}
    assert sorted(started) == ["GPU-1A2B3C4D5E6F7081", "GPU-4E3F1C2B5A6D7E80"]
    for env in started.values():
        assert env["CUDA_VISIBLE_DEVICES"] is None, "an AMD card is never pinned by CUDA's variable"
        assert env["OLLAMA_NUM_PARALLEL"] == "4"
    layout = ollama_cards.read_layout(tmp_path / "models", runner.port)
    assert [server["card"] for server in layout["servers"]] == ["GPU-4E3F1C2B5A6D7E80", "GPU-1A2B3C4D5E6F7081"]
    assert layout["running"] and await version_on(runner.port) == 200
    assert not runner.wants_restart()


async def test_models_too_large_for_one_amd_card_run_on_one_server(runner, tmp_path):
    manifest(tmp_path / "models", "small:1", 190 * GIB)
    assert await runner.start(runner.test_program, VERSION, 30) is None
    (only,) = starts(runner.test_bin)
    assert only["env"]["ROCR_VISIBLE_DEVICES"] is None
    assert "one server spans every card" in ollama_cards.read_layout(tmp_path / "models", runner.port)["why"]


#: The launcher as the restart script runs it, its own process — whose servers outlive it — reading
#: the test's files as a Linux machine's own.
LAUNCHER = """
import functools, sys
from gpm_agent import facts, ollama_cards
facts.SYSFS, facts.DEV = sys.argv[1], sys.argv[2]
facts.Probes = functools.partial(facts.Probes, system=lambda: "Linux")
sys.exit(ollama_cards.run_verb(sys.argv[3], sys.argv[4:]))
"""


def launch(box: Machine, bin_dir, verb: str, *more: str) -> subprocess.CompletedProcess:
    env = {name: value for name, value in os.environ.items() if name not in ollama_cards.AMD_LIMITS}
    env.update(PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", OLLAMA_NUM_PARALLEL="6")
    return subprocess.run([sys.executable, "-P", "-c", LAUNCHER, str(box.root), str(box.dev), verb, *more],
                          env=env, capture_output=True, text=True, timeout=120)


async def test_the_launcher_on_a_rented_machine_of_two_amd_cards_puts_an_ollama_on_each(tmp_path, box):
    """`gpm-agent ollama-start`, finding no NVIDIA card, puts a server on each AMD card."""
    two_instincts(box)
    bin_dir = tmp_path / "bin"
    program(bin_dir, "ollama", FAKE_OLLAMA)
    program(bin_dir, "nvidia-smi", "import sys\nsys.exit(9)\n")
    port, models = free_ports(3), str(tmp_path / "models")
    where = ("--port", str(port), "--models-dir", models)
    try:
        done = launch(box, bin_dir, "ollama-start", *where, "--pinned")
        assert done.returncode == 0, done.stderr
        started = starts(bin_dir)
        assert sorted(start["env"]["ROCR_VISIBLE_DEVICES"] for start in started) == [
            "GPU-1A2B3C4D5E6F7081", "GPU-4E3F1C2B5A6D7E80"], done.stdout
        assert all(start["env"]["OLLAMA_NUM_PARALLEL"] == "3" for start in started)
        assert len(ollama_cards.read_layout(models, port)["servers"]) == 2
        assert await version_on(port) == 200
    finally:
        stopped = launch(box, bin_dir, "ollama-stop", *where)
    assert stopped.returncode == 0, stopped.stderr
    assert await version_on(port) == 0 and await version_on(port + 1) == 0


# --- the pool's start, on a rented machine ---


@pytest.mark.parametrize("nvidia, kfd, render_nodes, archive, ran", [
    (2, False, 0, True, "launcher"),
    (0, True, 2, True, "launcher"),
    (1, True, 1, True, "single"),
    (0, False, 2, True, "single"),
    (0, True, 2, False, "single"),
])
def test_the_pools_start_runs_the_launcher_on_several_cards_of_either_maker(
        tmp_path, nvidia, kfd, render_nodes, archive, ran):
    """The script's own test, run by `sh`: more than one NVIDIA card as `nvidia-smi -L` lists them,
    or ROCm's compute node beside more than one render node — AMD's cards as a container is given
    them — runs the launcher; anything else the one server."""
    from gpm_server.engines import get_engine

    start = get_engine("ollama").default_start_command(port=11434, models_dir="/m", agent_archive="/a.pyz", proxy=False)
    head = start.split(" else ")[0]
    dev, bin_dir = tmp_path / "dev", tmp_path / "bin"
    (dev / "dri").mkdir(parents=True)
    if kfd:
        (dev / "kfd").write_text("")
    for at in range(render_nodes):
        (dev / "dri" / f"renderD{128 + at}").write_text("")
        (dev / "dri" / f"card{at}").write_text("")
    bin_dir.mkdir()
    smi = bin_dir / "nvidia-smi"
    smi.write_text("#!/bin/sh\n" + "".join(f"echo 'GPU {at}: NVIDIA L4 (UUID: GPU-{at})'\n" for at in range(nvidia)))
    smi.chmod(0o755)
    if archive:
        (tmp_path / "a.pyz").write_text("")
    script = (head.replace("/dev/", f"{dev}/").replace("/a.pyz", str(tmp_path / "a.pyz"))
              .replace(f"python3 {tmp_path / 'a.pyz'} ollama-start --port 11434 --pinned", "echo launcher")
              + " else echo single; fi")
    done = subprocess.run(["sh", "-c", script], capture_output=True, text=True,
                          env={"PATH": f"{bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin"})
    assert done.stdout.strip() == ran, done.stderr


def test_the_pools_numbers_for_both_makers_are_the_agents():
    from gpm_server.supervisor.renting import PIN_VARIABLES

    assert PIN_VARIABLES == {"cuda": ollama_cards.NVIDIA_PIN, "rocm": ollama_cards.AMD_PIN}

