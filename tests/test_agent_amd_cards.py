"""An AMD card in the agent's facts, described as fully as an NVIDIA one (D302).

The kernel's own files are the source — the PCI devices its `amdgpu` driver holds, each with its
memory in bytes — so a machine with none of AMD's tools says the same; `amd-smi`, where it is
installed, adds the marketing name and the LLVM target, and `rocm-smi` a name. Every AMD card the
agent was given is reported: an Instinct, a Radeon, two of them, a processor's own graphics.
Nothing is decided by a name or by how much memory a card has.

Each machine here is a tree of files in the test's own folder, laid out as the kernel lays out
`/sys` and `/dev`, and what the tools would print: no card, no driver and no tool is needed.
"""

from __future__ import annotations

import io
import json
import shutil
import sys

import httpx
import pytest
from fakes.fake_ollama import FakeOllama
from fakes.harness import BackgroundLoop
from gpm_agent import app as agent_app
from gpm_agent import engine_state
from gpm_agent import facts as agent_facts
from gpm_agent.models import ModelWork
from gpm_agent.platform import program_environment
from gpm_agent.settings import Settings, fingerprint
from gpm_server.supervisor.agents import (
    AgentView,
    effective_capabilities,
    platform_of,
    unread_cards_of,
)
from test_agent import AGENT_KEY
from test_agent_deletes_what_it_fetched import CARDS, DRIVER_FILE, CardPool, Engine, work_on

#: The machines of these tests are trees of files named as Linux's kernel names them
#: (`0000:c1:00.0`), which Windows cannot hold; the probe reads AMD's cards on Linux alone.
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the kernel's file names cannot be made on Windows")

MIB = 1024 * 1024
#: The cards of the tests, as their machines' files say them: PCI device id, revision and class,
#: and memory in bytes. A data-center card says it is a processing accelerator, the others a
#: display controller.
MI300X = {"device": "0x74a1", "revision": "0x00", "kind": "0x120000", "total": 196288 * MIB, "used": 283 * MIB}
RX_7900_XTX = {"device": "0x744c", "revision": "0xc8", "kind": "0x030000", "total": 24560 * MIB, "used": 1215 * MIB}
PROCESSOR_GRAPHICS = {"device": "0x15bf", "revision": "0xc1", "kind": "0x030000", "total": 512 * MIB, "used": 97 * MIB}


class KernelFiles:
    """A machine's `/sys` and `/dev`, in the test's own folder. PCI devices as the kernel lists
    them: a link under `bus/pci/devices` to each device's directory, whose `driver` link names
    its driver and whose `subsystem` link says it is a PCI device. Each card's render node: a
    directory below the card's, in the kernel's list of them (`class/drm`), and its device node in
    `/dev/dri` where the machine — or the container — was given it. `/dev/kfd`, the node ROCm
    computes through; and the `amdgpu` module, where it is loaded."""

    def __init__(self, top):
        self.root, self.dev = top / "sys", top / "dev"
        (self.root / "bus" / "pci" / "devices").mkdir(parents=True)
        (self.root / "class" / "drm").mkdir(parents=True)
        (self.dev / "dri").mkdir(parents=True)
        (self.dev / "kfd").write_text("")
        self.next_node, self.nodes = 128, {}

    def device(self, address, *, vendor="0x1002", device="0x744c", revision="0xc8", kind="0x030000",
               driver="amdgpu", total=None, used=None, product=None, node=True, given=True):
        home = self.root / "devices" / "pci0000:00" / address
        home.mkdir(parents=True)
        for name, said in (("vendor", vendor), ("device", device), ("revision", revision), ("class", kind),
                           ("mem_info_vram_total", total), ("mem_info_vram_used", used)):
            if said is not None:
                (home / name).write_text(f"{said}\n")
        (home / "subsystem").symlink_to(self.root / "bus" / "pci")
        if product is not None:
            (home / "product_name").write_bytes(product if isinstance(product, bytes) else f"{product}\n".encode())
        if driver is not None:
            drivers = self.root / "bus" / "pci" / "drivers" / driver
            drivers.mkdir(parents=True, exist_ok=True)
            (home / "driver").symlink_to(drivers)
        (self.root / "bus" / "pci" / "devices" / address).symlink_to(home)
        if driver == "amdgpu" and node:
            name = self.nodes[address] = f"renderD{self.next_node}"
            self.next_node += 1
            (home / "drm" / name).mkdir(parents=True)
            (self.root / "class" / "drm" / name).symlink_to(home / "drm" / name)
            if given:
                (self.dev / "dri" / name).write_text("")
        return home

    def module(self, version=None):
        """The `amdgpu` module loaded — a packaged driver states its `version`, the kernel's own none."""
        home = self.root / "module" / "amdgpu"
        home.mkdir(parents=True, exist_ok=True)
        (self.dev / "kfd").write_text("")
        if version is not None:
            (home / "version").write_text(f"{version}\n")

    def _no_node(self, address):
        name = self.nodes.pop(address, None)
        if name is not None:
            (self.root / "class" / "drm" / name).unlink()
            (self.dev / "dri" / name).unlink(missing_ok=True)

    def unbind(self, address):
        """The driver lets go of the card — it is being loaded again, or would not load: the
        device stays on the bus, with none of what the driver said of it."""
        home = self.root / "devices" / "pci0000:00" / address
        self._no_node(address)
        (home / "driver").unlink()
        shutil.rmtree(home / "drm", ignore_errors=True)
        for name in ("mem_info_vram_total", "mem_info_vram_used", "product_name"):
            (home / name).unlink(missing_ok=True)

    def take_out(self, address):
        """The device is no longer on the bus: the card was taken out of the machine."""
        self._no_node(address)
        (self.root / "bus" / "pci" / "devices" / address).unlink()
        shutil.rmtree(self.root / "devices" / "pci0000:00" / address)

    def unload_module(self):
        shutil.rmtree(self.root / "module" / "amdgpu")
        (self.dev / "kfd").unlink(missing_ok=True)


@pytest.fixture
def kernel(tmp_path):
    return KernelFiles(tmp_path / "machine")


def machine(kernel, outputs=None, *, system="Linux", clock=None):
    """A machine by its kernel's files and what its commands would print; and what was run on it."""
    asked = []

    def run(command):
        asked.append(" ".join(command))
        return (outputs or {}).get(command[0])

    probes = agent_facts.Probes(system=lambda: system, machine=lambda: "x86_64", run=run, read=lambda path: None,
                                sysfs=str(kernel.root), dev=str(kernel.dev), **({"clock": clock} if clock else {}))
    return probes, asked


def amd_smi(*cards, bare=False):
    """What `amd-smi static --asic --bus --json` prints for these cards (address, name, target):
    the keys of AMD's own tool, a list under `gpu_data` — or bare, as its older releases print."""
    rows = [{
        "gpu": at,
        "asic": {"market_name": name, "vendor_id": "0x1002", "vendor_name": "Advanced Micro Devices Inc. [AMD/ATI]",
                 "subvendor_id": "0x1002", "device_id": "0x74a1", "subsystem_id": "0x74a1", "rev_id": "0x00",
                 "asic_serial": "N/A", "oam_id": at, "num_compute_units": 304, "target_graphics_version": target},
        "bus": {"bdf": address, "max_pcie_width": 16, "max_pcie_speed": {"value": 32, "unit": "GT/s"},
                "pcie_levels": "N/A", "pcie_interface_version": "Gen 5", "slot_type": "PCIE"},
    } for at, (address, name, target) in enumerate(cards)]
    return json.dumps(rows if bare else {"gpu_data": rows}, indent=4)


ROCM_SMI_HEADER = "device,Card Series,Card Model,Card Vendor,Card SKU,Subsystem ID,Device Rev,Node ID,GUID,GFX Version\n"


def rocm_smi_row(name="AMD Radeon RX 7900 XTX", device="0x744c", revision="0xc8", at=0):
    return f"card{at},{name},{device},Advanced Micro Devices Inc. [AMD/ATI],N/A,0x0e3b,{revision},{at + 1},4379{at},gfx1100\n"


def rocm_smi(*cards):
    """What `rocm-smi --showproductname --csv` prints for these cards (name, device id, revision)."""
    return ROCM_SMI_HEADER + "".join(rocm_smi_row(*card, at=at) for at, card in enumerate(cards))


# --- each kind of AMD card ---


def test_an_instinct_card_is_described_as_fully_as_an_nvidia_one(kernel):
    """A data-center card on AMD's packaged driver with `amd-smi` installed: every field."""
    kernel.module("6.12.12")
    kernel.device("0000:c1:00.0", **MI300X)
    probes, asked = machine(kernel, {"amd-smi": amd_smi(("0000:c1:00.0", "AMD Instinct MI300X", "gfx942"))})
    found = agent_facts.gather(probes, "/models")
    assert found["accelerators"] == [{
        "kind": "rocm", "name": "AMD Instinct MI300X", "memory_bytes": 196288 * MIB, "unified": False,
        "pci_address": "0000:c1:00.0", "device_id": "0x74a1", "memory_used_bytes": 283 * MIB,
        "driver": "6.12.12", "target": "gfx942",
    }]
    assert found["capabilities"] == ["rocm"]
    # The target is AMD's own field: nothing of it is put where NVIDIA's compute capability goes.
    assert "compute_capability" not in found["accelerators"][0]
    assert asked == ["nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits",
                     "amd-smi static --asic --bus --json"], "rocm-smi is not asked once amd-smi named the card"


def test_a_radeon_card_is_read_from_the_kernel_alone_where_no_tool_is_installed(kernel):
    """A consumer card on the kernel's own driver, in a container with none of AMD's tools: its
    memory, in use and in all, and its ids — and no driver's version, since that driver has none
    of its own. Nothing is guessed for what only a tool would say."""
    kernel.module()
    kernel.device("0000:03:00.0", **RX_7900_XTX)
    probes, asked = machine(kernel)
    assert agent_facts.accelerators(probes) == [{
        "kind": "rocm", "name": "AMD card 1002:744c", "memory_bytes": 24560 * MIB, "unified": False,
        "pci_address": "0000:03:00.0", "device_id": "0x744c", "memory_used_bytes": 1215 * MIB,
    }]
    assert [command.split()[0] for command in asked] == ["nvidia-smi", "amd-smi", "rocm-smi"]


def test_a_radeon_card_takes_its_name_and_target_from_amd_smi(kernel):
    kernel.module()
    kernel.device("0000:03:00.0", **RX_7900_XTX)
    probes, _ = machine(kernel, {"amd-smi": amd_smi(("0000:03:00.0", "AMD Radeon RX 7900 XTX", "gfx1100"))})
    (card,) = agent_facts.accelerators(probes)
    assert (card["name"], card["target"], card["memory_bytes"]) == ("AMD Radeon RX 7900 XTX", "gfx1100", 24560 * MIB)
    assert "driver" not in card


def test_amd_cards_are_listed_in_the_order_of_their_pci_addresses(kernel):
    """Whatever order the kernel's directory or a tool lists them in: the address is each card's
    own, the same at every start — read as the numbers it is made of, so a domain written with
    five digits comes after one written with four. A tool's answer is matched to a card by that
    address, never by its place in the list."""
    kernel.module("6.12.12")
    kernel.device("10000:e0:00.0", **MI300X)      # as text, before `2000:…`; as a number, after
    kernel.device("0000:c1:00.0", **MI300X)       # made before `0000:03:…`, listed after
    kernel.device("0000:03:00.0", **RX_7900_XTX)
    kernel.device("2000:01:00.0", **MI300X)       # another PCI domain: after every card of domain 0
    said = amd_smi(("2000:01:00.0", "AMD Instinct MI300X", "gfx942"),
                   ("10000:e0:00.0", "AMD Instinct MI300X", "gfx942"),
                   ("0000:c1:00.0", "AMD Instinct MI300X", "gfx942"),
                   ("0000:03:00.0", "AMD Radeon RX 7900 XTX", "gfx1100"))
    probes, _ = machine(kernel, {"amd-smi": said})
    cards = agent_facts.accelerators(probes)
    assert [(c["pci_address"], c["name"], c["target"], c["memory_bytes"]) for c in cards] == [
        ("0000:03:00.0", "AMD Radeon RX 7900 XTX", "gfx1100", 24560 * MIB),
        ("0000:c1:00.0", "AMD Instinct MI300X", "gfx942", 196288 * MIB),
        ("2000:01:00.0", "AMD Instinct MI300X", "gfx942", 196288 * MIB),
        ("10000:e0:00.0", "AMD Instinct MI300X", "gfx942", 196288 * MIB),
    ]


def test_a_processors_own_graphics_is_listed_with_the_memory_the_kernel_says(kernel):
    """A machine whose only AMD device is its processor's graphics: listed like any card, with
    its small memory. Whether a model fits it is for what reads the memory to say."""
    kernel.module()
    kernel.device("0000:c5:00.0", **PROCESSOR_GRAPHICS)
    probes, _ = machine(kernel, {"amd-smi": amd_smi(("0000:c5:00.0", "AMD Radeon 780M Graphics", "gfx1103"))})
    found = agent_facts.gather(probes, "/models")
    assert found["accelerators"] == [{
        "kind": "rocm", "name": "AMD Radeon 780M Graphics", "memory_bytes": 512 * MIB, "unified": False,
        "pci_address": "0000:c5:00.0", "device_id": "0x15bf", "memory_used_bytes": 97 * MIB, "target": "gfx1103",
    }]
    assert found["capabilities"] == ["rocm"]


def test_an_nvidia_card_beside_amd_graphics_is_a_machine_of_both(kernel):
    kernel.module()
    kernel.device("0000:c5:00.0", **PROCESSOR_GRAPHICS)
    probes, _ = machine(kernel, {"nvidia-smi": CARDS})
    found = agent_facts.gather(probes, "/models")
    assert [(card["kind"], card["memory_bytes"]) for card in found["accelerators"]] == [
        ("cuda", 49140 * MIB), ("rocm", 512 * MIB)]
    assert found["capabilities"] == ["cuda", "rocm"]


@pytest.mark.parametrize("name", ["AMD Instinct MI300X", "AMD Radeon RX 7900 XTX", "Radeon 780M", "x", "NVIDIA", "none"])
@pytest.mark.parametrize("total", [0, 1, 512 * MIB, 196288 * MIB])
def test_no_card_is_left_out_for_its_name_or_its_size(kernel, name, total):
    kernel.device("0000:03:00.0", total=total, used=0)
    probes, _ = machine(kernel, {"amd-smi": amd_smi(("0000:03:00.0", name, "gfx1100"))})
    (card,) = agent_facts.accelerators(probes)
    assert (card["kind"], card["name"], card["memory_bytes"]) == ("rocm", name, total)


# --- what is, and is not, an AMD card ---


def test_only_a_device_the_amdgpu_driver_holds_is_a_card(kernel):
    """AMD's vendor id is on a card's sound device too, and on a card the old `radeon` driver
    holds or no driver at all: none of them is a card ROCm computes on. Another maker's device is
    not AMD's whatever holds it. And a card's PCI class decides nothing."""
    kernel.module()
    kernel.device("0000:03:00.0", **RX_7900_XTX)
    kernel.device("0000:03:00.1", device="0xab30", kind="0x040300", driver="snd_hda_intel")
    kernel.device("0000:04:00.0", device="0x6810", driver="radeon")
    kernel.device("0000:05:00.0", device="0x744c", driver=None)
    kernel.device("0000:06:00.0", vendor="0x10de", device="0x2684", driver="amdgpu", total=24 * 1024 * MIB)
    kernel.device("0000:07:00.0", vendor="1002", driver="amdgpu", total="what")  # no memory read, still a card
    kernel.device("0000:08:00.0", kind=None, driver="amdgpu", total=8 * 1024 * MIB)  # no class said, still a card
    (kernel.root / "bus" / "pci" / "devices" / "not-a-device").mkdir()
    probes, _ = machine(kernel)
    assert [(card["pci_address"], card["memory_bytes"]) for card in agent_facts.accelerators(probes)] == [
        ("0000:03:00.0", 24560 * MIB), ("0000:07:00.0", None), ("0000:08:00.0", 8 * 1024 * MIB)]


def test_a_machine_with_no_amd_card_asks_amds_tools_nothing(kernel):
    """The tools read the kernel's files too: where those list no card there is nothing to ask,
    and a Linux machine without one is said to have none, not to be unknown."""
    kernel.device("0000:00:02.0", vendor="0x8086", device="0x46a6", driver="i915")
    probes, asked = machine(kernel, {"amd-smi": amd_smi(("0000:03:00.0", "AMD Radeon RX 7900 XTX", "gfx1100")),
                                    "rocm-smi": rocm_smi(("AMD Radeon RX 7900 XTX", "0x744c", "0xc8"))})
    assert agent_facts.accelerators(probes) == []
    assert asked == ["nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits"]
    # No kernel files at all — the tree is not there: the same answer, and nothing raised.
    kernel.root = kernel.root / "absent"
    assert agent_facts.accelerators(machine(kernel)[0]) == []


@pytest.mark.parametrize("system", ["Windows", "Darwin"])
def test_amd_cards_are_read_on_linux_alone(kernel, system):
    kernel.module()
    kernel.device("0000:03:00.0", **RX_7900_XTX)
    probes, asked = machine(kernel, system=system)
    assert agent_facts.accelerators(probes) is None, "could not tell — never a card read from another system's files"
    assert all(command.startswith("nvidia-smi") for command in asked)


# --- the cards an agent was given: a container sees the whole machine's files ---


def test_an_agent_is_told_only_the_cards_it_was_given(kernel):
    """The kernel's files list every card of the machine, to a container as well. A program
    reaches a card through its render node and `/dev/kfd`, and a container holds only the nodes it
    was given: a card whose node is not there is not this agent's."""
    kernel.module()
    kernel.device("0000:03:00.0", **RX_7900_XTX)
    kernel.device("0000:c1:00.0", given=False, **MI300X)   # on the machine, its node not passed in
    kernel.device("0000:c2:00.0", **MI300X)
    # Nodes that are no PCI card's, and names that are no render node, belong to none.
    (kernel.root / "devices" / "virtual" / "drm" / "renderD200").mkdir(parents=True)
    (kernel.root / "class" / "drm" / "renderD200").symlink_to(kernel.root / "devices" / "virtual" / "drm" / "renderD200")
    (kernel.root / "class" / "drm" / "version").write_text("drm 1.1.0\n")
    (kernel.root / "class" / "drm" / "renderDx").mkdir()
    (kernel.dev / "dri" / "renderD200").write_text("")
    said = amd_smi(("0000:03:00.0", "AMD Radeon RX 7900 XTX", "gfx1100"), ("0000:c1:00.0", "AMD Instinct MI300X", "gfx942"),
                   ("0000:c2:00.0", "AMD Instinct MI300X", "gfx942"))
    probes, _ = machine(kernel, {"amd-smi": said})
    assert [card["pci_address"] for card in agent_facts.amd_cards(probes)] == ["0000:03:00.0", "0000:c2:00.0"]

    # Each card's node is its own: with the first card's taken away, the others' do not stand in.
    (kernel.dev / "dri" / kernel.nodes["0000:03:00.0"]).unlink()
    assert [card["pci_address"] for card in agent_facts.amd_cards(probes)] == ["0000:c2:00.0"]


def test_a_container_given_no_amd_node_has_no_amd_card(kernel):
    """A container given an NVIDIA card, on a machine whose processor has AMD graphics: the
    kernel's files show that graphics, and nothing of AMD's was passed in — not `/dev/kfd`, the
    node ROCm computes through. The machine is one of NVIDIA's cards alone, and AMD's tools are
    not asked."""
    kernel.module()
    kernel.device("0000:c5:00.0", given=False, **PROCESSOR_GRAPHICS)
    (kernel.dev / "kfd").unlink()
    probes, asked = machine(kernel, {"nvidia-smi": CARDS, "amd-smi": amd_smi(("0000:c5:00.0", "AMD Radeon 780M", "gfx1103"))})
    found = agent_facts.gather(probes, "/models")
    assert [card["kind"] for card in found["accelerators"]] == ["cuda"] and found["capabilities"] == ["cuda"]
    assert not any(command.startswith(("amd-smi", "rocm-smi")) for command in asked)

    # `/dev/kfd` alone reaches no card: the card's own node is needed too — and the two together do.
    (kernel.dev / "kfd").write_text("")
    assert agent_facts.amd_cards(probes) == []
    (kernel.dev / "dri" / kernel.nodes["0000:c5:00.0"]).write_text("")
    assert [card["pci_address"] for card in agent_facts.amd_cards(probes)] == ["0000:c5:00.0"]
    # No `/dev` to look in at all: none.
    kernel.dev = kernel.dev / "absent"
    assert agent_facts.amd_cards(machine(kernel)[0]) == []


def test_a_card_whose_render_node_the_kernel_does_not_name_is_not_held_to_one(kernel):
    """Where the kernel's files name no render node for a card — a layout this does not know —
    the card is taken as given wherever `/dev/kfd` is: left out only by what is known."""
    kernel.device("0000:03:00.0", node=False, **RX_7900_XTX)
    assert [card["pci_address"] for card in agent_facts.amd_cards(machine(kernel)[0])] == ["0000:03:00.0"]
    shutil.rmtree(kernel.root / "class")  # no list of render nodes at all
    assert [card["pci_address"] for card in agent_facts.amd_cards(machine(kernel)[0])] == ["0000:03:00.0"]
    (kernel.dev / "kfd").unlink()
    assert agent_facts.amd_cards(machine(kernel)[0]) == []


# --- the kernel's files, read defensively ---


@pytest.mark.parametrize("total, used, said", [
    ("25753026560", "1273659392", (25753026560, 1273659392)),
    (None, None, (None, None)),                       # the files are not there
    ("", "\n", (None, None)),                         # nothing in them
    ("-1", "-5", (None, None)),                       # never a negative amount
    ("25753026560 bytes", "0x10", (None, None)),      # not the number the kernel documents
    ("25753026560", None, (25753026560, None)),
])
def test_a_cards_memory_is_what_its_files_say_in_bytes_or_not_said(kernel, total, used, said):
    kernel.device("0000:03:00.0", total=total, used=used)
    (card,) = agent_facts.amd_cards(machine(kernel)[0])
    assert (card["memory_bytes"], card.get("memory_used_bytes")) == said
    assert ("memory_used_bytes" in card) is (said[1] is not None)


@pytest.mark.parametrize("version, said", [
    ("6.12.12", "6.12.12"), ("6.14.14-2164967.24.04", "6.14.14-2164967.24.04"),
    (None, None),                                     # the kernel's own driver states none
    ("", None), ("unknown", None), ("6", None), ("6.12 or so", None), ("9" * 300, None),
])
def test_the_driver_is_the_modules_own_version_where_it_states_one(kernel, version, said):
    kernel.module(version)
    kernel.device("0000:03:00.0", **RX_7900_XTX)
    kernel.device("0000:04:00.0", **RX_7900_XTX)
    cards = agent_facts.amd_cards(machine(kernel)[0])
    assert [card.get("driver") for card in cards] == [said, said], "one driver holds every card"


def test_a_server_cards_own_product_name_is_used_where_no_tool_names_it(kernel):
    """Some server cards carry a product name the kernel reads from them. It is the card's own
    memory chip's bytes: read as text, with what is not text replaced, never raised on."""
    kernel.device("0000:c1:00.0", product="AMD Instinct MI300X", **MI300X)
    kernel.device("0000:c2:00.0", product=b"MI300X\xff\xfe \x00card\x07\n", **MI300X)
    kernel.device("0000:c3:00.0", product=b"\n", **MI300X)
    kernel.device("0000:c4:00.0", product="N/A", **MI300X)
    probes, _ = machine(kernel)
    assert [card["name"] for card in agent_facts.amd_cards(probes)] == [
        "AMD Instinct MI300X", "MI300X\ufffd\ufffd card", "AMD card 1002:74a1", "AMD card 1002:74a1"]
    # Only what the facts are said to carry is in them: nothing read aside is.
    assert all(set(card) <= {"kind", "name", "memory_bytes", "unified", "pci_address", "device_id",
                             "memory_used_bytes", "driver", "target"} for card in agent_facts.amd_cards(probes))
    # A tool's name comes first where it gives one.
    named, _ = machine(kernel, {"amd-smi": amd_smi(("0000:c1:00.0", "AMD Instinct MI300X (as marketed)", "gfx942"))})
    assert agent_facts.amd_cards(named)[0]["name"] == "AMD Instinct MI300X (as marketed)"


def test_a_card_whose_device_id_cannot_be_read_is_still_a_card(kernel):
    home = kernel.device("0000:03:00.0", **RX_7900_XTX)
    (home / "device").write_text("what\n")
    (card,) = agent_facts.amd_cards(machine(kernel)[0])
    assert card["name"] == "AMD card" and "device_id" not in card and card["memory_bytes"] == 24560 * MIB


# --- what the tools print, read defensively ---


def test_amd_smi_is_read_under_gpu_data_or_as_a_bare_list_or_after_a_warning(kernel):
    kernel.device("0000:03:00.0", **RX_7900_XTX)
    rows = (("0000:03:00.0", "AMD Radeon RX 7900 XTX", "gfx1100"),)
    for said in (amd_smi(*rows), amd_smi(*rows, bare=True),
                 "WARNING: User is missing the following required groups: render\n" + amd_smi(*rows),
                 "[warning] not in the render group\n" + amd_smi(*rows, bare=True)):
        (card,) = agent_facts.amd_cards(machine(kernel, {"amd-smi": said})[0])
        assert (card["name"], card["target"]) == ("AMD Radeon RX 7900 XTX", "gfx1100"), said[:60]


def asic(**changes):
    """One card's row as `amd-smi` prints it, with these keys of it changed (None: left out)."""
    row = json.loads(amd_smi(("0000:03:00.0", "AMD Radeon RX 7900 XTX", "gfx1100")))["gpu_data"][0]
    for key, value in changes.items():
        part, _, field = key.partition("__")
        if field == "":
            row[part] = value
        elif value is None:
            del row[part][field]
        else:
            row[part][field] = value
    return json.dumps({"gpu_data": [row]})


@pytest.mark.parametrize("said, name, target", [
    # A key missing, renamed or of another shape says nothing for that fact — and only for it.
    (asic(asic__market_name=None), "AMD card 1002:744c", "gfx1100"),
    (asic(asic__market_name="N/A"), "AMD card 1002:744c", "gfx1100"),
    (asic(asic__market_name="0x744c"), "AMD card 1002:744c", "gfx1100"),   # an id where it knows no name
    (asic(asic__market_name=["AMD"]), "AMD card 1002:744c", "gfx1100"),
    (asic(asic__market_name="  AMD\tRadeon\nRX 7900 XTX\x1b[0m "), "AMD Radeon RX 7900 XTX [0m", "gfx1100"),
    (asic(asic__market_name="A" * 500), "A" * 100, "gfx1100"),
    (asic(asic__target_graphics_version=None), "AMD Radeon RX 7900 XTX", None),
    (asic(asic__target_graphics_version="N/A"), "AMD Radeon RX 7900 XTX", None),
    # What amd-smi prints for a target it could not read: the largest number, in hex.
    (asic(asic__target_graphics_version="gfxffffffffffffffff"), "AMD Radeon RX 7900 XTX", None),
    (asic(asic__target_graphics_version="8.9"), "AMD Radeon RX 7900 XTX", None),
    (asic(asic__target_graphics_version=1100), "AMD Radeon RX 7900 XTX", None),
    (asic(asic__target_graphics_version=" GFX90A "), "AMD Radeon RX 7900 XTX", "gfx90a"),
    # No address, or not this card's: which card the row is cannot be told, so nothing is taken.
    (asic(bus__bdf=None), "AMD card 1002:744c", None),
    (asic(bus__bdf="N/A"), "AMD card 1002:744c", None),
    (asic(bus="N/A"), "AMD card 1002:744c", None),
    (asic(bus__bdf="0000:04:00.0"), "AMD card 1002:744c", None),
    (asic(asic="N/A"), "AMD card 1002:744c", None),
    # Not what the tool is documented to print at all.
    ("", "AMD card 1002:744c", None),
    ("amd-smi: command failed", "AMD card 1002:744c", None),
    ("{", "AMD card 1002:744c", None),
    ("null", "AMD card 1002:744c", None),
    ('{"gpu_data": "N/A"}', "AMD card 1002:744c", None),
    ('{"gpu_data": [null, 3, "card", []]}', "AMD card 1002:744c", None),
    ("[" * 100_000, "AMD card 1002:744c", None),
])
def test_what_amd_smi_does_not_say_is_not_said(kernel, said, name, target):
    """Its JSON is another program's output: a key missing or renamed yields "not said" for that
    fact — never a crash, never a guess — and the kernel's own facts stand whatever it prints."""
    kernel.device("0000:03:00.0", **RX_7900_XTX)
    (card,) = agent_facts.amd_cards(machine(kernel, {"amd-smi": said})[0])
    assert (card["name"], card.get("target")) == (name, target)
    assert ("target" in card) is (target is not None)
    assert (card["memory_bytes"], card["memory_used_bytes"], card["pci_address"]) == (24560 * MIB, 1215 * MIB, "0000:03:00.0")


def test_an_address_amd_smi_gives_twice_with_different_answers_says_nothing(kernel):
    kernel.device("0000:03:00.0", **RX_7900_XTX)
    twice = amd_smi(("0000:03:00.0", "AMD Radeon RX 7900 XTX", "gfx1100"), ("0000:03:00.0", "AMD Instinct MI300X", "gfx942"))
    (card,) = agent_facts.amd_cards(machine(kernel, {"amd-smi": twice})[0])
    assert card["name"] == "AMD card 1002:744c" and "target" not in card
    same = amd_smi(*[("0000:03:00.0", "AMD Radeon RX 7900 XTX", "gfx1100")] * 2)
    (card,) = agent_facts.amd_cards(machine(kernel, {"amd-smi": same})[0])
    assert (card["name"], card["target"]) == ("AMD Radeon RX 7900 XTX", "gfx1100")


def test_a_tool_that_prints_what_is_not_text_said_nothing(kernel):
    """Bytes that are not text are raised on as a program's output is read — by the facts' own
    way of running a command, which reads output as text: for one of AMD's tools that is an answer
    of nothing, and the kernel's own facts stand."""
    kernel.device("0000:03:00.0", **RX_7900_XTX)
    ran = []

    class NotText:
        """A program that printed bytes no text encoding of a Linux machine reads, and ended."""

        def __init__(self, command, **options):
            ran.append(command[0])
            self.stdout, self.returncode = io.BytesIO(b"\xff\xfe\xfa not text"), 0

        def wait(self, timeout=None):
            return 0

    def run(command):
        return agent_facts._run(command, system=lambda: "Linux", which=lambda name: "/opt/rocm/bin/" + name,
                                popen=NotText)

    probes = agent_facts.Probes(system=lambda: "Linux", machine=lambda: "x86_64", run=run, read=lambda path: None,
                                sysfs=str(kernel.root), dev=str(kernel.dev))
    (card,) = agent_facts.amd_cards(probes)
    assert (card["name"], card["memory_bytes"]) == ("AMD card 1002:744c", 24560 * MIB) and "target" not in card
    assert ran == ["amd-smi", "rocm-smi"]


def test_rocm_smi_names_a_card_amd_smi_did_not_by_its_product_never_by_its_row(kernel):
    """The tool `amd-smi` replaces is asked only for a name still missing, and gives it by the
    card's PCI device id and revision (its `Card Model` and `Device Rev` columns): its rows are
    numbered its own way, so a row's place says nothing this can hold to."""
    kernel.device("0000:03:00.0", **RX_7900_XTX)
    kernel.device("0000:c1:00.0", **MI300X)
    listed = rocm_smi(("AMD Instinct MI300X", "0x74a1", "0x00"), ("AMD Radeon RX 7900 XTX", "0x744c", "0xc8"))  # the other order
    probes, asked = machine(kernel, {"rocm-smi": listed})
    cards = agent_facts.amd_cards(probes)
    assert [card["name"] for card in cards] == ["AMD Radeon RX 7900 XTX", "AMD Instinct MI300X"]
    assert all("target" not in card for card in cards), "the name only"
    assert asked == ["amd-smi static --asic --bus --json", "rocm-smi --showproductname --csv"]

    # A name amd-smi gave is kept; rocm-smi fills only the one it did not.
    both, _ = machine(kernel, {"amd-smi": amd_smi(("0000:c1:00.0", "AMD Instinct MI300X (amd-smi)", "gfx942")),
                              "rocm-smi": listed})
    assert [card["name"] for card in agent_facts.amd_cards(both)] == ["AMD Radeon RX 7900 XTX", "AMD Instinct MI300X (amd-smi)"]


def test_rocm_smi_does_not_name_a_card_of_the_same_device_id_and_another_revision(kernel):
    """AMD sells cards of different names under one PCI device id, told apart by the revision —
    `744c` is an RX 7900 XTX at revision `c8` and an RX 7900 XT at `cc`. A name is given only to
    the cards of both, so one row never names the other product."""
    kernel.device("0000:03:00.0", **RX_7900_XTX)
    kernel.device("0000:04:00.0", **{**RX_7900_XTX, "revision": "0xcc", "total": 20464 * MIB})
    # rocm-smi names one of the two and prints no name for the other.
    one = rocm_smi(("N/A", "0x744c", "0xcc"), ("AMD Radeon RX 7900 XTX", "0x744c", "0xc8"))
    assert [card["name"] for card in agent_facts.amd_cards(machine(kernel, {"rocm-smi": one})[0])] == [
        "AMD Radeon RX 7900 XTX", "AMD card 1002:744c"]
    # amd-smi named the second card; rocm-smi's row for it is not the first card's name.
    probes, _ = machine(kernel, {"amd-smi": amd_smi(("0000:04:00.0", "AMD Radeon RX 7900 XT", "gfx1100")),
                                "rocm-smi": rocm_smi(("AMD Radeon RX 7900 XT", "0x744c", "0xcc"))})
    assert [card["name"] for card in agent_facts.amd_cards(probes)] == ["AMD card 1002:744c", "AMD Radeon RX 7900 XT"]
    # Two cards of one product carry its one name.
    kernel.device("0000:05:00.0", **RX_7900_XTX)
    twins = rocm_smi(("AMD Radeon RX 7900 XTX", "0x744c", "0xc8"), ("AMD Radeon RX 7900 XT", "0x744c", "0xcc"),
                     ("AMD Radeon RX 7900 XTX", "0x744c", "0xc8"))
    assert [card["name"] for card in agent_facts.amd_cards(machine(kernel, {"rocm-smi": twins})[0])] == [
        "AMD Radeon RX 7900 XTX", "AMD Radeon RX 7900 XT", "AMD Radeon RX 7900 XTX"]
    # A card whose revision the kernel does not say is named by no row.
    (kernel.root / "devices" / "pci0000:00" / "0000:03:00.0" / "revision").unlink()
    assert agent_facts.amd_cards(machine(kernel, {"rocm-smi": twins})[0])[0]["name"] == "AMD card 1002:744c"


@pytest.mark.parametrize("said", [
    "",
    "no such tool",
    "device,Card Series,Card Vendor\ncard0,AMD Radeon RX 7900 XTX,AMD\n",                          # no model column
    "device,Card Series,Card Model,Card Vendor,Card SKU\ncard0,AMD Radeon RX 7900 XTX,0x744c,AMD,N/A\n",  # no revision column
    rocm_smi_row(),                                                                                 # no header
    ROCM_SMI_HEADER + "card0,AMD Radeon RX 7900 XTX,0x744c\n",                                      # a short row
    ROCM_SMI_HEADER + rocm_smi_row(device="N/A"),
    ROCM_SMI_HEADER + rocm_smi_row(name="N/A"),
    ROCM_SMI_HEADER + rocm_smi_row(revision="N/A"),
    ROCM_SMI_HEADER + rocm_smi_row(device="0x7448"),                                                # another model's
    ROCM_SMI_HEADER + rocm_smi_row(revision="0xcc"),                                                # another revision's
    ROCM_SMI_HEADER + rocm_smi_row(device="-0x6b68"),                                               # an id it printed below zero
    ROCM_SMI_HEADER + rocm_smi_row(device="0x1744c"), ROCM_SMI_HEADER + rocm_smi_row(revision="0x1c8"),
    ROCM_SMI_HEADER + rocm_smi_row() + rocm_smi_row(name="Another", at=1),                          # two names for one product
])
def test_what_rocm_smi_does_not_say_is_not_said(kernel, said):
    kernel.device("0000:03:00.0", **RX_7900_XTX)
    (card,) = agent_facts.amd_cards(machine(kernel, {"rocm-smi": said})[0])
    assert card["name"] == "AMD card 1002:744c"


def test_rocm_smi_is_read_by_its_header_whatever_its_case_and_after_other_lines(kernel):
    kernel.device("0000:03:00.0", **RX_7900_XTX)
    said = ("\nWARNING: one line before\n" + ROCM_SMI_HEADER.lower()
            + "card0, AMD Radeon RX 7900 XTX ,0x744C,AMD,N/A,0x0e3b, 0xC8 ,1,43790,gfx1100\n")
    (card,) = agent_facts.amd_cards(machine(kernel, {"rocm-smi": said})[0])
    assert card["name"] == "AMD Radeon RX 7900 XTX"


# --- the tools are not started at every look ---


def test_what_the_tools_said_is_kept_and_the_kernels_files_are_read_every_time(kernel):
    home = kernel.device("0000:03:00.0", **RX_7900_XTX)
    now = [1000.0]
    outputs = {"amd-smi": amd_smi(("0000:03:00.0", "AMD Radeon RX 7900 XTX", "gfx1100"))}
    probes, asked = machine(kernel, outputs, clock=lambda: now[0])
    tools = lambda: [command.split()[0] for command in asked if not command.startswith("nvidia-smi")]  # noqa: E731

    assert agent_facts.amd_cards(probes)[0]["memory_used_bytes"] == 1215 * MIB
    (home / "mem_info_vram_used").write_text(f"{20000 * MIB}\n")
    del outputs["amd-smi"]  # the tool gone, or failing, from here on
    for later in (1.0, 3600.0, 30 * 24 * 3600.0, -10 * 24 * 3600.0):  # …and a clock set back
        now[0] += later
        (card,) = agent_facts.amd_cards(probes)
        assert (card["name"], card["target"]) == ("AMD Radeon RX 7900 XTX", "gfx1100")
    assert card["memory_used_bytes"] == 20000 * MIB, "the kernel's files are read at every look"
    assert tools() == ["amd-smi"], "asked once: a card's name and target do not change while the machine runs"

    # Another card in the machine: what was kept was said of other cards, and the tools are asked.
    outputs["amd-smi"] = amd_smi(("0000:03:00.0", "AMD Radeon RX 7900 XTX", "gfx1100"))
    kernel.device("0000:04:00.0", **RX_7900_XTX)
    assert [card["name"] for card in agent_facts.amd_cards(probes)] == ["AMD Radeon RX 7900 XTX", "AMD card 1002:744c"]
    assert tools() == ["amd-smi", "amd-smi", "rocm-smi"]


def test_tools_that_did_not_answer_whole_are_asked_again_sooner_and_then_less_often(kernel):
    """A tool installed since, a driver still coming up, one that failed: asked again a minute
    later rather than at every look — and, each time nothing more is learned, after twice as
    long, up to an hour. So a tool that hangs, or a card with no target to give, costs a look an
    hour and not one a minute for ever. What was learned of a card is kept through an asking that
    fails, and a card answered whole is not asked about again."""
    kernel.device("0000:03:00.0", **RX_7900_XTX)
    now, outputs = [50.0], {}
    probes, asked = machine(kernel, outputs, clock=lambda: now[0])
    times_asked = lambda tool="amd-smi": sum(command.startswith(tool) for command in asked)  # noqa: E731

    for _ in range(3):
        assert agent_facts.amd_cards(probes)[0]["name"] == "AMD card 1002:744c"
    assert asked == ["amd-smi static --asic --bus --json", "rocm-smi --showproductname --csv"]

    again, most = agent_facts.AMD_TOOLS_ASKED_AGAIN_S, agent_facts.AMD_TOOLS_ASKED_AGAIN_MOST_S
    assert (again, most) == (60.0, 3600.0)
    for at, wait in enumerate((60, 120, 240, 480, 960, 1920, 3600, 3600), start=1):
        now[0] += wait - 1
        agent_facts.amd_cards(probes)
        assert times_asked() == at, f"not yet, {wait - 1:g} s after the last time"
        now[0] += 1
        agent_facts.amd_cards(probes)
        assert times_asked() == at + 1, f"asked again after {wait:g} s"

    # The older tool answers now: the name is learned, and the wait starts from a minute again.
    outputs["rocm-smi"] = rocm_smi(("AMD Radeon RX 7900 XTX", "0x744c", "0xc8"))
    now[0] += most
    (card,) = agent_facts.amd_cards(probes)
    assert card["name"] == "AMD Radeon RX 7900 XTX" and "target" not in card
    asked_before, older_before = times_asked(), times_asked("rocm-smi")
    # The name is not lost to a later asking that fails — and the tool that gave it is not asked
    # for it again: only the one that may yet say the target.
    del outputs["rocm-smi"]
    now[0] += again
    assert agent_facts.amd_cards(probes)[0]["name"] == "AMD Radeon RX 7900 XTX"
    assert (times_asked(), times_asked("rocm-smi")) == (asked_before + 1, older_before)
    now[0] += again  # nothing more was learned: twice as long, now
    agent_facts.amd_cards(probes)
    assert times_asked() == asked_before + 1
    now[0] += again
    agent_facts.amd_cards(probes)
    assert times_asked() == asked_before + 2
    # A clock that went backwards asks again rather than wait for a time that will not come.
    now[0] = 0.0
    agent_facts.amd_cards(probes)
    assert times_asked() == asked_before + 3

    # AMD's own tool answers at last: its name for the card over the older tool's, and the target
    # — and, the answer whole, nothing is asked again.
    outputs["amd-smi"] = amd_smi(("0000:03:00.0", "Radeon RX 7900 XTX", "gfx1100"))
    now[0] += most
    (card,) = agent_facts.amd_cards(probes)
    assert (card["name"], card["target"]) == ("Radeon RX 7900 XTX", "gfx1100")
    del outputs["amd-smi"]
    now[0] += 10 * most
    (card,) = agent_facts.amd_cards(probes)
    assert (card["name"], card["target"]) == ("Radeon RX 7900 XTX", "gfx1100")
    assert times_asked() == asked_before + 4 and times_asked("rocm-smi") == older_before


# --- an owner's choice of AMD cards reaches an engine ---


def test_the_owners_rocr_visible_devices_reaches_an_engine():
    """`ROCR_VISIBLE_DEVICES` is the ROCm runtime's own list of the cards a program may use — the
    one Ollama's documentation names for AMD cards — beside HIP's and the rest."""
    environ = {"PATH": "/usr/bin", "ROCR_VISIBLE_DEVICES": "0,GPU-0123", "HIP_VISIBLE_DEVICES": "0",
               "GPU_DEVICE_ORDINAL": "0", "HSA_OVERRIDE_GFX_VERSION": "11.0.0", "ROCM_PATH": "/opt/rocm",
               "ROCRASTINATE": "not the runtime's", "ROC_OTHER": "nor this", "SOME_SERVICE_TOKEN": "x"}
    given = program_environment({}, environ=environ, os_name="linux")
    assert given == {name: value for name, value in environ.items()
                     if name not in ("ROCRASTINATE", "ROC_OTHER", "SOME_SERVICE_TOKEN")}
    assert program_environment({}, environ={"rocr_visible_devices": "1"}, os_name="windows") == {"rocr_visible_devices": "1"}


# --- cards read before, and a look that cannot read them (D289 (7), for AMD's too) ---


def no_tools(name, **_):
    return None


def test_that_the_agent_has_read_amd_cards_here_is_remembered_apart_from_nvidias(tmp_path):
    state_file = tmp_path / "agent.state.json"
    first = work_on(Engine(), state_path=state_file)
    assert first.amd_cards_read is False
    first.note_amd_cards_read()
    assert json.loads(state_file.read_text()) == {"pinned_by_agent": [], "fetched_by_agent": [],
                                                  "cards_read": False, "amd_cards_read": True}
    again = work_on(Engine(), state_path=state_file)
    assert again.amd_cards_read is True and again.cards_read is False
    # A state file written before this was kept says nothing of AMD's cards: not read.
    state_file.write_text(json.dumps({"pinned_by_agent": [], "fetched_by_agent": [], "cards_read": True}))
    older = work_on(Engine(), state_path=state_file)
    assert older.cards_read is True and older.amd_cards_read is False
    state_file.write_text(json.dumps({"amd_cards_read": "yes"}))
    assert work_on(Engine(), state_path=state_file).amd_cards_read is False


class Remembered:
    """What an agent's model work remembers of the cards it has read here."""

    def __init__(self, nvidia=False, amd=False):
        self.cards_read, self.amd_cards_read = nvidia, amd

    def note_cards_read(self):
        self.cards_read = True

    def note_amd_cards_read(self):
        self.amd_cards_read = True


def test_an_amd_card_or_its_driver_here_with_no_card_read_is_unread_only_where_its_cards_were_read_before(kernel):
    kernel.module()
    kernel.device("0000:03:00.0", **RX_7900_XTX)
    probes, _ = machine(kernel)
    work = Remembered()
    unread = lambda which=no_tools: agent_app._unread_by_kind(  # noqa: E731
        probes, agent_facts.gather(probes, "/models"), [work], which)

    assert unread() == {"cuda": False, "rocm": False} and work.amd_cards_read, "read, and remembered as read"
    assert work.cards_read is False, "no NVIDIA card was"

    kernel.unbind("0000:03:00.0")        # the driver let go of the card: the module is still loaded
    assert unread() == {"cuda": False, "rocm": True}
    # The module gone too — the driver being loaded again, or one that would not load after an
    # update — with none of AMD's tools installed: the card is still on the bus, so not "none".
    kernel.unload_module()
    assert unread() == {"cuda": False, "rocm": True}

    # The card taken out, and no driver left: none it is.
    kernel.take_out("0000:03:00.0")
    assert unread() == {"cuda": False, "rocm": False}
    # What else of AMD's is on the bus is no card: a card's sound device, its own bridge. Nor is
    # another maker's card — nor a card of AMD's another driver has: one passed through to a
    # virtual machine, one only the older `radeon` drives. Those are not this driver's to read.
    kernel.device("0000:03:00.1", device="0xab30", kind="0x040300", driver="snd_hda_intel")
    kernel.device("0000:03:00.2", device="0xab30", kind="0x040300", driver=None)
    kernel.device("0000:01:00.0", device="0x1478", kind="0x060400", driver="pcieport")
    kernel.device("0000:05:00.0", vendor="0x10de", device="0x2684", driver=None)
    kernel.device("0000:06:00.0", device="0x744c", kind=None, driver=None)   # of AMD's, and no class said
    kernel.device("0000:07:00.0", device="0x744c", driver="vfio-pci")
    kernel.device("0000:08:00.0", device="0x6810", driver="radeon")
    assert unread() == {"cuda": False, "rocm": False}
    # …unless one of AMD's own tools is still installed: its driver is, then, and did not load.
    assert unread(lambda name: "/opt/rocm/bin/amd-smi" if name == "amd-smi" else None) == {"cuda": False, "rocm": True}
    assert unread(lambda name: "/opt/rocm/bin/rocm-smi" if name == "rocm-smi" else None) == {"cuda": False, "rocm": True}
    # The module loaded and holding nothing — a card that fell off the bus — is a fault too.
    kernel.module()
    assert unread() == {"cuda": False, "rocm": True}
    kernel.unload_module()
    # A data-center card says it is a processing accelerator, not a display: on the bus as any.
    kernel.device("0000:c1:00.0", driver=None, **MI300X)
    assert unread() == {"cuda": False, "rocm": True}

    # A machine where no AMD card was ever read: a card no driver holds, the module loaded, or a
    # tool installed, is no fault — that machine is given the builds without a card. Nor is it
    # said as a driver that is not here: null, which the pool never takes for the driver removed.
    # The same of NVIDIA's, whose tool is here too and whose cards were never read.
    kernel.module()
    never = Remembered()
    flagged = agent_app._unread_by_kind(probes, agent_facts.gather(probes, "/models"), [never], lambda name: "/usr/bin/" + name)
    assert flagged == {"cuda": None, "rocm": None} and not any(flagged.values())
    # And with no model work to remember by, nothing is flagged, as before.
    assert agent_app._unread_by_kind(probes, agent_facts.gather(probes, "/models"), [], no_tools) == {
        "cuda": False, "rocm": None}
    # No driver, no card and no tool of either make: false, in so many words.
    kernel.unload_module()
    kernel.take_out("0000:c1:00.0")
    assert agent_app._unread_by_kind(probes, agent_facts.gather(probes, "/models"), [never], no_tools) == {
        "cuda": False, "rocm": False}


def test_away_from_linux_no_kind_is_told_from_none(kernel):
    probes, _ = machine(kernel, {"nvidia-smi": CARDS}, system="Windows")
    work = Remembered()
    assert agent_app._unread_by_kind(probes, agent_facts.gather(probes, "C:\\models"), [work], no_tools) == {}
    assert work.cards_read is True, "still remembered as read"


# --- the pool: a platform found is kept through a fault, and given up when the driver is gone ---


def said(found, unread=None, by_kind=None, system="Linux"):
    facts = {"agent": {}, "os": system, "capabilities": found}
    if unread is not None:
        facts["cards_unread"] = unread
    if by_kind is not None:
        facts["cards_unread_by_kind"] = by_kind
    return AgentView(True, facts=facts)


def test_none_after_an_amd_card_is_taken_at_its_word_only_from_an_agent_that_tells_amds_driver_from_none():
    rocm, both = frozenset({"rocm"}), frozenset({"cuda", "rocm"})
    here = {"cuda": False, "rocm": False}

    # An agent that reads the kernel's files and says which drivers are not here: the driver was removed.
    assert platform_of(said([], False, here), rocm) == frozenset()
    assert platform_of(said([], False, here), both) == frozenset(), "both drivers gone"
    assert effective_capabilities(["fp8"], said([], False, here), rocm) == {"fp8"}
    # A fault — the driver there, its cards unread — is not a change.
    assert platform_of(said([], True, {"cuda": False, "rocm": True}), rocm) == rocm
    assert platform_of(said([], True, {"cuda": True, "rocm": False}), both) == both

    # An agent that says `cards_unread` alone found its AMD card through `rocm-smi`, which may
    # have failed: its "none" is not taken of `rocm`, as before. Of `cuda` it is — after both
    # makes too, where each is judged on its own: NVIDIA's driver is gone, AMD's is not known to be.
    assert platform_of(said([], False), rocm) == rocm
    assert platform_of(said([], False), both) == rocm
    assert platform_of(said([], False), frozenset({"cuda"})) == frozenset()
    # A kind the agent does not speak of is not told from none; nor is any, away from Linux.
    assert platform_of(said([], False, {"cuda": False}), rocm) == rocm
    assert platform_of(said([], False, {}), frozenset({"cuda"})) == frozenset({"cuda"})
    assert platform_of(said([], False, here, system="Windows"), rocm) == rocm
    assert platform_of(said([], False, "both"), rocm) == rocm, "not a map: NVIDIA's alone, as an older agent's"
    # Nor is a kind given as null — its driver there, and no card of it ever read by this agent:
    # one just upgraded, say, whose own look reads less than the agent before it did.
    assert platform_of(said([], False, {"cuda": False, "rocm": None}), rocm) == rocm
    assert platform_of(said([], False, {"cuda": False, "rocm": None}), both) == rocm, "NVIDIA's is gone, AMD's kept"
    assert platform_of(said([], False, {"cuda": None, "rocm": False}), frozenset({"cuda"})) == frozenset({"cuda"})
    assert platform_of(said([], False, {"cuda": None, "rocm": False}), rocm) == frozenset(), "AMD's is gone all the same"

    # Another platform named, where the one found is said gone, takes its place; and an answer
    # that could not tell changes nothing.
    assert platform_of(said(["rocm"], False, here), frozenset({"cuda"})) == rocm
    assert platform_of(said(None, True, {"cuda": True, "rocm": False}), both) == both


def test_a_platform_found_is_judged_on_its_own_whatever_else_the_answer_names():
    """The rule is one for every answer (D302 (6)(d)): a platform found before and not named now
    is given up only where the answer is from Linux, says `cards_unread: false`, and gives that
    platform's driver as not there. What else the answer names decides nothing about it."""
    cuda, rocm, both = frozenset({"cuda"}), frozenset({"rocm"}), frozenset({"cuda", "rocm"})

    # An NVIDIA card beside a processor's AMD graphics, on an agent that never noted the NVIDIA
    # card — one whose state file was lost, or upgraded from an agent that kept no such note —
    # while `nvidia-smi` fails: it says `null` of NVIDIA's, flags nothing, and names `rocm`.
    never_noted = said(["rocm"], False, {"cuda": None, "rocm": False})
    assert platform_of(never_noted, both) == both, "null beside another platform named is still not the driver gone"
    assert effective_capabilities([], never_noted, both) == both
    assert platform_of(never_noted, cuda) == both, "and what it names is added to what was found"
    # The mirror: AMD's never noted, NVIDIA's read.
    assert platform_of(said(["cuda"], False, {"cuda": False, "rocm": None}), both) == both

    # An agent from before the map, whose `rocm-smi` fails while `nvidia-smi` answers: it names
    # `cuda`, and says no cards are unread — it speaks of NVIDIA's alone. `rocm` is not gone.
    before_the_map = said(["cuda"], False)
    assert platform_of(before_the_map, both) == both
    assert effective_capabilities([], before_the_map, both) == both
    # The same agent does tell NVIDIA's driver from none: `cuda` not named is `cuda` gone.
    assert platform_of(said(["rocm"], False), both) == rocm
    assert platform_of(said(["rocm"], False), cuda) == rocm

    # A platform said gone is given up beside one named, by an agent that says so of each.
    assert platform_of(said(["rocm"], False, {"cuda": False, "rocm": False}), both) == rocm
    assert platform_of(said(["cuda"], False, {"cuda": False, "rocm": False}), both) == cuda
    assert platform_of(said(["cuda", "rocm"], False, {"cuda": False, "rocm": False}), cuda) == both

    # No answer but that one gives a platform up: a fault said, an agent that says nothing of
    # unread cards (one before gpm-agent 0.50.0), a machine that is not Linux.
    assert platform_of(said(["rocm"], True), both) == both
    assert effective_capabilities([], said(["rocm"], True), both) == both
    assert platform_of(said(["rocm"], True), cuda) == both
    assert platform_of(said(["rocm"]), both) == both
    assert platform_of(said(["rocm"]), cuda) == both
    assert platform_of(said(["rocm"], False, {"cuda": False, "rocm": False}, system="Windows"), cuda) == both
    assert platform_of(said(["cuda"], True), cuda) == cuda
    assert platform_of(said(["rocm"], True)) == rocm, "nothing found before: what it names"
    assert platform_of(said(["rocm"], False, {"cuda": None, "rocm": False})) == rocm
    assert platform_of(AgentView(False, "silent"), both) is None, "a silent agent is as before"


def test_the_pool_says_whose_cards_an_agent_cannot_read():
    assert unread_cards_of(said([], True)) == "NVIDIA", "an agent that says no kind read NVIDIA's alone"
    assert unread_cards_of(said([], True, {"cuda": True, "rocm": False})) == "NVIDIA"
    assert unread_cards_of(said([], True, {"cuda": False, "rocm": True})) == "AMD"
    assert unread_cards_of(said([], True, {"cuda": True, "rocm": True})) == "NVIDIA and AMD"
    assert unread_cards_of(said([], True, {"cuda": True, "rocm": None})) == "NVIDIA", "null is not unread"
    assert unread_cards_of(None) == "NVIDIA"


class AmdPool(CardPool):
    """`CardPool` on a machine whose kernel files are the test's, with a build for each platform."""

    def __init__(self, tmp_path, monkeypatch, kernel, *, outputs=None, files=None):
        monkeypatch.setattr("gpm_agent.facts.SYSFS", str(kernel.root))
        monkeypatch.setattr("gpm_agent.facts.DEV", str(kernel.dev))
        monkeypatch.setattr("gpm_agent.app.shutil.which", no_tools)
        super().__init__(tmp_path, monkeypatch, outputs=outputs or {}, files=files or {})
        before = 'chat: {variants: [{tag: "chat-cuda:8b", requires: [cuda]}, {tag: "chat:8b"}]}'
        text = self.path.read_text()
        assert before in text
        self.path.write_text(text.replace(before, (
            'chat: {variants: [{tag: "chat-cuda:8b", requires: [cuda]}, {tag: "chat-rocm:8b", requires: [rocm]}, '
            '{tag: "chat:8b"}]}')))
        self.supervisor = self.fresh_supervisor()

    def passes(self, count=2):
        for _ in range(count):
            self.a_pass()
        return self.supervisor.hosts["box"]


def test_an_amd_machine_whose_card_cannot_be_read_keeps_its_set_and_one_whose_card_is_gone_gives_it_up(
        tmp_path, monkeypatch, kernel):
    """A machine with no tool of AMD's — the kernel's files are all that say its card is there."""
    kernel.module()
    kernel.device("0000:03:00.0", **RX_7900_XTX)
    pool = AmdPool(tmp_path, monkeypatch, kernel)
    try:
        host = pool.passes()
        assert host.agent.facts["capabilities"] == ["rocm"] and host.capabilities == {"rocm"}
        assert host.required_tags == {"chat-rocm:8b"} and pool.engine.available == {"chat-rocm:8b"}
        pulls = pool.pulls()

        # A fault: the driver's module is not loaded — being loaded again, or one that would not
        # load — and the card is on the bus with no driver.
        kernel.unbind("0000:03:00.0")
        kernel.unload_module()
        host = pool.passes(3)
        facts = host.agent.facts
        assert facts["capabilities"] == [] and facts["cards_unread"] is True
        assert facts["cards_unread_by_kind"] == {"cuda": False, "rocm": True}
        assert host.required_tags == {"chat-rocm:8b"}, "a platform found is not lost to an answer of none"
        assert pool.engine.available == {"chat-rocm:8b"} and pool.pulls() == pulls, "nothing deleted or fetched"

        # A supervisor started during the fault knows no platform, and none it can trust.
        pool.supervisor = pool.fresh_supervisor()
        restarted = pool.passes()
        assert restarted.agent.models is None and restarted.held_for_cards
        held = [e for e in pool.supervisor.events.recent(20) if e["kind"] == "set_held_for_cards"]
        assert len(held) == 1 and "cannot read the AMD cards" in held[0]["summary"], held
        assert "`amd-smi` and `rocm-smi`" in held[0]["summary"]
        assert pool.engine.available == {"chat-rocm:8b"} and pool.pulls() == pulls

        # The driver back, holding the card.
        kernel.take_out("0000:03:00.0")
        kernel.module()
        kernel.device("0000:03:00.0", **RX_7900_XTX)
        restarted = pool.passes()
        assert restarted.required_tags == {"chat-rocm:8b"} and not restarted.held_for_cards

        # The card taken out, and its driver with it: said in so many words, and taken at its word.
        kernel.take_out("0000:03:00.0")
        kernel.unload_module()
        gone = pool.passes()
        assert gone.agent.facts["cards_unread"] is False
        assert gone.agent.facts["cards_unread_by_kind"] == {"cuda": False, "rocm": False}
        assert gone.capabilities == frozenset() and gone.required_tags == {"chat:8b"}
    finally:
        pool.close()


def test_an_nvidia_fault_beside_amd_graphics_is_not_taken_for_a_machine_of_amd_alone(tmp_path, monkeypatch, kernel):
    """A machine with an NVIDIA card and a processor's AMD graphics, whose `nvidia-smi` fails: the
    AMD graphics is still read. Named as all the machine has, it would be a change of platform —
    the set would fall to the build for AMD and the agent delete the one for the NVIDIA card. So
    the agent names no platform while a driver's cards are unread."""
    kernel.module()
    kernel.device("0000:c5:00.0", **PROCESSOR_GRAPHICS)
    outputs, files = {"nvidia-smi": CARDS}, {DRIVER_FILE: "NVRM version: 580.0"}
    pool = AmdPool(tmp_path, monkeypatch, kernel, outputs=outputs, files=files)
    monkeypatch.setattr("gpm_agent.app.shutil.which", lambda name, **_: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)
    try:
        host = pool.passes()
        assert host.agent.facts["capabilities"] == ["cuda", "rocm"]
        assert host.required_tags == {"chat-cuda:8b"} and pool.engine.available == {"chat-cuda:8b"}
        pulls = pool.pulls()

        del outputs["nvidia-smi"]  # the driver fault: nvidia-smi answers nothing
        host = pool.passes(3)
        facts = host.agent.facts
        assert [card["kind"] for card in facts["accelerators"]] == ["rocm"], "what was read is still listed"
        assert facts["capabilities"] is None and facts["cards_unread"] is True
        assert facts["cards_unread_by_kind"] == {"cuda": True, "rocm": False}
        assert host.capabilities == {"cuda", "rocm"} and host.required_tags == {"chat-cuda:8b"}
        assert pool.engine.available == {"chat-cuda:8b"} and pool.pulls() == pulls, "nothing deleted or fetched"

        # A supervisor started during the fault: no set, rather than the one for AMD alone.
        pool.supervisor = pool.fresh_supervisor()
        restarted = pool.passes()
        assert restarted.agent.models is None and restarted.held_for_cards
        held = [e for e in pool.supervisor.events.recent(20) if e["kind"] == "set_held_for_cards"]
        assert len(held) == 1 and "cannot read the NVIDIA cards" in held[0]["summary"], held
        assert "amd-smi" not in held[0]["summary"]
        assert pool.engine.available == {"chat-cuda:8b"} and pool.pulls() == pulls

        outputs["nvidia-smi"] = CARDS  # the driver back
        restarted = pool.passes()
        assert restarted.capabilities == {"cuda", "rocm"} and restarted.required_tags == {"chat-cuda:8b"}
        assert not restarted.held_for_cards
    finally:
        pool.close()


def test_an_older_agent_naming_the_make_it_could_still_read_does_not_lose_the_other(tmp_path, monkeypatch, kernel):
    """The same machine and the same fault, its agent one from before this: it names `rocm`
    alone and says only that cards are unread. The pool keeps both platforms, and the set."""
    from gpm_server.supervisor import agents as supervisor_agents

    kernel.module()
    kernel.device("0000:c5:00.0", **PROCESSOR_GRAPHICS)
    outputs, files = {"nvidia-smi": CARDS}, {DRIVER_FILE: "NVRM version: 580.0"}
    pool = AmdPool(tmp_path, monkeypatch, kernel, outputs=outputs, files=files)
    monkeypatch.setattr("gpm_agent.app.shutil.which", lambda name, **_: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)
    ask = supervisor_agents.ask

    async def as_an_older_agent(*args, **kwargs):
        view = await ask(*args, **kwargs)
        if view.facts is not None:
            view.facts.pop("cards_unread_by_kind", None)
            view.facts["capabilities"] = sorted({card["kind"] for card in view.facts.get("accelerators") or []})
        return view

    monkeypatch.setattr(supervisor_agents, "ask", as_an_older_agent)
    try:
        host = pool.passes()
        assert host.capabilities == {"cuda", "rocm"} and host.required_tags == {"chat-cuda:8b"}
        pulls = pool.pulls()

        del outputs["nvidia-smi"]
        host = pool.passes(3)
        assert host.agent.facts["capabilities"] == ["rocm"] and host.agent.facts["cards_unread"] is True
        assert host.platform_found == {"cuda", "rocm"} and host.capabilities == {"cuda", "rocm"}
        assert host.required_tags == {"chat-cuda:8b"}
        assert pool.engine.available == {"chat-cuda:8b"} and pool.pulls() == pulls, "nothing deleted or fetched"
    finally:
        pool.close()


def test_an_nvidia_fault_on_an_agent_that_never_noted_the_card_keeps_its_builds_beside_amd_graphics(
        tmp_path, monkeypatch, kernel):
    """The same machine and the same fault, on an agent with no note of the NVIDIA card it read —
    its state file lost, or an agent that kept no such note just replaced. It flags nothing: of
    NVIDIA's it says `null`, and it names `rocm`, which it read. The pool found `cuda` before and
    keeps it beside `rocm`: null is not the driver gone, whatever else the answer names."""
    kernel.module()
    kernel.device("0000:c5:00.0", **PROCESSOR_GRAPHICS)
    outputs, files = {"nvidia-smi": CARDS}, {DRIVER_FILE: "NVRM version: 580.0"}
    pool = AmdPool(tmp_path, monkeypatch, kernel, outputs=outputs, files=files)
    monkeypatch.setattr("gpm_agent.app.shutil.which", lambda name, **_: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)
    try:
        host = pool.passes()
        assert host.capabilities == {"cuda", "rocm"} and host.required_tags == {"chat-cuda:8b"}
        pulls = pool.pulls()

        del outputs["nvidia-smi"]  # the driver fault
        pool.agent.state.work.cards_read = False  # and the agent's note of the card, lost
        host = pool.passes(3)
        facts = host.agent.facts
        assert facts["capabilities"] == ["rocm"] and facts["cards_unread"] is False
        assert facts["cards_unread_by_kind"] == {"cuda": None, "rocm": False}
        assert host.platform_found == {"cuda", "rocm"} and host.capabilities == {"cuda", "rocm"}
        assert host.required_tags == {"chat-cuda:8b"} and not host.held_for_cards
        assert pool.engine.available == {"chat-cuda:8b"} and pool.pulls() == pulls, "nothing deleted or fetched"

        # NVIDIA's driver removed: now said in so many words, and taken — the build for AMD's.
        del files[DRIVER_FILE]
        monkeypatch.setattr("gpm_agent.app.shutil.which", no_tools)
        gone = pool.passes()
        assert gone.agent.facts["capabilities"] == ["rocm"]
        assert gone.agent.facts["cards_unread_by_kind"] == {"cuda": False, "rocm": False}
        assert gone.platform_found == {"rocm"} and gone.capabilities == {"rocm"}
        assert gone.required_tags == {"chat-rocm:8b"}
    finally:
        pool.close()


def test_an_older_agent_whose_rocm_smi_fails_beside_an_nvidia_card_it_reads_does_not_lose_rocm(
        tmp_path, monkeypatch, kernel):
    """An agent from before this found its AMD card through `rocm-smi`, and says `cards_unread`
    of NVIDIA's alone. Where `rocm-smi` fails while `nvidia-smi` answers, it names `cuda` and
    flags nothing — it does not tell that failure from no AMD card. The pool keeps `rocm`."""
    from gpm_server.supervisor import agents as supervisor_agents

    kernel.module()
    kernel.device("0000:03:00.0", **RX_7900_XTX)
    outputs, files = {"nvidia-smi": CARDS}, {DRIVER_FILE: "NVRM version: 580.0"}
    pool = AmdPool(tmp_path, monkeypatch, kernel, outputs=outputs, files=files)
    monkeypatch.setattr("gpm_agent.app.shutil.which", lambda name, **_: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)
    ask, rocm_smi_fails = supervisor_agents.ask, [False]

    async def as_an_older_agent(*args, **kwargs):
        view = await ask(*args, **kwargs)
        if view.facts is not None:
            view.facts.pop("cards_unread_by_kind", None)
            cards = [card for card in view.facts.get("accelerators") or []
                     if not (rocm_smi_fails[0] and card["kind"] == "rocm")]
            view.facts["accelerators"] = cards
            view.facts["capabilities"] = sorted({card["kind"] for card in cards})
        return view

    monkeypatch.setattr(supervisor_agents, "ask", as_an_older_agent)
    try:
        host = pool.passes()
        assert host.platform_found == {"cuda", "rocm"} and host.capabilities == {"cuda", "rocm"}

        rocm_smi_fails[0] = True
        host = pool.passes(3)
        assert host.agent.facts["capabilities"] == ["cuda"] and host.agent.facts["cards_unread"] is False
        assert host.platform_found == {"cuda", "rocm"} and host.capabilities == {"cuda", "rocm"}

        # NVIDIA's driver that agent does tell from none: removed, `cuda` is given up, `rocm` kept.
        rocm_smi_fails[0] = False
        del outputs["nvidia-smi"], files[DRIVER_FILE]
        monkeypatch.setattr("gpm_agent.app.shutil.which", no_tools)
        host = pool.passes()
        assert host.agent.facts["capabilities"] == ["rocm"] and host.agent.facts["cards_unread"] is False
        assert host.platform_found == {"rocm"} and host.capabilities == {"rocm"}
        assert host.required_tags == {"chat-rocm:8b"}
    finally:
        pool.close()


def test_an_agent_upgraded_from_one_that_found_the_card_through_rocm_smi_does_not_lose_it(tmp_path, monkeypatch, kernel):
    """An AMD machine whose agent, before this, found its card through `rocm-smi`. Upgraded, the
    agent has never itself read an AMD card — and here it reads none: the kernel's driver holds
    the card, but the agent was not given `/dev/kfd`. It cannot tell that from a driver installed
    with no card, so of AMD's it says neither "unread" nor "not here" — and the pool, which found
    `rocm` before, keeps it: no build is dropped, and none deleted."""
    from gpm_server.supervisor import agents as supervisor_agents

    kernel.module()
    kernel.device("0000:03:00.0", **RX_7900_XTX)
    (kernel.dev / "kfd").unlink()
    pool = AmdPool(tmp_path, monkeypatch, kernel)
    ask, before = supervisor_agents.ask, [True]

    async def as_the_agent_before(*args, **kwargs):
        view = await ask(*args, **kwargs)
        if before[0] and view.facts is not None:
            view.facts.pop("cards_unread_by_kind", None)
            view.facts["accelerators"] = [{"kind": "rocm", "name": "AMD Radeon RX 7900 XTX",
                                           "memory_bytes": None, "unified": False}]
            view.facts["capabilities"] = ["rocm"]
        return view

    monkeypatch.setattr(supervisor_agents, "ask", as_the_agent_before)
    try:
        host = pool.passes()
        assert host.platform_found == {"rocm"} and host.required_tags == {"chat-rocm:8b"}
        assert pool.engine.available == {"chat-rocm:8b"}
        pulls = pool.pulls()

        before[0] = False  # upgraded: the agent's own answers from here on
        host = pool.passes(3)
        facts = host.agent.facts
        assert facts["accelerators"] == [] and facts["capabilities"] == [] and facts["cards_unread"] is False
        assert facts["cards_unread_by_kind"] == {"cuda": False, "rocm": None}
        assert host.capabilities == {"rocm"} and host.required_tags == {"chat-rocm:8b"}
        assert not host.held_for_cards
        assert pool.engine.available == {"chat-rocm:8b"} and pool.pulls() == pulls, "nothing deleted or fetched"

        # The card taken out and its driver with it: said in so many words, and taken at its word.
        kernel.take_out("0000:03:00.0")
        kernel.unload_module()
        gone = pool.passes()
        assert gone.agent.facts["cards_unread_by_kind"] == {"cuda": False, "rocm": False}
        assert gone.capabilities == frozenset() and gone.required_tags == {"chat:8b"}
    finally:
        pool.close()


def test_amd_graphics_left_unused_on_purpose_is_answered_by_the_operators_own_capabilities(tmp_path, monkeypatch, kernel):
    """A processor's AMD graphics read once beside an NVIDIA card, and its driver then unloaded on
    purpose. The graphics is still on the machine, so to its agent this is a driver that would
    not load: there is no driver to repair and no card to take out. A supervisor started since
    holds the set, and names the way out — the operator's own list, which then stands."""
    kernel.module()
    kernel.device("0000:c5:00.0", **PROCESSOR_GRAPHICS)
    outputs, files = {"nvidia-smi": CARDS}, {DRIVER_FILE: "NVRM version: 580.0"}
    pool = AmdPool(tmp_path, monkeypatch, kernel, outputs=outputs, files=files)
    monkeypatch.setattr("gpm_agent.app.shutil.which", lambda name, **_: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)
    try:
        host = pool.passes()
        assert host.capabilities == {"cuda", "rocm"} and host.required_tags == {"chat-cuda:8b"}
        pulls = pool.pulls()

        kernel.unbind("0000:c5:00.0")
        kernel.unload_module()
        host = pool.passes(3)
        assert host.agent.facts["capabilities"] is None
        assert host.agent.facts["cards_unread_by_kind"] == {"cuda": False, "rocm": True}
        assert host.required_tags == {"chat-cuda:8b"} and pool.pulls() == pulls

        pool.supervisor = pool.fresh_supervisor()
        assert pool.passes().held_for_cards
        held = [e["summary"] for e in pool.supervisor.events.recent(20) if e["kind"] == "set_held_for_cards"]
        assert len(held) == 1 and "cannot read the AMD cards" in held[0], held
        assert "type this host's capabilities in the configuration" in held[0]

        text = pool.path.read_text()
        assert "    kind: local\n" in text
        pool.path.write_text(text.replace("    kind: local\n", "    kind: local\n    capabilities: [cuda]\n"))
        pool.supervisor = pool.fresh_supervisor()
        typed = pool.passes()
        assert not typed.held_for_cards and typed.capabilities == {"cuda"}
        assert typed.required_tags == {"chat-cuda:8b"}
        assert pool.engine.available == {"chat-cuda:8b"} and pool.pulls() == pulls, "nothing deleted or fetched"
    finally:
        pool.close()


def test_the_facts_an_agent_answers_carry_an_amd_card_and_what_it_remembers(tmp_path, monkeypatch, kernel):
    """Through the agent's own `GET /agent/v1/facts`: the card, the platform, and the two flags —
    and an agent started again on the machine still knows it read the card."""
    kernel.module("6.12.12")
    kernel.device("0000:c1:00.0", **MI300X)
    monkeypatch.setattr("gpm_agent.app.shutil.which", no_tools)
    # Each engine keeps its own state file, named from the one beside the settings (D298).
    beside, state_file = tmp_path / "agent.state.json", tmp_path / "agent.state.ollama.json"
    probes, _ = machine(kernel, {"amd-smi": amd_smi(("0000:c1:00.0", "AMD Instinct MI300X", "gfx942"))})

    def agent():
        return agent_app.create_app(Settings(key_hash=fingerprint(AGENT_KEY)), probes=probes, state_path=beside,
                                    engine_transport=httpx.ASGITransport(app=FakeOllama().app))

    loop = BackgroundLoop()

    async def facts(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://agent") as http:
            return (await http.get("/agent/v1/facts", headers={"Authorization": f"Bearer {AGENT_KEY}"})).json()

    try:
        first = agent()
        answer = loop.run(facts(first))
        assert answer["accelerators"] == [{
            "kind": "rocm", "name": "AMD Instinct MI300X", "memory_bytes": 196288 * MIB, "unified": False,
            "pci_address": "0000:c1:00.0", "device_id": "0x74a1", "memory_used_bytes": 283 * MIB,
            "driver": "6.12.12", "target": "gfx942",
        }]
        assert answer["capabilities"] == ["rocm"]
        assert answer["cards_unread"] is False and answer["cards_unread_by_kind"] == {"cuda": False, "rocm": False}
        assert isinstance(first.state.work, ModelWork) and first.state.work.amd_cards_read is True
        assert json.loads(state_file.read_text())["amd_cards_read"] is True

        # Started again, with the driver holding no card: unread, by what the first one kept.
        kernel.unbind("0000:c1:00.0")
        answer = loop.run(facts(agent()))
        assert answer["accelerators"] == [] and answer["capabilities"] == []
        assert answer["cards_unread"] is True and answer["cards_unread_by_kind"] == {"cuda": False, "rocm": True}
    finally:
        loop.stop()


# --- the cards are the machine's, whatever engines the agent runs (D214, D298) ---


async def asked_of(app, path="/agent/v1/facts"):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://agent") as http:
        return (await http.get(path, headers={"Authorization": f"Bearer {AGENT_KEY}"})).json()


def agent_of_one(probes, beside):
    return agent_app.create_app(Settings(key_hash=fingerprint(AGENT_KEY)), probes=probes, state_path=beside,
                                engine_transport=httpx.ASGITransport(app=FakeOllama().app))


def agent_of_two(probes, tmp_path):
    """One agent of two engines, Ollama and vLLM, each over a fake, each with a state file of its own."""
    idle = {"/v1/models": {"data": []}, "/version": {"version": "0.0.0-fake"}}
    vllm = httpx.MockTransport(lambda request: httpx.Response(200, json=idle[request.url.path])
                               if request.url.path in idle else httpx.Response(404))
    settings = Settings(key_hash=fingerprint(AGENT_KEY), models_root=str(tmp_path / "models"),
                        engines={"ollama": {}, "vllm": {}})
    return agent_app.create_app(settings, probes=probes, state_path=tmp_path / "agent.state.json",
                                engine_transport={"ollama": httpx.ASGITransport(app=FakeOllama().app), "vllm": vllm})


async def test_the_one_state_file_of_an_agent_from_before_takes_the_amd_cards_it_read_into_its_engines(
        tmp_path, monkeypatch, kernel):
    """An agent from before kept one state file; this one keeps a file for each engine and carries
    the old one into its engine's (D298). What it says of AMD's cards goes with the rest — so a
    look that then cannot read them is a fault, not a machine with no card."""
    monkeypatch.setattr("gpm_agent.app.shutil.which", no_tools)
    kernel.module()  # AMD's driver loaded, and holding no card
    probes, _ = machine(kernel)
    old, own = tmp_path / "agent.state.json", tmp_path / "agent.state.ollama.json"
    old.write_text(json.dumps({"pinned_by_agent": [], "fetched_by_agent": [], "cards_read": False,
                               "amd_cards_read": True}))

    app = agent_of_one(probes, old)
    assert not old.exists()
    carried = json.loads(own.read_text())
    assert carried["amd_cards_read"] is True and carried["cards_read"] is False
    assert "models_path" in carried, "where its models are kept is written into it after, and nothing lost by that"
    assert app.state.work.amd_cards_read is True and app.state.work.cards_read is False
    answer = await asked_of(app)
    assert answer["cards_unread"] is True and answer["cards_unread_by_kind"] == {"cuda": False, "rocm": True}

    # An agent from before, run again since, wrote the old file anew and says nothing of AMD's
    # cards: the two are merged, and what the engine's file remembers of them is kept.
    old.write_text(json.dumps({"pinned_by_agent": [], "fetched_by_agent": [], "cards_read": True}))
    app = agent_of_one(probes, old)
    assert not old.exists()
    assert app.state.work.amd_cards_read is True and app.state.work.cards_read is True
    assert json.loads(own.read_text())["amd_cards_read"] is True


def test_two_state_files_of_one_engine_merged_keep_each_makes_cards_where_either_read_them():
    def merged(held, old):
        return json.loads(engine_state.merged(json.dumps(held).encode(), json.dumps(old).encode()))

    both = merged({"cards_read": False, "amd_cards_read": True}, {"cards_read": True})
    assert both["cards_read"] is True and both["amd_cards_read"] is True
    assert merged({"cards_read": True}, {"amd_cards_read": True})["amd_cards_read"] is True, "the old file's too"
    neither = merged({"cards_read": True}, {"pinned_by_agent": ["m1"]})
    assert neither["cards_read"] is True and neither["amd_cards_read"] is False, "one make's is not the other's"
    # Only `true` says read, as the agent reads the file; a file that is not JSON holds nothing.
    assert merged({"amd_cards_read": "yes"}, {"amd_cards_read": 1})["amd_cards_read"] is False
    assert json.loads(engine_state.merged(b"not json", b'{"amd_cards_read": true}'))["amd_cards_read"] is True


async def test_an_agent_of_several_engines_says_the_cards_once_and_remembers_them_in_every_engines_file(
        tmp_path, monkeypatch, kernel):
    """The cards are the machine's: the flags stand in the machine's part of the facts, beside the
    accelerators, whatever engines the agent runs; a card read is remembered in every engine's
    state file, and is read before where any engine's file says so."""
    monkeypatch.setattr("gpm_agent.app.shutil.which",
                        lambda name, **_: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)
    kernel.module()
    kernel.device("0000:c5:00.0", **PROCESSOR_GRAPHICS)
    outputs = {"nvidia-smi": CARDS}
    probes, _ = machine(kernel, outputs)
    files = {name: tmp_path / f"agent.state.{name}.json" for name in ("ollama", "vllm")}

    app = agent_of_two(probes, tmp_path)
    answer = await asked_of(app, "/agent/v2/facts")
    assert answer["agent"]["protocol"] == "2" and set(answer["engines"]) == {"ollama", "vllm"}
    assert answer["capabilities"] == ["cuda", "rocm"]
    assert answer["cards_unread"] is False and answer["cards_unread_by_kind"] == {"cuda": False, "rocm": False}
    for engine in answer["engines"].values():
        assert not {"accelerators", "capabilities", "cards_unread", "cards_unread_by_kind"} & set(engine)
    for path in files.values():
        kept = json.loads(path.read_text())
        assert kept["cards_read"] is True and kept["amd_cards_read"] is True

    # NVIDIA's cards unread beside AMD's read: the machine could not tell — said once, for both
    # engines, on either path — and the card it did read is still listed.
    del outputs["nvidia-smi"]
    for path in ("/agent/v2/facts", "/agent/v1/facts"):
        answer = await asked_of(app, path)
        assert answer["capabilities"] is None and [card["kind"] for card in answer["accelerators"]] == ["rocm"]
        assert answer["cards_unread"] is True and answer["cards_unread_by_kind"] == {"cuda": True, "rocm": False}

    # An engine added to the agent since, its file saying nothing yet: the machine's AMD card is
    # remembered by the other engine's file, and a look that cannot read it is a fault.
    outputs["nvidia-smi"] = CARDS
    files["vllm"].unlink()
    kernel.unbind("0000:c5:00.0")
    app = agent_of_two(probes, tmp_path)
    assert app.state.engines["ollama"].work.amd_cards_read is True
    assert app.state.engines["vllm"].work.amd_cards_read is False
    answer = await asked_of(app, "/agent/v2/facts")
    assert answer["cards_unread_by_kind"] == {"cuda": False, "rocm": True} and answer["capabilities"] is None
    assert [card["kind"] for card in answer["accelerators"]] == ["cuda"]
    added = json.loads(files["vllm"].read_text())
    assert added["cards_read"] is True, "what this look read"
    assert added["amd_cards_read"] is True, "and what the other engine's file remembers, though this look read none"

    # So the engine that read the AMD card can be taken out during the same fault — its file no
    # longer read — and the machine still remembers the card by the engine added since.
    files["ollama"].unlink()
    app = agent_of_two(probes, tmp_path)
    assert app.state.engines["ollama"].work.amd_cards_read is False
    assert app.state.engines["vllm"].work.amd_cards_read is True
    answer = await asked_of(app, "/agent/v2/facts")
    assert answer["cards_unread_by_kind"] == {"cuda": False, "rocm": True} and answer["capabilities"] is None
    assert json.loads(files["ollama"].read_text())["amd_cards_read"] is True

    # No engine's file remembers an AMD card: its driver here with no card read is no fault — and
    # not said as a driver that is not here either. What the machine did read stands as read.
    for path in files.values():
        path.unlink()
    answer = await asked_of(agent_of_two(probes, tmp_path), "/agent/v2/facts")
    assert answer["cards_unread_by_kind"] == {"cuda": False, "rocm": None} and answer["cards_unread"] is False
    assert answer["capabilities"] == ["cuda"]
