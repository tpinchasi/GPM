"""AMD's cards as ROCm's runtime numbers them — what pins a program to one card (D329).

ROCm's runtime takes `ROCR_VISIBLE_DEVICES` as a list of its devices, each by its place in the
runtime's own numbering or by its UUID (AMD's guide to isolating cards), and Ollama on Linux pins
its ROCm runner by that variable alone. The agent's facts list AMD's cards by PCI address (D302),
an order that is not the runtime's; so the runtime's numbering is read here from the kernel files
the runtime reads it from, by the rules of its own source (ROCm's `libhsakmt`, `topology.c` and
`topology_dinfo.c`; its runtime's `amd_topology.cpp` and `amd_filter_device.cpp`):

- The kernel's compute driver lists its nodes — each processor, each card, and each partition of a
  partitioned card — under `/sys/class/kfd/kfd/topology/nodes/<n>`, taken in the order of `n`.
- A node whose `gpu_id` is 0 is a processor's. A card's node is left out before anything is
  numbered where its render node, `/dev/dri/renderD<drm_render_minor>`, is not there — a container
  holds only the render nodes of the cards it was given — or where opening it is refused with
  `EPERM`, as a container's device rules refuse a card it was not given — opened for reading and
  writing, as the runtime opens it; any other failure to open it fails the runtime's whole list,
  and here makes the numbering unknown.
- A processor's node with compute units of its own — a processor's graphics the firmware lists
  with no driver bound — is one the runtime's rules are not read here as certain about: its
  presence makes the numbering unknown, rather than a guess that may move every number by one.
- Of the nodes left, each whose `simd_count` is not 0 is the runtime's next device: 0, 1, 2, …
- A device's UUID is `GPU-` and its node's `unique_id` in 16 hex digits — none where that is 0.

Each such node is matched to a card of the facts by its PCI address: the node's `domain`, and its
`location_id`, the bus, slot and function as the kernel packs them (`bus << 8 | slot << 3 |
function`). Only what is told for certain is given; anything else is a reason to put no server on
any card — a node with no card listed at its address (a partition after the first, whose address
the kernel offsets by the partition's number), a card with two nodes, a file that cannot be read.
A card listed with no node is one the runtime does not compute on: it is left out, and shifts no
card's number.
"""

from __future__ import annotations

import errno
import os
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from .facts import Probes

#: Where the kernel's compute driver lists its nodes, under the kernel's files (`Probes.sysfs`).
NODES = ("class", "kfd", "kfd", "topology", "nodes")
#: The most of a node's files that is read: the runtime reads one page of `properties`.
_FILE_BYTES = 4096


@dataclass(frozen=True)
class RocmCard:
    """One card as ROCm's runtime numbers it."""

    #: Which card of the facts this is (D302).
    pci_address: str
    #: Its place in the runtime's numbering.
    index: int
    #: `GPU-` and 16 hex digits, where the kernel gives the card a unique id; else None.
    uuid: Optional[str]

    @property
    def pin(self) -> str:
        """What names this card in `ROCR_VISIBLE_DEVICES`: its UUID where it has one — the same
        whatever else the machine holds — else its place in the runtime's numbering."""
        return self.uuid or str(self.index)


def _text(path: str) -> Optional[str]:
    try:
        with open(path, "rb") as handle:
            return handle.read(_FILE_BYTES).decode("ascii", errors="replace")
    except OSError:
        return None


def _number(text: Optional[str]) -> Optional[int]:
    try:
        return int(str(text).strip())
    except (TypeError, ValueError):
        return None


def _properties(text: Optional[str]) -> Optional[dict[str, int]]:
    """A node's `properties` — a name and a number to each line — or None where it cannot be read.
    A name given twice is not taken: which of the two the runtime read would be a guess."""
    if text is None:
        return None
    found: dict[str, int] = {}
    twice: set[str] = set()
    for line in text.splitlines():
        name, _, value = line.strip().partition(" ")
        number = _number(value)
        if not name or number is None:
            continue
        if name in found:
            twice.add(name)
        found[name] = number
    return {name: number for name, number in found.items() if name not in twice}


def _place(address: str) -> Optional[tuple[int, int]]:
    """A PCI address (`0000:c1:00.0`) as a node says it: its domain, and its bus, slot and function
    packed as the kernel packs them."""
    try:
        domain, bus, rest = address.split(":")
        slot, function = rest.split(".")
        return int(domain, 16), (int(bus, 16) << 8) | (int(slot, 16) << 3) | int(function, 16)
    except ValueError:
        return None


def _open_render_node(path: str) -> None:
    """Open a card's render node for reading and writing, as the runtime opens it to take a card,
    and close it at once. Raises `OSError` where it cannot be opened."""
    os.close(os.open(path, os.O_RDWR | getattr(os, "O_CLOEXEC", 0)))


def numbered(
    probes: Probes, addresses: Sequence[str], *, open_node: Callable[[str], None] = _open_render_node,
) -> tuple[list[RocmCard], Optional[str]]:
    """The cards at `addresses` — AMD's cards the facts list (D302) — that ROCm's runtime computes
    on, as it numbers them and in its order; or nothing, and why the numbering cannot be told."""
    root = os.path.join(probes.sysfs, *NODES)
    try:
        names = sorted((name for name in os.listdir(root) if name.isdigit()), key=int)
    except OSError:
        return [], f"the kernel's list of compute nodes ({root}) could not be read"
    wanted = {place: address for address in addresses if (place := _place(address)) is not None}
    found: list[RocmCard] = []
    for name in names:
        node = os.path.join(root, name)
        gpu_id = _number(_text(os.path.join(node, "gpu_id")))
        if gpu_id is None:
            return [], f"compute node {name}'s gpu_id could not be read"
        properties = _properties(_text(os.path.join(node, "properties")))
        if properties is None:
            return [], f"compute node {name}'s properties could not be read"
        simds = properties.get("simd_count")
        if simds is None:
            return [], f"compute node {name} gives no count of its compute units"
        if gpu_id == 0:
            if simds:
                return [], (f"compute node {name} is a processor's with compute units of its own, which the "
                            "runtime may number")
            continue  # a processor
        minor = properties.get("drm_render_minor")
        if not minor:
            return [], f"compute node {name} names no render node"
        render = os.path.join(probes.dev, "dri", f"renderD{minor}")
        if not os.path.exists(render):
            continue  # a card this agent was not given: the runtime leaves it out before numbering
        try:
            open_node(render)
        except OSError as exc:
            if exc.errno == errno.EPERM:
                continue  # refused, as a container's device rules refuse a card: the runtime leaves it out
            return [], f"compute node {name}'s render node {render} could not be opened ({exc.strerror or exc})"
        if simds == 0:
            continue
        address = wanted.get((properties.get("domain"), properties.get("location_id")))
        if address is None:
            return [], (f"compute node {name}, the runtime's device {len(found)}, is at no AMD card's address "
                        "listed here — a partition of a card, or a card this agent does not list")
        if any(card.pci_address == address for card in found):
            return [], f"the card at {address} has more than one compute node: it is in partitions"
        unique = properties.get("unique_id") or 0
        found.append(RocmCard(address, len(found), f"GPU-{unique:016X}" if 0 < unique < 2**64 else None))
    return found, None


def target_of(version: Optional[int]) -> Optional[str]:
    """An LLVM target from the number a node's `properties` give it (`gfx_target_version`: major ×
    10000 + minor × 100 + stepping, the minor and stepping each a single hexadecimal digit of the
    target's name — 90402 is gfx942, 90010 gfx90a, 110000 gfx1100) — None for 0 (a processor), for
    none, or for a number no target is written as."""
    if version is None or not 0 < version < 10**6:
        return None
    major, minor, stepping = version // 10000, (version // 100) % 100, version % 100
    if major < 6 or minor > 15 or stepping > 15:
        return None
    return f"gfx{major}{minor:x}{stepping:x}"


def _address(domain: Optional[int], location: Optional[int]) -> Optional[str]:
    """`_place` read back: the PCI address a node's `domain` and `location_id` make."""
    if domain is None or location is None or not 0 <= domain <= 0xFFFF or not 0 <= location <= 0xFFFF:
        return None
    return f"{domain:04x}:{location >> 8:02x}:{(location >> 3) & 0x1F:02x}.{location & 0x7}"


def targets(probes: Probes) -> dict[str, str]:
    """Each AMD card's LLVM target as the kernel's compute driver lists it, by the card's PCI address
    (D-AMD-PYTORCH) — from the same nodes `numbered` reads, with no program and no privilege, so a
    container given a card with none of AMD's tools says it too: a node's `gfx_target_version`, at
    the address its `domain` and `location_id` make. A node that says no target (a processor) or no
    address, or whose files cannot be read, says nothing — it pins no card, so nothing more is made of
    it; an address two nodes give different targets for (a card in partitions) says nothing either."""
    root = os.path.join(probes.sysfs, *NODES)
    try:
        names = sorted((name for name in os.listdir(root) if name.isdigit()), key=int)
    except OSError:
        return {}
    found: dict[str, str] = {}
    twice: set[str] = set()
    for name in names:
        properties = _properties(_text(os.path.join(root, name, "properties"))) or {}
        target = target_of(properties.get("gfx_target_version"))
        address = _address(properties.get("domain"), properties.get("location_id"))
        if target is None or address is None:
            continue
        if found.setdefault(address, target) != target:
            twice.add(address)
    return {address: target for address, target in found.items() if address not in twice}
