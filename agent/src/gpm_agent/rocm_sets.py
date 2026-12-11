"""What a locked set for AMD's cards (ROCm) has that a CUDA set has not, shared by PyTorch's sets
(D-AMD-PYTORCH) and ONNX Runtime's (D-AMD-ONNX).

AMD publishes its ROCm runtime as wheels — the common libraries, and the libraries built for one
card's LLVM target (`gfx942`, `gfx1100`) in a wheel of their own per target, the largest well over
a gigabyte. A ROCm set records each target's wheels apart (`devices`), and the agent installs only
those of the targets of the cards the set runs on here, read from the machine's facts (D302): the
cards the kernel's `amdgpu` driver holds and this agent was given, each with its target where AMD's
tool or the kernel's compute driver says it. The set's own builds come from the indexes their
makers publish them on (`extra_indexes`, carried in the set, never said by the pool), beside the
main one; every file is still checked against the digest the set records.

The agent never pins a program to an AMD card: which card HIP numbers first is HIP's to say, and
the owner's `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES` or `CUDA_VISIBLE_DEVICES` stand. So a
set is taken where one card it runs on is here, and its check, run as the server runs, proves the
card HIP puts first is one it runs on — else it is refused, in words that say how to leave it that
card.
"""

from __future__ import annotations

import dataclasses
import re
import threading
from typing import Any, Mapping, Optional, Sequence

#: An LLVM target, as a set and the machine's facts name one.
TARGET = re.compile(r"gfx[0-9a-f]{3,5}")
#: Why a program on an AMD card is not pinned to it.
UNPINNED = ("the agent does not pin a program to an AMD card: it runs on the card HIP puts first, of those "
            "HIP_VISIBLE_DEVICES, ROCR_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES leave it")
#: What a machine with no AMD card the agent may use is told.
NO_CARD = ("no AMD card here for the agent: the kernel's amdgpu driver holds none, or this agent was not given "
           "/dev/kfd and the card's render node (in a container: the devices; on a machine: the render and video "
           "groups)")


#: The probes `amd_cards` reads with, kept: what AMD's tools said of the cards is kept in them
#: (`facts._amd_tools_said`), so the tools are not started again at every reading.
_PROBES: Optional[Any] = None
_PROBES_LOCK = threading.Lock()


def amd_cards() -> list[dict[str, Any]]:
    """This machine's AMD cards as the facts read them (D302) — none off Linux. One reading at a time,
    each with the same probes, so AMD's tools' answers are reused as the facts reuse them."""
    global _PROBES
    from . import facts

    with _PROBES_LOCK:
        if _PROBES is None:
            _PROBES = facts.Probes()
        return facts.amd_cards(_PROBES) if _PROBES.system() == "Linux" else []


@dataclasses.dataclass(frozen=True)
class Device:
    """One LLVM target's wheels in a ROCm set: their requirement lines, hashes and all, and size."""

    target: str
    requirements: str
    size_bytes: int


def devices_from(data: Any) -> tuple[Device, ...]:
    """A set's `devices` — an object of LLVM target to `requirements` and `size_bytes` — in the
    order of their names; anything else is no set."""
    if data is None:
        return ()
    if not isinstance(data, Mapping):
        raise ValueError("a set's devices are an object of LLVM target to its wheels")
    found = []
    for target, wheels in sorted(data.items()):
        if not isinstance(target, str) or not TARGET.fullmatch(target) or not isinstance(wheels, Mapping):
            raise ValueError(f"a set's devices name {target!r}, which is not an LLVM target with its wheels")
        requirements, size = wheels.get("requirements"), wheels.get("size_bytes")
        if not isinstance(requirements, str) or "--hash=sha256:" not in requirements:
            raise ValueError(f"a set's wheels for {target} are not hash-locked")
        if type(size) is not int or size <= 0:
            raise ValueError(f"a set's wheels for {target} say no size")
        found.append(Device(target, requirements if requirements.endswith("\n") else requirements + "\n", size))
    return tuple(found)


def indexes_from(data: Any) -> tuple[str, ...]:
    """A set's `extra_indexes`: a list of https addresses, none with a user name or password in it
    (the agent writes the command it runs to its install log) — anything else is no set."""
    if data is None:
        return ()
    if not isinstance(data, list) or not all(isinstance(index, str) for index in data):
        raise ValueError("a set's extra_indexes are a list of addresses")
    for index in data:
        if not re.fullmatch(r"https://[A-Za-z0-9.-]+(:\d{1,5})?(/[A-Za-z0-9._~%/+-]*)?", index):
            raise ValueError(f"a set's extra index {index!r} is not an https address without a credential")
    return tuple(data)


def devices_missing(rocm_runtime: Optional[str], extra_indexes: Sequence[str], devices: Sequence[Device]) -> list[str]:
    """What a ROCm set must say for its machine to be checked and its wheels found, and does not."""
    missing = []
    if not rocm_runtime:
        missing.append("rocm_runtime")
    if not extra_indexes:
        missing.append("extra_indexes")
    if not devices:
        missing.append("devices")
    return missing


def size_for(size_bytes: int, devices: Sequence[Device], targets: Sequence[str]) -> int:
    """What a ROCm set's wheels weigh with the wheels of `targets`: its `size_bytes` holds the
    largest target's, the figure the pool sizes a rented machine's disk by."""
    sizes = {device.target: device.size_bytes for device in devices}
    largest = max(sizes.values(), default=0)
    return max(int(size_bytes) - largest, 0) + sum(sizes.get(target, 0) for target in set(targets))


def requirements_for(common: str, devices: Sequence[Device], targets: Sequence[str]) -> str:
    """A ROCm set's requirements with the wheels of `targets`."""
    text = common if common.endswith("\n") else common + "\n"
    return text + "".join(device.requirements for device in devices if device.target in set(targets))


def index_with(index: Sequence[str], extra_indexes: Sequence[str]) -> list[str]:
    """pip's index arguments with a set's own indexes beside the main one — none where the owner
    named a directory of wheels (`--no-index`): that directory holds the set's wheels too. Every
    file, from whichever index, is still checked against the digest the set records."""
    if "--no-index" in index:
        return list(index)
    return [*index, *(argument for extra in extra_indexes for argument in ("--extra-index-url", extra))]


@dataclasses.dataclass(frozen=True)
class AmdCards:
    """The AMD cards a ROCm set may run on here, by their number in PCI order and as the facts
    list them, and why each other card is not one."""

    usable: tuple[tuple[int, dict[str, Any]], ...] = ()
    not_used: tuple[tuple[int, str, str], ...] = ()

    @property
    def targets(self) -> tuple[str, ...]:
        """The LLVM targets of the cards the set runs on: whose wheels are installed."""
        return tuple(sorted({str(card["target"]) for _, card in self.usable}))

    def reasons(self, named: str) -> list[str]:
        """Why `named` (the engine's set) cannot run here, in words — none where one card it runs
        on is here. Whether HIP puts that card first is the installed set's check to prove."""
        if self.usable:
            return []
        if not self.not_used:
            return [NO_CARD]
        return [f"no AMD card here that {named} runs on — "
                + "; ".join(f"{name} (card {number}): {why}" for number, name, why in self.not_used)]


def choose_amd_cards(cards: Optional[Sequence[Mapping[str, Any]]], targets: Sequence[str]) -> AmdCards:
    """Which of the machine's AMD cards a ROCm set whose wheels are for `targets` runs on: those
    whose LLVM target is one of them. A card whose target is not known, or not one of them, is not
    used, and is said so."""
    usable, not_used = [], []
    for number, card in enumerate(cards or ()):
        name = str(card.get("name") or "an AMD card")[:100]
        target = card.get("target")
        if not isinstance(target, str) or not TARGET.fullmatch(target):
            why = "its LLVM target could not be read (AMD's amd-smi does not say it, nor the kernel's compute driver)"
        elif target not in set(targets):
            why = f"its LLVM target, {target}, is not one this set has AMD's libraries for ({', '.join(sorted(targets))})"
        else:
            usable.append((number, dict(card)))
            continue
        not_used.append((number, name, why))
    return AmdCards(usable=tuple(usable), not_used=tuple(not_used))


#: What a ROCm set's check runs after its imports: the HIP its PyTorch was built with and whether
#: it sees a card; then, on the card HIP puts first — the one the server runs on — its LLVM target,
#: the targets PyTorch has kernels for, and one small kernel, run and waited for. Fixed text:
#: nothing in it comes from the pool.
ROCM_CHECK = (
    "\nc = torch.cuda"
    "\nhip = getattr(torch.version, 'hip', None)"
    "\nseen = bool(hip) and c.is_available()"
    "\nprint('hip', hip, seen)"
    "\nif seen:"
    "\n    arch = str(getattr(c.get_device_properties(0), 'gcnArchName', '') or '-').split(':')[0]"
    "\n    print('target', arch, ','.join(sorted({a.split(':')[0] for a in c.get_arch_list()})) or '-')"
    "\n    try:"
    "\n        torch.ones(8, device='cuda:0').add(1).sum().item(); c.synchronize(0)"
    "\n        print('kernel ran')"
    "\n    except Exception as exc:"
    "\n        print('kernel failed:', type(exc).__name__, ' '.join(str(exc).split())[:200])"
)


def hip_seen(output: str) -> tuple[Optional[str], bool]:
    """What a ROCm check said: the HIP its PyTorch was built with (None: not a ROCm build) and
    whether `torch.cuda.is_available()` was true."""
    found = re.search(r"^hip (\S+) (True|False)\s*$", output, re.MULTILINE)
    if found is None:
        return None, False
    return (None if found.group(1) == "None" else found.group(1)), found.group(2) == "True"


def target_seen(output: str) -> tuple[Optional[str], list[str], Optional[str]]:
    """What a ROCm check said of the card it ran on: its LLVM target, the targets its PyTorch has
    kernels for, and the small kernel's outcome — "ran", the failure's words, or None."""
    found = re.search(r"^target (\S+) (\S+)\s*$", output, re.MULTILINE)
    ran = re.search(r"^kernel (ran|failed: .*?)\s*$", output, re.MULTILINE)
    target = found.group(1) if found and TARGET.fullmatch(found.group(1)) else None
    arches = [] if found is None or found.group(2) == "-" else found.group(2).split(",")
    return target, arches, (ran.group(1) if ran else None)
