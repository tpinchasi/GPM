"""What runs a `pytorch` build, installed from a locked set (D216 (1), D218) — as ONNX Runtime's is
(D179) and vLLM's (D158).

A version is a private Python environment with exactly the wheels of one set — PyTorch, the
libraries the tasks load with (diffusers, transformers, safetensors, accelerate) and what their
classes need (scipy, sentencepiece, protobuf, Pillow, torchvision, torchsde), PyAV, which encodes a
clip, and the model packages admitted each by its own decision; never `kernels`, `bitsandbytes`, a
quantiser or `peft` — and the pool's own server (`pytorch_server.py`) copied beside it. Sets are generated at
GPM's release by `tools/pytorch-lock`: for Apple-silicon Macs (PyTorch's Metal backend, MPS), and
for Linux on x86_64 and aarch64 with an NVIDIA card (CUDA 13, its libraries as wheels too), the
same libraries at the same versions as the Mac's (D294). An owner may instead give the agent a
Python of their own (`engine_binary`) with those libraries in it.

A version is named by its PyTorch version, or that and a fourth number where its set was revised after
a release carried it (D240). Nothing is fetched before the machine is found able to run it — on a
Mac its macOS; on Linux its glibc, and one NVIDIA card at the set's compute capability (7.5 on
x86_64, 8.0 on aarch64) with a driver at the set's — from one index only (`--index-url`), every
wheel checked against its digest. On Linux an installed version is kept only if its PyTorch is a
CUDA build that sees the card its server will run on, has kernels for it, and runs one there.

On Linux on x86_64 with an AMD card (D335) the set is PyTorch's ROCm build instead, taken
where no NVIDIA card runs the CUDA set: the same libraries at the same versions, PyTorch's own
ROCm wheels and AMD's ROCm runtime as wheels — from PyTorch's ROCm index beside the main one, each
file still checked against its digest — and, of AMD's per-card libraries, those for the LLVM
target of each card the set runs on (`gfx942`). It is kept only if its PyTorch is a ROCm build
that sees a card, has kernels for the one it would run on, and runs one there.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import httpx

from . import platform as host_platform
from . import rocm_sets
from .onnx_install import macos_version
from .vllm_install import (
    _HASH_MISMATCH,
    CHECK_TIMEOUT_S,
    INSTALL_LOG,
    INSTALL_TIMEOUT_S,
    PIP_SETTINGS,
    PROCESSORS,
    REQUIREMENTS,
    UNPACKED_MARGIN,
    VENV,
    VENV_TIMEOUT_S,
    WORK,
    _last_words,
    capability,
    driver_key,
    index_arguments,
    install_need_bytes,
    machine_glibc,
    move_environment,
    nvidia_cards,
    pip_argv,
    this_python,
    venv_argv,
    venv_python,
)

SETS_DIR = Path(__file__).parent / "pytorch_sets"
#: The systems the agent installs PyTorch on: a set for any other is never taken.
INSTALLED_ON = frozenset({"macos", "linux"})
#: The least compute capability any Linux set runs on: CUDA 13's own floor, Turing onward (D294) —
#: each set says its own (`min_capability`, by PyTorch's build table for its processor: 7.5 on x86_64,
#: 8.0 on aarch64), and one card at it is enough (one card a machine for now). A card below 8.0 has no
#: bfloat16 of its own: a bfloat16 build is refused there build by build, against the card it runs on
#: (`pytorch_engine.BFLOAT16_CAPABILITY`, D295). The server's own (`pytorch_server.MIN_CAPABILITY`),
#: held equal by a test.
MIN_CAPABILITY = (7, 5)
#: A card's number as `CUDA_VISIBLE_DEVICES` may give it: decimal digits only.
CARD_NUMBER = re.compile(r"[0-9]{1,4}")
#: A card as `CUDA_VISIBLE_DEVICES` may name it by its UUID: a whole card's, or a MIG instance's.
CARD_UUID = re.compile(r"(GPU|MIG)-\S+")
#: Why the agent leaves the server unpinned where the owner names cards otherwise than by
#: `nvidia-smi`'s numbers (D295): the owner's setting stands, and the install's check runs on the
#: card CUDA puts first, as the server will.
BY_UUID = "CUDA_VISIBLE_DEVICES names cards by UUID: the server is not pinned, and runs on the card CUDA puts first"
BY_CUDA_ORDER = ("CUDA_VISIBLE_DEVICES numbers cards in CUDA's own order, as CUDA_DEVICE_ORDER is not PCI_BUS_ID: the "
                 "server is not pinned, and runs on the card CUDA puts first")
#: The server, as copied into each version: run by that version's interpreter, isolated.
SERVER = "pytorch_server.py"
#: The files the server loads beside itself, copied with it: GPM's own reviewed copies of the
#: networks whose code no package carries (D3XX) — loaded by the server from its own folder by these
#: fixed names, never from a build's folder, the hub or the pool.
COMPANIONS = ("birefnet_network.py",)
#: The file in each installed version saying which set it was made from — `cuda`, `rocm` or `mps` —
#: so the engine reads its cards the set's way (D335). A version installed before it
#: was written is a Linux one's CUDA, a Mac one's MPS.
ACCELERATOR_FILE = "accelerator"
#: The accelerators of the sets the agent installs, in the order a Linux machine takes them: an
#: NVIDIA card's CUDA where one runs it, else an AMD card's ROCm (D335).
ACCELERATORS = ("mps", "cuda", "rocm")
#: What the server imports, checked once a version is installed and before it is first started.
IMPORTS = "import torch, diffusers, transformers, safetensors, PIL"
#: And torchvision, where a set holds it (D240), and PyAV, a clip's encoder, where a set holds it
#: (D264): imported so a version whose torchvision or PyAV does not load beside its PyTorch is
#: refused at its install, not at a build's first load.
IMPORTS_TORCHVISION = IMPORTS + "; import importlib.util; importlib.util.find_spec('torchvision') and __import__('torchvision')" \
    + "; importlib.util.find_spec('av') and __import__('av')"
#: And each model package a set holds (S24, D265, D266: VoxCPM2's and AudioSeal's): imported whole,
#: the modules a build loads from too, so a version where a dependency one imports was left out of
#: the set, or does not load beside its PyTorch, is refused at its install.
IMPORTS_TORCHVISION += ("; importlib.util.find_spec('voxcpm') and __import__('voxcpm.model.voxcpm2')"
                        "; importlib.util.find_spec('audioseal') and __import__('audioseal.builder')")
#: And torchsde, where a set holds it (D356): diffusers exports the scheduler that needs it only
#: where it imports, so a version where it does not is refused at its install, not at a sound build's load.
IMPORTS_TORCHVISION += "; importlib.util.find_spec('torchsde') and __import__('torchsde')"
#: And each network package a set holds (D363: semamba-torch, RE-USE's network for
#: `enhance-audio`): imported with the modules a build loads from, so one that does not load beside
#: its PyTorch is refused at its install, not at an enhancement build's load.
IMPORTS_TORCHVISION += ("; importlib.util.find_spec('semamba_torch') and __import__('semamba_torch.inference')")


#: A pin's name, at the start of its line in a set's requirements (`name==version \`).
_PINNED = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==", re.MULTILINE)


def normalised(name: str) -> str:
    """A package's name as PyPI compares names (PEP 503): lower case, each run of `-`, `_` and `.`
    one `-` — so a package the task file names is the set's pin whichever way either writes it."""
    return re.sub(r"[-_.]+", "-", name).lower()


@dataclasses.dataclass(frozen=True)
class PytorchSet:
    torch: str
    python: str
    #: "macos" or "linux".
    system: str
    #: "aarch64" on a Mac; "x86_64" or "aarch64" on Linux.
    platform: str
    #: "mps" on a Mac, "cuda" or "rocm" on Linux.
    accelerator: str
    requirements: str
    size_bytes: int
    #: The oldest macOS a Mac set's wheels run on.
    macos: Optional[str] = None
    #: The engine version it installs as: its PyTorch version, or that and a fourth number where
    #: the set was revised after a release carried it (D240) — so a machine upgrades to it.
    release: str = ""
    #: A Linux set's: the oldest glibc every wheel in it runs on (its manylinux level), the least
    #: NVIDIA driver its CUDA needs, as `nvidia-smi` prints a version, and the CUDA runtime it
    #: holds (D294). None on a Mac set, and in a set written before they were.
    glibc: Optional[str] = None
    driver_floor: Optional[str] = None
    cuda_runtime: Optional[str] = None
    #: A CUDA set's least compute capability, as `nvidia-smi` prints one ("7.5"): the oldest card its
    #: PyTorch has kernels for, by PyTorch's own build table for its processor, which the lock tool
    #: writes in (D294). None on a Mac set.
    min_capability: Optional[str] = None
    #: A ROCm set's (D335): the ROCm runtime its wheels hold, as AMD numbers it; the indexes
    #: its own wheels come from (PyTorch's ROCm index), searched beside the main one; and AMD's
    #: libraries for each LLVM target it runs on, apart — `requirements` and `size_bytes` hold the
    #: rest, and its size the largest target's too. None and empty on any other set.
    rocm_runtime: Optional[str] = None
    extra_indexes: tuple[str, ...] = ()
    devices: tuple[rocm_sets.Device, ...] = ()

    @property
    def version(self) -> str:
        return self.release or self.torch

    @property
    def packages(self) -> frozenset[str]:
        """Every package the set pins, by its normalised name (`normalised`): what a build whose code
        comes from a package is held to before it is planned (D367)."""
        return frozenset(normalised(found) for found in _PINNED.findall(self.requirements))

    def targets(self) -> tuple[str, ...]:
        """The LLVM targets a ROCm set has AMD's libraries for — none on any other set."""
        return tuple(device.target for device in self.devices)

    def floor(self) -> Optional[tuple[int, int]]:
        """The least compute capability a card must have to run this set, or None (a Mac set's)."""
        return capability(self.min_capability)

    def missing(self) -> list[str]:
        """What a set must say for its machine to be checked before it is installed, and does not: a
        Linux set's glibc, a CUDA set's least driver and least compute capability (D294). A set
        missing one is refused, never installed with that check skipped."""
        missing = []
        if self.system == "linux" and driver_key(self.glibc) is None:
            missing.append("glibc")
        if self.accelerator == "cuda":
            if driver_key(self.driver_floor) is None:
                missing.append("driver_floor")
            if self.floor() is None:
                missing.append("min_capability")
        if self.accelerator == "rocm":
            missing += rocm_sets.devices_missing(self.rocm_runtime, self.extra_indexes, self.devices)
        return missing

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "PytorchSet":
        def said(key: str) -> Optional[str]:
            value = data.get(key)
            return str(value) if value is not None else None

        made = cls(
            torch=str(data["torch"]), python=str(data["python"]), system=str(data["system"]),
            platform=str(data["platform"]), accelerator=str(data["accelerator"]),
            requirements=str(data["requirements"]), size_bytes=int(data["size_bytes"]),
            macos=said("macos"), release=_release_of(data),
            glibc=said("glibc"), driver_floor=said("driver_floor"), cuda_runtime=said("cuda_runtime"),
            min_capability=said("min_capability"),
            rocm_runtime=said("rocm_runtime"), extra_indexes=rocm_sets.indexes_from(data.get("extra_indexes")),
            devices=rocm_sets.devices_from(data.get("devices")),
        )
        if made.accelerator not in ACCELERATORS:
            raise ValueError(f"a set for {made.accelerator!r} is no set: the agent installs {', '.join(ACCELERATORS)}")
        if made.missing():
            raise ValueError(f"a {made.system} {made.accelerator} set that says no {', '.join(made.missing())} is no set: "
                             "its machine could not be checked before it is installed")
        return made


def _release_of(data: Mapping[str, Any]) -> str:
    """A set's engine version: its PyTorch version, or that and a fourth number (D240) — any
    other is no set."""
    torch, release = str(data["torch"]), str(data.get("release") or data["torch"])
    if release != torch and not re.fullmatch(re.escape(torch) + r"\.[1-9]\d{0,3}", release):
        raise ValueError(f"a set's release {release!r} is not PyTorch {torch} with a fourth number")
    return release


def load_sets(sets_dir: Optional[Path] = None) -> list[PytorchSet]:
    """The sets the agent carries — read as the package's resources, so they are found inside an
    archive as well as from an installed package."""
    if sets_dir is not None:
        files = sorted(Path(sets_dir).glob("*.json")) if Path(sets_dir).is_dir() else []
        return [PytorchSet.from_json(json.loads(path.read_text())) for path in files]
    from importlib import resources

    folder = resources.files("gpm_agent").joinpath("pytorch_sets")
    if not folder.is_dir():
        return []
    entries = sorted((e for e in folder.iterdir() if e.name.endswith(".json")), key=lambda e: e.name)
    return [PytorchSet.from_json(json.loads(entry.read_text())) for entry in entries]


def server_source() -> bytes:
    """The pool's own server, as this package carries it — from an archive too."""
    from importlib import resources

    return resources.files("gpm_agent").joinpath(SERVER).read_bytes()


def companion_sources() -> dict[str, bytes]:
    """The files the server loads beside itself (`COMPANIONS`), as this package carries them."""
    from importlib import resources

    return {name: resources.files("gpm_agent").joinpath(name).read_bytes() for name in COMPANIONS}


def server_digest() -> str:
    """The digest of the server this agent carries with the files it loads beside itself: what a
    running server is told apart by, so a change to either starts it again (D221, D3XX)."""
    digest = hashlib.sha256(server_source())
    for name, source in sorted(companion_sources().items()):
        digest.update(b"\0" + name.encode() + b"\0" + hashlib.sha256(source).digest())
    return digest.hexdigest()


def write_companions(server: Path) -> None:
    """The files the server loads beside itself, made this agent's own beside `server` — each
    rewritten whole where it differs, as the server's copy is (D221)."""
    from .onnx_install import made_current

    for name, source in companion_sources().items():
        made_current(Path(server).with_name(name), source)


def program_in(version_dir: Path) -> Path:
    """A version's interpreter: the server is run by it, never by the agent's."""
    return venv_python(Path(version_dir) / VENV)


def server_in(version_dir: Path) -> Path:
    return Path(version_dir) / SERVER


def server_argv(python: str, server: str, port: int, plan: Path) -> list[str]:
    """How the server is started — a fixed argument list, never a shell line: an interpreter (the
    installed version's, or the owner's `engine_binary`), isolated, running the pool's own server
    file, on loopback at the agent's port, with the agent's own plan file."""
    return [str(python), "-I", str(server), "--port", str(int(port)), "--plan", str(plan)]


#: What a CUDA set's check runs beside the imports (D294): the CUDA its PyTorch was built for and
#: whether it sees a card; then, on the card the server will run on — the one the check is pinned to,
#: CUDA's 0 — its compute capability, the cards PyTorch has kernels for, and one small kernel, run and
#: waited for. Fixed text: nothing in it comes from the pool.
CUDA_CHECK = (
    "\nc = torch.cuda"
    "\nseen = bool(torch.version.cuda) and c.is_available()"
    "\nprint('cuda', torch.version.cuda, seen)"
    "\nif seen:"
    "\n    major, minor = c.get_device_capability(0)"
    "\n    print('card', f'{major}.{minor}', ','.join(c.get_arch_list()) or '-')"
    "\n    try:"
    "\n        torch.ones(8, device='cuda:0').add(1).sum().item(); c.synchronize(0)"
    "\n        print('kernel ran')"
    "\n    except Exception as exc:"
    "\n        print('kernel failed:', type(exc).__name__, ' '.join(str(exc).split())[:200])"
)


def check_argv(venv: Path, *, cuda: bool = False, rocm: bool = False) -> list[str]:
    """The check of an installed version: it imports what the server imports and says its version —
    and for a CUDA set, whether it is a CUDA build that sees a card and runs a kernel on it; for a
    ROCm set (D335), whether it is a ROCm build that does (`rocm_sets.ROCM_CHECK`)."""
    tail = CUDA_CHECK if cuda else rocm_sets.ROCM_CHECK if rocm else ""
    return [str(venv_python(venv)), "-I", "-c", f"{IMPORTS_TORCHVISION}; print('torch', torch.__version__)" + tail]


def accelerator_in(version_dir: Path) -> Optional[str]:
    """Which set an installed version was made from (`ACCELERATOR_FILE`), or None where it does not
    say — a version installed before the file was written, or one not the agent's."""
    try:
        said = (Path(version_dir) / ACCELERATOR_FILE).read_text().strip()
    except (OSError, UnicodeDecodeError):
        return None
    return said if said in ACCELERATORS else None


def cuda_seen(output: str) -> tuple[Optional[str], bool]:
    """What a CUDA set's check said: the CUDA its PyTorch was built for (None: not a CUDA build, or
    not said) and whether `torch.cuda.is_available()` was true."""
    found = re.search(r"^cuda (\S+) (True|False)\s*$", output, re.MULTILINE)
    if found is None:
        return None, False
    return (None if found.group(1) == "None" else found.group(1)), found.group(2) == "True"


def card_seen(output: str) -> tuple[Optional[tuple[int, int]], list[str], Optional[str]]:
    """What a CUDA set's check said of the card it ran on: its compute capability, the cards its
    PyTorch has kernels for (`sm_75`, …), and the small kernel's outcome — "ran", the failure's
    words, or None where nothing was said."""
    found = re.search(r"^card (\d+\.\d+) (\S+)\s*$", output, re.MULTILINE)
    ran = re.search(r"^kernel (ran|failed: .*?)\s*$", output, re.MULTILINE)
    arches = [] if found is None or found.group(2) == "-" else found.group(2).split(",")
    return (capability(found.group(1)) if found else None), arches, (ran.group(1) if ran else None)


def runs_on(arches: Sequence[str], found: tuple[int, int]) -> bool:
    """Whether a PyTorch built for `arches` (`torch.cuda.get_arch_list()`) has kernels for a card of
    compute capability `found`: a binary for the same major at or below its minor (`sm_80` runs on
    8.6; one for a family, `sm_100f`, likewise; one for an architecture alone, `sm_90a`, on that
    one only), or code it compiles as it loads (`compute_80`) at or below it. The server's own
    (`pytorch_server.runs_on`), held equal by a test."""
    for arch in arches:
        binary = re.fullmatch(r"sm_(\d+)(\d)([af]?)", arch)
        if binary and int(binary.group(1)) == found[0]:
            minor = int(binary.group(2))
            if minor == found[1] or (minor < found[1] and binary.group(3) != "a"):
                return True
        code = re.fullmatch(r"compute_(\d+)(\d)", arch)
        if code and (int(code.group(1)), int(code.group(2))) <= found:
            return True
    return False


@dataclasses.dataclass(frozen=True)
class CardChoice:
    """The card a CUDA set's server runs on (D294, D295) — by its number in PCI order (`nvidia-smi`'s)
    and as `nvidia-smi` lists it, None where no card here will do — whether the agent pins the
    server to it by that number, and why each other card the machine lists is not used."""

    card: Optional[int] = None
    listed: Optional[dict[str, Any]] = None
    pinned: bool = False
    not_used: tuple[tuple[int, str, str], ...] = ()
    #: False where `nvidia-smi` did not answer at all.
    answered: bool = True
    #: Why the server is not pinned, where the owner names cards otherwise than by `nvidia-smi`'s
    #: numbers — a UUID, or numbers in CUDA's own order — or the card is AMD's (D335).
    unpinned: Optional[str] = None
    #: Whose cards: "NVIDIA", or "AMD" for a ROCm set's, whose server is never pinned and whose
    #: `targets` are the LLVM targets of the cards it runs on.
    maker: str = "NVIDIA"
    targets: tuple[str, ...] = ()
    #: An AMD card's choice: the least memory of the cards the server may run on — HIP's first of
    #: them — which the engine counts until the server says its own card's.
    least_memory: Optional[int] = None

    def reasons(self) -> list[str]:
        """Why no card here will do, in words — none where one will."""
        if self.card is not None:
            return []
        if self.maker == "AMD":
            return rocm_sets.AmdCards(not_used=self.not_used).reasons("this PyTorch")
        if not self.answered:
            return ["nvidia-smi does not answer here: no NVIDIA card, or no driver for one"]
        if not self.not_used:
            return ["no NVIDIA card"]
        return ["no NVIDIA card here that this PyTorch runs on — "
                + "; ".join(f"{name} (card {number}): {why}" for number, name, why in self.not_used)]

    def pin(self) -> dict[str, str]:
        """What a program the agent starts on the card is given: that card alone, by its number in PCI
        order — a number read from the machine, never text from the pool — which it sees as CUDA's 0."""
        if not self.pinned or self.card is None:
            return {}
        return {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(int(self.card))}


@dataclasses.dataclass(frozen=True)
class VisibleCards:
    """The cards the owner leaves CUDA, read from the agent's environment as CUDA reads it (D295):
    `numbers`, by `nvidia-smi`'s numbering — or None where the owner names cards otherwise (a UUID,
    or numbers in CUDA's own order), so that every card is looked at and nothing is pinned, `unpinned`
    saying why — and what a card left out is said to be."""

    numbers: Optional[frozenset[int]]
    unpinned: Optional[str] = None
    hidden: str = "hidden by CUDA_VISIBLE_DEVICES"


def visible_cards(count: int, environ: Mapping[str, str]) -> VisibleCards:
    """The cards of the `count` `nvidia-smi` lists that CUDA sees, by `CUDA_VISIBLE_DEVICES` as CUDA
    reads it — the one reading the engine, the installer and `gpm-agent prerequisites` share. Unset,
    every card. Set and empty or blank, none. Else each entry in turn: a number within the cards
    listed is kept; a UUID (`GPU-…`, `MIG-…`) means the owner names cards otherwise; anything else —
    a number past the cards, `-1`, a word — is where CUDA stops reading, and the cards before it are
    the ones it sees, none if there are none. The numbers are `nvidia-smi`'s (PCI order) only where
    `CUDA_DEVICE_ORDER=PCI_BUS_ID` or the machine lists one card: CUDA's own order is fastest first,
    so otherwise they are read as naming cards otherwise too."""
    said = environ.get("CUDA_VISIBLE_DEVICES")
    if said is None:
        return VisibleCards(frozenset(range(count)))
    if not said.strip():
        return VisibleCards(frozenset(), hidden="hidden by CUDA_VISIBLE_DEVICES, which is set and empty: CUDA sees no card")
    numbers: list[int] = []
    stopped = False
    for item in (part.strip() for part in said.split(",")):
        if CARD_UUID.fullmatch(item):
            return VisibleCards(None, unpinned=BY_UUID)
        if CARD_NUMBER.fullmatch(item) and int(item) < count:
            numbers.append(int(item))
            continue
        stopped = True
        break
    if not numbers:
        return VisibleCards(frozenset(), hidden="hidden by CUDA_VISIBLE_DEVICES, which names no card here before an "
                                                "entry CUDA stops reading it at")
    if count > 1 and environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        return VisibleCards(None, unpinned=BY_CUDA_ORDER)
    return VisibleCards(frozenset(numbers), hidden="hidden by CUDA_VISIBLE_DEVICES" + (
        " (CUDA stops reading it at an entry that names no card here)" if stopped else ""))


def choose_card(cards: Optional[Sequence[dict[str, Any]]], environ: Mapping[str, str], *, floor: tuple[int, int],
                driver_floor: Optional[str] = None) -> CardChoice:
    """The card the server runs on: the first by PCI order — `nvidia-smi`'s numbering, which
    `CUDA_DEVICE_ORDER=PCI_BUS_ID` makes CUDA's — of those the owner leaves visible in the agent's
    own environment (`environ`'s `CUDA_VISIBLE_DEVICES`, read as `visible_cards` reads it), that the
    set runs on: compute capability at `floor` and, where given, a driver at `driver_floor`. One such
    card is enough — one card a machine for now — and a card below them beside it (an old display
    card) is said as not used. Where the owner names cards otherwise than by `nvidia-smi`'s numbers
    (a UUID, or numbers in CUDA's own order), every card is looked at and the server is not pinned:
    the owner's own setting stands, and the server runs on the card CUDA puts first."""
    if cards is None:
        return CardChoice(answered=False)
    visible = visible_cards(len(cards), environ)
    by_number = visible.numbers is not None
    looked_at = visible.numbers if visible.numbers is not None else frozenset(range(len(cards)))
    chosen, listed, not_used = None, None, []
    for number, card in enumerate(cards):
        name = str(card.get("name") or "an NVIDIA card")
        found, driver = capability(card.get("compute_capability")), driver_key(card.get("driver"))
        if number not in looked_at:
            why = visible.hidden
        elif found is None:
            why = "its compute capability could not be read"
        elif found < floor:
            why = f"compute capability {found[0]}.{found[1]}, below {floor[0]}.{floor[1]}: this PyTorch has no kernels for it"
        elif driver_floor is not None and driver is None:
            why = "its driver's version could not be read"
        elif driver_floor is not None and driver < (driver_key(driver_floor) or ()):
            why = f"driver {card.get('driver')}, older than {driver_floor}, which this PyTorch's CUDA needs"
        elif chosen is None:
            chosen, listed = number, dict(card)
            continue
        elif by_number:
            why = f"card {chosen} is used: one card a machine for now"
        else:
            continue  # unpinned: which of the cards that run it CUDA puts first is CUDA's to say
        not_used.append((number, name, why))
    return CardChoice(card=chosen, listed=listed, pinned=chosen is not None and by_number, not_used=tuple(not_used),
                      unpinned=visible.unpinned)


def choose_amd_card(cards: Optional[Sequence[dict[str, Any]]], targets: Sequence[str]) -> CardChoice:
    """The AMD cards a ROCm set runs on here (D335): each whose LLVM target the set has
    AMD's libraries for. The server is never pinned — it runs on the card HIP puts first, of those
    the owner leaves it — so the card said is the first by PCI order that the set runs on, and the
    memory counted the least of theirs until the server says its own card's."""
    found = rocm_sets.choose_amd_cards(cards, targets)
    if not found.usable:
        return CardChoice(not_used=found.not_used, maker="AMD", unpinned=rocm_sets.UNPINNED)
    number, listed = found.usable[0]
    sizes = [int(card["memory_bytes"]) for _, card in found.usable if type(card.get("memory_bytes")) is int]
    return CardChoice(card=number, listed=listed, pinned=False, not_used=found.not_used,
                      unpinned=rocm_sets.UNPINNED, maker="AMD", targets=found.targets,
                      least_memory=min(sizes) if sizes and len(sizes) == len(found.usable) else None)


def sets_for(python: str, system: str, processor: str, sets: Optional[Sequence[PytorchSet]] = None,
             *, accelerator: Optional[str] = None) -> list[PytorchSet]:
    """The sets for this Python minor version, system and processor — and accelerator, where one is
    named — newest version first, and of one version in the order a machine takes them
    (`ACCELERATORS`); of the systems the agent installs on only."""
    from .installs import version_key  # the one ordering of versions every engine uses

    chosen = [s for s in (load_sets() if sets is None else sets)
              if s.system in INSTALLED_ON and s.python == python and s.system == system and s.platform == processor
              and (accelerator is None or s.accelerator == accelerator)]
    chosen.sort(key=lambda s: ACCELERATORS.index(s.accelerator))
    return sorted(chosen, key=lambda s: version_key(s.version), reverse=True)


def _installs() -> Any:
    from . import installs

    return installs


class PytorchSource:
    """PyTorch's versions made into version directories, from the sets the agent carries."""

    engine = "pytorch"
    #: Each wheel is checked against the digest its set records, and only that.
    signature = "not checked"

    def __init__(
        self,
        target: Any,
        *,
        python: Optional[str] = None,
        sets: Optional[Sequence[PytorchSet]] = None,
        macos: Optional[Callable[[], Optional[str]]] = None,
        cards: Optional[Callable[[], Optional[list[dict[str, Any]]]]] = None,
        glibc: Optional[Callable[[], Optional[str]]] = None,
        run: Optional[Any] = None,
        interpreter: Optional[str] = None,
        environ: Optional[Mapping[str, str]] = None,
        amd_cards: Optional[Callable[[], list[dict[str, Any]]]] = None,
    ) -> None:
        self.target = target
        self.python = python or this_python()
        self.system = {host_platform.LINUX: "linux", host_platform.MACOS: "macos",
                       host_platform.WINDOWS: "windows"}.get(target.os)
        arch = target.arch or ""
        self.processor = PROCESSORS.get(arch, arch if arch in ("x86_64", "aarch64") else None)
        self.sets = sets
        self.macos = macos or macos_version
        self.cards = cards or nvidia_cards
        self.amd_cards = amd_cards or rocm_sets.amd_cards
        self.glibc = glibc or machine_glibc
        self.run = run or host_platform.run_command
        self.interpreter = interpreter or sys.executable
        self.environ = environ
        #: The packages each version's set pins here, by (version, accelerator), read once: the sets
        #: ship with the agent and do not change while it runs (`packages_of`).
        self._packages: dict[tuple[str, Optional[str]], Optional[frozenset[str]]] = {}

    def program(self, version_dir: Path) -> Path:
        return program_in(version_dir)

    # --- versions ---

    def _carried(self) -> list[PytorchSet]:
        return [s for s in (load_sets() if self.sets is None else self.sets) if s.system in INSTALLED_ON]

    def _mine(self) -> list[PytorchSet]:
        return sets_for(self.python, self.system or "", self.processor or "", self._carried())

    def _refuse_the_machine(self) -> None:
        """This release's sets are for Apple-silicon Macs and Linux on x86_64 and aarch64: anywhere
        else, said so — never a set of another system's tried."""
        carried = sorted({f"{s.system} {s.platform}" for s in self._carried()})
        here = f"{self.system or self.target.os} {self.processor or self.target.arch or 'this processor'}"
        if here not in carried:
            later = ": Windows with an NVIDIA card comes later" if self.system == "windows" else ""
            raise _installs().InstallRefused(
                f"the agent installs the pytorch engine on {', '.join(carried) or 'no machine'} in this release, "
                f"not on {here}{later}"
            )

    def _no_set(self, version: Optional[str]) -> str:
        here = f"Python {self.python} on {self.system} {self.processor}"
        carried = self._carried()
        if version is not None and not any(s.version == version for s in carried):
            return f"PyTorch {version} is not a version this agent carries a locked set for"
        if version is not None:
            return f"PyTorch {version} has no locked set for {here}"
        pythons = sorted({s.python for s in carried})
        return f"this agent carries no PyTorch set for {here}: its sets are for Python {', '.join(pythons) or 'none'}"

    @staticmethod
    def _release(version: str) -> Any:
        return _installs().Release(version=version, tag=f"v{version}", assets=())

    def latest_here(self) -> Optional[str]:
        """The newest version this agent carries a set for here, known without asking anyone (D240)."""
        try:
            self._refuse_the_machine()
        except _installs().InstallRefused:
            return None
        found = self._mine()
        return found[0].version if found else None

    def packages_of(self, version: str, accelerator: Optional[str] = None) -> Optional[frozenset[str]]:
        """The packages `version`'s set for this machine pins — its `accelerator`'s set where one is
        named (`mps`, `cuda`, `rocm`) — or None where this agent carries no such set here
        (D367)."""
        key = (version, accelerator)
        if key not in self._packages:
            found = [s for s in self._mine() if s.version == version
                     and (accelerator is None or s.accelerator == accelerator)]
            self._packages[key] = found[0].packages if found else None
        return self._packages[key]

    async def latest(self, http: httpx.AsyncClient) -> Any:
        self._refuse_the_machine()
        found = self._mine()
        if not found:
            raise _installs().InstallRefused(self._no_set(None))
        return self._release(found[0].version)

    async def release(self, http: httpx.AsyncClient, version: str) -> Any:
        installs = _installs()
        if not installs.VERSION.fullmatch(version):
            raise installs.InstallRefused(f"{version!r} is not a version")
        self._refuse_the_machine()
        if not any(s.version == version for s in self._mine()):
            raise installs.InstallRefused(self._no_set(version))
        return self._release(version)

    async def card_choice(self, locked: PytorchSet) -> CardChoice:
        """The card a CUDA set's server would run on here, by the set's floors (D294) — or, for a ROCm
        set, the AMD cards it runs on, by their LLVM targets (D335)."""
        if locked.accelerator == "rocm":
            return choose_amd_card(await asyncio.to_thread(self.amd_cards), locked.targets())
        cards = await asyncio.to_thread(self.cards)
        environ = os.environ if self.environ is None else self.environ
        return choose_card(cards, environ, floor=locked.floor() or MIN_CAPABILITY, driver_floor=locked.driver_floor)

    async def reasons_against(self, locked: PytorchSet) -> list[str]:
        """Every reason this machine cannot run a Linux set, in words — none where it can: its C
        library, and an NVIDIA card at the set's compute capability with a driver at its floor — or,
        for a ROCm set, an AMD card of an LLVM target it has AMD's libraries for — one is enough. A
        Mac set has none of these to check; a set that does not say what to check is refused. An AMD
        card's driver is not judged here: AMD numbers its driver apart from its ROCm, and the check of
        the installed set, which runs a kernel on the card, proves the two work together
        (D335)."""
        missing = locked.missing()
        if missing:
            return [f"its set says no {', '.join(missing)}, so the machine cannot be checked before it is installed"]
        reasons: list[str] = []
        if locked.system == "linux":
            have = self.glibc()
            if have is None:
                reasons.append(f"its wheels need glibc {locked.glibc} or later, and this machine's C library is not glibc")
            elif (driver_key(have) or ()) < (driver_key(locked.glibc) or ()):
                reasons.append(f"its wheels need glibc {locked.glibc} or later, and this machine has {have}")
        if locked.accelerator in ("cuda", "rocm"):
            reasons += (await self.card_choice(locked)).reasons()
        return reasons

    async def choose(self, version: str) -> PytorchSet:
        """The set this machine takes for `version`, or why none — said before anything is fetched. Of
        a version's sets for this machine, the first it can run, in the order of `ACCELERATORS`: on
        Linux the CUDA set where an NVIDIA card runs it, else the ROCm set where an AMD card does."""
        candidates = [s for s in self._mine() if s.version == version]
        if not candidates:
            raise _installs().InstallRefused(self._no_set(version))
        locked = candidates[0]
        if locked.macos is not None:
            have = self.macos()
            if have is not None and (driver_key(have) or ()) < (driver_key(locked.macos) or ()):
                raise _installs().InstallRefused(
                    f"PyTorch {version}'s wheels need macOS {locked.macos} or later, and this Mac runs {have}")
        said: list[str] = []
        for locked in candidates:
            reasons = await self.reasons_against(locked)
            if not reasons:
                return locked
            named = {"cuda": "its CUDA set (NVIDIA's cards)", "rocm": "its ROCm set (AMD's cards)"}
            said.append("; ".join(reasons) if len(candidates) == 1
                        else f"{named.get(locked.accelerator, locked.accelerator)}: {'; '.join(reasons)}")
        # `gpm-agent prerequisites` checks a machine for the CUDA set alone (an NVIDIA card and its
        # driver): advised only where that set is one of those refused, and said so beside a ROCm set.
        kinds = {locked.accelerator for locked in candidates}
        advice = ("" if "cuda" not in kinds and "mps" not in kinds
                  else " — `gpm-agent prerequisites` at a terminal here says what the CUDA set needs (it does not "
                       "check an AMD card)" if "rocm" in kinds
                  else " — `gpm-agent prerequisites` at a terminal here says what the machine needs")
        raise _installs().InstallRefused(f"PyTorch {version} is not installed here: {' — and '.join(said)}{advice}")

    # --- staging a version ---

    async def stage(self, http: httpx.AsyncClient, release: Any, into: Path, progress: Any, room: Any = None) -> None:
        installs = _installs()
        refused = installs.InstallRefused
        version = release.version
        self._refuse_the_machine()
        locked = await self.choose(version)
        index = index_arguments(os.environ if self.environ is None else self.environ)
        rocm = locked.accelerator == "rocm"
        # A ROCm set: AMD's libraries for the targets of the cards it runs on, its own index beside
        # the main one (D335).
        targets = (await self.card_choice(locked)).targets if rocm else ()
        text, size = locked.requirements, locked.size_bytes
        if rocm:
            index = rocm_sets.index_with(index, locked.extra_indexes)
            text = rocm_sets.requirements_for(locked.requirements, locked.devices, targets)
            size = rocm_sets.size_for(locked.size_bytes, locked.devices, targets)
        into = Path(os.path.abspath(into))
        final = into.with_name(into.name[: -len(installs.PARTIAL)]) if into.name.endswith(installs.PARTIAL) else into
        engine_dir = into.parent
        work = engine_dir / WORK
        await asyncio.to_thread(shutil.rmtree, work, True)
        if room is not None:
            room(size * UNPACKED_MARGIN if rocm else install_need_bytes(locked), (
                f"its locked set's wheels, {installs.size_words(size)}, held while they install, "
                f"and the environment they make: up to {UNPACKED_MARGIN} times that"
            ))
        host_platform.private_dir(work, parents=True)
        log = engine_dir / "logs" / INSTALL_LOG
        host_platform.private_dir(log.parent, parents=True, exist_ok=True)
        for_cards = f" (AMD's libraries for {', '.join(targets)})" if rocm else ""
        log.write_text(f"--- gpm-agent: installing PyTorch {version}, {locked.accelerator} set{for_cards}, "
                       f"for Python {self.python} on {self.system} {self.processor}\n")
        venv = into / VENV
        try:
            progress("downloading", 0, size)
            made = await self.run(venv_argv(self.interpreter, venv), env=host_platform.program_environment({}),
                                  timeout_s=VENV_TIMEOUT_S, log=log)
            if made.code != 0:
                debian = " (python3-venv on Debian and Ubuntu)" if self.system == "linux" else ""
                raise refused(
                    f"a private Python environment for PyTorch {version} could not be made with this agent's "
                    f"Python ({_last_words(made)}): it needs Python's venv module{debian}"
                )
            requirements = into / REQUIREMENTS
            requirements.write_text(text)
            installed = await self.run(
                pip_argv(venv, requirements, index),
                env=host_platform.program_environment({"TMPDIR": str(work), "TEMP": str(work), "TMP": str(work),
                                                       **PIP_SETTINGS}),
                timeout_s=INSTALL_TIMEOUT_S, low_priority=True, log=log,
            )
            if installed.code != 0:
                if _HASH_MISMATCH in installed.output:
                    raise refused(f"a file fetched for PyTorch {version} does not match the digest its set "
                                  f"records; nothing of it is kept (the log: {log})")
                raise refused(f"installing PyTorch {version}'s set failed ({_last_words(installed)}); the log is {log}")
        finally:
            await asyncio.to_thread(shutil.rmtree, work, True)

        progress("verifying", 0, None)
        await asyncio.to_thread(server_in(into).write_bytes, server_source())
        await asyncio.to_thread(write_companions, server_in(into))
        await asyncio.to_thread((into / ACCELERATOR_FILE).write_text, locked.accelerator + "\n")
        await asyncio.to_thread(move_environment, venv, final / VENV)
        cuda = locked.accelerator == "cuda"
        # A CUDA set is checked on the card its server will run on, pinned as the server is (D295); a
        # ROCm set on the card HIP puts first, as its server runs, unpinned (D335).
        choice = await self.card_choice(locked) if cuda else CardChoice()
        unpinned = f" — {choice.unpinned}" if choice.unpinned and not choice.pinned else ""
        checked = await self.run(check_argv(venv, cuda=cuda, rocm=rocm),
                                 env=host_platform.program_environment(choice.pin()),
                                 timeout_s=CHECK_TIMEOUT_S, log=log)
        if checked.code != 0:
            raise refused(f"PyTorch {version}, installed, does not import: {_last_words(checked)}; nothing of it is kept")
        if f"torch {locked.torch}" not in checked.output:
            raise refused(f"PyTorch {version}, installed, says it is another version ({_last_words(checked)})")
        if rocm:
            self._check_rocm(version, checked.output, targets)
        if cuda:
            built_for, sees_a_card = cuda_seen(checked.output)
            if built_for is None:
                raise refused(f"PyTorch {version}, installed, is not a CUDA build (torch.version.cuda is not set); "
                              "nothing of it is kept")
            if not sees_a_card:
                raise refused(
                    f"PyTorch {version}, installed, sees no NVIDIA card (torch.cuda.is_available() is false; its CUDA "
                    f"is {built_for}): the driver does not run it, the agent's environment hides the card "
                    "(CUDA_VISIBLE_DEVICES), or the driver's library is found only through LD_LIBRARY_PATH, which "
                    "the agent does not pass on; nothing of it is kept"
                )
            found, arches, kernel = card_seen(checked.output)
            if found is None or not runs_on(arches, found):
                card = f"compute capability {found[0]}.{found[1]}" if found else "its compute capability not said"
                raise refused(
                    f"PyTorch {version}, installed, has no kernels for the card it would run on ({card}; it is built "
                    f"for {', '.join(arches) or 'no card it names'}){unpinned}; nothing of it is kept"
                )
            if kernel != "ran":
                raise refused(f"PyTorch {version}, installed, could not run a kernel on the card it would run on "
                              f"({kernel or 'nothing said'}){unpinned}; nothing of it is kept")

    def _check_rocm(self, version: str, output: str, targets: Sequence[str]) -> None:
        """What a ROCm set's check must have said (D335): a ROCm build, a card seen, the card
        HIP puts first — the one its server runs on — of a target whose libraries were installed and
        that PyTorch has kernels for, and a kernel run there. Each refusal says it in words."""
        refused = _installs().InstallRefused
        built_with, sees_a_card = rocm_sets.hip_seen(output)
        if built_with is None:
            raise refused(f"PyTorch {version}, installed, is not a ROCm build (torch.version.hip is not set); "
                          "nothing of it is kept")
        if not sees_a_card:
            raise refused(
                f"PyTorch {version}, installed, sees no AMD card (torch.cuda.is_available() is false; its HIP is "
                f"{built_with}): the amdgpu driver does not run this ROCm, the agent's environment hides the card "
                "(HIP_VISIBLE_DEVICES, ROCR_VISIBLE_DEVICES), or the agent may not open /dev/kfd and the card's "
                "render node (the render and video groups); nothing of it is kept"
            )
        target, arches, kernel = rocm_sets.target_seen(output)
        if target is None or target not in targets or target not in arches:
            first = f"LLVM target {target}" if target else "its LLVM target not said"
            raise refused(
                f"PyTorch {version}, installed, has no kernels for the card HIP puts first, which its server would "
                f"run on ({first}; AMD's libraries were installed for {', '.join(targets) or 'none'}, and its "
                f"PyTorch is built for {', '.join(arches) or 'no target it names'}) — {rocm_sets.UNPINNED}: leave "
                "the agent only the cards it runs on; nothing of it is kept"
            )
        if kernel != "ran":
            raise refused(f"PyTorch {version}, installed, could not run a kernel on the card HIP puts first "
                          f"({kernel or 'nothing said'}); nothing of it is kept")
