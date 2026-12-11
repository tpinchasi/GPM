"""What runs an ONNX build, installed from a locked set (S15, D179) — as vLLM's are (D158).

A version is a private Python environment with exactly the wheels of one set — ONNX Runtime, numpy
and Pillow, and on a Linux machine with an NVIDIA card CUDA's and cuDNN's libraries as wheels too —
and the pool's own ONNX server (`onnx_server.py`) copied beside it. Sets are generated at GPM's
release by `tools/onnx-lock` for Linux (x86_64 and aarch64), Windows (x86_64, D185) and
Apple-silicon Macs; an owner may instead give the agent a Python of their own (`engine_binary`).

The machine decides the set: the CUDA one (Linux and Windows) where an NVIDIA card's driver meets
its floor, else — on Linux on x86_64 — the ROCm one where an AMD card of an LLVM target it has
AMD's libraries for is here (D-AMD-ONNX), else the processor's. Nothing is fetched before the
machine is found able to run it.

The ROCm set is ONNX Runtime with AMD's MIGraphX execution provider, a plugin library AMD publishes
as a wheel for one ONNX Runtime release, with AMD's ROCm runtime as wheels (`rocm_sets`): so it may
be of an older ONNX Runtime than the other sets, and a machine whose AMD card runs it takes that
version as its latest.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import hashlib
import json
import logging
import os
import platform as py_platform
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import httpx

from . import onnx_server, rocm_sets
from . import platform as host_platform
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
    card_reasons,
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

_log = logging.getLogger("gpm_agent.onnx")
SETS_DIR = Path(__file__).parent / "onnx_sets"
#: The server, as copied into each version: run by that version's interpreter, isolated.
SERVER = "onnx_server.py"
#: ONNX Runtime's CUDA build runs on cards from Maxwell on (compute capability 5.2); the floor the
#: pool holds it to is Pascal's, the oldest its current CUDA still names.
MIN_CAPABILITY = (6, 0)


@dataclasses.dataclass(frozen=True)
class OnnxSet:
    onnxruntime: str
    python: str
    #: "linux", "windows" or "macos".
    system: str
    #: "x86_64" or "aarch64".
    platform: str
    #: "cuda", "rocm" or "cpu".
    accelerator: str
    requirements: str
    size_bytes: int
    glibc: Optional[str] = None
    macos: Optional[str] = None
    driver_floor: Optional[str] = None
    #: A ROCm set's (D-AMD-ONNX), as a PyTorch ROCm set's (`rocm_sets`): the ROCm runtime its wheels
    #: hold, the indexes AMD publishes them on, and AMD's libraries for each LLVM target, apart.
    rocm_runtime: Optional[str] = None
    extra_indexes: tuple[str, ...] = ()
    devices: tuple[rocm_sets.Device, ...] = ()

    def targets(self) -> tuple[str, ...]:
        return tuple(device.target for device in self.devices)

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "OnnxSet":
        def said(key: str) -> Optional[str]:
            value = data.get(key)
            return str(value) if value is not None else None

        made = cls(
            onnxruntime=str(data["onnxruntime"]), python=str(data["python"]), system=str(data["system"]),
            platform=str(data["platform"]), accelerator=str(data["accelerator"]),
            requirements=str(data["requirements"]), size_bytes=int(data["size_bytes"]),
            glibc=said("glibc"), macos=said("macos"), driver_floor=said("driver_floor"),
            rocm_runtime=said("rocm_runtime"), extra_indexes=rocm_sets.indexes_from(data.get("extra_indexes")),
            devices=rocm_sets.devices_from(data.get("devices")),
        )
        missing = rocm_sets.devices_missing(made.rocm_runtime, made.extra_indexes, made.devices) \
            if made.accelerator == "rocm" else []
        if made.accelerator == "rocm" and made.glibc is None:
            missing.append("glibc")
        if missing:
            raise ValueError(f"a rocm set that says no {', '.join(missing)} is no set: its machine could not be "
                             "checked before it is installed")
        return made


def load_sets(sets_dir: Optional[Path] = None) -> list[OnnxSet]:
    """The sets the agent carries — read as the package's resources, so they are found inside the
    archive the pool ships to the machines it rents as well as from an installed package."""
    if sets_dir is not None:
        files = sorted(Path(sets_dir).glob("*.json")) if Path(sets_dir).is_dir() else []
        return [OnnxSet.from_json(json.loads(path.read_text())) for path in files]
    from importlib import resources

    folder = resources.files("gpm_agent").joinpath("onnx_sets")
    if not folder.is_dir():
        return []
    entries = sorted((e for e in folder.iterdir() if e.name.endswith(".json")), key=lambda e: e.name)
    return [OnnxSet.from_json(json.loads(entry.read_text())) for entry in entries]


def server_source() -> bytes:
    """The pool's own server, as this package carries it — from an archive too."""
    from importlib import resources

    return resources.files("gpm_agent").joinpath(SERVER).read_bytes()


def program_in(version_dir: Path) -> Path:
    """A version's interpreter: the server is run by it, never by the agent's."""
    return venv_python(Path(version_dir) / VENV)


def server_in(version_dir: Path) -> Path:
    return Path(version_dir) / SERVER


def made_current(path: Path, source: bytes) -> str:
    """A server file copied into an installed version, made the same as the one this agent carries
    (D221): rewritten whole — a new file moved over the old — where it differs, so an agent's
    upgrade reaches the server it starts and not only versions installed after it. The digest of
    what is there now."""
    if not path.is_file() or path.read_bytes() != source:
        draft = path.with_name(path.name + ".new")
        draft.write_bytes(source)
        os.replace(draft, path)
    return hashlib.sha256(source).hexdigest()


def server_argv(python: str, server: str, port: int, plan: Path) -> list[str]:
    """How the server is started — a fixed argument list, never a shell line: an interpreter (the
    installed version's, or the owner's `engine_binary`), isolated, running the pool's own server
    file, on loopback at the agent's port, with the agent's own plan file."""
    return [str(python), "-I", str(server), "--port", str(int(port)), "--plan", str(plan)]


#: The provider a ROCm set runs builds with, as ONNX Runtime names it (D-AMD-ONNX).
AMD_PROVIDER = onnx_server.AMD_PROVIDER
#: A ROCm set's second check, run apart from the first so that a provider that breaks its process
#: breaks only this check: the server's own code (`onnx_server.amd_device`, from the server file
#: copied into the version, whose directory is its one argument) registers AMD's provider from its
#: wheel and runs a session of one small graph on the first card it finds. Fixed text: nothing in it
#: comes from the pool.
ROCM_CHECK = (
    "import sys; sys.path.insert(0, sys.argv[1])"
    "\nimport onnxruntime, onnx_server"
    "\ndevice, why = onnx_server.amd_device(onnxruntime)"
    "\nprint('amd provider', 'ran' if device is not None else (why or 'not installed'))"
)
#: Which set an installed version was made from — `cuda`, `rocm` or `cpu` — so the installer can
#: tell a move to a card's set from a downgrade (`OnnxRuntimeSource.moves_up_to`).
ACCELERATOR_FILE = "accelerator"


def check_argv(venv: Path, *, provider_in: Optional[Path] = None) -> list[str]:
    """The check of an installed version: it imports what the server imports and says its version —
    or, with `provider_in`, a ROCm set's check of AMD's provider (`ROCM_CHECK`), with the server
    copied into that version directory."""
    if provider_in is not None:
        return [str(venv_python(venv)), "-I", "-c", ROCM_CHECK, str(provider_in)]
    return [str(venv_python(venv)), "-I", "-c",
            "import numpy, PIL, onnxruntime; print('onnxruntime', onnxruntime.__version__)"]


def provider_said(output: str) -> Optional[str]:
    """What a ROCm set's provider check said: "ran", why not, or None where it said nothing."""
    found = [line for line in output.splitlines() if line.startswith("amd provider ")]
    return found[-1][len("amd provider "):].strip() or None if found else None


def accelerator_in(version_dir: Path) -> Optional[str]:
    """Which set an installed version was made from (`ACCELERATOR_FILE`), or None where it does not
    say — a version installed before the file was written."""
    try:
        said = (Path(version_dir) / ACCELERATOR_FILE).read_text().strip()
    except (OSError, UnicodeDecodeError):
        return None
    return said if said in ("cuda", "rocm", "cpu") else None


def _installs() -> Any:
    from . import installs

    return installs


def macos_version() -> Optional[str]:
    found = py_platform.mac_ver()[0]
    return found or None


class OnnxRuntimeSource:
    """ONNX Runtime's versions made into version directories, from the sets the agent carries."""

    engine = "onnx"
    #: Each wheel is checked against the digest its set records, and only that.
    signature = "not checked"

    def __init__(
        self,
        target: Any,
        *,
        python: Optional[str] = None,
        sets: Optional[Sequence[OnnxSet]] = None,
        cards: Optional[Callable[[], Optional[list[dict[str, Any]]]]] = None,
        glibc: Optional[Callable[[], Optional[str]]] = None,
        macos: Optional[Callable[[], Optional[str]]] = None,
        run: Optional[Any] = None,
        interpreter: Optional[str] = None,
        environ: Optional[Mapping[str, str]] = None,
        amd_cards: Optional[Callable[[], list[dict[str, Any]]]] = None,
        rented: bool = False,
    ) -> None:
        self.target = target
        #: Whether this machine is one the pool rents (D63's heartbeat file is set): there a ROCm set
        #: whose provider runs no session on the card is refused, not kept on the processor (D-AMD-ONNX).
        self.rented = rented
        self.python = python or this_python()
        self.system = {host_platform.LINUX: "linux", host_platform.MACOS: "macos",
                       host_platform.WINDOWS: "windows"}.get(target.os)
        arch = target.arch or ""
        self.processor = PROCESSORS.get(arch, arch if arch in ("x86_64", "aarch64") else None)
        self.sets = sets
        self.cards = cards or nvidia_cards
        self.amd_cards = amd_cards or rocm_sets.amd_cards
        self.glibc = glibc or machine_glibc
        self.macos = macos or macos_version
        self.run = run or host_platform.run_command
        self.interpreter = interpreter or sys.executable
        self.environ = environ
        #: `card_version` as last read, in a thread — by `latest`, or `read_before_comparing` — what
        #: `moves_up_to` answers by; it never reads the cards itself, as it is asked on the event loop.
        self._card_read: Optional[tuple[Optional[str]]] = None

    def program(self, version_dir: Path) -> Path:
        return program_in(version_dir)

    # --- versions ---

    def _carried(self) -> list[OnnxSet]:
        return list(load_sets() if self.sets is None else self.sets)

    def _mine(self) -> list[OnnxSet]:
        version_key = _installs().version_key
        chosen = [s for s in self._carried()
                  if s.python == self.python and s.system == self.system and s.platform == self.processor]
        return sorted(chosen, key=lambda s: version_key(s.onnxruntime), reverse=True)

    def _refuse_the_machine(self) -> None:
        refused = _installs().InstallRefused
        if self.system is None:
            raise refused(
                "the agent installs ONNX Runtime on Linux, Windows and Apple-silicon Macs; on this machine, give it a "
                "Python with onnxruntime, numpy and pillow installed (`engine_binary`)"
            )
        if self.processor is None:
            raise refused(f"ONNX Runtime's sets the agent carries are for x86_64 and aarch64, not {self.target.arch}")

    def _no_set(self, version: Optional[str]) -> str:
        here = f"Python {self.python} on {self.system} {self.processor}"
        carried = self._carried()
        if version is not None and not any(s.onnxruntime == version for s in carried):
            return f"ONNX Runtime {version} is not a version this agent carries a locked set for"
        if version is not None:
            return f"ONNX Runtime {version} has no locked set for {here}"
        pythons = sorted({s.python for s in carried})
        return f"this agent carries no ONNX Runtime set for {here}: its sets are for Python {', '.join(pythons) or 'none'}"

    @staticmethod
    def _release(version: str) -> Any:
        return _installs().Release(version=version, tag=f"v{version}", assets=())

    async def latest(self, http: httpx.AsyncClient) -> Any:
        """The newest version this agent carries a set for here — or the version of the ROCm set an AMD
        card here runs (`card_version`)."""
        self._refuse_the_machine()
        found = self._mine()
        if not found:
            raise _installs().InstallRefused(self._no_set(None))
        return self._release(await asyncio.to_thread(self.card_version) or found[0].onnxruntime)

    def card_version(self) -> Optional[str]:
        """Where the newest version has no ROCm set and no NVIDIA card here runs its CUDA set, the
        newest version whose ROCm set an AMD card here runs (D-AMD-ONNX) — else None. AMD's provider
        is built for one ONNX Runtime release, so the ROCm set may be older than the processor's: on
        such a machine the processor's set is held to the ROCm set's version (the set holds ONNX
        Runtime itself, which serves on the processor where AMD's provider does not run)."""
        found = self._mine()
        self._card_read = (None,)
        if not found:
            return None
        newest = found[0].onnxruntime
        rocm = [s for s in found if s.accelerator == "rocm"]
        if not rocm or rocm[0].onnxruntime == newest:
            return None
        cuda = [s for s in found if s.onnxruntime == newest and s.accelerator == "cuda"]
        cards = self.cards() if cuda else None
        amd = self.amd_cards()
        if (cuda and not self._reasons_against(cuda[0], cards, amd)) or self._reasons_against(rocm[0], cards, amd):
            return None
        self._card_read = (rocm[0].onnxruntime,)
        return rocm[0].onnxruntime

    def moves_up_to(self, version: str, running_dir: Path) -> bool:
        """Whether `version` is a move up from the install in `running_dir` though its number is lower
        (D-AMD-ONNX): the version whose ROCm set this machine's AMD card runs (`card_version`), over an
        install of the processor's set — or one from before installs said their set, which on such a
        machine, with no NVIDIA card running the newest CUDA set, is taken as the processor's. Never
        over a card's set: a ROCm install is not replaced by another ROCm install of a lower number."""
        if self._card_read is None or accelerator_in(running_dir) not in ("cpu", None):
            return False  # not read yet (`read_before_comparing`): by number
        return version == self._card_read[0]

    async def read_before_comparing(self) -> None:
        """Read `card_version` once, in a thread, before the installer compares versions on the event
        loop (`moves_up_to`): the card tools it runs may take seconds."""
        if self._card_read is None:
            await asyncio.to_thread(self.card_version)

    async def release(self, http: httpx.AsyncClient, version: str) -> Any:
        installs = _installs()
        if not installs.VERSION.fullmatch(version):
            raise installs.InstallRefused(f"{version!r} is not a version")
        self._refuse_the_machine()
        if not any(s.onnxruntime == version for s in self._mine()):
            raise installs.InstallRefused(self._no_set(version))
        return self._release(version)

    # --- which set, on this machine ---

    def _reasons_against(self, locked: OnnxSet, cards: Optional[list[dict[str, Any]]],
                         amd: Optional[list[dict[str, Any]]] = None) -> list[str]:
        reasons: list[str] = []
        if locked.glibc is not None:
            have = self.glibc()
            if have is None:
                reasons.append(f"its wheels need glibc {locked.glibc} or later, and this machine's C library is not glibc")
            elif (driver_key(have) or ()) < (driver_key(locked.glibc) or ()):
                reasons.append(f"its wheels need glibc {locked.glibc} or later, and this machine has {have}")
        if locked.macos is not None:
            have = self.macos()
            if have is not None and (driver_key(have) or ()) < (driver_key(locked.macos) or ()):
                reasons.append(f"its wheels need macOS {locked.macos} or later, and this Mac runs {have}")
        if locked.accelerator == "cuda":
            if cards is None:
                reasons.append("nvidia-smi does not answer here: no NVIDIA card, or no driver for one")
            else:
                reasons += card_reasons(cards, minimum=MIN_CAPABILITY, driver_floor=locked.driver_floor or "",
                                        needs="ONNX Runtime's CUDA")
        if locked.accelerator == "rocm":
            # An AMD card of a target the set has AMD's libraries for; its driver is proved by the
            # installed set's check, which finds the card through AMD's provider (D-AMD-ONNX).
            reasons += rocm_sets.choose_amd_cards(amd, locked.targets()).reasons("ONNX Runtime's ROCm set")
        return reasons

    async def choose(self, version: str) -> tuple[OnnxSet, list[str]]:
        """The set this machine takes for `version` — CUDA's where it can run it, else ROCm's where it can
        (D-AMD-ONNX), else the processor's — and why not a card's."""
        candidates = [s for s in self._mine() if s.onnxruntime == version]
        if not candidates:
            raise _installs().InstallRefused(self._no_set(version))
        cards = await asyncio.to_thread(self.cards) if any(s.accelerator == "cuda" for s in candidates) else None
        amd = await asyncio.to_thread(self.amd_cards) if any(s.accelerator == "rocm" for s in candidates) else None
        not_cuda: list[str] = []
        order = {"cuda": 0, "rocm": 1}
        for locked in sorted(candidates, key=lambda s: order.get(s.accelerator, len(order))):
            reasons = self._reasons_against(locked, cards, amd)
            if not reasons:
                return locked, not_cuda
            if locked.accelerator in order:
                not_cuda += reasons
                continue
            raise _installs().InstallRefused(f"ONNX Runtime {version} is not installed here: {'; '.join(reasons)}")
        raise _installs().InstallRefused(f"ONNX Runtime {version} has no set this machine can run: {'; '.join(not_cuda)}")

    # --- staging a version ---

    async def stage(self, http: httpx.AsyncClient, release: Any, into: Path, progress: Any, room: Any = None) -> None:
        installs = _installs()
        refused = installs.InstallRefused
        version = release.version
        self._refuse_the_machine()
        locked, not_cuda = await self.choose(version)
        index = index_arguments(os.environ if self.environ is None else self.environ)
        rocm = locked.accelerator == "rocm"
        text, size = locked.requirements, locked.size_bytes
        if rocm:
            # AMD's libraries for the targets of the cards here it runs on, from AMD's indexes beside the
            # main one (D-AMD-ONNX).
            targets = rocm_sets.choose_amd_cards(await asyncio.to_thread(self.amd_cards), locked.targets()).targets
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
        said = f" (not a card's: {'; '.join(not_cuda)})" if not_cuda else ""
        log.write_text(f"--- gpm-agent: installing ONNX Runtime {version}, {locked.accelerator} set, "
                       f"for Python {self.python} on {self.system} {self.processor}{said}\n")
        venv = into / VENV
        try:
            progress("downloading", 0, size)
            made = await self.run(venv_argv(self.interpreter, venv), env=host_platform.program_environment({}),
                                  timeout_s=VENV_TIMEOUT_S, log=log)
            if made.code != 0:
                raise refused(
                    f"a private Python environment for ONNX Runtime {version} could not be made with this agent's "
                    f"Python ({_last_words(made)}): it needs Python's venv module (python3-venv on Debian and Ubuntu)"
                )
            requirements = into / REQUIREMENTS
            requirements.write_text(text)
            installed = await self.run(
                pip_argv(venv, requirements, index),
                # Where pip unpacks: the work directory, by every name a system reads it by.
                env=host_platform.program_environment({"TMPDIR": str(work), "TEMP": str(work), "TMP": str(work),
                                                       **PIP_SETTINGS}),
                timeout_s=INSTALL_TIMEOUT_S, low_priority=True, log=log,
            )
            if installed.code != 0:
                if _HASH_MISMATCH in installed.output:
                    raise refused(f"a file fetched for ONNX Runtime {version} does not match the digest its set "
                                  f"records; nothing of it is kept (the log: {log})")
                raise refused(f"installing ONNX Runtime {version}'s set failed ({_last_words(installed)}); the log is {log}")
        finally:
            await asyncio.to_thread(shutil.rmtree, work, True)

        progress("verifying", 0, None)
        await asyncio.to_thread(server_in(into).write_bytes, server_source())
        await asyncio.to_thread((into / ACCELERATOR_FILE).write_text, locked.accelerator + "\n")
        await asyncio.to_thread(move_environment, venv, final / VENV)
        checked = await self.run(check_argv(venv), env=host_platform.program_environment({}),
                                 timeout_s=CHECK_TIMEOUT_S, log=log)
        if checked.code != 0:
            raise refused(f"ONNX Runtime {version}, installed, does not import: {_last_words(checked)}; nothing of it is kept")
        if f"onnxruntime {version}" not in checked.output:
            raise refused(f"ONNX Runtime {version}, installed, says it is another version ({_last_words(checked)})")
        if rocm:
            await self._prove_amd_provider(version, venv, into, log, refused)

    async def _prove_amd_provider(self, version: str, venv: Path, into: Path, log: Path, refused: Any) -> None:
        """A ROCm set's provider check (`ROCM_CHECK`): where it ran a session on the card, the version
        says so beside its server (`onnx_server.AMD_PROVED`), which then serves on AMD's provider. Where
        it did not — the amdgpu driver, the card's device files, or the provider itself — on a machine
        the pool rents the install is refused, so the pool releases a machine whose card would bill
        while it served from the processor (D303, D81); on any other, the version is kept all the same
        and serves on the processor, as the processor's set would: ONNX Runtime, which imported, is in
        it (D-AMD-ONNX). Said in the install log and the agent's own."""
        checked = await self.run(check_argv(venv, provider_in=into), env=host_platform.program_environment({}),
                                 timeout_s=CHECK_TIMEOUT_S, log=log)
        said = provider_said(checked.output) if checked.code == 0 else None
        if said == "ran":
            await asyncio.to_thread((into / onnx_server.AMD_PROVED).write_text, AMD_PROVIDER + "\n")
            return
        why = said or f"the check ended with {checked.code}: {_last_words(checked)}"
        if self.rented:
            raise refused(f"ONNX Runtime {version}, installed, could not run a session on the AMD card with AMD's "
                          f"{AMD_PROVIDER} ({why}): on a machine the pool rents it would serve from the processor at "
                          f"the card's price, so nothing of it is kept; the log is {log}")
        note = (f"ONNX Runtime {version} is kept, and serves on the processor: AMD's {AMD_PROVIDER} did not run a "
                f"session on the card ({why}) — the amdgpu driver, the agent's access to /dev/kfd and the card's "
                "render node, or the provider; a version installed after that is fixed tries it again")
        _log.warning("%s", note)
        with contextlib.suppress(OSError):
            with open(log, "a", encoding="utf-8") as handle:
                handle.write(f"--- gpm-agent: {note}\n")
