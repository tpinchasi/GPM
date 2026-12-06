"""What runs a `pytorch` build, installed from a locked set (D216 (1), D218) — as ONNX Runtime's is
(D179) and vLLM's (D158).

A version is a private Python environment with exactly the wheels of one set — PyTorch, the
libraries the tasks load with (diffusers, transformers, safetensors, accelerate) and what their
classes need (scipy, sentencepiece, protobuf, Pillow, torchvision), never `kernels`, `bitsandbytes`, a quantiser
or `peft` — and the pool's own server (`pytorch_server.py`) copied beside it. Sets are generated at
GPM's release by `tools/pytorch-lock`: for Apple-silicon Macs (PyTorch's Metal backend, MPS), and
for Linux on x86_64 and aarch64 with an NVIDIA card (CUDA 13, its libraries as wheels too), the
same libraries at the same versions as the Mac's (D2xx). This release installs the Mac's only
(`INSTALLED_ON`). An owner may instead give the agent a Python of their own (`engine_binary`) with
those libraries in it.

A version is named by its PyTorch version, or that and a fourth number where its set was revised after
a release carried it (D240). Nothing is fetched before the machine is found able to
run it, from one index only (`--index-url`), every wheel checked against its digest.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import httpx

from . import platform as host_platform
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
    driver_key,
    index_arguments,
    move_environment,
    pip_argv,
    this_python,
    venv_argv,
    venv_python,
)

SETS_DIR = Path(__file__).parent / "pytorch_sets"
#: The systems the agent installs PyTorch on: a set for any other is never taken. The sets carried
#: for Linux are not yet installed: that waits for the checks of a machine's glibc, NVIDIA card
#: and driver before anything is fetched.
INSTALLED_ON = frozenset({"macos"})
#: The server, as copied into each version: run by that version's interpreter, isolated.
SERVER = "pytorch_server.py"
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


@dataclasses.dataclass(frozen=True)
class PytorchSet:
    torch: str
    python: str
    #: "macos" or "linux".
    system: str
    #: "aarch64" on a Mac; "x86_64" or "aarch64" on Linux.
    platform: str
    #: "mps" on a Mac, "cuda" on Linux.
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
    #: holds (D2xx). None on a Mac set, and in a set written before they were.
    glibc: Optional[str] = None
    driver_floor: Optional[str] = None
    cuda_runtime: Optional[str] = None

    @property
    def version(self) -> str:
        return self.release or self.torch

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "PytorchSet":
        def said(key: str) -> Optional[str]:
            value = data.get(key)
            return str(value) if value is not None else None

        return cls(
            torch=str(data["torch"]), python=str(data["python"]), system=str(data["system"]),
            platform=str(data["platform"]), accelerator=str(data["accelerator"]),
            requirements=str(data["requirements"]), size_bytes=int(data["size_bytes"]),
            macos=said("macos"), release=_release_of(data),
            glibc=said("glibc"), driver_floor=said("driver_floor"), cuda_runtime=said("cuda_runtime"),
        )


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


def check_argv(venv: Path) -> list[str]:
    return [str(venv_python(venv)), "-I", "-c", f"{IMPORTS_TORCHVISION}; print('torch', torch.__version__)"]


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
        run: Optional[Any] = None,
        interpreter: Optional[str] = None,
        environ: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.target = target
        self.python = python or this_python()
        self.system = {host_platform.LINUX: "linux", host_platform.MACOS: "macos",
                       host_platform.WINDOWS: "windows"}.get(target.os)
        arch = target.arch or ""
        self.processor = PROCESSORS.get(arch, arch if arch in ("x86_64", "aarch64") else None)
        self.sets = sets
        self.macos = macos or macos_version
        self.run = run or host_platform.run_command
        self.interpreter = interpreter or sys.executable
        self.environ = environ

    def program(self, version_dir: Path) -> Path:
        return program_in(version_dir)

    # --- versions ---

    def _carried(self) -> list[PytorchSet]:
        return [s for s in (load_sets() if self.sets is None else self.sets) if s.system in INSTALLED_ON]

    def _mine(self) -> list[PytorchSet]:
        version_key = _installs().version_key
        chosen = [s for s in self._carried()
                  if s.python == self.python and s.system == self.system and s.platform == self.processor]
        return sorted(chosen, key=lambda s: version_key(s.version), reverse=True)

    def _refuse_the_machine(self) -> None:
        """This release's sets are for Apple-silicon Macs: anywhere else, said so — never a set of
        another system's tried."""
        carried = sorted({f"{s.system} {s.platform}" for s in self._carried()})
        here = f"{self.system or self.target.os} {self.processor or self.target.arch or 'this processor'}"
        if here not in carried:
            raise _installs().InstallRefused(
                f"the agent installs the pytorch engine on {', '.join(carried) or 'no machine'} in this release, "
                f"not on {here}: Linux and Windows with an NVIDIA card come later"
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

    async def choose(self, version: str) -> PytorchSet:
        """The set this machine takes for `version`, or why none."""
        candidates = [s for s in self._mine() if s.version == version]
        if not candidates:
            raise _installs().InstallRefused(self._no_set(version))
        locked = candidates[0]
        if locked.macos is not None:
            have = self.macos()
            if have is not None and (driver_key(have) or ()) < (driver_key(locked.macos) or ()):
                raise _installs().InstallRefused(
                    f"PyTorch {version}'s wheels need macOS {locked.macos} or later, and this Mac runs {have}")
        return locked

    # --- staging a version ---

    async def stage(self, http: httpx.AsyncClient, release: Any, into: Path, progress: Any, room: Any = None) -> None:
        installs = _installs()
        refused = installs.InstallRefused
        version = release.version
        self._refuse_the_machine()
        locked = await self.choose(version)
        index = index_arguments(os.environ if self.environ is None else self.environ)
        into = Path(os.path.abspath(into))
        final = into.with_name(into.name[: -len(installs.PARTIAL)]) if into.name.endswith(installs.PARTIAL) else into
        engine_dir = into.parent
        work = engine_dir / WORK
        await asyncio.to_thread(shutil.rmtree, work, True)
        if room is not None:
            room(locked.size_bytes * UNPACKED_MARGIN, (
                f"its locked set's wheels, {installs.size_words(locked.size_bytes)}, held while they install, "
                f"and the environment they make: up to {UNPACKED_MARGIN} times that"
            ))
        host_platform.private_dir(work, parents=True)
        log = engine_dir / "logs" / INSTALL_LOG
        host_platform.private_dir(log.parent, parents=True, exist_ok=True)
        log.write_text(f"--- gpm-agent: installing PyTorch {version}, {locked.accelerator} set, "
                       f"for Python {self.python} on {self.system} {self.processor}\n")
        venv = into / VENV
        try:
            progress("downloading", 0, locked.size_bytes)
            made = await self.run(venv_argv(self.interpreter, venv), env=host_platform.program_environment({}),
                                  timeout_s=VENV_TIMEOUT_S, log=log)
            if made.code != 0:
                raise refused(
                    f"a private Python environment for PyTorch {version} could not be made with this agent's "
                    f"Python ({_last_words(made)}): it needs Python's venv module"
                )
            requirements = into / REQUIREMENTS
            requirements.write_text(locked.requirements)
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
        await asyncio.to_thread(move_environment, venv, final / VENV)
        checked = await self.run(check_argv(venv), env=host_platform.program_environment({}),
                                 timeout_s=CHECK_TIMEOUT_S, log=log)
        if checked.code != 0:
            raise refused(f"PyTorch {version}, installed, does not import: {_last_words(checked)}; nothing of it is kept")
        if f"torch {locked.torch}" not in checked.output:
            raise refused(f"PyTorch {version}, installed, says it is another version ({_last_words(checked)})")
