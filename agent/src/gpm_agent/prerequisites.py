"""What only the machine's owner can install: `gpm-agent init --prerequisites`.

docs/spec/host-agent.md §2.3, D154. A few things an engine needs come from the system's package
manager, and some of those need administrator rights — which the agent never asks for itself. So
they are installed once, here, at a terminal, by the person who owns the machine:

- **ffmpeg**, for whisper.cpp's server, which hands it every recording that is not WAV
  (`--convert`). Homebrew on macOS; apt or dnf on Linux, through `sudo`; winget on Windows, for
  this user only.
- **A compiler**, where this agent builds whisper.cpp from source (D152): on macOS Xcode's
  command-line tools — whose installer is a dialog, so it is only named; on Linux a C++ compiler,
  `make` and `cmake`, through `sudo`. Windows takes whisper.cpp's own builds and needs none.
- **For vLLM**, where this agent installs it (D157, Linux only): Python's `venv` for the agent's
  own interpreter, which makes each version's environment (`python3.<minor>-venv` on Debian and
  Ubuntu, looked at again once installed); a locked set for that Python and the machine's
  processor; a glibc as new as the newest set's wheels need; NVIDIA cards of compute capability
  7.5 or higher; and an NVIDIA driver at the newest set's floor. All but the first are never
  installed here — a set comes with a release of the agent, glibc with a newer release of the
  distribution, a card is hardware, and a driver is the owner's to choose and install, with a
  restart — only said, with what is needed: the same reasons the installer refuses a version
  for, so the command it names says why.
- **For PyTorch on Linux**, where this agent installs it (D294): the same five — Python's `venv`, a
  locked set for the agent's Python and the processor, the glibc and the NVIDIA driver the newest
  set needs, and an NVIDIA card at the compute capability its PyTorch has kernels for (the set's:
  7.5 on x86_64, 8.0 on aarch64) — one such card is enough — the first installed, the rest said. A
  Mac needs none of them.

What is already there is found first and left alone. `sudo` runs only when the owner said
`--admin` at a terminal, where it asks for the password itself; otherwise the exact command is
printed for the owner to run. Every command is an argument list written here, run through
`startup.run_command` — never a shell, never a script fetched from anywhere.
"""

from __future__ import annotations

import dataclasses
import os
import platform
import tempfile
from pathlib import Path
from typing import Any, ClassVar, Optional, Sequence

from . import pytorch_install, vllm_install
from .pytorch_install import PytorchSet
from .startup import Machine, shown
from .vllm_install import LockedSet

#: The engine that needs ffmpeg and, when this agent installs it, a compiler.
NEEDS_FFMPEG = frozenset({"whisper-cpp"})
BUILT_FROM_SOURCE = frozenset({"whisper-cpp"})
#: The engines installed into a Python environment of their own, from a locked set with CUDA's
#: wheels on Linux (D157, D158, D294) — each with the need that names its set.
IN_AN_ENVIRONMENT = {"vllm": "vllm set", "pytorch": "pytorch set"}
#: What only a release of the agent, or the machine's owner, can change: said, never installed.
NEVER_INSTALLED = frozenset({"linux", "vllm set", "pytorch set", "glibc", "nvidia card", "nvidia driver"})

#: winget's name for the ffmpeg build it carries — Gyan Doshi's, the one ffmpeg's own download
#: page points Windows users to — installed for this user, without administrator rights.
WINGET_FFMPEG = [
    "install", "--id", "Gyan.FFmpeg", "-e", "--scope", "user",
    "--accept-package-agreements", "--accept-source-agreements",
]

#: Each Linux package manager's names for what is needed. The build (`whisper_build`) runs `c++`,
#: `make` and `cmake` — cmake from PyPI where the machine has none, in a private environment made
#: with Python's `venv`, which Debian and Ubuntu ship apart from Python itself (`python3-venv`).
#: vLLM's environments are made with the agent's own interpreter, whose `venv` is the package of
#: its own minor version (`python3.12-venv`; `python3-venv` is the default python3's, which may be
#: another, and is named only where the agent's version is not known) — `packages`. Fedora's
#: Python carries `venv` and the pip wheel it installs, so dnf has nothing to name for it: a
#: Python without them there is not the system's, and is said as such.
LINUX_PACKAGES = {
    "apt-get": {"ffmpeg": ["ffmpeg"], "compiler": ["g++", "make", "cmake", "python3-venv"], "venv": ["python3-venv"]},
    "dnf": {"ffmpeg": ["ffmpeg"], "compiler": ["gcc-c++", "make", "cmake"]},
}

#: `nvidia-smi`'s answer with the driver's version, one line a card.
NVIDIA_DRIVER = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]

#: The programs the build runs, each looked for by the name it runs it by.
BUILD_PROGRAMS = ("c++", "make", "cmake")

#: What each need is called, for the owner.
TITLES = {
    "ffmpeg": "ffmpeg",
    "command-line tools": "Xcode's command-line tools",
    "compiler": "a C++ compiler (c++), make and cmake",
    "venv": "Python's venv module, for the agent's own Python",
    "vllm set": "a vLLM set for the agent's Python and this processor",
    "pytorch set": "a PyTorch set for the agent's Python and this processor",
    "glibc": "a C library (glibc) as new as vLLM's wheels need",
    "nvidia card": f"NVIDIA cards vLLM runs on (compute capability {'.'.join(map(str, vllm_install.MIN_CAPABILITY))} or higher)",
    "nvidia driver": "an NVIDIA driver new enough for vLLM's CUDA",
    "linux": "Linux, for vLLM",
}
#: What a need is called for an engine whose words differ from vLLM's.
ENGINE_TITLES = {
    "pytorch": {
        "glibc": "a C library (glibc) as new as PyTorch's wheels need",
        "nvidia card": "an NVIDIA card PyTorch's CUDA runs on (compute capability 7.5 or higher on x86_64, 8.0 on aarch64)",
        "nvidia driver": "an NVIDIA driver new enough for PyTorch's CUDA",
    },
}


def title(need: str, engine: str) -> str:
    """What `need` is called for the owner, in `engine`'s words."""
    return ENGINE_TITLES.get(engine, {}).get(need) or TITLES[need]


@dataclasses.dataclass(frozen=True)
class ForLockedSets:
    """What an engine's locked set must be for: the agent's own Python minor version and the
    machine's processor — and the sets to choose from, None for the ones the agent carries; and
    this machine's glibc, which the newest set's wheels must run on (None: its C library is another)."""

    python: str
    processor: str
    sets: Optional[Sequence[Any]] = None
    glibc: Optional[str] = dataclasses.field(default_factory=vllm_install.machine_glibc)

    #: The engine as the owner is told it, the least compute capability its CUDA runs on, what is
    #: said where the machine has no processor it is built for, what follows a reason it cannot run
    #: here, and which of the machine's cards count.
    named: ClassVar[str] = ""
    minimum: ClassVar[tuple[int, int]] = vllm_install.MIN_CAPABILITY
    no_processor: ClassVar[str] = ""
    otherwise: ClassVar[str] = ""
    cards_rule: ClassVar[str] = " — every card the machine has counts, even one kept from {named} (CUDA_VISIBLE_DEVICES)"

    def card_problems(self, cards: list[dict[str, Any]]) -> list[str]:
        """Why the machine's cards cannot run the engine, in words — none where they can: every card
        at the least compute capability."""
        return vllm_install.card_reasons(cards, minimum=self.minimum)

    def cards_present(self, cards: list[dict[str, Any]]) -> str:
        return ", ".join(f"{card.get('name')} ({card.get('compute_capability')})" for card in cards)

    @classmethod
    def this(cls) -> Any:
        return cls(vllm_install.this_python(), platform.machine())

    def newest(self) -> Optional[Any]:
        found = self.sets_here()
        return found[0] if found else None

    def sets_here(self) -> list[Any]:
        raise NotImplementedError

    def carried(self) -> list[Any]:
        raise NotImplementedError

    @staticmethod
    def version_of(locked: Any) -> str:
        raise NotImplementedError


@dataclasses.dataclass(frozen=True)
class ForVllm(ForLockedSets):
    """What a vLLM set must be for (D157, D158)."""

    sets: Optional[Sequence[LockedSet]] = None
    named: ClassVar[str] = "vLLM"
    minimum: ClassVar[tuple[int, int]] = vllm_install.MIN_CAPABILITY
    no_processor: ClassVar[str] = "vLLM publishes no build for the {processor} processor"
    otherwise: ClassVar[str] = "; on this machine `engine: auto` serves on Ollama"

    def sets_here(self) -> list[LockedSet]:
        return vllm_install.sets_for(self.python, self.processor, self.sets)

    def carried(self) -> list[LockedSet]:
        return list(vllm_install.load_sets() if self.sets is None else self.sets)

    @staticmethod
    def version_of(locked: LockedSet) -> str:
        return locked.vllm


@dataclasses.dataclass(frozen=True)
class ForPytorch(ForLockedSets):
    """What a PyTorch set for Linux must be for (D294) — and the cards the owner leaves visible
    (`CUDA_VISIBLE_DEVICES` and `CUDA_DEVICE_ORDER` where this command runs, None where unset, read
    as the agent reads them), of which one at the newest set's compute capability is enough (one
    card a machine for now)."""

    sets: Optional[Sequence[PytorchSet]] = None
    visible: Optional[str] = dataclasses.field(default_factory=lambda: os.environ.get("CUDA_VISIBLE_DEVICES"))
    device_order: Optional[str] = dataclasses.field(default_factory=lambda: os.environ.get("CUDA_DEVICE_ORDER"))
    named: ClassVar[str] = "PyTorch"
    no_processor: ClassVar[str] = "this agent carries PyTorch's sets for Linux on x86_64 and aarch64, not {processor}"
    cards_rule: ClassVar[str] = (" — one is enough: the server runs on the first that is, of those "
                                 "CUDA_VISIBLE_DEVICES leaves visible")

    def environment(self) -> dict[str, str]:
        """The two names the cards are read by, as set where this command runs — none unset."""
        said = {"CUDA_VISIBLE_DEVICES": self.visible, "CUDA_DEVICE_ORDER": self.device_order}
        return {name: value for name, value in said.items() if value is not None}

    def _choice(self, cards: list[dict[str, Any]]) -> pytorch_install.CardChoice:
        newest = self.newest()
        return pytorch_install.choose_card(cards, self.environment(),
                                           floor=(newest.floor() if newest else None) or pytorch_install.MIN_CAPABILITY)

    def card_problems(self, cards: list[dict[str, Any]]) -> list[str]:
        """Why no card here runs the newest set — none where one does: one is enough."""
        return self._choice(cards).reasons()

    def cards_present(self, cards: list[dict[str, Any]]) -> str:
        choice = self._choice(cards)
        listed = choice.listed or {}
        others = "".join(f"; {name} (card {number}) not used: {why}" for number, name, why in choice.not_used)
        if choice.unpinned and not choice.pinned:
            # Which card CUDA puts first is not known here: this one runs the set, and is not said as used.
            return (f"{listed.get('name')} ({listed.get('compute_capability')}), card {choice.card}, runs it{others}"
                    f" — {choice.unpinned}")
        return f"{listed.get('name')} ({listed.get('compute_capability')}), card {choice.card}{others}"

    # NVIDIA's CUDA sets: what this command checks a machine for is an NVIDIA card and its driver;
    # an AMD card's ROCm set (D-AMD-PYTORCH) is checked by its install, which runs a kernel on it.
    def sets_here(self) -> list[PytorchSet]:
        return pytorch_install.sets_for(self.python, "linux", self.processor, self.sets, accelerator="cuda")

    def carried(self) -> list[PytorchSet]:
        return [s for s in (pytorch_install.load_sets() if self.sets is None else self.sets)
                if s.system == "linux" and s.accelerator == "cuda"]

    @staticmethod
    def version_of(locked: PytorchSet) -> str:
        return locked.version


@dataclasses.dataclass
class Report:
    """What was there, what was installed now, and what is still needed with how to get it."""

    present: list[tuple[str, str]] = dataclasses.field(default_factory=list)
    installed: list[tuple[str, str]] = dataclasses.field(default_factory=list)
    still_needed: list[tuple[str, str]] = dataclasses.field(default_factory=list)


def needs(engine: str, install_engines: bool, system: str) -> list[str]:
    """What this machine needs for `engine`: ffmpeg for whisper.cpp; and a compiler where this
    agent builds whisper.cpp itself — on macOS and Linux, when the owner allowed installs."""
    wanted = []
    if engine in NEEDS_FFMPEG:
        wanted.append("ffmpeg")
    if engine in BUILT_FROM_SOURCE and install_engines:
        if system == "Darwin":
            wanted.append("command-line tools")
        elif system == "Linux":
            wanted.append("compiler")
    if engine in IN_AN_ENVIRONMENT and install_engines:
        if system == "Linux":
            wanted += ["venv", IN_AN_ENVIRONMENT[engine], "glibc", "nvidia card", "nvidia driver"]
        elif engine == "vllm":
            wanted.append("linux")
    return wanted


def found(machine: Machine, need: str, locked: Optional[ForLockedSets] = None) -> Optional[str]:
    """Where `need` is on this machine, or None."""
    if need == "ffmpeg":
        return machine.which("ffmpeg")
    if need == "command-line tools":
        ran = machine.run(["xcode-select", "-p"])
        return (ran.output.strip() or "installed") if ran.ok else None
    if need == "compiler":
        # As the build looks: `c++` itself — a `g++` without it is refused there.
        programs = [machine.which(name) for name in BUILD_PROGRAMS]
        return ", ".join(str(program) for program in programs) if all(programs) else None
    if need == "venv":
        return _venv_works(machine)
    if need == "linux":
        return machine.system if machine.system == "Linux" else None
    locked = locked or ForVllm.this()
    named = locked.named
    if need in ("vllm set", "pytorch set"):
        newest = locked.newest()
        return f"{named} {locked.version_of(newest)}'s, for Python {locked.python} on {locked.processor}" if newest else None
    if need == "glibc":
        # A C library other than glibc runs no manylinux wheel, whatever the set.
        newest = locked.newest()
        floor = newest.glibc if newest else None
        have = vllm_install.driver_key(locked.glibc)
        if have is None or (floor is not None and have < (vllm_install.driver_key(floor) or ())):
            return None
        return f"glibc {locked.glibc}" + (f", at or above {named} {locked.version_of(newest)}'s {floor}" if newest and floor else "")
    if need == "nvidia card":
        cards = nvidia_cards(machine)
        if cards is None or locked.card_problems(cards):
            return None
        return locked.cards_present(cards)
    if need == "nvidia driver":
        have, newest = nvidia_driver(machine), locked.newest()
        key = vllm_install.driver_key(have)
        floor = vllm_install.driver_key(newest.driver_floor) if newest else None
        if key is None or (floor is not None and key < floor):
            return None
        return f"{have}" + (f", at or above {named} {locked.version_of(newest)}'s {newest.driver_floor}" if newest else "")
    raise ValueError(need)


def _venv_works(machine: Machine) -> Optional[str]:
    """Whether the agent's own interpreter makes an environment as the installer will — pip
    included, which Debian and Ubuntu leave out without `python3-venv` — tried in a directory of
    its own, removed afterwards."""
    with tempfile.TemporaryDirectory(prefix="gpm-venv-check-") as scratch:
        ran = machine.run(vllm_install.venv_argv(machine.executable, Path(scratch) / "venv"))
    return f"{machine.executable} makes one" if ran.ok else None


def nvidia_driver(machine: Machine) -> Optional[str]:
    """The NVIDIA driver's version as `nvidia-smi` says it — None where it does not answer."""
    ran = machine.run(NVIDIA_DRIVER)
    if not ran.ok:
        return None
    versions = [line.strip() for line in ran.output.splitlines() if vllm_install.driver_key(line.strip())]
    return versions[0] if versions else None


def nvidia_cards(machine: Machine) -> Optional[list[dict[str, Any]]]:
    """This machine's NVIDIA cards as the agent's facts read them, each with its compute
    capability — through this machine's commands; None where `nvidia-smi` does not answer."""
    from .facts import Probes
    from .facts import nvidia_cards as read

    def answer(argv: Sequence[str]) -> Optional[str]:
        ran = machine.run(list(argv))
        return ran.output if ran.ok else None

    return read(Probes(run=answer))


def never_installed(machine: Machine, need: str, locked: ForLockedSets) -> str:
    """What to do about something this command never installs, in words for the owner."""
    named = locked.named
    if need == "linux":
        return "vLLM publishes its builds for Linux only: on this machine the agent serves on Ollama"
    if need in ("vllm set", "pytorch set"):
        if locked.processor not in vllm_install.PLATFORMS:
            return locked.no_processor.format(processor=locked.processor)
        carried = locked.carried()
        pythons = sorted(
            {s.python for s in carried if s.platform == locked.processor}, key=lambda p: tuple(map(int, p.split(".")))
        )
        if not pythons:
            return f"this agent carries no {named} set for {locked.processor}: a release of the agent brings them"
        python = (f"Python {locked.python} (free-threaded, which {named}'s wheels are not built for)"
                  if locked.python.endswith("t") else f"Python {locked.python}")
        return (
            f"this agent runs on {python}, and carries {named}'s sets for Python "
            f"{', '.join(pythons)} on {locked.processor}: install it on one of those "
            f"(`uv tool install --python {pythons[-1]} gpm-agent`)"
        )
    newest = locked.newest()
    version = locked.version_of(newest) if newest else None
    if need == "glibc":
        floor = newest.glibc if newest else None
        wanted = f"{named} {version}'s wheels need glibc {floor} or later" if newest and floor else f"{named}'s wheels need glibc"
        where = (
            "this machine's C library is not glibc" if locked.glibc is None
            else f"this machine has glibc {locked.glibc}"
        )
        return (
            f"{where}, and {wanted}: it comes only with a newer release of the distribution — the agent never "
            f"changes the C library{locked.otherwise}"
        )
    if need == "nvidia card":
        cards = nvidia_cards(machine)
        if cards is None:
            return "nvidia-smi does not answer here, so no NVIDIA card can be seen: the driver below comes first"
        return f"{'; '.join(locked.card_problems(cards))}{locked.cards_rule.format(named=named)}{locked.otherwise}"
    wanted = f"{newest.driver_floor} or later, which {named} {version}'s CUDA needs" if newest else "a recent one"
    have = nvidia_driver(machine)
    where = "no NVIDIA driver answers here (nvidia-smi does not run)" if have is None else f"the NVIDIA driver here is {have}"
    return (
        f"{where}: install NVIDIA's driver {wanted}, from the distribution's packages or NVIDIA's own, "
        "and restart the machine — the agent never installs a driver"
    )


def packages(manager: str, need: str, python: Optional[str] = None) -> list[str]:
    """`manager`'s packages for `need`. Python's venv on apt is the package of the agent's own
    minor version (`python` — "3.12"), not the default python3's."""
    if manager == "apt-get" and need == "venv" and python:
        return [f"python{python.rstrip('t')}-venv"]
    return LINUX_PACKAGES[manager][need]


def linux_commands(manager: str, missing: list[str], python: Optional[str] = None) -> list[list[str]]:
    """The commands that install `missing` with `manager`, through `sudo`. apt's package lists are
    refreshed first: on a machine fresh from its image they are often empty."""
    names = [package for need in missing for package in packages(manager, need, python)]
    if manager == "apt-get":
        return [["sudo", "apt-get", "update"], ["sudo", "apt-get", "install", "-y", *names]]
    return [["sudo", "dnf", "install", "-y", *names]]


def ensure(
    machine: Machine, *, engine: str, install_engines: bool, admin: bool, vllm: Optional[ForVllm] = None,
    pytorch: Optional[ForPytorch] = None,
) -> Report:
    """Find what `engine` needs here, install what can be, and say what is left. `vllm` and
    `pytorch` are what that engine's set must be for: the agent's own Python and this processor,
    unless a test says."""
    report = Report()
    missing = []
    wanted = needs(engine, install_engines, machine.system)
    locked: Optional[ForLockedSets] = pytorch if engine == "pytorch" else vllm
    if locked is None and any(need in NEVER_INSTALLED for need in wanted):
        locked = ForPytorch.this() if engine == "pytorch" else ForVllm.this()
    for need in wanted:
        where = found(machine, need, locked)
        if where:
            report.present.append((need, where))
        elif need in NEVER_INSTALLED and locked is not None:
            report.still_needed.append((need, never_installed(machine, need, locked)))
        else:
            missing.append(need)
    if not missing:
        return report
    if machine.system == "Darwin":
        _darwin(machine, missing, report)
    elif machine.system == "Linux":
        _linux(machine, missing, report, admin, python=locked.python if locked is not None else None)
    elif machine.system == "Windows":
        _windows(machine, missing, report)
    else:
        for need in missing:
            report.still_needed.append((need, f"install {TITLES[need]} with this system's package manager"))
    return report


def _darwin(machine: Machine, missing: list[str], report: Report) -> None:
    if "ffmpeg" in missing:
        brew = machine.which("brew")
        if brew is None:
            report.still_needed.append(("ffmpeg", "brew install ffmpeg   (Homebrew: https://brew.sh)"))
        else:
            # Homebrew installs as the owner and refuses to run as root, so no sudo here.
            command = [brew, "install", "ffmpeg"]
            ran = machine.run(command, on_terminal=True)
            if ran.ok:
                report.installed.append(("ffmpeg", shown(command, machine.system)))
            else:
                report.still_needed.append(("ffmpeg", f"brew install ffmpeg   (it failed here with {ran.returncode})"))
    if "command-line tools" in missing:
        # Its installer is a dialog at the Mac's screen, to be clicked through: named, not run.
        report.still_needed.append(("command-line tools", "xcode-select --install   (opens Apple's installer)"))


def _linux(machine: Machine, missing: list[str], report: Report, admin: bool, *, python: Optional[str] = None) -> None:
    manager = next((name for name in LINUX_PACKAGES if machine.which(name)), None)
    if manager is None:
        for need in missing:
            report.still_needed.append((need, f"install {TITLES[need]} with this distribution's package manager"))
        return
    for need in [need for need in missing if need not in LINUX_PACKAGES[manager]]:
        report.still_needed.append((
            need, f"install {TITLES[need]} ({machine.executable}) with this distribution's package manager",
        ))
    missing = [need for need in missing if need in LINUX_PACKAGES[manager]]
    if not missing:
        return
    commands = linux_commands(manager, missing, python)
    how = "\n      ".join(shown(command, machine.system) for command in commands)
    if manager == "dnf" and "ffmpeg" in missing:
        how += "\n      (on Fedora and its relatives, ffmpeg comes from RPM Fusion, which must be enabled first)"
    if not (admin and machine.interactive):
        why = "needs a terminal for sudo" if admin else "needs administrator rights; --admin runs it through sudo"
        for need in missing:
            report.still_needed.append((need, f"{how}\n      ({why})"))
        return
    for command in commands:
        ran = machine.run(command, on_terminal=True)
        if not ran.ok:
            for need in missing:
                report.still_needed.append((need, f"{how}\n      (`{shown(command, machine.system)}` failed with {ran.returncode})"))
            return
    for need in missing:
        if need == "venv" and _venv_works(machine) is None:
            # Looked at again, as the installer will: a package of that name installed is not an
            # interpreter that makes an environment, where the agent's is not the distribution's.
            minor = (python or "").rstrip("t")
            uv = f" (`uv tool install --python {minor} gpm-agent` puts it on uv's own)" if minor else ""
            report.still_needed.append((need, (
                f"`{shown(commands[-1], machine.system)}` ran, and {machine.executable} still makes no environment "
                f"with pip: it is not the distribution's Python {minor}, whose venv that package is — run the "
                f"agent with a Python that has venv and pip{uv}"
            )))
            continue
        report.installed.append((need, shown(commands[-1], machine.system)))


def _windows(machine: Machine, missing: list[str], report: Report) -> None:
    if "ffmpeg" not in missing:
        return
    winget = machine.which("winget")
    typed = shown(["winget", *WINGET_FFMPEG], machine.system)
    if winget is None:
        report.still_needed.append((
            "ffmpeg",
            f"{typed}\n      (winget comes with Windows' App Installer, from the Microsoft Store)",
        ))
        return
    command = [winget, *WINGET_FFMPEG]
    ran = machine.run(command, on_terminal=True)
    if ran.ok:
        report.installed.append(("ffmpeg", typed))
    else:
        report.still_needed.append(("ffmpeg", f"{typed}\n      (it failed here with {ran.returncode})"))


def say(report: Report, *, engine: str, system: str) -> None:
    """The report, for the owner."""
    if not (report.present or report.installed or report.still_needed):
        print(f"Nothing to install for {engine} on this machine.")
        return
    print(f"What {engine} needs on this machine:")
    for need, where in report.present:
        print(f"  {title(need, engine)}: already here ({where})")
    for need, command in report.installed:
        print(f"  {title(need, engine)}: installed now ({command})")
        if system == "Windows":
            print("    — on the PATH of terminals opened from now on, and of the agent started at logon")
    if report.still_needed:
        print("Still needed:")
        shown_already = set()
        for need, how in report.still_needed:
            print(f"  {title(need, engine)}:")
            if how not in shown_already:  # one command often covers several needs
                print(f"      {how}")
                shown_already.add(how)
            else:
                print("      (the command above)")


def run(
    machine: Machine, *, engine: str, install_engines: bool, admin: bool, vllm: Optional[ForVllm] = None,
    pytorch: Optional[ForPytorch] = None,
) -> int:
    """Install what is missing and say how it went: 0 when nothing is still needed."""
    report = ensure(machine, engine=engine, install_engines=install_engines, admin=admin, vllm=vllm, pytorch=pytorch)
    say(report, engine=engine, system=machine.system)
    return 1 if report.still_needed else 0


#: An engine the agent chooses itself as it starts (D161).
AUTO = "auto"


def auto_choice(models_path: str, probes: Any = None, vllm: Optional[ForVllm] = None) -> tuple[str, list[str]]:
    """The engine an agent of `auto` would choose on this machine as it starts, and every reason
    against vLLM — made exactly as the agent makes it, from the machine's own facts."""
    from .app import choose_engine  # the agent's own choice; not loaded for any other engine
    from .facts import Probes, gather

    glibc = (vllm or ForVllm.this()).glibc
    choice = choose_engine(gather(probes or Probes(), models_path), glibc=lambda: glibc)
    return choice["engine"], list(choice["reasons"])


def run_for(machine: Machine, settings: Any, *, admin: bool, probes: Any = None, vllm: Optional[ForVllm] = None,
            pytorch: Optional[ForPytorch] = None) -> int:
    """`run` for the agent's settings, for each engine they name (D214 (1)): under `auto`, for the
    engine it would choose here, said first with why not vLLM — a driver to upgrade, a Python the
    agent carries no set for."""
    outcome = 0
    for name in settings.engine_names():
        own = settings.for_engine(name)
        engine = own.engine
        if engine == AUTO:
            engine, reasons = auto_choice(own.models_path, probes, vllm)
            print(f"engine: auto — on this machine the agent runs {engine}"
                  + (f"; not vLLM: {'; '.join(reasons)}" if reasons else ""))
        outcome |= run(machine, engine=engine, install_engines=bool(getattr(own, "install_engines", False)),
                       admin=admin, vllm=vllm, pytorch=pytorch)
    return outcome


# --- the command line ---


def _verb(args: Any) -> int:
    from .settings import load
    from .startup import settings_path_of

    settings = load(settings_path_of(args))
    return run_for(Machine.this(), settings, admin=args.admin)


def add_verbs(verbs: Any) -> None:
    """`gpm-agent prerequisites`: what `init --prerequisites` does, for an agent already set up."""
    prerequisites = verbs.add_parser(
        "prerequisites", help="install what this machine's engine needs from the system's package manager",
    )
    prerequisites.add_argument(
        "--admin", action="store_true",
        help="on Linux, install through sudo (asks for the password); otherwise the command is printed",
    )
    prerequisites.set_defaults(run=_verb)
