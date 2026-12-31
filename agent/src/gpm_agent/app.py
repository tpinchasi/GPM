"""The agent's HTTP surface: a closed list of verbs, every one behind the agent key.

docs/spec/host-agent.md §4, §7. Eight verbs: report facts, hold this set of model tags, delete
this model tag, unload one idle model (D274), restart the engine, postpone the dead-man timer, set
the engine's version, and receive a model file the pool sends (D182). None takes a command, a path
or a URL from the caller, and none ever will: the restart runs the owner's command or the agent's
own server, its settings are bounded integers, a version is a version — the agent's own table says
where it comes from (D151) — and a file is bytes kept by their own hash.

An agent runs one engine or several (D214). Protocol 2 serves the machine's verbs — facts and the
heartbeat — at its root, and each engine's under `/agent/v2/engines/<engine>/`, the engine one of
those its settings name. An agent of one engine also serves protocol 1, today's, for that engine,
unchanged; an agent of several speaks 2 alone.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Mapping, Optional, Sequence
from urllib.parse import urlsplit

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from . import (
    PROTOCOLS,
    __version__,
    engine_state,
    installs,
    modelhub,
    vllm_install,
    vllm_server,
    whisper_cpp,
)
from . import facts as facts_module
from . import platform as host_platform
from .engine_control import EngineControl
from .engines import VllmFacts, engine_facts
from .facts import Probes, disk, gather, machine_identity
from .models import ModelWork, Refused
from .ollama_cards import OllamaCards
from .ollama_server import ANSWER_TIMEOUT_S as OLLAMA_ANSWER_TIMEOUT_S
from .settings import AUTO, AUTO_ENGINES, FOREIGN_PREFIXES, INSTALLABLE_ENGINES, Settings
from .vllm_server import START_TIMEOUT_S as VLLM_START_TIMEOUT_S
from .vllm_server import VllmServer
from .whisper_cpp import InstalledServer, WhisperCppFacts

log = logging.getLogger("gpm_agent")

#: How long a file the pool sends to an agent of several engines waits for the machine's turn at its
#: disk, held by a pull or an install, before it is refused as busy for the pool to send again later
#: (D214 (5)).
UPLOAD_WAITS_S = 2.0
#: How long a file the pool sends may send nothing before it is stopped — on an agent of several
#: engines it holds the machine's turn at its disk while it arrives, and on any agent a pool gone
#: quiet must not hold a half-written file for ever. As long as the hub's (`modelhub.HUB_STALL_S`).
UPLOAD_STALL_S = 300.0

#: How often the agent looks at a server it runs itself, to start it again if it has stopped —
#: between the pool's passes, which do the same, so a machine the pool is not asking still serves.
KEEP_EVERY_S = 30.0


def _error(status: int, error: str, detail: str) -> JSONResponse:
    return JSONResponse({"error": error, "detail": detail}, status_code=status)


def engine_dir_for(engines: Path, settings: Settings) -> Path:
    """Where this agent keeps its engine's versions and records: `<engines>/<engine>/<port>`. By
    port, so two agents on one machine — two Ollamas, or two whisper.cpp servers, one build each —
    each keep their own record of what they run, and neither removes a version the other runs."""
    return engines / settings.engine / str(urlsplit(settings.engine_url).port)


def engines_dir_of(settings: Settings) -> Path:
    """The engines directory: where the owner moved it (`engines_path`), else the system's place."""
    return Path(settings.engines_path).expanduser() if settings.engines_path else host_platform.engines_dir()


def server_for(
    engine_name: str, settings: Settings, engine_client: httpx.AsyncClient, engine: Any = None,
) -> Optional[installs.Server]:
    """The server this agent runs for `engine_name`, as the installer drives it — known by its own
    record in the engine's directory, so it is found again after the agent restarts. For
    whisper.cpp, `engine`'s own server, which then takes its program from the installer."""
    engines = engines_dir_of(settings)
    engine_dir = engine_dir_for(engines, dataclasses.replace(settings, engine=engine_name))
    if engine_name == "whisper-cpp":
        if not isinstance(engine, WhisperCppFacts):
            return None  # nothing to drive: its server is the engine's own
        return InstalledServer(engine, engine_client)
    if engine_name == "onnx":
        from .onnx_engine import InstalledServer as OnnxServer
        from .onnx_engine import OnnxFacts

        return OnnxServer(engine, engine_client) if isinstance(engine, OnnxFacts) else None
    if engine_name == "pytorch":
        from .pytorch_engine import InstalledServer as PytorchServer
        from .pytorch_engine import PytorchFacts

        return PytorchServer(engine, engine_client) if isinstance(engine, PytorchFacts) else None
    if engine_name == "vllm":
        return VllmServer(
            engine_dir, engine_url=settings.engine_url, models_path=settings.models_path, client=engine_client,
            engines_dir=engines,
        )
    # One server per card where the machine's NVIDIA cards and the models held allow (D190, D191);
    # elsewhere the one server it always was, its record where it always was.
    return OllamaCards(
        engine_dir, engine_url=settings.engine_url, models_path=settings.models_path, client=engine_client,
    )


def default_installer(
    settings: Settings, engine_client: httpx.AsyncClient, engine: Any = None
) -> Optional[installs.Installer]:
    """The installer for this machine's engine, where its owner allows installs (D150) — else None.
    For whisper.cpp it drives `engine`'s own server, which then takes its program from it."""
    if not settings.install_engines or settings.engine not in INSTALLABLE_ENGINES:
        return None
    engines = engines_dir_of(settings)
    # A machine the pool rents is one whose dead-man timer it set up (D63): its heartbeat file is set.
    source = installs.source_for(settings.engine, installs.this_machine(), tools_dir=engines / installs.TOOLS,
                                 rented=bool(settings.heartbeat_file))
    if source is None:
        return None
    server = server_for(settings.engine, settings, engine_client, engine)
    if server is None:
        return None
    # vLLM serves once its models are loaded, which takes minutes, not Ollama's second.
    timeout_s = VLLM_START_TIMEOUT_S if settings.engine == "vllm" else installs.SWITCH_TIMEOUT_S
    installer = installs.Installer(
        source, engine_dir_for(engines, settings), server, min_free_disk_gb=settings.min_free_disk_gb,
        switch_timeout_s=timeout_s, switch_bound_s=switch_bound_s(settings.engine, timeout_s),
    )
    if hasattr(engine, "use_installer"):
        engine.use_installer(installer)
    return installer


def switch_bound_s(engine: str, switch_timeout_s: float, os_name: Optional[str] = None) -> float:
    """The longest one switch of `engine`'s version — or one start or restart of it — takes this
    agent from its beginning until it has an outcome, as its facts say it (`engine.install`): what
    the pool waits for before it judges a switch, a rollback or an operator's restart, which for
    vLLM is far longer than for the others.

    Sized for a switch that fails, whose whole path is one switch: the server stopped, the port
    looked at, the version started and waited for up to `switch_timeout_s` — and, as it did not
    answer, stopped again and the one before started and waited for as long. Ollama's and
    whisper.cpp's servers stop by `platform.stop`: asked, given their grace, made to, and waited for
    as long again — on Windows after `taskkill`, which may take a command's whole time;
    whisper.cpp's start first stops one a pass started meanwhile. vLLM's own is
    `vllm_server.switch_bound_s`."""
    if engine == "vllm":
        return vllm_server.switch_bound_s(switch_timeout_s)
    grace = whisper_cpp.STOP_GRACE_S if engine == "whisper-cpp" else host_platform.STOP_GRACE_S
    stop = 2 * grace + (host_platform.COMMAND_TIMEOUT_S if (os_name or host_platform.system()) == host_platform.WINDOWS else 0)
    look = max(OLLAMA_ANSWER_TIMEOUT_S, whisper_cpp.ANSWER_TIMEOUT_S)
    start = stop + look + switch_timeout_s + look
    if engine == "ollama":
        # Its servers one per card (D190) stop in three steps — the router, the cards' servers
        # together, the one server — and a start stops whatever of them still runs first.
        stop = 3 * stop
        # And the one server, where the servers per card did not start, has a wait of its own.
        start = 2 * stop + 2 * (look + switch_timeout_s + look)
    return 2 * (stop + start) + look


# --- an engine of `auto` (D161) ---

#: Where an agent of `auto` records the engine it chose, beside the engines' own directories.
CHOICE_FILE = "choice.json"


def this_python() -> str:
    """The agent's own Python minor version — the one a vLLM version's environment is made with,
    as the installer names it (`vllm_install.this_python`), so `auto` never chooses vLLM for an
    interpreter the installer would find no set for."""
    return vllm_install.this_python()


def choose_engine(
    machine: Mapping[str, Any], *, python: Optional[str] = None,
    sets: Optional[Sequence[vllm_install.LockedSet]] = None,
    glibc: Optional[Callable[[], Optional[str]]] = None,
) -> dict[str, Any]:
    """`engine.choice` for an agent of `auto` (D161): vLLM where the machine runs the builds
    catalogs carry for it — Linux on x86_64 or aarch64, every NVIDIA card Ampere or newer, a
    driver at the newest locked set's floor, a set for this Python at all, and the glibc that set's
    wheels need — and Ollama anywhere else, with every reason against vLLM. From the machine alone:
    its facts (`facts.gather`), as the pool reads them, and its C library (`glibc`, else
    `vllm_install.machine_glibc`) — every reason the installer would refuse the set for."""
    os_name, arch = machine.get("os"), machine.get("arch")
    python = python or this_python()
    mine = vllm_install.sets_for(python, arch or "", sets)
    floor = mine[0].driver_floor if mine else None
    reasons = vllm_install.machine_can_run(
        machine.get("accelerators") or [], os_name=os_name or "", arch=arch or "",
        minimum=vllm_install.AUTO_MIN_CAPABILITY, driver_floor=floor,
    )
    if os_name == "Linux" and arch in vllm_install.PLATFORMS:
        if not mine:
            # Nothing to install vLLM from here: the sets are generated per Python and processor.
            reasons.append(f"the agent carries no vLLM set for Python {python} on {arch}")
        elif mine[0].glibc is not None:
            # The newest set's wheels are built for a manylinux level: an older glibc (RHEL 8's
            # 2.28) would have every install refused, for ever.
            need, have = mine[0].glibc, (glibc or vllm_install.machine_glibc)()
            if have is None:
                reasons.append(f"vLLM's wheels need glibc {need} or later, and this machine's C library is not glibc")
            elif (vllm_install.driver_key(have) or ()) < (vllm_install.driver_key(need) or ()):
                reasons.append(f"vLLM's wheels need glibc {need} or later, and this machine has {have}")
    return {"engine": "ollama" if reasons else "vllm", "reasons": reasons}


#: How long `nvidia-smi` is given, in all, when an agent of `auto` asks again at its start: a
#: driver bringing its cards up — just after the machine started — can take far longer than the
#: look the facts take on every pass (5 s), and that look failing is no answer about the cards.
PATIENT_PROBE_S = 60.0
#: How often that patient asking looks again for a run of the same command stopped before to end.
PATIENT_RETRY_S = 0.5

#: What says an NVIDIA driver is installed even where `nvidia-smi` did not answer.
NVIDIA_DRIVER_FILE = "/proc/driver/nvidia/version"


def _cards_unread(probes: Probes, machine: Mapping[str, Any], which: Callable[[str], Optional[str]]) -> bool:
    """On Linux, is an NVIDIA driver there — `nvidia-smi` on the PATH, or the kernel's own file
    for it — while its cards could not be read: none listed, or one without its compute capability
    or driver's version?"""
    if probes.system() != "Linux":
        return False
    if which("nvidia-smi") is None and probes.read(NVIDIA_DRIVER_FILE) is None:
        return False
    cards = [card for card in machine.get("accelerators") or [] if card.get("kind") == "cuda"]
    return not cards or any(
        vllm_install.capability(card.get("compute_capability")) is None
        or vllm_install.driver_key(card.get("driver")) is None
        for card in cards
    )


def _amd_cards_unread(probes: Probes, machine: Mapping[str, Any], which: Callable[[str], Optional[str]]) -> bool:
    """On Linux, is an AMD card or its driver there — a card of AMD's on the PCI bus that no other
    driver holds; the kernel's `amdgpu` module loaded; or one of AMD's own tools on the PATH —
    while this look read no AMD card (D302)? The card on the bus is what tells a driver being
    loaded again, or one that would not load, from a card taken out: a module is gone in both."""
    if probes.system() != "Linux":
        return False
    if any(card.get("kind") == "rocm" for card in machine.get("accelerators") or []):
        return False
    return (facts_module.amd_card_on_bus(probes) or facts_module.amd_driver_loaded(probes)
            or which("amd-smi") is not None or which("rocm-smi") is not None)


def _unread_by_kind(
    probes: Probes, machine: Mapping[str, Any], works: Sequence[Any], which: Callable[[str], Optional[str]],
    here_and_unread: Optional[Mapping[str, bool]] = None,
) -> dict[str, Optional[bool]]:
    """For each kind of card whose driver this agent tells from none — NVIDIA's and AMD's, on
    Linux; none anywhere else — whether that driver is here while its cards, which this agent has
    read on this machine before, could not be read by this look (D289 (7), D302):

    - true: the driver is here, this look read no card of it, and this agent has read one here
      before — a fault;
    - false: this look read its cards, or its driver is not here — after cards read before, the
      driver removed, and the one answer the pool takes for "none";
    - None: the driver is here, this look read no card of it, and this agent never has. That may
      be a driver installed on a machine with no card, or cards an agent from before this record
      read and this one cannot: not told apart, so never said as the driver gone.

    The cards are the machine's, not an engine's: a kind is read before where this look read it or
    any engine's state file says so (`works`, each engine's `ModelWork`), and is then written in
    every engine's file — at every look, not only one that reads a card. So an engine added to the
    agent later, even while its cards cannot be read, or one whose file was carried over from an
    agent of one engine, does not make the machine forget its cards, nor does taking out the
    engine that first read them.

    `here_and_unread`, where given, is whether each kind's driver is here while its cards went
    unread, as judged with the look that read `machine`'s cards (`read_cards`): the two belong to
    one moment, however long ago the look was made (D330)."""
    kinds = {card.get("kind") for card in machine.get("accelerators") or [] if isinstance(card, dict)}
    nvidia_read = "cuda" in kinds or any(work.cards_read for work in works)
    amd_read = "rocm" in kinds or any(work.amd_cards_read for work in works)
    for work in works:
        if nvidia_read:
            work.note_cards_read()
        if amd_read:
            work.note_amd_cards_read()
    if probes.system() != "Linux":
        return {}

    def unread(kind: str, read_before: bool, here_and_unread: bool) -> Optional[bool]:
        if kind in kinds or not here_and_unread:
            return False
        return True if read_before else None

    flags = here_and_unread if here_and_unread is not None else _here_and_unread(probes, machine, which)
    return {
        "cuda": unread("cuda", nvidia_read, bool(flags.get("cuda"))),
        "rocm": unread("rocm", amd_read, bool(flags.get("rocm"))),
    }


def _here_and_unread(
    probes: Probes, machine: Mapping[str, Any], which: Callable[[str], Optional[str]],
) -> dict[str, bool]:
    """On Linux, for NVIDIA's cards and AMD's: whether that make's driver is here while `machine`'s
    look read none of its cards (or, of NVIDIA's, one not whole). Nothing anywhere else."""
    if probes.system() != "Linux":
        return {}
    return {"cuda": _cards_unread(probes, machine, which), "rocm": _amd_cards_unread(probes, machine, which)}


# --- the cards, read off the facts call (D330) ---

#: How long a facts call waits for the look at the cards it began before it answers with the last
#: whole one: well inside the four seconds the pool waits for the whole answer, so a card tool that
#: is slow or hangs — each is given five — never costs the pool its answer.
CARDS_WAIT_S = 2.0
#: How long a look may be answered for by the one before it while a card tool it needs stays
#: withheld — stopped before and still alive (`facts.ToolRuns`). Past this the look is said as it
#: is: that make's cards unread, so a card that died is never hidden from the pool for good.
STALE_LOOK_S = 300.0
#: How long the agent, stopping, waits for a look at the cards under way once the tools it runs
#: are killed: a look whose tool is killed ends at once, and one whose tool does not die gives it
#: up two seconds after (`facts._stop`). Asyncio's own shutdown waits for the look's thread anyway.
CARDS_CLOSE_WAIT_S = 5.0


@dataclasses.dataclass(frozen=True)
class CardReading:
    """One whole look at the machine's cards: the accelerators found (`facts.accelerators` —
    `nvidia-smi`, AMD's kernel files and tools, Apple silicon's), whether each make's driver is here
    while that look read none of its cards, judged with it (`_here_and_unread`), and when it ended,
    by the reader's clock — and why any tool it would have asked was not run (`facts.ToolRuns`)."""

    accelerators: Optional[list[dict[str, Any]]]
    here_and_unread: dict[str, bool]
    at: float
    withheld: tuple[str, ...] = ()


def read_cards(
    probes: Probes, which: Optional[Callable[[str], Optional[str]]] = None,
    clock: Callable[[], float] = time.monotonic, tools: Optional[facts_module.ToolRuns] = None,
) -> CardReading:
    """One look at the machine's cards — the only part of the facts that runs the card tools.
    `which` finds a program on the PATH: `shutil.which`, as it is when the look is made."""
    with (tools or facts_module.TOOLS).noting() as withheld:
        found = facts_module.accelerators(probes)
        unread = _here_and_unread(probes, {"accelerators": found}, which or shutil.which)
    return CardReading(found, unread, clock(), tuple(withheld))


class CardReader:
    """The machine's cards, looked at in a thread of their own, one look at a time (D330).

    A look is begun as the agent starts, and by every facts call that finds none under way — so
    the cards are read as often as they were, once a call, and never by two looks at once. The call
    waits for the look at most `CARDS_WAIT_S`, and past that answers with the last whole look,
    saying how long ago it ended: no tool that is slow or hangs holds the answer, or the agent's
    other verbs, which shared the one thread the facts were read in. The look goes on, and the next
    call takes it. A look that could not run a tool — one stopped before and still alive
    (`facts.ToolRuns`) — leaves the last whole look standing, said once in the log, for
    `STALE_LOOK_S` at most: past that it is said as it is, that tool's cards unread. Only the first look, with none before it to answer with, is waited for to its end: an
    answer that could not tell its cards would have the pool resolve the machine's set without them,
    and its agent delete the builds that need them (D289)."""

    def __init__(
        self, probes: Probes, *, which: Optional[Callable[[str], Optional[str]]] = None,
        wait_s: float = CARDS_WAIT_S, clock: Callable[[], float] = time.monotonic,
        tools: Optional[facts_module.ToolRuns] = None,
    ) -> None:
        self.probes, self.which, self.wait_s, self.clock = probes, which, wait_s, clock
        self.tools = tools or facts_module.TOOLS
        #: The last whole look — set by the thread that made it.
        self.last: Optional[CardReading] = None
        self._looking: Optional[asyncio.Future[CardReading]] = None
        #: Whether a look's failure has been said, so a tool failing at every look is said once.
        self._failure_said = False
        #: Likewise a tool withheld at every look.
        self._withheld_said = False

    def _look(self) -> CardReading:
        reading = read_cards(self.probes, self.which, self.clock, self.tools)
        if reading.withheld and self.last is not None:
            # A tool not run — one stopped before and still alive — is not a look that read no
            # card: the last whole look stands, its age growing, for `STALE_LOOK_S` at most.
            age = reading.at - self.last.at
            if age < STALE_LOOK_S:
                if not self._withheld_said:
                    self._withheld_said = True
                    log.warning("answering with the last whole look at the cards: %s", "; ".join(reading.withheld))
                return self.last
            log.warning("a card tool has not answered for %.0fs (%s): the cards it reads are said unread",
                        age, "; ".join(reading.withheld))
        self._withheld_said = False
        self.last = reading
        return reading

    def _ended(self, look: asyncio.Future[CardReading]) -> None:
        if look.cancelled():
            return
        problem = look.exception()  # retrieved here, so a look no call waited for is never left unread
        if problem is None:
            self._failure_said = False
        elif not self._failure_said:
            self._failure_said = True
            log.warning("the cards could not be looked at: %s", str(problem) or type(problem).__name__)

    def begin(self) -> asyncio.Future[CardReading]:
        """A look at the cards, begun now unless one is under way."""
        if self._looking is None or self._looking.done():
            self._looking = asyncio.ensure_future(asyncio.to_thread(self._look))
            self._looking.add_done_callback(self._ended)
        return self._looking

    async def latest(self) -> CardReading:
        """A look begun now and ended within `wait_s` — else the last whole one. The first is waited
        for to its end, and a failure of it raised, as the facts call raised one before."""
        looking = self.begin()
        if self.last is None:
            return await asyncio.shield(looking)
        try:
            return await asyncio.wait_for(asyncio.shield(looking), self.wait_s)
        except TimeoutError:
            return self.last
        except Exception:  # noqa: BLE001 - said once by `_ended`; the last whole look stands, with its age
            return self.last

    async def aclose(self) -> None:
        """As the agent stops: kill the tools a look under way runs, start no other, and wait a
        while for the look to end — its thread cannot be stopped, and the agent's loop is what it
        reports to."""
        looking = self._looking
        if looking is None or looking.done():
            return
        self.tools.stop_all()
        try:
            await asyncio.wait({looking}, timeout=CARDS_CLOSE_WAIT_S)
        finally:
            self.tools.reopen()


def _patient(probes: Probes) -> Probes:
    """The same probes, given `PATIENT_PROBE_S` in all for the commands they run — or a test's own
    probes as they are, which run nothing."""
    if probes.run is not facts_module._run:
        return probes
    deadline = time.monotonic() + PATIENT_PROBE_S

    def patiently(command: Sequence[str]) -> Optional[str]:
        # A run of the same command stopped before and still alive (`facts.ToolRuns`) is waited
        # for, within the same patience, rather than taken for no answer.
        while True:
            with facts_module.TOOLS.noting() as withheld:
                said = facts_module._run(command, timeout_s=max(1.0, deadline - time.monotonic()))
            if said is not None or not withheld or time.monotonic() + PATIENT_RETRY_S >= deadline:
                return said
            time.sleep(PATIENT_RETRY_S)

    return dataclasses.replace(probes, run=patiently)


def recorded_choice(path: Path) -> Optional[str]:
    """The engine an agent of `auto` recorded choosing the last time it started, if any."""
    try:
        found = json.loads(path.read_text()).get("engine")
    except (OSError, ValueError, AttributeError):
        return None
    return found if found in AUTO_ENGINES else None


def choose_at_start(
    probes: Probes, models_path: str, *, recorded: Optional[str] = None,
    sets: Optional[Sequence[vllm_install.LockedSet]] = None, patient: Optional[Probes] = None,
    which: Callable[[str], Optional[str]] = shutil.which,
) -> dict[str, Any]:
    """The choice of an agent of `auto` as it starts (`choose_engine`) — never on the strength of
    an `nvidia-smi` that failed or was slow. Where an NVIDIA driver is installed and its cards could
    not be read, they are asked again, more patiently (`PATIENT_PROBE_S`); still unread, the engine
    chosen the last time it started is kept (`recorded`), and with none, Ollama — each saying why.
    Taking such a look for "no card" would hand the port to Ollama and fetch every model again."""
    machine = gather(probes, models_path)
    if not _cards_unread(probes, machine, which):
        return choose_engine(machine, sets=sets)
    log.warning("the NVIDIA cards could not be read as this agent started; asking nvidia-smi again, for up to %.0fs",
                PATIENT_PROBE_S)
    patient = patient or _patient(probes)
    machine = gather(patient, models_path)
    if not _cards_unread(patient, machine, which):
        return choose_engine(machine, sets=sets)
    unread = (f"an NVIDIA driver is installed and its cards could not be read, though nvidia-smi was asked "
              f"again for up to {PATIENT_PROBE_S:.0f}s")
    if recorded is not None:
        return {"engine": recorded,
                "reasons": [f"{unread}; {recorded}, which this agent chose when it last started, is kept"]}
    return {"engine": "ollama", "reasons": [f"{unread}, and this agent has chosen no engine before"]}


class HandOver:
    """An agent of `auto` that chose another engine than the last time it started — a card
    changed, a driver was upgraded — finds the engine it started then still running on the port:
    engines outlive the agent (D148). Before the chosen one is started, that one is stopped, by its
    own record, so only what this agent started is ever stopped; then the choice is recorded.
    Tried on every look until it is done: a stop that fails says so, and is asked again."""

    def __init__(self, record: Path, chosen: str, other: Optional[installs.Server]) -> None:
        self.record, self.chosen, self.other = record, chosen, other
        self.done = False

    def recorded(self) -> Optional[str]:
        return recorded_choice(self.record)

    async def settle(self) -> bool:
        """True once the engine chosen may be started."""
        if self.done:
            return True
        if self.recorded() != self.chosen:
            if self.other is not None:
                try:
                    await self.other.stop()
                except Exception as exc:  # noqa: BLE001 - said, and asked again on the next look
                    log.warning("could not stop the engine this agent ran before choosing %s: %s", self.chosen, exc)
                    return False
            try:
                host_platform.private_dir(self.record.parent, parents=True, exist_ok=True)
                draft = self.record.with_name(self.record.name + ".new")
                draft.write_text(json.dumps({"engine": self.chosen}))
                os.replace(draft, self.record)
            except OSError as exc:
                log.warning("could not record the engine chosen in %s: %s", self.record, exc)
        self.done = True
        return True


# --- one engine this agent runs (D214 (5)) ---


class EngineUnit:
    """One engine this agent runs, and everything it keeps of its own (D214 (5)): its settings — the
    machine's beside its own (`Settings.for_engine`) — the client it is reached with, its installer
    and the keeper that starts it again, the pool's desired set for it and the state file that set's
    pins are remembered in, and the lock its restarts take. What the machine has is the app's: the
    key, the listener, the disk floor and one pull at a time across engines, the memory."""

    def __init__(
        self,
        settings: Settings,
        *,
        probes: Probes,
        transport: Optional[httpx.AsyncBaseTransport],
        state_path: Optional[Path],
        installer: Optional[installs.Installer],
        pull_lock: asyncio.Lock,
        install_turn: Optional[asyncio.Lock] = None,
        choice: Optional[dict[str, Any]] = None,
        chosen_before: Optional[Path] = None,
    ) -> None:
        self.name = settings.engine
        self.settings = settings
        self.probes = probes
        # Made here rather than at start-up so the app answers the same however it is served.
        self.client = httpx.AsyncClient(base_url=settings.engine_url, timeout=10, transport=transport)
        #: Which engine an agent of `auto` chose, and every reason against vLLM (D161); else None.
        self.choice = choice
        self.hand_over: Optional[HandOver] = None
        if choice is not None and chosen_before is not None:
            other = next(name for name in AUTO_ENGINES if name != choice["engine"])
            self.hand_over = HandOver(chosen_before, choice["engine"], server_for(other, settings, self.client))

        engine = engine_facts(settings.engine, settings)
        if installer is not None and getattr(installer.server, "engine", None) is not None:
            # A server the installer drives through the engine itself (whisper.cpp's): the same
            # object, so the model work and the installer see one record of what runs.
            engine = installer.server.engine
        if engine is not None and installer is None:
            installer = default_installer(settings, self.client, engine)
        if isinstance(engine, VllmFacts) and installer is not None:
            engine.use_installer(installer)
        if install_turn is not None and installer is not None and hasattr(installer, "write_lock"):
            # The machine's one turn at its disk, shared with the other engines' pulls and installs
            # (D214 (5)) — on an agent of several engines only; one engine's installer keeps its own.
            installer.write_lock = install_turn
        self.engine, self.installer = engine, installer
        self.runs_vllm = installer is not None and isinstance(installer.server, VllmServer)
        #: The look in progress, if any: one at a time, whether the agent's own clock or a pass asked.
        self.looking: Optional[asyncio.Task[None]] = None
        #: Whether this engine's facts could not be read the last time they were asked.
        self.facts_failing = False

        self.work = (
            ModelWork(
                engine, self.client,
                free_disk_bytes=lambda: disk(probes, settings.models_path)["free_bytes"],
                min_free_disk_gb=settings.min_free_disk_gb,
                allow_delete=settings.allow_delete,
                state_path=state_path,
                before_pass=self.before_pass if installer is not None else None,
                pull_lock=pull_lock,
                models_path=settings.models_path,
                on_return=installer.start_now if installer is not None and hasattr(installer, "start_now") else None,
                before_return=self.look_again if installer is not None else None,
            )
            if engine is not None else None
        )
        if installer is not None and self.work is not None and hasattr(installer.server, "held"):
            # What the pool told this engine to hold, once it has said: the model work starts blank,
            # and the pool's first pass replaces that with its set. For vLLM, none out of service
            # (D306) — read by its keeper, which then starts no vLLM, after an agent restart as well.
            # Ollama's servers per card are planned for the set as ever: out of service they hold
            # nothing, and their layout is not changed for it.
            work, untold, vllm = self.work, self.work.desired, self.runs_vllm
            installer.server.held = lambda: () if vllm and work.out_of_service else (
                None if work.desired is untold else work.desired.tags)
        self.control = EngineControl(settings, engine, self.client, installer) if engine is not None else None

    async def keep(self) -> None:
        """One look at the engine this agent runs: the engine an `auto` agent ran before handed
        over first, then started if it is not running — and started again when what it should run
        has changed: vLLM's models on disk (D159), or whether Ollama's models held fit one card (D191)."""
        installer = self.installer
        try:
            if self.hand_over is not None and not await self.hand_over.settle():
                return
            await installer.ensure_running()
            follow_wanted = getattr(installer, "follow_wanted", None)
            if follow_wanted is not None and not self.out_of_service():
                # A version newly carried, staged at once beside the one running — the pool's last
                # word, not its next pass, starts it (D367). Never out of service
                # (D306), where the pool asks for no version.
                await follow_wanted()
            look_at_cards = getattr(installer.server, "look_at_cards", None)
            if look_at_cards is not None:
                await look_at_cards()  # off the loop: `nvidia-smi`, and AMD's kernel files (D330)
            wants_restart = getattr(installer.server, "wants_restart", None)
            if wants_restart is not None and wants_restart():
                with contextlib.suppress(Refused):  # busy, or not installed yet: the next look
                    await installer.restart()
        except Exception:  # noqa: BLE001 - a bad look must never end the looking
            log.exception("starting %s again failed", self.name)

    def look(self) -> asyncio.Task[None]:
        if self.looking is None or self.looking.done():
            self.looking = asyncio.create_task(self.keep(), name=f"gpm-agent:keep:{self.name}")
        return self.looking

    async def before_pass(self) -> None:
        """At the start of each of the pool's model passes. Ollama's and whisper.cpp's pass waits
        for the look, to find an engine to work with; vLLM's does not — its fetch needs no engine,
        and a start that takes minutes would hold up the fetch of every model meanwhile."""
        task = self.look()
        if not self.runs_vllm:
            await asyncio.shield(task)

    async def look_again(self) -> None:
        """A look begun now, once any look in flight has ended — for a return to service (D306), since
        one begun while out decided to start nothing. Waited for as `before_pass` waits; for vLLM, whose
        start takes minutes, not: its look begins when the one in flight ends."""
        before = self.looking
        if before is not None and not before.done():
            if self.runs_vllm:
                before.add_done_callback(lambda ended: None if ended.cancelled() else self.look())
                return
            with contextlib.suppress(Exception):
                await asyncio.shield(before)
        await self.before_pass()

    async def keep_running(self) -> None:
        """Start the engine this agent runs when the agent starts, and again whenever it stops."""
        while True:
            with contextlib.suppress(Exception):  # said by `keep`; a bad look never ends the looking
                await asyncio.shield(self.look())
            await asyncio.sleep(KEEP_EVERY_S)

    async def facts(self) -> dict[str, Any]:
        """This engine's part of the facts: the engine as it answers it, where its versions stand,
        what the machine's owner allows it, what it was last started with, and the disk under its
        models."""
        settings, engine, installer = self.settings, self.engine, self.installer
        described = (
            await engine.describe(self.client)
            if engine is not None
            else {"name": settings.engine, "answers": False, "detail": "this agent does not know that engine"}
        )
        if engine is not None and settings.engine in INSTALLABLE_ENGINES:
            # Where the engine's versions stand (§2.3) — read from memory, so facts stay cheap.
            described["install"] = installer.state() if installer is not None else installs.not_allowed(settings.engine)
        if installer is not None:
            # Something answering on the engine's port that this agent did not start: reported,
            # and left alone (D150).
            described["foreign"] = bool(described.get("answers")) and await installer.server.foreign()
        if self.choice is not None:
            # Which engine an agent of `auto` chose, and every reason against vLLM (D161): the
            # pool publishes the host's engine from this, and holds nothing there until it is said.
            described["choice"] = {"engine": self.choice["engine"], "reasons": list(self.choice["reasons"])}
        applied = self.control.applied() if self.control is not None else None
        return {
            "disk": disk(self.probes, settings.models_path),
            "engine": described,
            # What the machine's owner allows, so the console can say so before anyone asks.
            "allows": {
                "delete": settings.allow_delete,
                "restart": bool(self.control and self.control.can_restart),
                "engine_settings": bool(self.control and self.control.can_apply_settings),
            },
            # What the engine was last started with, as written here — None if never.
            "engine_environment": applied,
            "engine_settings": engine.settings_from_environment(applied) if engine else None,
            # Whether it keeps its models unloaded as out of service (D306) — said at every look, so
            # the pool tells an agent that knows the word from an older one before it sends a set,
            # and an agent still out of service after its host returned, from its answer alone.
            "out_of_service": self.out_of_service(),
        }

    def out_of_service(self) -> bool:
        return self.work is not None and self.work.out_of_service

    async def facts_or_failure(self) -> dict[str, Any]:
        """This engine's facts — or, where they cannot be read, its section saying so: the engine
        as not answering, with the reason in plain words, so an agent of several engines answers
        for the others still (D214 (5)). Said in the log once a failure begins, not every pass."""
        try:
            found = await self.facts()
        except Exception as problem:  # noqa: BLE001 - one engine's fault is that engine's, never the agent's answer
            said = f"this engine's facts could not be read: {str(problem) or type(problem).__name__}"
            if not self.facts_failing:
                log.warning("the facts of %s could not be read", self.name, exc_info=True)
            self.facts_failing = True
            control = self.control
            return {
                "disk": None,
                "engine": {"name": self.name, "answers": False, "detail": said},
                "allows": {
                    "delete": self.settings.allow_delete,
                    "restart": bool(control and control.can_restart),
                    "engine_settings": bool(control and control.can_apply_settings),
                },
                "engine_environment": None,
                "engine_settings": None,
                "out_of_service": self.out_of_service(),
                "error": said,
            }
        self.facts_failing = False
        return found

    async def aclose(self) -> None:
        if self.looking is not None and not self.looking.done():
            self.looking.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self.looking
        if self.installer is not None:
            # The server is left running: it outlives the agent, which knows it again on return.
            await self.installer.aclose()
        if self.work is not None:
            await self.work.aclose()
        await self.client.aclose()


def _of(given: Any, engine: str) -> Any:
    """A test's stand-in for one engine: given by engine, or one for every engine."""
    return given.get(engine) if isinstance(given, Mapping) else given


def create_app(
    settings: Settings,
    *,
    probes: Optional[Probes] = None,
    engine_transport: Any = None,
    state_path: Optional[Path] = None,
    installer: Any = None,
    vllm_sets: Optional[Sequence[vllm_install.LockedSet]] = None,
    patient_probes: Optional[Probes] = None,
) -> Starlette:
    """The agent, running the one engine its settings name or each of several (D214).

    `state_path` is `<settings>.state.json`: each engine's state file is named beside it
    (`engine_state.path_for`), and that file — an earlier agent's — is carried into its engine's on
    first start (`engine_state.carry_over`). `engine_transport` and `installer` stand in for an
    engine's own, by engine or for every engine; `installer` replaces the one an engine's settings
    would make, `vllm_sets` the locked sets an agent of `auto` chooses by, and `patient_probes` what
    it asks again where the cards could not be read (`choose_at_start`) — for a test, which points
    them at a fake repository, fake programs and a machine of its own."""
    probes = probes or Probes()
    # Where the owner keeps the hub's token, if they do (D307): every engine's fetch reads it there,
    # at each use, where this agent's environment has none. Said now if the file will not do.
    modelhub.use_token_file(settings.hub_token_file)

    choice: Optional[dict[str, Any]] = None
    chosen_before: Optional[Path] = None
    recorded: Optional[str] = None
    if settings.engines is None and settings.engine == AUTO:
        # Chosen once, as the agent starts, from the machine alone (D161); from then on this agent
        # is exactly one configured with the engine it chose — its directory, facts and installer.
        chosen_before = engine_dir_for(engines_dir_of(settings), settings) / CHOICE_FILE
        recorded = recorded_choice(chosen_before)
        choice = choose_at_start(probes, settings.models_path, recorded=recorded, sets=vllm_sets, patient=patient_probes)
        settings = dataclasses.replace(settings, engine=choice["engine"])
        log.info("engine: auto chose %s%s", choice["engine"],
                 f" ({'; '.join(choice['reasons'])})" if choice["reasons"] else "")

    names = settings.engine_names()
    if state_path is not None:
        # An earlier agent's one state file is its one engine's — for an agent of `auto`, the
        # engine it ran before; with several engines, not to be told (D214 (5)).
        engine_state.carry_over(state_path, names, (recorded or names[0]) if len(names) == 1 else None)
        # An engine named under `engines:` whose models were kept elsewhere before (D214 (1)).
        engine_state.refuse_a_moved_store(state_path, settings)
        # Where each engine's models are kept now, in a file that does not say it yet — one carried
        # over or renamed from before — or says where they were before its owner moved them, so a
        # later start reads it, not the disk (D298).
        for name in names:
            engine_state.note_where(engine_state.path_for(state_path, name), settings.for_engine(name).models_path)

    #: The machine's one turn at its disk (D214 (5)). Pulls take it on every agent — one at a time,
    #: whichever engine's, as one engine's always were. On an agent of several engines an engine's
    #: install and a file the pool sends take it too, so one large write runs at a time and the
    #: disk floor holds across engines; an agent of one engine installs and takes files beside its
    #: pulls, as it always did — nothing else of its own is on that disk.
    pull_lock = asyncio.Lock()
    several = len(names) > 1
    units: dict[str, EngineUnit] = {
        name: EngineUnit(
            settings.for_engine(name), probes=probes, transport=_of(engine_transport, name),
            state_path=engine_state.path_for(state_path, name) if state_path is not None else None,
            installer=_of(installer, name), pull_lock=pull_lock, install_turn=pull_lock if several else None,
            choice=choice, chosen_before=chosen_before,
        )
        for name in names
    }
    #: The one engine, where the agent runs one: it speaks protocol 1 for it as it always did,
    #: beside 2. An agent of several speaks 2 alone (D214 (4)).
    only = next(iter(units.values())) if len(units) == 1 else None
    protocols = PROTOCOLS if only is not None else ("2",)

    #: The machine's cards, looked at off the facts call (D330).
    cards = CardReader(probes)

    #: The machine's identity, kept once read: it does not change while this agent runs (D273).
    #: One not read is read again with the next facts — a probe may fail once.
    identity: list[str] = []

    def machine() -> Optional[str]:
        if not identity:
            found = machine_identity(probes)
            if found is None:
                return None
            identity.append(found)
        return identity[0]

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        # The first look at the cards, begun now, so the pool's first facts call finds it made.
        cards.begin()
        keepers = [asyncio.create_task(unit.keep_running(), name=f"gpm-agent:keeping:{unit.name}")
                   for unit in units.values() if unit.installer is not None]
        # What the machine's hub token may do, asked once as the agent starts (D216 (5)).
        asking = [asyncio.create_task(check(), name=f"gpm-agent:hub-token:{unit.name}")
                  for unit in units.values() if (check := getattr(unit.engine, "check_hub_token", None)) is not None]
        try:
            yield
        finally:
            for task in asking:
                if not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task
            for task in keepers:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            await cards.aclose()
            # Every engine closed, whatever another's closing raised; the first such error is
            # still raised, as an agent of one engine's always was.
            failed: Optional[BaseException] = None
            for unit in units.values():
                try:
                    await unit.aclose()
                except Exception as problem:
                    failed = failed or problem
            if failed is not None:
                raise failed

    def refusal(request: Request) -> Optional[JSONResponse]:
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not token:
            return _error(401, "unauthorized", "the agent requires its agent key")
        foreign = FOREIGN_PREFIXES.get(token.split("_", 1)[0])
        if foreign and not settings.accepts(token):
            # Said plainly: a pool key pasted here is a mistake worth naming, and neither
            # of the pool's keys may ever drive a host.
            return _error(403, "wrong_key_role", f"that is {foreign}; the agent accepts only its own agent key")
        if not settings.accepts(token):
            return _error(401, "unauthorized", "unknown agent key")
        return None

    def machine_facts(reading: CardReading) -> dict[str, Any]:
        """The machine's part of the facts, whatever engines it runs — its cards as `reading`, a
        whole look at them, found them."""
        found = facts_module.machine_with(probes, reading.accelerators)
        works = [unit.work for unit in units.values() if unit.work is not None]
        unread = _unread_by_kind(probes, found, works, shutil.which, reading.here_and_unread)
        if any(unread.values()) and found.get("capabilities"):
            # Cards of one make read while another make's could not be (D302): what this look did
            # read is not said as all the machine has — the pool would take the rest for gone.
            found["capabilities"] = None
        return {
            **found,
            # An NVIDIA or AMD driver here whose cards this agent has read before and this look
            # could not (D289 (7), D302): "none" in `capabilities` is then a fault, not a machine
            # with no card, and the pool does not narrow this machine's set on it — the builds that
            # need the cards would be dropped and deleted. A driver whose cards were never read here
            # (installed on a machine without one) is not flagged: that machine is given the builds
            # without a card. By kind too (`_unread_by_kind`): false only where that kind's cards
            # were read or its driver is not here, null for such a driver never read from — which
            # the pool does not take for a driver removed. The machine's, said once for every
            # engine it runs.
            "cards_unread": any(unread.values()),
            "cards_unread_by_kind": unread,
            # How long ago, in seconds, the look these cards — and the two flags above — come from
            # ended (D330): a look whose tools were slow is answered with the last whole one.
            "cards_read_age_s": round(max(0.0, cards.clock() - reading.at), 1),
            # Which machine this is, as a hash (D273): the pool takes hosts that report the same
            # one for engines sharing a machine's memory. None where it cannot be read.
            "machine_id": machine(),
            "min_free_disk_bytes": int(settings.min_free_disk_gb * 1e9),
        }

    async def facts_in(protocol: str) -> dict[str, Any]:
        """The facts as `protocol` gives them. 1: today's — the machine and its one engine, side by
        side. 2: the machine, and each engine by name under `engines`."""

        async def engines_part() -> dict[str, Any]:
            if protocol == "1":
                # The machine and its one engine side by side, as they always were.
                return await only.facts()
            # Each engine apart: one whose facts cannot be read says so in its own section, and
            # the others' stand as they are (D214 (5)).
            parts = await asyncio.gather(*(unit.facts_or_failure() for unit in units.values()))
            return {"allows": {"delete": settings.allow_delete}, "engines": dict(zip(units, parts, strict=True))}

        # The cards are looked at while the engines are asked: neither waits on the other.
        reading, engines = await asyncio.gather(cards.latest(), engines_part())
        body: dict[str, Any] = {
            # The protocol of this answer, and every one this agent speaks (D214 (4)); its identity.
            "agent": {"version": __version__, "protocol": protocol, "protocols": list(protocols),
                      "id": settings.agent_id},
            **machine_facts(reading),
        }
        body.update(engines)
        return body

    async def facts_v1(request: Request) -> JSONResponse:
        refused = refusal(request)
        if refused is not None:
            return refused
        # An agent of several engines answers here too, with protocol 2's facts: a pool that speaks
        # only protocol 1 reads `agent.protocol` and refuses this agent in its own words (D214 (4)).
        return JSONResponse(await facts_in("1" if only is not None else "2"))

    async def facts_v2(request: Request) -> JSONResponse:
        refused = refusal(request)
        if refused is not None:
            return refused
        return JSONResponse(await facts_in("2"))

    def one_engine(verb: Callable[[Request, EngineUnit], Awaitable[JSONResponse]]) -> Callable[[Request], Awaitable[JSONResponse]]:
        """A verb of protocol 1: its one engine's, as it always was. An agent of several engines
        refuses it — it speaks protocol 2 alone (D214 (4))."""

        async def answer(request: Request) -> JSONResponse:
            refused = refusal(request)
            if refused is not None:
                return refused
            if only is None:
                return _error(
                    404, "several_engines",
                    f"this agent runs several engines ({', '.join(units)}) and speaks protocol 2 for them, "
                    "under /agent/v2/engines/<engine>/; a pool that speaks only protocol 1 cannot drive it — "
                    "upgrade the pool, or run an agent per engine",
                )
            return await verb(request, only)

        return answer

    def by_engine(verb: Callable[[Request, EngineUnit], Awaitable[JSONResponse]]) -> Callable[[Request], Awaitable[JSONResponse]]:
        """A verb of protocol 2, for the engine its path names: one of those this agent runs — the
        closed list its settings name — and nothing else (D214 (4))."""

        async def answer(request: Request) -> JSONResponse:
            refused = refusal(request)
            if refused is not None:
                return refused
            unit = units.get(request.path_params["engine"])
            if unit is None:
                return _error(404, "no_such_engine", f"this agent runs {', '.join(units)} and no other engine")
            return await verb(request, unit)

        return answer

    async def _models(request: Request, unit: EngineUnit, act: str) -> JSONResponse:
        work = unit.work
        if work is None:
            return _error(501, "unknown_engine", f"this agent does not know the engine {unit.name!r}")
        try:
            body = await request.json()
        except ValueError:
            return _error(400, "bad_request", "the body must be JSON")
        try:
            if act == "unload":
                return JSONResponse(await work.unload(body))
            return JSONResponse(await (work.apply(body) if act == "apply" else work.delete(body)))
        except Refused as no:
            return _error(no.status, no.error, no.detail)

    async def engine_restart(request: Request, unit: EngineUnit) -> JSONResponse:
        if unit.control is None:
            return _error(501, "unknown_engine", f"this agent does not know the engine {unit.name!r}")
        try:
            body = await request.json()
        except ValueError:
            return _error(400, "bad_request", "the body must be JSON")
        try:
            return JSONResponse(await unit.control.act(body))
        except Refused as no:
            return _error(no.status, no.error, no.detail)

    async def engine_version(request: Request, unit: EngineUnit) -> JSONResponse:
        """Work toward an engine version, and switch to it when asked (D151). Answers at once."""
        if unit.engine is None:
            return _error(501, "unknown_engine", f"this agent does not know the engine {unit.name!r}")
        if unit.installer is None:
            return _error(
                403, "installs_not_allowed",
                "this machine's owner has not set install_engines: true in the agent's settings "
                "(`gpm-agent init --install-engines`); the pool cannot change that",
            )
        try:
            body = await request.json()
        except ValueError:
            return _error(400, "bad_request", "the body must be JSON")
        try:
            version, switch = installs.validated(body)
            return JSONResponse(await unit.installer.want(version, switch))
        except Refused as no:
            return _error(no.status, no.error, no.detail)

    async def model_file(request: Request, unit: EngineUnit) -> JSONResponse:
        """A file the pool sends this engine (S15, D182): its bytes, and one header — its sha256.
        Never a name, a path or a URL: it is kept by its hash, and only if the bytes match it and
        free disk stays above the owner's floor."""
        engine, work = unit.engine, unit.work
        receive = getattr(engine, "receive_file", None)
        if receive is None:
            return _error(409, "no_files", f"{unit.name} takes no files from the pool; its builds come from a hub")
        digest = request.headers.get("x-gpm-sha256", "")
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            return _error(400, "bad_digest", "send the file's sha256, 64 lower-case hex digits, in X-GPM-SHA256")
        try:
            length = int(request.headers.get("content-length", ""))
        except ValueError:
            return _error(411, "length_required", "send the file's length")
        # One large write at a time on an agent of several engines (D214 (5)): a turn not had at once
        # is said, not waited for — a pull may take an hour, and the pool sends the file again later.
        # An agent of one engine takes the file beside its pulls, as it always did.
        turn = pull_lock if several else None
        if turn is not None:
            try:
                async with asyncio.timeout(UPLOAD_WAITS_S):
                    await turn.acquire()
            except TimeoutError:
                return _error(409, "busy", "another download is writing to this machine's disk — a pull, or an "
                              "engine being installed; the file is taken once it ends")
        try:
            free = disk(probes, unit.settings.models_path)["free_bytes"]
            floor = int(settings.min_free_disk_gb * 1e9)
            if free is not None and free - length < floor:
                return _error(507, "disk_floor", f"the file would leave less than the owner's floor of {settings.min_free_disk_gb} GB free")
            # What was on disk before: a file this agent writes now is one it fetched (D289); one
            # already here is not recorded by this call.
            before = ({m.get("tag") for m in (await engine.describe(unit.client)).get("models_on_disk", [])
                       if isinstance(m, dict)} if work is not None else set())

            def stalled() -> Refused:
                return Refused(408, "upload_stalled", f"nothing of the file came for {UPLOAD_STALL_S:.0f} s, so it was "
                               "stopped and nothing kept; it is sent again later")

            try:
                tag = await receive(digest, length, modelhub.until_stalled(request.stream(), UPLOAD_STALL_S, stalled))
            except Refused as no:
                return _error(no.status, no.error, no.detail)
        finally:
            if turn is not None:
                turn.release()
        if work is not None and tag not in before:
            work.note_received(tag)
        return JSONResponse({"tag": tag, "on_disk": True})

    async def hold_models(request: Request, unit: EngineUnit) -> JSONResponse:
        return await _models(request, unit, "apply")

    async def delete_model(request: Request, unit: EngineUnit) -> JSONResponse:
        return await _models(request, unit, "delete")

    async def unload_model(request: Request, unit: EngineUnit) -> JSONResponse:
        """Unload one idle model the pool named, held on demand (D274): a tag, nothing else."""
        return await _models(request, unit, "unload")

    async def beat(request: Request) -> JSONResponse:
        """Postpone the dead-man timer, on a host the pool created (D63).

        No body, and nothing to get wrong: it touches one file. A machine nobody rented has no
        timer, so there is nothing here to beat and the verb says so.
        """
        if not settings.heartbeat_file:
            return _error(409, "no_timer", "this machine carries no dead-man timer")
        path = Path(settings.heartbeat_file).expanduser()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        except OSError as exc:
            return _error(500, "heartbeat_failed", f"the timer's file could not be touched: {exc}")
        return JSONResponse({"beat": True, "at": time.time()})

    async def heartbeat_v1(request: Request, unit: EngineUnit) -> JSONResponse:
        return await beat(request)

    async def heartbeat_v2(request: Request) -> JSONResponse:
        refused = refusal(request)
        if refused is not None:
            return refused
        return await beat(request)

    v1, v2 = "/agent/v1", "/agent/v2"
    scoped = f"{v2}/engines/{{engine}}"
    app = Starlette(
        routes=[
            # Protocol 1: the machine and its one engine (§7).
            Route(f"{v1}/facts", facts_v1, methods=["GET"]),
            # The tag travels in the body, never the path: tags contain ':' and '/'.
            Route(f"{v1}/models", one_engine(hold_models), methods=["PUT"]),
            Route(f"{v1}/models", one_engine(delete_model), methods=["DELETE"]),
            # Unload one idle model held on demand, to give its memory back (D274); never a delete.
            Route(f"{v1}/models/unload", one_engine(unload_model), methods=["POST"]),
            # Restart the engine with the owner's command; optionally after writing settings.
            Route(f"{v1}/engine", one_engine(engine_restart), methods=["POST"]),
            # Postpones a shutdown the pool could equally cause by going silent (D63).
            Route(f"{v1}/heartbeat", one_engine(heartbeat_v1), methods=["POST"]),
            # A version from the agent's own table, never a URL or a path (D151).
            Route(f"{v1}/engine/version", one_engine(engine_version), methods=["PUT"]),
            # A file the pool sends, kept by its hash alone (S15, D182).
            Route(f"{v1}/model-file", one_engine(model_file), methods=["PUT"]),
            # Protocol 2 (D214 (4)): the same verbs, the machine's at its root and each engine's
            # under its name — a name from the agent's own settings, never a path or a command.
            Route(f"{v2}/facts", facts_v2, methods=["GET"]),
            Route(f"{v2}/heartbeat", heartbeat_v2, methods=["POST"]),
            Route(f"{scoped}/models", by_engine(hold_models), methods=["PUT"]),
            Route(f"{scoped}/models", by_engine(delete_model), methods=["DELETE"]),
            Route(f"{scoped}/models/unload", by_engine(unload_model), methods=["POST"]),
            Route(f"{scoped}/engine", by_engine(engine_restart), methods=["POST"]),
            Route(f"{scoped}/engine/version", by_engine(engine_version), methods=["PUT"]),
            Route(f"{scoped}/model-file", by_engine(model_file), methods=["PUT"]),
        ],
        lifespan=lifespan,
    )
    #: Each engine this agent runs, by name (D214 (5)).
    app.state.engines = units
    #: The machine's cards, looked at off the facts call (D330) — what a test reaches for.
    app.state.cards = cards
    # The one engine's, where it runs one — what a test reaches for.
    app.state.work = only.work if only is not None else None
    app.state.installer = only.installer if only is not None else None
    #: One look at the engine this agent runs, as its own clock takes them — for a test, which
    #: serves the app without its lifespan.
    app.state.look = only.look if only is not None and only.installer is not None else None
    return app
