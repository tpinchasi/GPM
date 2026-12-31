"""What this machine is — the facts an engine's API cannot report.

docs/spec/host-agent.md §3. Read-only, cheap and unprivileged. Every probe of the outside world
goes through `Probes`, so the whole module is tested without the hardware it describes: a test
supplies what `nvidia-smi` would have printed. One probe is the engine image's rather than the
machine's — whether vLLM's interpreter imports its audio extra (D146) — and is tested against
stand-ins for that interpreter instead.

A probe that fails reports *nothing* for that fact, never a guess: an absent accelerator list
means "could not tell", and the pool does not derive a capability from silence.
"""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import hashlib
import io
import json
import os
import platform
import re
import selectors
import shutil
import signal
import subprocess
import threading
import time
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

from .platform import CREATE_NO_WINDOW, program_environment

_TIMEOUT_S = 5

#: The most of a probe's output that is read — a program's, or one of the system's files (D330).
#: Every answer a probe is asked for is a few lines, a card's or a file's; a program that prints
#: without end — a tool caught in a loop — is stopped once it passes this, and its answer is none,
#: so it can never grow the agent by more than this while it runs.
OUTPUT_LIMIT_BYTES = 1024 * 1024
#: How much of a program's output is taken at a time, and how long a stopped one is waited for.
_CHUNK_BYTES = 65536
_REAP_S = 2.0

#: Where the kernel's files about this machine's devices are: always `/sys`, by the kernel's own
#: rule for programs that read them. A test points a `Probes` at a tree of its own.
SYSFS = "/sys"
#: Where the kernel's device nodes are, read for which AMD cards this agent was given.
DEV = "/dev"


class ToolRuns:
    """The programs the probes run, while they run and after one could not be stopped
    (D330).

    A run that does not end in time, or prints past the limit, has its whole process group
    killed. A program that does not die even then — `nvidia-smi` stuck in the kernel once a card
    has fallen off the bus — is kept here until it does, and the same command, its same
    arguments, is not started again while it lives: a machine with a dead card does not pile them
    up, look after look. Nothing else is held back — a run that was stopped and died is asked
    again at once, as before. A run so withheld is no answer, and is noted for the thread that
    asked (`noting`), so that it is never taken for "no card": a look at the cards answers with the
    look before it, Ollama's runner keeps the cards it had, and a patient asking waits for it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        #: A command whose stopped run is still alive, by its arguments.
        self._stuck: dict[tuple[str, ...], Any] = {}
        #: Every run under way — stopped all at once as the agent stops (`stop_all`).
        self._running: set[Any] = set()
        self._closing = False
        self._noted = threading.local()

    def withheld(self, command: Sequence[str]) -> Optional[str]:
        """Why `command` is not to be run now, or None."""
        key = tuple(command)
        with self._lock:
            if self._closing:
                return "the agent is stopping"
            stuck = self._stuck.get(key)
            if stuck is not None:
                if stuck.poll() is None:
                    return f"{os.path.basename(key[0])}, stopped before, is still running"
                del self._stuck[key]
            return None

    def note_withheld(self, why: str) -> None:
        noted = getattr(self._noted, "said", None)
        if noted is not None:
            noted.append(why)

    def started(self, process: Any) -> bool:
        """Count a run under way — or False where the agent began stopping meanwhile."""
        with self._lock:
            if self._closing:
                return False
            self._running.add(process)
            return True

    def ended(self, command: Sequence[str], process: Any, *, stopped: bool) -> None:
        """A run is over: ended by itself, or stopped — and perhaps not dead even so."""
        with self._lock:
            self._running.discard(process)
            if stopped and process.poll() is None:
                self._stuck[tuple(command)] = process

    def stop_all(self) -> None:
        """Stop every run under way, and start no other until `reopen`: the agent is stopping."""
        with self._lock:
            self._closing = True
            running = list(self._running)
        for process in running:
            _kill(process)

    def reopen(self) -> None:
        with self._lock:
            self._closing = False

    @contextlib.contextmanager
    def noting(self) -> Iterator[list[str]]:
        """What runs this thread asked for were withheld, while the block runs — said to any
        block around it too."""
        said: list[str] = []
        before = getattr(self._noted, "said", None)
        self._noted.said = said
        try:
            yield said
        finally:
            self._noted.said = before
            if before is not None:
                before.extend(said)


#: The probes' own runs.
TOOLS = ToolRuns()
#: Whether a program's output is read by a thread of its own: where a pipe cannot be waited on
#: without blocking (Windows).
_READ_BY_THREAD = os.name == "nt"


def _kill(process: Any) -> None:
    """Kill a program a probe started and everything it started: its process group, on a POSIX
    system, where it was started leading one of its own."""
    group = getattr(process, "gpm_group", False)
    try:
        if group:
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except (OSError, AttributeError):
        pass


def _stop(process: Any) -> None:
    """Kill a program a probe started, and reap it — never waiting long. It may outlive this, in
    the kernel's hands (`ToolRuns`)."""
    _kill(process)
    try:
        process.wait(timeout=_REAP_S)
    except (OSError, subprocess.TimeoutExpired):
        pass


def _read_ready(fd: int, timeout_s: float, limit_bytes: int) -> Optional[bytes]:
    """What a pipe gave until its end, waiting for each part at most until `timeout_s` from now —
    or None, past the limit or the time. The pipe is read without blocking, so no reader is ever
    left waiting on it however long the program, or a program it started, holds its other end."""
    deadline = time.monotonic() + timeout_s
    chunks: list[bytes] = []
    taken = 0
    os.set_blocking(fd, False)
    with selectors.DefaultSelector() as selector:
        selector.register(fd, selectors.EVENT_READ)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            if not selector.select(remaining):
                continue
            try:
                chunk = os.read(fd, _CHUNK_BYTES)
            except BlockingIOError:
                continue
            if not chunk:
                return b"".join(chunks)
            taken += len(chunk)
            if taken > limit_bytes:
                return None
            chunks.append(chunk)


def _read_by_thread(stream: Any, timeout_s: float, limit_bytes: int) -> tuple[Optional[bytes], threading.Thread]:
    """The same, where a pipe cannot be waited on without blocking (Windows): read by a thread of
    its own, which ends once the program — killed, with what it started — closes its end. The
    thread is given back: the stream is not to be closed while it still reads, since closing
    waits for the read it is blocked in."""
    chunks: list[bytes] = []
    over = threading.Event()

    def read() -> None:
        taken = 0
        try:
            while True:
                chunk = stream.read1(_CHUNK_BYTES)
                if not chunk:
                    return
                taken += len(chunk)
                if taken > limit_bytes:
                    over.set()
                    return
                chunks.append(chunk)
        except (OSError, ValueError):
            over.set()  # the pipe broke: what was read is not the whole answer

    reader = threading.Thread(target=read, name="gpm-agent:probe-output", daemon=True)
    reader.start()
    reader.join(timeout_s)
    return (None if reader.is_alive() or over.is_set() else b"".join(chunks)), reader


def _output(process: Any, timeout_s: float, limit_bytes: int) -> tuple[Optional[bytes], bool]:
    """What `process` printed, once it has ended within `timeout_s`, and whether it had to be
    stopped — None, and stopped, where it printed more than `limit_bytes` or did not end in time.
    The program is killed before its output is closed, and the output closed here — but for a
    reader thread still blocked on a program that would not die, which holds it."""
    deadline = time.monotonic() + timeout_s
    stream = process.stdout
    fd: Optional[int] = None
    if not _READ_BY_THREAD:
        try:
            fd = stream.fileno()
        except (OSError, ValueError, AttributeError):
            fd = None
    reader: Optional[threading.Thread] = None
    try:
        if fd is not None:
            output = _read_ready(fd, timeout_s, limit_bytes)
        else:
            output, reader = _read_by_thread(stream, timeout_s, limit_bytes)
        if output is None:
            _stop(process)
            if reader is not None:
                reader.join(_REAP_S)  # killed, its end of the pipe closes and the read ends
    finally:
        if reader is None or not reader.is_alive():
            with contextlib.suppress(OSError, ValueError):
                stream.close()
    if output is None:
        return None, True
    try:
        process.wait(timeout=max(0.1, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        _stop(process)  # it closed its output and went on running
        return None, True
    return output, False


def _run(
    command: Sequence[str],
    *,
    system: Callable[[], str] = platform.system,
    which: Callable[[str], Optional[str]] = shutil.which,
    popen: Callable[..., Any] = subprocess.Popen,
    timeout_s: float = _TIMEOUT_S,
    limit_bytes: int = OUTPUT_LIMIT_BYTES,
    tools: Optional[ToolRuns] = None,
) -> Optional[str]:
    """Output of a fixed, argument-list command, or None. Never a shell, never input from
    the pool: every command this module runs is a literal written here. `timeout_s` is longer only
    where an agent of `auto` asks again, as it starts, about cards it could not read (`app`).

    At most `limit_bytes` of what it prints is read (D330): past that, or past its time,
    the program and everything it started are killed and the answer is none — a list of cards cut
    short is not a list of the cards. A command whose stopped run is still alive is not run again
    while it lives (`ToolRuns`). What it prints on its error stream is not read at
    all. The output is read as text in the system's own encoding, as Python reads a program's
    text, so output that is not text raises `ValueError` as it did (AMD's tools are asked through
    `_asked`, which takes that for no answer).

    On Windows with no console window: the agent started at logon runs under `pythonw.exe`, which
    has none, so each console program it starts — `nvidia-smi`, on every facts call — would open
    a window of its own on the owner's screen."""
    tools = tools or TOOLS
    if which(command[0]) is None:
        return None
    why = tools.withheld(command)
    if why is not None:
        tools.note_withheld(why)
        return None
    windows = system() == "Windows"
    options: dict[str, Any] = {"creationflags": CREATE_NO_WINDOW} if windows else {"start_new_session": True}
    try:
        process = popen(
            list(command), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, **options
        )
    except OSError:
        return None
    process.gpm_group = not windows and hasattr(os, "killpg")
    if not tools.started(process):
        _stop(process)
        tools.ended(command, process, stopped=True)
        return None
    stopped = True
    try:
        output, stopped = _output(process, timeout_s, limit_bytes)
    finally:
        tools.ended(command, process, stopped=stopped)
    if output is None or process.returncode != 0:
        return None
    # As `subprocess` reads a program's text: the locale's encoding, every line ending as "\n".
    return io.TextIOWrapper(io.BytesIO(output)).read()


def _read(path: str) -> Optional[str]:
    """One of the system's files, whole — or None where it cannot be read, or is longer than any
    such file is (`OUTPUT_LIMIT_BYTES`), or is not text."""
    try:
        with open(path, "rb") as handle:
            data = handle.read(OUTPUT_LIMIT_BYTES + 1)
        if len(data) > OUTPUT_LIMIT_BYTES:
            return None
        return io.TextIOWrapper(io.BytesIO(data), encoding="utf-8").read()
    except (OSError, ValueError):
        return None


class MemoryStatus(ctypes.Structure):
    """Windows' `MEMORYSTATUSEX`, as `GlobalMemoryStatusEx` fills it: two 32-bit numbers, then
    seven 64-bit ones, 64 bytes in all. Of the 64-bit ones only the first two are read: physical
    memory in total, and available."""

    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def _windows_memory(kernel32: Any = None) -> Optional[tuple[int, int]]:
    """Total and available physical memory, in bytes, from Windows' own `GlobalMemoryStatusEx` —
    or None anywhere else, or when the call fails. A library call, not a command: Windows has no
    `/proc/meminfo`, and nothing it ships prints these numbers in a form meant to be read."""
    if kernel32 is None:
        windll = getattr(ctypes, "windll", None)  # only Windows' ctypes has it
        if windll is None:
            return None
        kernel32 = windll.kernel32
    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(MemoryStatus)
    try:
        if not kernel32.GlobalMemoryStatusEx(ctypes.pointer(status)):
            return None
    except OSError:
        return None
    return status.ullTotalPhys, status.ullAvailPhys


@dataclasses.dataclass
class Probes:
    """The outside world, injectable."""

    system: Callable[[], str] = platform.system
    machine: Callable[[], str] = platform.machine
    run: Callable[[Sequence[str]], Optional[str]] = _run
    read: Callable[[str], Optional[str]] = _read
    disk_usage: Callable[[str], Any] = shutil.disk_usage
    #: Total and available memory on Windows, or None.
    windows_memory: Callable[[], Optional[tuple[int, int]]] = _windows_memory
    #: Where the kernel's files about devices are (`SYSFS`), and its device nodes (`DEV`), read
    #: for AMD's cards (D302).
    sysfs: str = dataclasses.field(default_factory=lambda: SYSFS)
    dev: str = dataclasses.field(default_factory=lambda: DEV)
    #: What AMD's tools last said of the cards here, and by this clock when (`amd_cards`).
    kept: dict[str, Any] = dataclasses.field(default_factory=dict)
    clock: Callable[[], float] = time.monotonic


def _int(text: Optional[str]) -> Optional[int]:
    try:
        return int(str(text).strip())
    except (TypeError, ValueError):
        return None


def memory(probes: Probes) -> dict[str, Optional[int]]:
    """Total and available system memory, in bytes."""
    if probes.system() == "Darwin":
        total = _int(probes.run(["sysctl", "-n", "hw.memsize"]))
        # What macOS says it can give: the share of memory it counts free, its file cache and what
        # it would compress included (D251); `vm_stat`'s pages only where that cannot be read.
        level = _int(probes.run(["sysctl", "-n", "kern.memorystatus_level"]))
        if total is not None and level is not None and 0 <= level <= 100:
            return {"total_bytes": total, "available_bytes": total * level // 100}
        available = None
        stats = probes.run(["vm_stat"])
        if stats:
            page = 4096
            first = stats.splitlines()[0]
            if "page size of" in first:
                page = _int(first.split("page size of")[1].split("bytes")[0]) or page
            counts = {}
            for line in stats.splitlines()[1:]:
                name, _, value = line.partition(":")
                counts[name.strip()] = _int(value.strip().rstrip("."))
            # Free, plus what the system would give up without paging anything out.
            reclaimable = [counts.get(k) for k in ("Pages free", "Pages inactive", "Pages purgeable")]
            if all(v is not None for v in reclaimable):
                available = sum(reclaimable) * page
        return {"total_bytes": total, "available_bytes": available}

    if probes.system() == "Windows":
        both = probes.windows_memory()
        if both is None:
            return {"total_bytes": None, "available_bytes": None}
        return {"total_bytes": both[0], "available_bytes": both[1]}

    info = probes.read("/proc/meminfo")
    if not info:
        return {"total_bytes": None, "available_bytes": None}
    fields = {}
    for line in info.splitlines():
        name, _, rest = line.partition(":")
        kilobytes = _int(rest.strip().split(" ")[0])
        fields[name] = kilobytes * 1024 if kilobytes is not None else None
    return {"total_bytes": fields.get("MemTotal"), "available_bytes": fields.get("MemAvailable")}


#: What an NVIDIA card's compute capability and its driver's version look like as `nvidia-smi`
#: prints them ("8.6", "575.51.03"); anything else is not taken for one.
_CAPABILITY = re.compile(r"\d+\.\d+")
_DRIVER = re.compile(r"\d+(\.\d+)+")

#: The query for each card's name and memory, the one every NVIDIA driver answers.
NVIDIA_CARDS = ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
#: Each card's compute capability and the driver's version (D157, D161), asked apart: a driver
#: too old to know `compute_cap` refuses the whole query it is in, and must not cost the card its
#: name and memory. Where it refuses, the driver's version is asked alone (`NVIDIA_DRIVER`).
NVIDIA_DETAILS = ["nvidia-smi", "--query-gpu=compute_cap,driver_version", "--format=csv,noheader"]
NVIDIA_DRIVER = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]

#: The same details with how each card runs now (D396), in one run of the tool: its temperature, its
#: core clock and the most that may be, and how busy it is — with what holds the clock down, under
#: the name newer tools have for it, under the older name, or, for a tool that knows neither, left
#: out. The tool refuses a whole query for one field it does not know,
#: so the forms are asked in this order and the one it answered is kept (`_nvidia_details_now`).
_NVIDIA_NOW = ("compute_cap,driver_version,temperature.gpu,clocks.current.graphics,clocks.max.graphics,"
               "utilization.gpu")
NVIDIA_DETAILS_NOW = [
    ["nvidia-smi", f"--query-gpu={_NVIDIA_NOW}{reasons}", "--format=csv,noheader,nounits"]
    for reasons in (",clocks_event_reasons.active", ",clocks_throttle_reasons.active", "")
]
#: How long the form the tool answered — or that it answered none — is kept before all are tried
#: again: a driver may be upgraded while the agent runs.
NVIDIA_FORM_KEPT_S = 3600.0

#: What holds an NVIDIA card's clock down, by the bits of the tool's mask (`nvml.h`,
#: `nvmlClocksEventReason…`), in the words the facts say it with.
NVIDIA_HELD_BY = {
    0x001: "idle", 0x002: "application_clocks", 0x004: "power_cap", 0x008: "hardware_slowdown",
    0x010: "sync_boost", 0x020: "software_thermal_slowdown", 0x040: "hardware_thermal_slowdown",
    0x080: "hardware_power_brake", 0x100: "display_clock",
}
_MASK = re.compile(r"0x[0-9a-fA-F]{1,16}")


def _running_now(temperature: Optional[int], clock: Optional[int], most: Optional[int],
                 busy: Optional[int]) -> dict[str, Any]:
    """How a card runs now, as the facts say it (D396): each figure that was read and can be one. One
    that was not is left out — never zero, which would be a cold card or a stopped one."""
    found: dict[str, Any] = {}
    if temperature is not None and 0 < temperature < 200:
        found["temperature_c"] = temperature
    if clock is not None and clock > 0:
        found["core_clock_mhz"] = clock
    if most is not None and most > 0:
        found["core_clock_max_mhz"] = most
    if busy is not None and 0 <= busy <= 100:
        found["busy_percent"] = busy
    return found


def _nvidia_now(parts: Sequence[str]) -> dict[str, Any]:
    """`_running_now` from the last fields of one card's line, with what holds its clock down
    (`clock_held_by`: a list, empty where nothing does) where the tool said."""
    found = _running_now(*(_int(part) for part in parts[:4]))
    if len(parts) > 4 and _MASK.fullmatch(parts[4]):
        mask = int(parts[4], 16)
        held = [word for bit, word in NVIDIA_HELD_BY.items() if mask & bit]
        if mask & ~sum(NVIDIA_HELD_BY):
            held.append("other")
        found["clock_held_by"] = held
    return found


def _nvidia_details_now(probes: Probes, count: int) -> Optional[list[dict[str, Any]]]:
    """Each card's details and how it runs now, or None where the tool answers no form of that
    question — the details are then asked alone, as ever. The form it answered is kept, so a tool
    that refuses one is not asked it at every look; a kept form that fails is forgotten, and costs
    that look its figures and no more. A run that took all its time is no refusal: nothing more is
    tried."""
    kept = probes.kept.get("nvidia")
    if kept is not None and not 0 <= probes.clock() - kept["at"] < NVIDIA_FORM_KEPT_S:
        kept = None
    said: Optional[str] = None
    if kept is not None:
        if kept["form"] is None:
            return None
        said = probes.run(kept["form"])
        if said is None:
            del probes.kept["nvidia"]
    else:
        for form in NVIDIA_DETAILS_NOW:
            began = probes.clock()
            said = probes.run(form)
            if said is not None:
                break
            if probes.clock() - began >= _TIMEOUT_S:
                return None
        probes.kept["nvidia"] = {"form": form if said is not None else None, "at": probes.clock()}
    if said is None:
        return None
    lines = [line for line in said.splitlines() if line.strip()]
    if len(lines) != count:
        return [{} for _ in range(count)]
    details = []
    for line in lines:
        parts = [part.strip() for part in line.split(",")]
        found: dict[str, Any] = {}
        if len(parts) in (6, 7):
            if _CAPABILITY.fullmatch(parts[0]):
                found["compute_capability"] = parts[0]
            if _DRIVER.fullmatch(parts[1]):
                found["driver"] = parts[1]
            found.update(_nvidia_now(parts[2:]))
        details.append(found)
    return details


def _nvidia_details(probes: Probes, count: int) -> list[dict[str, str]]:
    """Each card's compute capability and driver's version, in the order `nvidia-smi` lists the
    cards — nothing for a card whose line does not read as one, and nothing at all where the
    lines are not one a card, since which card each belongs to would then be a guess."""
    said = probes.run(NVIDIA_DETAILS)
    if said is not None:
        lines = [line for line in said.splitlines() if line.strip()]
        if len(lines) != count:
            return [{} for _ in range(count)]
        details = []
        for line in lines:
            capability, _, driver = (part.strip() for part in line.partition(","))
            found = {}
            if _CAPABILITY.fullmatch(capability):
                found["compute_capability"] = capability
            if _DRIVER.fullmatch(driver):
                found["driver"] = driver
            details.append(found)
        return details
    said = probes.run(NVIDIA_DRIVER)
    lines = [line.strip() for line in (said or "").splitlines() if line.strip()]
    if len(lines) != count:
        return [{} for _ in range(count)]
    return [{"driver": line} if _DRIVER.fullmatch(line) else {} for line in lines]


def nvidia_cards(probes: Probes, *, running_now: bool = False) -> Optional[list[dict[str, Any]]]:
    """The NVIDIA cards `nvidia-smi` lists — each with its compute capability and the driver's
    version where those could be read, and, `running_now`, its heat and clock (D396) — or None where
    it did not answer: no driver, or none that works."""
    said = probes.run(NVIDIA_CARDS)
    if said is None:
        return None
    cards = []
    for line in said.splitlines():
        name, _, mebibytes = line.rpartition(",")
        size = _int(mebibytes)
        if name.strip():
            cards.append({
                "kind": "cuda", "name": name.strip(),
                "memory_bytes": size * 1024 * 1024 if size is not None else None, "unified": False,
            })
    if cards:
        found = _nvidia_details_now(probes, len(cards)) if running_now else None
        for card, details in zip(cards, found or _nvidia_details(probes, len(cards)), strict=True):
            card.update(details)
    return cards


# --- AMD's cards (D302) ---

#: AMD's PCI vendor id, and the kernel's driver for its cards — the one ROCm computes through.
AMD_VENDOR = 0x1002
AMD_DRIVER = "amdgpu"
#: The PCI classes a card says it is of: a display controller, or — AMD's data-center cards — a
#: processing accelerator. Read only to tell whether a card is on the bus at all
#: (`amd_card_on_bus`); which devices are listed as cards is the driver's to say, not the class's.
CARD_CLASSES = (0x03, 0x12)

#: AMD's own tool, where it is installed: each card's marketing name and LLVM target, with the
#: card's PCI address to tell which card each is. Nothing else is taken from it: what it says of
#: a card's memory and of the driver's version it reads from the kernel's files, read here too.
AMD_SMI = ["amd-smi", "static", "--asic", "--bus", "--json"]
#: The tool `amd-smi` replaces, asked only for a name `amd-smi` did not give.
ROCM_SMI = ["rocm-smi", "--showproductname", "--csv"]

#: How soon AMD's tools are asked again about cards they left without a name or a target — a
#: tool installed since, a driver still coming up, one that failed — and the longest between two
#: askings: twice as long each time nothing more is learned. Cards they answered whole are not
#: asked about again: a card's name and target do not change while the machine runs, `amd-smi` is
#: a program slow to start, and the pool waits a few seconds for a facts answer.
AMD_TOOLS_ASKED_AGAIN_S = 60.0
AMD_TOOLS_ASKED_AGAIN_MOST_S = 3600.0

#: A PCI address as the kernel names a device's directory: domain, bus, slot and function, in hex.
_PCI_ADDRESS = re.compile(r"([0-9a-f]{4,8}):([0-9a-f]{2}):([0-9a-f]{2})\.([0-7])")
#: A card's render node as the kernel names it (`renderD128`).
_RENDER_NODE = re.compile(r"renderD\d{1,6}")
#: An LLVM target as AMD's tools print one ("gfx942", "gfx90a", "gfx1100"). `amd-smi` prints
#: `gfxffffffffffffffff` for a card whose target it could not read, which is not one.
_TARGET = re.compile(r"gfx[0-9a-f]{3,5}")
#: The `amdgpu` module's own version, where it states one ("6.12.12", or with a packager's suffix).
_MODULE_VERSION = re.compile(r"\d+(\.\d+)+[0-9A-Za-z.+~-]{0,40}")
#: A bare number is no name: `amd-smi` prints a card's id where it knows no name for it.
_BARE_NUMBER = re.compile(r"0x[0-9a-fA-F]+|\d+")
#: The longest name kept, and the most of one of the kernel's files that is read.
_NAME_LENGTH = 100
_FILE_BYTES = 256
#: How many places a tool's output is tried as JSON from: its start, and the lines after it
#: that open a list or an object.
_JSON_STARTS = 8
#: How far above a device's directory its parent is looked for.
_PARENTS = 32


def _said(path: str) -> Optional[str]:
    """The first line of one of the kernel's files, stripped — None where it cannot be read or
    says nothing. Bytes that are not text are replaced rather than raised on: a card's product
    name is read from the card's own memory chip."""
    try:
        with open(path, "rb") as handle:
            lines = handle.read(_FILE_BYTES).decode("utf-8", errors="replace").splitlines()
    except OSError:
        return None
    return (lines[0].strip() if lines else "") or None


def _hex(text: Optional[str]) -> Optional[int]:
    try:
        return int(str(text).strip(), 16)
    except (TypeError, ValueError):
        return None


def _name(value: Any) -> Optional[str]:
    """A card's name as a tool or the kernel said it: one line of printable text, cut to
    `_NAME_LENGTH` — None for anything else, for the tools' "N/A" and for a bare number."""
    if not isinstance(value, str):
        return None
    name = " ".join("".join(c if c.isprintable() else " " for c in value).split())[:_NAME_LENGTH].strip()
    return None if not name or name.upper() == "N/A" or _BARE_NUMBER.fullmatch(name) else name


def _pci_order(address: str) -> tuple[int, ...]:
    return tuple(int(part, 16) for part in address.replace(".", ":").split(":"))


def _amd_pci_devices(root: str) -> list[tuple[str, str]]:
    """AMD's devices on the PCI bus — each one's address and its directory, in the order of the
    addresses — by the kernel's own list of the bus's devices and each one's `vendor` file. A
    card is among them, and so are its sound device and its own bridges."""
    devices = os.path.join(root, "bus", "pci", "devices")
    try:
        addresses = sorted((name for name in os.listdir(devices) if _PCI_ADDRESS.fullmatch(name)), key=_pci_order)
    except OSError:
        return []
    return [(address, os.path.join(devices, address)) for address in addresses
            if _hex(_said(os.path.join(devices, address, "vendor"))) == AMD_VENDOR]


def _driver_of(device: str) -> Optional[str]:
    """The driver that holds a device — the last element of its `driver` link — or None."""
    link = os.path.join(device, "driver")
    return os.path.basename(os.path.realpath(link)) if os.path.lexists(link) else None


def amd_driver_loaded(probes: Probes) -> bool:
    """Whether the kernel has its driver for AMD's cards loaded — with a card or without one."""
    return os.path.isdir(os.path.join(probes.sysfs, "module", AMD_DRIVER))


def amd_card_on_bus(probes: Probes) -> bool:
    """Whether a card of AMD's is on this machine's PCI bus for the `amdgpu` driver to hold: a
    device of AMD's whose `class` is a card's (`CARD_CLASSES`) and which no other driver holds. It
    is there while the driver is being loaded again, or would not load — and gone once the card
    is taken out. A card another driver has — one passed through to a virtual machine, or one
    only the older `radeon` drives — is not this driver's to read."""
    for _, device in _amd_pci_devices(probes.sysfs):
        kind = _hex(_said(os.path.join(device, "class")))
        if kind is not None and (kind >> 16) in CARD_CLASSES and _driver_of(device) in (None, AMD_DRIVER):
            return True
    return False


def _amd_kernel_cards(root: str) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """The cards the kernel's `amdgpu` driver holds, in the order of their PCI addresses, each
    with what the kernel's own files say of it — and, aside, what is read of it and not reported:
    its directory, its PCI device id and revision as numbers, and the product name some cards
    carry. A PCI device is one of them where its `vendor` file says AMD and its `driver` link
    ends in `amdgpu`: a card another driver holds (the old `radeon`), or none, is not one ROCm
    computes on, and a card's sound device is not a card. Nothing else decides — not a name, not
    how much memory it has."""
    version = _said(os.path.join(root, "module", AMD_DRIVER, "version"))
    cards = []
    for address, device in _amd_pci_devices(root):
        if _driver_of(device) != AMD_DRIVER:
            continue
        total, used = (_int(_said(os.path.join(device, name))) for name in ("mem_info_vram_total", "mem_info_vram_used"))
        card: dict[str, Any] = {
            "kind": "rocm", "name": None,
            "memory_bytes": total if total is not None and total >= 0 else None, "unified": False,
            "pci_address": address,
        }
        model = _hex(_said(os.path.join(device, "device")))
        if model is not None and 0 <= model <= 0xFFFF:
            card["device_id"] = f"0x{model:04x}"
        if used is not None and used >= 0:
            card["memory_used_bytes"] = used
        if version is not None and _MODULE_VERSION.fullmatch(version):
            card["driver"] = version
        cards.append((card, {
            "home": os.path.realpath(device),
            "model": model, "revision": _hex(_said(os.path.join(device, "revision"))),
            "product_name": _name(_said(os.path.join(device, "product_name"))),
        }))
    return cards


def _render_nodes(root: str) -> dict[str, list[str]]:
    """The kernel's render nodes (`renderD128`), by the directory of the PCI device each belongs
    to: the nearest directory above the node's own whose subsystem is `pci` — how the kernel's
    rules for reading its files say a device's parent is found."""
    listing, top = os.path.join(root, "class", "drm"), os.path.realpath(os.path.join(root, "devices"))
    try:
        names = sorted(name for name in os.listdir(listing) if _RENDER_NODE.fullmatch(name))
    except OSError:
        return {}
    found: dict[str, list[str]] = {}
    for name in names:
        at = os.path.dirname(os.path.realpath(os.path.join(listing, name)))
        for _ in range(_PARENTS):
            if not at.startswith(top + os.sep):
                break
            if os.path.basename(os.path.realpath(os.path.join(at, "subsystem"))) == "pci":
                found.setdefault(at, []).append(name)
                break
            at = os.path.dirname(at)
    return found


def _amd_cards_given(
    probes: Probes, cards: list[tuple[dict[str, Any], dict[str, Any]]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Of the cards the kernel lists, those this agent's own surroundings were given. The kernel's
    files say what the whole machine holds, to a container as well; a program reaches a card to
    compute on through the kernel's device nodes — `/dev/kfd`, the one ROCm computes through,
    shared by every card, and the card's own render node in `/dev/dri` — and a container holds
    only the nodes it was given. So: none where `/dev/kfd` is not there, and of the rest each
    card one of whose render nodes is — or whose render node the kernel's files do not name,
    which is then not held against it."""
    if not cards or not os.path.exists(os.path.join(probes.dev, "kfd")):
        return []
    nodes = _render_nodes(probes.sysfs)
    return [(card, aside) for card, aside in cards
            if not nodes.get(aside["home"])
            or any(os.path.exists(os.path.join(probes.dev, "dri", name)) for name in nodes[aside["home"]])]


#: NVIDIA's PCI vendor id, and the file its driver's kernel module writes: what says the machine has
#: something of NVIDIA's where `nvidia-smi` does not answer.
NVIDIA_VENDOR = 0x10DE
NVIDIA_DRIVER_FILE = "/proc/driver/nvidia/version"


def nvidia_here(probes: Probes) -> bool:
    """Whether this Linux machine has something of NVIDIA's: its driver's own file, or a card of
    NVIDIA's on the PCI bus (a display or processing device, whichever driver holds it, or none).
    Where it has, an AMD card beside it — a processor's own graphics — is not taken for the card
    vLLM runs on, nor the machine for one of AMD's cards alone (D332)."""
    if probes.read(NVIDIA_DRIVER_FILE) is not None:
        return True
    devices = os.path.join(probes.sysfs, "bus", "pci", "devices")
    try:
        addresses = [name for name in os.listdir(devices) if _PCI_ADDRESS.fullmatch(name)]
    except OSError:
        return False
    for address in addresses:
        device = os.path.join(devices, address)
        kind = _hex(_said(os.path.join(device, "class")))
        if (_hex(_said(os.path.join(device, "vendor"))) == NVIDIA_VENDOR and kind is not None
                and (kind >> 16) in CARD_CLASSES):
            return True
    return False


def amd_cards_given(probes: Probes) -> list[dict[str, Any]]:
    """The AMD cards of this Linux machine as the kernel's files alone say them — the cards
    `amd_cards` lists, in the same order, without asking AMD's tools for a name or a target: what
    is to put an engine on each card needs only which cards, and their memory (D329)."""
    if probes.system() != "Linux":
        return []
    return [card for card, _ in _amd_cards_given(probes, _amd_kernel_cards(probes.sysfs))]


def _asked(probes: Probes, command: Sequence[str]) -> Optional[str]:
    """What one of AMD's tools printed, or None — also where what it printed is not text, which
    is raised as it is read."""
    try:
        return probes.run(command)
    except ValueError:
        return None


def _json(text: Optional[str]) -> Any:
    """What a tool printed, as JSON — read whole, or from a later line that opens a list or an
    object where it printed a warning before it — or None."""
    if not text:
        return None
    starts, at = [0], 0
    for line in text.splitlines(keepends=True):
        if at and line[:1] in ("[", "{"):
            starts.append(at)
        at += len(line)
    for start in starts[:_JSON_STARTS]:
        try:
            return json.loads(text[start:])
        except (ValueError, RecursionError):
            continue
    return None


def _amd_smi_said(text: Optional[str]) -> dict[str, dict[str, str]]:
    """What `amd-smi static --asic --bus --json` says of each card, by the card's PCI address
    (`bus.bdf`): its `asic.market_name` as `name` and its `asic.target_graphics_version` as
    `target`. Its cards are a list — under `gpu_data`, or bare from an older release. A key that
    is missing, renamed or of another shape yields nothing for that fact; a card without an
    address, or an address given twice with different answers, yields nothing at all."""
    said = _json(text)
    rows = said.get("gpu_data") if isinstance(said, dict) else said
    found: dict[str, dict[str, str]] = {}
    twice: set[str] = set()
    for row in rows if isinstance(rows, list) else []:
        bus, asic = (row.get(key) if isinstance(row, dict) else None for key in ("bus", "asic"))
        address = bus.get("bdf") if isinstance(bus, dict) else None
        address = address.strip().lower() if isinstance(address, str) else ""
        if not _PCI_ADDRESS.fullmatch(address) or not isinstance(asic, dict):
            continue
        entry: dict[str, str] = {}
        name, target = _name(asic.get("market_name")), asic.get("target_graphics_version")
        if name is not None:
            entry["name"] = name
        if isinstance(target, str) and _TARGET.fullmatch(target.strip().lower()):
            entry["target"] = target.strip().lower()
        if found.setdefault(address, entry) != entry:
            twice.add(address)
    return {address: entry for address, entry in found.items() if address not in twice}


def _rocm_smi_names(text: Optional[str]) -> dict[tuple[int, int], str]:
    """The name `rocm-smi --showproductname --csv` gives each product, by the product's PCI device
    id and revision: its `Card Series` column by its `Card Model` and `Device Rev` columns, found
    by the header line. By product, not by row — which card a row is, is not said in a way this
    can hold to — and by the revision too, since AMD sells cards of different names under one
    device id. Nothing where the header or a row does not read so (a release that prints no
    revision names no card), or where one product is given two names."""
    rows = [[cell.strip() for cell in line.split(",")] for line in (text or "").splitlines() if line.strip()]
    start = next((at for at, cells in enumerate(rows) if cells[0].lower() == "device"), None)
    if start is None:
        return {}
    header = [cell.lower() for cell in rows[start]]
    if any(column not in header for column in ("card series", "card model", "device rev")):
        return {}
    series, model, revision = (header.index(column) for column in ("card series", "card model", "device rev"))
    names: dict[tuple[int, int], str] = {}
    twice: set[tuple[int, int]] = set()
    for cells in rows[start + 1:]:
        if len(cells) <= max(series, model, revision):
            continue
        device, version, name = _hex(cells[model]), _hex(cells[revision]), _name(cells[series])
        if device is None or version is None or name is None or not 0 <= device <= 0xFFFF or not 0 <= version <= 0xFF:
            continue
        if names.setdefault((device, version), name) != name:
            twice.add((device, version))
    return {product: name for product, name in names.items() if product not in twice}


def _amd_tools_said(
    probes: Probes, cards: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
) -> dict[str, dict[str, str]]:
    """What AMD's tools add to the kernel's cards, by PCI address: a name, and from `amd-smi` the
    LLVM target. Kept while the machine's cards are these, so the tools are not started at every
    look: an answer that names every card and its target is not asked for again, and what was
    learned of a card is never lost to a later asking that failed. Where a card was left without
    either, the tools are asked again (`AMD_TOOLS_ASKED_AGAIN_S`) — a tool installed since, or one
    that failed — and each time nothing more is learned, after twice as long
    (`AMD_TOOLS_ASKED_AGAIN_MOST_S` at most): a card that has no target to give, or a tool that
    hangs, is not asked about every minute for ever."""
    key = [(card["pci_address"], aside["model"], aside["revision"]) for card, aside in cards]
    now, kept = probes.clock(), probes.kept.get("amd")
    same_cards = kept is not None and kept["cards"] == key
    if same_cards and (kept["whole"] or 0 <= now - kept["at"] < kept["for"]):
        return kept["said"]
    before: dict[str, dict[str, str]] = kept["said"] if same_cards else {}
    said = {address: dict(before.get(address, {})) for address, _, _ in key}
    for address, entry in _amd_smi_said(_asked(probes, AMD_SMI)).items():
        if address in said:
            said[address].update(entry)  # its own tool's name for a card, over the older tool's
    if any("name" not in entry for entry in said.values()):
        names = _rocm_smi_names(_asked(probes, ROCM_SMI))
        for address, model, revision in key:
            if (model, revision) in names:
                said[address].setdefault("name", names[(model, revision)])
    wait = AMD_TOOLS_ASKED_AGAIN_S
    if same_cards and said == before:
        wait = min(AMD_TOOLS_ASKED_AGAIN_MOST_S, 2 * kept["for"])
    whole = all({"name", "target"} <= entry.keys() for entry in said.values())
    probes.kept["amd"] = {"cards": key, "at": now, "said": said, "whole": whole, "for": wait}
    return said


#: One of a card's core clocks as its driver lists them (`pp_dpm_sclk`): "1: 2124Mhz *", the star
#: on the one in use.
_CORE_CLOCK = re.compile(r"\s*\w{1,3}:\s*(\d{1,6})\s*mhz\s*(\*?)\s*", re.IGNORECASE)
#: The most of that list that is read, how many sensor directories are looked in, and how many
#: temperatures of each.
_CLOCKS_BYTES = 4096
_SENSOR_DIRECTORIES = 8
_TEMPERATURES = 8


def _amd_now(device: str) -> dict[str, Any]:
    """How an AMD card runs now (D396), from its driver's files in the card's own directory: how busy
    it is (`gpu_busy_percent`), its temperature at its edge — or, from a card that gives none, its
    hottest point's, under a name of its own, since that runs far hotter — and its core clock (`hwmon`), and the most that clock may be
    (`pp_dpm_sclk`). The files do not say what holds a clock down, so nothing is said of it."""
    clocks: list[int] = []
    in_use: Optional[int] = None
    try:
        with open(os.path.join(device, "pp_dpm_sclk"), "rb") as handle:
            for line in handle.read(_CLOCKS_BYTES).decode("ascii", errors="replace").splitlines():
                if (match := _CORE_CLOCK.fullmatch(line)) is not None:
                    clocks.append(int(match.group(1)))
                    in_use = clocks[-1] if match.group(2) else in_use
    except OSError:
        pass
    sensors = os.path.join(device, "hwmon")
    try:
        directories = [os.path.join(sensors, name) for name in sorted(os.listdir(sensors))[:_SENSOR_DIRECTORIES]]
    except OSError:
        directories = []
    edge: Optional[int] = None
    junction: Optional[int] = None
    for directory in directories:
        by_label = {_said(os.path.join(directory, f"temp{n}_label")): _int(_said(os.path.join(directory, f"temp{n}_input")))
                    for n in range(1, _TEMPERATURES + 1)}
        edge = by_label.get("edge") if edge is None else edge
        junction = by_label.get("junction") if junction is None else junction
        if _said(os.path.join(directory, "freq1_label")) == "sclk":
            hertz = _int(_said(os.path.join(directory, "freq1_input")))
            in_use = round(hertz / 1e6) if hertz is not None else in_use
    found = _running_now(None if edge is None else round(edge / 1000), in_use, max(clocks, default=None),
                         _int(_said(os.path.join(device, "gpu_busy_percent"))))
    if edge is None and junction is not None and 0 < junction < 200_000:
        found["junction_temperature_c"] = round(junction / 1000)
    return found


def amd_cards(probes: Probes, *, running_now: bool = False) -> list[dict[str, Any]]:
    """The AMD cards of this Linux machine (D302): every card the kernel's `amdgpu` driver holds
    that this agent's surroundings were given (`_amd_cards_given`), in the order of their PCI
    addresses, as an NVIDIA card is reported where the two have the same thing to say — `kind`
    (`rocm`), `name`, `memory_bytes`, `unified`, `driver` — and with its own where they do not:
    `pci_address`, `device_id`, `memory_used_bytes`, and its LLVM `target` (`gfx942`) where
    NVIDIA's has a compute capability.

    The kernel's files are the source, read with no program and no privilege, so a machine with
    none of AMD's tools — a container that was given a card — says the same: the card's total
    and used memory in bytes (`mem_info_vram_total`, `mem_info_vram_used`), its PCI device id,
    and the version the driver's module states (`/sys/module/amdgpu/version`: a packaged driver
    states one, the kernel's own does not, and nothing is said for it). AMD's tools add what the
    kernel does not say, to the cards the kernel lists and no others: `amd-smi` the marketing
    name and the target, `rocm-smi` a name where `amd-smi` gave none — and where no tool gave a
    target, the kernel's compute driver says it (`rocm_devices.targets`, D335). A card no tool named is
    named by the kernel's `product_name` (some server cards carry one), else by its PCI ids.

    `running_now`: with its heat and clock as well (`_amd_now`, D396).

    No card is left out for its name or its size: a processor's own graphics is listed with the
    memory the kernel says it has."""
    cards = _amd_cards_given(probes, _amd_kernel_cards(probes.sysfs))
    if not cards:
        return []  # the tools read the same files: with no card there, there is nothing to ask them
    said = _amd_tools_said(probes, cards)
    kernel_targets: Optional[dict[str, str]] = None
    for card, aside in cards:
        tools = said.get(card["pci_address"], {})
        ids = f" {AMD_VENDOR:04x}:{card['device_id'][2:]}" if "device_id" in card else ""
        card["name"] = tools.get("name") or aside["product_name"] or f"AMD card{ids}"
        if "target" in tools:
            card["target"] = tools["target"]
        else:
            # Where AMD's tools are not installed — a container given a card — the kernel's compute
            # driver says it, from the nodes ROCm's runtime numbers cards by (D329).
            if kernel_targets is None:
                from .rocm_devices import targets

                kernel_targets = targets(probes)
            if card["pci_address"] in kernel_targets:
                card["target"] = kernel_targets[card["pci_address"]]
        if running_now:
            card.update(_amd_now(aside["home"]))
    return [card for card, _ in cards]


def accelerators(probes: Probes) -> Optional[list[dict[str, Any]]]:
    """Accelerators found, or None when this machine gave no way to tell — an NVIDIA or AMD card with
    how it runs now, where it says (D396). Apple's says nothing of the kind without privilege."""
    found: list[dict[str, Any]] = []
    could_tell = False

    if probes.system() == "Darwin" and probes.machine() == "arm64":
        could_tell = True
        name = (probes.run(["sysctl", "-n", "machdep.cpu.brand_string"]) or "Apple silicon").strip()
        # Unified memory: the accelerator's memory is the system's.
        found.append({
            "kind": "apple-silicon", "name": name,
            "memory_bytes": _int(probes.run(["sysctl", "-n", "hw.memsize"])), "unified": True,
        })

    nvidia = nvidia_cards(probes, running_now=True)
    if nvidia is not None:
        could_tell = True
        found.extend(nvidia)

    # AMD's cards are read on Linux alone (D302), from the kernel's files. On Windows NVIDIA's
    # cards are all this asks about — `nvidia-smi` ships with the driver there too — and nothing
    # else is claimed: there a machine without NVIDIA's answer is one this could not tell about,
    # since it may hold a card of another make, not one with none.
    if probes.system() == "Linux":
        found.extend(amd_cards(probes, running_now=True))
        could_tell = True  # on Linux, none of the above answering means there is none we can use
    return found if could_tell else None


def disk(probes: Probes, path: str) -> dict[str, Any]:
    """Free space where the engine keeps its models. The nearest existing parent is measured,
    so a models directory that does not exist yet still reports the volume it would land on."""
    probe_at = os.path.abspath(os.path.expanduser(path))
    while not os.path.exists(probe_at) and os.path.dirname(probe_at) != probe_at:
        probe_at = os.path.dirname(probe_at)
    try:
        usage = probes.disk_usage(probe_at)
    except OSError:
        return {"path": path, "total_bytes": None, "free_bytes": None}
    return {"path": path, "total_bytes": usage.total, "free_bytes": usage.free}


def derive_capabilities(found: Optional[list[dict[str, Any]]]) -> Optional[list[str]]:
    """The capability names a pool's catalog keys variants on, from what was found — or None
    when nothing could be told, which is not the same as "none"."""
    if found is None:
        return None
    return sorted({entry["kind"] for entry in found})


#: What a machine id looks like as the systems keep it: a UUID or 32 hex digits, nothing longer.
_MACHINE_ID = re.compile(r"^[0-9A-Fa-f-]{16,64}$")
_PLATFORM_UUID = re.compile(r'"IOPlatformUUID"\s*=\s*"([0-9A-Fa-f-]{16,64})"')
#: Mixed into the hash, so the identity the pool sees is GPM's own and matches no other use of the
#: machine's id; changing it would make every machine look new.
_MACHINE_SALT = b"gpm-machine-identity-v1:"


def machine_identity(probes: Probes) -> Optional[str]:
    """Which machine this is, so the pool can tell engines that share its memory (D273): a hash of
    the machine's own id and of this boot — 16 hex digits, the same for every agent on the machine
    while it runs, saying nothing of the machine itself. None where no id can be read: such a host
    is never taken to share its machine.

    The id: on macOS the platform UUID (`ioreg`), on Linux `/etc/machine-id` (or D-Bus's copy), on
    Windows the registry's `MachineGuid`. The boot (macOS's boot session, Linux's boot id) is mixed
    in where it can be read, so two machines cloned from one image with the same id are told apart.
    Two containers on one kernel, each with an id of its own, are taken for two machines: the error
    that unloads nothing."""
    system = probes.system()
    found: Optional[str] = None
    boot: Optional[str] = None
    if system == "Darwin":
        match = _PLATFORM_UUID.search(probes.run(["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"]) or "")
        found = match.group(1) if match else None
        boot = probes.run(["sysctl", "-n", "kern.bootsessionuuid"])
    elif system == "Windows":
        said = probes.run(["reg", "query", r"HKLM\SOFTWARE\Microsoft\Cryptography", "/v", "MachineGuid"]) or ""
        words = [w for w in said.split() if _MACHINE_ID.match(w)]
        found = words[-1] if words else None
    else:
        found = probes.read("/etc/machine-id") or probes.read("/var/lib/dbus/machine-id")
        boot = probes.read("/proc/sys/kernel/random/boot_id")
    found = (found or "").strip()
    if not _MACHINE_ID.match(found):
        return None
    boot = (boot or "").strip()
    mixed = found.lower() + (":" + boot.lower() if _MACHINE_ID.match(boot) else "")
    return hashlib.sha256(_MACHINE_SALT + mixed.encode()).hexdigest()[:16]


def machine(probes: Probes) -> dict[str, Any]:
    """What the machine is, whatever engines it runs: its system, memory and accelerators."""
    return machine_with(probes, accelerators(probes))


def machine_with(probes: Probes, found: Optional[list[dict[str, Any]]]) -> dict[str, Any]:
    """What the machine is, with the accelerators a look already made found (`accelerators`) —
    the agent's facts read the cards apart from the call that answers them (D330)."""
    return {
        "os": probes.system(),
        "arch": probes.machine(),
        "memory": memory(probes),
        "accelerators": found,
        "capabilities": derive_capabilities(found),
    }


def gather(probes: Probes, models_path: str) -> dict[str, Any]:
    """The machine, and the disk where one engine keeps its models."""
    return {**machine(probes), "disk": disk(probes, models_path)}


# --- what the engine's image carries (D146) ---

#: vLLM's `audio` extra, by the names vLLM's own audio code imports it under. At v0.29.0 the extra
#: is `av`, `scipy`, `soundfile`, `soxr` and `mistral_common[audio]` (its `setup.py`), the last of
#: which is `soundfile` and `soxr` again; `vllm/multimodal/audio.py` and
#: `vllm/multimodal/media/audio.py` import `av`, `scipy.signal`, `soxr` and `soundfile`, and put a
#: placeholder in place of any that is missing — so vLLM starts without them and refuses every
#: recording, saying why only in its log.
AUDIO_EXTRA_MODULES = ("av", "scipy.signal", "soundfile", "soxr")

#: Long enough for a cold disk under a model download to import scipy and PyAV; past it, the check
#: is given up and the answer is "not known", never "missing".
AUDIO_CHECK_TIMEOUT_S = 120.0

#: What may stand after `#!` for the check to run it: a Python interpreter, by its file name.
_PYTHON = re.compile(r"python[0-9.]*")


def interpreter_of(command: str, path: Optional[str] = None) -> Optional[str]:
    """The Python interpreter a console script runs under, from its `#!` line — or None when the
    command is not found or is not a Python script this can name.

    Two forms, the two that installers write: the interpreter's own absolute path
    (`#!/opt/venv/bin/python3`), and `#!/usr/bin/env python3`, found on the same PATH as the
    command. Anything else — a binary, a shell wrapper — is not guessed at.
    """
    found = shutil.which(command, path=path)
    if found is None:
        return None
    try:
        with open(found, "rb") as script:
            first = script.readline(1024)
    except OSError:
        return None
    if not first.startswith(b"#!"):
        return None
    words = first[2:].decode(errors="replace").split()
    if len(words) == 2 and os.path.basename(words[0]) == "env":
        words = [shutil.which(words[1], path=path) or ""]
    if len(words) != 1 or not os.path.isabs(words[0]) or not _PYTHON.fullmatch(os.path.basename(words[0])):
        return None
    return words[0]


def audio_extra(
    command: str,
    *,
    modules: Sequence[str] = AUDIO_EXTRA_MODULES,
    timeout_s: float = AUDIO_CHECK_TIMEOUT_S,
    path: Optional[str] = None,
) -> Optional[tuple[bool, Optional[str]]]:
    """Whether the interpreter behind `command` imports vLLM's audio extra: `(True, None)`, or
    `(False, the error's last line)` — or None when the check could not run at all.

    The one command here not written out in full: its interpreter is read from the command's own
    first line, on this machine. It is run **isolated** (`-I`: no `PYTHON*` variables, no user
    site, nothing from the working directory) as an argument list, never a shell, so what imports
    is what the image installed for it and nothing else; the modules are this module's constant.
    Nothing the pool says reaches it. Slow by this module's standards — seconds, on a cold disk —
    so the agent runs it once, off its event loop.
    """
    interpreter = interpreter_of(command, path)
    if interpreter is None:
        return None
    try:
        done = subprocess.run(
            [interpreter, "-I", "-c", "import " + ", ".join(modules)],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_s, check=False,
            # What it imports was downloaded: none of the agent's own credentials (`HF_TOKEN`, a
            # provider's key) reach it — only what any program the agent starts is given.
            env=program_environment({}),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode == 0:
        return True, None
    lines = [line.strip() for line in done.stderr.splitlines() if line.strip()]
    return False, (lines[-1][:200] if lines else f"the import exited with {done.returncode}")
