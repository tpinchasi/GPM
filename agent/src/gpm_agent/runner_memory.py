"""What a loaded Ollama model's runner holds, read from the system — on a Mac (D288).

Ollama runs each loaded model in a runner process of its own, which it starts with the model's file
as `--model <store>/blobs/sha256-<hex>` (its `llama-server` runner, and its own). On a Mac,
processor and GPU share one memory, and the `llama-server` runner maps the model's weights from that
file rather than copying them: those pages are the file's, clean, and macOS gives them back to
whoever needs memory, so the measure the `pytorch` server's fit check counts free
(`kern.memorystatus_level`, D251) already counts them free. What unloading the model gives back,
in those terms, is the runner's **physical footprint** — the figure Activity Monitor shows — which
the kernel answers by `proc_pid_rusage` (`RUSAGE_INFO_V2`, `ri_phys_footprint`). Read through
`ctypes` from `libproc`, as are the runner processes and their arguments (`proc_listchildpids`,
`proc_listallpids`, the `kern.procargs2` sysctl): no program is run, and only this user's processes
answer.

Elsewhere nothing is read: where a card has memory of its own, the weights are copied into it, and
the agent counts a loaded model from Ollama's figure and its size on disk (`engines.counted_size`).
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Iterable, Optional, Protocol

#: The flavour of `proc_pid_rusage`'s answer read: the first that carries the physical footprint.
RUSAGE_INFO_V2 = 2
#: `CTL_KERN`, `KERN_PROCARGS2`: a process's argument count, its program and its arguments.
_CTL_KERN, _KERN_PROCARGS2 = 1, 49
#: The most processes one look lists; a machine with more is looked at only that far.
MOST_PROCESSES = 16384
#: The flag Ollama names a runner's model file with.
MODEL_FLAG = "--model"


class Runners(Protocol):
    """This user's processes and what each holds, as the system answers."""

    def processes(self, parent: Optional[int]) -> list[tuple[int, list[str]]]:
        """(process number, arguments) of this user's processes whose arguments can be read — the
        children of `parent` where it is given, else every one."""

    def footprint(self, pid: int) -> Optional[int]:
        """A process's physical footprint in bytes, or None where it cannot be read."""


class _RusageInfoV2(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in (
        "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups", "ri_pageins",
        "ri_wired_size", "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime",
        "ri_proc_exit_abstime", "ri_child_user_time", "ri_child_system_time", "ri_child_pkg_idle_wkups",
        "ri_child_interrupt_wkups", "ri_child_pageins", "ri_child_elapsed_abstime",
        "ri_diskio_bytesread", "ri_diskio_byteswritten",
    )]


class MacRunners:
    """The system's own answers on macOS, through `libproc` and `sysctl`. Every call answers nothing
    rather than raising: a process that ended between two calls, one of another user's (whose
    arguments the kernel will not give), or a library that would not load."""

    def __init__(self) -> None:
        try:
            self._proc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
            self._libc = ctypes.CDLL(None, use_errno=True)
        except OSError:
            self._proc = self._libc = None

    def processes(self, parent: Optional[int]) -> list[tuple[int, list[str]]]:
        found = []
        for pid in self._pids(parent):
            listed = self._arguments(pid)
            if listed:
                found.append((pid, listed))
        return found

    def footprint(self, pid: int) -> Optional[int]:
        if self._proc is None:
            return None
        info = _RusageInfoV2()
        try:
            if self._proc.proc_pid_rusage(ctypes.c_int(int(pid)), ctypes.c_int(RUSAGE_INFO_V2), ctypes.byref(info)) != 0:
                return None
        except (AttributeError, ValueError, OverflowError):
            return None
        return int(info.ri_phys_footprint) or None

    def _pids(self, parent: Optional[int]) -> list[int]:
        if self._proc is None:
            return []
        buffer = (ctypes.c_int * MOST_PROCESSES)()
        try:
            if parent is None:
                count = self._proc.proc_listallpids(buffer, ctypes.sizeof(buffer))
            else:
                count = self._proc.proc_listchildpids(ctypes.c_int(int(parent)), buffer, ctypes.sizeof(buffer))
        except (AttributeError, ValueError, OverflowError):
            return []
        return [buffer[i] for i in range(min(int(count), MOST_PROCESSES)) if buffer[i] > 0]

    def _arguments(self, pid: int) -> Optional[list[str]]:
        """`kern.procargs2`: the argument count, the program's path, padding, then the arguments."""
        if self._libc is None:
            return None
        mib = (ctypes.c_int * 3)(_CTL_KERN, _KERN_PROCARGS2, int(pid))
        size = ctypes.c_size_t(0)
        try:
            if self._libc.sysctl(mib, 3, None, ctypes.byref(size), None, 0) != 0 or not size.value:
                return None
            buffer = ctypes.create_string_buffer(size.value)
            if self._libc.sysctl(mib, 3, buffer, ctypes.byref(size), None, 0) != 0:
                return None
        except (AttributeError, ValueError, OverflowError):
            return None
        return read_procargs(buffer.raw[: size.value])


def read_procargs(raw: bytes) -> Optional[list[str]]:
    """The arguments in a `kern.procargs2` answer, or None where it does not read as one."""
    if len(raw) < 4:
        return None
    count = int.from_bytes(raw[:4], sys.byteorder)
    rest = raw[4:]
    end = rest.find(b"\0")
    if count <= 0 or end < 0:
        return None
    listed = rest[end:].lstrip(b"\0").split(b"\0")
    if len(listed) < count:
        return None
    return [part.decode(errors="surrogateescape") for part in listed[:count]]


def for_this_system(sys_platform: Optional[str] = None) -> Optional[Runners]:
    """The system's answers where a runner's footprint is what it holds — macOS — else None."""
    return MacRunners() if (sys_platform or sys.platform) == "darwin" else None


def model_file(arguments: Iterable[str]) -> Optional[str]:
    """The file a runner was started on: what follows `--model`, or `--model=`'s value."""
    listed = list(arguments)
    for index, word in enumerate(listed):
        if word == MODEL_FLAG and index + 1 < len(listed):
            return listed[index + 1]
        if word.startswith(MODEL_FLAG + "="):
            return word[len(MODEL_FLAG) + 1:]
    return None


def _same_file(a: str, b: str) -> bool:
    try:
        return os.path.realpath(a) == os.path.realpath(b)
    except (OSError, ValueError):
        return False


def footprints(
    runners: Runners, blobs: dict[str, Path], parent: Optional[int] = None,
) -> dict[str, int]:
    """By tag, the physical footprint of the one runner started on that tag's model file — among
    `parent`'s children where the server's process is known, else among every process of this user
    — for each tag one runner was found for and read. A tag two runners hold (two servers sharing
    one store, the agent's own not known) is left out: which is this server's cannot be told."""
    wanted = {tag: str(path) for tag, path in blobs.items()}
    if not wanted:
        return {}
    holding: dict[str, list[int]] = {}
    for pid, listed in runners.processes(parent):
        started_on = model_file(listed)
        if started_on is None:
            continue
        for tag, path in wanted.items():
            if Path(started_on).name == Path(path).name and _same_file(started_on, path):
                holding.setdefault(tag, []).append(pid)
    found = {}
    for tag, pids in holding.items():
        if len(pids) != 1:
            continue
        size = runners.footprint(pids[0])
        if size is not None and size > 0:
            found[tag] = size
    return found
