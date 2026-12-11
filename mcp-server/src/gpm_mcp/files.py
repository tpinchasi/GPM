"""Files in and out (docs/spec/mcp-server.md §4).

In: a path on this machine, read only from the folders the person named (or the folder the server
was started in) and the output folder, links followed only to files inside one, held to its kind
by its first bytes before anything is sent; or, for a picture, a small `data:` address.

Out: every picture written to the output folder under a new name, owner-only, never overwriting.
"""

from __future__ import annotations

import base64
import binascii
import os
import re
import stat
import time
from pathlib import Path
from typing import Optional

from .settings import Settings, expand

#: What a picture may be, as the pool holds pictures: its type, and the suffix it is written with.
PICTURES = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}

#: What a recording to transcribe may be: the containers the transcription path is sent.
RECORDINGS = {"audio/wav": ".wav", "audio/flac": ".flac", "audio/mpeg": ".mp3", "audio/ogg": ".ogg",
              "audio/webm": ".webm", "audio/mp4": ".m4a"}


FILE_TODO = ("Nothing was sent to the pool. Name another file, or ask the person to add its folder to "
             "GPM_MCP_FOLDERS.")


#: The names this server gives what it writes (`Files.write`): the only files of the output folder
#: it reads back, so that the folder holds nothing else it would send.
WRITTEN = re.compile(r"picture-\d{8}-\d{6}-\d+\.(png|jpg|webp|bin)")


class Refused(Exception):
    """A refusal of the server's own: nothing was sent to the pool. `reason` is a word, the message
    a sentence the agent's model can act on."""

    def __init__(self, reason: str, detail: str, todo: str = FILE_TODO):
        self.reason = reason
        self.detail = detail
        self.todo = todo
        super().__init__(detail)


def picture_kind(data: bytes) -> Optional[str]:
    """A picture's type by its first bytes: PNG, JPEG or WebP, else None."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def recording_kind(data: bytes) -> Optional[str]:
    """A recording's type by its first bytes: WAV, FLAC, MP3, Ogg, WebM (Matroska) or MP4/M4A."""
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "audio/wav"
    if data.startswith(b"fLaC"):
        return "audio/flac"
    if data.startswith(b"ID3") or (len(data) >= 2 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0):
        return "audio/mpeg"
    if data.startswith(b"OggS"):
        return "audio/ogg"
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return "audio/webm"
    if data[4:8] == b"ftyp":
        return "audio/mp4"
    return None


class Files:
    def __init__(self, settings: Settings):
        self._settings = settings

    @property
    def output(self) -> Path:
        return self._settings.output

    def _may_read(self, real: Path) -> bool:
        """Whether a file's real place is inside a named folder, or is a file this server wrote,
        directly in the output folder."""
        if any(_inside(real, root) for root in self._settings.folders):
            return True
        return real.parent == Path(os.path.realpath(self._settings.output)) and bool(WRITTEN.fullmatch(real.name))

    def picture(self, given: str, what: str = "picture") -> tuple[bytes, str]:
        """A picture's bytes and type, from a path or a `data:` address."""
        data = self._data_address(given, what) if given.startswith("data:") else self._read(given, what)
        kind = picture_kind(data)
        if kind is None:
            raise Refused("not_a_picture", f"the {what} is not a PNG, JPEG or WebP picture (read by its first "
                                           "bytes); nothing was sent")
        return data, kind

    def recording(self, given: str) -> tuple[bytes, str]:
        """A recording's bytes and type, from a path."""
        if given.startswith("data:"):
            raise Refused("not_a_path", "a recording is named by its path on this machine, not a data: address")
        data = self._read(given, "recording")
        kind = recording_kind(data)
        if kind is None:
            raise Refused("not_a_recording", "the recording is not WAV, FLAC, MP3, Ogg, WebM or MP4 audio (read by "
                                             "its first bytes); nothing was sent")
        return data, kind

    def _data_address(self, given: str, what: str) -> bytes:
        head, comma, payload = given.partition(",")
        if not comma or not head.endswith(";base64"):
            raise Refused("bad_data_address", f"the {what}'s data: address is not base64 (data:image/png;base64,...)")
        if len(payload) * 3 // 4 > self._settings.max_file_bytes:
            raise Refused("file_too_large", f"the {what} is over GPM_MCP_MAX_FILE_MB; nothing was sent")
        try:
            return base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError):
            raise Refused("bad_data_address", f"the {what}'s data: address is not valid base64") from None

    def _read(self, given: str, what: str) -> bytes:
        """A file's bytes, where it is inside a folder the server may read — its real place, every
        link followed — and is a file no larger than `GPM_MCP_MAX_FILE_MB`."""
        if not given.strip():
            raise Refused("no_path", f"name the {what} by its path")
        if "\x00" in given:
            raise Refused("unreadable", f"the {what}'s path holds a character no path has")
        path = expand(given.strip(), self._settings.home)
        if not path.is_absolute():
            if not self._settings.folders:
                raise Refused("outside_folders", self._no_folders())
            path = self._settings.folders[0] / path
        real = Path(os.path.realpath(path))
        if not self._may_read(real):
            if not self._settings.folders:
                raise Refused("outside_folders", self._no_folders())
            raise Refused("outside_folders", f"the {what} is not inside a folder this server may read "
                                             "(GPM_MCP_FOLDERS), nor a picture it wrote; a link out of one is "
                                             "not followed. Nothing was sent")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        try:
            fd = os.open(real, flags)
        except FileNotFoundError:
            raise Refused("no_such_file", f"there is no {what} at that path") from None
        except (OSError, ValueError):
            raise Refused("unreadable", f"the {what} could not be read") from None
        try:
            info = os.fstat(fd)
        except OSError:
            os.close(fd)
            raise Refused("unreadable", f"the {what} could not be read") from None
        if not stat.S_ISREG(info.st_mode):
            os.close(fd)
            raise Refused("not_a_file", f"the {what}'s path does not name a file")
        with os.fdopen(fd, "rb") as file:
            most = self._settings.max_file_bytes
            if info.st_size > most:
                raise Refused("file_too_large", f"the {what} is over GPM_MCP_MAX_FILE_MB "
                                                f"({most / 1024 / 1024:g} MB); nothing was sent")
            data = file.read(most + 1)
        if len(data) > most:
            raise Refused("file_too_large", f"the {what} is over GPM_MCP_MAX_FILE_MB; nothing was sent")
        return data

    def _no_folders(self) -> str:
        return (self._settings.no_folders_because or "no folder is named") + \
            "; a picture this server wrote may be named by its whole path"

    def write(self, stem: str, data: bytes, suffix: str) -> Path:
        """`data` written to the output folder as `<stem>-<date>-<time>-<n><suffix>`, a name no
        file has: never overwriting one. The folder is made owner-only where it is made; each file
        is owner-only."""
        folder = self._settings.output
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        when = time.strftime("%Y%m%d-%H%M%S")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        for number in range(1, 10_000):
            path = folder / f"{stem}-{when}-{number}{suffix}"
            try:
                fd = os.open(path, flags, 0o600)
            except FileExistsError:
                continue
            with os.fdopen(fd, "wb") as file:
                file.write(data)
            return path
        raise Refused("output_full", "no new name was free in the output folder")


def _inside(path: Path, root: Path) -> bool:
    try:
        return os.path.commonpath([path, root]) == str(root)
    except ValueError:  # another drive, on Windows
        return False
