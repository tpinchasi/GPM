"""Where the pool keeps the results of an app's jobs, sealed, until they are fetched or their time
is up (S25, D259).

Not D245's answer cache: nothing here belongs to a session, nothing is evicted to make room, and a
store that is full refuses new work (`507`) instead of dropping what an app has not fetched yet.
What it holds and for how long is the job table's to say — each file is named by its job's id, its
size is written in the job's row, and a file whose row is gone is removed. Every file is sealed to
its job's public key (`sealing`) before it is written: the pool cannot read what it keeps.

The files are in a folder of the store's own (`v1`) inside the directory the operator names, or
`video-clips/` beside the pool's database: that folder alone is made the owner's, and nothing but
a file named as a job's result — or one half-written by this store — is ever read or removed there.
"""

from __future__ import annotations

import os
import re
import stat
import time
from pathlib import Path
from typing import Any, Iterable, Optional

#: The folder inside the directory that is the store's own.
OWN_FOLDER = "v1"
#: A job's id, as the job table makes them (`video_` and 32 hex digits), and its file's name.
JOB_ID = re.compile(r"^video_[0-9a-f]{32}$")
_FILE = re.compile(r"^(video_[0-9a-f]{32})\.sealed$")
_TEMPORARY = re.compile(r"^\.video_[0-9a-f]{32}\.sealed\.[0-9]+\.[0-9a-f]{8}$")
_SUFFIX = ".sealed"


def of(config: Any, database_path: Path) -> "ClipStore":
    """The pool's clip store, where its configuration says now: `video-clips/` beside the database
    unless `pool.videos.directory` names another."""
    directory = config.pool.videos.directory
    return ClipStore(Path(directory) if directory else Path(database_path).parent / "video-clips")


class ClipStore:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.own = self.directory / OWN_FOLDER

    def path(self, job_id: str) -> Path:
        if not JOB_ID.match(job_id):
            raise ValueError("not a job's id")
        return self.own / f"{job_id}{_SUFFIX}"

    def stage(self, job_id: str, sealed: bytes) -> Path:
        """The sealed result written whole under a name of its own, owner-only: given its job's
        name by `commit` once the job's row says it is kept, or removed. `OSError` where it
        cannot be written."""
        final = self.path(job_id)
        os.makedirs(self.directory, exist_ok=True)  # the operator's: made if missing, never changed
        _own(self.own)
        temporary = final.with_name(f".{final.name}.{os.getpid()}.{os.urandom(4).hex()}")
        handle = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(handle, "wb") as out:
                out.write(sealed)
                out.flush()
                os.fsync(out.fileno())
        except OSError:
            temporary.unlink(missing_ok=True)
            raise
        return temporary

    def commit(self, staged: Path, job_id: str) -> None:
        os.replace(staged, self.path(job_id))

    def read(self, job_id: str, most: int = -1) -> Optional[bytes]:
        """The sealed result — or its first `most` bytes — or None where there is none (removed, or
        never written)."""
        try:
            path = self.path(job_id)
            found = os.lstat(path)
            if not stat.S_ISREG(found.st_mode):
                return None
            with path.open("rb") as kept:
                return kept.read(most)
        except (OSError, ValueError):
            return None

    def remove(self, job_id: str) -> None:
        try:
            self.path(job_id).unlink(missing_ok=True)
        except (OSError, ValueError):
            pass

    def sweep(self, kept: Iterable[str], *, grace_s: float = 600.0, now: Optional[float] = None) -> int:
        """Remove every result whose job is not in `kept`, and anything half-written that is older
        than `grace_s` — a router that stopped mid-write leaves one. Only the store's own files, by
        name; never a link or a folder. Returns how many were removed."""
        keep = set(kept)
        now = time.time() if now is None else now
        try:
            entries = list(self.own.iterdir())
        except OSError:
            return 0
        removed = 0
        for entry in entries:
            named = _FILE.match(entry.name)
            half = _TEMPORARY.match(entry.name)
            if not named and not half:
                continue
            try:
                found = entry.lstat()
            except OSError:
                continue
            if not stat.S_ISREG(found.st_mode) or now - found.st_mtime < grace_s:
                continue  # just written: its row may say it is kept in a moment
            if half or (named and named.group(1) not in keep):
                try:
                    entry.unlink()
                    removed += 1
                except OSError:
                    pass
        return removed


def _own(folder: Path) -> None:
    """A directory of this user's alone: owner-only from the moment it exists on POSIX; on Windows
    it takes the permissions of where it is made (D163). One that is another user's, or no
    directory, is refused: nothing is kept in it."""
    if os.name != "nt":
        os.makedirs(folder, mode=0o700, exist_ok=True)
    else:
        folder.mkdir(parents=True, exist_ok=True)
    found = os.lstat(folder)
    if not stat.S_ISDIR(found.st_mode) or (hasattr(os, "getuid") and found.st_uid != os.getuid()):
        raise OSError(f"{folder} is not a directory of this user's")
    if os.name != "nt":
        os.chmod(folder, 0o700)
