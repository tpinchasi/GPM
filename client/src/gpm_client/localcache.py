"""Answers kept on the machine the app runs on, and given again without asking the pool (D247).

Off unless the app names a directory (`pool_transport(cache_dir=...)`, or `PoolClient(cache_dir=...)`,
which uses that transport). It sits in the transport, so it serves whichever client library the
app speaks through — the OpenAI client as much as `PoolClient`. It keeps what the pool's own
answer cache keeps (D245) — a transcription, embeddings, a ranking, speech, a picture asked with a
seed, and anything the call marks `cache="use"` — but here, in the app's own files:

- nothing of it is kept on the pool, and no network is used to give it again;
- it is the app's to keep for as long as it says, across its own restarts;
- it is this one machine's: another copy of the app has its own;
- it cannot know that the pool's operator changed a model's build — an answer is given again for
  its whole time, whatever the pool would answer now. Keep the time short where that matters.

The files are plain: they hold what the app sent for and got, on the app's own machine, readable
by the app's own user alone (directories `0700`, files `0600` on POSIX; on Windows as the folder
they are made in). An entry's name is a keyed digest under the app's key, so entries of two keys
never meet, and a name says nothing of the request. Standard library only.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import stat
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

#: The kinds whose answer is the same for the same request, kept without being asked.
SAME_EVERY_TIME = frozenset({"transcribe", "embed", "rerank", "speech"})
#: Kept where the request names a seed: the same seed is the same picture.
SEEDED = frozenset({"images", "edit_image"})
#: What each inference path asks for, by how the path ends (a workload's prefix comes before it).
PATH_KINDS = {
    "/v1/chat/completions": "chat", "/api/chat": "chat", "/v1/messages": "chat",
    "/v1/embeddings": "embed", "/api/embed": "embed", "/v1/audio/transcriptions": "transcribe",
    "/v1/rerank": "rerank", "/v1/predict": "predict", "/v1/images/generations": "images",
    "/v1/images/edits": "edit_image", "/v1/audio/speech": "speech",
}


def kind_of(path: str) -> Optional[str]:
    return next((kind for ending, kind in PATH_KINDS.items() if path.endswith(ending)), None)
#: Request headers that choose what answers: part of what makes a request the same.
DECIDING_HEADERS = ("x-gpm-priority", "x-gpm-keep-on", "x-gpm-substitute", "x-gpm-runtime-class", "x-gpm-unsupported",
                    "anthropic-version", "anthropic-beta")
#: Headers of an answer kept beside it and given again with it: what it is, and who gave it.
KEPT_HEADERS = ("content-type", "content-encoding", "x-gpm-served-model", "x-gpm-host", "x-gpm-runtime-class", "x-gpm-route",
                "x-gpm-substituted-for", "x-gpm-translated", "x-gpm-dropped", "x-gpm-contract")
OWN_FOLDER = "v1"
#: How often, at most, the directory is swept of what is past its time or over its size — on a
#: thread of its own, never on the caller's.
SWEEP_EVERY_S = 60.0
#: Content types that are a stream of events, whatever the request said: never kept.
STREAMED = ("text/event-stream", "application/x-ndjson")
_FOLDER, _ENTRY = re.compile(r"^[0-9a-f]{2}$"), re.compile(r"^[0-9a-f]{64}$")
_TEMPORARY = re.compile(r"^\.[0-9a-f]{64}\.\d+\.[0-9a-f]{8}$")


def might(kind: Optional[str], cache: Optional[str]) -> bool:
    """Whether a request's answer may be one to keep, from its path and what the app says alone —
    asked before its body is read at all."""
    said = (cache or "").strip().lower()
    return kind is not None and said != "off" and (said == "use" or kind in SAME_EVERY_TIME or kind in SEEDED)


def wanted(kind: Optional[str], cache: Optional[str], body: Any, path: str = "") -> bool:
    """Whether a request's answer is one to keep and to give again: never a stream, never one the
    app said `off` of; a kind that answers the same every time, a picture asked with a seed, or
    any the app said `use` of. A request on an engine's own path that streams unless told not to
    (`/api/...`) is a stream unless it says `"stream": false`."""
    if not might(kind, cache):
        return False
    said = (cache or "").strip().lower()
    if isinstance(body, dict):
        if body.get("stream") or body.get("stream_format") == "sse":
            return False
        if kind == "speech" and body.get("read_as") is True:
            return False  # how a text is read, not speech: kept nowhere, as the pool keeps it nowhere (D280)
        if "/api/" in path and body.get("stream") is not False:
            return False
    if said == "use" or kind in SAME_EVERY_TIME:
        return True
    seed = body.get("seed") if isinstance(body, dict) else None
    return kind in SEEDED and isinstance(seed, int) and not isinstance(seed, bool)


#: A form's `stream` field that asks for a stream, as a client library sends it.
_FORM_STREAM = re.compile(rb'name="stream"\r\n(?:[^\r\n]+\r\n)*\r\n\s*(?:true|1|yes|on)\s*\r\n', re.I)


def _boundary(content_type: str) -> Optional[bytes]:
    found = re.search(r'boundary="?([^";,]+)"?', content_type, re.I)
    return found.group(1).encode("latin-1", "replace") if found else None


class LocalAnswers:
    def __init__(self, directory: Any, ttl_s: float = 4 * 3600.0, max_mb: float = 512.0,
                 clock: Callable[[], float] = time.time):
        if ttl_s <= 0 or max_mb <= 0:
            raise ValueError("cache_ttl_s and cache_max_mb are more than 0")
        if not str(directory).strip():
            raise ValueError("cache_dir names a directory; an empty one would be wherever the app happens to run")
        # Where it is now, whatever the app's working directory becomes.
        self.directory = Path(directory).expanduser().absolute()
        self.own = self.directory / OWN_FOLDER
        self.ttl_s, self.max_bytes, self._clock = float(ttl_s), int(max_mb * 1_000_000), clock
        self._swept, self._sweeping = 0.0, threading.Lock()
        #: The largest one answer kept: beyond it an answer is passed on and not kept.
        self.max_entry_bytes = min(self.max_bytes, 64 * 1_000_000)

    def name(self, pool: str, key: Optional[str], path: str, headers: Mapping[str, str], body: bytes,
             query: bytes = b"") -> Optional[str]:
        """The name this request's answer is kept under, or None where it is not one to keep: a
        keyed digest of the pool asked, the path and its query, the headers that choose what
        answers, and the body — JSON by its meaning (key order aside), an upload by its bytes with
        its boundary, which is made anew for every request, taken out of its delimiters. Whatever
        goes wrong in reading a request here, the request is simply not one to keep: the cache
        never fails a call that would have been answered."""
        try:
            said = {str(k).lower(): str(v) for k, v in headers.items()}
            kind, cache = kind_of(path), said.get("x-gpm-cache")
            if not might(kind, cache):
                return None  # decided before the body is read at all
            content_type = said.get("content-type", "")
            digest = hashlib.sha256()
            for part in (pool, path, query.decode("latin-1"), *(said.get(h, "") for h in DECIDING_HEADERS)):
                text = part.encode("utf-8", "backslashreplace")
                digest.update(len(text).to_bytes(4, "big") + text)
            if content_type.split(";")[0].strip().lower() == "multipart/form-data":
                boundary = _boundary(content_type)
                if boundary is None or not wanted(kind, cache, None, path) or _FORM_STREAM.search(body):
                    return None
                digest.update(body.replace(b"--" + boundary, b"--"))
            else:
                parsed = json.loads(body)
                if not isinstance(parsed, dict) or not wanted(kind, cache, parsed, path):
                    return None
                # ASCII alone: any text, a lone surrogate among it, is written without failing.
                digest.update(json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii"))
            return hmac.new((key or "").encode("utf-8", "backslashreplace"), digest.digest(), hashlib.sha256).hexdigest()
        except (ValueError, TypeError, RecursionError, UnicodeError, AttributeError):
            return None

    def _path(self, name: str) -> Path:
        return self.own / name[:2] / name

    def get(self, name: str) -> Optional[tuple[dict[str, str], bytes]]:
        """The headers and body kept under this name, within their time. One that cannot be read
        as the cache's own writing is no answer, and is removed."""
        path = self._path(name)
        try:
            if self._clock() - path.stat().st_mtime > self.ttl_s:
                path.unlink(missing_ok=True)
                return None
            kept = path.read_bytes()
            length = int.from_bytes(kept[:4], "big")
            headers = json.loads(kept[4:4 + length])
            if not isinstance(headers, dict) or 4 + length > len(kept):
                raise ValueError("not an entry")
            return {str(k): str(v) for k, v in headers.items() if str(k) in KEPT_HEADERS}, kept[4 + length:]
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            return None

    def put(self, name: str, headers: Mapping[str, str], body: bytes) -> bool:
        said = json.dumps({k.lower(): v for k, v in headers.items() if k.lower() in KEPT_HEADERS}).encode()
        path = self._path(name)
        try:
            os.makedirs(self.directory, exist_ok=True)  # the app's own: made if missing, never changed
            for folder in (self.own, path.parent):
                _own(folder)
            temporary = path.with_name(f".{path.name}.{os.getpid()}.{os.urandom(4).hex()}")
            handle = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                with os.fdopen(handle, "wb") as out:
                    out.write(len(said).to_bytes(4, "big") + said + body)
                now = self._clock()
                os.utime(temporary, (now, now))
                os.replace(temporary, path)
            except OSError:
                temporary.unlink(missing_ok=True)
                raise
        except OSError:
            return False  # an answer that cannot be kept was still given
        if self._clock() - self._swept > SWEEP_EVERY_S and self._sweeping.acquire(blocking=False):
            # Once in a while, and on a thread of its own: a large directory takes a moment to walk.
            self._swept = self._clock()

            def swept() -> None:
                try:
                    self.sweep()
                finally:
                    self._sweeping.release()

            threading.Thread(target=swept, name="gpm-client-cache-sweep", daemon=True).start()
        return True

    def sweep(self, ttl_s: Optional[float] = None, max_bytes: Optional[int] = None) -> int:
        """Remove what is past its time, then the oldest until the whole is within its size —
        only ever the cache's own entries, by their names, in its own folder. The time and size
        are the cache's own unless given: never changed on it, which a sweep running at the same
        moment on another thread would read."""
        ttl_s = self.ttl_s if ttl_s is None else ttl_s
        max_bytes = self.max_bytes if max_bytes is None else max_bytes
        now, entries, removed = self._clock(), [], 0
        try:
            folders = [d for d in self.own.iterdir() if _FOLDER.match(d.name) and d.is_dir() and not d.is_symlink()]
        except OSError:
            return 0
        for folder in folders:
            try:
                files = list(folder.iterdir())
            except OSError:
                continue
            for file in files:
                if not (_ENTRY.match(file.name) or _TEMPORARY.match(file.name)):
                    continue
                try:
                    state = file.lstat()
                except OSError:
                    continue
                if not stat.S_ISREG(state.st_mode):
                    continue
                if now - state.st_mtime > ttl_s:
                    removed += _removed(file)
                else:
                    entries.append((state.st_mtime, state.st_size, file))
        total = sum(size for _, size, _ in entries)
        for _, size, file in sorted(entries, key=lambda entry: entry[0]):
            if total <= max_bytes:
                break
            removed += _removed(file)
            total -= size
        return removed

    def clear(self) -> int:
        """Remove every answer kept here — after any sweep already running, so the two never
        take the same files and each says truly how many it removed."""
        with self._sweeping:
            return self.sweep(ttl_s=-1.0, max_bytes=0)


def _own(folder: Path) -> None:
    """A directory of this user's alone: owner-only from the moment it exists on POSIX; on Windows
    it takes the permissions of where it is made. Another user's, or no directory, is refused."""
    if os.name != "nt":
        os.makedirs(folder, mode=0o700, exist_ok=True)
    else:
        folder.mkdir(parents=True, exist_ok=True)
    found = os.lstat(folder)
    if not stat.S_ISDIR(found.st_mode) or (hasattr(os, "getuid") and found.st_uid != os.getuid()):
        raise OSError(f"{folder} is not a directory of this user's")
    if os.name != "nt":
        os.chmod(folder, 0o700)


def _removed(file: Path) -> int:
    try:
        file.unlink()
        return 1
    except OSError:
        return 0
