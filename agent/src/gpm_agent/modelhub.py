"""Fetching model weights from a model hub, over plain HTTP.

Engines differ in where their weights come from. Ollama pulls through its own API, so the agent
asks the engine and watches. vLLM has no pull at all: it is started with a directory and serves
what is in it, so somebody must put the weights there first — and on a host the pool created,
that somebody is this agent.

**An HTTP client, not a command.** No `huggingface-cli`, no `git lfs`, no subprocess: the agent
ships as a zipapp with httpx and must work in whatever image the engine came in. Downloading
over the hub's own HTTP API also means real byte counts for progress, and resuming a cut
transfer with a range request instead of starting a 19 GB file again.

Nothing here takes a URL, a path or a command from the pool. The pool names a **repository**;
this module decides what that means and where it lands.
"""

from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import os
import re
import shutil
from pathlib import Path
from typing import AsyncIterator, Callable, Collection, Optional, TypeVar
from urllib.parse import urlsplit

import httpx

from . import volume as model_volume
from .volume import Expected

#: The hub this fetches from. Settable for a mirror or an air-gapped copy, by the machine's
#: owner in the machine's own environment — never by the pool.
DEFAULT_ENDPOINT = "https://huggingface.co"

#: A repository id: `owner/name`, in the character set the hub allows. Checked because it
#: becomes a path on this machine, and a name that climbs out of the models directory would be
#: a pool naming a path — exactly what the agent's protocol refuses to allow (D40).
REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")

#: Files that are never weights and are not worth the transfer.
SKIP_SUFFIXES = (".md", ".gitattributes", ".png", ".jpg", ".jpeg", ".gif", ".pdf")

#: Weight formats to prefer when a repository ships more than one. `safetensors` is what the
#: engine loads; a `.bin` beside it is the same weights in an older format, and fetching both
#: would double a download for nothing.
PREFERRED = ".safetensors"

_CHUNK = 1 << 20

#: Written into a model's directory once **every** file has landed, and removed when a fetch
#: starts. Anything reading the models directory — what the agent reports as on disk, what the
#: engine is started with — goes by this, because a directory with some of its files is a
#: download in progress, and an engine started on half a model fails in ways that look like the
#: model's fault (D97).
COMPLETE_MARKER = ".gpm-complete"


def is_complete(directory: Path) -> bool:
    """Is this model all here? Its complete marker, and files adding up to the size the marker
    records. The marker alone is not enough once models can arrive by other means than this
    fetch — a provider's copy from another machine (D116) may bring the marker before the weights,
    and serving half a model is worse than serving none. A marker that cannot be read — empty or
    half-written by such a copy — vouches for nothing: every marker this module writes has a size."""
    marker = directory / COMPLETE_MARKER
    if not marker.is_file():
        return False
    try:
        expected = int(marker.read_text().strip())
    except (OSError, ValueError):
        return False
    have = sum(f.stat().st_size for f in directory.rglob("*") if f.is_file() and not f.name.startswith(".gpm-"))
    return have >= expected


def remove(directory: Path) -> None:
    """Delete a model's directory, its complete marker first: whatever reads the directory while
    the rest goes — an engine starting, the agent saying what is on disk — sees a model no longer
    all here rather than one that looks whole with files missing (D289). Raises OSError."""
    (directory / COMPLETE_MARKER).unlink(missing_ok=True)
    shutil.rmtree(directory)


class HubRefused(Exception):
    """The hub said no, or the request was not one this module will make."""


#: How long a file's transfer from the hub may send nothing before it is given up as stalled — a
#: laptop that slept, a network that changed under it. Without a limit the transfer waits for ever,
#: and so does every engine's next pull, which takes its turn after it (D214 (5)). Five minutes is
#: far longer than the hub or its storage pauses within a file; what arrived is kept, and the next
#: attempt resumes from there.
HUB_STALL_S = 300.0

_Item = TypeVar("_Item")


async def until_stalled(
    items: AsyncIterator[_Item], stall_s: float, stalled: Callable[[], Exception],
) -> AsyncIterator[_Item]:
    """`items` as they come, each waited for at most `stall_s` seconds: one that does not come in
    time — or a read the transport gave up on — ends them with `stalled()`. The wait never spans a
    `yield`, so it holds only while the stream is being read."""
    iterator = items.__aiter__()
    while True:
        try:
            async with asyncio.timeout(stall_s):
                item = await iterator.__anext__()
        except StopAsyncIteration:
            return
        except (TimeoutError, httpx.ReadTimeout):
            raise stalled() from None
        yield item


#: A file as the hub lists it: path, size, and the hash the hub publishes for it, which a copy
#: from a model volume is checked against (D139).
RemoteFile = Expected

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SHA1 = re.compile(r"^[0-9a-f]{40}$")


def _remote_file(entry: dict) -> RemoteFile:
    """One listing entry. A large-file-storage file's own `oid` is its pointer's, so its content
    hash is the one under `lfs`; any other file's `oid` is the git blob sha1 of its content."""
    path = entry["path"]
    try:
        model_volume.plain_parts(path)
    except model_volume.VolumeRefused as exc:
        raise HubRefused(f"the hub listed a path this agent will not write: {exc}") from exc
    lfs = entry.get("lfs") if isinstance(entry.get("lfs"), dict) else None
    sha256 = str((lfs or {}).get("oid") or (lfs or {}).get("sha256") or "").lower() or None
    git_sha1 = None if lfs else (str(entry.get("oid") or "").lower() or None)
    return RemoteFile(
        path=path, size=int(entry.get("size") or 0),
        sha256=sha256 if sha256 and _SHA256.match(sha256) else None,
        git_sha1=git_sha1 if git_sha1 and _SHA1.match(git_sha1) else None,
    )


def directory_for(models_dir: str | Path, repo: str) -> Path:
    """Where a repository lands on this machine. One directory per repository, named after it
    with the owner's slash flattened, so nothing a pool can say escapes the models directory."""
    if not REPO_ID.match(repo or ""):
        raise HubRefused(
            f"{repo!r} is not a model repository id: expected `owner/name`, in letters, digits, "
            f"dots, dashes and underscores"
        )
    return Path(models_dir).expanduser() / repo.replace("/", "__")


def _headers() -> dict[str, str]:
    """A token if this machine's owner put one in its environment, and nothing otherwise.

    Gated repositories need one. It is read here, from the process the owner started, and is
    never accepted from the pool, written to disk, or reported back in any answer.
    """
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


def _endpoint() -> str:
    return (os.environ.get("HF_ENDPOINT") or DEFAULT_ENDPOINT).rstrip("/")


#: What a fetch reads a repository at when the build names no commit: its main branch (D208).
MAIN = "main"
#: A commit, in full: what a pinned build names (D216 (2)).
REVISION = re.compile(r"^[0-9a-f]{40}$")
#: How many redirects one request follows: the hub sends a large file to its storage once.
MAX_REDIRECTS = 5


def checked_revision(revision: Optional[str]) -> str:
    """The branch or commit a fetch reads at: `main`, or a full commit — never anything else,
    since it becomes part of a URL's path."""
    if revision is None or revision == MAIN:
        return MAIN
    if isinstance(revision, str) and REVISION.match(revision):
        return revision
    raise HubRefused(f"{revision!r} is not a commit: all 40 hex digits")


def _same_host(url: str, endpoint: str) -> bool:
    try:
        there, hub = urlsplit(url), urlsplit(endpoint)
        return (there.scheme, there.hostname, there.port) == (hub.scheme, hub.hostname, hub.port)
    except ValueError:
        return False


async def _send(client: httpx.AsyncClient, url: str, *, params: Optional[dict] = None,
                headers: Optional[dict[str, str]] = None, stream: bool = False,
                timeout: object = httpx.USE_CLIENT_DEFAULT) -> httpx.Response:
    """GET `url`, following redirects here rather than in the client, so the machine's hub token
    (`_headers`) goes only to the hub's own host — scheme, host and port the same as
    `HF_ENDPOINT`'s — and never on a redirect elsewhere: the hub hands large files to its storage
    on another host, with a signed address that needs no token (D216 (5)). At most
    `MAX_REDIRECTS`, and never from https to plain http."""
    endpoint = _endpoint()
    extra = dict(headers or {})
    for _ in range(MAX_REDIRECTS + 1):
        sent = {**extra, **(_headers() if _same_host(url, endpoint) else {})}
        request = client.build_request("GET", url, params=params, headers=sent, timeout=timeout)
        response = await client.send(request, stream=stream, follow_redirects=False)
        if not response.is_redirect:
            return response
        location = response.headers.get("location") or ""
        await response.aclose()
        following = str(response.url.join(location))
        if urlsplit(following).scheme not in ("http", "https") or (
                response.url.scheme == "https" and urlsplit(following).scheme != "https"):
            raise HubRefused("the hub redirected a request to an address this agent does not follow")
        url, params = following, None
    raise HubRefused(f"the hub redirected a request more than {MAX_REDIRECTS} times")


def wanted(files: list[RemoteFile]) -> list[RemoteFile]:
    """The files worth fetching: configuration and tokenizer, plus one weight format.

    A repository commonly ships the same weights twice — `.safetensors` for engines that load
    them and `.bin` for older tooling. Taking both would double the largest download the pool
    ever makes, and the engine would read only one.
    """
    keep = [f for f in files if not f.path.lower().endswith(SKIP_SUFFIXES)]
    if any(f.path.endswith(PREFERRED) for f in keep):
        keep = [f for f in keep if not f.path.endswith((".bin", ".pt", ".pth", ".h5", ".msgpack"))]
    return keep


async def listing(repo: str, *, client: Optional[httpx.AsyncClient] = None,
                  revision: Optional[str] = None) -> list[RemoteFile]:
    """Every file in the repository, with its size — so progress has a denominator before the
    first byte moves, rather than a bar that fills to an unknown end. At `revision`, a full
    commit, where the build is pinned to one (D216); else the main branch."""
    directory_for(models_dir=".", repo=repo)  # validates the id and nothing else
    at = checked_revision(revision)
    own = client is None
    client = client or httpx.AsyncClient(timeout=60.0)
    try:
        response = await _send(client, f"{_endpoint()}/api/models/{repo}/tree/{at}", params={"recursive": "true"})
        await response.aread()
        if response.status_code == 401 or response.status_code == 403:
            raise HubRefused(
                f"the hub refused access to {repo} ({response.status_code}); a gated repository "
                f"needs HF_TOKEN in this machine's environment"
            )
        if response.status_code == 404:
            raise HubRefused(f"the hub has no repository {repo}")
        if response.status_code != 200:
            raise HubRefused(f"listing {repo} returned {response.status_code}")
        entries = response.json()
    except httpx.HTTPError as exc:
        raise HubRefused(f"could not list {repo}: {exc or type(exc).__name__}") from exc
    finally:
        if own:
            await client.aclose()
    if not isinstance(entries, list):
        raise HubRefused(f"the hub answered for {repo} in a shape this agent does not understand")
    return [
        _remote_file(e)
        for e in entries
        if isinstance(e, dict) and e.get("type") == "file" and isinstance(e.get("path"), str)
    ]


#: A directory name under the models directory: one plain segment, so a caller choosing where a
#: fetch lands still cannot choose a place outside it.
_DIRECTORY_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def chosen(listed: list[RemoteFile], repo: str, only: Collection[str]) -> list[RemoteFile]:
    """The files named in `only`, exactly as the hub lists them — or a refusal naming the first
    one the listing does not have. Names are matched whole, so a file of the same name in a
    subdirectory is not the file asked for."""
    by_path = {f.path: f for f in listed}
    for path in sorted(set(only)):
        if path not in by_path:
            raise HubRefused(f"the hub's listing of {repo} has no {path}")
    return [by_path[path] for path in sorted(set(only))]


def matching(listed: list[RemoteFile], repo: str, include: Collection[str]) -> list[RemoteFile]:
    """The files whose whole path in the repository matches one of `include`'s shell-style
    patterns (`*` crosses folders, as the hub's own command line reads it) — or a refusal naming
    a pattern that matches nothing, which is a mistake in the declaration rather than a model.
    Patterns only choose among what the hub lists: none can name a place on this machine."""
    for pattern in include:
        if not any(fnmatch.fnmatchcase(f.path, pattern) for f in listed):
            raise HubRefused(f"no file in the hub's listing of {repo} matches {pattern!r}")
    return [f for f in listed if any(fnmatch.fnmatchcase(f.path, p) for p in include)]


async def fetch(
    repo: str, models_dir: str | Path, *, client: Optional[httpx.AsyncClient] = None,
    volume_read: Optional[Path] = None, volume_fill: Optional[Path] = None,
    report: Optional[model_volume.Report] = None,
    only: Optional[Collection[str]] = None, into: Optional[str] = None,
    include: Optional[Collection[str]] = None,
    revision: Optional[str] = None, mark_complete: bool = True,
) -> AsyncIterator[tuple[int, int]]:
    """Fetch a repository into `models_dir`, yielding (bytes done, bytes total) as it moves.

    Resumable by construction: a file already the right size is skipped, and a partial one is
    continued with a range request. A 19 GB download cut at 18 GB costs a minute on the next
    attempt, not an hour — which matters because the pool retries a cut download (D57) and a
    rented host is paying for every second of it.

    With a model volume (D139): before the hub, every file the volume holds of this build is
    copied from it and checked against the hub's hash (`volume_read`); after a whole fetch, the
    build is copied up into the volume (`volume_fill`) in the background, so the fetch ends as soon
    as the model is on this host's disk. Both are the agent's own mount paths, and `report` says
    what came from where — its `fill` reads `filling` until the copy ends.

    **Part of a repository** (D148): some repositories hold one model in several sizes side by
    side, each a single file, and a build is one of them. `only` names the files wanted, exactly
    as the hub lists them, in place of the usual choice of weights; one the listing lacks is
    refused. `into` names the directory under `models_dir` they land in, in place of the
    repository's own — one plain segment, so nothing a caller passes lands outside it.

    **Files by pattern** (D208): a container build's weights name `include`, shell-style patterns
    matched against each listed path, in place of the usual choice; every file they match is
    fetched, and a pattern matching nothing is refused.

    **Pinned** (D216): at `revision`, a full commit, the listing and every file are read at that
    commit rather than the main branch. `mark_complete=False` fetches without vouching for the
    directory — a first part of a build, read before the rest is chosen.
    """
    if only is not None and include is not None:
        raise HubRefused("a fetch names its files exactly or by pattern, not both")
    if into is None:
        into_dir = directory_for(models_dir, repo)
    elif _DIRECTORY_NAME.match(into) and ".." not in into:
        into_dir = Path(models_dir).expanduser() / into
    else:
        raise HubRefused(f"{into!r} is not a directory name under the models directory")
    at = checked_revision(revision)
    listed = await listing(repo, client=client, revision=at)
    if only is not None:
        files = chosen(listed, repo, only)
    elif include is not None:
        files = matching(listed, repo, include)
    else:
        files = wanted(listed)
    # A file named like this agent's own markers is never written over one: a repository holding a
    # `.gpm-complete` would otherwise mark a fetch complete while it ran.
    files = [f for f in files if not Path(f.path).name.startswith(".gpm-")]
    if not files:
        raise HubRefused(f"{repo} holds no files this agent would fetch")
    total = sum(f.size for f in files)
    into_dir.mkdir(parents=True, exist_ok=True)
    # Not complete until this fetch says so, whatever an earlier one left behind.
    (into_dir / COMPLETE_MARKER).unlink(missing_ok=True)
    report = report if report is not None else model_volume.Report()
    if volume_read is not None:
        await model_volume.read_safely(volume_read, into_dir.name, files, into_dir, report)

    own = client is None
    client = client or httpx.AsyncClient(timeout=httpx.Timeout(60.0, read=300.0))
    done = 0
    try:
        for entry in files:
            target = into_dir / entry.path
            target.parent.mkdir(parents=True, exist_ok=True)
            already = target.stat().st_size if target.exists() else 0
            if entry.size and already == entry.size:
                done += already
                yield done, total
                continue
            if already > entry.size:
                # Longer than the hub says it should be: not a resumable transfer, a wrong file.
                target.unlink()
                already = 0
            async for moved in _one_file(client, repo, entry, target, already, at):
                yield done + moved, total
            landed = target.stat().st_size
            if entry.size and landed != entry.size:
                # A connection that closes early ends the stream without an error, and the loop
                # above ends with it. Taking that as done would mark half a file complete and
                # start an engine on it. Refused instead: what arrived is kept, and the next
                # attempt resumes from there (D97).
                raise HubRefused(
                    f"{entry.path} of {repo} stopped at {landed} of {entry.size} bytes; "
                    f"the next attempt will resume it"
                )
            done += entry.size or landed
            yield done, total
        if not mark_complete:
            return
        (into_dir / COMPLETE_MARKER).write_text(f"{total}\n")
        if volume_fill is not None:
            # After the fetch, not inside it: the host is ready once its models are on its own
            # disk, and fills the volume while it serves (D139).
            model_volume.in_background(model_volume.fill(volume_fill, into_dir.name, files, into_dir, report), report)
    except httpx.HTTPError as exc:
        raise HubRefused(f"fetching {repo} stopped: {exc or type(exc).__name__}") from exc
    finally:
        if own:
            await client.aclose()


async def _first_bytes(client: httpx.AsyncClient, url: str, start: int, count: int) -> Optional[bytes]:
    """`count` bytes of a file from `start`, by a range request — read no further even where the
    server sends more; None where it does not answer with them."""
    response = await _send(client, url, headers={"Range": f"bytes={start}-{start + count - 1}"}, stream=True,
                           timeout=60)
    async with contextlib.aclosing(response):
        if response.status_code == 206:
            skip = 0
        elif response.status_code == 200:
            skip = start  # the range was ignored: the file from its start
        else:
            return None
        found = bytearray()
        async for chunk in response.aiter_bytes(_CHUNK):
            found += chunk
            if len(found) >= skip + count:
                break
    found = bytes(found[skip:skip + count])
    return found if len(found) == count else None


async def safetensors_header(repo: str, path: str, *, client: httpx.AsyncClient, revision: str) -> Optional[bytes]:
    """The JSON header a safetensors file starts with, at a commit — what its tensors are, never
    the tensors (D238): its first eight bytes say the header's length, and a second range reads
    the header. None where the hub does not answer so, or the length is not one a header has."""
    from .pytorch_builds import header_length

    url = f"{_endpoint()}/{repo}/resolve/{checked_revision(revision)}/{path}"
    first = await _first_bytes(client, url, 0, 8)
    length = header_length(first) if first is not None else None
    if length is None:
        return None
    return await _first_bytes(client, url, 8, length)


async def _one_file(
    client: httpx.AsyncClient, repo: str, entry: RemoteFile, target: Path, already: int, revision: str = MAIN,
) -> AsyncIterator[int]:
    headers = {}
    if already:
        headers["Range"] = f"bytes={already}-"
    url = f"{_endpoint()}/{repo}/resolve/{checked_revision(revision)}/{entry.path}"

    def stalled() -> HubRefused:
        return HubRefused(
            f"{entry.path} of {repo}: nothing came from the hub for {HUB_STALL_S:.0f} s, so it was stopped; "
            "what arrived is kept, and the next attempt resumes it"
        )

    try:
        # No limit on the whole file, which may take hours; a limit on each wait for bytes.
        response = await _send(client, url, headers=headers, stream=True, timeout=httpx.Timeout(None, read=HUB_STALL_S))
    except httpx.ReadTimeout:
        raise stalled() from None
    async with contextlib.aclosing(response):
        if already and response.status_code == 200:
            # The hub ignored the range and is sending the whole file; start it over rather
            # than append the beginning of a file to the middle of it.
            already = 0
        elif response.status_code not in (200, 206):
            raise HubRefused(f"fetching {entry.path} from {repo} returned {response.status_code}")
        moved = told = already
        # Each read as it comes, so the deadline is on any byte arriving, never on a whole
        # chunk's: a slow transfer that is moving is never stopped. The file gathers reads into
        # writes of a chunk, and what it holds is written out as it closes — stopped or not. What
        # moved is said once a chunk more has, and at the end: each step said is a look at the
        # disk's floor by the caller, too many to make for every read of a fast transfer.
        with target.open("ab" if already else "wb", buffering=_CHUNK) as sink:
            async for piece in until_stalled(response.aiter_bytes(), HUB_STALL_S, stalled):
                sink.write(piece)
                moved += len(piece)
                if moved - told >= _CHUNK:
                    told = moved
                    yield moved
        if moved > told:
            yield moved
