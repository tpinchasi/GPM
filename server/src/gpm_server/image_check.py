"""A container build's image, checked against its registry before money is spent on it (D-IMAGE-CHECK).

Over the registry's own HTTP API — the OCI distribution API, which Docker's registry API v2 is — and
nothing else: no Docker, no command line. With the login the pool keeps for the image's registry
(D183), or none for a public image. It spends nothing and pulls no layer: it reads the image's
manifests and its configuration, a few kilobytes each.

What it says of an image named by digest (a tag alone is refused before, D180):

- **it is there, and the login may pull it**: the registry answers its manifest by that digest,
  and the bytes answered hash to it;
- **the platforms it offers** — an index's entries, or a single manifest's configuration — and
  whether it offers the one every rented machine runs, `linux/amd64`;
- **the cards it is built for, where its configuration says**: CUDA's or ROCm's own variables in
  its environment, held to the maker the build's rented machines are searched for (D303, D309);
- **its size**: the layers of its `linux/amd64` manifest, summed — what a machine downloads.

A registry it cannot reach, or that answers something it cannot read as the API, leaves the image
**not checked**, said as such: a warning, never a refusal. The login's password goes only to the
registry or the token service the registry names, over HTTPS; it is never in what is answered.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import hashlib
import json
import re
import time
from typing import Any, Optional

import httpx

from .registry_logins import DOCKER_HUB, RegistryLogin, registry_of

#: The platform every rented machine runs: Linux on x86-64 (D147, D303).
RENTED_PLATFORM = "linux/amd64"
#: What a manifest may be, as asked for: an index of platforms, or one platform's image.
INDEX_TYPES = frozenset({"application/vnd.oci.image.index.v1+json",
                         "application/vnd.docker.distribution.manifest.list.v2+json"})
MANIFEST_TYPES = frozenset({"application/vnd.oci.image.manifest.v1+json",
                            "application/vnd.docker.distribution.manifest.v2+json"})
CONFIG_TYPES = frozenset({"application/vnd.oci.image.config.v1+json",
                          "application/vnd.docker.container.image.v1+json"})
ACCEPT = ", ".join(sorted(INDEX_TYPES | MANIFEST_TYPES))
#: The most a manifest or a configuration may be: each is a few kilobytes; more is not one.
MOST_BYTES = 4 * 2**20
#: How long the whole check may take; past it, the image is not checked.
TIMEOUT_S = 20.0
#: What an image's environment says of the cards it is built for: variables NVIDIA's CUDA images
#: and AMD's ROCm images set (Unverified assumptions). Neither said: the image does not say.
CUDA_VARIABLES = frozenset({"CUDA_VERSION", "NVIDIA_REQUIRE_CUDA", "NV_CUDA_CUDART_VERSION"})
ROCM_VARIABLES = frozenset({"ROCM_VERSION", "ROCM_PATH", "HIP_PLATFORM"})
_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_ERROR_CODE = re.compile(r"^[A-Z_]{1,40}$")
#: The registry Docker Hub's images are pulled from, by an image named on `docker.io`.
_DOCKER_HUB_API = "registry-1.docker.io"
#: How a registry is reached where a check is handed no transport of its own: the network. The test
#: suite puts one here that reaches nothing, so no test asks a real registry.
default_transport: Optional[httpx.AsyncBaseTransport] = None


@dataclasses.dataclass
class ImageCheck:
    """What the registry said of one image. `checked` False: it could not be asked or read, and
    `why_not` says why — a warning, never a refusal. `problems`: why the image cannot serve where
    it is meant to, each a reason to refuse adding it."""

    image: str
    checked: bool = False
    why_not: Optional[str] = None
    problems: list[str] = dataclasses.field(default_factory=list)
    notes: list[str] = dataclasses.field(default_factory=list)
    platforms: list[str] = dataclasses.field(default_factory=list)
    size_bytes: Optional[int] = None
    #: The cards its configuration says it is built for (`cuda`, `rocm`), or None where it says none.
    accelerator: Optional[str] = None
    #: Whose login was used — the registry and user name, never the password — or None: none.
    login: Optional[str] = None
    #: Whether it was checked as an image for rented machines: what they cannot run was a problem.
    rented: bool = False
    checked_at: float = dataclasses.field(default_factory=time.time)

    @property
    def ok(self) -> bool:
        return self.checked and not self.problems

    def as_dict(self) -> dict[str, Any]:
        return {"image": self.image, "checked": self.checked, "ok": self.ok, "why_not": self.why_not,
                "problems": list(self.problems), "notes": list(self.notes), "platforms": list(self.platforms),
                "size_bytes": self.size_bytes,
                "size_gb": round(self.size_bytes / 1e9, 3) if self.size_bytes else None,
                "accelerator": self.accelerator, "login": self.login, "rented": self.rented,
                "checked_at": self.checked_at}

    def warning(self) -> Optional[str]:
        """The one line said where the image could not be checked, or None."""
        return None if self.checked else f"{self.image} was not checked against its registry: {self.why_not}"


class _NotChecked(Exception):
    """The registry could not be asked, or answered what is not the API: said, never a refusal."""


class _Refused(Exception):
    """The registry answered, and what it answered means the image cannot be pulled as it is."""


def registry_address(image: str) -> tuple[str, str, str]:
    """An image's registry as its name says it, the address that registry's API is at, and the
    repository there — Docker Hub's images at its registry's own address, a one-part name of its
    under `library/`."""
    name = image.partition("@")[0]
    registry = registry_of(name)
    first, _, rest = name.partition("/")
    repository = rest if rest and first.lower() == registry else name
    if registry in (DOCKER_HUB, "index.docker.io", "registry-1.docker.io"):
        if "/" not in repository:
            repository = f"library/{repository}"
        return registry, f"https://{_DOCKER_HUB_API}", repository
    scheme = "http" if registry.split(":", 1)[0] == "localhost" else "https"
    return registry, f"{scheme}://{registry}", repository


def _challenge(header: str) -> tuple[str, dict[str, str]]:
    """A `WWW-Authenticate` header's scheme and its parameters."""
    scheme, _, rest = header.strip().partition(" ")
    params = {k.lower(): v for k, v in re.findall(r'([A-Za-z_]+)\s*=\s*"([^"]*)"', rest)}
    return scheme.lower(), params


def _error_code(response: httpx.Response, body: bytes) -> str:
    """The registry's own code for a refusal (`MANIFEST_UNKNOWN`, `DENIED`), where it gives one:
    only a code, never its message, which a registry writes as it likes."""
    try:
        errors = json.loads(body).get("errors") or []
        code = str(errors[0].get("code") or "")
    except (ValueError, AttributeError, IndexError, TypeError):
        return ""
    return f" ({code})" if _ERROR_CODE.match(code) else ""


def accelerator_of(config: dict[str, Any]) -> Optional[str]:
    """The cards an image's configuration says it is built for, from its environment's names — or
    None where it says neither, or both."""
    env = (config.get("config") or {}).get("Env") or []
    names = {str(e).split("=", 1)[0] for e in env if isinstance(e, str)}
    cuda, rocm = bool(names & CUDA_VARIABLES), bool(names & ROCM_VARIABLES)
    return "cuda" if cuda and not rocm else "rocm" if rocm and not cuda else None


class _Registry:
    """One check's conversation with one registry: a token asked once, every answer read capped."""

    def __init__(self, client: httpx.AsyncClient, base: str, repository: str, login: Optional[RegistryLogin]):
        self.client, self.base, self.repository, self.login = client, base, repository, login
        self.authorization: Optional[str] = None
        self.tried_login = False

    def _basic(self) -> str:
        assert self.login is not None
        return "Basic " + base64.b64encode(f"{self.login.username}:{self.login.password}".encode()).decode()

    async def _read(self, method: str, url: str, headers: dict[str, str], follow: bool = False) -> tuple[httpx.Response, bytes]:
        async with self.client.stream(method, url, headers=headers, follow_redirects=follow) as response:
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body += chunk
                if len(body) > MOST_BYTES:
                    raise _NotChecked(f"the registry answered more than {MOST_BYTES // 2**20} MB for {url.rsplit('/', 1)[-1][:19]}…")
            return response, bytes(body)

    async def _authorize(self, header: str) -> None:
        """Sign in as the registry's 401 asks: a bearer token from the service it names — with the
        login, or anonymously — or the login itself where it asks for Basic."""
        scheme, params = _challenge(header)
        self.tried_login = self.login is not None
        if scheme == "basic":
            if self.login is None:
                raise _Refused("anonymous")
            self.authorization = self._basic()
            return
        if scheme != "bearer" or not params.get("realm"):
            raise _NotChecked(f"the registry asked to sign in a way this check does not take ({scheme or 'none said'})")
        realm = params["realm"]
        # The login goes where the registry says its tokens are, as Docker sends it — over HTTPS only,
        # but for a registry this pool itself reaches without it (one on this machine).
        if not realm.startswith("https://") and not (realm.startswith("http://") and self.base.startswith("http://")):
            raise _NotChecked("the registry's token service is not on HTTPS, so no login is sent to it")
        query = {"scope": params.get("scope") or f"repository:{self.repository}:pull"}
        if params.get("service"):
            query["service"] = params["service"]
        headers = {"Authorization": self._basic()} if self.login is not None else {}
        response, body = await self._read("GET", str(httpx.URL(realm, params=query)), headers)
        if response.status_code in (401, 403):
            raise _Refused("anonymous" if self.login is None else "login")
        if response.status_code != 200:
            raise _NotChecked(f"the registry's token service answered {response.status_code}")
        try:
            said = json.loads(body)
            token = said.get("token") or said.get("access_token")
        except (ValueError, AttributeError):
            token = None
        if not isinstance(token, str) or not token:
            raise _NotChecked("the registry's token service answered no token")
        self.authorization = f"Bearer {token}"

    async def get(self, path: str, accept: Optional[str] = None, follow: bool = False) -> tuple[httpx.Response, bytes]:
        """`GET` a path of the repository, signing in once where the registry asks."""
        url = f"{self.base}/v2/{self.repository}/{path}"
        for _ in range(2):
            headers = {"Accept": accept} if accept else {}
            if self.authorization:
                headers["Authorization"] = self.authorization
            response, body = await self._read("GET", url, headers, follow)
            if response.status_code == 401 and self.authorization is None:
                await self._authorize(response.headers.get("www-authenticate", ""))
                continue
            return response, body
        return response, body


def _verified(body: bytes, digest: str, what: str) -> dict[str, Any]:
    """The JSON of an answer whose bytes hash to the digest asked for — content-addressed, so a
    registry answering other bytes answered another image."""
    if "sha256:" + hashlib.sha256(body).hexdigest() != digest:
        raise _Refused(f"the registry answered {what} whose bytes are not {digest[:19]}…")
    try:
        found = json.loads(body)
    except ValueError as exc:
        raise _NotChecked(f"the registry answered {what} that is not JSON") from exc
    if not isinstance(found, dict):
        raise _NotChecked(f"the registry answered {what} that is not a manifest")
    return found


def _platform(entry: dict[str, Any]) -> Optional[str]:
    said = entry.get("platform") if "platform" in entry else entry
    if not isinstance(said, dict):
        return None
    os_, arch = str(said.get("os") or ""), str(said.get("architecture") or "")
    if not os_ or not arch or "unknown" in (os_, arch):
        return None  # an attestation's entry, not an image's
    variant = str(said.get("variant") or "")
    return f"{os_}/{arch}" + (f"/{variant}" if variant else "")


async def check_image(image: str, *, login: Optional[RegistryLogin] = None, rented: bool = True,
                      accelerator: str = "cuda", needs_card: bool = True,
                      transport: Optional[httpx.AsyncBaseTransport] = None,
                      timeout_s: float = TIMEOUT_S) -> ImageCheck:
    """What the image's registry says of it (module doc). `rented`: the image is to run on rented
    machines, so a platform they do not run, a registry they cannot reach, or cards of another
    maker than `accelerator` — the one its machines are searched for, where `needs_card` — is a
    problem; else each is only said."""
    result = ImageCheck(image=image, rented=rented)
    digest = image.partition("@")[2]
    if not _DIGEST.match(digest):
        result.why_not = "it is not named by digest (registry/owner/image@sha256:…)"
        return result
    registry, base, repository = registry_address(image)
    if login is not None:
        result.login = f"the login saved for {login.registry} ({login.username})"
    if rented and registry.split(":", 1)[0] in ("localhost", "127.0.0.1"):
        result.checked = True
        result.problems.append(f"{registry} is this machine's own registry: no rented machine can pull from it")
        return result
    try:
        async with httpx.AsyncClient(transport=transport or default_transport, timeout=httpx.Timeout(timeout_s)) as client:
            await asyncio.wait_for(_check(_Registry(client, base, repository, login), result, digest, rented,
                                          accelerator, needs_card), timeout_s)
        result.checked = True
    except _Refused as refused:
        if str(refused) in ("anonymous", "login") and not rented:
            # Owned machines pull with their own login, never the pool's (D181): a registry that
            # refuses the pool's, or none, says nothing of theirs — the image is not checked.
            result.why_not = (f"{registry} gives {repository} only with a login, and "
                              + ("refused the pool's" if str(refused) == "login" else "the pool keeps none for it")
                              + ": the machines that hold it pull it with their own (D181)")
        else:
            result.checked = True
            result.problems.append(_refusal_words(str(refused), registry, repository, login))
    except _NotChecked as exc:
        result.why_not = str(exc)
    except asyncio.TimeoutError:
        result.why_not = f"{registry} did not answer within {timeout_s:g} s"
    except httpx.HTTPError as exc:
        result.why_not = f"{registry} could not be reached ({exc.__class__.__name__})"
    except OSError as exc:  # a transport refusing outright, as one in a test does
        result.why_not = f"{registry} could not be reached ({exc.__class__.__name__})"
    if login is not None:
        result.problems = [login.scrub(p) for p in result.problems]
        result.why_not = login.scrub(result.why_not) if result.why_not else None
    return result


def _refusal_words(said: str, registry: str, repository: str, login: Optional[RegistryLogin]) -> str:
    if said == "anonymous":
        return (f"{registry} gives {repository} to no one without a login, or has no such repository: save a "
                f"pull-only login for {registry} (Private registries, below) — a rented machine could not pull it")
    if said == "login":
        return (f"{registry} refused the login saved for it ({login.username if login else '?'}) for {repository}, "
                "or has no such repository: a rented machine given it could not pull the image — save a login "
                "that may pull it")
    return said


async def _check(registry: _Registry, result: ImageCheck, digest: str, rented: bool,
                 accelerator: str, needs_card: bool) -> None:
    response, body = await registry.get(f"manifests/{digest}", ACCEPT)
    _refused_for(response, body, registry, digest)
    media = (response.headers.get("content-type") or "").split(";", 1)[0].strip()
    found = _verified(body, digest, "a manifest")
    media = str(found.get("mediaType") or media)
    if media in INDEX_TYPES:
        entries = [e for e in found.get("manifests") or [] if isinstance(e, dict)]
        result.platforms = [p for p in (_platform(e) for e in entries) if p]
        chosen = next((e for e in entries if _platform(e) in (RENTED_PLATFORM, RENTED_PLATFORM + "/v1")), None)
        if chosen is None or not _DIGEST.match(str(chosen.get("digest") or "")):
            _wrong_platform(result, rented)
            return
        response, body = await registry.get(f"manifests/{chosen['digest']}", ACCEPT)
        _refused_for(response, body, registry, str(chosen["digest"]))
        found = _verified(body, str(chosen["digest"]), f"the {RENTED_PLATFORM} manifest")
        media = str(found.get("mediaType") or (response.headers.get("content-type") or "").split(";", 1)[0].strip())
    if media not in MANIFEST_TYPES:
        raise _NotChecked(f"the registry answered a manifest of a kind this check does not read ({media or 'none said'})")
    layers = [layer for layer in found.get("layers") or [] if isinstance(layer, dict)]
    sizes = [layer.get("size") for layer in layers]
    if layers and all(isinstance(s, int) and s >= 0 for s in sizes):
        result.size_bytes = sum(sizes)
    config = found.get("config") if isinstance(found.get("config"), dict) else {}
    if str(config.get("mediaType") or "") not in CONFIG_TYPES:
        raise _Refused(f"{registry.repository}@{digest[:19]}… is not a container image: its configuration is "
                       f"{config.get('mediaType') or 'not said'}")
    config_digest = str(config.get("digest") or "")
    if not _DIGEST.match(config_digest):
        raise _NotChecked("the image's manifest names its configuration by no digest this check reads")
    response, body = await registry.get(f"blobs/{config_digest}", follow=True)
    _refused_for(response, body, registry, config_digest)
    settings = _verified(body, config_digest, "the image's configuration")
    own = _platform(settings)
    if not result.platforms:
        result.platforms = [own] if own else []
        if own not in (RENTED_PLATFORM, RENTED_PLATFORM + "/v1"):
            _wrong_platform(result, rented)
            return
    result.accelerator = accelerator_of(settings)
    if result.accelerator is None:
        result.notes.append("its configuration does not say which maker's cards it is built for")
    elif result.accelerator != accelerator and needs_card:
        words = (f"it is built for {_MAKERS[result.accelerator]}, and its machines are rented with "
                 f"{_MAKERS.get(accelerator, accelerator)} (its environment names {_names_of(result.accelerator)})")
        (result.problems if rented else result.notes).append(words)


_MAKERS = {"cuda": "NVIDIA's cards (CUDA)", "rocm": "AMD's cards (ROCm)"}


def _names_of(accelerator: str) -> str:
    return ", ".join(sorted(CUDA_VARIABLES if accelerator == "cuda" else ROCM_VARIABLES))


def _wrong_platform(result: ImageCheck, rented: bool) -> None:
    offered = ", ".join(result.platforms) or "no platform it says"
    words = f"it offers {offered}, not {RENTED_PLATFORM}, which every rented machine runs"
    (result.problems if rented else result.notes).append(words)


def _refused_for(response: httpx.Response, body: bytes, registry: _Registry, digest: str) -> None:
    """Said in words where the registry refused: the image not there, or not to this login."""
    code = response.status_code
    if code == 200:
        return
    if code in (401, 403):
        raise _Refused("login" if registry.tried_login else "anonymous")
    if code == 404:
        raise _Refused(f"the registry has no {registry.repository}@{digest[:19]}… — it answered 404"
                       f"{_error_code(response, body)}: no machine could pull it")
    if code == 429:
        raise _NotChecked("the registry asked to be asked later (429)")
    raise _NotChecked(f"the registry answered {code}{_error_code(response, body)}")


def rented_accelerator(build: Any, engine: Any) -> str:
    """The maker of the cards a build's rented machines are searched for (D303, D309): the platform
    the build requires, where it names one an offer can say, else its engine's first."""
    from .config import OFFER_ACCELERATORS, engine_accelerators

    required = next((c for c in getattr(build, "requires", None) or [] if c in OFFER_ACCELERATORS), None)
    return required or (engine_accelerators(engine) or ("cuda",))[0]


def remember(database: Any, check: ImageCheck) -> None:
    """Keep a check that reached its registry, by image, in the directory: the size it read is what
    a rented machine downloads, counted for its download and its disk where the catalog states no
    size and no host has measured one — never its card (`Fleet.download_sizes`). One that did not
    reach its registry says nothing new."""
    if not check.checked:
        return
    from .directory import REGISTRY_IMAGE, DirectoryStore

    kept = {k: v for k, v in check.as_dict().items() if k != "image"}
    DirectoryStore(database).put(REGISTRY_IMAGE, check.image, kept)


def remembered(database: Any, image: str) -> Optional[dict[str, Any]]:
    """The last check of this image that reached its registry, or None."""
    from .directory import REGISTRY_IMAGE, DirectoryStore

    found = DirectoryStore(database).get(REGISTRY_IMAGE, image)
    return found[0] if found else None
