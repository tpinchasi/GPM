"""A container registry, in the process: the OCI distribution API as an image's check asks it
(D-IMAGE-CHECK) — token auth through a separate service, manifests and indexes by digest, a blob
answered through a redirect to storage elsewhere, as Docker Hub's and GitHub's registries do.

Handed to the pool as an `httpx.MockTransport` (`transport`), so no test reaches a real registry."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
from typing import Any, Optional

import httpx

INDEX = "application/vnd.oci.image.index.v1+json"
MANIFEST = "application/vnd.oci.image.manifest.v1+json"
CONFIG = "application/vnd.oci.image.config.v1+json"
LAYER = "application/vnd.oci.image.layer.v1.tar+gzip"


def digest_of(body: bytes) -> str:
    return "sha256:" + hashlib.sha256(body).hexdigest()


class FakeRegistry:
    """`host`'s registry, its tokens at `auth.example`, its blobs' storage at `storage.example`.

    `private`: a repository is given only to `login` (user, password); else to anyone, anonymously.
    `answer`: set to a status to answer every manifest with it (a registry down, or asking to wait).
    `storage`: where a blob is redirected to; `redirect_body`, what that redirect carries as its body;
    `encoding`: a `Content-Encoding` every manifest is said to be answered in.
    """

    def __init__(self, host: str = "registry.example", *, private: bool = False,
                 login: Optional[tuple[str, str]] = None, auth: str = "bearer", realm: Optional[str] = None):
        self.host, self.private, self.login, self.auth = host, private, login, auth
        self.realm = realm or "https://auth.example/token"
        self.manifests: dict[tuple[str, str], tuple[str, bytes]] = {}
        self.blobs: dict[str, bytes] = {}
        self.seen: list[httpx.Request] = []
        self.answer: Optional[int] = None
        #: Bytes answered for a digest in place of its own (a registry answering another image).
        self.tampered: dict[str, bytes] = {}
        self.storage = "https://storage.example"
        self.redirect_body: Any = None
        self.encoding: Optional[str] = None

    # --- what it holds ---

    def blob(self, body: bytes) -> dict[str, Any]:
        digest = digest_of(body)
        self.blobs[digest] = body
        return {"digest": digest, "size": len(body)}

    def image(self, repo: str, *, platform: str = "linux/amd64", env: Optional[list[str]] = None,
              layers: tuple[int, ...] = (1000, 2000), config_type: str = CONFIG) -> str:
        """One platform's image, by its manifest's digest."""
        os_, arch, *variant = platform.split("/")
        config = {"os": os_, "architecture": arch, "config": {"Env": env or ["PATH=/usr/bin"]}}
        if variant:
            config["variant"] = variant[0]
        manifest = {
            "schemaVersion": 2, "mediaType": MANIFEST,
            "config": {"mediaType": config_type, **self.blob(json.dumps(config).encode())},
            "layers": [{"mediaType": LAYER, "digest": "sha256:" + f"{n:064x}", "size": n} for n in layers],
        }
        body = json.dumps(manifest).encode()
        digest = digest_of(body)
        self.manifests[(repo, digest)] = (MANIFEST, body)
        return digest

    def index(self, repo: str, platforms: dict[str, str], *, attestation: bool = True) -> str:
        """An index of platforms, each an image's manifest digest — with an attestation's entry, as
        a build made with provenance has."""
        entries = []
        for platform, digest in platforms.items():
            os_, arch, *variant = platform.split("/")
            said = {"os": os_, "architecture": arch, **({"variant": variant[0]} if variant else {})}
            entries.append({"mediaType": MANIFEST, "digest": digest,
                            "size": len(self.manifests[(repo, digest)][1]), "platform": said})
        if attestation:
            entries.append({"mediaType": MANIFEST, "digest": "sha256:" + "e" * 64, "size": 10,
                            "platform": {"os": "unknown", "architecture": "unknown"}})
        body = json.dumps({"schemaVersion": 2, "mediaType": INDEX, "manifests": entries}).encode()
        digest = digest_of(body)
        self.manifests[(repo, digest)] = (INDEX, body)
        return digest

    def raw(self, repo: str, document: Any, media: str = MANIFEST) -> str:
        """A manifest of any shape, by its digest — as a registry answering what is not the API."""
        body = json.dumps(document).encode()
        digest = digest_of(body)
        self.manifests[(repo, digest)] = (media, body)
        return digest

    def ref(self, repo: str, digest: str) -> str:
        return f"{self.host}/{repo}@{digest}"

    # --- the API ---

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def _basic_is_login(self, header: Optional[str]) -> bool:
        if not header or not header.startswith("Basic ") or self.login is None:
            return False
        return base64.b64decode(header[6:]).decode() == f"{self.login[0]}:{self.login[1]}"

    def _may_read(self, request: httpx.Request) -> bool:
        said = request.headers.get("authorization")
        if self.auth == "basic":
            return not self.private or self._basic_is_login(said)
        return said in ("Bearer token-for-the-login", *(() if self.private else ("Bearer anonymous-token",)))

    def _challenge(self, repo: str) -> httpx.Response:
        if self.auth == "basic":
            return httpx.Response(401, headers={"WWW-Authenticate": f'Basic realm="{self.host}"'})
        return httpx.Response(401, headers={"WWW-Authenticate": (
            f'Bearer realm="{self.realm}",service="{self.host}",scope="repository:{repo}:pull"')})

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        url = request.url
        if url.host == "auth.example" and url.path == "/token":
            if self._basic_is_login(request.headers.get("authorization")):
                return httpx.Response(200, json={"token": "token-for-the-login"})
            if request.headers.get("authorization"):
                return httpx.Response(401, json={"errors": [{"code": "UNAUTHORIZED"}]})
            return httpx.Response(200, json={"token": "anonymous-token"})
        if url.host == httpx.URL(self.storage).host:
            assert "authorization" not in request.headers, "no login goes to the storage a blob is redirected to"
            body = self.blobs.get(url.path.rsplit("/", 1)[-1])
            return httpx.Response(200, content=body) if body is not None else httpx.Response(404)
        if url.host != self.host and not (self.host == "docker.io" and url.host == "registry-1.docker.io"):
            raise httpx.ConnectError(f"no such host {url.host}", request=request)
        path = url.path.removeprefix("/v2/")
        repo, _, rest = path.rpartition("/manifests/") if "/manifests/" in path else path.rpartition("/blobs/")
        kind = "manifests" if "/manifests/" in path else "blobs"
        if not self._may_read(request):
            return self._challenge(repo)
        if self.answer is not None:
            return httpx.Response(self.answer, json={"errors": [{"code": "TOOMANYREQUESTS"}]})
        if kind == "blobs":
            return httpx.Response(307, headers={"Location": f"{self.storage}/blobs/{rest}"}, content=self.redirect_body)
        found = self.manifests.get((repo, rest))
        if found is None:
            return httpx.Response(404, json={"errors": [{"code": "MANIFEST_UNKNOWN", "message": "manifest unknown"}]})
        media, body = found
        body = self.tampered.get(rest, body)
        return httpx.Response(200, content=gzip.compress(body) if self.encoding == "gzip" else body,
                              headers={"Content-Type": media, "Docker-Content-Digest": rest,
                                       **({"Content-Encoding": self.encoding} if self.encoding else {})})
