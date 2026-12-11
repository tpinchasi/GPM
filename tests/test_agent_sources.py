"""Where an agent fetches from, named in its own settings and asked at setup (S26 §4, D333).

`hub_endpoint`, `package_index`, `releases_api`, `ca_file` and `https_proxy`: each put into the
agent's environment as it starts, under the name it stands for, where that holds none — an agent
started with the machine is given only `PATH` (D154). Against a fake hub, a fake package index and a
fake releases API served over real TLS on loopback, under a CA made here; a fake proxy that tunnels
to them. Nothing here reaches beyond this machine: the public sources are a closed port on loopback
(conftest), and a name a proxy is asked for is never looked up.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import io
import ipaddress
import json
import os
import select
import socket
import ssl
import subprocess
import sys
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Optional

import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from gpm_agent import cli, installs, modelhub, sources, vllm_install, whisper_build
from gpm_agent import platform as host_platform
from gpm_agent.ollama_server import OllamaServer
from gpm_agent.settings import Settings, SettingsError, as_file, fingerprint, load, save

AGENT_KEY = "gpmg_" + "c" * 64
#: A name only the fake proxy knows: asked to reach it, the proxy tunnels to the fake mirror.
MIRROR_NAME = "mirror.test"
NAMES = tuple(sources.ENVIRONMENT.values()) + ("https_proxy", "NO_PROXY", "no_proxy")

posix_only = pytest.mark.skipif(os.name == "nt", reason="runs a POSIX virtual environment and process")


@pytest.fixture(autouse=True)
def clean_environment():
    """The process's environment as it was, after every test — `apply` writes into it, as the agent's
    start does — and without any name of the five's before it."""
    saved = dict(os.environ)
    for name in NAMES:
        os.environ.pop(name, None)
    yield
    os.environ.clear()
    os.environ.update(saved)


# --- a CA, and servers under it ---


def make_ca(directory: Path, name: str = "test mirror CA") -> tuple[Path, Path, Path]:
    """A CA, and a server certificate under it for 127.0.0.1, localhost and `MIRROR_NAME`: the CA's
    file, the certificate's and its key's."""
    directory.mkdir(parents=True, exist_ok=True)
    key = ec.generate_private_key(ec.SECP256R1())
    now = datetime.datetime.now(datetime.timezone.utc)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    ca = (x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name).public_key(key.public_key())
          .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(minutes=5))
          .not_valid_after(now + datetime.timedelta(days=1))
          .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
          .add_extension(x509.KeyUsage(digital_signature=False, key_cert_sign=True, crl_sign=True,
                                       content_commitment=False, key_encipherment=False, data_encipherment=False,
                                       key_agreement=False, encipher_only=False, decipher_only=False), critical=True)
          .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
          .sign(key, hashes.SHA256()))
    server_key = ec.generate_private_key(ec.SECP256R1())
    server = (x509.CertificateBuilder().subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, MIRROR_NAME)]))
              .issuer_name(ca_name).public_key(server_key.public_key()).serial_number(x509.random_serial_number())
              .not_valid_before(now - datetime.timedelta(minutes=5)).not_valid_after(now + datetime.timedelta(days=1))
              .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
              .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
              .add_extension(x509.SubjectAlternativeName([
                  x509.IPAddress(ipaddress.ip_address("127.0.0.1")), x509.DNSName("localhost"),
                  x509.DNSName(MIRROR_NAME)]), critical=False)
              .add_extension(x509.SubjectKeyIdentifier.from_public_key(server_key.public_key()), critical=False)
              .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(key.public_key()), critical=False)
              .sign(key, hashes.SHA256()))
    (directory / "ca.pem").write_bytes(ca.public_bytes(serialization.Encoding.PEM))
    (directory / "server.pem").write_bytes(server.public_bytes(serialization.Encoding.PEM))
    (directory / "server.key").write_bytes(server_key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    return directory / "ca.pem", directory / "server.pem", directory / "server.key"


Answer = tuple[int, str, bytes]


class Mirror:
    """An HTTPS server on loopback answering GETs from `routes` (path → status, content type, body),
    404 otherwise, and keeping every path it was asked for."""

    def __init__(self, certificate: Path, key: Path) -> None:
        self.routes: dict[str, Answer] = {}
        self.asked: list[str] = []
        mirror = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 - the standard library's name
                mirror.asked.append(self.path)
                status, kind, body = mirror.routes.get(self.path.split("?")[0], (404, "text/plain", b"not here"))
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_: object) -> None:
                pass

        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certificate, key)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.socket = context.wrap_socket(self.server.socket, server_side=True)
        # A client that refuses the certificate drops the connection: what the tests expect, not news.
        self.server.handle_error = lambda request, address: None
        self.port = self.server.server_address[1]
        self.url = f"https://127.0.0.1:{self.port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def json(self, path: str, body: object) -> None:
        self.routes[path] = (200, "application/json", json.dumps(body).encode())

    def bytes(self, path: str, body: bytes, kind: str = "application/octet-stream") -> None:
        self.routes[path] = (200, kind, body)

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class Proxy:
    """An HTTP proxy on loopback that answers every CONNECT by tunnelling to `to` on this machine,
    whatever name it was asked for — and keeps what it was asked."""

    def __init__(self, to: int) -> None:
        self.to = to
        self.asked: list[str] = []
        self.listener = socket.socket()
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(16)
        self.url = f"http://127.0.0.1:{self.listener.getsockname()[1]}"
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while True:
            try:
                client, _ = self.listener.accept()
            except OSError:
                return
            threading.Thread(target=self._tunnel, args=(client,), daemon=True).start()

    def _tunnel(self, client: socket.socket) -> None:
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = client.recv(4096)
            if not chunk:
                client.close()
                return
            head += chunk
        self.asked.append(head.split(b"\r\n")[0].decode())
        upstream = socket.create_connection(("127.0.0.1", self.to))
        client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
        ends = [client, upstream]
        try:
            while True:
                ready, _, _ = select.select(ends, [], [], 10)
                if not ready:
                    return
                for end in ready:
                    data = end.recv(65536)
                    if not data:
                        return
                    (upstream if end is client else client).sendall(data)
        except OSError:
            return
        finally:
            client.close()
            upstream.close()

    def close(self) -> None:
        self.listener.close()


@pytest.fixture
def tls(tmp_path):
    """A CA and a mirror under it; a second CA that signed nothing the mirror shows."""
    ca, certificate, key = make_ca(tmp_path / "ca")
    other, _, _ = make_ca(tmp_path / "other-ca", "another CA")
    mirror = Mirror(certificate, key)
    try:
        yield ca, other, mirror
    finally:
        mirror.close()


@pytest.fixture
def no_lookups(monkeypatch):
    """No name is looked up but this machine's own: a fetch that went around the proxy fails here
    rather than asking the network's resolver."""
    real = socket.getaddrinfo

    def only_loopback(host, *args, **kwargs):
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise socket.gaierror(f"no lookups in tests: {host}")
        return real(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", only_loopback)


def settings_with(**sources_named) -> Settings:
    return Settings(key_hash=fingerprint(AGENT_KEY), **sources_named)


# --- the settings ---


@pytest.mark.parametrize(("field", "value"), [
    ("hub_endpoint", "https://hub-mirror.example"),
    ("hub_endpoint", "https://nexus.example/repository/hub-proxy"),
    ("hub_endpoint", "http://127.0.0.1:8899"),
    ("package_index", "https://artifactory.example/api/pypi/pypi-remote/simple"),
    ("package_index", "/srv/wheels"),
    ("package_index", "~/wheels"),
    ("releases_api", "https://releases-mirror.example/api"),
    ("ca_file", "/etc/ssl/internal-ca.pem"),
    ("ca_file", "~/internal-ca.pem"),
    ("ca_file", "/Users/Jane Doe/internal-ca.pem"),
    ("https_proxy", "http://proxy.example:3128"),
    ("https_proxy", "https://proxy.example:3129/"),
])
def test_a_source_in_its_form_is_accepted_and_kept_in_the_file(tmp_path, field, value):
    named = settings_with(**{field: value})
    named.check()
    save(named, tmp_path / "agent.json")
    assert getattr(load(tmp_path / "agent.json"), field) == value


@pytest.mark.parametrize(("field", "value", "words"), [
    ("hub_endpoint", "http://hub-mirror.example", "must be https"),
    ("releases_api", "http://10.0.0.5/api", "must be https"),
    ("package_index", "http://pypi-mirror.example/simple", "must be https"),
    ("hub_endpoint", "https://user:secret@hub-mirror.example", "user name or password"),
    ("https_proxy", "http://user:secret@proxy.example:3128", "user name or password"),
    ("hub_endpoint", "ftp://hub-mirror.example", r"not an http\(s\) address"),
    ("hub_endpoint", "https://hub-mirror.example/?token=x", "no query or fragment"),
    ("https_proxy", "http://proxy.example:3128/some/path", "the proxy's address alone"),
    ("package_index", "wheels", "absolute path"),
    ("ca_file", "internal-ca.pem", "absolute path"),
    ("hub_endpoint", " https://hub-mirror.example", "no space at either end"),
    ("hub_endpoint", "https://hub mirror.example", "no spaces"),
    ("hub_endpoint", 7, "text"),
])
def test_a_source_out_of_its_form_stops_the_settings_loading(tmp_path, field, value, words):
    with pytest.raises(SettingsError, match=words):
        settings_with(**{field: value}).check()
    path = tmp_path / "agent.json"
    path.write_text(json.dumps({"key_hash": fingerprint(AGENT_KEY), field: value}))
    path.chmod(0o600)
    with pytest.raises(SettingsError, match=field):
        load(path)


def test_unset_sources_leave_a_settings_file_as_it_was():
    assert not set(sources.FIELDS) & set(as_file(settings_with()))


def test_each_setting_stands_for_the_name_its_reader_already_reads():
    """Each setting's name in the environment is the one its reader looks up, and the public sources
    setup tries are the readers' own defaults (read from the source: conftest stands in for them)."""
    ENVIRONMENT = sources.ENVIRONMENT
    assert ENVIRONMENT["hub_endpoint"] == "HF_ENDPOINT" and modelhub.DEFAULT_ENDPOINT == "https://huggingface.co"
    assert ENVIRONMENT["package_index"] == vllm_install.INDEX_ENV and vllm_install.DEFAULT_INDEX == "https://pypi.org/simple"
    assert ENVIRONMENT["releases_api"] == installs.API_ENV and installs.DEFAULT_API == "https://api.github.com"
    shipped = Path(sources.__file__).read_text()
    for value in (modelhub.DEFAULT_ENDPOINT, vllm_install.DEFAULT_INDEX, installs.DEFAULT_API):
        assert f'"{value}"' in shipped


# --- as the agent starts ---


def test_the_settings_are_put_into_the_agents_environment(tls):
    ca, _, _ = tls
    said = sources.apply(settings_with(hub_endpoint="https://hub-mirror.example", package_index="~/wheels",
                                       releases_api="https://releases-mirror.example", ca_file=str(ca),
                                       https_proxy="http://proxy.example:3128"))
    assert said == []
    assert os.environ["HF_ENDPOINT"] == "https://hub-mirror.example"
    assert os.environ["GPM_PYPI_INDEX"] == os.path.expanduser("~/wheels")
    assert os.environ["GPM_GITHUB_API"] == "https://releases-mirror.example"
    assert os.environ["SSL_CERT_FILE"] == str(ca)
    assert os.environ["HTTPS_PROXY"] == "http://proxy.example:3128"
    assert os.environ["NO_PROXY"] == sources.LOOPBACK_NAMES, "this machine's own addresses never go through it"


def test_the_environment_wins_over_the_settings_and_says_so():
    os.environ["HF_ENDPOINT"] = "https://from-the-environment.example"
    os.environ["https_proxy"] = "http://env-user:env-secret@env-proxy.example:3128"
    os.environ["NO_PROXY"] = "internal.example"
    said = sources.apply(settings_with(hub_endpoint="https://hub-mirror.example",
                                       https_proxy="http://proxy.example:3128"))
    assert os.environ["HF_ENDPOINT"] == "https://from-the-environment.example"
    assert "HTTPS_PROXY" not in os.environ
    assert os.environ["NO_PROXY"] == "internal.example", "the owner's own list is theirs"
    assert len(said) == 2 and all("is used before it" in words for words in said)
    assert not any("env-secret" in words for words in said), "a password in an address is never said"


def test_a_ca_file_that_cannot_be_read_stops_the_start(tmp_path):
    with pytest.raises(SettingsError, match="cannot be read"):
        sources.apply(settings_with(ca_file=str(tmp_path / "missing.pem")))
    (tmp_path / "not-a-ca.pem").write_text("hello\n")
    with pytest.raises(SettingsError, match="ca_file"):
        sources.apply(settings_with(ca_file=str(tmp_path / "not-a-ca.pem")))
    assert "SSL_CERT_FILE" not in os.environ


def test_the_ollama_server_it_runs_is_given_the_proxy_and_the_ca_and_nothing_else_of_them(tmp_path, tls):
    ca, _, _ = tls
    sources.apply(settings_with(hub_endpoint="https://hub-mirror.example", package_index="/srv/wheels",
                                ca_file=str(ca), https_proxy="http://proxy.example:3128"))
    server = OllamaServer(tmp_path / "state", engine_url="http://127.0.0.1:11434", models_path=str(tmp_path / "models"),
                          client=None)
    environment = server.environment()
    assert environment["HTTPS_PROXY"] == "http://proxy.example:3128"
    assert environment["SSL_CERT_FILE"] == str(ca)
    assert environment["NO_PROXY"] == sources.LOOPBACK_NAMES, "its own address on loopback is never proxied"
    assert environment["OLLAMA_HOST"] == "127.0.0.1:11434"
    assert "HF_ENDPOINT" not in environment and "GPM_PYPI_INDEX" not in environment
    # Every other program the agent starts is given the short list, as before.
    assert "HTTPS_PROXY" not in host_platform.program_environment({})
    assert "SSL_CERT_FILE" not in host_platform.program_environment({})


# --- the agent's fetches, through the settings, over TLS under the test CA ---


def hub_with_one_file(mirror: Mirror, prefix: str = "", repo: str = "owner/model") -> bytes:
    """A repository of one weights file and its configuration, as the hub's API lists and serves it,
    under `prefix` — where a repository manager serves its proxy of the hub."""
    content = b"weights" * 100
    mirror.json(f"{prefix}/api/models/{repo}/tree/main", [
        {"type": "file", "path": "model.safetensors", "size": len(content),
         "lfs": {"oid": hashlib.sha256(content).hexdigest()}},
        {"type": "file", "path": "config.json", "size": 2, "oid": "0" * 40},
    ])
    mirror.bytes(f"{prefix}/{repo}/resolve/main/model.safetensors", content)
    mirror.bytes(f"{prefix}/{repo}/resolve/main/config.json", b"{}", "application/json")
    return content


async def test_a_build_is_fetched_from_the_hub_mirror_its_settings_name(tmp_path, tls):
    ca, _, mirror = tls
    content = hub_with_one_file(mirror, "/hub-proxy")
    sources.apply(settings_with(hub_endpoint=f"{mirror.url}/hub-proxy", ca_file=str(ca)))
    async for _ in modelhub.fetch("owner/model", tmp_path / "models"):
        pass
    landed = modelhub.directory_for(tmp_path / "models", "owner/model")
    assert (landed / "model.safetensors").read_bytes() == content
    assert modelhub.is_complete(landed)
    assert "/hub-proxy/api/models/owner/model/tree/main?recursive=true" in mirror.asked


async def test_without_the_ca_that_signed_it_the_mirror_is_not_trusted(tmp_path, tls):
    _, other, mirror = tls
    hub_with_one_file(mirror)
    sources.apply(settings_with(hub_endpoint=mirror.url, ca_file=str(other)))
    with pytest.raises(modelhub.HubRefused, match="CERTIFICATE_VERIFY_FAILED|certificate verify failed"):
        await modelhub.listing("owner/model")


async def test_a_build_is_fetched_through_the_proxy_its_settings_name(tmp_path, tls, no_lookups):
    ca, _, mirror = tls
    content = hub_with_one_file(mirror)
    proxy = Proxy(mirror.port)
    try:
        sources.apply(settings_with(hub_endpoint=f"https://{MIRROR_NAME}", ca_file=str(ca), https_proxy=proxy.url))
        async for _ in modelhub.fetch("owner/model", tmp_path / "models"):
            pass
    finally:
        proxy.close()
    assert (modelhub.directory_for(tmp_path / "models", "owner/model") / "model.safetensors").read_bytes() == content
    assert proxy.asked and all(line.startswith(f"CONNECT {MIRROR_NAME}:443") for line in proxy.asked)


def release_on(mirror: Mirror, data: bytes, *, digest: Optional[str] = None) -> None:
    mirror.json("/repos/ollama/ollama/releases/latest", {
        "tag_name": "v0.40.10", "draft": False,
        "assets": [{"name": "ollama-darwin.tgz", "id": 7, "size": len(data),
                    "digest": f"sha256:{digest or hashlib.sha256(data).hexdigest()}"}],
    })
    mirror.bytes("/repos/ollama/ollama/releases/assets/7", data)


async def test_an_engines_release_is_fetched_from_the_releases_mirror_and_its_digest_still_checked(tmp_path, tls):
    ca, _, mirror = tls
    data = b"an engine's archive"
    release_on(mirror, data)
    sources.apply(settings_with(releases_api=mirror.url, ca_file=str(ca)))
    releases = installs.GitHubReleases("ollama/ollama")
    async with httpx.AsyncClient(timeout=10, follow_redirects=True) as http:  # as the installer makes it
        release = await releases.latest(http)
        assert release.version == "0.40.10"
        landed = await releases.download(http, release.assets[0], tmp_path / "downloads", lambda _: None)
    assert landed.read_bytes() == data

    release_on(mirror, b"something else", digest=hashlib.sha256(data).hexdigest())
    async with httpx.AsyncClient(timeout=10, follow_redirects=True) as http:
        release = await releases.latest(http)
        with pytest.raises(installs.InstallRefused, match="digest|longer than its release says|stopped at"):
            await releases.download(http, release.assets[0], tmp_path / "other-downloads", lambda _: None)


# --- pip, from an index or a directory of wheels ---


def test_pip_is_told_the_ca_and_the_proxy_its_index_is_reached_with(tmp_path):
    environ = {"GPM_PYPI_INDEX": "https://pypi-mirror.example/simple", "SSL_CERT_FILE": "/etc/ssl/internal-ca.pem",
               "HTTPS_PROXY": "http://proxy.example:3128"}
    assert vllm_install.index_arguments(environ) == [
        "--index-url", "https://pypi-mirror.example/simple", "--cert", "/etc/ssl/internal-ca.pem",
        "--proxy", "http://proxy.example:3128"]
    on_this_machine = {**environ, "GPM_PYPI_INDEX": "https://127.0.0.1:8443/simple"}
    assert "--proxy" not in vllm_install.index_arguments(on_this_machine)
    exempt = {**environ, "NO_PROXY": ".example"}
    assert "--proxy" not in vllm_install.index_arguments(exempt)
    (tmp_path / "wheels").mkdir()
    directory = {**environ, "GPM_PYPI_INDEX": str(tmp_path / "wheels")}
    assert vllm_install.index_arguments(directory) == ["--no-index", "--find-links", str(tmp_path / "wheels")]
    with pytest.raises(installs.InstallRefused, match="user name or password"):
        vllm_install.index_arguments({**environ, "HTTPS_PROXY": "http://user:secret@proxy.example:3128"})
    # PyPI itself, through the proxy, as before an index was named.
    assert vllm_install.index_arguments({"HTTPS_PROXY": "http://proxy.example:3128"}) == [
        "--index-url", "https://pypi.org/simple", "--proxy", "http://proxy.example:3128"]


def test_whisper_cpps_cmake_comes_from_the_index_named_else_as_pip_chooses(tmp_path):
    assert whisper_build.cmake_index({}) == []
    assert whisper_build.cmake_index({"SSL_CERT_FILE": "/ca.pem"}) == ["--cert", "/ca.pem"]
    (tmp_path / "wheels").mkdir()
    assert whisper_build.cmake_index({"GPM_PYPI_INDEX": str(tmp_path / "wheels")}) == [
        "--no-index", "--find-links", str(tmp_path / "wheels")]
    argv = whisper_build.pip_argv(tmp_path / "venv", ["--no-index", "--find-links", "/w"])
    assert argv[argv.index("--find-links") + 1] == "/w" and argv[-2:] == ["-r", str(tmp_path / "venv" / whisper_build.REQUIREMENTS)]


def a_wheel(name: str = "gpmtestpkg", version: str = "1.0") -> tuple[str, bytes]:
    """A wheel pip installs: one module, its metadata and its record."""
    dist = f"{name}-{version}.dist-info"
    files = {
        f"{name}/__init__.py": b"VALUE = 1\n",
        f"{dist}/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n".encode(),
        f"{dist}/WHEEL": b"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }

    def entry(path: str, data: bytes) -> str:
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        return f"{path},sha256={digest},{len(data)}"

    record = "\n".join([*(entry(path, data) for path, data in files.items()), f"{dist}/RECORD,,"]) + "\n"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path, data in files.items():
            archive.writestr(path, data)
        archive.writestr(f"{dist}/RECORD", record)
    return f"{name}-{version}-py3-none-any.whl", buffer.getvalue()


def pip_install(venv: Path, work: Path, requirements: str, environ: dict[str, str]) -> subprocess.CompletedProcess:
    """pip, exactly as the installer runs it for a locked set."""
    work.mkdir(parents=True, exist_ok=True)
    (work / "requirements.txt").write_text(requirements)
    argv = vllm_install.pip_argv(venv, work / "requirements.txt", vllm_install.index_arguments(environ))
    env = host_platform.program_environment({"TMPDIR": str(work), **vllm_install.PIP_SETTINGS})
    return subprocess.run(argv, env=env, capture_output=True, text=True, timeout=240, check=False)


@posix_only
@pytest.mark.timeout(300)
def test_a_locked_set_installs_from_an_index_under_the_ca_and_from_a_directory_and_never_a_changed_file(tmp_path, tls):
    ca, other, mirror = tls
    name, data = a_wheel()
    digest = hashlib.sha256(data).hexdigest()
    mirror.bytes("/simple/gpmtestpkg/", f'<a href="/files/{name}#sha256={digest}">{name}</a>'.encode(), "text/html")
    mirror.bytes(f"/files/{name}", data)
    venv = tmp_path / "venv"
    made = subprocess.run(vllm_install.venv_argv(sys.executable, venv), env=host_platform.program_environment({}),
                          capture_output=True, text=True, timeout=240, check=False)
    assert made.returncode == 0, made.stdout + made.stderr
    locked = f"gpmtestpkg==1.0 --hash=sha256:{digest}\n"
    index = {"GPM_PYPI_INDEX": f"{mirror.url}/simple", "SSL_CERT_FILE": str(ca)}

    untrusted = pip_install(venv, tmp_path / "w1", locked, {**index, "SSL_CERT_FILE": str(other)})
    assert untrusted.returncode != 0, "an index whose certificate the CA file did not sign is not used"

    changed = pip_install(venv, tmp_path / "w2", f"gpmtestpkg==1.0 --hash=sha256:{'0' * 64}\n", index)
    assert changed.returncode != 0 and vllm_install._HASH_MISMATCH in changed.stdout + changed.stderr, \
        "a file the mirror serves is installed only where the locked set names its digest"

    installed = pip_install(venv, tmp_path / "w3", locked, index)
    assert installed.returncode == 0, installed.stdout + installed.stderr
    assert f"/files/{name}" in mirror.asked

    wheels = tmp_path / "wheels"
    wheels.mkdir()
    (wheels / name).write_bytes(data)
    subprocess.run([str(vllm_install.venv_python(venv)), "-m", "pip", "uninstall", "-y", "gpmtestpkg"],
                   capture_output=True, check=True, timeout=120)
    from_directory = pip_install(venv, tmp_path / "w4", locked, {"GPM_PYPI_INDEX": str(wheels)})
    assert from_directory.returncode == 0, from_directory.stdout + from_directory.stderr
    imported = subprocess.run([str(vllm_install.venv_python(venv)), "-c", "import gpmtestpkg; print(gpmtestpkg.VALUE)"],
                              capture_output=True, text=True, timeout=60, check=False)
    assert imported.stdout.strip() == "1"


# --- an agent started with only PATH ---


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def until(condition: Callable[[], bool], within_s: float, what: str) -> None:
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.1)
    raise AssertionError(f"not within {within_s} s: {what}")


@posix_only
@pytest.mark.timeout(120)
def test_an_agent_given_only_path_fetches_from_the_sources_its_settings_name(tmp_path, tls):
    ca, _, mirror = tls
    release_on(mirror, b"an engine's archive")
    port = free_port()
    settings = Settings(
        key_hash=fingerprint(AGENT_KEY), port=port, engine="ollama", install_engines=True,
        engine_url=f"http://127.0.0.1:{free_port()}", models_path=str(tmp_path / "models"),
        engines_path=str(tmp_path / "engines"), releases_api=mirror.url, ca_file=str(ca),
    )
    path = save(settings, tmp_path / "agent.json")
    agent = subprocess.Popen(
        [sys.executable, "-I", "-m", "gpm_agent.cli", "--config", str(path), "serve"],
        env={"PATH": os.environ.get("PATH", "")}, cwd=tmp_path,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    try:
        url = f"http://127.0.0.1:{port}/agent/v1"
        headers = {"Authorization": f"Bearer {AGENT_KEY}"}

        def answers() -> bool:
            try:
                return httpx.get(f"{url}/facts", headers=headers, timeout=5).status_code == 200
            except httpx.HTTPError:
                return agent.poll() is not None
        until(answers, 60, "the agent answers")
        assert agent.poll() is None, agent.stdout.read().decode() if agent.stdout else ""
        httpx.put(f"{url}/engine/version", headers=headers, json={"version": "latest", "switch": False}, timeout=10)
        until(lambda: "/repos/ollama/ollama/releases/latest" in mirror.asked, 30,
              "the agent asks the releases mirror its settings name, trusting the CA they name")
    finally:
        agent.terminate()
        try:
            agent.wait(timeout=20)
        except subprocess.TimeoutExpired:
            agent.kill()


# --- setup: asked where the public sources cannot be reached ---


def init(path: Path, *options: str) -> int:
    return cli.main(["-c", str(path), "init", *options])


def test_a_mirror_named_at_setup_is_checked_and_written(tmp_path, tls, capsys):
    ca, _, mirror = tls
    path = tmp_path / "agent.json"
    assert init(path, "--engine", "whisper-cpp", "--hub-endpoint", mirror.url, "--ca-file", str(ca)) == 0
    written = load(path)
    assert (written.hub_endpoint, written.ca_file) == (mirror.url, str(ca))
    assert mirror.asked, "it was reached before it was written"
    assert f"the model hub, {mirror.url}: answers" in capsys.readouterr().out


def test_a_mirror_whose_certificate_the_ca_did_not_sign_is_refused_and_nothing_written(tmp_path, tls, capsys):
    _, other, mirror = tls
    path = tmp_path / "agent.json"
    assert init(path, "--hub-endpoint", mirror.url) == 1
    assert "not trusted" in capsys.readouterr().out
    assert init(path, "--hub-endpoint", mirror.url, "--ca-file", str(other)) == 1
    assert "not signed by the CA file given" in capsys.readouterr().out
    assert not path.exists()


def test_a_mirror_out_of_its_form_is_refused_before_anything_is_reached(tmp_path, capsys):
    path = tmp_path / "agent.json"
    assert init(path, "--hub-endpoint", "http://hub-mirror.example") == 1
    assert "must be https" in capsys.readouterr().out
    assert not path.exists()


def test_without_a_terminal_setup_refuses_naming_what_it_could_not_reach(tmp_path, capsys):
    path = tmp_path / "agent.json"
    assert init(path, "--engine", "vllm", "--install-engines", "--check-sources") == 1
    said = capsys.readouterr().out
    assert "could not be reached from this machine" in said
    assert "--hub-endpoint" in said and "--package-index" in said and "--releases-api" not in said
    assert not path.exists()


def test_setup_without_a_terminal_and_without_asking_checks_nothing_public(tmp_path, capsys):
    """As the pool runs it on a machine it rents: no option, no terminal — nothing tried."""
    path = tmp_path / "agent.json"
    assert init(path, "--engine", "vllm", "--install-engines") == 0
    assert "Checking where" not in capsys.readouterr().out


def test_with_mirrors_named_setup_without_a_terminal_goes_through(tmp_path, tls):
    ca, _, mirror = tls
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    path = tmp_path / "agent.json"
    assert init(path, "--engine", "vllm", "--install-engines", "--check-sources", "--hub-endpoint", mirror.url,
                "--package-index", str(wheels), "--ca-file", str(ca)) == 0
    written = load(path)
    assert (written.hub_endpoint, written.package_index) == (mirror.url, str(wheels))


def test_at_a_terminal_setup_asks_for_what_it_could_not_reach(tmp_path, tls, monkeypatch, capsys):
    ca, other, mirror = tls
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    answers = iter([
        "",                          # no proxy
        "relative.pem",              # a CA file not in its form: asked again
        str(ca),                     # the CA
        "http://hub-mirror.example",  # a hub mirror in clear text: asked again
        mirror.url,                  # the hub mirror
        str(tmp_path / "missing"),   # a directory that is not there: asked again
        str(wheels),                 # the directory of wheels
        "",                          # the releases: left unset
    ])
    asked: list[str] = []

    def answer(prompt: str) -> str:
        asked.append(prompt)
        return next(answers)

    monkeypatch.setattr(sources, "at_terminal", lambda: True)
    monkeypatch.setattr("builtins.input", answer)
    path = tmp_path / "agent.json"
    assert init(path, "--engine", "auto", "--install-engines") == 0
    written = load(path)
    assert (written.ca_file, written.hub_endpoint, written.package_index, written.https_proxy, written.releases_api) == (
        str(ca), mirror.url, str(wheels), None, None)
    said = capsys.readouterr().out
    assert "Checking where this agent fetches from" in said
    assert "releases_api left unset" in said
    assert "Ollama names no mirror" in said, "an engine whose registry has none is told how its models arrive"
    assert len(asked) == 8


def test_an_agent_already_set_up_is_shown_checked_and_changed_by_gpm_agent_sources(tmp_path, tls, capsys, monkeypatch):
    ca, _, mirror = tls
    path = tmp_path / "agent.json"
    assert init(path, "--engine", "whisper-cpp") == 0
    key_hash = load(path).key_hash
    capsys.readouterr()
    assert cli.main(["-c", str(path), "sources"]) == 0
    shown = capsys.readouterr().out
    assert "hub_endpoint" in shown and "unset" in shown

    assert cli.main(["-c", str(path), "sources", "--check"]) == 1, "the hub cannot be reached, and nobody to ask"
    assert load(path).hub_endpoint is None
    capsys.readouterr()

    monkeypatch.setattr("gpm_agent.startup.registered", lambda machine, settings_path: False)
    assert cli.main(["-c", str(path), "sources", "--hub-endpoint", mirror.url, "--ca-file", str(ca)]) == 0
    assert (load(path).hub_endpoint, load(path).ca_file) == (mirror.url, str(ca))
    assert load(path).key_hash == key_hash, "the key is kept"
    assert cli.main(["-c", str(path), "sources", "--check"]) == 0
    assert "Nothing to change" in capsys.readouterr().out

    assert cli.main(["-c", str(path), "sources", "--hub-endpoint", ""]) == 0
    assert load(path).hub_endpoint is None and load(path).ca_file == str(ca)


def test_a_mirror_is_checked_again_through_a_proxy_named_after_it():
    """A mirror that answered directly is reached again once a proxy is named, as it will be reached."""
    calls: list[tuple[str, Optional[str]]] = []

    def reach(address, *, ca_file=None, proxy=None):
        calls.append((address, proxy))
        if address == "https://hub-mirror.example":
            return None if proxy is None else "the proxy refused it"
        return None if proxy else "could not be reached"

    answers = iter(["http://proxy.example:3128", "", ""])
    said: list[str] = []
    settings = Settings(key_hash=fingerprint(AGENT_KEY), engine="vllm", install_engines=True)
    settled = sources.settle(settings, {"hub_endpoint": "https://hub-mirror.example"}, check_public=True,
                             terminal=True, ask=lambda prompt: next(answers), say=said.append, reach=reach)
    assert ("https://hub-mirror.example", "http://proxy.example:3128") in calls
    assert settled.https_proxy == "http://proxy.example:3128"
    assert settled.hub_endpoint is None, "left unset when asked again, rather than written unchecked"


# --- the guide's example ---


def test_the_examples_hosts_from_an_inventory_are_hosts_the_pools_file_takes(tmp_path):
    import yaml
    from gpm_server.config import HostConfig

    inventory = tmp_path / "inventory.csv"
    inventory.write_text("id,address,engine,workers\ngpu-r12-07,gpu-r12-07.dc.example,ollama,8\ngpu-r12-08,10.1.2.3,,\n")
    example = Path(__file__).parent.parent / "examples" / "hosts-from-inventory.py"
    ran = subprocess.run([sys.executable, str(example), str(inventory)], capture_output=True, text=True, timeout=60,
                         check=False)
    assert ran.returncode == 0, ran.stderr
    hosts = [HostConfig.model_validate(entry) for entry in yaml.safe_load(ran.stdout)["hosts"]]
    assert [(h.id, h.engine, h.workers, h.agent.bearer_env) for h in hosts] == [
        ("gpu-r12-07", "ollama", 8, "AGENT_KEY_GPU_R12_07"), ("gpu-r12-08", "auto", 4, "AGENT_KEY_GPU_R12_08")]

    inventory.write_text("id,address\ngpu-r12-07,gpu r12 07; rm -rf /\n")
    refused = subprocess.run([sys.executable, str(example), str(inventory)], capture_output=True, text=True,
                             timeout=60, check=False)
    assert refused.returncode == 1 and "nothing was written" in refused.stderr and not refused.stdout
