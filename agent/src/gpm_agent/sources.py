"""Where this agent fetches from: the machine administrator's word, kept in the agent's own settings
(S26 §4, D333).

Five settings, the machine's — one set for every engine — each standing for a name the agent already
read from its environment, which still wins where it holds one:

| Setting | Environment name | What reads it |
|---|---|---|
| `hub_endpoint` | `HF_ENDPOINT` | every listing and file fetched from the model hub (`modelhub`) |
| `package_index` | `GPM_PYPI_INDEX` | pip, installing a locked set (vLLM, ONNX Runtime, `pytorch`) and whisper.cpp's cmake |
| `releases_api` | `GPM_GITHUB_API` | the installer: Ollama's and whisper.cpp's releases, whisper.cpp's source |
| `ca_file` | `SSL_CERT_FILE` | the agent's own fetches; pip (`--cert`); the Ollama server it runs, for its pulls |
| `https_proxy` | `HTTPS_PROXY` | the agent's own fetches; pip (`--proxy`); the Ollama server it runs, for its pulls |

**Why in the settings**: an agent started with the machine is given only `PATH` (D154), so a
source named only in an environment reached an agent started by hand and no other. As the agent
starts (`apply`), each setting is put into the agent's own environment under its name, unless the
environment already holds one — where every fetch of the agent's already looks. None of them is a
secret: an address with a user name or password in it is refused, so the environment holds no
credential because of them. The programs the agent starts are still given only the short list of
names (`platform.program_environment`); those that fetch are given these explicitly — the Ollama
server (`fetch_environment`) and pip (`pip_arguments`). The owner's own `restart_command`, run with
the agent's environment as it always was, sees them too; none is a secret.

**Never the pool's**: no verb carries a source, and the pool cannot point an agent at another
mirror. The checks are unchanged, and what they rest on differs by source: a locked set's wheels
are checked against digests GPM's release recorded and the agent carries (`--require-hashes`), so
a package index can serve nothing a set does not name — it can only fail to serve. An engine's
files are checked against the digests its release listing gives, and a hub file against the sizes
and digests the hub's listing gives — listings the mirror itself serves. So a hub or releases
mirror is trusted as the public source is, by the administrator who names it, and is sent the
hub's or GitHub's token where the agent has one.

**At setup** (`settle`): `gpm-agent init` — and `gpm-agent sources`, for an agent already set
up — checks every source it is given on the spot (it answers, its TLS verified against the CA file
given), tries the public sources this machine's engines need where asked, and where one cannot be
reached asks the administrator at a terminal for the proxy, the CA file and the internal mirror;
without a terminal it refuses, naming what it could not reach and the option that names a mirror.
"""

from __future__ import annotations

import dataclasses
import ipaddress
import os
import ssl
import sys
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Mapping, MutableMapping, Optional
from urllib.parse import urlsplit

if TYPE_CHECKING:  # the settings import this module, for their checks
    from .settings import Settings

#: The five settings, in the order setup asks for them.
FIELDS = ("hub_endpoint", "package_index", "releases_api", "ca_file", "https_proxy")
#: The three that name where files come from; the other two say how they are reached.
MIRRORS = ("hub_endpoint", "package_index", "releases_api")

#: The name each setting stands for in the agent's environment, which every fetch already reads.
ENVIRONMENT = {
    "hub_endpoint": "HF_ENDPOINT",
    "package_index": "GPM_PYPI_INDEX",
    "releases_api": "GPM_GITHUB_API",
    "ca_file": "SSL_CERT_FILE",
    "https_proxy": "HTTPS_PROXY",
}

#: The public sources, tried at setup where asked. Each is the default its reader uses when nothing
#: names another (`modelhub.DEFAULT_ENDPOINT`, `vllm_install.DEFAULT_INDEX`, `installs.DEFAULT_API`).
PUBLIC = {
    "hub_endpoint": "https://huggingface.co",
    "package_index": "https://pypi.org/simple",
    "releases_api": "https://api.github.com",
}
#: Ollama's registry, where an Ollama server pulls from. It has no mirror setting (S26 §4): where it
#: cannot be reached, setup says how Ollama's models reach such a machine, and asks nothing.
OLLAMA_REGISTRY = "https://registry.ollama.ai/v2/"

#: What each setting is, as setup says it.
WHAT = {
    "hub_endpoint": "the model hub",
    "package_index": "the package index",
    "releases_api": "the engines' releases",
    "ca_file": "the CA file",
    "https_proxy": "the HTTPS proxy",
}

#: Never sent through the proxy: this machine's own addresses — a mirror on it, and every engine the
#: agent talks to. Set beside a proxy where the environment names none of its own.
LOOPBACK_NAMES = "localhost,127.0.0.1,::1"

#: How long setup waits for a source to answer.
REACH_TIMEOUT_S = 10.0


def option(field: str) -> str:
    """The command-line option that names a setting: `--hub-endpoint` for `hub_endpoint`."""
    return "--" + field.replace("_", "-")


def _loopback(host: Optional[str]) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host or "").is_loopback
    except ValueError:
        return False


def shown(address: str) -> str:
    """An address as it may be printed or logged: without a user name or password, if it has one."""
    try:
        netloc = urlsplit(address).netloc
    except ValueError:
        return "(an address that cannot be read)"
    return address.replace(netloc, netloc.rpartition("@")[2], 1) if "@" in netloc else address


def _url_problem(value: str, *, proxy: bool = False) -> Optional[str]:
    try:
        parts = urlsplit(value)
        parts.port  # noqa: B018 - raises on a port that is not a number
    except ValueError:
        return "is not an address"
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return "is not an http(s) address"
    if "@" in parts.netloc:
        return ("has a user name or password in it: none is kept in the agent's settings, its environment or "
                "the commands it logs; name one that needs none")
    if parts.query or parts.fragment:
        return "must be an address alone, with no query or fragment"
    if proxy:
        if parts.path not in ("", "/"):
            return "must be the proxy's address alone (http://proxy.example:3128)"
        return None
    if parts.scheme == "http" and not _loopback(parts.hostname):
        # A source's own answers say what its files must hash to: in clear text, anyone on the way could
        # change both. A mirror on this machine is reached without a network.
        return "must be https: plain http is accepted only on this machine's loopback"
    return None


def _path_problem(value: str) -> Optional[str]:
    if "\x00" in value or not os.path.isabs(os.path.expanduser(value)):
        return "must be an absolute path (~ is expanded)"
    return None


def problem(field: str, value: object) -> Optional[str]:
    """What is wrong with `value` as `field`, or None. Its form only: setup checks that it answers."""
    if not isinstance(value, str) or not value or value != value.strip():
        return "must be text, with no space at either end"
    is_path = field == "ca_file" or (field == "package_index" and not value.startswith(("http://", "https://")))
    if not is_path and any(c.isspace() for c in value):
        return "must be an address with no spaces"
    if field == "ca_file":
        return _path_problem(value)
    if field == "package_index" and not value.startswith(("http://", "https://")):
        problem_ = _path_problem(value)
        return f"{problem_}: an http(s) index, or the directory of wheels" if problem_ else None
    return _url_problem(value, proxy=field == "https_proxy")


def ca_problem(path: str) -> Optional[str]:
    """What keeps `path` from being trusted as a set of CA certificates, or None."""
    try:
        context = ssl.create_default_context(cafile=os.path.expanduser(path))
    except ssl.SSLError as exc:  # before OSError, which it is
        return f"cannot be read as PEM certificates ({exc.reason or exc})"
    except OSError as exc:
        return f"cannot be read ({exc.strerror or type(exc).__name__})"
    except ValueError as exc:
        return f"cannot be read as PEM certificates ({exc})"
    if not context.get_ca_certs():
        return "holds no CA certificate"
    return None


# --- as the agent starts ---


def _proxy_in(environ: Mapping[str, str]) -> Optional[str]:
    # As Python's reader of it (urllib, which httpx uses): the lower-case name first.
    return environ.get("https_proxy") or environ.get("HTTPS_PROXY") or None


def apply(settings: "Settings", environ: Optional[MutableMapping[str, str]] = None) -> list[str]:
    """Put the sources the settings name into the agent's environment (`environ`, the process's own
    by default), each under its name (`ENVIRONMENT`) where the environment holds none — the
    environment wins, as `HF_TOKEN` does over `hub_token_file` (D307). Returns what is worth saying
    in the log: each setting the environment overrode. A CA file that cannot be read stops the
    start (`SettingsError`): every TLS connection the agent makes would fail, said nowhere useful."""
    from .settings import SettingsError

    environ = os.environ if environ is None else environ
    said = []
    for field, name in ENVIRONMENT.items():
        value = getattr(settings, field)
        if value is None:
            continue
        held = _proxy_in(environ) if field == "https_proxy" else environ.get(name)
        if held:
            said.append(f"{field} in the settings is not used: this agent's environment names {name}, "
                        f"{shown(held)}, which is used before it")
            continue
        if field == "ca_file":
            value = os.path.expanduser(value)
            refused = ca_problem(value)
            if refused:
                raise SettingsError(f"ca_file {value} {refused}")
        if field == "package_index" and not value.startswith(("http://", "https://")):
            value = os.path.expanduser(value)
        environ[name] = value
    if _proxy_in(environ) and not (environ.get("NO_PROXY") or environ.get("no_proxy")):
        environ["NO_PROXY"] = LOOPBACK_NAMES
    return said


def fetch_environment(environ: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    """What a program the agent starts that fetches over the network — the Ollama server, which
    pulls its models — is given beside the short list: the proxy, the names it bypasses, and the
    CA file, as the agent's environment holds them. Never anything else."""
    environ = os.environ if environ is None else environ
    names = ("HTTPS_PROXY", "https_proxy", "NO_PROXY", "no_proxy", "SSL_CERT_FILE")
    return {name: environ[name] for name in names if environ.get(name)}


def pip_arguments(index: str, environ: Mapping[str, str]) -> list[str]:
    """What pip is told beside the index it installs from (`index`, an address or a directory):
    the CA file to verify it with (`--cert`), and the proxy to reach it through (`--proxy`) where
    it is reached over the network and the environment's `NO_PROXY` does not exempt it. pip runs
    `--isolated` with the short list of names, so neither reaches it any other way. A proxy with a
    user name or password in its address is refused (`ValueError`): pip's command is written to the
    install log."""
    if not index.startswith(("http://", "https://")):
        return []  # a directory: nothing is fetched
    said: list[str] = []
    ca = environ.get("SSL_CERT_FILE")
    if ca:
        said += ["--cert", ca]
    proxy = _proxy_in(environ)
    host = urlsplit(index).hostname or ""
    if proxy and not _loopback(host) and not _bypassed(host, environ):
        if "@" in urlsplit(proxy).netloc:
            raise ValueError(
                f"the agent's environment names a proxy with a user name or password in its address "
                f"({shown(proxy)}): pip's command is written to the install log, so it is not given to pip; "
                "name a proxy that needs none"
            )
        said += ["--proxy", proxy]
    return said


def _bypassed(host: str, environ: Mapping[str, str]) -> bool:
    exempt = environ.get("no_proxy") or environ.get("NO_PROXY") or ""
    return bool(exempt) and bool(urllib.request.proxy_bypass_environment(host, {"no": exempt}))


# --- at setup ---


def needed(settings: "Settings", system: Optional[str] = None) -> tuple[str, ...]:
    """The public sources this machine's engines fetch from, of `MIRRORS`: the hub for every engine
    whose agent fetches its weights; the package index and the releases where the agent installs
    engines, for the engines installed from them."""
    from . import platform as host_platform
    from .settings import AUTO

    system = system or host_platform.system()
    found: set[str] = set()
    for name in settings.engine_names():
        engine = settings.for_engine(name)
        if name in ("vllm", "pytorch", "onnx", "whisper-cpp", "container", AUTO):
            found.add("hub_endpoint")
        if not engine.install_engines:
            continue
        if name in ("vllm", "onnx", "pytorch", AUTO) or (name == "whisper-cpp" and system != host_platform.WINDOWS):
            found.add("package_index")  # a locked set's wheels; whisper.cpp's cmake, where none is installed
        if name in ("ollama", "whisper-cpp", AUTO):
            found.add("releases_api")
    return tuple(field for field in MIRRORS if field in found)


def runs_ollama(settings: "Settings") -> bool:
    from .settings import AUTO

    return any(name in ("ollama", AUTO) for name in settings.engine_names())


def reach(address: str, *, ca_file: Optional[str] = None, proxy: Optional[str] = None,
          timeout_s: float = REACH_TIMEOUT_S) -> Optional[str]:
    """None where `address` answers — a directory of wheels: where it is one — else why not.

    Reached as an agent given only its settings reaches it: through `proxy` unless it is on this
    machine, its TLS verified against `ca_file` where one is named and the public authorities
    otherwise — never the environment of the shell setup runs in. Any HTTP answer below 500 counts:
    it shows the network and TLS hold; whether the source holds what is needed is seen at the first
    fetch, where its digests are checked."""
    import certifi
    import httpx

    if not address.startswith(("http://", "https://")):
        directory = Path(os.path.expanduser(address))
        return None if directory.is_dir() else "is not a directory on this machine"
    try:
        context = ssl.create_default_context(cafile=os.path.expanduser(ca_file) if ca_file else certifi.where())
    except (OSError, ssl.SSLError, ValueError) as exc:
        return f"the CA file cannot be read: {exc}"
    through = None if _loopback(urlsplit(address).hostname) else proxy
    try:
        with httpx.Client(verify=context, proxy=through, trust_env=False, timeout=timeout_s,
                          follow_redirects=False) as client:
            # The answer's status alone: an index's root lists every project it holds — PyPI's, tens of
            # megabytes — which nothing here reads.
            with client.stream("GET", address) as response:
                status = response.status_code
    except httpx.ProxyError as exc:
        return f"the proxy refused it ({exc or type(exc).__name__})"
    except httpx.ConnectError as exc:
        words = str(exc) or type(exc).__name__
        if "CERTIFICATE_VERIFY_FAILED" in words:
            return (f"its certificate is not trusted ({words}): name the CA file that signed it"
                    if not ca_file else f"its certificate is not signed by the CA file given ({words})")
        return f"could not be reached ({words})"
    except httpx.HTTPError as exc:
        return f"could not be reached ({exc or type(exc).__name__})"
    if status >= 500:
        return f"answered {status}"
    return None


def at_terminal() -> bool:
    """Whether setup can ask: someone at a terminal reads what it prints and types the answers."""
    try:
        return sys.stdin.isatty() and sys.stdout.isatty()
    except (AttributeError, ValueError):
        return False


Reach = Callable[..., Optional[str]]


def settle(
    settings: "Settings",
    given: Mapping[str, Optional[str]],
    *,
    check_public: bool,
    terminal: bool,
    ask: Optional[Callable[[str], str]] = None,
    say: Callable[[str], None] = print,
    reach: Optional[Reach] = None,
) -> Optional["Settings"]:
    """The settings with their sources settled, or None where setup must stop, said through `say`.

    `given` holds what the command line named (`""` unsets a setting). Every mirror named — given
    now or already in the settings — must answer, reached with the CA file and proxy named; with
    `check_public`, so must the public source of every one this machine needs and has no mirror for.
    What cannot be reached is asked for at a `terminal` — first the proxy and the CA file, should
    either reach it, then a mirror — and refused without one, naming the option."""
    ask = ask or input  # looked up now, so a stand-in for the terminal is the one asked
    reach = reach or globals()["reach"]
    values = {field: getattr(settings, field) for field in FIELDS}
    for field, value in given.items():
        if value is not None:
            values[field] = value or None
    for field in FIELDS:
        if values[field] is not None:
            wrong = problem(field, values[field])
            if wrong:
                say(f"{field} {values[field]!r} {wrong}")
                return None
    if values["ca_file"]:
        wrong = ca_problem(values["ca_file"])
        if wrong:
            say(f"ca_file {values['ca_file']} {wrong}")
            return None

    def reached(field: str, address: str) -> Optional[str]:
        return reach(address, ca_file=values["ca_file"], proxy=values["https_proxy"])

    def ask_text(prompt: str) -> str:
        try:
            return ask(prompt).strip()
        except EOFError:
            return ""

    def ask_mirror(field: str) -> Optional[str]:
        kind = ("an index's address (https://…/simple — PyPI's own, Artifactory's, Nexus's, devpi's) or the "
                "absolute path of a directory of wheels") if field == "package_index" else (
            "the address of a mirror that answers as the hub's API does (Artifactory, Nexus, or the hub's own)"
            if field == "hub_endpoint" else
            "the address of a mirror that answers as GitHub's releases API does")
        while True:
            answer = ask_text(f"  {WHAT[field]} to use instead — {kind}; empty to leave it unset: ")
            if not answer:
                say(f"  {field} left unset: what this machine fetches from {WHAT[field]} will fail until it "
                    f"is named (`gpm-agent sources {option(field)} …`)")
                return None
            wrong = problem(field, answer) or reached(field, answer)
            if wrong:
                say(f"  {answer} {wrong}")
                continue
            say(f"  {answer}: answers")
            return answer

    # Every mirror named is held to answering, whatever else is asked.
    for field in MIRRORS:
        address = values[field]
        if address is None:
            continue
        wrong = reached(field, address)
        if wrong is None:
            say(f"{WHAT[field]}, {address}: answers")
            continue
        say(f"{WHAT[field]}, {address}: {wrong}")
        if not terminal:
            say(f"Nothing was written. Name {WHAT[field]} that answers from this machine with {option(field)}.")
            return None
        values[field] = ask_mirror(field)

    if check_public:
        missing = [field for field in needed(settings) if values[field] is None]
        failed: dict[str, str] = {}
        for field in missing:
            wrong = reached(field, PUBLIC[field])
            say(f"{WHAT[field]}, {PUBLIC[field]}: {wrong or 'answers'}")
            if wrong:
                failed[field] = wrong
        if failed and not terminal:
            say("Nothing was written: " + "; ".join(f"{WHAT[f]} ({PUBLIC[f]})" for f in failed)
                + " could not be reached from this machine. Name an internal mirror for each with "
                + ", ".join(option(f) for f in failed) + " — and, where the way out is a proxy or TLS is "
                "inspected, --https-proxy and --ca-file — or leave out --check-sources.")
            return None
        if failed:
            say("\nSome public sources could not be reached. If this network reaches them through a proxy, "
                "or inspects TLS under your organisation's CA, name them now; otherwise leave both empty "
                "and name internal mirrors next.")
            asked = False
            if values["https_proxy"] is None:
                while True:
                    answer = ask_text("  the HTTPS proxy (http://proxy.example:3128); empty for none: ")
                    wrong = problem("https_proxy", answer) if answer else None
                    if wrong:
                        say(f"  {shown(answer)} {wrong}")
                        continue
                    values["https_proxy"], asked = answer or None, asked or bool(answer)
                    break
            if values["ca_file"] is None:
                while True:
                    answer = ask_text("  the CA file (PEM) your internal sources' certificates are signed by; "
                                      "empty for the public authorities: ")
                    wrong = (problem("ca_file", answer) or ca_problem(answer)) if answer else None
                    if wrong:
                        say(f"  {answer} {wrong}")
                        continue
                    values["ca_file"], asked = answer or None, asked or bool(answer)
                    break
            if asked:
                for field in list(failed):
                    wrong = reached(field, PUBLIC[field])
                    say(f"{WHAT[field]}, {PUBLIC[field]}: {wrong or 'answers'}")
                    if wrong is None:
                        del failed[field]
                # A mirror checked before the proxy or the CA file was named is reached again as it
                # will be: through that proxy, its certificate verified against that file.
                for field in MIRRORS:
                    address = values[field]
                    if address is None:
                        continue
                    wrong = reached(field, address)
                    say(f"{WHAT[field]}, {address}: {wrong or 'answers'}")
                    if wrong:
                        values[field] = ask_mirror(field)
            for field in failed:
                say(f"\n{WHAT[field].capitalize()} ({PUBLIC[field]}) cannot be reached from this machine.")
                values[field] = ask_mirror(field)
        if runs_ollama(settings):
            wrong = reached("ollama", OLLAMA_REGISTRY)
            if wrong:
                say(f"Ollama's registry, {OLLAMA_REGISTRY}: {wrong}. Ollama names no mirror: on this machine its "
                    "models are placed on the disk, in Ollama's own store, and the agent pulls nothing it finds "
                    "there (docs/on-prem.md).")
    return dataclasses.replace(settings, **values)
