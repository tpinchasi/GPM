"""The `pytorch` engine, as the host's agent runs it (D216, D215, D218).

A build is a hub repository pinned to a commit, a task from the engine's closed list
(`pytorch_tasks.json`, which this package carries) and a precision. The agent:

- **fetches** it at that commit (`modelhub`, the machine's own hub token — `HF_TOKEN`, or the
  owner's `hub_token_file` (D307) — sent to the hub's host only), reading the repository's JSON
  files first and holding them to the task's rules
  (`pytorch_builds.check_repository`) before any weights move, then only the files that check
  chooses — the task's patterns, narrowed by the build's `include`, of its variant — into a
  directory named for the repository, the commit and that choice, which it marks as its own;
  a build that says `quantized: int8` (D292) is held to its weights files' headers there too —
  the 8-bit weights it says it holds, in GPM's format, and none in a build that does not say so;
- **checks the fetched tree again** on the machine before anything loads
  (`pytorch_builds.check_tree`): every JSON file read, any `.py`, pickle or link refused, nothing
  beside the files chosen, and every weights file's header held to its `quantized` (D292);
- **runs the pool's own server** (`pytorch_server.py`) on loopback — on Linux pinned to one NVIDIA
  card, the first by PCI order of those the owner leaves visible that its set runs on (D295) — with a
  plan of the builds to
  serve — each build's directory, its classes, the memory it needs (the pool's figure from the *set
  models* body, else D207's estimate — for a build loaded in turns, the figure its catalog entry
  states for that, else the estimate of the half it holds (D290) — or the most it measured the
  build to need where that is more) and whether the pool holds it pinned — rewriting the plan as
  the set changes, which the server reads again without a restart;
- **refuses a build that could never load here**, not even on an empty machine, before its weights
  move (D220) — nor a bfloat16 build on a card below compute capability 8.0 (D295);
- **removes a weights directory no build names any more** — only one it made itself, by its
  marker, and never where the machine's owner set `allow_delete: false`.

What runs the server: the version this agent installed (`pytorch_install`, where its owner set
`install_engines`), or a Python the owner named (`engine_binary`) with PyTorch, diffusers and
transformers in it. Never a program from the pool.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, AsyncIterator, Collection, Iterable, Mapping, Optional
from urllib.parse import urlsplit

import httpx

from . import facts as machine_facts
from . import modelhub, pytorch_builds, pytorch_install
from . import platform as host_platform
from .onnx_install import made_current
from .pytorch_install import (
    SERVER,
    program_in,
    server_argv,
    server_in,
    server_source,
)
from .settings import loopback_engine_url_problem
from .vllm_install import capability, this_python
from .vllm_state import state_dir_for
from .whisper_cpp import (
    _is_our_server,
    _last_error_line,
    _own_directory,
    _refused,
    _refusing,
    _server_environment,
)

log = logging.getLogger("gpm_agent")

DEFAULT_MODELS_PATH = "~/gpm-pytorch-models"
DEFAULT_ENGINE_URL = "http://127.0.0.1:8192"
PROGRAM = "the PyTorch server"
RECORD_FILE = "pytorch-server.json"
PLAN_FILE = "pytorch-plan.json"
LOG_FILE = "pytorch-server.log"
#: The most each build was measured to need — its load and warm-up, or any request's peak — by its
#: directory and precision: the agent's own figure, which counts where it is more than the pool's
#: (D215 (2), D219 (4), D220).
MEASURED_FILE = "pytorch-measured.json"
#: Written first into every weights directory this agent makes: only such a directory is ever
#: removed as one no build names any more.
OWN_MARKER = ".gpm-pytorch"
START_TIMEOUT_S = 180.0
#: How long a hold waits for the server to load a build: a large pipeline reads tens of GB.
LOAD_TIMEOUT_S = 900.0
POLL_S = 0.25
ANSWER_TIMEOUT_S = 3.0
STOP_GRACE_S = 10.0
IDENTITY_TRUSTED_S = 2.0
#: The JSON files read before the weights are chosen: at most this many.
MOST_JSON_FILES = 256

#: A weights directory's name: `<owner>__<name>.<commit>.<12 hex of the files chosen>`.
DIRECTORY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*__[A-Za-z0-9][A-Za-z0-9._-]*\.[0-9a-f]{40}\.[0-9a-f]{12}$")
#: How many patterns a build's `include` may name, and how long each may be.
MOST_PATTERNS = 64
LONGEST_PATTERN = 200
#: The largest figure the pool may send for a build's memory: a petabyte is no machine's.
MOST_MEMORY = 2**50
PRECISIONS = ("float16", "bfloat16", "float32")

#: D207's estimate of what a build needs loaded, where nothing has measured it: its weights, a
#: tenth over for loading them, and 3 GiB of working space — the pool's own rule
#: (`sizing.memory_estimate_bytes`), held equal by a test, so an agent never refuses a build the
#: pool sized a machine for (D215 (2)).
WEIGHT_OVERHEAD = 1.10
WORKING_SPACE = 3 * 2**30
#: The owner's reserve where `reserve_memory_gb` is unset, on memory shared with the system: a
#: fifth of the machine's, and at least 4 GB (D215 (1)).
RESERVE_SHARE = 0.2
LEAST_RESERVE = 4 * 10**9
#: The share of the machine's memory taken as the budget until Metal's figure is read: the
#: server's own (`pytorch_server.UNREAD_BUDGET_SHARE`), held equal by a test.
UNREAD_BUDGET_SHARE = 0.75
#: The owner's reserve where `reserve_memory_gb` is unset, on a card with memory of its own: 1 GB a
#: card (D215 (1)) — the server runs on one (D295).
CARD_RESERVE = 10**9
#: The least compute capability with bfloat16 of its own (Ampere): a bfloat16 build is refused on a
#: card below it, before its weights move (D295) — the server's own
#: (`pytorch_server.BFLOAT16_CAPABILITY`), held equal by a test.
BFLOAT16_CAPABILITY = (8, 0)
#: How long `nvidia-smi` not answering is taken as no card before it is asked again.
NO_CARDS_KEPT_S = 60.0


def _server_digest(server: Optional[str]) -> Optional[str]:
    """The digest of the server file this agent would start now (D221): for a version's copy — named
    as the server is — the server this agent carries, which the copy is made before it starts;
    otherwise the file as it is. None where nothing is known: a running server is then kept."""
    if server is None:
        return None
    path = Path(server)
    try:
        return hashlib.sha256(server_source() if path.name == SERVER else path.read_bytes()).hexdigest()
    except OSError:
        return None


def memory_estimate_bytes(weights_bytes: int) -> int:
    return int(weights_bytes * WEIGHT_OVERHEAD) + WORKING_SPACE


def default_reserve(total_bytes: Optional[int]) -> int:
    return max(int((total_bytes or 0) * RESERVE_SHARE), LEAST_RESERVE)


_SPEC_KEYS = {"engine", "task", "dtype", "variant", "quantized", "weights", "needs", "memory_bytes",
              "memory_in_turns_bytes", "decode_in_tiles"}
_WEIGHT_KEYS = {"hub", "revision", "include", "role"}


def _local_header(path: Path) -> Optional[bytes]:
    """One safetensors file's header on this machine; None where the file or its header cannot be read."""
    try:
        with path.open("rb") as handle:
            length = pytorch_builds.header_length(handle.read(8))
            if length is None:
                return None
            header = handle.read(length)
    except OSError:
        return None
    return header if len(header) == length else None


def _local_loaded(path: Path, dtype: str) -> Optional[int]:
    """What one safetensors file on this machine takes loaded in `dtype`, from its header (D238);
    None where the file or its header cannot be read."""
    header = _local_header(path)
    return pytorch_builds.loaded_bytes(header, dtype) if header is not None else None


def _answering(task: dict[str, Any], modular: dict[str, Any], files: Iterable[str] = ()) -> Optional[dict[str, Any]]:
    """Which of a modular build's kept components answers in words, the component it is given its
    messages by, and the shape of what it is asked (D243) — None where it keeps no such pair. Where
    the component is a reader whose processor also reads a clip, and the processor's folder among
    the build's `files` holds its video processor's settings, its conversation takes one clip, held
    to the task's bounds (D334)."""
    spec = task.get("answers") or {}
    video = spec.get("video") or {}
    components = modular.get("components") or {}
    for key, (_, class_name, _) in sorted(components.items()):
        processors = (spec.get("readers") or {}).get(class_name)
        if not processors:
            continue
        for other, (_, other_class, folder) in sorted(components.items()):
            if other_class in processors:
                inputs = spec["inputs"]
                settings = f"{folder}/{video.get('processor_file')}" if folder else video.get("processor_file")
                if class_name in (video.get("readers") or ()) and settings in set(files):
                    inputs = {**inputs, "messages": {**inputs["messages"], "video": video["clip"]}}
                return {"model": key, "processor": other, "inputs": inputs}
    return None


def build_packages(checked: pytorch_builds.Checked) -> frozenset[str]:
    """The packages a build's code comes from beyond the libraries every set holds, by its task's own
    list (`pytorch_tasks.json`) — its network's (D363), its model package's and the package of each
    of that package's parts its files hold (D265, D266) — normalised as a set's pins are. Empty for a
    build of the libraries alone (a diffusers or transformers pipeline)."""
    task = pytorch_builds.tasks().get(checked.task) or {}
    found: set[str] = set()
    network = (task.get("networks") or {}).get(checked.class_name)
    if isinstance(network, dict) and isinstance(network.get("package"), str):
        found.add(network["package"])
    for package in (task.get("packages") or {}).values():
        if not isinstance(package, dict) or package.get("model") != checked.class_name:
            continue
        if isinstance(package.get("package"), str):
            found.add(package["package"])
        present = set(pytorch_builds.parts_present(checked.task, checked.files))
        found |= {part["package"] for name, part in (task.get("parts") or {}).items()
                  if name in present and isinstance(part, dict) and isinstance(part.get("package"), str)}
    return frozenset(pytorch_install.normalised(name) for name in found)


def _listed(names: Iterable[str]) -> str:
    said = sorted(names)
    return said[0] if len(said) == 1 else ", ".join(said[:-1]) + " and " + said[-1]


def _own_classes(checked: pytorch_builds.Checked) -> dict[str, list[str]]:
    """What the server may load for one build: its pipeline and the (library, class) pairs its
    model_index.json names, each found on its libraries' lists by the check (D236) — not every
    class the libraries ship."""
    found: dict[str, list[str]] = {"pipelines": [checked.class_name]}
    for library, name in checked.components:
        found.setdefault(library, []).append(name)
    return found


def _requires_a_picture(task: dict[str, Any], checked: pytorch_builds.Checked) -> bool:
    """Whether a build's own pipeline starts every clip from a picture (D262)."""
    return checked.class_name in ((task.get("start_picture") or {}).get("pipelines") or ())


def _takes_a_picture(task: dict[str, Any], checked: pytorch_builds.Checked) -> bool:
    """Whether a build takes a picture to start a clip from: its own pipeline does, always (D262)
    or where its files are of a model that takes one (D297), or one built from it does (D282)."""
    return _requires_a_picture(task, checked) or checked.optional_picture or checked.picture_pipeline is not None


def _draws_unguided(task: dict[str, Any], checked: pytorch_builds.Checked) -> bool:
    """Whether a build is distilled to draw without guidance: its model_index.json names a scheduler
    on its task's `unguided` list (D297)."""
    schedulers = (task.get("unguided") or {}).get("schedulers") or ()
    # A modular pipeline's kept components too (D338): its scheduler is among them.
    return any(library == "diffusers" and name in schedulers for library, name in checked.components)


def _always_in_turns(task: dict[str, Any]) -> bool:
    """Whether a task's builds are loaded in turns wherever their halves fit (a clip's, D262)."""
    return bool((task.get("in_turns") or {}).get("always"))


def _inputs_served(said: Optional[dict[str, Any]]) -> dict[str, list[str]]:
    """What each build takes besides text, as the running server says per build (`inputs`, from
    gpm-agent 0.47.0, for a clip's build: D282) — a build it says nothing of is left out."""
    found: dict[str, list[str]] = {}
    for row in (said or {}).get("data") or []:
        inputs = row.get("inputs")
        if isinstance(inputs, list) and all(isinstance(i, str) for i in inputs):
            found[row["id"]] = list(inputs)
    return found


def _unguided_served(said: Optional[dict[str, Any]]) -> set[str]:
    """The builds the running server says draw without guidance (`unguided: true` beside its
    `inputs`, D297, D326) — from the plan it applied, as `inputs` are."""
    return {row["id"] for row in (said or {}).get("data") or []
            if row.get("unguided") is True and isinstance(row.get("inputs"), list)}


def _tiles_served(said: Optional[dict[str, Any]]) -> dict[str, bool]:
    """Whether each loaded clip's build decodes in tiles, as the running server says beside its
    `inputs` (D377) — a build it says nothing of is left out."""
    return {row["id"]: row["decode_in_tiles"] for row in (said or {}).get("data") or []
            if isinstance(row.get("decode_in_tiles"), bool) and isinstance(row.get("inputs"), list)}


def checked_spec(tag: str, said: Any) -> dict[str, Any]:
    """One build's declarations, checked as data — a task and precision from closed lists, a
    repository id, a commit, patterns that only narrow the task's files, a number — never a path,
    a URL or a command (D216 (2), D215 (2))."""
    if not isinstance(said, dict) or not set(said) <= _SPEC_KEYS or said.get("engine") != "pytorch":
        raise ValueError(f"{tag}: not a pytorch build's declarations")
    tasks = pytorch_builds.tasks()
    task = said.get("task")
    if task not in tasks:
        raise ValueError(f"{tag}: the task is not one this agent's release runs ({', '.join(sorted(tasks))})")
    if said.get("dtype") not in PRECISIONS:
        raise ValueError(f"{tag}: dtype is float16, bfloat16 or float32")
    variant = said.get("variant")
    if variant is not None and variant not in pytorch_builds.VARIANTS:
        raise ValueError(f"{tag}: the variant is not one the engine takes")
    if pytorch_builds.tolerates_code(task) and (said.get("dtype") != "float32" or variant is not None):
        # A network from a package its set pins (D360, D363) is made in float32, of its one weights file.
        raise ValueError(f"{tag}: a {task} build loads in float32 and takes no variant")
    # GPM's own 8-bit linear layers (D292): a diffusers pipeline's build, in half precision, of no variant.
    quantized = said.get("quantized")
    if quantized is not None:
        if quantized not in pytorch_builds.QUANTIZED:
            raise ValueError(f"{tag}: quantized is int8, or unset")
        if tasks[task].get("library") != "diffusers":
            raise ValueError(f"{tag}: quantized is for a diffusers pipeline's build, and {task}'s are not")
        if said.get("dtype") not in pytorch_builds.QUANTIZED_PRECISIONS:
            raise ValueError(f"{tag}: a quantized build loads in bfloat16 or float16")
        if variant is not None:
            raise ValueError(f"{tag}: a quantized build takes no variant")
    weights = said.get("weights")
    if not isinstance(weights, list) or not weights:
        raise ValueError(f"{tag}: weights are a list of pinned hub repositories")
    if len(weights) > 1:
        raise ValueError(f"{tag}: a build of several repositories is not served by this release of the agent")
    repository = weights[0]
    if not isinstance(repository, dict) or not set(repository) <= _WEIGHT_KEYS:
        raise ValueError(f"{tag}: each of the weights is a hub repository, its commit, its files and its role")
    hub, revision = repository.get("hub"), repository.get("revision")
    if not isinstance(hub, str) or not modelhub.REPO_ID.match(hub):
        raise ValueError(f"{tag}: weights.hub is a repository id, owner/name")
    if not isinstance(revision, str) or not modelhub.REVISION.match(revision):
        raise ValueError(f"{tag}: weights.revision is the repository's commit, all 40 hex digits")
    if (repository.get("role") or "main") not in tasks[task]["roles"]:
        raise ValueError(f"{tag}: the role is not one {task} takes")
    tiles = said.get("decode_in_tiles")
    if tiles is not None and (not isinstance(tiles, bool) or task != "text-to-video"):
        # How a clip's decoder decodes (D338, D377): true (in tiles, or the build fails),
        # false (whole) or unset (in tiles where its decoder can), of a clip's build only.
        raise ValueError(f"{tag}: decode_in_tiles is true, false or unset, and only a text-to-video build's")
    include = repository.get("include")
    if include is not None and (
        not isinstance(include, list) or not 1 <= len(include) <= MOST_PATTERNS
        or not all(isinstance(p, str) and 0 < len(p) <= LONGEST_PATTERN and p.isprintable() for p in include)
    ):
        raise ValueError(f"{tag}: weights.include is 1 to {MOST_PATTERNS} patterns, each one line of text")
    if include is not None and any(pytorch_builds.widens(p) for p in include):
        raise ValueError(f"{tag}: an include pattern names files a pytorch build never fetches")
    memory = said.get("memory_bytes")
    if memory is not None and (isinstance(memory, bool) or not isinstance(memory, int) or not 0 < memory <= MOST_MEMORY):
        raise ValueError(f"{tag}: memory_bytes is a whole number of bytes")
    # What the build needs where it is loaded in turns, as its catalog entry states it (D290): only
    # for a task whose builds may be, and a number like the pool's own figure.
    in_turns = said.get("memory_in_turns_bytes")
    if in_turns is not None and (isinstance(in_turns, bool) or not isinstance(in_turns, int)
                                 or not 0 < in_turns <= MOST_MEMORY):
        raise ValueError(f"{tag}: memory_in_turns_bytes is a whole number of bytes")
    if in_turns is not None and not tasks[task].get("in_turns"):
        raise ValueError(f"{tag}: memory_in_turns_bytes is for a build loaded in turns, and {task}'s builds never are")
    needs = said.get("needs")
    if needs is not None and (not isinstance(needs, dict) or not set(needs) <= {"card", "memory_gb"}):
        raise ValueError(f"{tag}: needs are `card` and `memory_gb`")
    return {"task": task, "dtype": said["dtype"], "variant": variant, "quantized": quantized, "hub": hub,
            "revision": revision, "include": list(include) if include is not None else None, "memory_bytes": memory,
            "memory_in_turns_bytes": in_turns, "decode_in_tiles": tiles}


def measurement_key(directory: str, dtype: str) -> str:
    """What a measurement is kept by: one build's files in one precision."""
    return f"{directory}:{dtype}"


def turns_key(directory: str, dtype: str) -> str:
    """Where what a build needed loaded in turns (D235) is kept: apart from what it needed whole."""
    return measurement_key(directory, dtype) + ":turns"


def directory_name(spec: dict[str, Any]) -> str:
    """Where a build's files land, under the models path: named for its repository, its commit and
    the files chosen of it (the task, the variant, the include), so a new pin never finds the old
    files and counts them complete, and builds that choose the same files share them."""
    chosen = json.dumps({"task": spec["task"], "variant": spec["variant"],
                         "include": sorted(spec["include"]) if spec["include"] is not None else None}, sort_keys=True)
    return f"{spec['hub'].replace('/', '__')}.{spec['revision']}.{hashlib.sha256(chosen.encode()).hexdigest()[:12]}"


class PytorchFacts:
    name = "pytorch"
    #: Builds come from the hub, and the server cannot run until one is here.
    fetches_without_engine = True
    loads_by_restart = False
    splits_across_cards = False
    #: Its server loads a build on its first request where the host is `on_demand` (D39), within
    #: its own fit check: kept running with the set on disk under either residency.
    loads_on_request = True
    #: It removes each weights directory it made that no build names any more itself (`_prune`,
    #: D216 (2)), by the marker it writes into each — its own record of what it fetched (D289).
    removes_its_own = True

    def __init__(self, settings: Any = None, *, hub_transport: Optional[httpx.AsyncBaseTransport] = None,
                 probes: Optional[machine_facts.Probes] = None, environ: Optional[Mapping[str, str]] = None) -> None:
        self.settings = settings
        self.hub_transport = hub_transport
        self.probes = probes or machine_facts.Probes()
        #: The agent's own environment, where the owner may limit the cards (`CUDA_VISIBLE_DEVICES`).
        self.environ = os.environ if environ is None else environ
        #: The pool's declarations for each build it named, as last checked (`PUT /models`).
        self.specs: dict[str, dict[str, Any]] = {}
        self.residency = "pinned"
        #: The builds the pool holds otherwise than `residency` says, by tag (D272).
        self.residency_of: dict[str, str] = {}
        #: The host out of service (D306): no build planned, nothing removed (`set_out_of_service`).
        self.out_of_service = False
        #: Whether the pool has said its set since this agent started: nothing is removed before.
        self._told = False
        self._wanted: set[str] = set()
        self._released: set[str] = set()
        #: Each hold of a build is a new plan, so the server tries a build that failed again.
        self._attempt = 0
        self._written: Optional[bytes] = None
        #: The tree check's outcome per directory and completion marker, and why a build was refused.
        self._checked: dict[tuple[str, ...], Any] = {}
        #: What each weights file of a build takes loaded in its precision (D238), by its weights
        #: directory and precision — builds of one directory may load in different ones — then
        #: path: what it takes (None: its header was not read) and whether that was read from the
        #: file on this machine, which is preferred to the hub's once it is here.
        self._loaded: dict[tuple[str, str], dict[str, tuple[Optional[int], bool]]] = {}
        #: How many 8-bit weights each weights file holds (D292), from its header on the hub, by its
        #: weights directory then path — None where the hub did not give the header.
        self._layouts: dict[str, dict[str, Optional[int]]] = {}
        self._refusals: dict[str, str] = {}
        #: The builds whole on disk whose package the set running does not pin (D367),
        #: as the last look at the disk found them: by tag, whether the engine is moving to a set
        #: that pins it (it waits), the words, and that version. `_waiting` is the last plan's: what
        #: it left out, by tag, with the words.
        self._held_back: dict[str, tuple[bool, str, Optional[str]]] = {}
        self._waiting: dict[str, str] = {}
        #: The builds the last plan loads in turns (D235): their peaks are kept and reported apart.
        self._in_turns: set[str] = set()
        self._fetching: set[str] = set()
        self._process: Optional[host_platform.Process] = None
        self._record: Optional[dict[str, Any]] = None
        self._record_read = False
        #: The last record of a server that stopped reading as this agent's while it may still run (`_disown`).
        self._disowned: Optional[dict[str, Any]] = None
        #: The server file this agent would start differs from the running server's, and a request
        #: was in the server when that was seen: it is started again once no request is (D281).
        self._new_server_waits = False
        self._confirmed: Optional[tuple[int, float]] = None
        self._lock = asyncio.Lock()
        self.installer: Any = None
        #: The working set Metal recommends, as the server last said it; until it has, the budget is
        #: three quarters of the machine's memory, as the server's own is (D215 (1)).
        self._metal_budget: Optional[int] = None
        #: The card's memory as the server last said it (D295); until it has, `nvidia-smi`'s.
        self._card_budget: Optional[int] = None
        self._total_bytes: Optional[int] = None
        #: The NVIDIA cards `nvidia-smi` lists, read once it answers — and when it did not, when it
        #: was asked: it is asked again after `NO_CARDS_KEPT_S`.
        self._nvidia: Optional[list[dict[str, Any]]] = None
        self._nvidia_asked = -NO_CARDS_KEPT_S
        #: The floors a card is held to, and the version run they were read for (`_floors`).
        self._floors_of: Optional[tuple[Optional[str], tuple[tuple[int, int], Optional[str]]]] = None
        #: The AMD cards this agent was given (D302), read once some are (`_amd`); and which set the
        #: version run was made from, and the version it was read for (`_accelerator`).
        self._amd_cards: Optional[list[dict[str, Any]]] = None
        self._accelerator_of: Optional[tuple[Optional[str], Optional[str]]] = None

    def use_installer(self, installer: Any) -> None:
        self.installer = installer

    def set_specs(self, specs: dict[str, dict[str, Any]]) -> None:
        self.specs = dict(specs)
        self._released &= set(specs)
        self._told = True

    def set_residency(self, residency: str, residency_of: Optional[dict[str, str]] = None) -> None:
        """The set's residency, and each build held otherwise (D272)."""
        self.residency = residency
        self.residency_of = dict(residency_of or {})

    def set_out_of_service(self, out_of_service: bool) -> None:
        """Whether the pool took this host out of service (D306): the plan then names no build — not
        even one held on demand, which it otherwise always names — so the server is stopped and its
        keeper starts none; and no weights directory is removed meanwhile."""
        self.out_of_service = out_of_service

    def _pinned(self, tag: str) -> bool:
        return self.residency_of.get(tag, self.residency) == "pinned"

    @staticmethod
    def checked_spec(tag: str, said: Any) -> dict[str, Any]:
        return checked_spec(tag, said)

    # --- where things are ---

    @property
    def _models_dir(self) -> Path:
        return Path(getattr(self.settings, "models_path", None) or DEFAULT_MODELS_PATH).expanduser()

    @property
    def _state_dir(self) -> Path:
        return state_dir_for(self._models_dir)

    def _directory(self, tag: str) -> Optional[Path]:
        spec = self.specs.get(tag)
        return self._models_dir / directory_name(spec) if spec else None

    def made_here(self, tag: str) -> bool:
        """Whether this agent made the build's weights directory — its marker is in it (D289)."""
        directory = self._directory(tag)
        return directory is not None and (directory / OWN_MARKER).is_file()

    def _prepare_state(self) -> Path:
        state = self._state_dir
        with _refusing(f"could not prepare this agent's state directory {state}", state):
            host_platform.private_dir(state, parents=True, exist_ok=True)
            _own_directory(state, follow=True)
        return state

    def _port(self) -> int:
        url = getattr(self.settings, "engine_url", "") or DEFAULT_ENGINE_URL
        problem = loopback_engine_url_problem(url)
        if problem:
            raise _refused(f"engine_url {url!r} {problem}; {PROGRAM} is started on 127.0.0.1")
        return int(urlsplit(url).port or 0)

    def _program(self) -> tuple[Optional[str], Optional[str], Optional[str]]:
        """The interpreter, the server file it runs, and the version: the installer's, or the owner's Python."""
        if self.installer is not None:
            running = self.installer.record.running
            if running is None:
                return None, None, None
            version_dir = self.installer.program(running).parent.parent.parent
            python = program_in(version_dir)
            return (str(python) if python.is_file() else None), str(server_in(version_dir)), running
        named = getattr(self.settings, "engine_binary", None)
        if named:
            path = Path(named).expanduser()
            if path.is_file() and os.access(path, os.X_OK):
                return str(path), str(Path(__file__).with_name("pytorch_server.py")), None
        return None, None, None

    def _set_lacks(self, checked: pytorch_builds.Checked) -> Optional[tuple[bool, str, Optional[str]]]:
        """A build whose code comes from a package the set this engine runs does not pin
        (D367): None where the set pins every package it needs — or where no set says,
        an owner's own Python (`engine_binary`), whose server refuses the build at its load by name as
        before. Otherwise whether it **waits** — the version the pool asks for (`latest`'s newest set
        here, or the version named) is newer, pins them all, and is on its way: being installed, or
        installed and waiting for the pool's switch — and the words, and that version; or, not
        waiting, why it is refused: the pool holds the engine at a set without it, no set carried
        pins it, or that version failed here (its install, or its start), each in its own words."""
        installer = self.installer
        if installer is None or installer.record.running is None:
            return None
        packages_of = getattr(installer.source, "packages_of", None)
        needed = build_packages(checked)
        if packages_of is None or not needed:
            return None
        from .installs import LATEST, older  # the installer imports what imports this module

        running, accelerator = installer.record.running, self._accelerator()
        held = packages_of(running, accelerator)
        if held is None:
            return None
        missing = needed - held
        if not missing:
            return None
        lacks = f"it needs {_listed(missing)}, which PyTorch {running}, the set this engine runs, does not pin"
        wanted = installer.record.wanted
        newest = getattr(installer.source, "latest_here", None)
        target = (newest() if newest is not None else None) if wanted == LATEST else wanted
        if wanted is None:
            return False, lacks + ", and the pool has not yet said which version this engine runs", None
        if target is None or not older(running, target):
            return False, lacks + (f", and the pool holds this engine at PyTorch {wanted}" if wanted != LATEST
                                   else ", and this agent carries no newer set for this machine"), None
        pinned_there = packages_of(target, accelerator)
        if pinned_there is None or missing - pinned_there:
            return False, f"{lacks}, nor does PyTorch {target}, the version the pool asks for", None
        moving, how = installer.toward(target)
        if not moving:
            return False, f"{lacks}; PyTorch {target} pins it, and {how}", None
        return True, (f"{lacks}: the engine is moving to PyTorch {target}, which pins it — {how}; "
                      "ask again shortly"), target

    def _no_program(self) -> str:
        if self.installer is not None:
            return ("PyTorch is not installed here yet: this agent installs it when the pool names a version, "
                    "and its facts say how that stands (engine.install)")
        named = getattr(self.settings, "engine_binary", None)
        if named:
            return f"engine_binary names {named}, which is not a program here: a Python with torch, diffusers and transformers"
        return ("nothing here runs pytorch builds: set install_engines in this agent's settings to let it install "
                "PyTorch, or engine_binary to a Python with torch, diffusers and transformers")

    # --- memory (D215) ---

    def _total(self) -> Optional[int]:
        """The machine's memory, read once: it does not change while the agent runs."""
        if self._total_bytes is None:
            self._total_bytes = machine_facts.memory(self.probes).get("total_bytes")
        return self._total_bytes

    def _cards(self) -> list[dict[str, Any]]:
        """The NVIDIA cards `nvidia-smi` lists here, in its order — none on a Mac, which is never
        asked. Read once it answers: a machine does not change its cards while the agent runs."""
        if self._nvidia is not None:
            return self._nvidia
        if self.probes.system() == "Darwin" or time.monotonic() - self._nvidia_asked < NO_CARDS_KEPT_S:
            return []
        self._nvidia_asked = time.monotonic()
        found = machine_facts.nvidia_cards(self.probes)
        if found is not None:
            self._nvidia = found
        return found or []

    def _floors(self) -> tuple[tuple[int, int], Optional[str]]:
        """What the card the server runs on must have — the least compute capability and driver — by
        the set of the version it runs: the installed version's, else the newest the agent carries for
        this machine's processor; CUDA 13's floor where it carries none (D294). The sets are read once
        for each version run: they ship with the agent and do not change while it runs."""
        running = self.installer.record.running if self.installer is not None else None
        if self._floors_of is None or self._floors_of[0] != running:
            sets = pytorch_install.sets_for(this_python(), "linux", self.probes.machine(), accelerator="cuda")
            locked = next((s for s in sets if s.version == running), sets[0] if sets else None)
            self._floors_of = (running, ((locked.floor() if locked else None) or pytorch_install.MIN_CAPABILITY,
                                         locked.driver_floor if locked else None))
        return self._floors_of[1]

    def _amd(self) -> list[dict[str, Any]]:
        """The AMD cards this agent was given here, in PCI order, as its facts list them (D302) — none
        off Linux. Read once some are: a machine does not change its cards while the agent runs."""
        if self._amd_cards is not None:
            return self._amd_cards
        if self.probes.system() != "Linux":
            return []
        found = machine_facts.amd_cards(self.probes)
        if found:
            self._amd_cards = found
        return found

    def _accelerator(self) -> Optional[str]:
        """Which set the installed version run was made from (`pytorch_install.ACCELERATOR_FILE`) — a
        version installed before it was written being a Mac's MPS or Linux's CUDA — or None where no
        installed version runs. Read once for each version run."""
        running = self.installer.record.running if self.installer is not None else None
        if self._accelerator_of is None or self._accelerator_of[0] != running:
            said = None
            if running is not None:
                said = pytorch_install.accelerator_in(self.installer.program(running).parent.parent.parent)
                said = said or ("mps" if self.probes.system() == "Darwin" else "cuda")
            self._accelerator_of = (running, said)
        return self._accelerator_of[1]

    def _on_amd(self) -> bool:
        """Whether the server runs on an AMD card (D335): the version run is a ROCm set's — or,
        where no installed version says (none installed yet, or the owner's own Python), this machine
        has AMD cards and no NVIDIA card, as the installer takes the CUDA set first."""
        said = self._accelerator()
        if said is not None:
            return said == "rocm"
        return not self._cards() and bool(self._amd())

    def _targets(self) -> tuple[str, ...]:
        """The LLVM targets the server's PyTorch has AMD's libraries for: its ROCm set's — the version
        run's, else the newest this agent carries — or, for the owner's own Python, which no set
        says, every target the cards here say."""
        if self.installer is not None:
            running = self.installer.record.running
            sets = pytorch_install.sets_for(this_python(), "linux", self.probes.machine(), accelerator="rocm")
            locked = next((s for s in sets if s.version == running), sets[0] if sets else None)
            if locked is not None:
                return locked.targets()
        return tuple(sorted({str(card["target"]) for card in self._amd() if isinstance(card.get("target"), str)}))

    def _choice(self) -> pytorch_install.CardChoice:
        """The card the server runs on — the first by PCI order, of those the owner leaves visible,
        that its set runs on — and why each other card is not used (D295); on AMD's cards, those its
        set runs on, never pinned (D335)."""
        if self._on_amd():
            return pytorch_install.choose_amd_card(self._amd(), self._targets())
        floor, driver = self._floors()
        return pytorch_install.choose_card(self._cards(), self.environ, floor=floor, driver_floor=driver)

    def _card(self) -> Optional[tuple[int, dict[str, Any]]]:
        """The card the server is pinned to, by its number, and as `nvidia-smi` lists it (D295) — None
        where it is pinned to none: no NVIDIA card here (a Mac, which reads no set for it), none that
        will do, the owner names cards otherwise, or the server runs on an AMD card."""
        if not self._cards() or self._on_amd():
            return None
        choice = self._choice()
        return (choice.card, choice.listed or {}) if choice.pinned and choice.card is not None else None

    def _reserve(self) -> int:
        said = getattr(self.settings, "reserve_memory_gb", None)
        if said is not None:
            return int(float(said) * 1e9)
        if self._cards() or self._on_amd():
            return CARD_RESERVE  # a card's own memory: 1 GB a card, and the server runs on one (D215 (1))
        return default_reserve(self._total())

    def _budget(self) -> tuple[Optional[int], str]:
        """What the GPU may use: on a machine with NVIDIA cards, the memory of the card the server
        runs on — as the server said it, else as `nvidia-smi` lists it, before the server runs
        (D295); on AMD's, the card's as the server said it, else the least of the cards it may run on
        (D335); else Metal's working set where the server has said it, else three quarters of
        the machine's memory, as the server's own fit check counts it until it reads one."""
        if self._on_amd():
            size = self._card_budget or self._choice().least_memory
            return (int(size), "card") if size else (None, "unknown")
        if self._cards():
            card = self._card()
            size = self._card_budget or (card[1].get("memory_bytes") if card is not None else None)
            return (int(size), "card") if size else (None, "unknown")
        if self._metal_budget:
            return self._metal_budget, "metal"
        total = self._total()
        return (int(total * UNREAD_BUDGET_SHARE), "three quarters of memory") if total else (None, "unknown")

    def _card_refusal(self, spec: dict[str, Any]) -> Optional[str]:
        """Why a build cannot run on the card its server runs on, in fixed words (D295): a bfloat16
        build on a card below compute capability 8.0, which has no bfloat16 of its own. None where it
        can, or where the card's capability is not known here — the server checks it then — and on
        AMD's cards, every one of which ROCm runs bfloat16 on (D335)."""
        if spec.get("dtype") != "bfloat16" or not self._cards() or self._on_amd():
            return None
        card = self._card()
        found = capability(card[1].get("compute_capability")) if card is not None else None
        if found is None or found >= BFLOAT16_CAPABILITY:
            return None
        return (f"bfloat16 is not run on this machine's card (compute capability {found[0]}.{found[1]}): a card "
                f"below {BFLOAT16_CAPABILITY[0]}.{BFLOAT16_CAPABILITY[1]} has no bfloat16 of its own — catalogue the "
                "build in float16 or float32 for it")

    def _never_fits(self, need: int, also: str = "") -> Optional[str]:
        """Why a build needing `need` bytes can never load here, not even with nothing else loaded —
        its figure over the budget less the owner's reserve — or None (D220). A build that fits an
        empty machine but not now is no such build: it is fetched, and its load waits for room.
        `also` is said after the numbers."""
        budget, source = self._budget()
        if budget is None:
            return None
        reserve = self._reserve()
        if need <= budget - reserve:
            return None
        said = {"metal": "the working set Metal recommends", "card": "the card's memory"}.get(source, source)
        return (f"does_not_fit: needs {need / 1e9:.1f} GB, more than this machine can ever give it: its budget less "
                f"its reserve is {max(budget - reserve, 0) / 1e9:.1f} GB ({said}, {budget / 1e9:.1f} GB, less the "
                f"{reserve / 1e9:.1f} GB reserve){also}; none of its weights were downloaded")

    def _measured(self) -> dict[str, int]:
        try:
            found = json.loads((self._state_dir / MEASURED_FILE).read_text())
        except (OSError, ValueError):
            return {}
        if not isinstance(found, dict):
            return {}
        return {k: v for k, v in found.items() if isinstance(k, str) and isinstance(v, int) and v > 0}

    def _remember_measurements(self, held: dict[str, int]) -> None:
        """The most each build was seen to need — its load and warm-up, or any request's peak (D220) —
        by directory and precision: only ever raised."""
        known = self._measured()
        changed = {d: n for d, n in held.items() if n > known.get(d, 0)}
        if not changed:
            return
        try:
            state = self._prepare_state()
            draft = state / (MEASURED_FILE + ".new")
            draft.write_text(json.dumps({**known, **changed}, indent=1, sort_keys=True))
            draft.replace(state / MEASURED_FILE)
        except Exception:  # noqa: BLE001 — a measurement not kept is measured again
            log.warning("what the pytorch builds hold could not be recorded in %s", self._state_dir)

    def _weighed(self, spec: dict[str, Any], directory: Path,
                 checked: pytorch_builds.Checked) -> tuple[int, Optional[int]]:
        """A build's whole figure, and what it would need in turns where it is weighed for turns
        (D235, D262) — None where it is not: no text encoders, a picture's build that fits whole, or
        one whose text half is the larger. Decided from its files, the budget and the figure its
        catalog entry states for it in turns (D290) alone, never from a figure measured."""
        size, encoders = self._loaded_sizes(spec, directory, checked)
        whole = self._need(spec, directory, size)
        # A task whose list says `always` (a clip's, D262) is taken in turns wherever its halves
        # fit, whole or not: its text encoder is used once for a run of hours, and its memory is
        # the frames'.
        always = _always_in_turns(pytorch_builds.tasks().get(spec["task"], {}))
        if not checked.encoder_bytes or (not always and self._never_fits(memory_estimate_bytes(size)) is None):
            return whole, None
        held, text = memory_estimate_bytes(size - encoders), memory_estimate_bytes(encoders)
        # The image half is the one held and measured by picture size (D233): a pipeline whose text
        # half is the larger, by the two halves' own estimates, is not taken in turns — unless its
        # task says `always`.
        if not always and held < text:
            return whole, None
        # The half it holds: what its catalog entry states it needs in turns — that half held and a
        # request's working memory beside it — in place of D207's estimate and its margin (D290),
        # never below that half's own weights as they load (D238). Its text turn is inside its
        # figure: never below the text half's estimate.
        stated = spec.get("memory_in_turns_bytes")
        return whole, max(max(stated, size - encoders) if stated else held, text)

    def _planned(self, spec: dict[str, Any], directory: Path, checked: pytorch_builds.Checked) -> tuple[int, bool]:
        """What a build needs, and whether it is loaded in turns (D235): where the estimate from all
        its files could never fit this machine, but its image model's and its text encoders' each
        could, it is held without its encoders and needs the larger of the two — decided from its
        files, the budget and the figure its catalog entry states for it in turns (D290) alone,
        never from a figure measured in either way, so it does not change with one."""
        whole, halves = self._weighed(spec, directory, checked)
        if halves is None:
            return whole, False
        if self._never_fits(halves) is not None:
            # Not in turns: counted whole — and where its entry states what it needs in turns, at no
            # less than that, since whole it needs more (D290): a clip's build that fits whole is then
            # refused, not loaded whole below what its operator said it needs.
            return (max(whole, halves) if spec.get("memory_in_turns_bytes") else whole), False
        # Never the pool's figure, which is the whole build's (D215 (2)): the stated figure or the
        # estimate of its image half, or what this machine measured it to need in turns, under a key
        # of its own, where that is more.
        return max(halves, self._measured().get(turns_key(directory.name, spec["dtype"]), 0)), True

    def _loaded_sizes(self, spec: dict[str, Any], directory: Path, checked: pytorch_builds.Checked) -> tuple[int, int]:
        """What a build's files take loaded in its precision, and of that its text encoders' (D238):
        each weights file by its header — the file's own on this machine once it is here, else the
        hub's read before the weights moved — and any file whose header was not read at the most it
        may take (`stored_bound`). A file stored in float32 and loaded in bfloat16 counts half."""
        if not checked.file_sizes:
            return checked.size_bytes, checked.encoder_bytes
        dtype = spec["dtype"]
        known = self._loaded.setdefault((directory.name, dtype), {})
        for path, _size in checked.file_sizes:
            if path.endswith(".safetensors") and not known.get(path, (None, False))[1] and (directory / path).is_file():
                known[path] = (_local_loaded(directory / path, dtype), True)
        total = encoders = 0
        for path, stored in checked.file_sizes:
            found = known.get(path, (None, False))[0] if path.endswith(".safetensors") else stored
            counted = found if found is not None else pytorch_builds.stored_bound(stored, dtype)
            total += counted
            if path.split("/", 1)[0] in checked.encoders:
                encoders += counted
        return total, encoders

    async def _remote_loaded(self, hub: httpx.AsyncClient, spec: dict[str, Any], directory: Path,
                             checked: pytorch_builds.Checked) -> None:
        """Each chosen weights file's header read from the hub at the build's commit, before any
        weights move (D238) — a file whose header the hub does not give is counted at the most it may
        take — and the 8-bit weights it holds (D292), whose layout is checked as it is read: a file
        holding one not in GPM's format raises `pytorch_builds.Refused`."""
        known = self._loaded.setdefault((directory.name, spec["dtype"]), {})
        layouts = self._layouts.setdefault(directory.name, {})
        for path in checked.files:
            if not path.endswith(".safetensors") or (path in known and path in layouts):
                continue
            try:
                header = await modelhub.safetensors_header(spec["hub"], path, client=hub, revision=spec["revision"])
            except (httpx.HTTPError, httpx.InvalidURL, modelhub.HubRefused):
                header = None
            # A network's weights held to its own tensors before they move (D386): a variant of
            # another layout is refused by name. A header the hub does not give is held on the machine.
            pytorch_builds.check_layout(checked.task, checked.class_name, path, header, every_read=False)
            if path not in known:
                known[path] = (pytorch_builds.loaded_bytes(header, spec["dtype"]) if header is not None else None, False)
            layouts[path] = pytorch_builds.int8_layout(header) if header is not None else None

    def _need(self, spec: dict[str, Any], directory: Path, size: int) -> int:
        """The memory a build needs loaded (D215 (2), D219 (4), D220): the pool's figure, else D207's
        estimate from its files — or the most this machine saw it need, where that is more."""
        stated = spec.get("memory_bytes") or memory_estimate_bytes(size)
        return max(stated, self._measured().get(measurement_key(directory.name, spec["dtype"]), 0))

    # --- what was started ---

    def _current(self) -> Optional[dict[str, Any]]:
        if not self._record_read:
            try:
                record = json.loads((self._state_dir / RECORD_FILE).read_text())
            except (FileNotFoundError, ValueError):
                record = None
            except OSError:
                return None
            self._record_read = True
            if isinstance(record, dict) and isinstance(record.get("pid"), int):
                if record.get("disowned"):
                    self._disowned = record
                else:
                    self._record = record
        return self._record

    def _remember(self, record: dict[str, Any]) -> None:
        target = self._state_dir / RECORD_FILE
        draft = target.with_name(target.name + ".new")
        draft.write_text(json.dumps(record, indent=2))
        draft.replace(target)
        self._record, self._record_read, self._disowned = record, True, None

    def _forget(self) -> None:
        self._record, self._record_read, self._process, self._confirmed = None, True, None, None
        self._disowned = None
        with _refusing(f"could not remove {PROGRAM}'s record from {self._state_dir}"):
            (self._state_dir / RECORD_FILE).unlink(missing_ok=True)

    def _disown(self, record: dict[str, Any]) -> None:
        """Hold a server no longer, and keep its record: this agent did not see it end, so it may
        still run, and is taken back should it be found to (`_take_back`, D391)."""
        with _refusing(f"could not record in {self._state_dir} that {PROGRAM} is not held"):
            self._remember({**record, "disowned": True})
        self._record, self._process, self._confirmed, self._disowned = None, None, None, self._record

    def _take_back(self) -> bool:
        """Where this agent holds no live server and its port is answered: hold again the server it
        last started, if a process of this user runs exactly what was recorded for it
        (`platform.taken_back`, D391). True once it is held; anything else on the port is left alone."""
        record = self._current() or self._disowned
        back = host_platform.taken_back(record)
        if back is None:
            return False
        try:
            self._remember(back)
        except OSError:
            self._record, self._disowned = back, None  # held all the same; written at its next change
        self._process, self._confirmed = None, (back["pid"], time.monotonic())
        log.info("took back the %s this agent started before: process %s", PROGRAM, back["pid"])
        return True

    def _own_process(self, record: dict[str, Any]) -> Optional[host_platform.Process]:
        if self._process is not None and self._process.pid == record.get("pid"):
            return self._process
        return None

    def _alive(self, record: dict[str, Any], *, fresh: bool = False) -> Optional[bool]:
        if record.get("stopped"):
            return False
        own = self._own_process(record)
        if own is not None:
            return own.poll() is None
        pid = record["pid"]
        if not host_platform.alive(pid):
            self._confirmed = None
            return False
        confirmed = self._confirmed if self._confirmed is not None and self._confirmed[0] == pid else None
        if not fresh and confirmed is not None and time.monotonic() - confirmed[1] < IDENTITY_TRUSTED_S:
            return True
        said = _is_our_server(pid, record)
        if said is None:
            return True if confirmed is not None else None
        self._confirmed = (pid, time.monotonic()) if said else None
        return said

    def _why_stopped(self, record: dict[str, Any]) -> str:
        own = self._own_process(record)
        code = own.returncode if own is not None else None
        line = _last_error_line(record.get("log"), int(record.get("log_offset") or 0))
        return f"{PROGRAM} exited{f' with code {code}' if code is not None else ''}" + (f": {line}" if line else "")

    # --- what the agent reports ---

    async def describe(self, client: httpx.AsyncClient) -> dict[str, Any]:
        python, _, version = self._program()
        record = self._current()
        # None: its process is there and could not be looked at now — neither loaded nor failed.
        alive = self._alive(record) if record is not None else False
        said = await self._served(client) if alive else None
        loaded, failed, sizes = [], {}, []
        if said is not None:
            held: dict[str, int] = {}
            for row in said["data"]:
                tag = row["id"]
                # The most the build was seen to need — its load and warm-up, or any request's peak
                # (D220) — and only a figure the server measured: one it took from the plan is none.
                amount, spec = row.get("peak_bytes"), self.specs.get(tag)
                peak = (amount if row.get("measured") is True and isinstance(amount, int)
                        and not isinstance(amount, bool) and 0 < amount <= MOST_MEMORY and spec is not None else None)
                turns = tag in self._in_turns
                if peak is not None:
                    key = (turns_key if turns else measurement_key)(directory_name(spec), spec["dtype"])
                    held[key] = peak
                if row.get("loaded") is True:
                    loaded.append(tag)
                    # A peak in turns is not what the build needs whole, which the pool's figure is.
                    if peak is not None and not turns:
                        sizes.append({"tag": tag, "digest": spec["revision"], "size_bytes": peak})
                elif row.get("error"):
                    failed[tag] = str(row["error"])[:500]
            self._remember_measurements(held)
            memory = said.get("memory") if isinstance(said.get("memory"), dict) else {}
            budget = memory.get("budget_bytes")
            if memory.get("budget_from") == "metal" and isinstance(budget, int) and budget > 0:
                self._metal_budget = budget
            elif memory.get("budget_from") == "card" and type(budget) is int and 0 < budget <= MOST_MEMORY:
                self._card_budget = budget  # the card's memory, as the server reads it (D295)
        elif record is not None and alive is False and not record.get("stopped"):
            failed = {tag: self._why_stopped(record) for tag in record.get("tags", [])}
        on_disk = self._on_disk()  # the machine's check of each build first: its refusals are said below
        takes, unguided, tiles = _inputs_served(said), _unguided_served(said), _tiles_served(said)
        for row in on_disk:
            if row["tag"] in takes:
                # What the build takes besides text, as the running server says from the plan it
                # applied (D143, D282) — never from the files alone: a server kept under a request
                # while its file changed (D281) still serves its older plan, and one before
                # gpm-agent 0.47.0 says nothing, so nothing is said.
                row["inputs"] = takes[row["tag"]]
                if row["tag"] in unguided:
                    # And that it draws without guidance, as the same server says (D326).
                    row["unguided"] = True
                if row["tag"] in tiles:
                    # And, loaded, whether its decoder decodes in tiles (D377).
                    row["decode_in_tiles"] = tiles[row["tag"]]
        failed.update({tag: why for tag, why in self._refusals.items() if tag in self.specs})
        # A build whose package the set running does not pin (D367): one that waits
        # for the set the engine is moving to is said apart, never as failed — no pool routes to it
        # meanwhile; one refused says the real reason, over the server's own words at its load.
        waiting = {tag: words for tag, (waits, words, _) in self._held_back.items() if waits}
        failed.update({tag: words[:500] for tag, (waits, words, _) in self._held_back.items() if not waits})
        for tag in waiting:
            failed.pop(tag, None)
        if self.installer is not None and hasattr(self.installer, "needed"):
            from .installs import version_key  # the installer imports what imports this module

            targets = [target for waits, _, target in self._held_back.values() if waits and target]
            self.installer.needed = ({"version": max(targets, key=version_key), "builds": sorted(waiting)}
                                     if targets else None)
        described: dict[str, Any] = {
            "name": self.name, "answers": alive is True and await self._answers(client), "version": version,
            "binary": python, "models_on_disk": on_disk, "models_loaded": sorted(loaded),
            "models_failed": failed,
            # By tag, why a build on disk is held back while the engine moves to a set that pins its
            # package — words for the operator and the app (D367).
            "models_waiting": {tag: words[:500] for tag, words in waiting.items()},
            # What each loaded build needs, the most it was measured to (D207, D215 (5), D220).
            "models_loaded_sizes": sizes,
        }
        if said is not None and isinstance(said.get("memory"), dict):
            # The budget and what is held and available, as the server counts them (D215 (5)).
            described["memory"] = {k: v for k, v in said["memory"].items()
                                   if k in ("budget_bytes", "budget_from", "reserve_bytes", "available_bytes",
                                            "held_bytes", "counted_bytes", "total_bytes")}
        else:
            # No server to ask: the budget and reserve as this agent counts them, so the pool's plan
            # can say a build will never load here before it is downloaded (D220).
            budget, source = self._budget()
            # On a card, the card's total, as the server says it (D295).
            described["memory"] = {"budget_bytes": budget, "budget_from": source, "reserve_bytes": self._reserve(),
                                   "total_bytes": budget if source == "card" else self._total()}
        if said is not None and said.get("unavailable"):
            described["detail"] = str(said["unavailable"])[:300]
        accelerator = self._accelerator()
        if accelerator is not None:
            # Which set the version run was made from (`mps`, `cuda`, `rocm`): the pool keeps this
            # machine's figures as that platform's (D299) — an AMD card's on a machine that also has
            # an NVIDIA card its set does not run, never as an NVIDIA card's (D335).
            described["accelerator"] = accelerator
        if self._cards() or self._on_amd():
            # The card the server runs on, and each other card the machine lists with why it is not
            # used — one below the set's floor beside the one used, say (D295); on AMD's cards none
            # is pinned, and each the set has no libraries for is said (D335).
            choice = self._choice()
            described["card"] = choice.card if choice.pinned else None
            described["cards_not_used"] = [{"card": number, "name": name[:100], "why": why}
                                           for number, name, why in choice.not_used]
            if choice.unpinned and not choice.pinned:
                described["card_not_pinned"] = choice.unpinned
        return described

    def _on_disk(self) -> list[dict[str, Any]]:
        """Each build whole on disk **and** passed the machine's check: an `on_demand` host is
        routable on this, and a refused build is served by nothing."""
        found = []
        specs = dict(self.specs)
        held_back: dict[str, tuple[bool, str, Optional[str]]] = {}
        for tag in sorted(specs):
            directory = self._models_dir / directory_name(specs[tag])
            checked = self._tree_checked(tag, specs[tag], directory) if modelhub.is_complete(directory) else None
            if checked is None:
                continue
            lacks = self._set_lacks(checked)
            if lacks is not None:
                # Still on disk, and said so: never fetched again for it. Whether it waits or is
                # refused, `describe` says (D367).
                held_back[tag] = lacks
            size = sum(f.stat().st_size for f in directory.rglob("*") if f.is_file() and not f.name.startswith("."))
            # The commit is the build's digest: what the pool keeps a measurement by (D207).
            found.append({"tag": tag, "size_bytes": size, "digest": specs[tag]["revision"]})
        self._held_back = held_back
        return found

    async def _answers(self, client: httpx.AsyncClient) -> bool:
        try:
            return (await client.get("/health", timeout=ANSWER_TIMEOUT_S)).status_code == 200
        except httpx.HTTPError:
            return False

    async def _served(self, client: httpx.AsyncClient) -> Optional[dict[str, Any]]:
        """What the server says: the plan it has read, its builds, and the memory it counts."""
        try:
            response = await client.get("/v1/models", timeout=ANSWER_TIMEOUT_S)
            body = response.json() if response.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            return None
        if not isinstance(body, dict):
            return None
        rows = [r for r in body.get("data") or [] if isinstance(r, dict) and isinstance(r.get("id"), str)]
        return {**body, "data": rows}

    # --- fetching (D216 (2), (3), (5)) ---

    def _hub(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=self.hub_transport, timeout=httpx.Timeout(60.0, read=300.0))

    async def pull(self, client: httpx.AsyncClient, tag: str) -> AsyncIterator[tuple[int, int]]:
        spec = self.specs.get(tag)
        if spec is None:
            raise _refused(f"the pool has not said what {tag} is")
        # A build the card cannot run is refused before anything is fetched (D295).
        refused = await asyncio.to_thread(self._card_refusal, spec)
        if refused is not None:
            raise _refused(f"{refused}; none of its weights were downloaded")
        directory = self._models_dir / directory_name(spec)
        self._fetching.add(directory.name)
        try:
            with _refusing(f"could not prepare {directory}", self._models_dir):
                host_platform.private_dir(self._models_dir, parents=True, exist_ok=True)
                directory.mkdir(exist_ok=True)
                # First, so this directory is known as this agent's own, should it be left half-fetched.
                (directory / OWN_MARKER).write_text(json.dumps(
                    {k: spec[k] for k in ("hub", "revision", "task", "variant", "include")}, sort_keys=True))
            async with self._hub() as hub:
                try:
                    async for progress in self._fetch(hub, spec, directory):
                        yield progress
                except modelhub.HubRefused as no:
                    raise _refused(str(no)) from no
                except pytorch_builds.Refused as no:
                    raise _refused(f"{spec['hub']} at {spec['revision'][:12]} is not a build this engine runs: {no}") from no
        finally:
            self._fetching.discard(directory.name)

    async def _fetch(self, hub: httpx.AsyncClient, spec: dict[str, Any], directory: Path) -> AsyncIterator[tuple[int, int]]:
        """The repository's JSON files first, held to the task's rules; then only the files that
        check chooses, at the build's commit."""
        listed = await modelhub.listing(spec["hub"], client=hub, revision=spec["revision"])
        sizes = {f.path: f.size for f in listed}
        if any(path.lower().endswith(pytorch_builds.CODE_SUFFIXES) for path in sizes) \
                and not pytorch_builds.may_hold_code(spec["task"], sizes):
            # A network's repository (D360) may hold its makers' scripts beside the files it
            # fetches, and a modular clip's (D390) in folders of no component; its check reads its
            # config.json or index and says, and no `.py` is ever fetched.
            raise pytorch_builds.Refused("the repository holds Python code (a .py file); a pytorch build runs none")
        # model_index.json, and the JSON files of the folders it may name: what the check reads.
        texts_wanted = sorted(p for p in sizes if p.endswith(".json") and p.count("/") <= 1
                              and not p.rsplit("/", 1)[-1].startswith(pytorch_builds.OWN_PREFIX))
        if len(texts_wanted) > MOST_JSON_FILES:
            raise pytorch_builds.Refused("the repository holds more JSON files than a pipeline's")
        too_large = [p for p in texts_wanted if sizes[p] > pytorch_builds.MAX_JSON_BYTES]
        if too_large:
            raise pytorch_builds.Refused(
                f"{pytorch_builds.shown(too_large[0], pytorch_builds._PLAIN_PATH)} ({sizes[too_large[0]]:,} bytes) is "
                f"larger than a JSON file the check reads ({pytorch_builds.MAX_JSON_BYTES:,} bytes)")
        if sum(sizes[p] for p in texts_wanted) > pytorch_builds.MAX_JSON_TOTAL_BYTES:
            raise pytorch_builds.Refused(f"the repository's JSON files hold more than the check reads "
                                         f"({pytorch_builds.MAX_JSON_TOTAL_BYTES:,} bytes)")
        if pytorch_builds.texts_in_memory(spec["task"]):
            # A task whose builds are their weights alone (D386): the JSON files the check reads —
            # config.json, its `auto_map` among it — are read into memory and never written to the
            # build's folder, which only ever holds the weights.
            texts = {p: await modelhub.small_file(spec["hub"], p, client=hub, revision=spec["revision"],
                                                  most=pytorch_builds.MAX_JSON_BYTES) for p in texts_wanted}
        else:
            if texts_wanted:
                async for progress in modelhub.fetch(spec["hub"], self._models_dir, client=hub, only=texts_wanted,
                                                     into=directory.name, revision=spec["revision"],
                                                     mark_complete=False):
                    yield progress
            texts = {p: (directory / p).read_bytes() for p in texts_wanted}
        checked = pytorch_builds.check_repository(spec["task"], sizes, texts, variant=spec["variant"],
                                                  include=spec["include"], repository=spec["hub"])
        for path in set(texts_wanted) - set(checked.files):
            (directory / path).unlink(missing_ok=True)  # read for the check, and not one of the build's
        # A build that could never load here, not even on an empty machine, is refused before its
        # weights move: by the pool's figure, else D207's estimate from the files chosen (D220), each
        # counted at what it takes loaded in the build's precision, from its header (D238) — or, for
        # a build weighed in turns, by its figure in turns (D235, D262), stated or estimated (D290).
        await self._remote_loaded(hub, spec, directory, checked)
        # Its `quantized` held to the 8-bit weights its headers show (D292), before they move.
        layouts = self._layouts.get(directory.name, {})
        pytorch_builds.check_quantized(spec.get("quantized"), {path: layouts.get(path) for path in checked.files
                                                           if path.endswith(".safetensors")}, every_read=False,
                                       modular=checked.modular is not None)

        def refusal() -> Optional[str]:
            need, _ = self._planned(spec, directory, checked)
            # Where it was weighed in turns by the figure its entry states (D290) and that is over too,
            # the refusal says so: the operator sees their figure was read.
            stated, (_, halves) = spec.get("memory_in_turns_bytes"), self._weighed(spec, directory, checked)
            also = ""
            if stated and halves is not None and self._never_fits(halves) is not None:
                said = ("as its catalog entry states" if halves == stated
                        else f"its catalog entry stating {stated / 1e9:.1f} GB")
                also = (f"; that is its figure in turns, {said} (memory_in_turns_gb)" if halves >= need else
                        f"; in turns it needs {halves / 1e9:.1f} GB, {said} (memory_in_turns_gb), over that too")
            return self._never_fits(need, also)

        never = await asyncio.to_thread(refusal)
        if never is not None:
            raise _refused(never)
        async for progress in modelhub.fetch(spec["hub"], self._models_dir, client=hub, only=list(checked.files),
                                             into=directory.name, revision=spec["revision"]):
            yield progress

    def _tree_checked(self, tag: str, spec: dict[str, Any], directory: Path) -> Optional[pytorch_builds.Checked]:
        """The fetched files held to the task's rules again before they are loaded (D216 (3)) — run
        again whenever anything in the tree changes (a file's name, size or time), else taken from
        the last run; a refusal is the build's error."""
        refused = self._card_refusal(spec)
        if refused is not None:
            return self._refuse(tag, refused)  # one fetched before, or for another card (D295)
        try:
            listing = sorted((p.relative_to(directory).as_posix(), p.lstat().st_size, p.lstat().st_mtime_ns)
                             for p in directory.rglob("*"))
        except OSError as exc:
            return self._refuse(tag, f"its files on this machine could not be read: {exc}")
        key = (str(directory), spec["task"], spec["variant"], json.dumps(spec["include"]), str(spec.get("quantized")),
               hashlib.sha256(json.dumps(listing).encode()).hexdigest())
        if key not in self._checked:
            if len(self._checked) > 256:
                self._checked.clear()
            try:
                found = pytorch_builds.check_tree(spec["task"], directory, variant=spec["variant"],
                                                  include=spec["include"], repository=spec["hub"])
                # Its `quantized` held to the 8-bit weights of the files on this machine, every header
                # read (D292).
                layouts = {}
                for path in found.files:
                    if path.endswith(".safetensors"):
                        header = _local_header(directory / path)
                        pytorch_builds.check_layout(found.task, found.class_name, path, header, every_read=True)
                        layouts[path] = pytorch_builds.int8_layout(header) if header is not None else None
                pytorch_builds.check_quantized(spec.get("quantized"), layouts, every_read=True,
                                               modular=found.modular is not None)
                self._checked[key] = found
            except pytorch_builds.Refused as no:
                self._checked[key] = f"its files on this machine were refused before loading: {no}"
            except OSError as exc:
                return self._refuse(tag, f"its files on this machine could not be read: {exc}")
        found = self._checked[key]
        if isinstance(found, str):
            return self._refuse(tag, found)
        self._refusals.pop(tag, None)
        return found

    def _refuse(self, tag: str, why: str) -> None:
        self._refusals[tag] = why
        return None

    # --- holding: the server and its plan ---

    async def hold(self, client: httpx.AsyncClient, tag: str, *, pinned: bool) -> None:
        async with self._lock:
            if pinned:
                self._released.discard(tag)
                self._wanted |= {tag, *(set(self.specs) - self._released)}
                self._attempt += 1
            else:
                self._released.add(tag)
            with _refusing(f"{PROGRAM} could not be started with {tag}"):
                digest = await self._serve(client)
            if not pinned:
                return
            if tag in self._waiting:
                from .engines import EngineBusy  # the registry imports this module

                # A refusal that ends by itself: held again at the pool's next pass, never a failure
                # waited out — it loads the moment the set that pins its package runs.
                raise EngineBusy(self._waiting[tag])
            if tag in self._refusals:
                raise _refused(self._refusals[tag])
            if digest is None:
                raise _refused(f"{tag} is not on this machine whole yet")
            await self._outcome(client, tag, digest)

    async def unload(self, client: httpx.AsyncClient, tag: str) -> dict[str, Any]:
        """Unload one idle build through the server's own unload (D274): the server refuses one
        its plan holds pinned or one with a request in it — it alone knows its requests — and the
        build stays in the plan, loaded again on its next request. Nothing leaves the disk."""
        from .engines import EngineRefused, UnloadRefused  # the registry imports this module

        record = self._current()
        if record is None or not self._alive(record):
            return {"unloaded": False, "detail": f"{PROGRAM} is not running"}
        response = await client.post("/v1/unload", json={"model": tag}, timeout=ANSWER_TIMEOUT_S * 4)
        try:
            said = response.json()
        except ValueError:
            said = {}
        said = said if isinstance(said, dict) else {}
        if response.status_code == 409:
            error = said.get("error") if isinstance(said.get("error"), dict) else {}
            code = {"pinned": "model_pinned", "busy": "model_busy"}.get(str(error.get("type")), "model_busy")
            raise UnloadRefused(code, str(error.get("message") or f"{PROGRAM} would not unload {tag}")[:300])
        if response.status_code == 404:
            return {"unloaded": False, "detail": f"{PROGRAM} does not serve {tag}"}
        if response.status_code != 200:
            raise EngineRefused(f"{PROGRAM} would not unload {tag}: {response.status_code}")
        freed = said.get("freed_bytes")
        return {"unloaded": said.get("unloaded") is True,
                "freed_bytes": freed if type(freed) is int and freed >= 0 else None}

    async def _outcome(self, client: httpx.AsyncClient, tag: str, digest: str) -> None:
        """Wait for the server to have read the plan and loaded `tag` or said why not."""
        deadline = time.monotonic() + LOAD_TIMEOUT_S
        record = self._current()
        while record is not None and self._alive(record):
            said = await self._served(client)
            if said is not None and said.get("plan") == digest:
                row = next((r for r in said["data"] if r["id"] == tag), None)
                if row is not None and row.get("loaded") is True:
                    return
                raise _refused(str((row or {}).get("error") or f"{tag} is not loaded by {PROGRAM}")[:500])
            if time.monotonic() >= deadline:
                raise _refused(f"{PROGRAM} has not loaded {tag} in {LOAD_TIMEOUT_S:.0f}s")
            await asyncio.sleep(POLL_S)
        raise _refused(self._why_stopped(record) if record is not None else f"{PROGRAM} is not running")

    async def keep_only(self, client: httpx.AsyncClient, tags: Collection[str]) -> None:
        async with self._lock:
            # Every build of the set said — after an agent restart too, when the pins file has the pool's
            # builds pinned and no hold comes: a running server keeps them rather than being stopped.
            self._wanted = set(tags) & set(self.specs)
            try:
                with _refusing(f"{PROGRAM} could not be restarted"):
                    await self._serve(client)
            finally:
                await asyncio.to_thread(self._prune)

    def _plan(self) -> dict[str, Any]:
        """Every wanted build that is whole on disk and passed its check here, as the server reads it.
        Run in a thread: the pool's declarations are read once, as they stand now."""
        builds: dict[str, Any] = {}
        in_turns: set[str] = set()
        waiting: dict[str, str] = {}
        tasks = pytorch_builds.tasks()
        specs, released = dict(self.specs), set(self._released)
        # Every pinned build the pool holds, and every build held on demand, which loads on its first
        # request (D272): each as its own residency says. None while the host is out of service (D306).
        wanted = set() if self.out_of_service else (
            (self._wanted | {tag for tag in specs if not self._pinned(tag)}) & set(specs))
        for tag in sorted(wanted):
            spec = specs[tag]
            directory = self._models_dir / directory_name(spec)
            if not modelhub.is_complete(directory):
                continue
            checked = self._tree_checked(tag, spec, directory)
            if checked is None:
                continue
            lacks = self._set_lacks(checked)
            if lacks is not None and lacks[0]:
                # Its package is in the set the engine is moving to, not the one running: never
                # handed to this server, which could only fail it (D367). A build
                # refused for it stays planned, refused by the server at its load as before.
                waiting[tag] = lacks[1]
                continue
            task = tasks[spec["task"]]
            need, turns = self._planned(spec, directory, checked)
            if turns:
                in_turns.add(tag)
            builds[tag] = {
                "path": str(directory), "task": spec["task"], "dtype": spec["dtype"], "variant": spec["variant"],
                "pipeline": checked.class_name,
                # The build's own classes, which its check found on its libraries' lists (D236).
                "classes": _own_classes(checked),
                # Whether it draws from pictures sent in (D242): its pipeline on the task's list, whole
                # — or in turns where its task's builds always are, a clip's (D284): its turn hands
                # the pictures to the image half with the rest.
                "reference_pictures": ((not turns or _always_in_turns(task)) and checked.class_name
                                       in (task.get("reference_pictures") or {}).get("pipelines", ())),
                "memory_bytes": int(need),
                # Only an unpinned build may yield to another's load (D215 (3)), each by its own
                # residency (D272).
                "pinned": self._pinned(tag) and tag not in released,
            }
            if "speech" in task:
                # A speech build (D268): its speech shape and no predict shape, so the server's
                # /v1/predict has nothing to take; the parts its files hold; its package's voices.
                package = next(p for p in task["packages"].values() if p["model"] == checked.class_name)
                builds[tag].update({
                    "speech": task["speech"]["inputs"], "deadline_s": task["speech"]["deadline_s"],
                    "parts": list(pytorch_builds.parts_present(spec["task"], checked.files)),
                    "voices": package["voices"]})
            elif "sounds" in task:
                # A sound build (D347): its sound shape and no predict shape, so the server's
                # /v1/predict has nothing to take — it is asked on its sound path alone.
                builds[tag].update({"sounds": task["sounds"]["inputs"], "deadline_s": task["sounds"]["deadline_s"]})
            elif "enhancements" in task:
                # An enhancement build (D359): its enhancement shape and no predict shape;
                # whether its network re-synthesises the voice, so its answers are marked (D266).
                builds[tag].update({"enhancements": task["enhancements"]["inputs"],
                                    "deadline_s": task["enhancements"]["deadline_s"],
                                    "marks": pytorch_builds.network_marks(spec["task"], checked.class_name)})
            elif "cutouts" in task:
                # A cutout build (D386): its cutout shape and no predict shape, so the server's
                # /v1/predict has nothing to take — it is asked on its cutout path alone.
                builds[tag].update({"cutouts": task["cutouts"]["inputs"], "deadline_s": task["cutouts"]["deadline_s"]})
            else:
                builds[tag]["inputs"] = task["predict"]["inputs"]
            if task.get("deadline_s"):
                # Its own deadline (a clip's, D262), bounded on the machine by what each request says.
                builds[tag]["deadline_s"] = task["deadline_s"]
            if "start_picture" in task:
                # Whether it starts a clip from a picture sent in (D262): its pipeline on the task's
                # list — or, where its files are of a model that takes one, its own pipeline (D297) or
                # the pipeline built from it for such a clip (D282), the picture then the request's choice.
                builds[tag]["start_picture"] = _takes_a_picture(task, checked)
                if checked.picture_pipeline is not None and not _requires_a_picture(task, checked):
                    builds[tag]["picture_pipeline"] = checked.picture_pipeline
            clip = pytorch_builds.modular_clip(spec["task"], checked.class_name)
            if clip is not None:
                # A modular clip's (D390): bounded by the frames its own pipeline draws, not by the
                # task's; its server holds a request to the rest of what it can draw.
                shape = builds[tag]["inputs"]
                builds[tag]["inputs"] = {**shape, "frames": {**shape["frames"], "max": clip["frames"]["max"]}}
            if (_draws_unguided(task, checked) or clip is not None
                    or pytorch_builds.speech_driven(spec["task"], checked.class_name)):
                # Distilled to draw without guidance (D297): its scheduler on the task's list. A
                # speech-driven build too (D338): its blocks take no guidance — a guided one
                # draws at its guider's own — so the pool is told, and sends it none (D326); and so
                # do a modular clip's (D390).
                builds[tag]["unguided"] = True
            if turns:
                builds[tag]["turns"] = list(checked.encoders)
            if pytorch_builds.speech_driven(spec["task"], checked.class_name) is not None:
                # Its clip follows a speech track (D338): the server's own list says how it
                # is told one. Its sound is the track as sent, unmarked (the owner, 2026-12-11).
                builds[tag]["speech_driven"] = True
            if spec.get("decode_in_tiles") is not None:
                # How its decoder decodes the clip, where its catalog entry says (D338): left out,
                # its server decodes a clip's in tiles wherever the decoder can (D377).
                builds[tag]["decode_in_tiles"] = spec["decode_in_tiles"]
            if spec.get("quantized"):
                # Its diffusers models' 8-bit linear layers, loaded by the server's own code (D292).
                builds[tag]["quantized"] = spec["quantized"]
            if checked.modular is not None:
                # A modular pipeline (D239): its blocks, the steps left out and the components kept.
                builds[tag]["modular"] = checked.modular
                answers = _answering(task, checked.modular, checked.files)
                if answers is not None and not turns:
                    # One of its components also answers in words (D243): which, and by which processor
                    # — and about a clip, where that processor reads one (D334).
                    builds[tag]["answers"] = answers
        self._in_turns = in_turns
        self._waiting = waiting
        return {"reserve_bytes": self._reserve(), "attempt": self._attempt, "builds": builds}

    def _write_plan(self, plan: dict[str, Any]) -> str:
        state = self._prepare_state()
        raw = json.dumps(plan, sort_keys=True).encode()
        if raw != self._written or not (state / PLAN_FILE).is_file():
            with _refusing(f"could not write {PROGRAM}'s plan in {state}"):
                draft = state / (PLAN_FILE + ".new")
                draft.write_bytes(raw)
                draft.replace(state / PLAN_FILE)
            self._written = raw
        return hashlib.sha256(raw).hexdigest()

    async def _serve(self, client: httpx.AsyncClient, *, again: bool = False) -> Optional[str]:
        """The server running with the plan of what is wanted and here — started where it is not,
        stopped where nothing is planned. The plan's digest, or None where nothing is planned."""
        plan = await asyncio.to_thread(self._plan)
        record = self._current()
        if not plan["builds"]:
            if self.installer is None or not self.installer.starting:
                await self._stop()
            return None
        # A server started from another server file than this agent would start — an older
        # agent's — is started again (D221).
        wanted = _server_digest(self._program()[1]) if record is not None else None
        if record is not None and self._alive(record) and (wanted is None or record.get("server") == wanted):
            self._new_server_waits = False
            if await self._answered_within(client, record, max(15.0, float(record.get("started_at") or 0)
                                                                + START_TIMEOUT_S - time.time())):
                return self._write_plan(plan)
        elif record is not None and self._alive(record) and await self._serving_a_request(client, record):
            # Its server file changed under a request — an upgrade of the agent, or of the checkout an
            # agent runs from: the request is let finish, and the server is started again on a later
            # pass, once none is in it (D281). It is handed no new plan meanwhile: a changed entry
            # would have it set the running build aside and load another beside it.
            if not self._new_server_waits:
                log.info("%s's server file changed; it is started again once no request is in it", PROGRAM)
            self._new_server_waits = True
            kept = self._plan_written()
            return kept if kept is not None else self._write_plan(plan)
        if self.installer is not None and self.installer.starting:
            return None
        self._new_server_waits = False
        await self._stop()
        python, server, version = self._program()
        if python is None or server is None:
            raise _refused(self._no_program())
        if await self._answers(client):
            if not again and self._take_back():
                return await self._serve(client, again=True)  # its own: kept, or stopped and replaced
            raise _refused(f"something else already answers on port {self._port()}, where this agent starts {PROGRAM}")
        digest = self._write_plan(plan)
        record = self._start(python, server, sorted(plan["builds"]), version)
        if await self._answered_within(client, record, START_TIMEOUT_S):
            return digest
        if not self._alive(record):
            raise _refused(self._why_stopped(record))
        raise _refused(f"{PROGRAM} has not answered in {START_TIMEOUT_S:.0f}s; it is started afresh on the next attempt")

    async def _serving_a_request(self, client: httpx.AsyncClient, record: dict[str, Any]) -> bool:
        """Whether a request may be in the running server now (D281): as it says — its own count of
        requests in it (`busy`, from gpm-agent 0.46.1, builds set aside included), else its builds'
        — and, where it does not say, whether it still answers at all: a server slow to list its
        builds under a large clip is kept for this pass; one silent for 15 s is started again."""
        said = await self._served(client)
        if said is None:
            return await self._answered_within(client, record, 15.0)
        if isinstance(said.get("busy"), int):
            return said["busy"] > 0
        return any(isinstance(row.get("busy"), int) and row["busy"] > 0 for row in said["data"])

    def _plan_written(self) -> Optional[str]:
        """The digest of the plan the running server was last handed, as it is on disk; None where
        there is none."""
        try:
            raw = (self._prepare_state() / PLAN_FILE).read_bytes()
        except OSError:
            return None
        return hashlib.sha256(raw).hexdigest()

    async def _answered_within(self, client: httpx.AsyncClient, record: dict[str, Any], seconds: float) -> bool:
        deadline = time.monotonic() + seconds
        while self._alive(record):
            if await self._answers(client) and self._alive(record):
                return True
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(POLL_S)
        return False

    def _start(self, python: str, server: str, tags: list[str], version: Optional[str]) -> dict[str, Any]:
        state = self._prepare_state()
        # A version's copy of the server made this agent's own first: an upgrade reaches it (D221).
        with _refusing(f"could not make {server} this agent's own {PROGRAM}"):
            served = (made_current(Path(server), server_source()) if Path(server).name == SERVER
                      else hashlib.sha256(Path(server).read_bytes()).hexdigest())
        with _refusing(f"could not prepare {PROGRAM}'s logs in {state}"):
            logs = state / "logs"
            host_platform.private_dir(logs, exist_ok=True)
        argv = server_argv(python, server, self._port(), state / PLAN_FILE)
        card = self._card()
        try:
            process, offset = host_platform.start(argv, env=server_environment(state, card[0] if card else None),
                                                  log=logs / LOG_FILE, cwd=state,
                                                  note=f"starting {PROGRAM} with {len(tags)} build(s)")
        except OSError as exc:
            raise _refused(f"could not start {python}: {exc}") from exc
        self._process = process
        record = {"pid": process.pid, "tags": tags, "argv": argv, "program": python, "version": version, "server": served,
                  "created": host_platform.creation_time(process.pid), "log": str(logs / LOG_FILE),
                  "log_offset": offset, "started_at": time.time()}
        try:
            self._remember(record)
        except OSError as exc:
            host_platform.end_now(process)
            self._process = None
            raise _refused(f"could not record the {PROGRAM} it started in {state}: {exc}") from exc
        return record

    async def _stop(self, *, forget: bool = True) -> None:
        record = self._current()
        if record is None:
            return
        pid = record["pid"]
        own = self._own_process(record)
        ended = own is not None  # seen to end by this agent, here; else its record is kept (`_disown`)
        with _refusing(f"could not stop {PROGRAM} (process {pid})"):
            if own is not None:
                await host_platform.stop(pid, process=own, grace_s=STOP_GRACE_S, poll_s=POLL_S / 2)
            elif not record.get("stopped") and host_platform.alive(pid):
                said = _is_our_server(pid, record)
                if said is None:
                    raise _refused(f"whether process {pid} is the {PROGRAM} it started could not be read now; it is not stopped")
                if said:
                    await host_platform.stop(pid, grace_s=STOP_GRACE_S, poll_s=POLL_S / 2)
                else:
                    host_platform.not_recognised(pid, record.get("argv") or [], PROGRAM)
                ended = said
        if forget:
            if ended:
                self._forget()
            else:
                self._disown(record)
        else:
            self._process, self._confirmed = None, None
            with _refusing(f"could not record in {self._state_dir} that {PROGRAM} was stopped"):
                self._remember({**record, "stopped": True})

    # --- removing what no build names (D216 (2)) ---

    def _prune(self) -> None:
        """Remove each weights directory this agent made for this engine that no build the pool
        names any more — never before the pool has said its set, never one being fetched, never
        where the machine's owner set `allow_delete: false`, never while the host is out of service
        (D306)."""
        if (not self._told or self.out_of_service or getattr(self.settings, "allow_delete", True) is False
                or not self._models_dir.is_dir()):
            return
        named = {directory_name(spec) for spec in self.specs.values()}
        for entry in self._models_dir.iterdir():
            if (entry.name in named or entry.name in self._fetching or not DIRECTORY.match(entry.name)
                    or entry.is_symlink() or not entry.is_dir() or not (entry / OWN_MARKER).is_file()):
                continue
            try:
                shutil.rmtree(entry)
                log.info("removed %s: no pytorch build names it any more", entry)
            except OSError as exc:
                log.warning("could not remove %s, which no pytorch build names any more: %s", entry, exc)

    async def delete(self, client: httpx.AsyncClient, tag: str) -> None:
        directory = self._directory(tag)
        async with self._lock:
            self._wanted.discard(tag)
            with _refusing(f"{PROGRAM} could not be told to drop {tag}"):
                await self._serve(client)
            shared = any(directory_name(spec) == getattr(directory, "name", None)
                         for other, spec in self.specs.items() if other != tag)
            if (directory is not None and directory.is_dir() and (directory / OWN_MARKER).is_file() and not shared
                    and directory.name not in self._fetching):
                try:
                    shutil.rmtree(directory)
                except OSError as exc:
                    raise _refused(f"could not remove {tag} from disk: {exc}") from exc

    # --- the machine's hub token (D216 (5)) ---

    async def check_hub_token(self) -> Optional[dict[str, Any]]:
        """What the machine's own hub token may do — `HF_TOKEN`, or the owner's `hub_token_file`
        (D307) — asked of the hub as this agent starts, and a warning where it can write: a
        read-only token is all a fetch needs. Asked of the hub's own host only, never followed
        elsewhere; the token is never logged or reported."""
        if modelhub.hub_token() is None:
            return None
        try:
            async with self._hub() as hub:
                response = await modelhub._send(hub, f"{modelhub._endpoint()}/api/whoami-v2")
                await response.aread()
            if response.status_code != 200:
                log.warning("the hub did not say what this machine's hub token may do (it answered %s)", response.status_code)
                return None
            body = response.json()
        except (httpx.HTTPError, modelhub.HubRefused, ValueError) as exc:
            log.warning("the hub could not be asked what this machine's hub token may do: %s", exc.__class__.__name__)
            return None
        token = ((body.get("auth") or {}).get("accessToken") or {}) if isinstance(body, dict) else {}
        granted = token.get("fineGrained") or {}
        where = []
        if token.get("role") == "write":
            where.append("every repository its account can write to")
        for scope in granted.get("scoped") or []:
            if isinstance(scope, dict) and any(isinstance(p, str) and "write" in p.lower() for p in scope.get("permissions") or []):
                entity = scope.get("entity") or {}
                where.append(str(entity.get("name") or entity.get("type") or "a scope")[:100])
        if any(isinstance(p, str) and "write" in p.lower() for p in granted.get("global") or []):
            where.append("its account, globally")
        if where:
            log.warning("this machine's hub token can write (%s): the agent only reads from the hub, and a read-only "
                        "token is enough", "; ".join(where))
        return {"can_write": bool(where), "where": where}

    def launch_environment(self, workers: int, models_held: int, context: Optional[int] = None,
                           cards_per_copy: int = 1) -> dict[str, str]:
        return {}

    def settings_from_environment(self, environment: Optional[dict[str, str]]) -> Optional[dict[str, Optional[int]]]:
        return None


def server_environment(state: Path, card: Optional[int] = None) -> dict[str, str]:
    """What the server is given: the names `platform.program_environment` keeps — never a token
    the agent holds, nor `TRUST_REMOTE_CODE` — and the hub offline, remote code off, the libraries'
    caches in the agent's own state directory (D216 (3)); and where it runs on an NVIDIA card, that
    card alone, by its number in PCI order (D295) — a number the agent read from the machine, never
    text from the pool — which the server then sees as CUDA's 0."""
    own = {
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "DIFFUSERS_DISABLE_REMOTE_CODE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HOME": str(state / "hf-home"),
    }
    if card is not None:
        own.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(int(card))})
    return host_platform.program_environment(own)


class InstalledServer:
    """The PyTorch server as the installer drives it (`installs.Server`): a switch stops it and
    starts the new version with the same plan; with none planned, a version is checked by importing
    what the server imports."""

    def __init__(self, engine: PytorchFacts, client: httpx.AsyncClient, *, run: Any = None) -> None:
        self.engine = engine
        self.client = client
        self.run = run or host_platform.run_command
        self.foreign_reason = (f"something this agent did not start already answers on port {engine._port()}, where it "
                               f"starts {PROGRAM}: stop it, or give this agent another engine_url")
        self._checked: set[str] = set()

    def ours(self, *, fresh: bool = False) -> bool:
        record = self.engine._current()
        return record is not None and self.engine._alive(record, fresh=fresh) is True

    def unread(self) -> bool:
        record = self.engine._current()
        return record is not None and self.engine._alive(record) is None

    def running_version(self) -> Optional[str]:
        record = self.engine._current()
        return record.get("version") if record is not None and self.engine._alive(record) else None

    async def foreign(self) -> bool:
        """Something this agent did not start answers on the port — never its own server whose
        process could not be looked at now, nor one it lost hold of, which is taken back (D391)."""
        if self.ours() or self.unread() or not await self.engine._answers(self.client):
            return False
        return not self.ours() and not self.engine._take_back()

    def pool_environment(self) -> Optional[dict[str, str]]:
        return None

    def set_pool_environment(self, environment: dict[str, str]) -> bool:
        return False

    async def start(self, program: Path, version: str, timeout_s: float) -> Optional[str]:
        from .engines import EngineRefused

        engine = self.engine
        async with engine._lock:
            plan = await asyncio.to_thread(engine._plan)
            if not plan["builds"]:
                if str(program) in self._checked:
                    return None
                if not program.is_file():
                    return f"{program} is not there"
                checked = await self.run([str(program), "-I", "-c",
                                          "import torch, diffusers, transformers, safetensors, PIL; import importlib.util; "
                                          "importlib.util.find_spec('torchvision') and __import__('torchvision')"
                                          "; importlib.util.find_spec('av') and __import__('av')"
                                          "; importlib.util.find_spec('voxcpm') and __import__('voxcpm.model.voxcpm2')"
                                          "; importlib.util.find_spec('audioseal') and __import__('audioseal.builder')"
                                          "; importlib.util.find_spec('torchsde') and __import__('torchsde')"
                                          "; importlib.util.find_spec('semamba_torch')"
                                          " and __import__('semamba_torch.inference')"
                                          "; importlib.util.find_spec('birefnet_torch')"
                                          " and __import__('birefnet_torch.network')"
                                          " and __import__('birefnet_torch.inference')"],
                                         env=_server_environment(), timeout_s=300.0)
                if checked.code != 0:
                    return f"PyTorch {version} does not import here: {checked.output.strip()[-300:]}"
                self._checked.add(str(program))
                return None
            try:
                await engine._stop()
                if await engine._answers(self.client):
                    return self.foreign_reason
                version_dir = program.parent.parent.parent
                engine._write_plan(plan)
                record = engine._start(str(program), str(server_in(version_dir)), sorted(plan["builds"]), version)
            except EngineRefused as no:
                return str(no)
            if await engine._answered_within(self.client, record, timeout_s):
                return None
            return engine._why_stopped(record) if not engine._alive(record) else \
                f"it did not answer within {timeout_s:.0f}s of starting"

    async def stop(self) -> None:
        async with self.engine._lock:
            await self.engine._stop(forget=False)
