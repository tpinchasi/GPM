"""The checks a `pytorch` build's repository is held to (D216 (3), D217, D236).

Pure: given a repository's file list with sizes and the text of its JSON files — read by the
caller, never fetched here — it decides the task from the repository's own classes, refuses
anything that could make a machine run code or load a quantiser, chooses the files a machine
would fetch, and sums their size. The pool runs it when a build is added; the machine runs it
before it fetches the weights, and `check_tree` on the files it fetched before it loads them.

This file is in both packages, the pool's and the agent's, byte for byte (the two depend on
neither; a test holds them equal), as are what each task is, `pytorch_tasks.json`, and what its
libraries ship, `pytorch_classes.json` (written by `tools/pytorch-classes` from the locked
versions, never by hand: D236) — each read as the package's own resource, so it is found inside
the archive the agent ships in too. A refusal
is said in fixed words: nothing read from the repository is echoed but a class name or a path
that matches a plain pattern.

A build that says `quantized: int8` (D292) holds some of its linear layers' weights in GPM's own
8-bit format inside ordinary safetensors files — no quantiser's settings, no other file type:
`int8_layout` reads one file's header for them, and `check_quantized` holds the build's word to
its files, before its weights move and again on the machine.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

TASKS_NAME = "pytorch_tasks.json"
#: The index a modular pipeline's repository has in place of model_index.json (D239).
MODULAR_INDEX = "modular_model_index.json"
CLASSES_NAME = "pytorch_classes.json"

#: The fields of a JSON file that name a class (D216 (3)), wherever in the file they are.
CLASS_FIELDS = ("_class_name", "architectures", "tokenizer_class", "processor_class",
                "image_processor_type", "feature_extractor_type", "video_processor_type")
#: Keys that are refused in any JSON file: code a library would import from the repository, and
#: a quantiser's settings, which would load a quantiser's own library.
REFUSED_KEYS = ("auto_map", "quantization_config")
#: Files that load by unpickling — code — or are code. Never fetched; a repository holding a
#: `.py` file is refused outright.
PICKLE_SUFFIXES = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")
CODE_SUFFIXES = (".py", ".pyc")
#: Weights in another framework's format: never fetched, and no stand-in for safetensors.
OTHER_WEIGHTS = (".msgpack", ".onnx", ".onnx_data", ".h5", ".gguf")
#: The precision variants a build may name (D216 (2)).
VARIANTS = ("fp16",)
#: The quantized forms a build may name (D292): GPM's own 8-bit linear layers, `int8`.
QUANTIZED = ("int8",)
#: The precisions a quantized build may load in: its 8-bit weights become one of these as each layer runs.
QUANTIZED_PRECISIONS = ("bfloat16", "float16")

#: Never a class a build may name, whatever the libraries export: the generic loaders, which resolve
#: a class from the repository's own words (D216 (3)).
NEVER = re.compile(r"^(DiffusionPipeline|Auto(?!encoder)[A-Za-z0-9_]*|pipeline)$")
#: A class name shown in a refusal: an identifier, nothing else.
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,99}$")
#: A path shown in a refusal: plain characters only.
_PLAIN_PATH = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._/-]{0,199}$")
#: An include pattern shown in a refusal.
_PLAIN_PATTERN = re.compile(r"^[A-Za-z0-9_*?][A-Za-z0-9._/*?-]{0,199}$")
#: A weights file of a variant, as diffusers names them: `name.fp16.safetensors`, or a shard of
#: one, `name.fp16-00001-of-00002.safetensors`. A file with no variant has no dot in its stem.
_VARIANT_FILE = re.compile(r"^[^.]+\.(?P<variant>[A-Za-z0-9_]+)(?:-\d{5}-of-\d{5})?\.safetensors$")
#: A shards' index: `name.safetensors.index.json`, or a variant's, `name.safetensors.index.fp16.json`.
_INDEX_FILE = re.compile(r"^[^.]+\.safetensors\.index(?:\.(?P<variant>[A-Za-z0-9_]+))?\.json$")
#: The deepest a JSON file the check reads may nest; the pipelines' own files nest a few levels.
MAX_DEPTH = 64
#: The most one JSON file may hold. A tokenizer is the largest a pipeline carries: Wan 2.2's text
#: encoder (UMT5) has one of 16.8 MB, past the 16 MiB this once was; Gemma's is about 33 MB.
MAX_JSON_BYTES = 64 * 2**20
#: The most the JSON files the check reads may hold together: each is held in memory while it
#: runs, so many files near the bound would otherwise be gigabytes before anything is refused.
MAX_JSON_TOTAL_BYTES = 256 * 2**20


class Refused(ValueError):
    """The repository cannot be a `pytorch` build, in fixed words."""


@dataclasses.dataclass(frozen=True)
class Checked:
    """What a repository's check found: the task and top-level class, the files a machine would
    fetch, and their size."""

    task: str
    class_name: str
    files: tuple[str, ...]
    size_bytes: int
    #: Of `size_bytes`, the text encoders' files — for a pipeline the task may load in turns (D235),
    #: else 0.
    encoder_bytes: int = 0
    #: The components those files are in, by folder.
    encoders: tuple[str, ...] = ()
    #: The (library, class) pairs model_index.json names for its components — what the machine's
    #: server is told it may load for this build, and nothing more (D236).
    components: tuple[tuple[str, str], ...] = ()
    #: Each chosen file and its size, so what it takes loaded can be counted file by file (D238).
    file_sizes: tuple[tuple[str, int], ...] = ()
    #: For a modular pipeline (D239): the blocks it is built from, the steps left out because they
    #: need a component from another repository, and each component kept — its library, class and
    #: folder. None for a pipeline of model_index.json.
    modular: Optional[dict[str, Any]] = dataclasses.field(default=None, compare=False)
    #: For a text-to-video pipeline whose family also starts a clip from a picture (D282): the
    #: pipeline built from the loaded build for such a clip, where its files are of a model that
    #: takes one. None for every other build.
    picture_pipeline: Optional[str] = None
    #: For a text-to-video pipeline whose own call starts a clip from a picture or from none (D297):
    #: whether its files are of a model that takes one. False for every other build.
    optional_picture: bool = False


def _resource(name: str) -> Any:
    from importlib import resources

    return json.loads(resources.files(__package__).joinpath(name).read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def library() -> dict[str, Any]:
    """What the engine's libraries ship, as `tools/pytorch-classes` wrote it (D236)."""
    return _resource(CLASSES_NAME)


@lru_cache(maxsize=1)
def tasks() -> dict[str, dict[str, Any]]:
    """Each task's library, roles, predict shape and the pipelines it may load in turns — and,
    from what its libraries ship (D236), the pipelines and classes it accepts and the files it
    fetches: its own patterns and the files the libraries' tokenizers read. A task its library
    registers no pipelines for (`text-to-video`: diffusers keeps no registry of video pipelines)
    names its own, each a decision (D262); a name the library does not ship loads nothing. A task
    whose library's registry is recorded rather than taken (`text-to-audio`, whose registry holds a
    pipeline that speaks: D347) names its own too, and takes only those its registry holds.
    Its modular pipelines are the library's — narrowed, where the task names its own
    (`speech_driven`, D338; `modular_clips`, D390), to those it names."""
    shipped = library()
    found = {}
    for name, spec in _resource(TASKS_NAME)["tasks"].items():
        registry = shipped["tasks"].get(name, {})
        pipelines = registry["pipelines"] if "pipelines" in registry else spec.get("pipelines", ())
        if "registry" in registry:
            pipelines = [pipeline for pipeline in pipelines or () if pipeline in registry["registry"]]
        modular = dict(registry.get("modular", {}))
        if "speech_driven" in spec or "modular_clips" in spec:
            spoken = (spec.get("speech_driven") or {}).get("pipelines") or {}
            clips = (spec.get("modular_clips") or {}).get("pipelines") or {}
            modular = {key: value if key in spoken else _of_workflows(value, clips[key])
                       for key, value in modular.items()
                       if key in spoken or key in clips and _has_workflows(value, clips[key])}
        found[name] = {**spec, "pipelines": list(pipelines or ()),
                       "modular": modular,
                       "classes": {lib: list(names) for lib, names in shipped["classes"].items()},
                       "files": [*spec["files"], *shipped["tokenizer_files"]]}
    return found


def _has_workflows(registered: Mapping[str, Any], rule: Mapping[str, Any]) -> bool:
    return set(rule["workflows"].values()) <= set(registered.get("workflows") or {})


def _of_workflows(registered: Mapping[str, Any], rule: Mapping[str, Any]) -> dict[str, Any]:
    """A modular clip's pipeline (D390) as its registry describes it, with the steps of the workflows
    its task runs it by alone, each once: a component only another workflow needs is then no
    component of its builds — never required, never fetched."""
    steps: dict[str, dict[str, Any]] = {}
    for workflow in rule["workflows"].values():
        for step in registered["workflows"][workflow]["steps"]:
            known = steps.setdefault(step["name"], {"name": step["name"], "components": []})
            known["components"] = sorted({*known["components"], *step["components"]})
    return {**registered, "steps": list(steps.values())}


def task_names() -> tuple[str, ...]:
    return tuple(tasks())


def _networks(spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """A task's networks, each from a package a locked set pins (S29 (c), D360, D363), by name."""
    return {name: network for name, network in (spec.get("networks") or {}).items() if isinstance(network, dict)}


def tolerates_code(task: str) -> bool:
    """Whether a repository holding Python files may still be a build of `task`: only a task of
    networks (D360, D386), whose builds fetch their config and weights alone — or their weights
    alone — never a `.py` file, and whose server reads no code from a build's folder."""
    return bool(_networks(tasks().get(task) or {}))


def modular_clip(task: str, class_name: str) -> Optional[dict[str, Any]]:
    """What the task says of a modular pipeline that makes a clip with its sound (D390) — its
    workflows, its steps' halves and what it can draw — or None for any other."""
    spec = tasks().get(task) or {}
    found = ((spec.get("modular_clips") or {}).get("pipelines") or {}).get(class_name)
    return dict(found) if isinstance(found, dict) and class_name in spec["modular"] else None


def may_hold_code(task: str, files: Iterable[str]) -> bool:
    """Whether a repository holding Python files is one to read further before it is refused: one of
    a task that tolerates them (`tolerates_code`), or one whose modular index may name a pipeline of
    the task's `modular_clips` (D390), whose check says which folders the code may lie in. No `.py`
    file is ever fetched either way."""
    return tolerates_code(task) or (MODULAR_INDEX in files and "modular_clips" in (tasks().get(task) or {}))


def weights_only(network: Mapping[str, Any]) -> bool:
    """Whether a network's build is its weights alone (D386): its package builds it with fixed
    settings, so no config is fetched. Its repository's config.json is read by the
    check as data, to tell the network by its `architectures`, and never fetched."""
    return "config" in network and network["config"] is None


def texts_in_memory(task: str) -> bool:
    """Whether the JSON files a build's check reads are read into memory alone, never written to the
    build's folder (D386): for a task whose networks are their weights alone, whose folder holds
    nothing but the weights — its repository's config.json, `auto_map` and all, never on the machine."""
    networks = _networks(tasks().get(task) or {})
    return bool(networks) and all(weights_only(network) for network in networks.values())


def tensor_layout(header: bytes | str) -> Optional[tuple[int, str]]:
    """A safetensors file's tensors, by name and shape alone (their types aside: a network's weights
    may be published in float16 or float32): how many, and the sha256 of their sorted list as JSON
    (`[["name", [shape]], …]`, no spaces) — what a network's `layout` on the task says (D386). None
    where the header is not one this reads."""
    try:
        parsed = json.loads(header)
    except (ValueError, UnicodeDecodeError, RecursionError):
        return None
    if not isinstance(parsed, dict) or len(parsed) > MAX_TENSORS + 1:
        return None
    tensors = []
    for name, entry in parsed.items():
        if name == "__metadata__":
            continue
        shape = entry.get("shape") if isinstance(entry, dict) else None
        if not isinstance(shape, list) or not all(isinstance(n, int) and not isinstance(n, bool) for n in shape):
            return None
        tensors.append((name, shape))
    listed = json.dumps(sorted(tensors), separators=(",", ":"))
    return len(tensors), hashlib.sha256(listed.encode()).hexdigest()


def check_layout(task: str, class_name: str, path: str, header: Optional[bytes | str], *, every_read: bool) -> None:
    """A network's weights file held to the tensors the network has (D386), where its task says
    them (`layout`: their count and `tensor_layout`'s digest): a file of another layout — a variant
    of the network built otherwise — is refused by name. Before the weights move, a header the hub
    did not give is let through; on the machine (`every_read`) it refuses the build. Nothing for a
    file or a network the task says no layout of."""
    network = _networks(tasks().get(task) or {}).get(class_name)
    expected = network.get("layout") if isinstance(network, dict) else None
    if not isinstance(expected, dict) or path not in (network.get("weights") or ()):
        return
    if header is None:
        if every_read:
            raise Refused(f"{shown(path, _PLAIN_PATH)}'s header could not be read, so its tensors could not be held "
                          f"to the network {class_name}'s")
        return
    found = tensor_layout(header)
    if found != (expected["tensors"], expected["sha256"]):
        held = f"it holds {found[0]}" if found is not None else "its header is not one the check reads"
        raise Refused(f"{shown(path, _PLAIN_PATH)} is not the network {class_name}'s: its tensors are not the "
                      f"{expected['tensors']} the network has, by name and shape ({held}) — a variant of another "
                      "layout is another network")


def network_marks(task: str, class_name: str) -> bool:
    """Whether a network re-synthesises the voice, so its every answer carries the speech watermark
    (D266; D349's question 15) — as the task's own list says of it, decided at its admission."""
    return bool(_networks(tasks().get(task) or {}).get(class_name, {}).get("resynthesises"))


def shown(text: Any, pattern: re.Pattern[str] = _IDENTIFIER) -> str:
    """`text` where it matches a plain pattern, else words that say one was not shown."""
    return text if isinstance(text, str) and pattern.match(text) else "(a name not shown)"


def widens(pattern: str) -> bool:
    """Whether an `include` pattern names files a `pytorch` build never fetches: pickles and
    code. Such a pattern could only widen the task's files, which nothing may (D216 (3))."""
    lowered = pattern.lower().rstrip("*")
    return lowered.endswith(PICKLE_SUFFIXES + CODE_SUFFIXES)


def check_repository(task: str, files: Mapping[str, int], json_texts: Mapping[str, str | bytes], *,
                     variant: Optional[str] = None, include: Optional[list[str]] = None,
                     repository: Optional[str] = None) -> Checked:
    """Hold one repository to the task's rules and choose what a machine fetches.

    `files` maps each file's path in the repository to its size in bytes; `json_texts` the text of
    JSON files, by path — every JSON file among the chosen ones must be there, as the machine
    reads every JSON file it fetched. `repository` is the build's own hub repository, which tells
    a modular pipeline's own components from another's (D239). Raises `Refused` saying why."""
    if task not in tasks():
        raise Refused("the task is not on the engine's list")
    if variant is not None and variant not in VARIANTS:
        raise Refused("the variant is not one the engine takes (fp16)")
    spec = tasks()[task]
    _paths_are_plain(files)
    code = [path for path in files if path.lower().endswith(CODE_SUFFIXES)]
    beside = bool(code) and _a_modular_clips_repository(task, files, json_texts)
    if code and not beside and not _a_networks_repository(task, files, json_texts):
        raise Refused("the repository holds Python code (a .py file); a pytorch build runs none")
    found, class_name = task_of(files, json_texts)
    if found != task:
        raise Refused(f"the repository's classes are of the task {found}, not {task}")
    if class_name in _networks(spec):
        return _check_network(task, spec, class_name, files, json_texts, variant, include)
    if class_name in _package_models(spec):
        return _check_package(task, spec, class_name, files, json_texts, variant, include)
    modular = None
    index_name = _index_name(files, json_texts)
    if index_name == "model_index.json":
        index = _read(json_texts, index_name)
        components = _components(index, spec, task)
    elif index_name == MODULAR_INDEX:
        index = _read(json_texts, index_name)
        components, modular = _modular_components(index, spec, task, repository, variant)
        if beside and any("/" not in path or path.split("/", 1)[0] in components for path in code):
            # Tolerated only in folders of no component of the build's (D390), which nothing fetches.
            raise Refused("the repository holds Python code (a .py file) beside the build's own files; a pytorch "
                          "build runs none")
    else:
        raise Refused("the check reads a pipeline's repository (model_index.json or modular_model_index.json) only")
    heard = ((spec.get("sound") or {}).get("pipelines") or {}).get(class_name) if modular is None else None
    missing = [name for name in (heard or {}).get("components", ()) if name not in components]
    if missing:
        # A pipeline that makes sound with components its library holds optional (D297).
        raise Refused(f"the pipeline makes a clip's sound with its {', '.join(missing)}, which model_index.json "
                      "leaves out")

    # What the task takes: the files of the folders model_index.json names, by the task's
    # patterns, of the build's variant — then narrowed by `include`, which never adds one.
    taken: dict[str, int] = {}
    for path, size in files.items():
        folder, _, name = path.rpartition("/")
        top = path.split("/", 1)[0]
        if path != index_name and (not folder or top not in components):
            continue  # a file of no component: a single-file checkpoint, a picture, documentation
        if not any(fnmatch.fnmatchcase(name, pattern) for pattern in spec["files"]):
            continue
        if (name.endswith(".safetensors") or _INDEX_FILE.match(name)) and _variant_of(name) != variant:
            continue
        if name == "adapter_config.json":
            # An adapter's settings name the repository or path of a model to load beneath it.
            raise Refused(f"the component {shown(top)} holds an adapter's configuration; a pytorch build "
                          "loads no other repository")
        taken[path] = int(size)
    chosen = {path: size for path, size in taken.items()
              if include is None or any(fnmatch.fnmatchcase(path, p) for p in include)}
    for pattern in include or []:
        if not any(fnmatch.fnmatchcase(path, pattern) for path in chosen):
            raise Refused(f"the include pattern {shown(pattern, _PLAIN_PATTERN)} matches no file the task fetches")
    if index_name not in chosen:
        raise Refused(f"the files chosen leave out {index_name}")
    for component in sorted(components):
        _component_has_its_files(component, files, chosen, variant)
    for path in sorted(set(taken) - set(chosen)):
        if not path.endswith(".safetensors"):
            raise Refused(f"the include leaves out {shown(path, _PLAIN_PATH)}, which its component needs")

    for path in sorted(p for p in chosen if p.endswith(".json")):
        parsed = _read(json_texts, path)
        _check_classes(parsed, path)
        if _INDEX_FILE.match(path.rsplit("/", 1)[-1]):
            _shards_are_chosen(path, parsed, chosen)
    turns = spec.get("in_turns") or {}
    encoders: tuple[str, ...] = ()
    if class_name in turns.get("pipelines", ()):
        encoders = tuple(sorted(key for key, value in index.items()
                                if key in components and isinstance(value, list) and len(value) == 2
                                and value[1] in turns.get("encoders", ())))
    clip = modular_clip(task, class_name) if modular is not None else None
    if clip is not None:
        encoders = _text_half(spec["modular"][class_name]["steps"], clip["text_steps"], modular["components"])
    encoder_bytes = sum(size for path, size in chosen.items() if path.split("/", 1)[0] in encoders)
    if modular is not None:
        pairs = tuple(sorted({(library, name) for library, name, _ in modular["components"].values()}))
    else:
        pairs = tuple(sorted({(value[0], value[1]) for key, value in index.items()
                              if key in components and isinstance(value, list) and len(value) == 2}))
    return Checked(task=task, class_name=class_name, files=tuple(sorted(chosen)), size_bytes=sum(chosen.values()),
                   encoder_bytes=encoder_bytes, encoders=encoders, components=pairs,
                   file_sizes=tuple(sorted(chosen.items())), modular=modular,
                   picture_pipeline=None if modular is not None else _picture_pipeline(
                       spec, class_name, index, components, chosen, json_texts),
                   optional_picture=("picture" in clip["workflows"] if clip is not None else
                                     modular is None and _optional_picture(
                                         spec, class_name, index, components, chosen, json_texts)))


def _text_half(steps: list[dict[str, Any]], text_steps: list[str],
               components: Mapping[str, list[str]]) -> tuple[str, ...]:
    """The folders of the components a modular clip's text steps alone need (D390): the half loaded
    for the prompt and freed before drawing. A step of a workflow is named by its place in the
    blocks (`denoise.prepare_latents`), told by its first part."""
    text: set[str] = set()
    drawing: set[str] = set()
    for step in steps:
        (text if step["name"].split(".", 1)[0] in text_steps else drawing).update(step["components"])
    return tuple(sorted({components[name][2] for name in text - drawing if name in components}))


def _index_name(files: Mapping[str, int], json_texts: Mapping[str, str | bytes]) -> Optional[str]:
    """The index a pipeline's repository is read by: model_index.json, or the modular one where there
    is no other — or where model_index.json names a pipeline that is modular alone (D390): a
    repository may hold both, the same words in each."""
    if "model_index.json" in files and MODULAR_INDEX in files:
        index = _read(json_texts, "model_index.json")
        name = index.get("_class_name") if isinstance(index, dict) else None
        if isinstance(name, str) and any(name in spec["modular"] and name not in spec["pipelines"]
                                         for spec in tasks().values()):
            return MODULAR_INDEX
    return next((name for name in ("model_index.json", MODULAR_INDEX) if name in files), None)


def _a_modular_clips_repository(task: str, files: Mapping[str, int], json_texts: Mapping[str, str | bytes]) -> bool:
    """Whether a repository is a build of a modular pipeline on the task's `modular_clips` (D390),
    whose repository may hold its makers' code in folders of no component of the build's."""
    try:
        found, class_name = task_of(files, json_texts)
    except Refused:
        return False
    return found == task and modular_clip(task, class_name) is not None


def _picture_pipeline(spec: dict[str, Any], class_name: str, index: dict[str, Any], components: set[str],
                      chosen: Mapping[str, int], json_texts: Mapping[str, str | bytes]) -> Optional[str]:
    """The pipeline that starts a clip from a picture, built from this build once loaded (D282) —
    where the task's `start_picture.built_from` names its pipeline and its files say each setting
    that list asks. None otherwise."""
    rule = ((spec.get("start_picture") or {}).get("built_from") or {}).get("pipelines", {}).get(class_name)
    if not rule or not _settings_hold(rule, index, components, chosen, json_texts):
        return None
    return rule["pipeline"]


def _optional_picture(spec: dict[str, Any], class_name: str, index: dict[str, Any], components: set[str],
                      chosen: Mapping[str, int], json_texts: Mapping[str, str | bytes]) -> bool:
    """Whether a build's own pipeline starts a clip from a picture or from none (D297): the task's
    `start_picture.optional` names it and its files say each setting that list asks."""
    rule = ((spec.get("start_picture") or {}).get("optional") or {}).get("pipelines", {}).get(class_name)
    return bool(rule) and _settings_hold(rule, index, components, chosen, json_texts)


def _settings_hold(rule: dict[str, Any], index: dict[str, Any], components: set[str], chosen: Mapping[str, int],
                   json_texts: Mapping[str, str | bytes]) -> bool:
    """Whether a build's files say each setting a `start_picture` rule asks (D282, D297): in
    model_index.json (`index`), and in each named component's config.json (`configs`), which must
    be among the files chosen. A setting a file leaves out is read as null."""
    if any(index.get(key) != value for key, value in rule.get("index", {}).items()):
        return False
    for component, settings in rule.get("configs", {}).items():
        path = f"{component}/config.json"
        if component not in components or path not in chosen:
            return False
        config = _read(json_texts, path)
        if not isinstance(config, dict) or any(config.get(key) != value for key, value in settings.items()):
            return False
    return True


# --- what weights take loaded (D238) ---

#: The bytes one element of each safetensors type takes.
_ELEMENT_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "I16": 2, "U16": 2, "F16": 2,
                  "BF16": 2, "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8}
#: The floating types: the libraries load these in the build's precision.
_FLOATING = frozenset({"F8_E4M3", "F8_E5M2", "F16", "BF16", "F32", "F64"})
#: The bytes an element takes in each precision a build may name.
PRECISION_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4}
#: The longest header read. A real header is kilobytes to a few megabytes; a file whose header is
#: longer counts at its stored size.
MAX_HEADER_BYTES = 16 * 2**20
#: The most tensors one header is read for.
MAX_TENSORS = 1_000_000


def stored_bound(stored: int, dtype: str) -> int:
    """What a file whose header was not read may take loaded, at the most: its stored size, or
    twice it for a build loaded in float32, whose half-precision files widen."""
    return stored * (2 if PRECISION_BYTES.get(dtype, 2) > 2 else 1)


def header_length(first: bytes) -> Optional[int]:
    """The length of a safetensors file's JSON header, from its first eight bytes — None where it
    is not one this reads."""
    if len(first) != 8:
        return None
    length = int.from_bytes(first, "little")
    return length if 0 < length <= MAX_HEADER_BYTES else None


def loaded_bytes(header: bytes | str, dtype: str) -> Optional[int]:
    """What a safetensors file's tensors take loaded in a build's precision (D238): each floating
    tensor at that precision, as the libraries cast it, every other at its own type — so a file
    stored in float32 and loaded in bfloat16 counts half its size. The modules a library keeps in
    float32 whatever the precision (`_keep_in_fp32_modules`: T5's feed-forward output in float16,
    a few norms) are counted at the precision too, within D207's working space — as is an 8-bit
    weight's scale (D292), held in float32: two bytes a row under, a few MB for a model of billions
    of weights. An 8-bit weight counts a byte an element, as it is held. None where the header is
    not one this reads: the caller then counts the file as `stored_bound` says."""
    if dtype not in PRECISION_BYTES:
        return None
    try:
        parsed = json.loads(header)
    except (ValueError, UnicodeDecodeError, RecursionError):
        return None
    if not isinstance(parsed, dict) or len(parsed) > MAX_TENSORS:
        return None
    total = 0
    for name, tensor in parsed.items():
        if name == "__metadata__":
            continue
        if not isinstance(tensor, dict):
            return None
        kind, shape = tensor.get("dtype"), tensor.get("shape")
        if kind not in _ELEMENT_BYTES or not isinstance(shape, list) or len(shape) > 16:
            return None
        elements = 1
        for size in shape:
            if type(size) is not int or size < 0:
                return None
            elements *= size
        total += elements * (PRECISION_BYTES[dtype] if kind in _FLOATING else _ELEMENT_BYTES[kind])
    return total


# --- 8-bit weights (D292) ---

#: An 8-bit weight's name ends so, and its scale's is the weight's and `_scale`: `X.weight`, `X.weight_scale`.
WEIGHT_SUFFIX = ".weight"
SCALE_SUFFIX = "_scale"


def int8_layout(header: bytes | str) -> Optional[int]:
    """How many 8-bit weights one safetensors file holds in GPM's format (D292): a tensor named
    `X.weight` of type I8, two-dimensional, with `X.weight_scale` in the same file — float32, one
    value a row of the weight. None where the header is not one this reads; nothing else in the
    file is looked at (another I8 tensor is loaded as the library loads it). Raises `Refused`, in
    fixed words, where an I8 weight is not two-dimensional or its scale is missing or not that shape."""
    try:
        parsed = json.loads(header)
    except (ValueError, UnicodeDecodeError, RecursionError):
        return None
    if not isinstance(parsed, dict) or len(parsed) > MAX_TENSORS:
        return None
    found = 0
    for name, tensor in parsed.items():
        if name == "__metadata__" or not isinstance(tensor, dict):
            continue
        if tensor.get("dtype") != "I8" or not isinstance(name, str) or not name.endswith(WEIGHT_SUFFIX):
            continue
        shape = tensor.get("shape")
        if not (isinstance(shape, list) and len(shape) == 2 and all(type(n) is int and n > 0 for n in shape)):
            raise Refused(f"the 8-bit weight {shown(name, _PLAIN_PATH)} is not two-dimensional")
        scale = parsed.get(name + SCALE_SUFFIX)
        if not isinstance(scale, dict):
            raise Refused(f"the 8-bit weight {shown(name, _PLAIN_PATH)} has no scale beside it in its file")
        if scale.get("dtype") != "F32" or scale.get("shape") != [shape[0]]:
            raise Refused(f"the scale of the 8-bit weight {shown(name, _PLAIN_PATH)} is not float32 with one value a row")
        found += 1
    return found


def check_quantized(quantized: Optional[str], layouts: Mapping[str, Optional[int]], *, every_read: bool,
                    modular: bool = False) -> None:
    """Whether a build's `quantized` agrees with its files (D292), from each weights file's
    `int8_layout` by path: a build that does not say `int8` holds no 8-bit weight; one that says it
    holds at least one, and is a pipeline of `model_index.json` — a modular pipeline's (D239) is
    loaded by the library's own blocks, which take no 8-bit layer. Before its weights move, a file
    whose header the hub did not give is not counted against it; on the machine (`every_read`),
    such a file refuses a quantized build, whose 8-bit weights could not all be checked. Raises
    `Refused` saying why."""
    if quantized is not None and quantized not in QUANTIZED:
        raise Refused("the build's quantized form is not one the engine takes (int8)")
    if quantized is not None and modular:
        raise Refused("its catalog entry says `quantized: int8`, and a modular pipeline's build takes no 8-bit layers")
    eight_bit = sum(count for count in layouts.values() if count)
    if quantized is None:
        if eight_bit:
            raise Refused("its files hold 8-bit weights (I8 tensors with their scales), and its catalog entry does not "
                          "say `quantized: int8`")
        return
    unread = sorted(path for path, count in layouts.items() if count is None)
    if unread and every_read:
        raise Refused(f"the header of {shown(unread[0], _PLAIN_PATH)} could not be read, so its 8-bit weights could "
                      "not be checked")
    if not unread and not eight_bit:
        raise Refused("its catalog entry says `quantized: int8`, and none of its files holds an 8-bit weight")


def speech_driven(task: str, class_name: str) -> Optional[dict[str, Any]]:
    """What the task says of a pipeline whose clip follows a speech track (D338) — its
    rate and the frames it draws at a time — or None for any other."""
    spec = (tasks().get(task) or {}).get("speech_driven") or {}
    found = (spec.get("pipelines") or {}).get(class_name)
    return dict(found) if isinstance(found, dict) else None


#: Files a machine writes beside a build's own and never reads as part of it: the agent's markers.
OWN_PREFIX = ".gpm-"
#: What a system writes into a folder its owner looks at, which no library reads (macOS's Finder).
OS_LITTER = (".DS_Store",)


def check_tree(task: str, root: Path, *, variant: Optional[str] = None,
               include: Optional[list[str]] = None, repository: Optional[str] = None) -> Checked:
    """Hold the files fetched to `root` to the task's rules again, on the machine, before they are
    loaded (D216 (3)): every file is listed — a link, a `.py` or a pickle refused wherever it is —
    **every** JSON file is read, and the tree must be exactly the files `check_repository` would
    choose of it, nothing beside them. The agent's own markers (`.gpm-*`) are not the build's, nor
    the files a system writes into a folder looked at (`OS_LITTER`), which nothing loads."""
    root = Path(root)
    files: dict[str, int] = {}
    texts: dict[str, bytes] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if (path.name.startswith(OWN_PREFIX) and "/" not in relative) or (path.name in OS_LITTER and path.is_file()
                                                                          and not path.is_symlink()):
            continue
        if path.is_symlink():
            raise Refused(f"{shown(relative, _PLAIN_PATH)} is a link; a build's files are plain files")
        if path.is_dir():
            continue
        if not path.is_file():
            raise Refused(f"{shown(relative, _PLAIN_PATH)} is not a plain file")
        lowered = relative.lower()
        if lowered.endswith(CODE_SUFFIXES):
            raise Refused("the build's files hold Python code (a .py file); a pytorch build runs none")
        if lowered.endswith(PICKLE_SUFFIXES):
            raise Refused(f"{shown(relative, _PLAIN_PATH)} loads by unpickling; a pytorch build loads safetensors")
        size = path.stat().st_size
        files[relative] = size
        if lowered.endswith(".json"):
            if size > MAX_JSON_BYTES:
                raise Refused(f"{shown(relative, _PLAIN_PATH)} is larger than a JSON file the check reads")
            if sum(len(text) for text in texts.values()) + size > MAX_JSON_TOTAL_BYTES:
                raise Refused(f"the build's JSON files hold more than the check reads ({MAX_JSON_TOTAL_BYTES:,} bytes)")
            texts[relative] = path.read_bytes()
    alone = _weights_alone(task, files)
    if alone is not None:
        # A network's weights alone (D386): the hub's listing was told by its config.json, which
        # was never fetched; on the machine the tree is held to be exactly that network's weights.
        checked = _check_network(task, tasks()[task], alone, files, texts, variant, include)
    else:
        checked = check_repository(task, files, texts, variant=variant, include=include, repository=repository)
    extra = sorted(set(files) - set(checked.files))
    if extra:
        raise Refused(f"{shown(extra[0], _PLAIN_PATH)} is not one of the files the task fetches")
    return checked


def _weights_alone(task: str, files: Mapping[str, int]) -> Optional[str]:
    """The network a build's fetched tree is of where that network's build is its weights alone
    (D386) — the tree holds no config.json or index, and exactly one such network of the task has
    its every weights file there — else None, and the tree is checked as any other."""
    spec = tasks().get(task) or {}
    if "config.json" in files or "model_index.json" in files or MODULAR_INDEX in files:
        return None
    found = [name for name, network in _networks(spec).items()
             if weights_only(network) and set(network["weights"]) <= set(files)]
    if len(found) > 1:
        raise Refused("the build's files are the weights of more than one of the task's networks")
    return found[0] if found else None


def task_of(files: Mapping[str, int], json_texts: Mapping[str, str | bytes]) -> tuple[str, str]:
    """The task a repository's own classes say, and the class that says it: a pipeline's
    `_class_name` in model_index.json, else a model's `architectures` in config.json — each
    looked for on every task's list."""
    index_name = _index_name(files, json_texts)
    if index_name == "model_index.json":
        index = _read(json_texts, "model_index.json")
        name = index.get("_class_name") if isinstance(index, dict) else None
        if not isinstance(name, str):
            # A list here is how a community pipeline is fetched and imported from the hub.
            raise Refused("model_index.json's _class_name is not one class name")
        for task, spec in tasks().items():
            if name in spec["pipelines"] and not NEVER.match(name):
                return task, name
        raise Refused(f"the pipeline {shown(name)} is on no task's list")
    if index_name == MODULAR_INDEX:
        index = _read(json_texts, MODULAR_INDEX)
        name = index.get("_class_name") if isinstance(index, dict) else None
        if not isinstance(name, str):
            raise Refused(f"{MODULAR_INDEX}'s _class_name is not one class name")
        for task, spec in tasks().items():
            if name in spec["modular"] and not NEVER.match(name):
                return task, name
        raise Refused(f"the modular pipeline {shown(name)} is on no task's list")
    if "config.json" in files:
        config = _read(json_texts, "config.json")
        # A model package's own repository (S24, D265): its config.json names the package's
        # architecture in a field of its own, one string.
        architecture = config.get("architecture") if isinstance(config, dict) else None
        if isinstance(architecture, str):
            for task, spec in tasks().items():
                package = (spec.get("packages") or {}).get(architecture)
                if isinstance(package, dict):
                    return task, package["model"]
        # A network of the task's (D360): its config.json names no class,
        # and is told by the settings objects the task says it holds — or, for a network whose
        # build is its weights alone (D386), by its `architectures` naming it, read as data.
        named = config.get("architectures") if isinstance(config, dict) else None
        for task, spec in tasks().items():
            for name, network in _networks(spec).items():
                if weights_only(network):
                    if isinstance(named, list) and network.get("architecture") in named:
                        return task, name
                elif isinstance(config, dict) and all(isinstance(config.get(key), dict)
                                                      for key in network.get("recognised_by") or ("",)):
                    return task, name
        names = config.get("architectures") if isinstance(config, dict) else None
        for name in names if isinstance(names, list) else []:
            for task, spec in tasks().items():
                if isinstance(name, str) and name in spec["models"]:
                    return task, name
        raise Refused("config.json names no model class on any task's list")
    raise Refused("the repository has neither model_index.json nor config.json, so no task can be read from it")


def _paths_are_plain(files: Mapping[str, int]) -> None:
    for path in files:
        if not isinstance(path, str) or any(part in ("", ".", "..") or "\\" in part or "\0" in part
                                            for part in path.split("/")):
            raise Refused("the repository's listing holds a path a machine would not write")


def _read(json_texts: Mapping[str, str | bytes], path: str) -> Any:
    """One JSON file, parsed strictly: a key named twice is refused, since two readers could
    each take a different one."""
    text = json_texts.get(path)
    if text is None:
        raise Refused(f"{shown(path, _PLAIN_PATH)} was not read; every JSON file a machine fetches is checked")
    if len(text.encode() if isinstance(text, str) else text) > MAX_JSON_BYTES:
        raise Refused(f"{shown(path, _PLAIN_PATH)} is larger than a JSON file the check reads")

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        keys = [k for k, _ in pairs]
        if len(set(keys)) != len(keys):
            raise Refused(f"{shown(path, _PLAIN_PATH)} names a key twice")
        return dict(pairs)

    try:
        return json.loads(text, object_pairs_hook=unique)
    except Refused:
        raise
    except (ValueError, RecursionError):
        raise Refused(f"{shown(path, _PLAIN_PATH)} is not JSON the check can read") from None


def _components(index: dict[str, Any], spec: dict[str, Any], task: str) -> set[str]:
    """The folders model_index.json names as components, each (library, class) on the task's
    list. An optional component left out is `[null, null]`."""
    found = set()
    for key, value in index.items():
        if key.startswith("_") or not isinstance(value, list) or len(value) != 2:
            continue
        library, name = value
        if library is None and name is None:
            continue
        if not isinstance(library, str) or not isinstance(name, str):
            raise Refused(f"model_index.json names the component {shown(key)} by an incomplete pair")
        if name not in spec["classes"].get(library, ()) or NEVER.match(name):
            raise Refused(f"the component class {shown(name)} of the library {shown(library)} is not on {task}'s list")
        if not _IDENTIFIER.match(key):
            raise Refused("model_index.json names a component folder that is not a plain name")
        found.add(key)
    return found


def _modular_components(index: Any, spec: dict[str, Any], task: str, repository: Optional[str],
                        variant: Optional[str]) -> tuple[set[str], dict[str, Any]]:
    """A modular pipeline's components (D239): those its index says come from the build's own
    repository — a plain folder of it, a class the libraries ship — are kept; one from another
    repository is left out, never fetched, and so is the one step of the pipeline that needs it,
    where that step only rewrites the prompt and the pipeline, without it, still needs nothing but
    a prompt. Every component a remaining step needs must be one kept or one the library makes
    itself; a kept component no remaining step needs is not fetched. Otherwise the build is
    refused: its own components cannot draw a picture from a prompt."""
    if not isinstance(index, dict):
        raise Refused(f"{MODULAR_INDEX} is not an object")
    registry = spec["modular"][index["_class_name"]]
    if index.get("_blocks_class_name") != registry["blocks"]:
        raise Refused(f"{MODULAR_INDEX} names other blocks than its pipeline is built from")
    if not isinstance(repository, str):
        raise Refused("a modular pipeline's own components are told by its repository, which the check was not told")
    kept: dict[str, list[str]] = {}
    other: set[str] = set()
    for key, value in index.items():
        if key.startswith("_"):
            continue
        if not _IDENTIFIER.match(key):
            raise Refused(f"{MODULAR_INDEX} names a component that is not a plain name")
        if not (isinstance(value, list) and len(value) == 3 and isinstance(value[2], dict)):
            raise Refused(f"{MODULAR_INDEX} names the component {shown(key)} by an incomplete entry")
        library, name, where = value
        if library is None and name is None:
            continue
        source = where.get("pretrained_model_name_or_path")
        if not isinstance(source, str) or source.lower() != repository.lower() or where.get("revision") is not None:
            other.add(key)  # another repository's, or another commit's: never fetched
            continue
        folder, hint = where.get("subfolder"), where.get("type_hint")
        if not isinstance(folder, str) or not _IDENTIFIER.match(folder):
            raise Refused(f"{MODULAR_INDEX} names a component folder that is not a plain name")
        if hint is not None and hint != [library, name]:
            raise Refused(f"{MODULAR_INDEX} names the component {shown(key)} by two classes")
        if where.get("variant") not in (None, variant):
            raise Refused(f"{MODULAR_INDEX} names the component {shown(key)} of another variant than the build's")
        if not isinstance(library, str) or not isinstance(name, str) or name not in spec["classes"].get(library, ()) \
                or NEVER.match(name):
            raise Refused(f"the component class {shown(name)} of the library {shown(library)} is not on {task}'s list")
        kept[key] = [library, name, folder]
    drop = [step for step in registry["steps"] if set(step["components"]) & other]
    for step in drop:
        if set(step.get("gives", ())) != {"prompt"} or not set(step["requires_without"]) <= {"prompt"}:
            raise Refused(f"the step {shown(step['name'])} needs a component from another repository, and the "
                          "pipeline cannot draw from a prompt alone without it")
    if len(drop) > 1:
        raise Refused("more than one step of the pipeline needs a component from another repository")
    needed = {c for step in registry["steps"] if step not in drop for c in step["components"]}
    missing = sorted(needed - set(kept) - set(registry["made"]))
    if missing:
        raise Refused(f"the pipeline needs the component {shown(missing[0])}, which its index does not give from its "
                      "own repository")
    kept = {key: value for key, value in kept.items() if key in needed}
    return ({folder for _, _, folder in kept.values()},
            {"blocks": registry["blocks"], "drop": [step["name"] for step in drop], "components": kept})


def _package_models(spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """A task's model packages by the model class each loads with (S24, D265)."""
    return {p["model"]: p for p in (spec.get("packages") or {}).values() if isinstance(p, dict)}


def _parts(spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The parts a package's build runs around its model, each in a folder of its own (S24, D266,
    D267): the watermark, the Hebrew step."""
    return {name: part for name, part in (spec.get("parts") or {}).items() if isinstance(part, dict)}


def parts_present(task: str, files: tuple[str, ...]) -> tuple[str, ...]:
    """Which of a package build's parts its chosen files hold — a required part always, by its
    check; an optional one where its files were not left out."""
    spec = tasks().get(task) or {}
    return tuple(sorted(name for name, part in _parts(spec).items() if f"{part['folder']}/config.json" in files))


def _missing(weights: str, files: Mapping[str, int], what: str) -> Refused:
    """Why a file `what` loads (the package, or one of its parts) is not among those chosen: a
    pickle in its place — converted once, outside the pool, and published — or left out."""
    stem = weights.rsplit(".", 1)[0]
    folder = weights.rpartition("/")[0]
    if any(p.rsplit(".", 1)[0] == stem and p.lower().endswith(PICKLE_SUFFIXES) for p in files
           if p.rpartition("/")[0] == folder):
        return Refused(f"{what}'s weights {shown(weights, _PLAIN_PATH)} are a pickle in this repository; a pytorch "
                       "build loads safetensors — convert them and publish the converted files")
    return Refused(f"the files chosen leave out {shown(weights, _PLAIN_PATH)}, which {what} loads")


def _check_package(task: str, spec: dict[str, Any], class_name: str, files: Mapping[str, int],
                   json_texts: Mapping[str, str | bytes], variant: Optional[str],
                   include: Optional[list[str]]) -> Checked:
    """A model package's repository (S24, D265): its files at the root, by the task's patterns —
    every JSON file read and held to the rules every build's are, never a `.py` (refused before
    this) — and among them every weights file the package loads, as safetensors; and its parts'
    folders, one level deep, by the same patterns (D266, D267): a required part's config and weights
    always — a build without its watermark is no build — and an optional part whole or not at all,
    so `include` turns it off and never half on. A repository whose package or part weights are a
    pickle is refused: they are converted once, outside the pool, and published to a repository of
    their own. No other folder is ever fetched."""
    package = _package_models(spec)[class_name]
    parts = _parts(spec)
    folders = {part["folder"]: name for name, part in parts.items()}
    if variant is not None:
        raise Refused("a model package's build takes no variant")

    def fetched(path: str) -> bool:
        folder, _, name = path.rpartition("/")
        if folder and folder not in folders:
            return False
        return any(fnmatch.fnmatchcase(name, pattern) for pattern in spec["files"])

    taken = {path: int(size) for path, size in files.items() if fetched(path)}
    chosen = {path: size for path, size in taken.items()
              if include is None or any(fnmatch.fnmatchcase(path, p) for p in include)}
    for pattern in include or []:
        if not any(fnmatch.fnmatchcase(path, pattern) for path in chosen):
            raise Refused(f"the include pattern {shown(pattern, _PLAIN_PATTERN)} matches no file the task fetches")
    for path in sorted(set(taken) - set(chosen)):
        folder = path.rpartition("/")[0]
        if folder and not parts[folders[folder]].get("required"):
            if any(p.startswith(folder + "/") for p in chosen):
                raise Refused(f"the files chosen keep some of the part {shown(folders[folder])} and leave out "
                              f"{shown(path, _PLAIN_PATH)}: a part is taken whole or not at all")
            continue  # an optional part left out whole: off for this build
        if not path.endswith(".safetensors"):
            what = f"the part {shown(folders[folder])}" if folder else "the package"
            raise Refused(f"the include leaves out {shown(path, _PLAIN_PATH)}, which {what} needs")
    for weights in ("config.json", *package["weights"]):
        if weights not in chosen:
            raise _missing(weights, files, "the package")
    for name, part in sorted(parts.items()):
        needed = [f"{part['folder']}/{name}" for name in ("config.json", *part["weights"], *part.get("needs", ()))]
        kept = [path for path in chosen if path.startswith(part["folder"] + "/")]
        if not part.get("required") and not kept:
            continue  # off for this build: none of its files fetched
        for path in needed:
            if path not in chosen:
                raise _missing(path, files, f"the part {shown(name)}")
    if any(_INDEX_FILE.match(path.rsplit("/", 1)[-1]) for path in chosen):
        raise Refused("a model package's build loads its weights files whole; it takes no shards' index")
    for path in sorted(p for p in chosen if p.endswith(".json")):
        _check_classes(_read(json_texts, path), path)
    return Checked(task=task, class_name=class_name,
                   files=tuple(sorted(chosen)), size_bytes=sum(chosen.values()), components=(),
                   file_sizes=tuple(sorted(chosen.items())))


def _a_networks_repository(task: str, files: Mapping[str, int], json_texts: Mapping[str, str | bytes]) -> bool:
    """Whether a repository is a build of one of `task`'s networks (D360) — the
    one kind of build whose repository may hold Python files beside the two it fetches."""
    if not tolerates_code(task):
        return False
    try:
        found, class_name = task_of(files, json_texts)
    except Refused:
        return False
    return found == task and class_name in _networks(tasks()[task])


#: The speech watermark's files (D266), which a network that re-synthesises the voice is fetched
#: with, in its repository's `watermark/` folder (D349's question 15).
WATERMARK_FILES = ("watermark/config.json", "watermark/generator.safetensors")


def _check_network(task: str, spec: dict[str, Any], class_name: str, files: Mapping[str, int],
                   json_texts: Mapping[str, str | bytes], variant: Optional[str],
                   include: Optional[list[str]]) -> Checked:
    """A repository of one of a task's networks (S29 (c), D360): its
    config.json and its weights at the root, as safetensors, are all a machine fetches — and, for a
    network that re-synthesises the voice, the speech watermark's folder (D266). Anything else in the
    repository — its makers' scripts, sample recordings, documents — is never fetched; a pickle in
    the place of its weights is refused. No variant; an `include` may name only those files, and
    must keep each."""
    network = _networks(spec)[class_name]
    if variant is not None:
        raise Refused("a network's build takes no variant")
    # A network whose build is its weights alone (D386) fetches no config: its repository's
    # config.json — its `auto_map` among it — was read only to tell the network, and nothing reads it.
    needed = [*network["weights"]] if weights_only(network) else [network["config"], *network["weights"]]
    if network.get("resynthesises"):
        needed += WATERMARK_FILES
    for path in needed:
        if path not in files:
            raise _missing(path, files, "the network")
    for pattern in include or []:
        if not any(fnmatch.fnmatchcase(path, pattern) for path in needed):
            raise Refused(f"the include pattern {shown(pattern, _PLAIN_PATTERN)} matches no file the task fetches")
    for path in needed:
        if include is not None and not any(fnmatch.fnmatchcase(path, p) for p in include):
            raise Refused(f"the include leaves out {shown(path, _PLAIN_PATH)}, which the network needs")
    for path in needed:
        if path.endswith(".json"):
            _check_classes(_read(json_texts, path), path)
    if not weights_only(network):
        config = _read(json_texts, network["config"])
        if not isinstance(config, dict) or not set(config) <= set(network.get("config_keys") or ()):
            raise Refused(f"the network's {shown(network['config'], _PLAIN_PATH)} holds settings it is not built from")
    chosen = {path: int(files[path]) for path in needed}
    return Checked(task=task, class_name=class_name, files=tuple(sorted(chosen)), size_bytes=sum(chosen.values()),
                   components=(), file_sizes=tuple(sorted(chosen.items())))


def _variant_of(name: str) -> Optional[str]:
    """The precision variant a weights file, or a shards' index, is of; None for one of no variant
    and for every other file."""
    found = _VARIANT_FILE.match(name) or _INDEX_FILE.match(name)
    return found.group("variant") if found else None


def _shards_are_chosen(path: str, index: Any, chosen: Mapping[str, int]) -> None:
    """Every shard a chosen index names is fetched too, or the weights would load half."""
    folder = path.rpartition("/")[0]
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict):
        raise Refused(f"{shown(path, _PLAIN_PATH)} is a shards' index with no weight_map")
    for shard in set(weight_map.values()):
        if not isinstance(shard, str) or "/" in shard or f"{folder}/{shard}" not in chosen:
            raise Refused(f"the shards {shown(path, _PLAIN_PATH)} names are not all among the files chosen")


def _component_has_its_files(component: str, files: Mapping[str, int], chosen: Mapping[str, int],
                             variant: Optional[str]) -> None:
    """A component's folder must keep something, and a folder holding weights must keep weights
    of the build's variant in safetensors: never a pickle in their place."""
    prefix = component + "/"
    here = [p for p in files if p.startswith(prefix)]
    kept = [p for p in chosen if p.startswith(prefix)]
    if not kept:
        raise Refused(f"nothing of the component {component} is fetched")
    if any(p.endswith(".safetensors") for p in kept):
        return
    safetensors = [p for p in here if p.endswith(".safetensors")]
    if safetensors:
        if variant is not None and not any(_variant_of(p.rsplit("/", 1)[-1]) == variant for p in safetensors):
            raise Refused(f"the component {component} has no {variant} safetensors; leave `variant` unset")
        if variant is None and all(_variant_of(p.rsplit("/", 1)[-1]) is not None for p in safetensors):
            raise Refused(f"the component {component} has only a variant's safetensors; name the `variant`")
        raise Refused(f"the files chosen leave out the weights of the component {component}")
    if any(p.lower().endswith(PICKLE_SUFFIXES) for p in here):
        raise Refused(f"the component {component} has pickle weights only; a pytorch build loads safetensors")
    if any(p.lower().endswith(OTHER_WEIGHTS) for p in here):
        raise Refused(f"the component {component} has no safetensors weights; a pytorch build loads safetensors")


def _check_classes(value: Any, path: str) -> None:
    """Every key and class field of one JSON file, at any depth up to `MAX_DEPTH` — walked with a
    stack of its own, so no file can exhaust the interpreter's. A class field may name no generic
    loader (D216 (3)); any other class it names, the libraries load only if they ship it, and every
    class they ship but those is one a build may use (D236) — a name they do not ship, as an older
    repository's `CLIPFeatureExtractor` under transformers 5, loads nothing."""
    stack = [(value, 0)]
    while stack:
        value, depth = stack.pop()
        if depth > MAX_DEPTH:
            raise Refused(f"{shown(path, _PLAIN_PATH)} nests deeper than a JSON file the check reads")
        if isinstance(value, list):
            stack.extend((item, depth + 1) for item in value)
            continue
        if not isinstance(value, dict):
            continue
        for key, item in value.items():
            if key in REFUSED_KEYS:
                words = "custom code (auto_map)" if key == "auto_map" else "a quantised build (quantization_config)"
                raise Refused(f"{shown(path, _PLAIN_PATH)} names {words}; a pytorch build runs neither")
            if key in CLASS_FIELDS and item is not None:
                names = item if key == "architectures" and isinstance(item, list) else [item]
                for name in names:
                    if not isinstance(name, str):
                        raise Refused(f"{shown(path, _PLAIN_PATH)}'s {key} is not a class name")
                    if not _IDENTIFIER.match(name):
                        raise Refused(f"{shown(path, _PLAIN_PATH)}'s {key} is not a class name")
                    if NEVER.match(name):
                        raise Refused(f"{shown(path, _PLAIN_PATH)} names the class {shown(name)}, a generic "
                                      "loader, which a pytorch build never uses")
            stack.append((item, depth + 1))
