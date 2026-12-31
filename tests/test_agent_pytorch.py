"""The host agent's `pytorch` engine (D216, D215, D218): the build's declarations as data, the fetch at
the pinned commit by the task's files only, the machine's own check of the fetched tree, the plan the
server is run with, the removal of weights no build names, the hub token, and the locked set.

No PyTorch, no GPU, no network. The hub is a stand-in; the server the agent starts is the real
`pytorch_server.py` with its PyTorch runtime and loader replaced, run as a process of this test's
own Python — so the agent's start, plan, reading and stopping of it are the real ones.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.machinery
import importlib.util
import json
import logging
import pathlib
import re
import socket
import sys
from types import SimpleNamespace

import httpx
import pytest
from gpm_agent import modelhub, pytorch_builds, pytorch_engine, pytorch_install, pytorch_server
from gpm_agent.facts import Probes
from gpm_agent.installs import InstallRefused, Release, Target, source_for
from gpm_agent.models import ModelWork, Refused
from gpm_agent.platform import LINUX, MACOS, WINDOWS, Ran
from gpm_agent.pytorch_engine import PytorchFacts, checked_spec, directory_name
from gpm_agent.settings import Settings, SettingsError

ROOT = pathlib.Path(__file__).resolve().parent.parent
COMMIT = "0123456789abcdef0123456789abcdef01234567"
OTHER_COMMIT = "fedcba9876543210fedcba9876543210fedcba98"
REPO = "owner/drawer"
TAG = "drawer"
GB = 10**9


def index(**components):
    return json.dumps({"_class_name": "StableDiffusionXLPipeline", "_diffusers_version": "0.43.0", **components})


def repository() -> dict[str, bytes]:
    """A small pipeline shaped like a two-encoder UNet one: each component's config and weights in
    both precisions, and beside them what a build never takes — another framework's weights, a
    picture, a single-file checkpoint and a folder no component names."""
    files = {
        "model_index.json": index(scheduler=["diffusers", "EulerDiscreteScheduler"],
                                  text_encoder=["transformers", "CLIPTextModel"],
                                  tokenizer=["transformers", "CLIPTokenizer"],
                                  unet=["diffusers", "UNet2DConditionModel"], vae=["diffusers", "AutoencoderKL"]).encode(),
        "README.md": b"# a model", "sample.png": b"\x89PNG", "single.safetensors": b"s" * 50,
        "scheduler/scheduler_config.json": json.dumps({"_class_name": "EulerDiscreteScheduler"}).encode(),
        "tokenizer/merges.txt": b"a b", "tokenizer/vocab.json": b'{"a": 0}',
        "tokenizer/tokenizer_config.json": json.dumps({"tokenizer_class": "CLIPTokenizer"}).encode(),
        "other/config.json": json.dumps({"_class_name": "AnythingAtAll"}).encode(),
        "other/diffusion_pytorch_model.safetensors": b"o" * 10,
    }
    for folder, stem, size in (("text_encoder", "model", 20), ("unet", "diffusion_pytorch_model", 40),
                               ("vae", "diffusion_pytorch_model", 10)):
        name = {"text_encoder": "CLIPTextModel", "unet": "UNet2DConditionModel", "vae": "AutoencoderKL"}[folder]
        key = "architectures" if folder == "text_encoder" else "_class_name"
        files[f"{folder}/config.json"] = json.dumps({key: [name] if key == "architectures" else name}).encode()
        files[f"{folder}/{stem}.safetensors"] = folder[0].encode() * size
        files[f"{folder}/{stem}.fp16.safetensors"] = folder[0].encode() * (size // 2)
        files[f"{folder}/pytorch_model.bin"] = b"p" * size
    return files


class Hub:
    """The hub, at one commit: a listing, small files from its own host, and the weights handed to
    its storage on another host, as the hub does for large files. Every request is kept."""

    def __init__(self, files=None, *, storage="https://storage.example", commit=COMMIT):
        self.files = repository() if files is None else files
        self.storage, self.commit = storage, commit
        self.seen: list[httpx.Request] = []
        self.whoami = {"name": "someone", "auth": {"accessToken": {"role": "read"}}}

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.answer)

    def answer(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        url, path = request.url, request.url.path
        if url.host == "storage.example":
            body = self.files.get(path.lstrip("/"))
            if body is None:
                return httpx.Response(404)
            asked = request.headers.get("range", "")
            if asked.startswith("bytes=") and asked.count("-") == 1 and asked.split("-")[1]:
                start, end = (int(n) for n in asked[len("bytes="):].split("-"))
                return httpx.Response(206, content=body[start:end + 1])
            return httpx.Response(200, content=body)
        if path == "/api/whoami-v2":
            return httpx.Response(200, json=self.whoami)
        if path == f"/api/models/{REPO}/tree/{self.commit}":
            return httpx.Response(200, json=[{"type": "file", "path": p, "size": len(b)} for p, b in self.files.items()])
        prefix = f"/{REPO}/resolve/{self.commit}/"
        if path.startswith(prefix):
            name = path[len(prefix):]
            if name not in self.files:
                return httpx.Response(404)
            if name.endswith(".safetensors"):
                return httpx.Response(302, headers={"Location": f"{self.storage}/{name}"})
            return httpx.Response(200, content=self.files[name])
        return httpx.Response(404)

    def fetched(self) -> set[str]:
        """Each file whose bytes were asked for, by its path in the repository."""
        found = set()
        for request in self.seen:
            path = request.url.path
            asked = request.headers.get("range", "")
            if asked.startswith("bytes=") and asked.split("-")[-1]:
                continue  # a header's few bytes, read to size the build (D238), not the file
            if request.url.host == "storage.example":
                found.add(path.lstrip("/"))
            elif "/resolve/" in path and not path.split("/resolve/", 1)[1].split("/", 1)[1].endswith(".safetensors"):
                found.add(path.split("/resolve/", 1)[1].split("/", 1)[1])
        return found


@pytest.fixture(autouse=True)
def the_hub(monkeypatch):
    """The hub at an https address of its own, which the stand-in answers for."""
    monkeypatch.setenv("HF_ENDPOINT", "https://hub.example")


SPEC = {"engine": "pytorch", "task": "text-to-image", "dtype": "float16",
        "weights": [{"hub": REPO, "revision": COMMIT, "include": None, "role": "main"}]}


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def settings_for(tmp_path, **more) -> Settings:
    made = Settings(key_hash="x", engine="pytorch", engine_url=f"http://127.0.0.1:{free_port()}",
                    models_path=str(tmp_path / "models"), **more)
    made.check()
    return made


def a_mac(total=48 * GB) -> Probes:
    """The machine the agent reads its memory from: a Mac with `total` bytes, whatever runs the test."""
    return Probes(system=lambda: "Darwin", run=lambda argv: str(total) if argv[:2] == ["sysctl", "-n"] else None)


def engine_for(tmp_path, hub=None, spec=SPEC, *, total=48 * GB, **settings) -> PytorchFacts:
    engine = PytorchFacts(settings_for(tmp_path, **settings), hub_transport=(hub or Hub()).transport(),
                          probes=a_mac(total))
    engine.set_specs({TAG: checked_spec(TAG, spec)})
    return engine


def client(engine) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=engine.settings.engine_url, timeout=30)


async def pull(engine, tag=TAG):
    async with client(engine) as c:
        async for _ in engine.pull(c, tag):
            pass


# --- the declarations, as data (D216 (2), D215 (2)) ---


def test_a_builds_declarations_are_checked_and_kept_as_data():
    said = checked_spec(TAG, {**SPEC, "variant": "fp16", "memory_bytes": 12 * GB, "needs": {"card": True},
                              "weights": [{"hub": REPO, "revision": COMMIT, "include": ["unet/*"], "role": "main"}]})
    assert said == {"task": "text-to-image", "dtype": "float16", "variant": "fp16", "quantized": None, "hub": REPO,
                    "revision": COMMIT, "include": ["unet/*"], "memory_bytes": 12 * GB, "memory_in_turns_bytes": None,
                    "decode_in_tiles": None}
    said = checked_spec(TAG, {**SPEC, "task": "text-to-video", "dtype": "bfloat16", "memory_in_turns_bytes": 37_500_000_000})
    assert said["memory_in_turns_bytes"] == 37_500_000_000, "D290: what it needs in turns, as its entry states it"
    said = checked_spec(TAG, {**SPEC, "task": "text-to-video", "dtype": "bfloat16", "quantized": "int8"})
    assert said["quantized"] == "int8", "D292: GPM's own 8-bit linear layers"
    assert checked_spec(TAG, {**SPEC, "quantized": "int8"})["quantized"] == "int8", "a picture's build in float16"


@pytest.mark.parametrize(("change", "said"), [
    ({"engine": "onnx"}, "not a pytorch build"),
    ({"command": "rm -rf /"}, "not a pytorch build"),
    ({"task": "anything"}, "not one this agent's release runs"),
    ({"dtype": "int8"}, "float16, bfloat16 or float32"),
    ({"variant": "int4"}, "not one the engine takes"),
    ({"weights": [{"hub": REPO, "role": "main"}]}, "all 40 hex digits"),
    ({"weights": [{"hub": REPO, "revision": "main"}]}, "all 40 hex digits"),
    ({"weights": [{"hub": REPO, "revision": COMMIT[:12]}]}, "all 40 hex digits"),
    ({"weights": [{"hub": "https://elsewhere.example/x", "revision": COMMIT}]}, "repository id"),
    ({"weights": [{"hub": "../../etc", "revision": COMMIT}]}, "repository id"),
    ({"weights": [{"hub": REPO, "revision": COMMIT, "include": ["*.bin"]}]}, "never fetches"),
    ({"weights": [{"hub": REPO, "revision": COMMIT, "include": ["a\nb"]}]}, "one line of text"),
    ({"weights": [{"hub": REPO, "revision": COMMIT, "path": "/tmp"}]}, "hub repository, its commit"),
    ({"weights": [{"hub": REPO, "revision": COMMIT, "role": "vocoder"}]}, "not one text-to-image takes"),
    ({"weights": [{"hub": REPO, "revision": COMMIT}, {"hub": "owner/other", "revision": COMMIT, "role": "main"}]},
     "several repositories"),
    ({"task": "text-to-video", "dtype": "bfloat16",
      "weights": [{"hub": REPO, "revision": COMMIT, "role": "watermark"}]}, "not one text-to-video takes"),
    ({"decode_in_tiles": True}, "only a text-to-video build's"),
    ({"decode_in_tiles": False}, "only a text-to-video build's"),
    ({"task": "text-to-video", "dtype": "bfloat16", "decode_in_tiles": "yes"}, "true, false or unset"),
    ({"task": "text-to-video", "dtype": "bfloat16", "decode_in_tiles": 1}, "true, false or unset"),
    ({"memory_bytes": True}, "whole number of bytes"),
    ({"memory_bytes": -1}, "whole number of bytes"),
    ({"memory_bytes": 2**60}, "whole number of bytes"),
    ({"memory_bytes": "12 GB"}, "whole number of bytes"),
    ({"memory_in_turns_bytes": True}, "memory_in_turns_bytes is a whole number of bytes"),
    ({"memory_in_turns_bytes": 0}, "memory_in_turns_bytes is a whole number of bytes"),
    ({"memory_in_turns_bytes": 2**60}, "memory_in_turns_bytes is a whole number of bytes"),
    ({"memory_in_turns_bytes": 37.5e9}, "memory_in_turns_bytes is a whole number of bytes"),
    ({"memory_in_turns_bytes": "37.5 GB"}, "memory_in_turns_bytes is a whole number of bytes"),
    ({"task": "text-to-speech", "dtype": "float32", "memory_in_turns_bytes": 12 * GB},
     "text-to-speech's builds never are"),
    ({"quantized": "int4"}, "quantized is int8, or unset"),
    ({"quantized": True}, "quantized is int8, or unset"),
    ({"quantized": "int8", "dtype": "float32"}, "loads in bfloat16 or float16"),
    ({"quantized": "int8", "variant": "fp16"}, "takes no variant"),
    ({"task": "text-to-speech", "dtype": "float32", "quantized": "int8"}, "text-to-speech's are not"),
])
def test_declarations_outside_the_shape_are_refused(change, said):
    with pytest.raises(ValueError, match=said):
        checked_spec(TAG, {**SPEC, **change})


async def test_the_set_models_body_reaches_the_engine_checked(tmp_path):
    engine = PytorchFacts(settings_for(tmp_path))
    work = ModelWork(engine, client(engine), free_disk_bytes=lambda: 10**12, min_free_disk_gb=1, allow_delete=True)
    with pytest.raises(Refused, match="bad_specs|all 40 hex"):
        await work.apply({"tags": [TAG], "residency": "pinned",
                          "specs": {TAG: {**SPEC, "weights": [{"hub": REPO, "revision": "main"}]}}})
    with pytest.raises(Refused):
        await work.apply({"tags": [TAG], "residency": "pinned", "specs": {TAG: {**SPEC, "memory_bytes": -5}}})
    await work.aclose()


# --- fetching at the commit, by the task's files only (D216 (2), (3), (5)) ---


async def test_a_build_is_fetched_at_its_commit_by_the_tasks_files_only_into_a_directory_named_for_it(tmp_path):
    hub = Hub()
    engine = engine_for(tmp_path, hub)
    await pull(engine)
    directory = tmp_path / "models" / directory_name(engine.specs[TAG])
    assert directory.name.startswith(f"owner__drawer.{COMMIT}.")
    assert modelhub.is_complete(directory) and (directory / pytorch_engine.OWN_MARKER).is_file()
    wanted = {"model_index.json", "scheduler/scheduler_config.json", "tokenizer/merges.txt", "tokenizer/vocab.json",
              "tokenizer/tokenizer_config.json", "text_encoder/config.json", "text_encoder/model.safetensors",
              "unet/config.json", "unet/diffusion_pytorch_model.safetensors", "vae/config.json",
              "vae/diffusion_pytorch_model.safetensors"}
    on_disk = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()
               and not p.name.startswith(".gpm-")}
    assert on_disk == wanted, "the JSON read for the check and not chosen is removed; nothing else is there"
    assert not {p for p in hub.fetched() if p.endswith((".bin", ".png", ".md")) or p.startswith("single")
                or ".fp16." in p}
    assert all(f"/tree/{COMMIT}" in str(r.url) or f"/resolve/{COMMIT}/" in str(r.url) or r.url.host == "storage.example"
               for r in hub.seen), "every read is at the pinned commit"
    facts = await engine.describe(client(engine))
    assert facts["models_on_disk"] == [{"tag": TAG, "size_bytes": sum(len(repository()[p]) for p in wanted),
                                        "digest": COMMIT}]


async def test_the_variant_takes_its_own_files_and_another_pin_lands_in_another_directory(tmp_path):
    hub = Hub()
    engine = engine_for(tmp_path, hub, spec={**SPEC, "variant": "fp16"})
    await pull(engine)
    weights = {p for p in hub.fetched() if p.endswith(".safetensors")}
    assert weights == {"text_encoder/model.fp16.safetensors", "unet/diffusion_pytorch_model.fp16.safetensors",
                       "vae/diffusion_pytorch_model.fp16.safetensors"}
    first = directory_name(engine.specs[TAG])
    other = checked_spec(TAG, {**SPEC, "weights": [{"hub": REPO, "revision": OTHER_COMMIT}]})
    assert directory_name(other) != first and OTHER_COMMIT in directory_name(other)
    narrowed = checked_spec(TAG, {**SPEC, "weights": [{"hub": REPO, "revision": COMMIT, "include": ["*"]}]})
    assert directory_name(narrowed) != directory_name(checked_spec(TAG, SPEC)), "another choice of files, another directory"


@pytest.mark.parametrize(("change", "said"), [
    ({"pipeline.py": b"import os"}, "Python code"),
    ({"unet/config.json": json.dumps({"_class_name": "UNet2DConditionModel",
                                      "auto_map": {"AutoModel": "x.Y"}}).encode()}, "custom code"),
    ({"text_encoder/config.json": json.dumps({"architectures": ["CLIPTextModel"],
                                              "quantization_config": {"bits": 4}}).encode()}, "quantised"),
    ({"model_index.json": index(unet=["mylib", "Thing"]).encode()}, "not on text-to-image's list"),
])
async def test_a_repository_that_would_run_code_is_refused_before_any_weights_move(tmp_path, change, said):
    files = {**repository(), **change}
    hub = Hub(files)
    engine = engine_for(tmp_path, hub)
    with pytest.raises(Exception, match=said):
        await pull(engine)
    assert not {p for p in hub.fetched() if p.endswith(".safetensors")}, "no weights fetched"
    assert not modelhub.is_complete(tmp_path / "models" / directory_name(engine.specs[TAG]))


@pytest.mark.parametrize("kept_in", ["environment", "hub_token_file"])
async def test_the_machines_token_goes_to_the_hubs_host_only_never_on_a_redirect(tmp_path, monkeypatch, kept_in):
    if kept_in == "environment":
        monkeypatch.setenv("HF_TOKEN", "hf_fake")
    else:  # the owner's file, for an agent started with the machine (D307)
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
        (tmp_path / "hub-token").write_text("hf_fake\n")
        modelhub.use_token_file(str(tmp_path / "hub-token"))
    hub = Hub()
    await pull(engine_for(tmp_path, hub))
    to_hub = [r for r in hub.seen if r.url.host == "hub.example"]
    to_storage = [r for r in hub.seen if r.url.host == "storage.example"]
    assert to_hub and to_storage
    assert all(r.headers.get("authorization") == "Bearer hf_fake" for r in to_hub)
    assert not [r for r in to_storage if "authorization" in r.headers], "the token never follows a redirect"


async def test_a_redirect_from_https_to_plain_http_is_not_followed(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_fake")
    hub = Hub(storage="http://storage.example")
    with pytest.raises(Exception, match="does not follow"):
        await pull(engine_for(tmp_path, hub))


async def test_a_fetch_refuses_a_revision_that_is_not_a_commit():
    with pytest.raises(modelhub.HubRefused, match="40 hex"):
        await modelhub.listing(REPO, client=httpx.AsyncClient(transport=Hub().transport()), revision="../main")


# --- the machine's own check, before loading (D216 (3)) ---


@pytest.mark.parametrize(("tamper", "said"), [
    (lambda d: (d / "unet" / "loader.py").write_text("import os"), "Python code"),
    (lambda d: (d / "vae" / "config.json").write_text(json.dumps({"_class_name": "AutoencoderKL",
                                                                  "auto_map": {"a": "b.C"}})), "custom code"),
    (lambda d: (d / "tokenizer" / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "AutoTokenizer"})),
     "generic loader"),
    (lambda d: (d / "unet" / "weights.pt").write_bytes(b"x"), "unpickling"),
    (lambda d: (d / "extra.npy").write_bytes(b"x"), "not one of the files the task fetches"),
    (lambda d: (d / "vae" / "link.json").symlink_to("/etc/hosts"), "a link"),
])
async def test_the_fetched_tree_is_checked_again_on_the_machine_before_anything_loads(tmp_path, tamper, said):
    engine = engine_for(tmp_path)
    await pull(engine)
    tamper(tmp_path / "models" / directory_name(engine.specs[TAG]))
    async with client(engine) as c:
        with pytest.raises(Exception, match=said):
            await engine.hold(c, TAG, pinned=True)
        assert "refused before loading" in (await engine.describe(c))["models_failed"][TAG]
    assert engine._current() is None, "nothing was started for it"


def test_the_agent_and_the_pool_check_with_the_same_code():
    for name in ("pytorch_builds.py", "pytorch_tasks.json"):
        assert (ROOT / "agent/src/gpm_agent" / name).read_bytes() == (ROOT / "server/src/gpm_server" / name).read_bytes()


# --- the plan the server is run with (D215 (1), (2)) ---


async def fetched_engine(tmp_path, spec=SPEC, **settings):
    engine = engine_for(tmp_path, spec=spec, **settings)
    await pull(engine)
    engine.set_residency("pinned")
    engine._wanted = {TAG}
    return engine


async def test_the_plan_says_the_builds_classes_inputs_memory_and_residency(tmp_path):
    engine = await fetched_engine(tmp_path, reserve_memory_gb=6)
    plan = engine._plan()
    build = plan["builds"][TAG]
    assert plan["reserve_bytes"] == 6 * GB
    assert build["pipeline"] == "StableDiffusionXLPipeline" and build["pinned"] is True
    # Only the build's own classes, as its model_index.json names them (D236).
    index = json.loads((pathlib.Path(build["path"]) / "model_index.json").read_text())
    own = sorted({(v[0], v[1]) for k, v in index.items() if not k.startswith("_") and isinstance(v, list) and v[0]})
    assert build["classes"]["pipelines"] == ["StableDiffusionXLPipeline"]
    assert sorted((lib, name) for lib, names in build["classes"].items() if lib != "pipelines" for name in names) == own
    assert build["inputs"] == pytorch_builds.tasks()["text-to-image"]["predict"]["inputs"]
    size = sum(f.stat().st_size for f in pathlib.Path(build["path"]).rglob("*") if f.is_file() and not f.name.startswith("."))
    assert build["memory_bytes"] == pytorch_engine.memory_estimate_bytes(size), "nothing better known: D207's estimate"
    engine.set_residency("on_demand")
    assert engine._plan()["builds"][TAG]["pinned"] is False


async def test_each_build_is_pinned_in_the_plan_as_its_own_residency_says(tmp_path):
    """D272: only a build the pool holds on demand may yield to another's load (D215 (3)), whatever
    the rest of the set is held as."""
    engine = await fetched_engine(tmp_path)
    engine.set_residency("pinned", {TAG: "on_demand"})
    assert engine._plan()["builds"][TAG]["pinned"] is False
    engine._wanted = set()  # never held: an on-demand build is planned all the same, to load on request
    assert TAG in engine._plan()["builds"]
    engine.set_residency("on_demand", {TAG: "pinned"})
    assert TAG not in engine._plan()["builds"], "a pinned build is planned once the agent holds it"
    engine._wanted = {TAG}
    assert engine._plan()["builds"][TAG]["pinned"] is True


@pytest.mark.parametrize(("status", "body", "outcome"), [
    (200, {"unloaded": True, "freed_bytes": 7 * GB}, {"unloaded": True, "freed_bytes": 7 * GB}),
    (409, {"error": {"type": "busy", "message": "drawer has a request in it"}}, "model_busy"),
    (409, {"error": {"type": "pinned", "message": "drawer is held pinned"}}, "model_pinned"),
])
async def test_the_agent_unloads_a_build_through_the_servers_own_unload(tmp_path, monkeypatch, status, body, outcome):
    from gpm_agent.engines import UnloadRefused

    engine = engine_for(tmp_path)
    monkeypatch.setattr(engine, "_current", lambda: {"pid": 1})
    monkeypatch.setattr(engine, "_alive", lambda record: True)
    asked = []

    def answer(request):
        asked.append((request.url.path, json.loads(request.content)))
        return httpx.Response(status, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(answer), base_url="http://server") as c:
        if isinstance(outcome, dict):
            assert await engine.unload(c, TAG) == outcome
        else:
            with pytest.raises(UnloadRefused) as refused:
                await engine.unload(c, TAG)
            assert refused.value.error == outcome
    assert asked == [("/v1/unload", {"model": TAG})]


async def test_the_pools_figure_stands_unless_the_machine_measured_more_in_that_precision(tmp_path):
    """D219 (4): a measurement is taken after one small made-up input, so it only ever raises what a
    build is taken to need; it is kept by the build's files and its precision."""
    engine = await fetched_engine(tmp_path, spec={**SPEC, "memory_bytes": 9 * GB})
    key = pytorch_engine.measurement_key(directory_name(engine.specs[TAG]), "float16")
    assert engine._plan()["builds"][TAG]["memory_bytes"] == 9 * GB
    engine._remember_measurements({key: 7 * GB})
    assert engine._plan()["builds"][TAG]["memory_bytes"] == 9 * GB, "less than the pool's figure: the figure stands"
    engine._remember_measurements({key: 11 * GB})
    assert engine._plan()["builds"][TAG]["memory_bytes"] == 11 * GB
    engine._remember_measurements({key: 5 * GB})
    assert engine._measured()[key] == 11 * GB, "the most it was seen to hold is kept"
    engine.set_specs({TAG: checked_spec(TAG, {**SPEC, "dtype": "float32", "memory_bytes": 9 * GB})})
    assert engine._plan()["builds"][TAG]["memory_bytes"] == 9 * GB, "another precision is not measured by it"


def test_the_reserve_is_a_fifth_of_memory_and_at_least_4_gb_unless_the_owner_says(tmp_path):
    assert pytorch_engine.default_reserve(48 * GB) == int(9.6 * GB)
    assert pytorch_engine.default_reserve(16 * GB) == 4 * GB
    assert pytorch_engine.default_reserve(None) == 4 * GB
    with pytest.raises(SettingsError, match="reserve_memory_gb"):
        settings_for(tmp_path, reserve_memory_gb=-1)


def test_the_agents_estimate_is_the_pools():
    from gpm_server.sizing import memory_estimate_bytes

    for size in (0, 10**6, 6_500_000_000, 33_700_000_000):
        assert pytorch_engine.memory_estimate_bytes(size) == memory_estimate_bytes(size)


# --- the server, started and told by its plan ---


FAKE_SERVER = '''
import argparse, importlib.util, sys, threading, types
spec = importlib.util.spec_from_file_location("pytorch_server", {server!r})
server = importlib.util.module_from_spec(spec)
sys.modules["pytorch_server"] = server
spec.loader.exec_module(server)


class Picture:
    width = height = 64

    def save(self, out, format):
        out.write(b"png")


class Pipeline:
    def __init__(self, runtime):
        self.runtime = runtime

    def __call__(self, prompt, num_inference_steps=30, width=1024, height=1024, guidance_scale=5.0,
                 negative_prompt=None, generator=None, callback_on_step_end=None):
        if width * height > 256 * 256:  # a real picture's working space, kept in the cache until released
            self.runtime.allocated_now += {grows}
            self.runtime.cache += {grows}
        return types.SimpleNamespace(images=[Picture()])


class Runtime:
    device = "mps"
    allocated_now = 0
    cache = 0

    def unavailable(self):
        return None

    def budget(self):
        return {budget}

    def allocated(self):
        return self.allocated_now

    def release(self):
        self.allocated_now -= self.cache
        self.cache = 0

    def dtype(self, name):
        return name

    def generator(self, seed):
        return seed


def loader(entry, runtime):
    runtime.allocated_now += {holds}
    return Pipeline(runtime)


parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int)
parser.add_argument("--plan")
args = parser.parse_args()
server.harden_environment()
state = server.Server(args.plan, runtime=Runtime(), loader=loader, available=lambda: {available},
                      total=lambda: 48 * 10**9)
listening = server.serve(state, args.port)
threading.Thread(target=state.watch, daemon=True).start()
listening.serve_forever()
'''


def with_fake_server(engine, tmp_path, *, budget=36 * GB, available=30 * GB, holds=7 * GB, grows=0):
    script = tmp_path / "server_without_torch.py"
    script.write_text(FAKE_SERVER.format(server=str(pathlib.Path(pytorch_engine.__file__).with_name("pytorch_server.py")),
                                         budget=budget, available=available, holds=holds, grows=grows))
    engine._program = lambda: (sys.executable, str(script), None)
    return engine


async def test_a_pinned_build_is_served_reported_with_what_it_holds_and_stopped_when_left(tmp_path):
    engine = with_fake_server(await fetched_engine(tmp_path, spec={**SPEC, "memory_bytes": 9 * GB}), tmp_path)
    try:
        async with client(engine) as c:
            await engine.hold(c, TAG, pinned=True)
            facts = await engine.describe(c)
            assert facts["answers"] and facts["models_loaded"] == [TAG]
            assert facts["models_loaded_sizes"] == [{"tag": TAG, "digest": COMMIT, "size_bytes": 7 * GB}]
            assert facts["memory"]["budget_bytes"] == 36 * GB and facts["memory"]["held_bytes"] == 7 * GB
            assert engine._measured() == {pytorch_engine.measurement_key(directory_name(engine.specs[TAG]), "float16"): 7 * GB}
            answer = await c.post("/v1/predict", json={"model": TAG, "inputs": {"prompt": "x", "steps": 2}})
            assert answer.status_code == 200 and answer.json()["outputs"]["steps"] == 2
            pid = engine._current()["pid"]
            await engine.hold(c, TAG, pinned=True)
            assert engine._current()["pid"] == pid, "the same server reads the new plan"
            await engine.keep_only(c, [])
            assert engine._current() is None, "nothing to serve: stopped"
    finally:
        await engine._stop()


async def test_a_build_that_does_not_fit_is_refused_with_the_numbers_and_reported(tmp_path):
    """It fits this machine empty (25 GB within 36 GB less the 9 GB reserve), so it is fetched as
    ever (D220); it does not fit what is available now, so its load is refused."""
    engine = with_fake_server(await fetched_engine(tmp_path, spec={**SPEC, "memory_bytes": 25 * GB}, reserve_memory_gb=9),
                              tmp_path, budget=36 * GB, available=30 * GB)
    assert modelhub.is_complete(tmp_path / "models" / directory_name(engine.specs[TAG])), "fetched"
    try:
        async with client(engine) as c:
            with pytest.raises(Exception, match=r"does_not_fit: needs 25.0 GB; the machine has 21.0 GB available "
                                                r"beyond its reserve \(30.0 GB available, 9.0 GB reserved\)"):
                await engine.hold(c, TAG, pinned=True)
            facts = await engine.describe(c)
            assert facts["models_loaded"] == [] and facts["models_failed"][TAG].startswith("does_not_fit")
    finally:
        await engine._stop()


async def test_on_demand_the_server_runs_with_the_set_and_loads_on_the_first_request(tmp_path):
    engine = with_fake_server(engine_for(tmp_path), tmp_path)
    await pull(engine)
    work = ModelWork(engine, client(engine), free_disk_bytes=lambda: 10**12, min_free_disk_gb=0, allow_delete=True)
    try:
        await work.apply({"tags": [TAG], "residency": "on_demand", "specs": {TAG: SPEC}})
        await work._task
        async with client(engine) as c:
            assert (await engine.describe(c))["models_loaded"] == [], "nothing loaded before it is asked for"
            answer = await c.post("/v1/predict", json={"model": TAG, "inputs": {"prompt": "x", "steps": 1}})
            assert answer.status_code == 200
            assert (await engine.describe(c))["models_loaded"] == [TAG]
    finally:
        await work.aclose()
        await engine._stop()


async def test_an_engine_that_does_not_load_on_request_still_serves_nothing_on_demand(tmp_path):
    """Old engines unaffected: only one that says it loads on request is kept serving under on_demand."""
    asked = []

    class Engine:
        name = "other"
        fetches_without_engine = True

        async def describe(self, client):
            return {"answers": True, "models_on_disk": [{"tag": TAG, "size_bytes": 1}], "models_loaded": []}

        async def keep_only(self, client, tags):
            asked.append(tuple(tags))

    work = ModelWork(Engine(), None, free_disk_bytes=lambda: 10**12, min_free_disk_gb=0, allow_delete=True)
    await work.apply({"tags": [TAG], "residency": "on_demand"})
    await work._task
    assert asked == [()]


# --- removing what no build names (D216 (2)) ---


async def test_a_weights_directory_no_build_names_is_removed_only_if_the_agent_made_it(tmp_path):
    engine = engine_for(tmp_path)
    await pull(engine)
    models = tmp_path / "models"
    kept = directory_name(engine.specs[TAG])
    stale = models / f"owner__drawer.{OTHER_COMMIT}.0123456789ab"
    stale.mkdir()
    (stale / pytorch_engine.OWN_MARKER).write_text("{}")
    not_ours = models / f"owner__drawer.{OTHER_COMMIT}.ba9876543210"
    not_ours.mkdir()
    other_name = models / "someone-elses-folder"
    other_name.mkdir()
    (other_name / pytorch_engine.OWN_MARKER).write_text("{}")
    async with client(engine) as c:
        with pytest.raises(Exception, match="nothing here runs pytorch builds"):
            await engine.keep_only(c, [TAG])  # no program to serve with; the removal happens all the same
    assert (models / kept).is_dir() and not stale.exists()
    assert not_ours.is_dir() and other_name.is_dir(), "only a directory the agent made for this engine"


async def test_nothing_is_removed_before_the_pool_has_said_or_where_the_owner_forbids_it(tmp_path):
    engine = PytorchFacts(settings_for(tmp_path))
    stale = tmp_path / "models" / f"owner__drawer.{OTHER_COMMIT}.0123456789ab"
    stale.mkdir(parents=True)
    (stale / pytorch_engine.OWN_MARKER).write_text("{}")
    async with client(engine) as c:
        await engine.keep_only(c, [])
        assert stale.is_dir(), "the pool has not said its set yet"
        forbidding = PytorchFacts(settings_for(tmp_path, allow_delete=False))
        forbidding.set_specs({})
        await forbidding.keep_only(c, [])
        assert stale.is_dir(), "allow_delete: false is the owner's last word"
        engine.set_specs({})
        await engine.keep_only(c, [])
        assert not stale.exists()


async def test_out_of_service_the_server_is_stopped_kept_stopped_and_nothing_is_removed(tmp_path):
    """D306: no build is planned out of service — not even one held on demand, which the plan always
    names otherwise — so the server stops and its keeper starts none, after an agent restart as well;
    no weights directory is removed meanwhile. Returned, the server serves the set again."""
    engine = with_fake_server(engine_for(tmp_path), tmp_path)
    await pull(engine)
    stale = tmp_path / "models" / f"owner__drawer.{OTHER_COMMIT}.0123456789ab"
    state_path = tmp_path / "agent.state.json"
    body = {"tags": [TAG], "residency": "on_demand", "specs": {TAG: SPEC}}
    work = ModelWork(engine, client(engine), free_disk_bytes=lambda: 10**12, min_free_disk_gb=0, allow_delete=True,
                     state_path=state_path)
    returned = None
    try:
        await work.apply(body)
        await work._task
        async with client(engine) as c:
            assert (await c.post("/v1/predict", json={"model": TAG, "inputs": {"prompt": "x", "steps": 1}})).status_code == 200
            assert (await engine.describe(c))["models_loaded"] == [TAG]
        stale.mkdir()  # one this agent made, no build names any more
        (stale / pytorch_engine.OWN_MARKER).write_text("{}")

        await work.apply({**body, "out_of_service": True})
        await work._giving_back
        assert engine._current() is None, "stopped: its memory given back"
        assert engine._plan()["builds"] == {}, "its keeper has nothing to start"
        assert modelhub.is_complete(tmp_path / "models" / directory_name(engine.specs[TAG])), "kept on disk"
        assert stale.is_dir(), "nothing removed out of service"

        again = with_fake_server(engine_for(tmp_path), tmp_path)  # the agent restarted meanwhile
        returned = ModelWork(again, client(again), free_disk_bytes=lambda: 10**12, min_free_disk_gb=0,
                             allow_delete=True, state_path=state_path)
        assert again.out_of_service is True and again._plan()["builds"] == {}

        await returned.apply(body)  # returned to service
        await returned._task
        assert again.out_of_service is False and again._current() is not None
        async with client(again) as c:
            assert (await c.post("/v1/predict", json={"model": TAG, "inputs": {"prompt": "x", "steps": 1}})).status_code == 200
        assert not stale.exists(), "back in service, what no build names is removed as ever"
    finally:
        await work.aclose()
        await engine._stop()
        if returned is not None:
            await returned.aclose()
            await returned.engine._stop()


# --- the machine's hub token (D216 (5)) ---


async def test_at_start_the_agent_asks_what_its_token_may_do_and_warns_where_it_can_write(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("HF_TOKEN", "hf_fake")
    hub = Hub()
    hub.whoami = {"auth": {"accessToken": {"role": "fineGrained", "fineGrained": {
        "scoped": [{"entity": {"type": "model", "name": "owner/drawer"}, "permissions": ["repo.content.read", "repo.write"]}],
        "global": []}}}}
    engine = engine_for(tmp_path, hub)
    with caplog.at_level(logging.WARNING, logger="gpm_agent"):
        said = await engine.check_hub_token()
    assert said == {"can_write": True, "where": ["owner/drawer"]}
    assert "can write (owner/drawer)" in caplog.text and "hf_fake" not in caplog.text
    asked = [r for r in hub.seen if r.url.path == "/api/whoami-v2"]
    assert asked and asked[0].url.host == "hub.example" and asked[0].headers["authorization"] == "Bearer hf_fake"
    hub.whoami = {"auth": {"accessToken": {"role": "read"}}}
    assert await engine.check_hub_token() == {"can_write": False, "where": []}
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    assert await engine.check_hub_token() is None, "no token: nothing asked"
    # The owner's file, where the environment has none (D307): asked with what it holds.
    (tmp_path / "hub-token").write_text("hf_fake_from_file\n")
    modelhub.use_token_file(str(tmp_path / "hub-token"))
    assert await engine.check_hub_token() == {"can_write": False, "where": []}
    assert hub.seen[-1].url.path == "/api/whoami-v2" and hub.seen[-1].headers["authorization"] == "Bearer hf_fake_from_file"
    assert "hf_fake_from_file" not in caplog.text


async def test_neither_the_tokens_check_nor_a_header_waits_out_the_hubs_rate_limit(tmp_path, monkeypatch):
    """A `429` is waited out for the weights alone (D395): these can be done without."""
    monkeypatch.setenv("HF_TOKEN", "hf_fake")

    async def waited(seconds):
        raise AssertionError(f"waited {seconds} s")

    monkeypatch.setattr(modelhub, "_wait_out", waited)
    hub = Hub()
    hub.answer = lambda request: httpx.Response(429, headers={"Retry-After": "60"})
    engine = engine_for(tmp_path, hub)
    assert await engine.check_hub_token() is None
    path = "unet/diffusion_pytorch_model.fp16.safetensors"
    checked = SimpleNamespace(files=[path], task="text-to-image", class_name="StableDiffusionPipeline")
    async with engine._hub() as client:
        await engine._remote_loaded(client, {"hub": REPO, "revision": COMMIT, "dtype": "float16"}, tmp_path / "x", checked)
    assert engine._loaded["x", "float16"][path] == (None, False), "counted at the most it may take"


def test_the_token_never_reaches_the_server_it_starts(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_fake")
    monkeypatch.setenv("TRUST_REMOTE_CODE", "1")
    (tmp_path / "hub-token").write_text("hf_fake_from_file\n")
    modelhub.use_token_file(str(tmp_path / "hub-token"))  # the owner's file (D307): read, never put in any environment
    environment = pytorch_engine.server_environment(tmp_path)
    assert "HF_TOKEN" not in environment and "TRUST_REMOTE_CODE" not in environment
    assert not [name for name, value in environment.items() if "hf_fake" in value]
    assert environment["HF_HUB_OFFLINE"] == "1" and environment["DIFFUSERS_DISABLE_REMOTE_CODE"] == "1"


# --- the engine on the agent ---


def test_the_registry_knows_the_pytorch_engine_and_it_installs_and_starts_on_loopback(tmp_path):
    from gpm_agent.engines import engine_facts
    from gpm_agent.installs import RELEASES, source_for

    assert isinstance(engine_facts("pytorch", settings_for(tmp_path)), PytorchFacts)
    assert RELEASES["pytorch"].engine == "pytorch"
    assert isinstance(source_for("pytorch", Target(MACOS, "arm64")), pytorch_install.PytorchSource)
    with pytest.raises(SettingsError, match="loopback"):
        Settings(key_hash="x", engine="pytorch", engine_url="http://0.0.0.0:8192").check()
    Settings(key_hash="x", engine="pytorch", engine_url="http://127.0.0.1:8192", install_engines=True).check()


async def test_nothing_runs_without_a_program_and_it_says_what_to_set(tmp_path):
    engine = await fetched_engine(tmp_path)
    async with client(engine) as c:
        with pytest.raises(Exception, match="install_engines .* or engine_binary"):
            await engine.hold(c, TAG, pinned=True)


# --- the locked set (D216 (1), D218) ---


def sets():
    return pytorch_install.load_sets()


PYTHONS = {"3.11", "3.12", "3.13", "3.14"}
MAC, LINUX_X86, LINUX_ARM = ("macos", "aarch64", "mps"), ("linux", "x86_64", "cuda"), ("linux", "aarch64", "cuda")


def test_the_agent_carries_a_set_for_every_python_on_a_mac_and_on_linux_with_an_nvidia_card():
    """D218, and D294: Linux's sets begin with the release that was newest when they were made. An
    AMD card's sets (D335), where the release carries them, are checked apart."""
    carried = [s for s in sets() if s.accelerator != "rocm"]
    assert {(s.system, s.platform, s.accelerator) for s in carried} == {MAC, LINUX_X86, LINUX_ARM}
    assert {s.python for s in carried if (s.system, s.platform, s.accelerator) == MAC} == PYTHONS
    assert len({s.torch for s in carried}) == 1
    newest = max((s.version for s in carried), key=lambda v: tuple(map(int, v.split("."))))
    linux = [s for s in carried if s.system == "linux"]
    assert {(s.python, s.platform) for s in linux if s.version == newest} == {(p, a) for p in PYTHONS
                                                                             for a in ("x86_64", "aarch64")}
    for locked in carried:
        if locked.system == "linux":
            assert locked.glibc and locked.driver_floor == "580.65.06" and locked.macos is None
            assert locked.cuda_runtime.split(".")[0] == "13", "CUDA 13 only (D294)"
            assert locked.floor() == TOOL.TARGETS[f"linux-{locked.platform}-cuda"][4], \
                "each set's floor is its processor's, by PyTorch's build table (from review)"
        else:
            assert (locked.glibc, locked.driver_floor, locked.cuda_runtime, locked.min_capability) == (None,) * 4
    assert {s.platform: s.min_capability for s in linux} == {"x86_64": "7.5", "aarch64": "8.0"}


def test_a_linux_set_holds_every_version_the_mac_set_of_its_release_and_python_holds():
    """One release is one stack on every system (D294): the class list read from the Mac's
    libraries (D236) holds on Linux, and what only Linux holds is CUDA's and PyTorch's compiler."""
    folder = ROOT / "agent/src/gpm_agent/pytorch_sets"
    linux = sorted(folder.glob("pytorch-*-linux-*-cuda.json"))
    assert linux
    for path in linux:
        locked = json.loads(path.read_text())
        mac = json.loads((folder / f"pytorch-{locked['release']}-py{locked['python']}-macos-aarch64-mps.json").read_text())
        assert locked["versions"] == mac["versions"], path.name
        on_linux, on_mac = (TOOL.V.parse_compiled(s["requirements"]) for s in (locked, mac))
        assert {name: on_linux[name][0] for name in on_mac} == {name: pinned for name, (pinned, _) in on_mac.items()}
        assert all(name.startswith(("nvidia-", "cuda-")) or name == "triton" for name in set(on_linux) - set(on_mac))


FORBIDDEN = {"kernels", "bitsandbytes", "peft", "optimum", "optimum-quanto", "torchao", "auto-gptq", "gptqmodel",
             "autoawq", "hqq", "compressed-tensors"}


def test_every_set_is_hash_locked_from_one_index_holds_what_the_tasks_load_with_and_no_quantiser():
    for path in sorted((ROOT / "agent/src/gpm_agent/pytorch_sets").glob("*.json")):
        locked = json.loads(path.read_text())
        target = f"{locked['system']}-{locked['platform']}-{locked['accelerator']}"
        assert path.name == f"pytorch-{locked.get('release') or locked['torch']}-py{locked['python']}-{target}.json"
        assert target in ("macos-aarch64-mps", "linux-x86_64-cuda", "linux-aarch64-cuda", "linux-x86_64-rocm")
        assert locked["index"] == "https://pypi.org/simple"
        if locked["system"] == "macos":
            assert locked["macos"] == "14.0" and "glibc" not in locked and "driver_floor" not in locked
            assert 50 * 10**6 < locked["size_bytes"] < 2 * 10**9
        elif locked["accelerator"] == "rocm":
            # D335: PyTorch's ROCm build and AMD's runtime, from PyTorch's ROCm index beside
            # PyPI; AMD's per-card libraries apart, each pinned; no NVIDIA driver to hold it to.
            assert locked["glibc"] in TOOL.V.LEVELS and "driver_floor" not in locked and "cuda_runtime" not in locked
            assert locked["extra_indexes"] == ["https://download.pytorch.org/whl/rocm10.0"]
            assert locked["rocm_runtime"] and locked["devices"]
            assert pytorch_install.PytorchSet.from_json(locked).targets() == tuple(sorted(locked["devices"]))
            assert 10**9 < locked["size_bytes"] < 12 * 10**9, "ROCm's libraries come as wheels: several GB"
            assert "nvidia-" not in locked["requirements"]
        else:
            assert "macos" not in locked and locked["glibc"] in TOOL.V.LEVELS
            assert locked["driver_floor"] == TOOL.V.DRIVER_FLOORS[13] and locked["cuda_runtime"].startswith("13.")
            assert 10**9 < locked["size_bytes"] < 6 * 10**9, "CUDA's libraries come as wheels: a few GB"
        lines = [line for line in locked["requirements"].splitlines() if line.strip()]
        pins = [line.split("==")[0] for line in lines if "==" in line]
        assert len(pins) == locked["wheels"] and len(lines) == 2 * len(pins)
        assert all(line.strip().startswith("--hash=sha256:") and len(line.strip()) == len("--hash=sha256:") + 64
                   for line in lines if "==" not in line), "one digest per pin: the one wheel it may take"
        assert {"torch", "diffusers", "transformers", "safetensors", "accelerate", "scipy", "sentencepiece",
                "protobuf", "pillow"} <= set(pins)
        if locked.get("release", locked["torch"]) != locked["torch"]:
            assert "torchvision" in pins, "D240: a revised set holds torchvision"
        assert not set(pins) & FORBIDDEN, path.name
        assert not [p for p in pins if "--index-url" in p or "--extra-index-url" in locked["requirements"]]


async def test_an_apple_silicon_mac_takes_the_set_and_anything_else_is_refused_in_words():
    mac = pytorch_install.PytorchSource(Target(MACOS, "arm64"), python="3.12", macos=lambda: "15.1")
    release = await mac.latest(None)
    assert (await mac.choose(release.version)).accelerator == "mps"
    old = pytorch_install.PytorchSource(Target(MACOS, "arm64"), python="3.12", macos=lambda: "13.6")
    with pytest.raises(InstallRefused, match="need macOS 14.0 or later"):
        await old.choose(release.version)
    windows = pytorch_install.PytorchSource(Target(WINDOWS, "amd64"), python="3.12")
    with pytest.raises(InstallRefused, match="on linux aarch64, linux x86_64, macos aarch64 in this release, not on "
                                             "windows x86_64: Windows with an NVIDIA card comes later"):
        await windows.latest(None)
    intel = pytorch_install.PytorchSource(Target(MACOS, "x86_64"), python="3.12")
    with pytest.raises(InstallRefused, match="not on macos x86_64$"):
        await intel.latest(None)
    assert pytorch_install.check_argv(pathlib.Path("/v"))[-1].endswith("print('torch', torch.__version__)"), \
        "a Mac's version is checked as before: no CUDA asked of it"


# --- Linux with an NVIDIA card (D294) ---

ADA = {"kind": "cuda", "name": "NVIDIA GeForce RTX 4090", "compute_capability": "8.9", "driver": "580.95.05"}
TURING = {"kind": "cuda", "name": "Tesla T4", "compute_capability": "7.5", "driver": "580.95.05"}
PASCAL = {"kind": "cuda", "name": "Tesla P100", "compute_capability": "6.0", "driver": "580.95.05"}
LINUX_SET = pytorch_install.PytorchSet(
    torch="2.15.0", python="3.12", system="linux", platform="x86_64", accelerator="cuda",
    requirements="torch==2.15.0 \\\n    --hash=sha256:" + "a" * 64 + "\n", size_bytes=3 * 10**9, release="2.15.0.3",
    glibc="2.28", driver_floor="580.65.06", cuda_runtime="13.2.86", min_capability="7.5")


async def never_run(argv, **_):
    raise AssertionError(f"nothing is run before the machine is found able to run the set: {argv}")


def on_linux(*, cards=(ADA,), glibc="2.35", run=None, sets=(LINUX_SET,), arch="x86_64", environ=None):
    return pytorch_install.PytorchSource(
        Target(LINUX, arch), python="3.12", sets=None if sets is None else list(sets),
        cards=lambda: None if cards is None else [dict(c) for c in cards], glibc=lambda: glibc, run=run or never_run,
        environ=environ or {})


async def test_a_linux_machine_takes_the_carried_cuda_set_where_its_glibc_card_and_driver_run_it():
    linux = on_linux(sets=None)
    release = await linux.latest(None)
    locked = await linux.choose(release.version)
    assert (release.version, locked.system, locked.accelerator) == ("2.15.0.6", "linux", "cuda")
    assert (locked.glibc, locked.driver_floor) == ("2.28", "580.65.06")
    assert (await on_linux(sets=None, arch="aarch64").choose("2.15.0.3")).platform == "aarch64"
    assert await on_linux(cards=(TURING,)).reasons_against(LINUX_SET) == [], "Turing, x86_64's floor, is taken"
    assert isinstance(source_for("pytorch", Target(LINUX, "x86_64")), pytorch_install.PytorchSource)


async def test_an_aarch64_machine_with_a_turing_card_is_refused_its_pytorch_has_no_kernels_for_it():
    """From review: PyTorch builds its aarch64 wheels for 8.0 onward, with no PTX — a T4G's 7.5
    runs none of its kernels, so the carried aarch64 set's floor is 8.0, not CUDA 13's 7.5."""
    locked = await on_linux(sets=None, arch="aarch64").choose("2.15.0.3")
    assert (locked.platform, locked.min_capability) == ("aarch64", "8.0"), "an 8.9 card is taken"
    arm = on_linux(sets=None, arch="aarch64", cards=(TURING,))
    said = ("no NVIDIA card here that this PyTorch runs on — Tesla T4 (card 0): compute capability 7.5, below 8.0: this "
            "PyTorch has no kernels for it")
    assert await arm.reasons_against(locked) == [said]
    with pytest.raises(InstallRefused, match=re.escape(said)):
        await arm.choose("2.15.0.3")


async def test_one_card_that_runs_the_set_is_enough_and_an_old_card_beside_it_is_not_used():
    """From review: a good card beside an old display card is not refused; the server is pinned to
    the first card by PCI order that runs the set, and the old one said as not used."""
    linux = on_linux(cards=(PASCAL, ADA, TURING))
    assert await linux.reasons_against(LINUX_SET) == []
    choice = await linux.card_choice(LINUX_SET)
    assert (choice.card, choice.listed["name"], choice.pinned) == (1, "NVIDIA GeForce RTX 4090", True)
    assert choice.not_used == ((0, "Tesla P100", "compute capability 6.0, below 7.5: this PyTorch has no kernels for it"),
                               (2, "Tesla T4", "card 1 is used: one card a machine for now"))
    assert choice.pin() == {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "1"}


@pytest.mark.parametrize("environ", [{"CUDA_VISIBLE_DEVICES": ""}, {"CUDA_VISIBLE_DEVICES": "-1"},
                                     {"CUDA_VISIBLE_DEVICES": "3", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}])
async def test_a_machine_whose_owner_leaves_cuda_no_card_is_refused_before_anything_is_fetched(environ, tmp_path):
    """From review: set and empty, or naming no card before an entry CUDA stops at, the list hides
    every card from CUDA — refused, not pinned to card 0."""
    asked = []
    with pytest.raises(InstallRefused) as refused:
        await on_linux(environ=environ).stage(None, Release("2.15.0.3", "v2.15.0.3", ()), tmp_path / "2.15.0.3.partial",
                                              lambda *a: None, lambda needed, what: asked.append(needed))
    assert "NVIDIA GeForce RTX 4090 (card 0): hidden by CUDA_VISIBLE_DEVICES" in str(refused.value) and asked == []


@pytest.mark.parametrize(("cards", "glibc", "says"), [
    ((ADA,), "2.27", "its wheels need glibc 2.28 or later, and this machine has 2.27"),
    ((ADA,), None, "its wheels need glibc 2.28 or later, and this machine's C library is not glibc"),
    (None, "2.35", "nvidia-smi does not answer here: no NVIDIA card, or no driver for one"),
    ((), "2.35", "no NVIDIA card"),
    ((PASCAL,), "2.35", "no NVIDIA card here that this PyTorch runs on — Tesla P100 (card 0): compute capability 6.0, "
                        "below 7.5: this PyTorch has no kernels for it"),
    ((PASCAL, {**ADA, "driver": "575.51.03"}), "2.35",
     "Tesla P100 (card 0): compute capability 6.0, below 7.5: this PyTorch has no kernels for it; NVIDIA GeForce RTX "
     "4090 (card 1): driver 575.51.03, older than 580.65.06, which this PyTorch's CUDA needs"),
    (({"kind": "cuda", "name": "NVIDIA GeForce RTX 4090", "driver": "580.95.05"},), "2.35",
     "NVIDIA GeForce RTX 4090 (card 0): its compute capability could not be read"),
])
async def test_a_linux_machine_that_cannot_run_the_set_is_refused_in_words_before_anything_is_fetched(
        cards, glibc, says, tmp_path):
    asked = []
    with pytest.raises(InstallRefused) as refused:
        await on_linux(cards=cards, glibc=glibc).stage(
            None, Release("2.15.0.3", "v2.15.0.3", ()), tmp_path / "2.15.0.3.partial", lambda *a: None,
            lambda needed, what: asked.append(needed))
    assert str(refused.value).startswith("PyTorch 2.15.0.3 is not installed here: ") and says in str(refused.value)
    assert str(refused.value).endswith("`gpm-agent prerequisites` at a terminal here says what the machine needs")
    assert asked == [] and list(tmp_path.iterdir()) == [], "not even the room asked for"


#: What PyTorch 2.15.0's x86_64 wheels say they are built for (`torch.cuda.get_arch_list()`).
X86_ARCHES = "sm_75,sm_80,sm_86,sm_90,sm_100,sm_120"


class Commands:
    """venv, pip and the check as the source runs them on Linux: each recorded; the check says
    `says`, as a version's interpreter would print it."""

    def __init__(self, says=f"torch 2.15.0+cu132\ncuda 13.2 True\ncard 8.9 {X86_ARCHES}\nkernel ran\n", check_code=0):
        self.says, self.check_code, self.calls, self.environments = says, check_code, [], []

    async def __call__(self, argv, **options):
        self.calls.append(list(argv))
        self.environments.append(options.get("env"))
        if argv[1:4] == ["-I", "-m", "venv"]:
            (pathlib.Path(argv[4]) / "bin").mkdir(parents=True)
            (pathlib.Path(argv[4]) / "bin" / "python").write_text("")
            return Ran(0, "")
        if argv[1:5] == ["-I", "-m", "pip", "install"]:
            return Ran(0, "")
        if argv[1:3] == ["-I", "-c"]:
            return Ran(self.check_code, self.says)
        raise AssertionError(argv)


async def stage_on_linux(commands, tmp_path, cards=(ADA,), environ=None):
    into = tmp_path / "pytorch" / "8192" / "2.15.0.3.partial"
    into.mkdir(parents=True)
    await on_linux(run=commands, cards=cards, environ=environ).stage(
        None, Release("2.15.0.3", "v2.15.0.3", ()), into, lambda *a: None, lambda *a: None)
    return into


async def test_a_linux_version_is_kept_only_where_its_pytorch_is_a_cuda_build_that_sees_the_card(tmp_path):
    commands = Commands()
    into = await stage_on_linux(commands, tmp_path)
    assert (into / "requirements.txt").read_text() == LINUX_SET.requirements
    check = commands.calls[-1][-1]
    assert "print('torch', torch.__version__)" in check and "print('cuda', torch.version.cuda, seen)" in check
    assert "c.get_arch_list()" in check and "c.get_device_capability(0)" in check and "c.synchronize(0)" in check, \
        "and a kernel run on the card the server will run on (from review)"
    assert pytorch_install.IMPORTS_TORCHVISION in check, "and everything the server imports, as on a Mac"
    assert (into / pytorch_install.SERVER).read_bytes() == pytorch_install.server_source()
    assert commands.environments[-1]["CUDA_VISIBLE_DEVICES"] == "0"
    assert commands.environments[-1]["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


async def test_a_linux_version_is_checked_on_the_card_its_server_will_run_on(tmp_path):
    """Pinned as the server is: the first card that runs the set, not CUDA's first (D295)."""
    commands = Commands()
    await stage_on_linux(commands, tmp_path, cards=(PASCAL, ADA))
    assert commands.environments[-1]["CUDA_VISIBLE_DEVICES"] == "1"


async def test_an_unpinned_check_that_fails_on_cudas_first_card_says_the_server_is_not_pinned(tmp_path, monkeypatch):
    """From review: numbers in CUDA's own order are not pinned — the check runs on the card CUDA puts
    first, as the server will, and a refusal there says so."""
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    commands = Commands("torch 2.15.0+cu132\ncuda 13.2 True\ncard 6.0 sm_75,sm_80\nkernel ran\n")
    with pytest.raises(InstallRefused) as refused:
        await stage_on_linux(commands, tmp_path, cards=(ADA, PASCAL), environ={"CUDA_VISIBLE_DEVICES": "0,1"})
    assert "has no kernels for the card it would run on (compute capability 6.0" in str(refused.value)
    assert pytorch_install.BY_CUDA_ORDER in str(refused.value)
    assert commands.environments[-1].get("CUDA_DEVICE_ORDER") is None, "nothing pinned: the owner's setting stands"


@pytest.mark.parametrize(("says", "refused"), [
    ("torch 2.15.0\ncuda None False\n", "PyTorch 2.15.0.3, installed, is not a CUDA build (torch.version.cuda is not set)"),
    ("torch 2.15.0\n", "is not a CUDA build"),
    ("UserWarning: CUDA initialization: The NVIDIA driver on your system is too old\ntorch 2.15.0+cu132\n"
     "cuda 13.2 False\n", "PyTorch 2.15.0.3, installed, sees no NVIDIA card (torch.cuda.is_available() is false; its "
     "CUDA is 13.2)"),
    ("torch 2.15.0+cu132\ncuda 13.2 False\n", "or the driver's library is found only through LD_LIBRARY_PATH, which the "
     "agent does not pass on"),
    ("torch 2.14.1+cu132\ncuda 13.2 True\n", "says it is another version"),
    ("torch 2.15.0+cu132\ncuda 13.2 True\ncard 7.5 sm_80,sm_90,sm_100,sm_110,sm_120\nkernel failed: AcceleratorError "
     "CUDA error: no kernel image is available for execution on the device\n",
     "PyTorch 2.15.0.3, installed, has no kernels for the card it would run on (compute capability 7.5; it is built for "
     "sm_80, sm_90, sm_100, sm_110, sm_120)"),
    ("torch 2.15.0+cu132\ncuda 13.2 True\n", "has no kernels for the card it would run on (its compute capability not "
     "said; it is built for no card it names)"),
    (f"torch 2.15.0+cu132\ncuda 13.2 True\ncard 8.9 {X86_ARCHES}\nkernel failed: AcceleratorError CUDA error: out of "
     "memory\n", "PyTorch 2.15.0.3, installed, could not run a kernel on the card it would run on (failed: "
     "AcceleratorError CUDA error: out of memory)"),
    (f"torch 2.15.0+cu132\ncuda 13.2 True\ncard 8.9 {X86_ARCHES}\n", "could not run a kernel on the card it would "
     "run on (nothing said)"),
])
async def test_a_linux_version_that_is_not_a_cuda_build_or_sees_no_card_is_refused(says, refused, tmp_path):
    with pytest.raises(InstallRefused) as said:
        await stage_on_linux(Commands(says), tmp_path)
    assert refused in str(said.value)


def test_a_cuda_check_is_read_from_its_own_line():
    assert pytorch_install.cuda_seen("torch 2.15.0+cu132\ncuda 13.2 True\n") == ("13.2", True)
    assert pytorch_install.cuda_seen("cuda 13.2 False") == ("13.2", False)
    assert pytorch_install.cuda_seen("cuda None False\n") == (None, False)
    assert pytorch_install.cuda_seen("a line saying cuda 13.2 True in passing\n") == (None, False)
    assert pytorch_install.card_seen(f"cuda 13.2 True\ncard 8.9 {X86_ARCHES}\nkernel ran\n") == (
        (8, 9), X86_ARCHES.split(","), "ran")
    assert pytorch_install.card_seen("card 12.0 -\nkernel failed: RuntimeError boom\n") == (
        (12, 0), [], "failed: RuntimeError boom")
    assert pytorch_install.card_seen("said in passing: card 8.9 sm_89 and kernel ran\n") == (None, [], None)


#: (what PyTorch is built for, the card's compute capability, whether it has kernels for it).
ARCH_CASES = [
    (X86_ARCHES.split(","), (7, 5), True), (X86_ARCHES.split(","), (8, 9), True), (X86_ARCHES.split(","), (12, 1), True),
    (["sm_80", "sm_90", "sm_100", "sm_110", "sm_120"], (7, 5), False),
    (["sm_80", "sm_90", "sm_100", "sm_110", "sm_120"], (8, 7), True),
    (["sm_90"], (8, 9), False), (["sm_86"], (8, 0), False), (["sm_100"], (12, 0), False),
    (["sm_80", "compute_80"], (12, 0), True), (["compute_90"], (8, 9), False), ([], (8, 9), False),
    (["sm_8x", "gfx90a"], (8, 9), False),
    (["sm_90a"], (9, 0), True), (["sm_100a"], (10, 3), False), (["sm_100f"], (10, 3), True),
    (["sm_120f"], (10, 0), False), (["sm_100a", "sm_100"], (10, 3), True),
]


@pytest.mark.parametrize(("arches", "found", "runs"), ARCH_CASES)
def test_a_pytorch_has_kernels_for_a_card_of_its_major_at_or_above_a_binarys_minor_or_above_its_ptx(arches, found, runs):
    """The agent's check and the server's, held equal."""
    assert pytorch_install.runs_on(arches, found) is runs
    assert pytorch_server.runs_on(arches, found) is runs


def test_a_set_that_does_not_say_what_its_machine_needs_is_refused():
    """From review: a CUDA set without its least driver or compute capability, or a Linux set
    without its glibc, is no set — never installed with that check skipped."""
    whole = {"torch": "2.15.0", "python": "3.12", "system": "linux", "platform": "x86_64", "accelerator": "cuda",
             "requirements": "", "size_bytes": 1, "glibc": "2.28", "driver_floor": "580.65.06", "min_capability": "7.5"}
    assert pytorch_install.PytorchSet.from_json(whole).floor() == (7, 5)
    for left_out in ("glibc", "driver_floor", "min_capability"):
        with pytest.raises(ValueError, match=f"says no {left_out}"):
            pytorch_install.PytorchSet.from_json({k: v for k, v in whole.items() if k != left_out})
    with pytest.raises(ValueError, match="says no min_capability"):
        pytorch_install.PytorchSet.from_json({**whole, "min_capability": "seven"})
    mac = {**{k: whole[k] for k in ("torch", "python", "requirements", "size_bytes")}, "system": "macos",
           "platform": "aarch64", "accelerator": "mps"}
    assert pytorch_install.PytorchSet.from_json(mac).missing() == []


async def test_a_set_made_in_code_without_its_floor_is_refused_before_anything_is_fetched():
    unchecked = dataclasses.replace(LINUX_SET, min_capability=None)
    assert await on_linux(sets=(unchecked,)).reasons_against(unchecked) == [
        "its set says no min_capability, so the machine cannot be checked before it is installed"]


async def test_a_revised_set_is_a_newer_version_and_the_one_before_it_stays_for_a_rollback():
    """D240: a set changed after a release carried it — torchvision added — installs as its
    PyTorch version and a fourth number, so a machine running the first moves to it as to an
    upgrade, staged beside it, and may go back."""
    def a_set(release):
        return pytorch_install.PytorchSet(torch="2.15.0", python="3.12", system="macos", platform="aarch64",
                                          accelerator="mps", requirements=f"# {release}", size_bytes=1, macos="14.0",
                                          release=release)

    mac = pytorch_install.PytorchSource(Target(MACOS, "arm64"), python="3.12", sets=[a_set("2.15.0"), a_set("2.15.0.1")],
                                        macos=lambda: "15.1")
    assert (await mac.latest(None)).version == "2.15.0.1"
    assert (await mac.choose("2.15.0.1")).requirements == "# 2.15.0.1"
    assert (await mac.choose("2.15.0")).requirements == "# 2.15.0", "the version before, for a rollback"
    from gpm_agent.installs import older
    assert older("2.15.0", "2.15.0.1")
    plain = {"torch": "2.15.0", "python": "3.12", "system": "macos", "platform": "aarch64", "accelerator": "mps",
             "requirements": "", "size_bytes": 1}
    assert pytorch_install.PytorchSet.from_json(plain).version == "2.15.0", "a set of no revision is its PyTorch version"
    for bad in ("2.16.0", "2.15.0-1", "../2.15.0.1", "2.15.0.1.1"):
        with pytest.raises(ValueError, match="fourth number"):
            pytorch_install.PytorchSet.from_json({**plain, "release": bad})
    assert mac.latest_here() == "2.15.0.1", "known without asking anyone, so never stale (from review)"
    assert "import torchvision" in " ".join(pytorch_install.check_argv(pathlib.Path("/v"))) or \
        "__import__('torchvision')" in pytorch_install.check_argv(pathlib.Path("/v"))[-1], \
        "a version whose torchvision does not load is refused at its install"


def test_the_installed_server_is_the_packages_own_and_runs_isolated():
    assert pytorch_install.server_source() == (ROOT / "agent/src/gpm_agent/pytorch_server.py").read_bytes()
    argv = pytorch_install.server_argv("/v/venv/bin/python", "/v/pytorch_server.py", 8192, pathlib.Path("/s/plan.json"))
    assert argv == ["/v/venv/bin/python", "-I", "/v/pytorch_server.py", "--port", "8192", "--plan", "/s/plan.json"]


# --- the release's tool that makes the sets ---


def load_tool():
    path = ROOT / "tools" / "pytorch-lock"
    spec = importlib.util.spec_from_loader("pytorch_lock", importlib.machinery.SourceFileLoader("pytorch_lock", str(path)))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TOOL = load_tool()


def digest(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def stand_ins(extra=()):
    wheels = {
        ("torch", "2.15.0"): "torch-2.15.0-cp312-none-macosx_11_0_arm64.whl",
        ("diffusers", "0.43.0"): "diffusers-0.43.0-py3-none-any.whl",
        ("transformers", "5.24.1"): "transformers-5.24.1-py3-none-any.whl",
        ("safetensors", "0.8.0"): "safetensors-0.8.0-cp38-abi3-macosx_11_0_arm64.whl",
        ("accelerate", "1.16.0"): "accelerate-1.16.0-py3-none-any.whl",
        ("scipy", "1.18.1"): "scipy-1.18.1-cp312-cp312-macosx_14_0_arm64.whl",
        ("sentencepiece", "0.2.3"): "sentencepiece-0.2.3-cp312-cp312-macosx_11_0_arm64.whl",
        ("protobuf", "7.36.2"): "protobuf-7.36.2-cp310-abi3-macosx_11_0_universal2.whl",
        ("pillow", "13.0.0"): "pillow-13.0.0-cp312-cp312-macosx_11_0_arm64.whl",
        ("torchvision", "0.29.2"): "torchvision-0.29.2-cp312-cp312-macosx_11_0_arm64.whl",
        ("av", "19.0.2"): "av-19.0.2-cp312-abi3-macosx_14_0_arm64.whl",
        ("torchsde", "0.2.6"): "torchsde-0.2.6-py3-none-any.whl",
        ("voxcpm", "2.0.3"): "voxcpm-2.0.3-py3-none-any.whl",
        ("audioseal", "0.2.1"): "audioseal-0.2.1-py3-none-any.whl",
        ("semamba-torch", "0.1.0"): "semamba_torch-0.1.0-py3-none-any.whl",
        ("birefnet-torch", "0.1.0"): "birefnet_torch-0.1.0-py3-none-any.whl",
        **{(name, "1.0"): f"{name.replace('-', '_')}-1.0-py3-none-any.whl" for name in extra},
    }
    asked = []

    def compile(requirements, python, system, processor, level, index, exclude_newer, overrides=(), constraints=()):
        asked.append((requirements, system, processor, level, index, overrides, constraints))
        return "".join(f"{n}=={v} \\\n    --hash=sha256:{digest(f)}\n" for (n, v), f in wheels.items())

    def files(name, version):
        found = wheels[(name, version)]
        return [{"filename": found, "size": 10**8, "sha256": digest(found), "packagetype": "bdist_wheel"}]

    return compile, files, asked


def test_the_tool_locks_one_set_from_one_index_and_writes_what_it_resolved():
    compile, files, asked = stand_ins()
    locked = TOOL.lock("2.15.0", "3.12", "macos-aarch64-mps", compile=compile, files=files)
    assert asked[0][0][0] == "torch==2.15.0" and asked[0][1:5] == ("macos", "aarch64", "14.0", "https://pypi.org/simple")
    assert locked["versions"]["diffusers"] == "0.43.0" and locked["wheels"] == 16 and locked["size_bytes"] == 16 * 10**8
    assert locked["versions"]["torchvision"] == "0.29.2" and locked["release"] == "2.15.0"
    assert locked["versions"]["av"] == "19.0.2", "D264: PyAV, a clip's encoder, is asked for with the rest"
    assert "av" in asked[0][0]
    assert TOOL.file_name(locked) == "pytorch-2.15.0-py3.12-macos-aarch64-mps.json"


LINUX_WHEELS = {
    ("torch", "2.15.0"): ["torch-2.15.0-cp312-cp312-manylinux_2_28_x86_64.whl",
                          "torch-2.15.0-cp312-cp312-manylinux_2_28_aarch64.whl",
                          "torch-2.15.0-cp312-none-macosx_11_0_arm64.whl"],
    ("nvidia-cuda-runtime", "13.2.86"): ["nvidia_cuda_runtime-13.2.86-py3-none-manylinux_2_27_x86_64.whl"],
    ("triton", "3.9.0"): ["triton-3.9.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"],
    ("scipy", "1.18.1"): ["scipy-1.18.1-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
                          "scipy-1.18.1-cp312-cp312-macosx_14_0_arm64.whl"],
    ("av", "19.0.2"): ["av-19.0.2-cp312-abi3-manylinux_2_28_x86_64.whl"],
}
#: The Mac set a Linux set is held to (D294): its libraries, and a dependency both hold.
MAC_PINS = {"torch": "2.15.0", "diffusers": "0.43.0", "transformers": "5.24.1", "safetensors": "0.8.0",
            "accelerate": "1.16.0", "scipy": "1.18.1", "sentencepiece": "0.2.3", "protobuf": "7.36.2", "pillow": "13.0.0",
            "torchvision": "0.29.2", "av": "19.0.2", "torchsde": "0.2.6", "voxcpm": "2.0.3", "audioseal": "0.2.1",
            "semamba-torch": "0.1.0", "birefnet-torch": "0.1.0", "regex": "2026.11.25"}


def linux_stand_ins(runtime=("nvidia-cuda-runtime", "13.2.86"), *, resolves_from="2.31", moved=None, mac_only=()):
    """uv and PyPI for a Linux set: uv refuses every glibc below `resolves_from` and pins what the
    Mac set holds (or `moved`, where it would not), with CUDA's runtime and PyTorch's compiler beside."""
    wheels = {**{(name, pinned): [f"{name.replace('-', '_')}-{pinned}-py3-none-any.whl"] for name, pinned in MAC_PINS.items()},
              **LINUX_WHEELS}
    wheels.pop(("nvidia-cuda-runtime", "13.2.86"))
    wheels[runtime] = [f"{runtime[0].replace('-', '_')}-{runtime[1]}-py3-none-manylinux_2_27_x86_64.whl"]
    for name in mac_only:
        wheels[(name, MAC_PINS[name])] = [f"{name}-{MAC_PINS[name]}-cp312-cp312-macosx_14_0_arm64.whl"]
    pins = {**MAC_PINS, **(moved or {}), runtime[0]: runtime[1], "triton": "3.9.0"}
    asked = []

    def compile(requirements, python, system, processor, level, index, exclude_newer, overrides=(), constraints=()):
        asked.append((requirements, system, processor, level, constraints))
        if tuple(map(int, level.split("."))) < tuple(map(int, resolves_from.split("."))):
            raise TOOL.LockFailed(f"Because llguidance has no wheels with a matching platform tag (glibc {level})")
        return "".join(f"{n}=={v}" + "".join(f" \\\n    --hash=sha256:{digest(f)}" for f in wheels.get((n, v), [n]))
                       + "\n" for n, v in pins.items())

    def files(name, version):
        return [{"filename": f, "size": 10**8, "sha256": digest(f), "packagetype": "bdist_wheel"} for f in wheels[(name, version)]]

    return compile, files, asked


def test_the_tool_locks_a_linux_cuda_set_at_the_oldest_glibc_its_wheels_are_for_with_the_least_driver():
    compile, files, asked = linux_stand_ins()
    locked = TOOL.lock("2.15.0", "3.12", "linux-x86_64-cuda", compile=compile, files=files, release="2.15.0.3",
                       matching=MAC_PINS, matching_target="macos-aarch64-mps")
    assert [level for _, _, _, level, _ in asked] == ["2.28", "2.31"], "tried from the oldest glibc up"
    assert (locked["system"], locked["platform"], locked["accelerator"], locked["glibc"]) == ("linux", "x86_64", "cuda", "2.31")
    assert (locked["driver_floor"], locked["cuda_runtime"]) == ("580.65.06", "13.2.86") and "macos" not in locked
    assert digest("torch-2.15.0-cp312-cp312-manylinux_2_28_x86_64.whl") in locked["requirements"]
    assert digest("torch-2.15.0-cp312-none-macosx_11_0_arm64.whl") not in locked["requirements"]
    assert digest("scipy-1.18.1-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.whl") in locked["requirements"]
    assert TOOL.file_name(locked) == "pytorch-2.15.0.3-py3.12-linux-x86_64-cuda.json"
    assert locked["min_capability"] == "7.5", "x86_64's floor, by PyTorch's build table (from review)"
    assert pytorch_install.PytorchSet.from_json(json.loads(json.dumps(locked))) == pytorch_install.PytorchSet(
        torch="2.15.0", python="3.12", system="linux", platform="x86_64", accelerator="cuda",
        requirements=locked["requirements"], size_bytes=locked["size_bytes"], release="2.15.0.3", glibc="2.31",
        driver_floor="580.65.06", cuda_runtime="13.2.86", min_capability="7.5")
    assert TOOL.TARGETS["linux-aarch64-cuda"][4] == (8, 0) and TOOL.TARGETS["macos-aarch64-mps"][4] is None


def test_a_linux_target_is_never_resolved_on_its_own():
    """From review: a Linux set is always held to the Mac set of its release — never resolved
    free, which would give it versions the class list (D236) was not read from."""
    compile, files, asked = linux_stand_ins()
    with pytest.raises(TOOL.LockFailed, match="never resolved on its own"):
        TOOL.lock("2.15.0", "3.12", "linux-x86_64-cuda", compile=compile, files=files)
    with pytest.raises(TOOL.LockFailed, match="never resolved on its own"):
        TOOL.lock("2.15.0", "3.12", "linux-x86_64-cuda", compile=compile, files=files, release="2.15.0.3", keep=MAC_PINS)
    assert asked == []


def test_the_tool_makes_the_macs_sets_alone_unless_told_what_to_hold_linux_to(tmp_path, capsys):
    compile, files, asked = stand_ins()
    assert TOOL.main(["2.15.0", "--python", "3.12", "--out", str(tmp_path)], compile=compile, files=files,
                     clock=lambda: "2026-12-06T00:00:00Z") == 0
    assert {system for _, system, *_ in asked} == {"macos"}
    assert [p.name for p in tmp_path.iterdir()] == ["pytorch-2.15.0-py3.12-macos-aarch64-mps.json"]
    for named in (["--target", "linux-x86_64-cuda"], ["--target", "macos-aarch64-mps", "linux-aarch64-cuda"]):
        with pytest.raises(SystemExit):
            TOOL.main(["2.15.0", "--python", "3.12", *named, "--out", str(tmp_path)], compile=compile, files=files)
        assert "never resolved on its own" in capsys.readouterr().err


def write_set(folder, release, target, pins):
    system, platform, accelerator = TOOL.TARGETS[target][:3]
    requirements = "".join(f"{name}=={pinned} \\\n    --hash=sha256:{digest(name)}\n" for name, pinned in pins.items())
    (folder / f"pytorch-{release}-py3.12-{system}-{platform}-{accelerator}.json").write_text(json.dumps(
        {"torch": "2.15.0", "release": release, "python": "3.12", "system": system, "platform": platform,
         "accelerator": accelerator, "requirements": requirements}))


def test_a_linux_sets_revision_keeps_its_own_linux_only_pins_and_the_macs(tmp_path):
    """From review, D240: a revision of a Linux set is held to the release's Mac set and to the
    Linux set it revises — CUDA's packages and triton, which the Mac's does not hold, stay where
    they were."""
    compile, files, asked = linux_stand_ins()
    write_set(tmp_path, "2.15.0.3", "linux-x86_64-cuda", {**MAC_PINS, "nvidia-cuda-runtime": "13.2.86", "triton": "3.9.0"})
    write_set(tmp_path, "2.15.0.4", "macos-aarch64-mps", MAC_PINS)
    assert TOOL.main(["2.15.0", "--release", "2.15.0.4", "--python", "3.12", "--keep-versions-from", "macos-aarch64-mps",
                      "--target", "linux-x86_64-cuda", "--out", str(tmp_path)], compile=compile, files=files,
                     clock=lambda: "2026-12-06T00:00:00Z") == 0
    requirements, _, _, _, constraints = asked[-1]
    assert {"nvidia-cuda-runtime==13.2.86", "triton==3.9.0"} <= set(constraints), "the Linux set's own, held"
    assert {f"{name}=={pinned}" for name, pinned in MAC_PINS.items()} <= set(constraints), "and the Mac's"
    assert not [r for r in requirements if r.startswith(("triton", "nvidia-", "regex"))], "held, never asked for"
    assert json.loads((tmp_path / "pytorch-2.15.0.4-py3.12-linux-x86_64-cuda.json").read_text())["release"] == "2.15.0.4"


def test_a_linux_revision_whose_own_set_and_the_macs_disagree_or_that_moves_a_pin_is_refused():
    compile, files, _ = linux_stand_ins()
    linux_only = {"nvidia-cuda-runtime": "13.2.86", "triton": "3.9.0"}
    with pytest.raises(TOOL.LockFailed, match=r"hold regex 2026.12.1 \(the other 2026.11.25\): a revision keeps both, "
                                              "and they disagree"):
        TOOL.lock("2.15.0", "3.12", "linux-x86_64-cuda", compile=compile, files=files, release="2.15.0.4",
                  matching=MAC_PINS, matching_target="macos-aarch64-mps",
                  keep={**MAC_PINS, "regex": "2026.12.1", **linux_only})
    with pytest.raises(TOOL.LockFailed, match=r"moves triton 3.9.0 \(not 3.8.0\) from the macos-aarch64-mps set it is "
                                              "held to or the set being revised"):
        TOOL.lock("2.15.0", "3.12", "linux-x86_64-cuda", compile=compile, files=files, release="2.15.0.4",
                  matching=MAC_PINS, matching_target="macos-aarch64-mps", keep={**MAC_PINS, "triton": "3.8.0"})
    locked = TOOL.lock("2.15.0", "3.12", "linux-x86_64-cuda", compile=compile, files=files, release="2.15.0.4",
                       matching=MAC_PINS, matching_target="macos-aarch64-mps", keep={**MAC_PINS, **linux_only})
    assert locked["release"] == "2.15.0.4"


def test_a_linux_set_is_held_to_every_version_of_the_mac_set_of_its_release():
    """D294: the libraries are asked for pinned, and every package the Mac set holds is a
    constraint — a version where the resolution holds the package, never one it adds."""
    compile, files, asked = linux_stand_ins()
    locked = TOOL.lock("2.15.0", "3.12", "linux-x86_64-cuda", compile=compile, files=files, release="2.15.0.3",
                       matching=MAC_PINS, matching_target="macos-aarch64-mps")
    requirements, _, _, _, constraints = asked[-1]
    assert {"diffusers==0.43.0", "transformers==5.24.1", "torchvision==0.29.2", "av==19.0.2"} <= set(requirements)
    assert "regex==2026.11.25" not in requirements, "a dependency is held, not asked for"
    assert set(constraints) == {f"{name}=={pinned}" for name, pinned in MAC_PINS.items()}
    assert locked["versions"] == {name: MAC_PINS[name] for name in locked["versions"]}

    strays, _, _ = linux_stand_ins(moved={"regex": "2026.12.1"})
    with pytest.raises(TOOL.LockFailed, match=r"moves regex 2026.12.1 \(not 2026.11.25\) from the macos-aarch64-mps set"):
        TOOL.lock("2.15.0", "3.12", "linux-x86_64-cuda", compile=strays, files=files, matching=MAC_PINS,
                  matching_target="macos-aarch64-mps")
    without = {k: v for k, v in MAC_PINS.items() if k != "torchvision"}
    with pytest.raises(TOOL.LockFailed, match="the macos-aarch64-mps set it is held to holds no torchvision"):
        TOOL.lock("2.15.0", "3.12", "linux-x86_64-cuda", compile=compile, files=files, matching=without,
                  matching_target="macos-aarch64-mps")
    with pytest.raises(TOOL.LockFailed, match="not both"):
        TOOL.lock("2.15.0", "3.12", "linux-x86_64-cuda", compile=compile, files=files, matching=MAC_PINS, keep=MAC_PINS)
    with pytest.raises(TOOL.LockFailed, match="holds voxcpm at another version"):
        TOOL.lock("2.15.0", "3.12", "linux-x86_64-cuda", compile=compile, files=files,
                  matching={**MAC_PINS, "voxcpm": "2.0.2"})


def test_a_version_the_mac_set_pins_with_no_wheel_for_linux_refuses_the_set():
    compile, files, _ = linux_stand_ins(resolves_from="9.99")
    with pytest.raises(TOOL.LockFailed, match="(?s)do not resolve for Python 3.12 on linux-x86_64-cuda, every version of "
                                              "the macos-aarch64-mps set it is held to held:.*glibc 2.28: Because"):
        TOOL.lock("2.15.0", "3.12", "linux-x86_64-cuda", compile=compile, files=files, matching=MAC_PINS,
                  matching_target="macos-aarch64-mps")
    compile, files, _ = linux_stand_ins(mac_only=("sentencepiece",))
    with pytest.raises(TOOL.LockFailed, match="sentencepiece 0.2.3 has no wheel for Python 3.12 on linux-x86_64-cuda "
                                              "with glibc 2.31"):
        TOOL.lock("2.15.0", "3.12", "linux-x86_64-cuda", compile=compile, files=files, matching=MAC_PINS)


@pytest.mark.parametrize("runtime", [("nvidia-cuda-runtime-cu12", "12.9.79"), ("nvidia-cuda-runtime", "14.0.20")])
def test_a_linux_set_of_another_cuda_than_13_is_refused(runtime):
    """The owner's CUDA 13 only (D294): the agent's floor of compute capability 7.5 is CUDA 13's."""
    compile, files, _ = linux_stand_ins(runtime)
    with pytest.raises(TOOL.LockFailed, match="the sets are for CUDA 13"):
        TOOL.lock("2.15.0", "3.12", "linux-x86_64-cuda", compile=compile, files=files, matching=MAC_PINS)


def test_the_tool_holds_a_releases_linux_sets_to_its_mac_sets_and_writes_them(tmp_path, capsys):
    compile, files, asked = linux_stand_ins()
    mac_requirements = "".join(f"{name}=={pinned} \\\n    --hash=sha256:{'0' * 64}\n" for name, pinned in MAC_PINS.items())
    (tmp_path / "pytorch-2.15.0.3-py3.12-macos-aarch64-mps.json").write_text(json.dumps(
        {"torch": "2.15.0", "release": "2.15.0.3", "requirements": mac_requirements}))
    assert TOOL.main(["2.15.0", "--release", "2.15.0.3", "--python", "3.12", "--keep-versions-from", "macos-aarch64-mps",
                      "--target", "linux-x86_64-cuda", "--out", str(tmp_path)], compile=compile, files=files,
                     clock=lambda: "2026-12-06T00:00:00Z") == 0
    written = json.loads((tmp_path / "pytorch-2.15.0.3-py3.12-linux-x86_64-cuda.json").read_text())
    assert written["release"] == "2.15.0.3" and written["glibc"] == "2.31"
    assert "glibc 2.31, CUDA 13.2.86, driver 580.65.06 or later" in capsys.readouterr().out
    assert set(asked[-1][4]) == {f"{name}=={pinned}" for name, pinned in MAC_PINS.items()}
    # No Mac set of the release for that Python: nothing to hold to, nothing written.
    assert TOOL.main(["2.15.0", "--release", "2.15.0.3", "--python", "3.13", "--keep-versions-from", "macos-aarch64-mps",
                      "--out", str(tmp_path)], compile=compile, files=files) == 1
    assert "no set of PyTorch 2.15.0.3 for Python 3.13 on macos-aarch64-mps" in capsys.readouterr().err
    for refused in (["--keep-versions-from", "macos-aarch64-mps", "--target", "macos-aarch64-mps"],
                    ["--release", "2.15.0.3", "--keep-versions", "--keep-versions-from", "macos-aarch64-mps"]):
        with pytest.raises(SystemExit):
            TOOL.main(["2.15.0", *refused, "--out", str(tmp_path)], compile=compile, files=files)


def test_a_revised_set_is_named_by_its_release_and_keeps_the_versions_asked(tmp_path):
    """D240: a set changed after a release carried it installs as a newer engine version, and
    pins the libraries it already held."""
    compile, files, asked = stand_ins()
    base = TOOL.lock("2.15.0", "3.12", "macos-aarch64-mps", compile=compile, files=files)
    (tmp_path / "pytorch-2.15.0-py3.12-macos-aarch64-mps.json").write_text(json.dumps(
        {**base, "requirements": base["requirements"].replace("torchvision==0.29.2", "regex==2026.11.25")}))
    keep = TOOL.kept_versions(tmp_path, "2.15.0", "3.12", "macos-aarch64-mps")
    assert keep["diffusers"] == "0.43.0" and keep["regex"] == "2026.11.25", \
        "every package the set holds, its dependencies' too: from review, they floated"
    locked = TOOL.lock("2.15.0", "3.12", "macos-aarch64-mps", compile=compile, files=files, release="2.15.0.1", keep=keep)
    asked_for = asked[-1][0]
    assert {"diffusers==0.43.0", "transformers==5.24.1", "regex==2026.11.25", "torchvision"} <= set(asked_for)
    assert locked["torch"] == "2.15.0" and locked["release"] == "2.15.0.1"
    assert TOOL.file_name(locked) == "pytorch-2.15.0.1-py3.12-macos-aarch64-mps.json"
    for bad in ("2.15.1", "2.15.0-2", "2.15.0.0"):
        with pytest.raises(TOOL.LockFailed, match="fourth number"):
            TOOL.lock("2.15.0", "3.12", "macos-aarch64-mps", compile=compile, files=files, release=bad)


def test_the_tool_never_writes_over_a_carried_set_with_other_pins(tmp_path, capsys):
    """From review: a run of the same version would have rewritten a set machines installed."""
    compile, files, _ = stand_ins()
    path = tmp_path / "pytorch-2.15.0-py3.12-macos-aarch64-mps.json"
    path.write_text(json.dumps({"torch": "2.15.0", "requirements": "torch==2.15.0 \\\n    --hash=sha256:00\n"}))
    assert TOOL.main(["2.15.0", "--python", "3.12", "--target", "macos-aarch64-mps", "--out", str(tmp_path)],
                     compile=compile, files=files, clock=lambda: "2026-12-02T00:00:00Z") == 1
    assert "a change to it is a revision" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        TOOL.main(["2.15.0", "--keep-versions", "--out", str(tmp_path)], compile=compile, files=files)


@pytest.mark.parametrize("pulled_in", ["kernels", "bitsandbytes", "peft", "torchao", "optimum-quanto"])
def test_the_tool_refuses_a_resolution_that_pulls_in_a_quantiser_kernels_or_adapters(pulled_in):
    compile, files, _ = stand_ins([pulled_in])
    with pytest.raises(TOOL.LockFailed, match=f"pulls in {pulled_in}"):
        TOOL.lock("2.15.0", "3.12", "macos-aarch64-mps", compile=compile, files=files)


def test_a_model_package_is_pinned_and_its_unused_dependencies_left_out():
    """S24, D265: VoxCPM2's package is in the set at the version read, and the
    dependencies it declares and never imports — its web demo, training, recogniser, denoiser —
    are left out of uv's resolution by overrides no platform matches."""
    compile, files, asked = stand_ins()
    locked = TOOL.lock("2.15.0", "3.12", "macos-aarch64-mps", compile=compile, files=files)
    assert "voxcpm==2.0.3" in asked[-1][0] and locked["versions"]["voxcpm"] == "2.0.3"
    overrides = asked[-1][5]
    assert "gradio ; sys_platform == 'never'" in overrides and "funasr ; sys_platform == 'never'" in overrides
    assert not [o for o in overrides if o.split(" ;")[0] in ("torch", "torchaudio", "librosa", "transformers",
                                                              "soundfile", "safetensors", "einops", "pydantic")]
    held, _, _ = stand_ins(["gradio"])
    with pytest.raises(TOOL.LockFailed, match="holds gradio"):
        TOOL.lock("2.15.0", "3.12", "macos-aarch64-mps", compile=held, files=files)
    with pytest.raises(TOOL.LockFailed, match="holds simplejson, which a package's unused dependencies"):
        TOOL.lock("2.15.0", "3.12", "macos-aarch64-mps", compile=compile, files=files, release="2.15.0.2",
                  keep={"torch": "2.15.0", "simplejson": "3.20.1"})
    with pytest.raises(TOOL.LockFailed, match="holds voxcpm at another version"):
        TOOL.lock("2.15.0", "3.12", "macos-aarch64-mps", compile=compile, files=files, release="2.15.0.2",
                  keep={"torch": "2.15.0", "voxcpm": "2.0.2"})


def test_the_speech_set_keeps_every_pin_of_the_set_it_revises():
    """D240's rule for the speech set (D265): 2.15.0.2 is 2.15.0.1 with VoxCPM2's package and
    what it imports added, nothing that was there moved, and none of what it leaves out."""
    sets = ROOT / "agent/src/gpm_agent/pytorch_sets"
    for python in ("3.11", "3.12", "3.13", "3.14"):
        before = TOOL.V.parse_compiled(json.loads((sets / f"pytorch-2.15.0.1-py{python}-macos-aarch64-mps.json")
                                                  .read_text())["requirements"])
        locked = json.loads((sets / f"pytorch-2.15.0.2-py{python}-macos-aarch64-mps.json").read_text())
        after = TOOL.V.parse_compiled(locked["requirements"])
        assert {k: after.get(k) for k in before} == before, python
        added = set(after) - set(before)
        assert {"voxcpm", "torchaudio", "librosa", "soundfile", "einops"} <= added, python
        assert not added & {"gradio", "funasr", "modelscope", "datasets", "matplotlib", "torchcodec", "spaces"}
        assert locked["release"] == "2.15.0.2" and locked["versions"]["voxcpm"] == "2.0.3"


def test_the_watermark_set_adds_audioseal_and_what_it_imports_and_pyav_and_moves_nothing():
    """D266 and D264, by D240's rule: 2.15.0.3 is 2.15.0.2 with AudioSeal's package and omegaconf,
    which its builder imports, and PyAV, a clip's encoder — nothing that was there moved, nothing
    else added."""
    sets = ROOT / "agent/src/gpm_agent/pytorch_sets"
    for python in ("3.11", "3.12", "3.13", "3.14"):
        before = TOOL.V.parse_compiled(json.loads((sets / f"pytorch-2.15.0.2-py{python}-macos-aarch64-mps.json")
                                                  .read_text())["requirements"])
        locked = json.loads((sets / f"pytorch-2.15.0.3-py{python}-macos-aarch64-mps.json").read_text())
        after = TOOL.V.parse_compiled(locked["requirements"])
        assert {k: after.get(k) for k in before} == before, python
        assert set(after) - set(before) == {"audioseal", "omegaconf", "av"}, python
        assert locked["release"] == "2.15.0.3" and locked["versions"]["audioseal"] == "0.2.1"
        assert locked["versions"]["av"] == ("18.1.1" if python == "3.11" else "19.0.2"), "uv.lock's PyAV (D264)"
    assert TOOL.PACKAGES["audioseal"] == ("0.2.1", ()), "every dependency it declares is imported: none left out"


def test_an_install_is_refused_where_audioseal_does_not_import():
    argv = pytorch_install.check_argv(pathlib.Path("/v"))[-1]
    assert "__import__('audioseal.builder')" in argv and "__import__('voxcpm.model.voxcpm2')" in argv
    source = (ROOT / "agent/src/gpm_agent/pytorch_engine.py").read_text()
    assert "__import__('audioseal.builder')" in source, "checked again before the server starts"


def test_the_scheduler_set_adds_torchsde_and_trampoline_on_every_target_and_moves_nothing():
    """D356, by D240's rule: 2.15.0.4 is 2.15.0.3 with torchsde — without which diffusers
    does not export `CosineDPMSolverMultistepScheduler`, Stable Audio Open 1.0's own — and
    trampoline, its one dependency the set did not hold; on the Mac's, CUDA's and ROCm's sets alike,
    nothing that was there moved and nothing else added, and the class file admits the scheduler."""
    sets = ROOT / "agent/src/gpm_agent/pytorch_sets"
    for target in ("macos-aarch64-mps", "linux-x86_64-cuda", "linux-aarch64-cuda", "linux-x86_64-rocm"):
        for python in ("3.11", "3.12", "3.13", "3.14"):
            before = json.loads((sets / f"pytorch-2.15.0.3-py{python}-{target}.json").read_text())
            locked = json.loads((sets / f"pytorch-2.15.0.4-py{python}-{target}.json").read_text())
            old, new = (TOOL.V.parse_compiled(s["requirements"]) for s in (before, locked))
            assert {k: new.get(k) for k in old} == old, (target, python)
            assert set(new) - set(old) == {"torchsde", "trampoline"}, (target, python)
            assert new["torchsde"][0] == "0.2.6" and new["trampoline"][0] == "0.1.2"
            assert locked["release"] == "2.15.0.4" and locked["versions"]["torchsde"] == "0.2.6"
            assert locked.get("devices") == before.get("devices"), "AMD's per-card wheels unchanged"
    assert "torchsde" in TOOL.ALSO
    assert pytorch_builds.library()["classes"]["diffusers"]["CosineDPMSolverMultistepScheduler"] == "scheduler"


#: semamba-torch 0.1.0's one wheel on PyPI, as PyPI gives its digest (D363).
SEMAMBA_WHEEL = "2aef4ee027a2673c418d7775c153cdeb686450c293c0acf2e36b03c86a93c489"


def test_the_network_package_set_adds_semamba_torch_by_digest_on_every_target_and_moves_nothing():
    """D363, by D240's rule: 2.15.0.5 is 2.15.0.4 with semamba-torch 0.1.0 — RE-USE's
    network, now outside GPM — pinned to its published wheel's digest; on the Mac's, CUDA's and
    ROCm's sets alike, nothing that was there moved and nothing else added (what it declares, torch
    and safetensors, the sets held already). The newest set is chosen like any other."""
    sets = ROOT / "agent/src/gpm_agent/pytorch_sets"
    for target in ("macos-aarch64-mps", "linux-x86_64-cuda", "linux-aarch64-cuda", "linux-x86_64-rocm"):
        for python in ("3.11", "3.12", "3.13", "3.14"):
            before = json.loads((sets / f"pytorch-2.15.0.4-py{python}-{target}.json").read_text())
            locked = json.loads((sets / f"pytorch-2.15.0.5-py{python}-{target}.json").read_text())
            old, new = (TOOL.V.parse_compiled(s["requirements"]) for s in (before, locked))
            assert {k: new.get(k) for k in old} == old, (target, python)
            assert set(new) - set(old) == {"semamba-torch"}, (target, python)
            assert new["semamba-torch"] == ("0.1.0", {SEMAMBA_WHEEL}), (target, python)
            assert locked["release"] == "2.15.0.5" and locked["versions"]["semamba-torch"] == "0.1.0"
            assert locked["wheels"] == before["wheels"] + 1
            assert locked.get("devices") == before.get("devices"), "AMD's per-card wheels unchanged"
    assert TOOL.PACKAGES["semamba-torch"] == ("0.1.0", ()), "every dependency it declares is imported: none left out"


#: birefnet-torch 0.1.0's one wheel on PyPI, as PyPI gives its digest (D386).
BIREFNET_WHEEL = "9284c336b82e214110ec0e32661dd6f7e53d1bffc200e835884b5041f15cbeb6"


def test_the_cutout_network_package_set_adds_birefnet_torch_by_digest_on_every_target_and_moves_nothing():
    """D386, by D240's rule: 2.15.0.6 is 2.15.0.5 with birefnet-torch 0.1.0 — BiRefNet's network,
    outside GPM (D363's rule) — pinned to its published wheel's digest; on the Mac's, CUDA's and
    ROCm's sets alike, nothing that was there moved and nothing else added (what it declares, torch
    and torchvision, the sets held already). The newest set is chosen like any other."""
    sets = ROOT / "agent/src/gpm_agent/pytorch_sets"
    for target in ("macos-aarch64-mps", "linux-x86_64-cuda", "linux-aarch64-cuda", "linux-x86_64-rocm"):
        for python in ("3.11", "3.12", "3.13", "3.14"):
            before = json.loads((sets / f"pytorch-2.15.0.5-py{python}-{target}.json").read_text())
            locked = json.loads((sets / f"pytorch-2.15.0.6-py{python}-{target}.json").read_text())
            old, new = (TOOL.V.parse_compiled(s["requirements"]) for s in (before, locked))
            assert {k: new.get(k) for k in old} == old, (target, python)
            assert set(new) - set(old) == {"birefnet-torch"}, (target, python)
            assert new["birefnet-torch"] == ("0.1.0", {BIREFNET_WHEEL}), (target, python)
            assert locked["release"] == "2.15.0.6" and locked["versions"]["birefnet-torch"] == "0.1.0"
            assert locked["wheels"] == before["wheels"] + 1
            assert locked.get("devices") == before.get("devices"), "AMD's per-card wheels unchanged"
    assert TOOL.PACKAGES["birefnet-torch"] == ("0.1.0", ()), "every dependency it declares is imported: none left out"
    mac = pytorch_install.PytorchSource(Target(MACOS, "arm64"), python="3.12", macos=lambda: "15.1")
    assert mac.latest_here() == "2.15.0.6"


def test_an_install_is_refused_where_the_network_package_does_not_import():
    argv = pytorch_install.check_argv(pathlib.Path("/v"))[-1]
    source = (ROOT / "agent/src/gpm_agent/pytorch_engine.py").read_text()
    for imported in ("__import__('semamba_torch.inference')", "__import__('birefnet_torch.network')",
                     "__import__('birefnet_torch.inference')"):
        assert imported in argv, imported
        assert imported in source, f"{imported}: checked again before the server starts"


def test_an_install_is_refused_where_torchsde_does_not_import():
    argv = pytorch_install.check_argv(pathlib.Path("/v"))[-1]
    assert "__import__('torchsde')" in argv
    source = (ROOT / "agent/src/gpm_agent/pytorch_engine.py").read_text()
    assert "__import__('torchsde')" in source, "checked again before the server starts"


def speech_repository() -> dict[str, bytes]:
    """A converted speech build (D265 to D267): VoxCPM2's files, its watermark and its Hebrew step."""
    return {
        "config.json": json.dumps({"architecture": "voxcpm2"}).encode(), "model.safetensors": b"m" * 40,
        "audiovae.safetensors": b"a" * 20, "tokenizer.json": b'{"model": {"type": "BPE"}}',
        "tokenizer_config.json": json.dumps({"tokenizer_class": "LlamaTokenizerFast"}).encode(),
        "README.md": b"# speech", "watermark/config.json": json.dumps({"architecture": "audioseal_wm"}).encode(),
        "watermark/generator.safetensors": b"g" * 10,
        "hebrew/config.json": json.dumps({"architectures": ["PhonikudModel"], "model_type": "bert"}).encode(),
        "hebrew/model.safetensors": b"h" * 30, "hebrew/tokenizer.json": b'{"model": {"type": "WordPiece"}}',
    }


SPEECH_SPEC = {"engine": "pytorch", "task": "text-to-speech", "dtype": "float32",
               "weights": [{"hub": REPO, "revision": COMMIT, "include": None, "role": "main"}]}


async def test_a_speech_builds_plan_is_its_speech_shape_its_parts_and_voices_and_no_predict_shape(tmp_path):
    engine = engine_for(tmp_path, hub=Hub(speech_repository()), spec=SPEECH_SPEC)
    await pull(engine)
    engine.set_residency("pinned")
    engine._wanted = {TAG}
    build = engine._plan()["builds"][TAG]
    task = pytorch_builds.tasks()["text-to-speech"]
    assert "inputs" not in build, "no predict shape: the server's /v1/predict has nothing to take (D268)"
    assert build["speech"] == task["speech"]["inputs"] and build["deadline_s"] == task["speech"]["deadline_s"]
    assert build["parts"] == ["hebrew", "watermark"] and build["voices"] == {"default": {"seed": 1}}
    assert build["pipeline"] == "VoxCPM2Model"


def sound_repository() -> dict[str, bytes]:
    """A small pipeline shaped like Stable Audio Open's (D347): a T5 encoder and its
    projection, a DiT and an Oobleck decoder, the scheduler its own `model_index.json` names
    (D356), and a pickle at the root that is never fetched."""
    return {
        "model_index.json": json.dumps({
            "_class_name": "StableAudioPipeline", "_diffusers_version": "0.43.0",
            "projection_model": ["stable_audio", "StableAudioProjectionModel"],
            "scheduler": ["diffusers", "CosineDPMSolverMultistepScheduler"],
            "text_encoder": ["transformers", "T5EncoderModel"], "tokenizer": ["transformers", "T5TokenizerFast"],
            "transformer": ["diffusers", "StableAudioDiTModel"], "vae": ["diffusers", "AutoencoderOobleck"]}).encode(),
        "model.ckpt": b"p" * 50,
        "projection_model/config.json": json.dumps({"_class_name": "StableAudioProjectionModel"}).encode(),
        "projection_model/diffusion_pytorch_model.safetensors": b"j" * 10,
        "scheduler/scheduler_config.json": json.dumps({"_class_name": "CosineDPMSolverMultistepScheduler"}).encode(),
        "text_encoder/config.json": json.dumps({"architectures": ["T5EncoderModel"]}).encode(),
        "text_encoder/model.safetensors": b"t" * 30,
        "tokenizer/spiece.model": b"s" * 5, "tokenizer/tokenizer.json": b'{"model": {"type": "Unigram"}}',
        "tokenizer/tokenizer_config.json": json.dumps({"tokenizer_class": "T5Tokenizer"}).encode(),
        "transformer/config.json": json.dumps({"_class_name": "StableAudioDiTModel"}).encode(),
        "transformer/diffusion_pytorch_model.safetensors": b"d" * 40,
        "vae/config.json": json.dumps({"_class_name": "AutoencoderOobleck", "sampling_rate": 44100}).encode(),
        "vae/diffusion_pytorch_model.safetensors": b"v" * 20,
    }


async def test_a_sound_builds_plan_is_its_sound_shape_and_no_predict_shape(tmp_path):
    spec = {"engine": "pytorch", "task": "text-to-audio", "dtype": "float32",
            "weights": [{"hub": REPO, "revision": COMMIT, "include": None, "role": "main"}]}
    engine = engine_for(tmp_path, hub=Hub(sound_repository()), spec=spec)
    await pull(engine)
    engine.set_residency("pinned")
    engine._wanted = {TAG}
    build = engine._plan()["builds"][TAG]
    task = pytorch_builds.tasks()["text-to-audio"]
    assert "inputs" not in build, "no predict shape: the server's /v1/predict has nothing to take (D347)"
    assert build["sounds"] == task["sounds"]["inputs"] and build["deadline_s"] == task["sounds"]["deadline_s"]
    assert build["pipeline"] == "StableAudioPipeline" and "speech" not in build


async def test_half_a_part_is_never_fetched(tmp_path):
    """`*.json` reaches into the folders: the Hebrew step's JSON without its weights is half a part."""
    include = ["*.json", "model.safetensors", "audiovae.safetensors", "watermark/*"]
    spec = {**SPEECH_SPEC, "weights": [{**SPEECH_SPEC["weights"][0], "include": include}]}
    hub = Hub(speech_repository())
    with pytest.raises(Exception, match="a part is taken whole or not at all"):
        await pull(engine_for(tmp_path, hub=hub, spec=spec))
    assert not [p for p in hub.fetched() if p.endswith(".safetensors")], "refused before any weights move"


async def test_a_speech_build_without_its_hebrew_step_plans_its_watermark_alone(tmp_path):
    files = {k: v for k, v in speech_repository().items() if not k.startswith("hebrew/")}
    engine = engine_for(tmp_path, hub=Hub(files), spec=SPEECH_SPEC)
    await pull(engine)
    engine.set_residency("pinned")
    engine._wanted = {TAG}
    assert engine._plan()["builds"][TAG]["parts"] == ["watermark"]


def test_the_tool_writes_nothing_unless_every_set_is_made(tmp_path):
    compile, files, _ = stand_ins(["kernels"])
    assert TOOL.main(["2.15.0", "--python", "3.12", "--target", "macos-aarch64-mps", "--out", str(tmp_path)],
                     compile=compile, files=files, clock=lambda: "2026-11-30T00:00:00Z") == 1
    assert list(tmp_path.iterdir()) == []



# --- found in review ---


async def test_an_agent_started_again_keeps_the_running_server_and_its_pinned_builds(tmp_path):
    engine = with_fake_server(await fetched_engine(tmp_path), tmp_path)
    try:
        async with client(engine) as c:
            await engine.hold(c, TAG, pinned=True)
            pid = engine._current()["pid"]
            again = PytorchFacts(engine.settings, hub_transport=Hub().transport())
            again._program = engine._program
            again.set_specs({TAG: checked_spec(TAG, SPEC)})
            again.set_residency("pinned")
            await again.keep_only(c, [TAG])  # the pins file says it is held: no hold comes
            assert again._current()["pid"] == pid, "not stopped"
            assert (await again.describe(c))["models_loaded"] == [TAG]
    finally:
        await engine._stop()


async def test_a_build_refused_on_the_machine_is_not_reported_on_disk_and_a_finders_file_is_no_refusal(tmp_path):
    engine = engine_for(tmp_path)
    await pull(engine)
    directory = tmp_path / "models" / directory_name(engine.specs[TAG])
    (directory / "unet" / ".DS_Store").write_bytes(b"\0")
    async with client(engine) as c:
        assert [m["tag"] for m in (await engine.describe(c))["models_on_disk"]] == [TAG]
        (directory / "unet" / "loader.py").write_text("import os")
        facts = await engine.describe(c)
        assert facts["models_on_disk"] == [], "an on_demand host is not made routable for a refused build"
        assert "Python code" in facts["models_failed"][TAG]
        (directory / "unet" / "loader.py").unlink()
        facts = await engine.describe(c)
        assert [m["tag"] for m in facts["models_on_disk"]] == [TAG] and TAG not in facts["models_failed"], \
            "checked again once the tree changed"



async def test_a_peak_in_turns_is_kept_apart_and_never_reported_to_the_pool_as_the_builds(tmp_path):
    engine = with_fake_server(await fetched_engine(tmp_path, spec={**SPEC, "memory_bytes": 9 * GB}), tmp_path,
                              holds=7 * GB, grows=11 * GB)
    directory = directory_name(engine.specs[TAG])
    try:
        async with client(engine) as c:
            await engine.hold(c, TAG, pinned=True)
            engine._in_turns = {TAG}  # as a plan in turns leaves it
            answer = await c.post("/v1/predict", json={"model": TAG, "inputs": {"prompt": "x", "steps": 2}})
            assert answer.status_code == 200
            facts = await engine.describe(c)
            assert facts["models_loaded_sizes"] == [], "the pool's figure is the whole build's"
            assert engine._measured() == {pytorch_engine.turns_key(directory, "float16"): 18 * GB}
    finally:
        await engine._stop()


# --- a request's memory counts, and a build that can never fit is not fetched (D220) ---


async def test_a_requests_peak_becomes_the_builds_figure_kept_by_the_agent_and_reported_to_the_pool(tmp_path):
    engine = with_fake_server(await fetched_engine(tmp_path, spec={**SPEC, "memory_bytes": 9 * GB}), tmp_path,
                              holds=7 * GB, grows=11 * GB)
    key = pytorch_engine.measurement_key(directory_name(engine.specs[TAG]), "float16")
    try:
        async with client(engine) as c:
            await engine.hold(c, TAG, pinned=True)
            facts = await engine.describe(c)
            assert facts["models_loaded_sizes"] == [{"tag": TAG, "digest": COMMIT, "size_bytes": 7 * GB}]
            assert engine._metal_budget == 36 * GB, "Metal's figure, as the server said it, kept for the next fetch"
            answer = await c.post("/v1/predict", json={"model": TAG, "inputs": {"prompt": "x", "steps": 2}})
            assert answer.status_code == 200
            facts = await engine.describe(c)
            assert facts["models_loaded_sizes"] == [{"tag": TAG, "digest": COMMIT, "size_bytes": 18 * GB}]
            assert facts["memory"]["held_bytes"] == 7 * GB and facts["memory"]["counted_bytes"] == 18 * GB, \
                "the cache went back; the build is counted at what a request took"
            assert engine._measured() == {key: 18 * GB}, "kept in the state directory, by directory and precision"
            assert engine._plan()["builds"][TAG]["memory_bytes"] == 18 * GB, "the server is told the figure"
    finally:
        await engine._stop()
    again = engine_for(tmp_path, spec={**SPEC, "memory_bytes": 9 * GB})
    assert again._measured() == {key: 18 * GB}, "and it outlives the agent"


async def test_a_build_that_could_never_fit_here_is_refused_before_its_weights_move_and_reported(tmp_path):
    from gpm_server.supervisor import agents

    hub = Hub()
    spec = {**SPEC, "memory_bytes": 34 * GB}
    engine = engine_for(tmp_path, hub, spec=spec)  # a 48 GB Mac: 36 GB until Metal says, less a 9.6 GB reserve
    work = ModelWork(engine, client(engine), free_disk_bytes=lambda: 10**12, min_free_disk_gb=0, allow_delete=True)
    try:
        await work.apply({"tags": [TAG], "residency": "pinned", "specs": {TAG: spec}})
        await work._task
        said = await work.snapshot()
    finally:
        await work.aclose()
    model = said["models"][0]
    assert model["error"] == ("does_not_fit: needs 34.0 GB, more than this machine can ever give it: its budget less "
                              "its reserve is 26.4 GB (three quarters of memory, 36.0 GB, less the 9.6 GB reserve); "
                              "none of its weights were downloaded")
    assert not model["on_disk"] and model["pulling"] is None
    assert not {p for p in hub.fetched() if p.endswith(".safetensors")}, "no weights fetched"
    assert not modelhub.is_complete(tmp_path / "models" / directory_name(engine.specs[TAG]))
    assert engine._current() is None, "nothing was started for it"
    events = agents.model_events({"models": [{"tag": TAG, "error": None}]}, said)
    assert [kind for kind, _, _ in events] == ["agent_model_does_not_fit"], "the pool's event for it, as at load"
    assert agents.model_trouble(said, [TAG]).startswith(f"{TAG}: does_not_fit: needs 34.0 GB"), "the host's reason"


async def test_with_no_figure_from_the_pool_d207s_estimate_from_the_files_chosen_decides(tmp_path):
    hub = Hub()
    engine = engine_for(tmp_path, hub, total=4 * GB)  # 3 GB until Metal says, and a 4 GB reserve
    with pytest.raises(Exception, match=r"does_not_fit: needs 3\.2 GB, more than this machine can ever give it"):
        await pull(engine)
    assert not {p for p in hub.fetched() if p.endswith(".safetensors")}


async def test_once_the_server_has_said_metals_working_set_that_is_the_budget_a_fetch_is_held_to(tmp_path):
    spec = {**SPEC, "memory_bytes": 28 * GB}
    engine = engine_for(tmp_path, spec=spec, reserve_memory_gb=10)
    with pytest.raises(Exception, match=r"its budget less its reserve is 26.0 GB \(three quarters of memory"):
        await pull(engine)
    engine._metal_budget = 40 * GB
    await pull(engine)
    assert modelhub.is_complete(tmp_path / "models" / directory_name(engine.specs[TAG])), \
        "28 GB fits Metal's 40 GB less the 10 GB reserve"


async def test_with_no_server_running_the_agent_reports_its_own_budget_and_reserve(tmp_path):
    engine = engine_for(tmp_path)
    async with client(engine) as c:
        facts = await engine.describe(c)
    assert facts["memory"] == {"budget_bytes": 36 * GB, "budget_from": "three quarters of memory",
                               "reserve_bytes": int(9.6 * GB), "total_bytes": 48 * GB}


def test_the_agent_and_its_server_take_the_same_share_until_metal_says():
    from gpm_agent import pytorch_server

    assert pytorch_engine.UNREAD_BUDGET_SHARE == pytorch_server.UNREAD_BUDGET_SHARE


# --- an agent's upgrade reaches the server it starts (D221) ---


def test_a_versions_stale_copy_of_the_server_is_rewritten_before_it_starts(tmp_path):
    engine = engine_for(tmp_path)
    version_dir = tmp_path / "engines" / "pytorch" / "8192" / "2.15.0"
    version_dir.mkdir(parents=True)
    copy = pytorch_install.server_in(version_dir)
    copy.write_text("raise SystemExit('an older agent server')")
    record = engine._start(sys.executable, str(copy), [], "2.15.0")
    try:
        assert copy.read_bytes() == pytorch_install.server_source(), "made this agent's own before it started"
        assert record["server"] == hashlib.sha256(pytorch_install.server_source()).hexdigest()
    finally:
        import asyncio

        asyncio.run(engine._stop())


async def test_a_running_server_started_from_another_server_file_is_started_again(tmp_path):
    engine = with_fake_server(await fetched_engine(tmp_path), tmp_path)
    try:
        async with client(engine) as c:
            await engine.hold(c, TAG, pinned=True)
            record = engine._current()
            assert record["server"] == hashlib.sha256(pathlib.Path(engine._program()[1]).read_bytes()).hexdigest()
            await engine.keep_only(c, [TAG])
            assert engine._current()["pid"] == record["pid"], "its own server: kept"
            engine._remember({**record, "server": "0" * 64})  # what an older agent's server file would say
            await engine.keep_only(c, [TAG])
            assert engine._current()["pid"] != record["pid"], "started again from the file this agent runs"
            assert engine._current()["server"] == record["server"]
            assert (await engine.describe(c))["models_loaded"] == [TAG]
    finally:
        await engine._stop()


async def test_a_server_file_changed_under_a_request_waits_for_the_request_to_end(tmp_path):
    """Seen live (2026-12-06): a pull into the checkout an agent runs from restarted its server under
    a 4-second clip at 80%, and the clip began again from nothing. A server serving a request is let
    finish it and started again on a later pass, once none is in it (D281)."""
    engine = with_fake_server(await fetched_engine(tmp_path), tmp_path)
    try:
        async with client(engine) as c:
            await engine.hold(c, TAG, pinned=True)
            record = engine._current()
            engine._remember({**record, "server": "0" * 64})  # the file changed since it started
            said = engine._served

            async def a_request_in_it(c):
                return {**await said(c), "busy": 1}

            async def too_slow_to_say(c):
                return None

            plan_file = engine._prepare_state() / pytorch_engine.PLAN_FILE
            handed = plan_file.read_bytes()
            engine._served = a_request_in_it
            await engine.keep_only(c, [TAG])
            planned = engine._plan

            def a_newer_agents_plan():
                made = planned()
                made["builds"][TAG] = {**made["builds"][TAG], "deadline_s": 1800}  # a changed entry
                return made

            engine._plan = a_newer_agents_plan
            assert json.dumps(a_newer_agents_plan(), sort_keys=True).encode() != handed
            await engine.keep_only(c, [TAG])
            assert engine._current()["pid"] == record["pid"], "a request in it: kept"
            assert engine._new_server_waits
            assert plan_file.read_bytes() == handed, "no new plan while it waits: it would set the build aside"
            engine._served = too_slow_to_say  # its builds not listed in time, though it answers
            await engine.keep_only(c, [TAG])
            assert engine._current()["pid"] == record["pid"], "slow to say, but answering: kept for this pass"
            engine._served = said  # the request ended
            await engine.keep_only(c, [TAG])
            assert engine._current()["pid"] != record["pid"], "none in it: started again from this agent's file"
            assert engine._current()["server"] == record["server"] and not engine._new_server_waits
            assert (await engine.describe(c))["models_loaded"] == [TAG]
    finally:
        await engine._stop()


# --- a build too large whole, planned in turns (D235) ---


def checked(size, encoders=0, name="FluxPipeline"):
    return pytorch_builds.Checked(task="text-to-image", class_name=name, files=(), size_bytes=size,
                                  encoder_bytes=encoders, encoders=("text_encoder", "text_encoder_2") if encoders else ())


def test_a_build_too_large_whole_but_not_in_its_halves_is_planned_in_turns(tmp_path):
    """FLUX.1-schnell on a 48 GB Mac: 33.7 GB of files, 9.8 GB of them its text encoders; Metal's
    working set 40.2 GB less a 6 GB reserve. Whole, about 40 GB; its image model, about 30."""
    engine = engine_for(tmp_path, reserve_memory_gb=6)
    engine._metal_budget = int(40.2 * GB)
    spec = checked_spec(TAG, SPEC)
    need, turns = engine._planned(spec, tmp_path / "flux", checked(int(33.7 * GB), int(9.8 * GB)))
    assert turns and need == pytorch_engine.memory_estimate_bytes(int(33.7 * GB) - int(9.8 * GB))
    need, turns = engine._planned(spec, tmp_path / "sdxl", checked(int(6.9 * GB), name="StableDiffusionXLPipeline"))
    assert not turns and need == pytorch_engine.memory_estimate_bytes(int(6.9 * GB))
    need, turns = engine._planned(spec, tmp_path / "small", checked(int(12 * GB), int(9.8 * GB)))
    assert not turns, "a build that fits whole is loaded whole"
    need, turns = engine._planned(spec, tmp_path / "huge", checked(int(70 * GB), int(9.8 * GB)))
    assert not turns and engine._never_fits(need) is not None, "too large even in turns: refused as before"


def test_a_build_in_turns_needs_what_it_was_measured_to_need_in_turns_never_a_whole_figure(tmp_path):
    """From review: the pool's figure, and a peak measured whole, are the whole build's; FLUX with a
    catalog size was refused before download for its 40 GB whole estimate."""
    engine = engine_for(tmp_path, reserve_memory_gb=6)
    engine._metal_budget = int(40.2 * GB)
    directory = tmp_path / "flux"
    spec = checked_spec(TAG, {**SPEC, "memory_bytes": pytorch_engine.memory_estimate_bytes(int(33.7 * GB))})
    flux = checked(int(33.7 * GB), int(9.8 * GB))
    image = pytorch_engine.memory_estimate_bytes(int(33.7 * GB) - int(9.8 * GB))
    assert engine._planned(spec, directory, flux) == (image, True), "the pool's whole figure is not the half's"
    engine._remember_measurements({pytorch_engine.measurement_key(directory.name, spec["dtype"]): 39 * GB})
    assert engine._planned(spec, directory, flux) == (image, True), "nor a peak measured whole"
    engine._remember_measurements({pytorch_engine.turns_key(directory.name, spec["dtype"]): 33 * GB})
    assert engine._planned(spec, directory, flux) == (33 * GB, True), "what it was measured to need in turns"


def test_a_pipeline_whose_text_half_is_the_larger_is_not_taken_in_turns(tmp_path):
    engine = engine_for(tmp_path, reserve_memory_gb=6)
    engine._metal_budget = int(40.2 * GB)
    need, turns = engine._planned(checked_spec(TAG, SPEC), tmp_path / "x", checked(int(40 * GB), int(22 * GB)))
    assert not turns


def test_the_plan_names_a_build_in_turns_by_its_text_encoders(tmp_path, monkeypatch):
    engine = engine_for(tmp_path, reserve_memory_gb=6)
    engine._metal_budget = int(40.2 * GB)
    monkeypatch.setattr(pytorch_engine.modelhub, "is_complete", lambda directory: True)
    monkeypatch.setattr(engine, "_tree_checked", lambda tag, spec, directory: checked(int(33.7 * GB), int(9.8 * GB)))
    engine.set_residency("pinned")
    engine._wanted = {TAG}
    build = engine._plan()["builds"][TAG]
    assert build["turns"] == ["text_encoder", "text_encoder_2"]
    assert build["reference_pictures"] is False
    assert "answers" not in build
    monkeypatch.setattr(engine, "_tree_checked",
                        lambda tag, spec, directory: checked(int(6.9 * GB), name="StableDiffusionXLPipeline"))
    assert "turns" not in engine._plan()["builds"][TAG]
    assert "deadline_s" not in engine._plan()["builds"][TAG] and "start_picture" not in engine._plan()["builds"][TAG], \
        "a picture's build is planned as before"


def a_clip(size, encoders, name="WanPipeline"):
    return pytorch_builds.Checked(task="text-to-video", class_name=name, files=(), size_bytes=size,
                                  encoder_bytes=encoders, encoders=("text_encoder",))


def test_a_clips_build_is_planned_in_turns_even_where_it_fits_whole_with_its_own_deadline(tmp_path, monkeypatch):
    """D262: Wan 2.2 5B on a 48 GB Mac fits whole (about 24 GB), but its text encoder (11.4 GB) is
    used once for a run of hours: it is planned in turns, leaving that memory to the frames. Its plan
    says its task's own deadline, and whether its pipeline starts from a picture."""
    clip_spec = {**SPEC, "task": "text-to-video", "dtype": "bfloat16"}
    engine = engine_for(tmp_path, spec=clip_spec, reserve_memory_gb=2)
    engine._metal_budget = int(40.2 * GB)
    spec = checked_spec(TAG, clip_spec)
    need, turns = engine._planned(spec, tmp_path / "wan", a_clip(int(24.2 * GB), int(11.4 * GB)))
    assert turns and need == pytorch_engine.memory_estimate_bytes(int(24.2 * GB) - int(11.4 * GB))
    # A small build whose text encoder is the larger half (Wan 2.1 1.3B: 3 GB beside UMT5's 11.4 GB)
    # is in turns too, at its text half's figure, so its text turn is inside what it is counted at.
    need, turns = engine._planned(spec, tmp_path / "small", a_clip(int(14.4 * GB), int(11.4 * GB)))
    assert turns and need == pytorch_engine.memory_estimate_bytes(int(11.4 * GB))
    whole_picture = checked(int(24.2 * GB), int(11.4 * GB))
    assert not engine._planned(checked_spec(TAG, SPEC), tmp_path / "flux", whole_picture)[1], \
        "a picture's build that fits whole is still loaded whole (D235)"
    monkeypatch.setattr(pytorch_engine.modelhub, "is_complete", lambda directory: True)
    monkeypatch.setattr(engine, "_tree_checked", lambda tag, spec, directory: a_clip(int(24.2 * GB), int(11.4 * GB)))
    engine.set_residency("pinned")
    engine._wanted = {TAG}
    build = engine._plan()["builds"][TAG]
    assert build["task"] == "text-to-video" and build["turns"] == ["text_encoder"]
    assert build["deadline_s"] == 24 * 3600 and build["start_picture"] is False
    assert build["inputs"] == pytorch_builds.tasks()["text-to-video"]["predict"]["inputs"]
    monkeypatch.setattr(engine, "_tree_checked",
                        lambda tag, spec, directory: a_clip(int(60 * GB), int(11.4 * GB), "WanImageToVideoPipeline"))
    assert engine._plan()["builds"][TAG]["start_picture"] is True, "its pipeline is on the task's list"
    assert "picture_pipeline" not in engine._plan()["builds"][TAG], "it starts from a picture itself"


def test_a_clips_build_that_takes_a_picture_by_its_own_pipeline_or_draws_unguided_is_planned_so(tmp_path, monkeypatch):
    """D297: a build whose own pipeline starts a clip from a picture or none, where its files are of
    a model that takes one, is planned `start_picture` with no pipeline built from it; one whose
    model_index.json names a scheduler on the task's `unguided` list is planned `unguided`. Both its
    text encoders are its text half."""
    clip_spec = {**SPEC, "task": "text-to-video", "dtype": "bfloat16"}
    engine = engine_for(tmp_path, spec=clip_spec, reserve_memory_gb=2)
    engine._metal_budget = int(40.2 * GB)
    monkeypatch.setattr(pytorch_engine.modelhub, "is_complete", lambda directory: True)
    components = (("diffusers", "Kandinsky6Transformer3DModel"), ("diffusers", "PiflowScheduler"),
                  ("transformers", "CLIPTextModel"), ("transformers", "Qwen2_5_VLForConditionalGeneration"))
    kandinsky = pytorch_builds.Checked(task="text-to-video", class_name="Kandinsky6TI2VAPipeline", files=(),
                                       size_bytes=int(26.6 * GB), encoder_bytes=int(17.1 * GB),
                                       encoders=("text_encoder", "text_encoder_2"), components=components,
                                       optional_picture=True)
    monkeypatch.setattr(engine, "_tree_checked", lambda tag, spec, directory: kandinsky)
    engine.set_residency("pinned")
    engine._wanted = {TAG}
    build = engine._plan()["builds"][TAG]
    assert build["start_picture"] is True and "picture_pipeline" not in build, "its own pipeline takes the picture"
    assert build["unguided"] is True and build["turns"] == ["text_encoder", "text_encoder_2"]
    guided = dataclasses.replace(kandinsky, optional_picture=False, components=tuple(
        (library, "FlowMatchEulerDiscreteScheduler" if name == "PiflowScheduler" else name)
        for library, name in components))
    monkeypatch.setattr(engine, "_tree_checked", lambda tag, spec, directory: guided)
    build = engine._plan()["builds"][TAG]
    assert build["start_picture"] is False, "a model whose transformer takes no picture is planned to refuse one"
    assert "unguided" not in build, "a build not distilled draws with guidance, as before"
    monkeypatch.setattr(engine, "_tree_checked", lambda tag, spec, directory: a_clip(int(24.2 * GB), int(11.4 * GB)))
    assert "unguided" not in engine._plan()["builds"][TAG]


async def test_a_clips_build_whose_model_takes_a_picture_is_planned_to_take_one_or_none_and_says_so(tmp_path, monkeypatch):
    """D282: a text-to-video build whose check found a pipeline built from it to start from a picture
    is planned as taking a picture (`start_picture`) by that pipeline (`picture_pipeline`), and its
    agent says what it takes besides text — as the running server says of each clip's build, from
    the plan it applied, never from the files alone (found in review: a server kept under a request
    while its file changed, D281, still serves its older plan)."""
    clip_spec = {**SPEC, "task": "text-to-video", "dtype": "bfloat16"}
    engine = engine_for(tmp_path, spec=clip_spec, reserve_memory_gb=2)
    engine._metal_budget = int(40.2 * GB)
    monkeypatch.setattr(pytorch_engine.modelhub, "is_complete", lambda directory: True)
    both = dataclasses.replace(a_clip(int(24.2 * GB), int(11.4 * GB)), picture_pipeline="WanImageToVideoPipeline")
    monkeypatch.setattr(engine, "_tree_checked", lambda tag, spec, directory: both)
    engine.set_residency("pinned")
    engine._wanted = {TAG}
    build = engine._plan()["builds"][TAG]
    assert build["pipeline"] == "WanPipeline" and build["classes"]["pipelines"] == ["WanPipeline"], \
        "loaded by its own class, as before: what its measured figures are kept under is unchanged"
    assert build["start_picture"] is True and build["picture_pipeline"] == "WanImageToVideoPipeline"
    assert "inputs" not in engine._on_disk()[0], "the files alone say nothing of what the server serves"

    async def described(rows):
        monkeypatch.setattr(engine, "_current", lambda: {"pid": 1, "tags": [TAG]})
        monkeypatch.setattr(engine, "_alive", lambda record: True)

        async def served(client):
            return {"data": rows, "memory": {}}

        async def answers(client):
            return True

        monkeypatch.setattr(engine, "_served", served)
        monkeypatch.setattr(engine, "_answers", answers)
        return (await engine.describe(None))["models_on_disk"]

    assert (await described([{"id": TAG, "loaded": True, "inputs": ["image"]}]))[0]["inputs"] == ["image"]
    assert (await described([{"id": TAG, "loaded": True, "inputs": []}]))[0]["inputs"] == []
    assert "inputs" not in (await described([{"id": TAG, "loaded": True}]))[0], \
        "a server before gpm-agent 0.47.0 says nothing, and nothing is said"
    assert "inputs" not in (await described([{"id": TAG, "loaded": True, "inputs": "image"}]))[0]
    # That it draws without guidance, as the same server says beside its inputs (D326).
    distilled = (await described([{"id": TAG, "loaded": True, "inputs": [], "unguided": True}]))[0]
    assert distilled["inputs"] == [] and distilled["unguided"] is True
    assert "unguided" not in (await described([{"id": TAG, "loaded": True, "inputs": ["image"]}]))[0]
    assert "unguided" not in (await described([{"id": TAG, "loaded": True, "unguided": True}]))[0], \
        "said only beside what it takes, of the same plan"
    assert "unguided" not in (await described([{"id": TAG, "loaded": True, "inputs": [], "unguided": "yes"}]))[0]
    # And whether its decoder decodes in tiles, as its load found (D377), beside its inputs.
    tiled = (await described([{"id": TAG, "loaded": True, "inputs": [], "decode_in_tiles": True}]))[0]
    assert tiled["decode_in_tiles"] is True
    assert (await described([{"id": TAG, "loaded": True, "inputs": [], "decode_in_tiles": False}]))[0][
        "decode_in_tiles"] is False
    assert "decode_in_tiles" not in (await described([{"id": TAG, "loaded": True, "decode_in_tiles": True}]))[0]
    assert "decode_in_tiles" not in (await described([{"id": TAG, "loaded": True, "inputs": [],
                                                       "decode_in_tiles": "yes"}]))[0]


def test_a_clips_build_that_draws_from_reference_pictures_is_planned_in_turns_to_take_them(tmp_path, monkeypatch):
    """D284: a text-to-video build whose pipeline is on the task's `reference_pictures` list is
    planned, in turns as every clip's build, as taking reference pictures — and no picture to start
    from — at its image half's figure; a pipeline not on the list takes none."""
    clip_spec = {**SPEC, "task": "text-to-video", "dtype": "bfloat16"}
    engine = engine_for(tmp_path, spec=clip_spec, total=96 * GB, reserve_memory_gb=2)
    engine._metal_budget = int(72 * GB)
    monkeypatch.setattr(pytorch_engine.modelhub, "is_complete", lambda directory: True)
    references = a_clip(int(46.6 * GB), int(11.4 * GB), "WanVACEPipeline")
    monkeypatch.setattr(engine, "_tree_checked", lambda tag, spec, directory: references)
    engine.set_residency("pinned")
    engine._wanted = {TAG}
    build = engine._plan()["builds"][TAG]
    assert build["pipeline"] == "WanVACEPipeline" and build["turns"] == ["text_encoder"]
    assert build["reference_pictures"] is True and build["start_picture"] is False and "picture_pipeline" not in build
    assert build["memory_bytes"] == pytorch_engine.memory_estimate_bytes(int(46.6 * GB) - int(11.4 * GB))
    assert build["inputs"]["images"]["max"] == 3, "its task's shape, reference pictures among its inputs"
    monkeypatch.setattr(engine, "_tree_checked", lambda tag, spec, directory: a_clip(int(24.2 * GB), int(11.4 * GB)))
    assert engine._plan()["builds"][TAG]["reference_pictures"] is False, "a pipeline not on the list takes none"


# --- what a build needs loaded in turns, as its catalog entry states it (D290) ---

#: The owner's Mac, as macOS says its memory (48 GiB), and Metal's working set read on it.
MAC_48 = 48 * 2**30
METAL_48 = int(40.2 * GB)
CLIP_SPEC = {**SPEC, "task": "text-to-video", "dtype": "bfloat16"}


def vace_14b():
    """Wan 2.1 VACE 14B as the owner published it: its transformer (34.73 GB) and VAE (0.51 GB) as
    stored, and its UMT5 text encoder (11.36 GB)."""
    return a_clip(int((34.73 + 0.51 + 11.36) * GB), int(11.36 * GB), "WanVACEPipeline")


def a_48gb_mac(tmp_path, spec=CLIP_SPEC, hub=None):
    engine = engine_for(tmp_path, hub, spec=spec, total=MAC_48, reserve_memory_gb=2)
    engine._metal_budget = METAL_48
    return engine


def test_a_figure_stated_in_turns_lets_a_build_load_in_turns_where_the_estimate_of_its_half_never_fits(
        tmp_path, monkeypatch):
    """The owner, 2026-12-06: VACE 14B's half held (35.2 GB) is 42.0 GB by D207's estimate, over the
    38.2 GB Metal's 40.2 GB leaves past a 2 GB reserve; stated at 37.5 GB, it is planned in turns at
    that figure, its text encoder loaded alone for each clip."""
    engine = a_48gb_mac(tmp_path)
    directory = tmp_path / "vace"
    vace = vace_14b()
    assert engine._never_fits(pytorch_engine.memory_estimate_bytes(vace.size_bytes - vace.encoder_bytes)) is not None
    need, turns = engine._planned(checked_spec(TAG, CLIP_SPEC), directory, vace)
    assert not turns and engine._never_fits(need) is not None, "by the estimate, refused before download"
    stated = checked_spec(TAG, {**CLIP_SPEC, "memory_in_turns_bytes": 37_500_000_000})
    assert engine._planned(stated, directory, vace) == (37_500_000_000, True)
    assert engine._never_fits(37_500_000_000) is None
    monkeypatch.setattr(pytorch_engine.modelhub, "is_complete", lambda directory: True)
    monkeypatch.setattr(engine, "_tree_checked", lambda tag, spec, directory: vace)
    engine.set_specs({TAG: stated})
    engine.set_residency("on_demand")
    build = engine._plan()["builds"][TAG]
    assert build["memory_bytes"] == 37_500_000_000, "the server is told the stated figure"
    assert build["turns"] == ["text_encoder"] and build["reference_pictures"] is True


def test_a_figure_stated_in_turns_is_never_counted_below_the_weights_of_the_half_held(tmp_path):
    engine = a_48gb_mac(tmp_path)
    vace = vace_14b()
    low = checked_spec(TAG, {**CLIP_SPEC, "memory_in_turns_bytes": 20 * GB})
    assert engine._planned(low, tmp_path / "vace", vace) == (vace.size_bytes - vace.encoder_bytes, True), \
        "the weights it holds, as they load (D238): no figure below them is a figure for it"
    small = a_clip(int(14.4 * GB), int(11.4 * GB))  # Wan 2.1 1.3B: its text half the larger
    tiny = checked_spec(TAG, {**CLIP_SPEC, "memory_in_turns_bytes": 5 * GB})
    assert engine._planned(tiny, tmp_path / "small", small) == (pytorch_engine.memory_estimate_bytes(int(11.4 * GB)), True), \
        "its text turn is inside its figure, as before (D262)"


def test_a_figure_stated_in_turns_over_the_budget_less_the_reserve_is_refused(tmp_path):
    engine = a_48gb_mac(tmp_path)
    over = checked_spec(TAG, {**CLIP_SPEC, "memory_in_turns_bytes": 38_300_000_000})
    need, turns = engine._planned(over, tmp_path / "vace", vace_14b())
    assert not turns and engine._never_fits(need) is not None
    engine = a_48gb_mac(tmp_path / "less", spec=CLIP_SPEC)
    engine.settings.reserve_memory_gb = 1.5
    assert engine._planned(over, tmp_path / "vace", vace_14b()) == (38_300_000_000, True), "the reserve is the dial"


def test_a_clips_build_that_fits_whole_is_still_counted_at_a_figure_stated_in_turns_over_the_budget(tmp_path):
    """From review: a clip's build is always loaded in turns (D262), so a stated figure over the budget
    less the reserve refuses even a build whose whole estimate fits — never loaded whole below what
    its entry says it needs. Wan 2.2 5B: about 29.8 GB whole by the estimate."""
    engine = a_48gb_mac(tmp_path)
    five_b = a_clip(int(24.2 * GB), int(11.4 * GB))
    whole = pytorch_engine.memory_estimate_bytes(int(24.2 * GB))
    assert engine._never_fits(whole) is None
    over = checked_spec(TAG, {**CLIP_SPEC, "memory_in_turns_bytes": 39 * GB})
    need, turns = engine._planned(over, tmp_path / "five", five_b)
    assert (need, turns) == (39 * GB, False) and engine._never_fits(need) is not None
    assert engine._planned(checked_spec(TAG, CLIP_SPEC), tmp_path / "five", five_b)[1], "unstated: in turns, as before"


def test_a_figure_stated_below_the_text_halfs_estimate_leaves_a_picture_build_in_turns(tmp_path):
    """From review: whether the text half is the larger is the estimates' question, not the stated
    figure's — FLUX stated at 5 GB is still taken in turns, at the weights its image half holds."""
    engine = engine_for(tmp_path, reserve_memory_gb=6)
    engine._metal_budget = int(40.2 * GB)
    flux = checked(int(33.7 * GB), int(9.8 * GB))
    low = checked_spec(TAG, {**SPEC, "memory_in_turns_bytes": 5 * GB})
    assert engine._planned(low, tmp_path / "flux", flux) == (int(33.7 * GB) - int(9.8 * GB), True)
    large = checked(int(33 * GB), name="StableDiffusionXLPipeline")
    assert engine._planned(low, tmp_path / "large", large) == (pytorch_engine.memory_estimate_bytes(int(33 * GB)), False), \
        "a pipeline with no text half to take in turns ignores it, too large whole as it is"


def vace_repository() -> dict[str, bytes]:
    """A Wan VACE pipeline's repository, small: what the check reads, and weights of a few bytes."""
    index = {"_class_name": "WanVACEPipeline", "_diffusers_version": "0.43.0",
             "scheduler": ["diffusers", "UniPCMultistepScheduler"],
             "text_encoder": ["transformers", "UMT5EncoderModel"], "tokenizer": ["transformers", "T5TokenizerFast"],
             "transformer": ["diffusers", "WanVACETransformer3DModel"], "vae": ["diffusers", "AutoencoderKLWan"]}
    return {"model_index.json": json.dumps(index).encode(),
            "scheduler/scheduler_config.json": json.dumps({"_class_name": "UniPCMultistepScheduler"}).encode(),
            "text_encoder/config.json": json.dumps({"architectures": ["UMT5EncoderModel"]}).encode(),
            "text_encoder/model.safetensors": b"t" * 30,
            "tokenizer/tokenizer_config.json": json.dumps({"tokenizer_class": "T5Tokenizer"}).encode(),
            "tokenizer/tokenizer.json": b"{}",
            "transformer/config.json": json.dumps({"_class_name": "WanVACETransformer3DModel"}).encode(),
            "transformer/diffusion_pytorch_model.safetensors": b"x" * 90,
            "vae/config.json": json.dumps({"_class_name": "AutoencoderKLWan"}).encode(),
            "vae/diffusion_pytorch_model.safetensors": b"v" * 10}


async def test_a_build_refused_before_its_weights_move_says_the_figure_stated_in_turns_where_it_is_over_too(
        tmp_path, monkeypatch):
    hub = Hub(vace_repository())
    over = {**CLIP_SPEC, "memory_in_turns_bytes": 38_500_000_000}
    engine = a_48gb_mac(tmp_path, spec=over, hub=hub)
    # The owner's build, as its headers count it: 46.6 GB, 11.36 GB of it its text encoder.
    monkeypatch.setattr(engine, "_loaded_sizes", lambda spec, directory, checked: (int(46.6 * GB), int(11.36 * GB)))
    with pytest.raises(Exception) as refused:
        await pull(engine)
    assert str(refused.value) == (
        "does_not_fit: needs 54.5 GB, more than this machine can ever give it: its budget less its reserve is 38.2 GB "
        "(the working set Metal recommends, 40.2 GB, less the 2.0 GB reserve); in turns it needs 38.5 GB, as its "
        "catalog entry states (memory_in_turns_gb), over that too; none of its weights were downloaded")
    assert not {p for p in hub.fetched() if p.endswith(".safetensors")}, "no weights fetched"
    low = a_48gb_mac(tmp_path / "low", spec={**CLIP_SPEC, "memory_in_turns_bytes": 30 * GB}, hub=hub)
    low.settings.reserve_memory_gb = 6
    monkeypatch.setattr(low, "_loaded_sizes", lambda spec, directory, checked: (int(46.6 * GB), int(11.36 * GB)))
    with pytest.raises(Exception) as refused:
        await pull(low)
    assert ("in turns it needs 35.2 GB, its catalog entry stating 30.0 GB (memory_in_turns_gb), over that too"
            in str(refused.value)), "the figure it is counted at in turns, the weights it holds, and what was stated"
    fits_whole = a_48gb_mac(tmp_path / "five", spec={**CLIP_SPEC, "memory_in_turns_bytes": 39 * GB}, hub=hub)
    monkeypatch.setattr(fits_whole, "_loaded_sizes", lambda spec, directory, checked: (int(24.2 * GB), int(11.4 * GB)))
    with pytest.raises(Exception) as refused:
        await pull(fits_whole)
    assert str(refused.value).startswith("does_not_fit: needs 39.0 GB, more than this machine can ever give it")
    assert "; that is its figure in turns, as its catalog entry states (memory_in_turns_gb); none" in str(refused.value)
    engine.set_specs({TAG: checked_spec(TAG, {**CLIP_SPEC, "memory_in_turns_bytes": 37_500_000_000})})
    await pull(engine)
    assert modelhub.is_complete(tmp_path / "models" / directory_name(engine.specs[TAG])), "stated within it: fetched"


def test_what_this_machine_measured_in_turns_still_raises_a_stated_figure(tmp_path):
    """D220: the most the build was seen to need in turns counts where it is more — and never
    changes the decision, which is the stated figure's and the budget's."""
    engine = a_48gb_mac(tmp_path)
    directory = tmp_path / "vace"
    stated = checked_spec(TAG, {**CLIP_SPEC, "memory_in_turns_bytes": 37_500_000_000})
    key = pytorch_engine.turns_key(directory.name, "bfloat16")
    engine._remember_measurements({key: 36 * GB})
    assert engine._planned(stated, directory, vace_14b()) == (37_500_000_000, True), "a lower measure leaves it"
    engine._remember_measurements({key: 38 * GB})
    assert engine._planned(stated, directory, vace_14b()) == (38 * GB, True), "a higher one raises it"
    engine._remember_measurements({pytorch_engine.measurement_key(directory.name, "bfloat16"): 45 * GB})
    assert engine._planned(stated, directory, vace_14b()) == (38 * GB, True), "never a figure measured whole"


def test_a_figure_stated_in_turns_leaves_a_build_loaded_whole_as_it_was(tmp_path):
    """A build that fits whole, or has no text encoders to load apart, is counted as before: the
    pool's figure or D207's estimate, raised by what was measured whole — never the stated one."""
    engine = engine_for(tmp_path, reserve_memory_gb=6)
    engine._metal_budget = METAL_48
    directory = tmp_path / "drawer"
    said = {**SPEC, "memory_in_turns_bytes": 9 * GB}
    assert engine._planned(checked_spec(TAG, said), directory, checked(int(12 * GB), int(9.8 * GB))) == \
        (pytorch_engine.memory_estimate_bytes(int(12 * GB)), False), "fits whole: whole, by the estimate"
    pools = checked_spec(TAG, {**said, "memory_bytes": 40 * GB})
    large = checked(int(33 * GB), name="StableDiffusionXLPipeline")
    assert engine._planned(pools, directory, large) == (40 * GB, False), \
        "no text encoders: the pool's figure, though too large whole and its stated figure would fit"
    engine._remember_measurements({pytorch_engine.measurement_key(directory.name, "float16"): 45 * GB})
    assert engine._planned(pools, directory, large) == (45 * GB, False), "and what was measured whole raises it"
    unstated = checked_spec(TAG, {**SPEC, "memory_bytes": 30 * GB})
    assert engine._planned(unstated, tmp_path / "huge", checked(int(70 * GB), int(9.8 * GB))) == (30 * GB, False), \
        "nothing stated, too large in turns: the pool's whole figure, as before"
    flux = checked(int(33.7 * GB), int(9.8 * GB))
    assert engine._planned(checked_spec(TAG, {**SPEC, "memory_in_turns_bytes": 28 * GB}), tmp_path / "flux", flux) == \
        (28 * GB, True), "too large whole (D235): in turns at the stated figure"


# --- a build of GPM's own 8-bit linear layers (D292) ---

QUANTIZED_CLIP = {**CLIP_SPEC, "quantized": "int8"}
EIGHT_BIT_LAYER = {"blocks.0.attn1.to_q.weight": ("I8", [64, 64]), "blocks.0.attn1.to_q.weight_scale": ("F32", [64]),
                   "blocks.0.attn1.to_q.bias": ("BF16", [64]), "proj_out.weight": ("BF16", [64, 64])}


def int8_vace(transformer=None) -> dict[str, bytes]:
    """A Wan VACE repository whose every weights file has a header: its transformer's as given — by
    default one block linear in 8-bit, with its scale — the rest in bfloat16."""
    files = vace_repository()
    files["transformer/diffusion_pytorch_model.safetensors"] = safetensors_file(
        EIGHT_BIT_LAYER if transformer is None else transformer)
    files["text_encoder/model.safetensors"] = safetensors_file({"shared.weight": ("BF16", [32, 8])})
    files["vae/diffusion_pytorch_model.safetensors"] = safetensors_file({"decoder.weight": ("BF16", [8, 8])})
    return files


async def test_a_quantized_build_whose_files_hold_8bit_weights_is_fetched_and_planned_so(tmp_path):
    hub = Hub(int8_vace())
    engine = a_48gb_mac(tmp_path, spec=QUANTIZED_CLIP, hub=hub)
    await pull(engine)
    assert modelhub.is_complete(tmp_path / "models" / directory_name(engine.specs[TAG]))
    engine.set_residency("on_demand")
    build = engine._plan()["builds"][TAG]
    assert build["quantized"] == "int8", "the server is told to load its 8-bit layers by its own code"
    assert build["turns"] == ["text_encoder"] and build["pipeline"] == "WanVACEPipeline"
    plain = a_48gb_mac(tmp_path / "plain", hub=Hub(int8_vace(transformer={"proj_out.weight": ("BF16", [64, 64])})))
    await pull(plain)
    plain.set_residency("on_demand")
    assert "quantized" not in plain._plan()["builds"][TAG], "a build that does not say it is planned as before"


@pytest.mark.parametrize(("spec", "transformer", "said"), [
    (CLIP_SPEC, None, "its files hold 8-bit weights (I8 tensors with their scales), and its catalog entry does not "
                      "say `quantized: int8`"),
    (QUANTIZED_CLIP, {"proj_out.weight": ("BF16", [64, 64])},
     "its catalog entry says `quantized: int8`, and none of its files holds an 8-bit weight"),
    (QUANTIZED_CLIP, {"blocks.0.attn1.to_q.weight": ("I8", [64, 64])},
     "the 8-bit weight blocks.0.attn1.to_q.weight has no scale beside it in its file"),
    (QUANTIZED_CLIP, {"blocks.0.attn1.to_q.weight": ("I8", [4096]), "blocks.0.attn1.to_q.weight_scale": ("F32", [64])},
     "the 8-bit weight blocks.0.attn1.to_q.weight is not two-dimensional"),
    (QUANTIZED_CLIP, {"blocks.0.attn1.to_q.weight": ("I8", [64, 64]),
                      "blocks.0.attn1.to_q.weight_scale": ("BF16", [64])},
     "the scale of the 8-bit weight blocks.0.attn1.to_q.weight is not float32 with one value a row"),
])
async def test_a_build_whose_quantized_and_files_disagree_is_refused_before_its_weights_move(
        tmp_path, spec, transformer, said):
    hub = Hub(int8_vace(transformer))
    engine = a_48gb_mac(tmp_path, spec=spec, hub=hub)
    with pytest.raises(Exception) as refused:
        await pull(engine)
    assert f"{REPO} at {COMMIT[:12]} is not a build this engine runs: {said}" in str(refused.value)
    assert not {p for p in hub.fetched() if p.endswith(".safetensors")}, "only headers were read"


def rewritten(path: str, body: bytes | dict):
    """A tamper that puts `body` (or a weights file of these tensors) in the place of a fetched file,
    padded to at least the size it had, so the model still looks whole (`modelhub.is_complete`) and
    only the tree check can see it."""
    def tamper(directory: pathlib.Path) -> None:
        new = safetensors_file(body) if isinstance(body, dict) else body
        old = (directory / path).stat().st_size
        (directory / path).write_bytes(new + b"\0" * max(0, old - len(new)))
    return tamper


@pytest.mark.parametrize(("tamper", "said"), [
    (rewritten("transformer/diffusion_pytorch_model.safetensors", {"proj_out.weight": ("BF16", [64, 64])}),
     "none of its files holds an 8-bit weight"),
    (rewritten("vae/diffusion_pytorch_model.safetensors", b"not a header"),
     "the header of vae/diffusion_pytorch_model.safetensors could not be read"),
    (rewritten("transformer/diffusion_pytorch_model.safetensors", {"blocks.0.attn1.to_q.weight": ("I8", [64, 64])}),
     "has no scale beside it"),
])
async def test_a_quantized_builds_files_on_the_machine_are_held_to_its_word_before_anything_loads(
        tmp_path, tamper, said):
    engine = a_48gb_mac(tmp_path, spec=QUANTIZED_CLIP, hub=Hub(int8_vace()))
    await pull(engine)
    tamper(tmp_path / "models" / directory_name(engine.specs[TAG]))
    assert modelhub.is_complete(tmp_path / "models" / directory_name(engine.specs[TAG]))
    async with client(engine) as c:
        with pytest.raises(Exception, match=said):
            await engine.hold(c, TAG, pinned=True)
        assert "refused before loading" in (await engine.describe(c))["models_failed"][TAG]
    assert engine._current() is None, "nothing was started for it"


def test_files_with_8bit_weights_are_refused_on_the_machine_for_a_build_that_does_not_say_it(tmp_path):
    engine = a_48gb_mac(tmp_path)
    directory = tmp_path / "models" / directory_name(engine.specs[TAG])
    for path, body in int8_vace().items():
        (directory / path).parent.mkdir(parents=True, exist_ok=True)
        (directory / path).write_bytes(body)
    assert engine._tree_checked(TAG, engine.specs[TAG], directory) is None
    assert "does not say `quantized: int8`" in engine._refusals[TAG]
    engine.set_specs({TAG: checked_spec(TAG, QUANTIZED_CLIP)})
    assert engine._tree_checked(TAG, engine.specs[TAG], directory) is not None, "the field is part of what it is kept by"


def test_an_8bit_build_of_a_14b_video_model_is_planned_in_turns_at_about_half_its_bfloat16_figure(tmp_path):
    """A 14B video model in turns (D292's measured example): its transformer's block linears are
    17.097 billion of its 17.338 billion weights. In bfloat16 its half held is about 42 GB by D207's
    estimate, past the 40.2 GB Metal gives a 48 GB Mac; in 8-bit about 23.2 GB, its float32 scales
    counted at the precision (D238)."""
    engine = a_48gb_mac(tmp_path)
    spec = checked_spec(TAG, QUANTIZED_CLIP)
    rows, rest = 17_097_000, 241_000_000
    files = {"transformer/diffusion_pytorch_model.safetensors": safetensors_file(
                 {"blocks.weight": ("I8", [rows, 1000]), "blocks.weight_scale": ("F32", [rows]),
                  "rest": ("BF16", [rest])}),
             "vae/diffusion_pytorch_model.safetensors": safetensors_file({"weight": ("BF16", [255_000_000])}),
             "text_encoder/model.safetensors": safetensors_file({"weight": ("BF16", [5_680_000_000])})}
    directory = tmp_path / "vace"
    for path, body in files.items():
        (directory / path).parent.mkdir(parents=True, exist_ok=True)
        (directory / path).write_bytes(body)
    sizes = {p: len(b) for p, b in files.items()}
    checked = pytorch_builds.Checked(task="text-to-video", class_name="WanVACEPipeline", files=tuple(sorted(sizes)),
                                     size_bytes=sum(sizes.values()), encoder_bytes=sizes["text_encoder/model.safetensors"],
                                     encoders=("text_encoder",), file_sizes=tuple(sorted(sizes.items())))
    held = rows * 1000 + rows * 2 + rest * 2 + 255_000_000 * 2
    need, turns = engine._planned(spec, directory, checked)
    assert turns and need == pytorch_engine.memory_estimate_bytes(held)
    assert 23.1 * GB < need < 23.2 * GB and engine._never_fits(need) is None
    bf16 = pytorch_engine.memory_estimate_bytes((rows * 1000 + rest) * 2 + 255_000_000 * 2)
    assert engine._never_fits(bf16) is not None, "the same model in bfloat16 never fits by the estimate"


# --- a build sized at the precision it loads in (D238) ---


def safetensors_file(tensors: dict, data: int = 16) -> bytes:
    """A safetensors file's start: its header's length, the header naming each tensor's type and
    shape, and a few bytes standing in for the tensors."""
    header = json.dumps({"__metadata__": {"format": "pt"},
                         **{name: {"dtype": kind, "shape": shape, "data_offsets": [0, 0]}
                            for name, (kind, shape) in tensors.items()}}).encode()
    return len(header).to_bytes(8, "little") + header + b"\0" * data


UNET = "unet/diffusion_pytorch_model.safetensors"


def stored_in_float32(stored=int(30 * GB)):
    """A UNet pipeline whose UNet is stored in float32 — 30 GB of it — and loads in float16."""
    files = {**repository()}
    for name in [n for n in files if n.endswith(".safetensors") or n.endswith(".bin")]:
        del files[name]
    files[UNET] = safetensors_file({"weight": ("F32", [stored // 4]), "steps": ("I64", [10])})
    files["text_encoder/model.safetensors"] = b"not a header at all"
    files["vae/diffusion_pytorch_model.safetensors"] = safetensors_file({"weight": ("F16", [1000])})
    sizes = {**{p: len(b) for p, b in files.items()}, UNET: stored}
    return files, sizes


async def test_a_build_stored_in_float32_is_sized_at_the_precision_it_loads_in_before_its_weights_move(tmp_path):
    """Z-Image-Turbo's transformer is 24.6 GB stored in float32 and 12.3 GB loaded in bfloat16: sized
    by its stored bytes it was refused before download on a 48 GB Mac that runs it."""
    files, sizes = stored_in_float32()
    hub = Hub(files)
    engine = engine_for(tmp_path, hub, reserve_memory_gb=6)
    spec = engine.specs[TAG]
    directory = tmp_path / "models" / directory_name(spec)
    checked = pytorch_builds.Checked(task="text-to-image", class_name="StableDiffusionXLPipeline",
                                     files=tuple(sorted(sizes)), size_bytes=sum(sizes.values()),
                                     file_sizes=tuple(sorted(sizes.items())))
    stored = pytorch_engine.memory_estimate_bytes(sum(sizes.values()))
    assert engine._never_fits(stored) is not None, "by its stored bytes it could never fit"
    async with httpx.AsyncClient(transport=hub.transport()) as c:
        await engine._remote_loaded(c, spec, directory, checked)
    loaded = {path: found for path, (found, _) in engine._loaded[(directory.name, "float16")].items()}
    assert loaded[UNET] == (30 * GB // 4) * 2 + 10 * 8, "floats at float16, the rest at their own type"
    assert loaded["vae/diffusion_pytorch_model.safetensors"] == 2000
    assert loaded["text_encoder/model.safetensors"] is None, "a header not read is counted at the file's size"
    size, _ = engine._loaded_sizes(spec, directory, checked)
    assert size == sum(sizes.values()) - sizes[UNET] - sizes["vae/diffusion_pytorch_model.safetensors"] \
        + loaded[UNET] + 2000
    assert engine._never_fits(engine._planned(spec, directory, checked)[0]) is None, "it fits as it loads"
    assert not {p for p in hub.fetched() if p.endswith(".safetensors")}, "only headers were read"
    assert all(r.headers.get("range", "").startswith("bytes=") for r in hub.seen if r.url.host == "storage.example")


def test_a_fetched_build_is_sized_from_the_headers_of_its_own_files(tmp_path):
    files, sizes = stored_in_float32(stored=4000)
    engine = engine_for(tmp_path, reserve_memory_gb=6)
    spec = engine.specs[TAG]
    directory = tmp_path / "models" / directory_name(spec)
    for path, body in files.items():
        (directory / path).parent.mkdir(parents=True, exist_ok=True)
        (directory / path).write_bytes(body)
    sizes = {p: len(b) for p, b in files.items()}
    checked = pytorch_builds.Checked(task="text-to-image", class_name="StableDiffusionXLPipeline",
                                     files=tuple(sorted(sizes)), size_bytes=sum(sizes.values()),
                                     file_sizes=tuple(sorted(sizes.items())))
    size, _ = engine._loaded_sizes(spec, directory, checked)
    assert size == sum(sizes.values()) - sizes[UNET] - sizes["vae/diffusion_pytorch_model.safetensors"] \
        + (1000 * 2 + 80) + 2000


async def test_a_header_the_hub_will_not_give_in_a_range_counts_the_file_at_its_size(tmp_path):
    files, sizes = stored_in_float32()
    hub = Hub(files)
    hub.answer = lambda request, plain=hub.answer: (
        httpx.Response(416) if request.headers.get("range") else plain(request))
    engine = engine_for(tmp_path, hub)
    spec = engine.specs[TAG]
    directory = tmp_path / "models" / directory_name(spec)
    checked = pytorch_builds.Checked(task="text-to-image", class_name="StableDiffusionXLPipeline",
                                     files=tuple(sorted(sizes)), size_bytes=sum(sizes.values()),
                                     file_sizes=tuple(sorted(sizes.items())))
    async with httpx.AsyncClient(transport=httpx.MockTransport(hub.answer)) as c:
        await engine._remote_loaded(c, spec, directory, checked)
    assert engine._loaded_sizes(spec, directory, checked)[0] == sum(sizes.values())


def test_two_precisions_of_one_directory_are_each_counted_at_their_own(tmp_path):
    """From review: builds that choose the same files share a directory, whatever their precision."""
    files, sizes = stored_in_float32(stored=4000)
    engine = engine_for(tmp_path, reserve_memory_gb=6)
    half = engine.specs[TAG]
    full = {**half, "dtype": "float32"}
    directory = tmp_path / "models" / directory_name(half)
    assert directory_name(full) == directory_name(half)
    for path, body in files.items():
        (directory / path).parent.mkdir(parents=True, exist_ok=True)
        (directory / path).write_bytes(body)
    sizes = {p: len(b) for p, b in files.items()}
    checked = pytorch_builds.Checked(task="text-to-image", class_name="StableDiffusionXLPipeline",
                                     files=tuple(sorted(sizes)), size_bytes=sum(sizes.values()),
                                     file_sizes=tuple(sorted(sizes.items())))
    at_half = engine._loaded_sizes(half, directory, checked)[0]
    at_full = engine._loaded_sizes(full, directory, checked)[0]
    unread = sizes["text_encoder/model.safetensors"]
    assert at_full - at_half == (1000 * 2) + (1000 * 2) + unread, \
        "each floating tensor twice as large, and a file not read counted at twice its size in float32"


async def test_a_file_on_this_machine_is_sized_by_its_own_header_over_the_hubs(tmp_path):
    files, sizes = stored_in_float32(stored=4000)
    hub = Hub(files)
    engine = engine_for(tmp_path, hub)
    spec = engine.specs[TAG]
    directory = tmp_path / "models" / directory_name(spec)
    checked = pytorch_builds.Checked(task="text-to-image", class_name="StableDiffusionXLPipeline",
                                     files=tuple(sorted(sizes)), size_bytes=sum(sizes.values()),
                                     file_sizes=tuple(sorted({**sizes}.items())))
    async with httpx.AsyncClient(transport=hub.transport()) as c:
        await engine._remote_loaded(c, spec, directory, checked)
    (directory / UNET).parent.mkdir(parents=True, exist_ok=True)
    (directory / UNET).write_bytes(safetensors_file({"weight": ("F32", [10])}))
    engine._loaded_sizes(spec, directory, checked)
    assert engine._loaded[(directory.name, "float16")][UNET] == (20, True)


async def test_the_pull_sizes_a_float32_build_by_its_headers_before_it_decides(tmp_path, monkeypatch):
    """From review: the order in the fetch — headers read, then the never-fits check."""
    files, _ = stored_in_float32(stored=4000)
    hub = Hub(files)
    engine = engine_for(tmp_path, hub)
    asked = []

    def never_fits(need, also=""):
        asked.append(need)
        return "stopped here by the test"

    monkeypatch.setattr(engine, "_never_fits", never_fits)
    with pytest.raises(Exception, match="stopped here by the test"):
        await pull(engine)
    headers = {path: found for path, (found, _) in
               engine._loaded[(directory_name(engine.specs[TAG]), "float16")].items()}
    assert headers[UNET] == 1000 * 2 + 80
    assert asked and asked[-1] < pytorch_engine.memory_estimate_bytes(sum(len(b) for b in files.values())) + GB


@pytest.mark.parametrize("answer", ["ignores", "short", "too long"])
async def test_a_header_is_read_from_the_hub_only_as_it_should_be(answer):
    body = safetensors_file({"w": ("F32", [4])})
    if answer == "too long":
        body = (pytorch_builds.MAX_HEADER_BYTES + 1).to_bytes(8, "little") + body[8:]

    def hub(request):
        asked = request.headers.get("range", "")
        if answer == "ignores":
            return httpx.Response(200, content=body)
        start, end = (int(n) for n in asked[len("bytes="):].split("-"))
        return httpx.Response(206, content=body[start:end + 1][: (4 if answer == "short" and start else None)])

    async with httpx.AsyncClient(transport=httpx.MockTransport(hub)) as c:
        found = await modelhub.safetensors_header("owner/drawer", UNET, client=c, revision=COMMIT)
    if answer == "ignores":
        assert pytorch_builds.loaded_bytes(found, "float16") == 8, "the file read from its start, only so far"
    else:
        assert found is None


# --- a modular pipeline from one repository (D239) ---


def modular_repository() -> dict[str, bytes]:
    """A modular pipeline's repository, its upsampler another repository's, its weights stand-ins."""
    def entry(library, name, folder, repository=REPO):
        return [library, name, {"pretrained_model_name_or_path": repository, "revision": None, "subfolder": folder,
                                "type_hint": [library, name], "variant": None}]

    index = {"_blocks_class_name": "Flux3DistilledAutoBlocks", "_class_name": "Flux3DistilledModularPipeline",
             "text_encoder": entry("transformers", "Qwen3VLForConditionalGeneration", "text_encoder"),
             "tokenizer": entry("transformers", "Qwen3VLProcessor", "text_encoder"),
             "transformer": entry("diffusers", "Flux3Transformer2DModel", "transformer"),
             "vae": entry("diffusers", "AutoencoderKLFlux2", "vae"),
             "prompt_upsampler": entry("transformers", "Qwen3_5ForConditionalGeneration", "", "owner/upsampler"),
             "prompt_upsampler_processor": entry("transformers", "AutoProcessor", "", "owner/upsampler")}
    return {
        "modular_model_index.json": json.dumps(index).encode(), "model.safetensors": b"w" * 50,
        "text_encoder/config.json": json.dumps({"architectures": ["Qwen3VLForConditionalGeneration"]}).encode(),
        "text_encoder/model.safetensors": b"t" * 30, "text_encoder/tokenizer.json": b"{}",
        "text_encoder/tokenizer_config.json": json.dumps({"tokenizer_class": "Qwen2Tokenizer"}).encode(),
        "transformer/config.json": json.dumps({"_class_name": "Flux3Transformer2DModel"}).encode(),
        "transformer/diffusion_pytorch_model.safetensors": b"x" * 40,
        "vae/config.json": json.dumps({"_class_name": "AutoencoderKLFlux2"}).encode(),
        "vae/diffusion_pytorch_model.safetensors": b"v" * 10,
    }


async def test_a_modular_pipeline_is_fetched_without_another_repositorys_parts_and_planned_by_its_blocks(tmp_path):
    hub = Hub(modular_repository())
    engine = engine_for(tmp_path, hub, spec={**SPEC, "dtype": "bfloat16"})
    await pull(engine)
    assert "model.safetensors" not in hub.fetched(), "nothing at the root"
    assert not [r for r in hub.seen if "upsampler" in str(r.url)], "the other repository is never asked"
    engine.set_residency("pinned")
    engine._wanted = {TAG}
    build = engine._plan()["builds"][TAG]
    assert build["pipeline"] == "Flux3DistilledModularPipeline"
    assert build["reference_pictures"] is True, "its pipeline is on the task's list of those that draw from pictures (D242)"
    assert build["answers"]["model"] == "text_encoder" and build["answers"]["processor"] == "tokenizer", \
        "its text encoder is a model that also answers in words, given its messages by its processor (D243)"
    assert set(build["answers"]["inputs"]) == {"messages", "max_tokens"}
    assert build["modular"] == {"blocks": "Flux3DistilledAutoBlocks", "drop": ["prompt_upsampler"], "components": {
        "text_encoder": ["transformers", "Qwen3VLForConditionalGeneration", "text_encoder"],
        "tokenizer": ["transformers", "Qwen3VLProcessor", "text_encoder"],
        "transformer": ["diffusers", "Flux3Transformer2DModel", "transformer"],
        "vae": ["diffusers", "AutoencoderKLFlux2", "vae"]}}
    assert build["classes"] == {"pipelines": ["Flux3DistilledModularPipeline"],
                                "diffusers": ["AutoencoderKLFlux2", "Flux3Transformer2DModel"],
                                "transformers": ["Qwen3VLForConditionalGeneration", "Qwen3VLProcessor"]}


async def test_a_modular_pipelines_build_that_says_quantized_is_refused_before_its_weights_move(tmp_path):
    """Its blocks load its models by the library's own code, which takes no 8-bit layer (D292)."""
    hub = Hub(modular_repository())
    engine = engine_for(tmp_path, hub, spec={**SPEC, "dtype": "bfloat16", "quantized": "int8"})
    with pytest.raises(Exception, match="a modular pipeline's build takes no 8-bit layers"):
        await pull(engine)
    assert not {p for p in hub.fetched() if p.endswith(".safetensors")}


def test_the_servers_own_import_check_is_the_installs():
    """A literal there (the agent runs only literal argument lists), held to the install's (D240)."""
    source = (ROOT / "agent/src/gpm_agent/pytorch_engine.py").read_text()
    joined = source.replace('"\n                                          "', "")
    assert pytorch_install.IMPORTS_TORCHVISION in joined
