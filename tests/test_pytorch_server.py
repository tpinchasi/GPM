"""The pool's own PyTorch server (D216 (1), (3), (4)) and its memory fit check (D215).

No PyTorch, no GPU, no network: the server's runtime and pipeline loader are injected — a stand-in
for PyTorch's Metal backend that counts the memory it is told builds take, and pipelines that draw
nothing. Where the real loader is read, diffusers and transformers are stand-in modules that record
how they were called.
"""

from __future__ import annotations

import base64
import hashlib
import inspect
import json
import pathlib
import sys
import threading
import types

import httpx
import pytest
from gpm_agent import pytorch_builds, pytorch_server
from gpm_agent.facts import Probes, memory
from gpm_agent.pytorch_server import (
    BadInput,
    Cancelled,
    DoesNotFit,
    ModelFault,
    Server,
    checked_inputs,
    fit_problem,
)

GB = 10**9
SHAPE = pytorch_builds.tasks()["text-to-image"]["predict"]["inputs"]
CLASSES = {"pipelines": pytorch_builds.tasks()["text-to-image"]["pipelines"],
           **pytorch_builds.tasks()["text-to-image"]["classes"]}


class Picture:
    width, height = 64, 48

    def save(self, out, format):  # noqa: A002 — Pillow's own name
        out.write(b"\x89PNG not a real picture")


class Pipeline:
    """A text-to-image pipeline that draws nothing, calls back after each step, and records every
    call — so a test sees what it was asked, and that nothing was ever offloaded."""

    def __init__(self, tag, runtime=None, grows=0, scales=False):
        self.tag, self.calls, self.methods = tag, [], []
        #: What a picture larger than the warm-up's takes beyond what the build holds: Metal's cache,
        #: kept until the server releases it.
        self.runtime, self.grows = runtime, grows
        #: Whether what it takes grows with the picture's pixels (`grows` at 1024x1024), not flat.
        self.scales = scales

    def __call__(self, prompt, num_inference_steps=30, width=1024, height=1024, guidance_scale=5.0,
                 negative_prompt=None, generator=None, callback_on_step_end=None):
        self.calls.append({"prompt": prompt, "steps": num_inference_steps, "width": width, "height": height,
                           "guidance_scale": guidance_scale, "negative_prompt": negative_prompt})
        if self.grows and width * height > 256 * 256:
            took = self.grows * width * height // (1024 * 1024) if self.scales else self.grows
            self.runtime.allocated_now += took
            self.runtime.cache += took
        for index in range(num_inference_steps):
            if callback_on_step_end is not None:
                callback_on_step_end(self, index, index, {})
        return types.SimpleNamespace(images=[Picture()])

    def __getattr__(self, name):
        if "offload" in name:
            raise AssertionError(f"{name} called: nothing is offloaded on shared memory")
        raise AttributeError(name)


class Runtime:
    """PyTorch's Metal backend, as the server sees it: a budget, and the memory builds hold."""

    device = "mps"

    def __init__(self, budget=36 * GB):
        self.recommended = budget
        self.allocated_now = 0
        self.cache = 0
        self.sizes: dict[str, int] = {}
        self.released = 0

    def unavailable(self):
        return None

    def budget(self):
        return self.recommended

    def allocated(self):
        return self.allocated_now

    def release(self):
        self.released += 1
        self.allocated_now -= self.cache
        self.cache = 0

    def dtype(self, name):
        return name

    def generator(self, seed):
        return ("generator", seed)


class Machine:
    """A loader and what the machine has available: each build takes what its `size` says."""

    def __init__(self, runtime, available=40 * GB):
        self.runtime, self.free, self.loaded = runtime, available, []

    def loader(self, entry, runtime):
        size = entry["size"]
        runtime.allocated_now += size
        self.free -= size
        self.loaded.append(entry["path"])
        pipeline = Pipeline(entry["path"], runtime, entry.get("grows", 0), entry.get("scales", False))
        pipeline.size = size
        return pipeline

    def available(self):
        return self.free


def entry(name, need, *, pinned=False, size=None, **extra):
    return {"path": f"/models/{name}", "task": "text-to-image", "dtype": "float16", "variant": None,
            "pipeline": "StableDiffusionXLPipeline", "classes": CLASSES, "inputs": SHAPE,
            "memory_bytes": need, "pinned": pinned, "size": size if size is not None else need, **extra}


def server(*, budget=36 * GB, available=40 * GB, reserve=8 * GB, clock=None, deadline_s=600.0, settle_s=0.0, sleep=None,
           plan_path=None):
    runtime = Runtime(budget)
    machine = Machine(runtime, available)

    def unload_frees(build):
        if build.pipeline is not None:
            machine.free += build.pipeline.size
            runtime.allocated_now -= build.pipeline.size
        original(build)

    made = Server(plan_path, runtime=runtime, loader=machine.loader, available=machine.available,
                  total=lambda: 48 * GB, **({"clock": clock} if clock else {}), deadline_s=deadline_s,
                  settle_s=settle_s, **({"sleep": sleep} if sleep else {}))
    original = made._unload
    made._unload = unload_frees
    made.reserve = reserve
    return made, machine


def plan(reserve=8 * GB, **builds):
    return json.dumps({"reserve_bytes": reserve, "builds": builds}).encode()


def never_gone():
    return False


# --- the inputs, as the task's shape says (D216 (4)) ---


def test_the_text_to_image_inputs_are_checked_against_the_tasks_shape():
    assert checked_inputs({"prompt": "a lighthouse", "steps": 4, "width": 512, "height": 768, "guidance": 0.0,
                           "seed": 7, "negative_prompt": "fog"}, SHAPE)["width"] == 512


@pytest.mark.parametrize(("inputs", "said"), [
    ({"prompt": "x", "style": "oil"}, "does not take: style"),
    ({}, "'prompt' is missing"),
    ({"prompt": "   "}, "prompt is text of 1 to 4000"),
    ({"prompt": "x" * 4001}, "prompt is text of 1 to 4000"),
    ({"prompt": "x", "negative_prompt": "y" * 4001}, "negative_prompt is text of 0 to 4000"),
    ({"prompt": "x", "width": 500}, "multiple of 16"),
    ({"prompt": "x", "width": 4096}, "from 64 to 2048"),
    ({"prompt": "x", "steps": True}, "a whole number"),
    ({"prompt": "x", "steps": 0}, "from 1 to 100"),
    ({"prompt": "x", "steps": 2.5}, "a whole number"),
    ({"prompt": "x", "guidance": 51}, "from 0 to 50"),
    ({"prompt": "x", "seed": -1}, "from 0"),
    ({"prompt": 7}, "prompt is text"),
    ("a prompt", "is an object"),
])
def test_inputs_outside_the_shape_are_refused_in_words(inputs, said):
    with pytest.raises(BadInput, match=said):
        checked_inputs(inputs, SHAPE)


# --- the fit check (D215) ---


def test_a_build_fits_within_the_budget_less_what_is_held_and_what_is_available_less_the_reserve():
    assert fit_problem(10 * GB, 36 * GB, 18 * GB, 30 * GB, 8 * GB) is None
    over_budget = fit_problem(20 * GB, 36 * GB, 10 * GB, 60 * GB, 8 * GB)
    assert over_budget == ("does_not_fit: needs 20.0 GB; the budget has 18.0 GB left (36.0 GB, less the 8.0 GB "
                           "reserve and the 10.0 GB this server's loaded builds may use)"), "the budget is net of the reserve (D215 (1))"
    over_available = fit_problem(20 * GB, 36 * GB, 0, 25 * GB, 8 * GB)
    assert "the machine has 17.0 GB available beyond its reserve (25.0 GB available, 8.0 GB reserved)" in over_available
    assert fit_problem(10 * GB, None, 0, None, 8 * GB) is None, "nothing known: nothing to hold it to"


def test_a_pinned_build_loads_where_it_fits_and_reports_what_it_holds():
    made, machine = server()
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True, size=9 * GB)))
    described = made.describe()
    assert described["data"] == [{"id": "a", "loaded": True, "pinned": True, "busy": 0, "held_bytes": 9 * GB,
                                  "counted_bytes": 10 * GB, "measured": True, "peak_bytes": 9 * GB}]
    assert described["memory"]["counted_bytes"] == 10 * GB, "counted at the plan's figure, more than it holds"
    assert described["plan"] == hashlib.sha256(plan(a=entry("a", 10 * GB, pinned=True, size=9 * GB))).hexdigest()
    assert described["memory"]["budget_bytes"] == 36 * GB and described["memory"]["budget_from"] == "metal"
    assert described["memory"]["held_bytes"] == 9 * GB and described["memory"]["reserve_bytes"] == 8 * GB


def test_the_budget_is_three_quarters_of_memory_until_metal_says():
    made, _ = server(budget=None)
    assert made.budget() == (36 * GB, "three quarters of memory")


def test_a_build_too_large_for_the_machine_is_refused_with_the_numbers_and_never_loaded():
    """The 2026-11-29 check: a 34 GB model on a 48 GB Mac. The fit check refuses it before it starts."""
    made, machine = server(budget=36 * GB, available=30 * GB, reserve=9 * GB)
    made.apply_plan(plan(reserve=9 * GB, big=entry("big", 38 * GB, pinned=True)))
    row = made.describe()["data"][0]
    assert not row["loaded"] and machine.loaded == []
    assert row["error"].startswith("does_not_fit: needs 38.0 GB; the budget has 27.0 GB left (36.0 GB, less the "
                                   "9.0 GB reserve and the 0.0 GB this server's loaded builds may use)")
    assert "21.0 GB available beyond its reserve (30.0 GB available, 9.0 GB reserved)" in row["error"]


def test_the_least_recently_used_build_is_unloaded_first_to_make_room():
    clock = Clock()
    made, machine = server(budget=36 * GB, available=30 * GB, reserve=8 * GB, clock=clock)
    made.apply_plan(plan(a=entry("a", 10 * GB), b=entry("b", 10 * GB), c=entry("c", 10 * GB)))
    assert machine.loaded == [], "a build no one pinned waits for its first request"
    made.predict("a", {"prompt": "x", "steps": 1}, never_gone)
    clock.now += 1
    made.predict("b", {"prompt": "x", "steps": 1}, never_gone)
    clock.now += 1
    made.predict("a", {"prompt": "x", "steps": 1}, never_gone)  # a is now the more recently used
    made.predict("c", {"prompt": "x", "steps": 1}, never_gone)
    loaded = {row["id"] for row in made.describe()["data"] if row["loaded"]}
    assert loaded == {"a", "c"}, "b, the least recently used, made room"


def test_a_build_serving_a_request_is_never_unloaded_and_a_pinned_one_never_yields():
    made, machine = server(budget=36 * GB, available=30 * GB, reserve=8 * GB)
    made.apply_plan(plan(pinned=entry("pinned", 10 * GB, pinned=True), busy=entry("busy", 10 * GB),
                         new=entry("new", 10 * GB)))
    made.predict("busy", {"prompt": "x", "steps": 1}, never_gone)
    made.builds["busy"].busy += 1  # a request in it now
    with pytest.raises(DoesNotFit, match="does_not_fit: needs 10.0 GB"):
        made.predict("new", {"prompt": "x", "steps": 1}, never_gone)
    assert {row["id"] for row in made.describe()["data"] if row["loaded"]} == {"pinned", "busy"}
    assert "does_not_fit" in next(r for r in made.describe()["data"] if r["id"] == "new")["error"]
    made.builds["busy"].busy -= 1
    made.predict("new", {"prompt": "x", "steps": 1}, never_gone)
    assert {row["id"] for row in made.describe()["data"] if row["loaded"]} == {"pinned", "new"}


def test_memory_given_back_by_an_unload_counts_even_before_the_system_shows_it():
    made, machine = server(budget=36 * GB, available=30 * GB, reserve=8 * GB)
    made._unload = made.__class__._unload.__get__(made)  # an unload the system does not see at once
    made.apply_plan(plan(old=entry("old", 12 * GB), new=entry("new", 20 * GB)))
    made.predict("old", {"prompt": "x", "steps": 1}, never_gone)
    made.predict("new", {"prompt": "x", "steps": 1}, never_gone)
    assert [r["id"] for r in made.describe()["data"] if r["loaded"]] == ["new"]


def test_nothing_is_ever_offloaded_and_the_server_never_asks_for_a_device_map():
    source = pathlib.Path(pytorch_server.__file__).read_text()
    assert "offload" not in source.replace("offloaded", "").replace("an offload", "")
    assert "device_map" not in source and "max_memory=" not in source


# --- requests ---


def test_a_request_draws_with_the_tasks_inputs_and_answers_in_the_tasks_shape():
    made, machine = server()
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True)))
    outputs = made.predict("a", {"prompt": "a lighthouse", "steps": 3, "width": 512, "height": 768, "seed": 9,
                                 "guidance": 1.5, "negative_prompt": "fog"}, never_gone)
    assert set(outputs) == {"image", "seed", "width", "height", "steps", "seconds"}
    assert base64.b64decode(outputs["image"]).startswith(b"\x89PNG")
    assert (outputs["seed"], outputs["steps"]) == (9, 3)
    call = made.builds["a"].pipeline.calls[-1]
    assert call == {"prompt": "a lighthouse", "steps": 3, "width": 512, "height": 768, "guidance_scale": 1.5,
                    "negative_prompt": "fog"}


def test_steps_left_out_are_the_pipelines_own_and_said_back():
    made, _ = server()
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True)))
    assert made.predict("a", {"prompt": "x"}, never_gone)["steps"] == 30


def test_a_request_stops_between_steps_when_its_caller_goes_or_its_deadline_passes():
    clock = Clock()
    made, _ = server(clock=clock, deadline_s=10)
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True)))
    calls = []

    def goes_after_two():
        calls.append(1)
        return len(calls) > 2

    with pytest.raises(Cancelled, match="the caller went"):
        made.predict("a", {"prompt": "x", "steps": 50}, goes_after_two)
    assert len(calls) == 3, "stopped at the step it was seen gone"

    def slow():
        clock.now += 4
        return False

    with pytest.raises(Cancelled, match="deadline"):
        made.predict("a", {"prompt": "x", "steps": 50}, slow)
    assert made.builds["a"].busy == 0 and not made.builds["a"].worker.locked()


def test_one_worker_per_build():
    made, _ = server()
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True)))
    inside, release = threading.Event(), threading.Event()
    build = made.builds["a"]
    original = build.pipeline.__call__

    def held(**kwargs):
        inside.set()
        release.wait(5)
        return original(**kwargs)

    build.pipeline = HeldPipeline(held)
    first = threading.Thread(target=made.predict, args=("a", {"prompt": "x", "steps": 1}, never_gone))
    first.start()
    assert inside.wait(5)
    assert build.worker.locked(), "the first request holds the build's one worker"
    release.set()
    first.join(5)
    assert not build.worker.locked()


class HeldPipeline:
    def __init__(self, call):
        self.call = call

    def __call__(self, prompt, num_inference_steps=30, width=1024, height=1024, guidance_scale=5.0,
                 negative_prompt=None, generator=None, callback_on_step_end=None):
        return self.call(prompt=prompt, num_inference_steps=num_inference_steps, width=width, height=height,
                         guidance_scale=guidance_scale, negative_prompt=negative_prompt, generator=generator,
                         callback_on_step_end=callback_on_step_end)


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


# --- the plan ---


def test_the_plan_is_read_again_when_the_agent_rewrites_it(tmp_path):
    runtime = Runtime()
    machine = Machine(runtime)
    path = tmp_path / "plan.json"
    made = Server(str(path), runtime=runtime, loader=machine.loader, available=machine.available, total=lambda: 48 * GB)
    first = plan(a=entry("a", 10 * GB, pinned=True))
    path.write_bytes(first)
    assert made.read_plan_if_changed() and made.applied == hashlib.sha256(first).hexdigest()
    assert not made.read_plan_if_changed(), "nothing new: nothing done"
    second = plan(b=entry("b", 5 * GB, pinned=True))
    path.write_bytes(second)
    assert made.read_plan_if_changed()
    assert [r["id"] for r in made.describe()["data"]] == ["b"] and made.applied == hashlib.sha256(second).hexdigest()
    assert made.held() == 5 * GB, "a, no longer planned, was unloaded"


def test_a_build_leaving_the_plan_with_a_request_in_it_is_unloaded_once_the_request_ends():
    made, machine = server()
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True)))
    build = made.builds["a"]
    build.busy += 1
    made.apply_plan(plan())
    assert build.loaded and made.held() == 10 * GB, "still counted while it serves"
    build.busy -= 1
    with made._state:
        made._drop_retired()
    assert not build.loaded and made.held() == 0


def test_a_plan_entry_with_a_class_the_server_never_loads_is_that_builds_failure():
    made, machine = server()
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True, pipeline="DiffusionPipeline"),
                         b=entry("b", 10 * GB, pinned=True, pipeline="AutoPipelineForText2Image")))
    rows = {r["id"]: r for r in made.describe()["data"]}
    assert not rows["a"]["loaded"] and "not a pipeline class this server loads" in rows["a"]["error"]
    assert "not a pipeline class" in rows["b"]["error"] and machine.loaded == []


def test_a_pinned_build_that_did_not_fit_is_tried_again_with_the_next_plan():
    made, machine = server(available=10 * GB, reserve=4 * GB)
    made.apply_plan(json.dumps({"reserve_bytes": 4 * GB, "attempt": 1, "builds": {"a": entry("a", 10 * GB, pinned=True)}}).encode())
    assert "does_not_fit" in made.describe()["data"][0]["error"]
    machine.free = 20 * GB  # something else on the machine was closed
    made.apply_plan(json.dumps({"reserve_bytes": 4 * GB, "attempt": 2, "builds": {"a": entry("a", 10 * GB, pinned=True)}}).encode())
    assert made.describe()["data"][0]["loaded"]


# --- loading by the task's concrete classes only (D216 (3)) ---


def stand_in_libraries(monkeypatch, calls):
    class PreTrainedModel:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls.append((cls.__name__, path, kwargs))
            return cls()

    class CLIPTextModel(PreTrainedModel):
        pass

    class CLIPTextModelWithProjection(PreTrainedModel):
        pass

    class CLIPTokenizer:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            raise AssertionError("tokenizers are the pipeline's to load, by the listed class")

    class StableDiffusionXLPipeline:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls.append((cls.__name__, path, kwargs))
            made = cls()
            made.moved = []
            made.to = lambda device: made.moved.append(device)
            return made

    class DiffusionPipeline(StableDiffusionXLPipeline):
        pass

    transformers = types.ModuleType("transformers")
    transformers.PreTrainedModel = PreTrainedModel
    transformers.CLIPTextModel = CLIPTextModel
    transformers.CLIPTextModelWithProjection = CLIPTextModelWithProjection
    transformers.CLIPTokenizer = CLIPTokenizer
    diffusers = types.ModuleType("diffusers")
    diffusers.StableDiffusionXLPipeline = StableDiffusionXLPipeline
    diffusers.DiffusionPipeline = DiffusionPipeline
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)


INDEX = {"_class_name": "StableDiffusionXLPipeline", "_diffusers_version": "0.43.0",
         "text_encoder": ["transformers", "CLIPTextModel"], "text_encoder_2": ["transformers", "CLIPTextModelWithProjection"],
         "tokenizer": ["transformers", "CLIPTokenizer"], "unet": ["diffusers", "UNet2DConditionModel"],
         "vae": ["diffusers", "AutoencoderKL"], "scheduler": ["diffusers", "EulerDiscreteScheduler"],
         "image_encoder": [None, None]}


def test_a_build_is_loaded_by_its_concrete_classes_offline_safetensors_only_and_never_trusting_remote_code(
        tmp_path, monkeypatch):
    calls = []
    stand_in_libraries(monkeypatch, calls)
    (tmp_path / "model_index.json").write_text(json.dumps(INDEX))
    pipeline = pytorch_server.load_pipeline({**entry("a", GB), "path": str(tmp_path), "variant": "fp16"}, Runtime())
    by_name = {name: (path, kwargs) for name, path, kwargs in calls}
    for encoder, folder in (("CLIPTextModel", "text_encoder"), ("CLIPTextModelWithProjection", "text_encoder_2")):
        path, kwargs = by_name[encoder]
        assert path == str(tmp_path / folder)
        assert kwargs == {"dtype": "float16", "use_safetensors": True, "local_files_only": True,
                          "trust_remote_code": False, "attn_implementation": "sdpa", "variant": "fp16"}
    path, kwargs = by_name["StableDiffusionXLPipeline"]
    assert path == str(tmp_path) and kwargs["use_safetensors"] is True and kwargs["local_files_only"] is True
    assert kwargs["trust_remote_code"] is False and kwargs["variant"] == "fp16" and kwargs["torch_dtype"] == "float16"
    assert set(kwargs) - {"torch_dtype", "use_safetensors", "local_files_only", "trust_remote_code", "variant"} == \
        {"text_encoder", "text_encoder_2"}, "the encoders loaded here are handed in, nothing else is said"
    assert "DiffusionPipeline" not in by_name and pipeline.moved == ["mps"]


@pytest.mark.parametrize(("change", "said"), [
    ({"pipeline": "DiffusionPipeline"}, "not one this task loads"),
    ({"pipeline": "FluxPipeline"}, "not one this task loads"),  # not in the stand-in library
    ({"classes": {**CLASSES, "pipelines": []}}, "not one this task loads"),
])
def test_the_loader_refuses_a_class_off_the_tasks_list_or_a_factory(tmp_path, monkeypatch, change, said):
    stand_in_libraries(monkeypatch, [])
    (tmp_path / "model_index.json").write_text(json.dumps(INDEX))
    with pytest.raises(ModelFault, match=said):
        pytorch_server.load_pipeline({**entry("a", GB), "path": str(tmp_path), **change}, Runtime())


def test_the_loader_refuses_a_model_index_naming_another_pipeline_or_an_unlisted_encoder(tmp_path, monkeypatch):
    stand_in_libraries(monkeypatch, [])
    (tmp_path / "model_index.json").write_text(json.dumps({**INDEX, "_class_name": "DiffusionPipeline"}))
    with pytest.raises(ModelFault, match="another pipeline"):
        pytorch_server.load_pipeline({**entry("a", GB), "path": str(tmp_path)}, Runtime())
    (tmp_path / "model_index.json").write_text(json.dumps({**INDEX, "text_encoder": ["transformers", "AutoModel"]}))
    with pytest.raises(ModelFault, match="AutoModel is not one this task loads"):
        pytorch_server.load_pipeline({**entry("a", GB), "path": str(tmp_path)}, Runtime())


def test_the_environment_is_offline_with_remote_code_off_before_either_library_is_imported():
    environ = {"TRUST_REMOTE_CODE": "1", "HF_TOKEN": "hf_not_a_real_token", "PATH": "/usr/bin"}
    pytorch_server.harden_environment(environ)
    assert "TRUST_REMOTE_CODE" not in environ and "HF_TOKEN" not in environ
    assert environ["HF_HUB_OFFLINE"] == "1" and environ["DIFFUSERS_DISABLE_REMOTE_CODE"] == "1"
    source = pathlib.Path(pytorch_server.__file__).read_text()
    main = inspect.getsource(pytorch_server.main)
    assert main.index("harden_environment()") < main.index("TorchRuntime()")
    assert "\nimport torch" not in source and "\nimport diffusers" not in source, "imported only once hardened"


def test_the_server_imports_nothing_of_the_agent():
    source = pathlib.Path(pytorch_server.__file__).read_text()
    assert "gpm_agent" not in source and "from ." not in source


def test_available_memory_is_read_as_the_agents_facts_read_it():
    vm_stat = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:  100000.\n"
               "Pages active:  900000.\nPages inactive:  200000.\nPages speculative:  5.\nPages purgeable:  30000.\n")
    facts = memory(Probes(system=lambda: "Darwin", run=lambda argv: vm_stat if argv == ["vm_stat"] else "51539607552"))
    assert pytorch_server.parse_vm_stat(vm_stat) == facts["available_bytes"] == 330000 * 16384
    assert pytorch_server.parse_meminfo("MemTotal: 100 kB\nMemAvailable: 40 kB\n") == 40 * 1024


# --- over HTTP, on loopback ---


@pytest.fixture
def http():
    made, machine = server()
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True), big=entry("big", 100 * GB)))
    listening = pytorch_server.serve(made, 0)
    threading.Thread(target=listening.serve_forever, daemon=True).start()
    host, port = listening.server_address
    assert host == "127.0.0.1"
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10) as client:
        yield client
    listening.shutdown()


def test_the_server_answers_the_predict_contract(http):
    assert http.get("/health").status_code == 200
    models = http.get("/v1/models").json()
    assert {r["id"]: r["loaded"] for r in models["data"]} == {"a": True, "big": False}
    assert models["memory"]["budget_bytes"] == 36 * GB
    answer = http.post("/v1/predict", json={"model": "a", "inputs": {"prompt": "x", "steps": 2}})
    assert answer.status_code == 200 and answer.json()["model"] == "a" and answer.json()["outputs"]["steps"] == 2


@pytest.mark.parametrize(("body", "status", "said"), [
    ({"model": "a", "inputs": {"prompt": "x", "colour": "red"}}, 400, "does not take: colour"),
    ({"model": "nobody", "inputs": {"prompt": "x"}}, 404, "not served here"),
    ({"model": "big", "inputs": {"prompt": "x"}}, 503, "does_not_fit: needs 100.0 GB"),
    ({"inputs": {}}, 400, "send `model`"),
])
def test_the_server_refuses_in_words(http, body, status, said):
    answer = http.post("/v1/predict", json=body)
    assert answer.status_code == status and said in answer.json()["error"]["message"]


def test_the_server_refuses_a_body_too_large_and_a_path_it_does_not_serve(http):
    assert http.post("/v1/predict", content=b"{" + b" " * (pytorch_server.MAX_BODY + 1) + b"}",
                     headers={"Content-Type": "application/json"}).status_code == 413
    assert http.get("/v1/other").status_code == 404


# --- found in review ---


def test_nothing_is_unloaded_for_a_build_that_would_not_fit_even_with_every_one_of_them_gone():
    """A request for a build that can never fit here must not flush every other build first."""
    made, machine = server(budget=36 * GB, available=30 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 10 * GB), b=entry("b", 10 * GB), huge=entry("huge", 40 * GB)))
    made.predict("a", {"prompt": "x", "steps": 1}, never_gone)
    made.predict("b", {"prompt": "x", "steps": 1}, never_gone)
    with pytest.raises(DoesNotFit, match="needs 40.0 GB"):
        made.predict("huge", {"prompt": "x", "steps": 1}, never_gone)
    assert {r["id"] for r in made.describe()["data"] if r["loaded"]} == {"a", "b"}


def test_the_deadline_bounds_the_wait_for_another_builds_load():
    made, _ = server(deadline_s=0.2)
    made.apply_plan(plan(a=entry("a", 10 * GB)))
    made._loading.acquire()  # another build's long load
    try:
        with pytest.raises(Cancelled, match="while another build was loading"):
            made.predict("a", {"prompt": "x", "steps": 1}, never_gone)
    finally:
        made._loading.release()
    assert made.builds["a"].busy == 0


def test_a_failed_pinned_build_is_tried_again_only_when_the_agent_asks_again():
    made, machine = server(available=10 * GB, reserve=4 * GB)
    build = {"a": entry("a", 10 * GB, pinned=True)}
    made.apply_plan(json.dumps({"reserve_bytes": 4 * GB, "attempt": 1, "builds": build}).encode())
    machine.free = 20 * GB
    made.apply_plan(json.dumps({"reserve_bytes": 3 * GB, "attempt": 1, "builds": build}).encode())
    assert not made.describe()["data"][0]["loaded"], "another rewrite of the plan is not a retry"
    made.apply_plan(json.dumps({"reserve_bytes": 3 * GB, "attempt": 2, "builds": build}).encode())
    assert made.describe()["data"][0]["loaded"]


def test_a_figure_not_measured_is_not_said_to_be_measured():
    made, machine = server()
    made.runtime.allocated = lambda: None
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True)))
    row = made.describe()["data"][0]
    assert row["loaded"] and row["held_bytes"] == 10 * GB and row["measured"] is False


def test_an_owners_python_holding_a_forbidden_library_is_found_without_importing_it():
    present = {"peft", "torch"}
    assert pytorch_server.forbidden_present(lambda name: object() if name in present else None) == ["peft"]
    source = inspect.getsource(pytorch_server.main)
    assert source.index("forbidden_present()") < source.index("TorchRuntime()")


# --- a request's memory counts, and is given back (D220) ---


BIG = {"prompt": "x", "steps": 2, "width": 1024, "height": 1024}


def test_a_requests_peak_raises_the_builds_figure_and_the_cache_is_given_back():
    """The 2026-11-30 check: SDXL held 8.7 GB after its one-step 256x256 warm-up, and a 1024x1024
    request took the process to 18 GB, which stayed. Here a build holds 7 GB and a real picture
    takes 11 GB more."""
    made, machine = server()
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True, size=7 * GB, grows=11 * GB)))
    row = made.describe()["data"][0]
    assert (row["held_bytes"], row["peak_bytes"], row["counted_bytes"]) == (7 * GB, 7 * GB, 10 * GB), \
        "the warm-up's peak is all that is known: counted at the plan's figure, which is more"
    released = made.runtime.released
    made.predict("a", BIG, never_gone)
    row = made.describe()["data"][0]
    assert (row["held_bytes"], row["peak_bytes"], row["counted_bytes"]) == (7 * GB, 18 * GB, 18 * GB)
    assert row["measured"] is True
    assert made.runtime.released == released + 1 and made.runtime.allocated_now == 7 * GB, \
        "the cache went back to the machine after the request"
    made.predict("a", {"prompt": "x", "steps": 1, "width": 256, "height": 256}, never_gone)
    assert made.describe()["data"][0]["peak_bytes"] == 18 * GB, "only ever raised"
    assert made.describe()["memory"]["counted_bytes"] == 18 * GB and made.describe()["memory"]["held_bytes"] == 7 * GB


def test_the_cache_is_given_back_after_a_failed_or_cancelled_request_too():
    made, _ = server()
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True, size=7 * GB, grows=11 * GB)))
    build = made.builds["a"]
    released = made.runtime.released
    with pytest.raises(Cancelled):
        made.predict("a", BIG, lambda: True)
    assert made.runtime.released == released + 1 and made.runtime.allocated_now == 7 * GB
    assert build.peak == 18 * GB, "a cancelled request's peak is still what it took"

    def fails(**kwargs):
        made.runtime.allocated_now += 3 * GB
        made.runtime.cache += 3 * GB
        raise RuntimeError("out of memory")

    build.pipeline = HeldPipeline(fails)
    with pytest.raises(RuntimeError):
        made.predict("a", BIG, never_gone)
    assert made.runtime.released == released + 2 and made.runtime.allocated_now == 7 * GB
    assert not build.running and made._active == 0 and build.busy == 0 and not build.worker.locked()


def test_a_measurement_is_taken_only_from_a_request_that_ran_alone():
    """Metal's figure is the whole process's: a request beside another's is not measured."""
    made, _ = server(budget=100 * GB, available=100 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=11 * GB),
                         b=entry("b", 5 * GB, pinned=True, size=5 * GB)))
    inside, release = threading.Event(), threading.Event()
    original = made.builds["b"].pipeline

    def held(**kwargs):
        inside.set()
        release.wait(5)
        return original(**kwargs)

    made.builds["b"].pipeline = HeldPipeline(held)
    beside = threading.Thread(target=made.predict, args=("b", BIG, never_gone))
    beside.start()
    assert inside.wait(5)
    made.predict("a", BIG, never_gone)
    release.set()
    beside.join(5)
    assert made.builds["a"].peak == 7 * GB, "taken beside another request: not a measurement"
    made.predict("a", BIG, never_gone)
    assert made.builds["a"].peak == 18 * GB


def test_the_fit_check_counts_each_loaded_build_at_its_figure_not_at_what_it_holds_idle():
    made, _ = server(budget=36 * GB, available=40 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=11 * GB), b=entry("b", 12 * GB)))
    made.predict("a", BIG, never_gone)
    with pytest.raises(DoesNotFit, match=r"needs 12.0 GB; the budget has 10.0 GB left \(36.0 GB, less the 8.0 GB "
                                         r"reserve and the 18.0 GB this server's loaded builds may use\)"):
        made.predict("b", {"prompt": "x", "steps": 1}, never_gone)


def test_what_a_loaded_builds_requests_may_take_is_kept_out_of_what_is_available():
    made, _ = server(budget=100 * GB, available=30 * GB, reserve=4 * GB)
    made.apply_plan(plan(reserve=4 * GB, a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=11 * GB), b=entry("b", 10 * GB)))
    made.predict("a", BIG, never_gone)  # 23 GB available now, 11 GB of it kept for a's requests
    with pytest.raises(DoesNotFit, match=r"the machine has 8.0 GB available beyond its reserve \(23.0 GB available, "
                                         r"4.0 GB reserved, 11.0 GB kept for the loaded builds' requests\)"):
        made.predict("b", {"prompt": "x", "steps": 1}, never_gone)


def test_a_yielding_build_makes_room_by_its_figure_and_nothing_is_unloaded_where_that_would_not_be_enough():
    made, _ = server(budget=36 * GB, available=60 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, size=7 * GB, grows=11 * GB), b=entry("b", 20 * GB),
                         huge=entry("huge", 29 * GB)))
    made.predict("a", BIG, never_gone)  # a holds 7 GB and is counted at 18
    with pytest.raises(DoesNotFit, match="needs 29.0 GB"):
        made.predict("huge", {"prompt": "x", "steps": 1}, never_gone)
    assert made.builds["a"].loaded, "28 GB is all there would be with a gone: a is not unloaded for nothing"
    made.predict("b", {"prompt": "x", "steps": 1}, never_gone)
    assert not made.builds["a"].loaded and made.builds["b"].loaded, "a gone gives back its 18 GB, not its 7"


def test_a_request_the_machine_has_no_room_for_now_is_refused_with_the_numbers_rather_than_run():
    made, machine = server(available=40 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=11 * GB)))
    made.predict("a", BIG, never_gone)  # a needs 11 GB beyond what it holds
    calls = len(made.builds["a"].pipeline.calls)
    machine.free = 15 * GB  # something else on the machine took memory
    with pytest.raises(DoesNotFit, match=r"does_not_fit: a request to a needs 11.0 GB beyond what the build holds; "
                                         r"the machine has 7.0 GB available beyond its reserve \(15.0 GB available, "
                                         r"8.0 GB reserved\)"):
        made.predict("a", BIG, never_gone)
    assert len(made.builds["a"].pipeline.calls) == calls, "not run"
    assert made.builds["a"].loaded and "error" not in made.describe()["data"][0], "the build itself is fine"
    machine.free = 19 * GB
    made.predict("a", BIG, never_gone)


def test_the_request_check_is_answered_503_does_not_fit_over_http():
    made, machine = server(available=40 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=11 * GB)))
    made.predict("a", BIG, never_gone)
    machine.free = 15 * GB
    listening = pytorch_server.serve(made, 0)
    threading.Thread(target=listening.serve_forever, daemon=True).start()
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{listening.server_address[1]}", timeout=10) as http:
            answer = http.post("/v1/predict", json={"model": "a", "inputs": BIG})
    finally:
        listening.shutdown()
    assert answer.status_code == 503 and answer.json()["error"]["type"] == "does_not_fit"
    assert "needs 11.0 GB beyond what the build holds" in answer.json()["error"]["message"]


def test_a_build_with_no_request_seen_is_held_to_what_its_load_and_the_plan_say_and_no_more():
    made, machine = server(available=40 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=11 * GB)))
    machine.free = 9 * GB  # 1 GB beyond the reserve; nothing says a request needs more than the build holds
    made.predict("a", BIG, never_gone)
    assert made.builds["a"].peak == 18 * GB


def test_a_request_running_in_another_build_is_counted_at_its_whole_share():
    made, machine = server(budget=100 * GB, available=100 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=11 * GB),
                         b=entry("b", 10 * GB, pinned=True, size=7 * GB)))
    made.predict("a", BIG, never_gone)  # a: 11 GB a request
    inside, release = threading.Event(), threading.Event()
    original = made.builds["a"].pipeline

    def held(**kwargs):
        inside.set()
        release.wait(5)
        return original(**kwargs)

    made.builds["a"].pipeline = HeldPipeline(held)
    beside = threading.Thread(target=made.predict, args=("a", BIG, never_gone))
    beside.start()
    assert inside.wait(5)
    try:
        machine.free = 20 * GB  # b needs 3 GB a request; 12 GB beyond the reserve, 11 of it a's
        with pytest.raises(DoesNotFit, match=r"the machine has 1.0 GB available beyond its reserve \(20.0 GB "
                                             r"available, 8.0 GB reserved, 11.0 GB kept for requests running in "
                                             r"other builds\)"):
            made.predict("b", BIG, never_gone)
    finally:
        release.set()
        beside.join(5)
    made.predict("b", BIG, never_gone)


def test_a_failed_request_is_given_back_again_once_its_exception_is_handled():
    """A failure's traceback keeps the pipeline's frames, and their tensors, alive past the release in
    the request itself: the server releases again once the answer is sent."""
    made, _ = server()
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True, size=7 * GB)))

    def fails(**kwargs):
        raise RuntimeError("out of memory")

    made.builds["a"].pipeline = HeldPipeline(fails)
    listening = pytorch_server.serve(made, 0)
    threading.Thread(target=listening.serve_forever, daemon=True).start()
    released = made.runtime.released
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{listening.server_address[1]}", timeout=10) as http:
            answer = http.post("/v1/predict", json={"model": "a", "inputs": BIG})
            assert answer.status_code == 500
            for _ in range(100):
                if made.runtime.released == released + 2:
                    break
                threading.Event().wait(0.02)
    finally:
        listening.shutdown()
    assert made.runtime.released == released + 2, "once in the request, once after its exception was handled"


# --- a request waits for the machine's figure to settle before it is refused (D222) ---


class Settling:
    """A clock that the server's own sleeps move, and memory that comes back after some of them —
    as macOS counts pages a load just used available only once it has aged them."""

    def __init__(self, machine, *, back_after: int, to: int):
        self.now, self.sleeps, self.machine, self.back_after, self.to = 0.0, 0, machine, back_after, to

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        self.sleeps += 1
        if self.sleeps == self.back_after:
            self.machine.free = self.to


def settling_server(*, back_after, to, settle_s=30.0, deadline_s=600.0):
    box = {}
    made, machine = server(available=40 * GB, reserve=8 * GB, clock=lambda: box["s"].clock(),
                           sleep=lambda t: box["s"].sleep(t), settle_s=settle_s, deadline_s=deadline_s)
    box["s"] = Settling(machine, back_after=back_after, to=to)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=11 * GB)))
    made.predict("a", BIG, never_gone)  # a needs 11 GB beyond what it holds
    return made, machine, box["s"]


def test_a_request_short_of_memory_waits_for_the_figure_to_settle_and_then_runs():
    made, machine, settling = settling_server(back_after=20, to=20 * GB)
    machine.free = 17 * GB  # just after a load: 9 GB beyond the reserve, 11 needed
    calls = len(made.builds["a"].pipeline.calls)
    made.predict("a", BIG, never_gone)
    assert len(made.builds["a"].pipeline.calls) == calls + 1, "run once the figure settled"
    assert settling.sleeps == 20 and settling.now == 20.0, "read again each second until it fitted"


def test_a_request_that_still_does_not_fit_when_the_wait_ends_is_refused_with_the_numbers():
    made, machine, settling = settling_server(back_after=10**6, to=0)
    machine.free = 15 * GB
    with pytest.raises(DoesNotFit, match=r"needs 11.0 GB beyond what the build holds; the machine has 7.0 GB "):
        made.predict("a", BIG, never_gone)
    assert settling.now == pytest.approx(30.0), "refused once the 30 s wait ended, not before"
    assert not made.builds["a"].running and made.builds["a"].loaded, "nothing left marked running, nothing unloaded"


def test_the_wait_ends_when_the_caller_goes_or_the_deadline_comes():
    made, machine, settling = settling_server(back_after=10**6, to=0)
    machine.free = 15 * GB
    asked = {"n": 0}

    def goes_after_three():
        asked["n"] += 1
        return asked["n"] > 3

    with pytest.raises(Cancelled, match="the caller went"):
        made.predict("a", BIG, goes_after_three)
    assert settling.now == pytest.approx(3.0)
    made, machine, settling = settling_server(back_after=10**6, to=0, deadline_s=5.0)
    machine.free = 15 * GB
    start = settling.now
    with pytest.raises(DoesNotFit):
        made.predict("a", BIG, never_gone)
    assert settling.now - start <= 5.0, "never past the request's deadline"


def test_requests_queued_behind_one_refused_after_the_whole_wait_are_refused_at_once():
    made, machine, settling = settling_server(back_after=10**6, to=0)
    machine.free = 15 * GB
    with pytest.raises(DoesNotFit):
        made.predict("a", BIG, never_gone)
    waited = settling.now
    with pytest.raises(DoesNotFit):
        made.predict("a", BIG, never_gone)
    assert settling.now == waited, "checked once, not made to wait another 30 s"
    settling.now += 6.0  # past the short window: a later request waits again
    with pytest.raises(DoesNotFit):
        made.predict("a", BIG, never_gone)
    assert settling.now == pytest.approx(waited + 6.0 + 30.0)


# --- a request counted for the size of picture it asks for (D233) ---

MID = {"prompt": "x", "steps": 2, "width": 768, "height": 768}


def test_a_smaller_picture_than_one_seen_is_counted_at_that_ones_figure_scaled_by_pixels():
    """The 2026-12-01 check: SDXL's 1024x1024 picture took 11.3 GB beyond what it holds, and a
    768x768 one was refused for those 11.3 GB with 9.8 GB to spare. A 768x768 picture is 9/16 of
    the pixels: counted at 9/16 of 11 GB, about 6.2 GB, it runs."""
    made, machine = server(available=40 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=11 * GB, scales=True)))
    made.predict("a", BIG, never_gone)
    machine.free = 18 * GB  # 10 GB beyond the reserve: short of 1024x1024's 11 GB
    with pytest.raises(DoesNotFit, match=r"needs 11.0 GB beyond what the build holds; the machine has 10.0 GB"):
        made.predict("a", BIG, never_gone)
    calls = len(made.builds["a"].pipeline.calls)
    made.predict("a", MID, never_gone)
    assert len(made.builds["a"].pipeline.calls) == calls + 1, "run"
    assert made.builds["a"].by_pixels[768 * 768] == 11 * GB * 9 // 16, "and what it took is now known"
    assert made.builds["a"].peak == 18 * GB, "the build's whole figure is still the largest picture's"


def test_a_size_seen_is_counted_at_what_it_took_not_at_an_estimate():
    """A picture that took more than its pixels' share (here a flat 11 GB at any size) is counted
    at what it took once it has been seen — the estimate is only for a size never asked for."""
    made, machine = server(available=40 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=11 * GB)))
    made.predict("a", BIG, never_gone)
    made.predict("a", MID, never_gone)  # took 11 GB, though its share of 1024x1024's would be 6.2
    machine.free = 18 * GB
    with pytest.raises(DoesNotFit, match=r"needs 11.0 GB beyond what the build holds; the machine has 10.0 GB"):
        made.predict("a", MID, never_gone)


def test_never_less_than_a_smaller_size_was_seen_to_take():
    made, machine = server(available=40 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=11 * GB)))
    made.predict("a", BIG, never_gone)
    made.predict("a", {"prompt": "x", "steps": 1, "width": 512, "height": 512}, never_gone)  # a flat 11 GB again
    machine.free = 18 * GB
    with pytest.raises(DoesNotFit, match=r"needs 11.0 GB beyond what the build holds; the machine has 10.0 GB"):
        made.predict("a", MID, never_gone)  # 768x768's share of 1024x1024 would be 6.2 GB; 512x512 took 11


def test_a_larger_picture_than_any_seen_or_one_naming_no_size_is_counted_at_the_whole_figure():
    made, machine = server(available=40 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=11 * GB, scales=True)))
    made.predict("a", MID, never_gone)  # 768x768 took 6.2 GB
    made.predict("a", BIG, never_gone)  # and 1024x1024 11 GB: the whole figure now
    machine.free = 18 * GB
    with pytest.raises(DoesNotFit, match=r"needs 11.0 GB beyond what the build holds; the machine"):
        made.predict("a", {"prompt": "x", "steps": 1, "width": 1536, "height": 1024}, never_gone)
    with pytest.raises(DoesNotFit, match=r"needs 11.0 GB beyond what the build holds; the machine"):
        made.predict("a", {"prompt": "x", "steps": 1}, never_gone)  # the pipeline's own size: not known here


def test_a_refusal_for_a_smaller_picture_says_the_size_it_was_counted_for():
    made, machine = server(available=40 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=16 * GB, scales=True)))
    made.predict("a", BIG, never_gone)
    machine.free = 16 * GB  # 8 GB beyond the reserve; 768x768 is counted at 9 GB
    with pytest.raises(DoesNotFit, match=r"needs 9.0 GB beyond what the build holds for a 768x768 picture; "
                                         r"the machine has 8.0 GB available"):
        made.predict("a", MID, never_gone)


def test_a_size_measured_beside_another_request_is_not_recorded():
    made, _ = server(budget=100 * GB, available=100 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=11 * GB, scales=True),
                         b=entry("b", 5 * GB, pinned=True, size=5 * GB)))
    inside, release = threading.Event(), threading.Event()
    original = made.builds["b"].pipeline

    def held(**kwargs):
        inside.set()
        release.wait(5)
        return original(**kwargs)

    made.builds["b"].pipeline = HeldPipeline(held)
    beside = threading.Thread(target=made.predict, args=("b", BIG, never_gone))
    beside.start()
    assert inside.wait(5)
    made.predict("a", MID, never_gone)
    release.set()
    beside.join(5)
    assert made.builds["a"].by_pixels == {}, "taken beside another request: not a measurement"


def test_only_a_whole_picture_says_what_its_size_takes_never_one_cancelled_or_failed():
    """From review: a request stopped between steps never reaches the image decoder, its largest
    part; counted at what it took, the next of its size would run short of memory."""
    made, machine = server(available=40 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=11 * GB, scales=True)))
    made.predict("a", BIG, never_gone)
    with pytest.raises(Cancelled):
        made.predict("a", MID, lambda: True)
    build = made.builds["a"]

    def fails(**kwargs):
        raise RuntimeError("out of memory")

    drawing = build.pipeline
    build.pipeline = HeldPipeline(fails)
    with pytest.raises(RuntimeError):
        made.predict("a", {"prompt": "x", "steps": 1, "width": 512, "height": 512}, never_gone)
    build.pipeline = drawing
    assert build.by_pixels == {1024 * 1024: 11 * GB}
    assert build.peak == 18 * GB


def test_a_picture_drawn_without_guidance_is_not_taken_as_what_its_size_takes():
    """From review: guidance of 1 or less halves most pipelines' work at every step."""
    made, _ = server(available=40 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=11 * GB, scales=True)))
    made.predict("a", {**MID, "guidance": 1.0}, never_gone)
    assert made.builds["a"].by_pixels == {}
    made.predict("a", {**MID, "guidance": 7.5}, never_gone)
    assert made.builds["a"].by_pixels == {768 * 768: 11 * GB * 9 // 16}


def test_a_request_naming_only_its_width_is_counted_at_the_whole_figure():
    made, machine = server(available=40 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=11 * GB, scales=True)))
    made.predict("a", BIG, never_gone)
    machine.free = 18 * GB
    with pytest.raises(DoesNotFit, match=r"needs 11.0 GB beyond what the build holds; the machine"):
        made.predict("a", {"prompt": "x", "steps": 1, "width": 512}, never_gone)


def test_what_each_size_took_is_kept_across_an_unload():
    made, machine = server(budget=36 * GB, available=60 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, size=7 * GB, grows=11 * GB, scales=True), b=entry("b", 20 * GB)))
    made.predict("a", BIG, never_gone)
    made.predict("b", {"prompt": "x", "steps": 1}, never_gone)
    assert not made.builds["a"].loaded
    made.predict("a", {"prompt": "x", "steps": 1, "width": 256, "height": 256}, never_gone)  # loaded again
    assert made.builds["a"].loaded and made.builds["a"].working_for(768 * 768) == 11 * GB * 9 // 16


def test_what_each_size_took_is_kept_across_a_restart_for_the_same_build_only(tmp_path):
    """SDXL's server is started again with each agent restart; what 1024x1024 took is still known,
    so a 768x768 picture is counted at its share at once."""
    plan_path = str(tmp_path / "pytorch-plan.json")
    made, _ = server(available=40 * GB, reserve=8 * GB, plan_path=plan_path)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=11 * GB, scales=True)))
    made.predict("a", BIG, never_gone)
    assert json.loads((tmp_path / "pytorch-plan.json.sizes.json").read_text())["builds"]["a"]["by_pixels"] == \
        {str(1024 * 1024): 11 * GB}

    again, machine = server(available=40 * GB, reserve=8 * GB, plan_path=plan_path)
    again.apply_plan(plan(a=entry("a", 18 * GB, pinned=True, size=7 * GB, grows=11 * GB, scales=True)))
    machine.free = 18 * GB  # 10 GB beyond the reserve: 1024x1024's 11 GB would not fit, 768x768's 6.2 GB does
    again.predict("a", MID, never_gone)

    other, machine = server(available=40 * GB, reserve=8 * GB, plan_path=plan_path)
    other.apply_plan(plan(a=entry("a", 18 * GB, pinned=True, size=7 * GB, grows=11 * GB, scales=True,
                                  dtype="bfloat16")))
    assert other.builds["a"].by_pixels == {}, "another build under the same name starts with nothing known"


def test_a_sizes_file_that_cannot_be_read_is_nothing_known(tmp_path):
    plan_path = tmp_path / "pytorch-plan.json"
    (tmp_path / "pytorch-plan.json.sizes.json").write_text("{not json")
    made, _ = server(plan_path=str(plan_path))
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB)))
    assert made.builds["a"].by_pixels == {}


def test_figures_kept_on_other_libraries_are_not_trusted(tmp_path):
    """From review: an upgrade of PyTorch or diffusers may change what a picture takes."""
    plan_path = str(tmp_path / "pytorch-plan.json")
    made, _ = server(available=40 * GB, reserve=8 * GB, plan_path=plan_path)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=11 * GB, scales=True)))
    made.predict("a", BIG, never_gone)
    upgraded, _ = server(available=40 * GB, reserve=8 * GB, plan_path=plan_path)
    upgraded.stack = made.stack.replace("diffusers=", "diffusers=99.")
    upgraded.apply_plan(plan(a=entry("a", 18 * GB, pinned=True, size=7 * GB, grows=11 * GB, scales=True)))
    assert upgraded.builds["a"].by_pixels == {}


@pytest.mark.parametrize("contents", [
    '{"stack": "S", "builds": {"a": {"build": "B", "by_pixels": {"\u00b2": 5}}}}',
    "[" * 100_000 + "]" * 100_000,
    '{"stack": "S", "builds": {"a": {"build": "B", "by_pixels": {"589824": "6 GB"}}}}',
])
def test_a_damaged_sizes_file_costs_the_figures_never_the_plan(tmp_path, contents):
    """From review: a key `int()` cannot read, or nesting too deep to parse, once escaped the read."""
    plan_path = tmp_path / "pytorch-plan.json"
    made, _ = server(plan_path=str(plan_path))
    built = entry("a", 7 * GB, pinned=True, size=7 * GB)
    (tmp_path / "pytorch-plan.json.sizes.json").write_text(
        contents.replace('"S"', json.dumps(made.stack)).replace('"B"', json.dumps(pytorch_server._identity(built))))
    made.apply_plan(plan(a=built))
    assert made.builds["a"].loaded and made.builds["a"].by_pixels == {}


# --- a load counted for the picture it is for (D234) ---


def test_a_cold_load_for_a_smaller_picture_needs_what_it_holds_and_that_picture_takes(tmp_path):
    """The 2026-12-01 check: SDXL's server restarted, and a 768x768 picture was refused at its load for
    SDXL's whole 18.9 GB (what it holds and a 1024x1024 picture) with 18.3 GB to spare. Once a load
    and what each size takes are known, a load for 768x768 needs what it holds and 768x768's share."""
    plan_path = str(tmp_path / "pytorch-plan.json")
    made, _ = server(available=40 * GB, reserve=8 * GB, plan_path=plan_path)
    made.apply_plan(plan(a=entry("a", 7 * GB, size=7 * GB, grows=11 * GB, scales=True)))
    made.predict("a", BIG, never_gone)  # loads (holds 7 GB) and draws 1024x1024 (11 GB more)

    again, machine = server(available=40 * GB, reserve=8 * GB, plan_path=plan_path)
    again.apply_plan(plan(a=entry("a", 18 * GB, size=7 * GB, grows=11 * GB, scales=True)))  # the pool's figure
    assert (again.builds["a"].known_held, again.builds["a"].known_load) == (7 * GB, 7 * GB)
    machine.free = 25 * GB  # 17 GB beyond the reserve: short of the whole 18 GB
    with pytest.raises(DoesNotFit, match=r"needs 18.0 GB; the machine has 17.0 GB available beyond its reserve"):
        again.predict("a", BIG, never_gone)
    assert not again.builds["a"].loaded
    again.predict("a", MID, never_gone)  # 7 GB held and 6.2 GB for 768x768: 13.2 GB of the 17
    assert again.builds["a"].loaded


def test_a_load_with_nothing_known_or_no_size_needs_the_whole_figure(tmp_path):
    made, machine = server(available=25 * GB, reserve=8 * GB, plan_path=str(tmp_path / "pytorch-plan.json"))
    made.apply_plan(plan(a=entry("a", 18 * GB, size=7 * GB, grows=11 * GB, scales=True)))
    with pytest.raises(DoesNotFit, match=r"needs 18.0 GB; the machine has 17.0 GB"):
        made.predict("a", MID, never_gone)  # nothing known of its load yet
    made.builds["a"].known_held, made.builds["a"].known_load = 7 * GB, 7 * GB
    made.builds["a"].by_pixels = {1024 * 1024: 11 * GB}
    with pytest.raises(DoesNotFit, match=r"needs 18.0 GB; the machine has 17.0 GB"):
        made.predict("a", {"prompt": "x", "steps": 1}, never_gone)  # no size: the pipeline's own


def test_a_load_never_needs_less_than_its_own_peak():
    made, machine = server(available=25 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 18 * GB, size=7 * GB)))
    build = made.builds["a"]
    build.known_held, build.known_load, build.by_pixels = 7 * GB, 15 * GB, {1024 * 1024: 11 * GB}
    assert build.load_need(768 * 768) == 15 * GB, "its load and warm-up take more than 7 GB and 768x768's 6.2"
    build.known_load = 7 * GB
    assert build.load_need(768 * 768) == 7 * GB + 11 * GB * 9 // 16
    assert build.load_need(2048 * 2048) == 18 * GB, "larger than any seen: the whole figure"


def test_the_load_figures_kept_are_only_for_the_same_build(tmp_path):
    plan_path = tmp_path / "pytorch-plan.json"
    made, _ = server(plan_path=str(plan_path))
    built = entry("a", 7 * GB, size=7 * GB)  # not pinned: nothing loads, so only the file speaks
    (tmp_path / "pytorch-plan.json.sizes.json").write_text(json.dumps(
        {"stack": made.stack, "builds": {"a": {"build": "another", "held": 7 * GB, "load": 8 * GB,
                                               "by_pixels": {"589824": 6 * GB}}}}))
    made.apply_plan(plan(a=built))
    build = made.builds["a"]
    assert not build.loaded and (build.known_held, build.known_load, build.by_pixels) == (0, 0, {})
    (tmp_path / "pytorch-plan.json.sizes.json").write_text(json.dumps(
        {"stack": made.stack, "builds": {"a": {"build": pytorch_server._identity(built), "held": 9 * GB, "load": 8 * GB}}}))
    assert made._known_sizes(made._read_sizes(), "a", built) == ({}, 0, 0), "held above its load's peak: not trusted"


def test_a_load_on_its_own_keeps_what_it_holds_and_its_peak(tmp_path):
    made, _ = server(plan_path=str(tmp_path / "pytorch-plan.json"))
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB)))
    kept = json.loads((tmp_path / "pytorch-plan.json.sizes.json").read_text())["builds"]["a"]
    assert (kept["held"], kept["load"]) == (7 * GB, 7 * GB)


def after_a_restart(tmp_path, **sizes):
    """A server started again with what a first one measured: SDXL-like, holding 7 GB, 1024x1024 11 GB more."""
    plan_path = str(tmp_path / "pytorch-plan.json")
    first, _ = server(available=40 * GB, reserve=8 * GB, plan_path=plan_path)
    first.apply_plan(plan(a=entry("a", 7 * GB, size=7 * GB, grows=11 * GB, scales=True)))
    first.predict("a", BIG, never_gone)
    again, machine = server(available=25 * GB, reserve=8 * GB, plan_path=plan_path)
    again.apply_plan(plan(a=entry("a", 18 * GB, size=7 * GB, grows=11 * GB, scales=True)))
    return again, machine


def test_after_a_load_for_a_smaller_picture_a_larger_one_is_still_checked_for_what_it_takes(tmp_path):
    again, machine = after_a_restart(tmp_path)
    again.predict("a", MID, never_gone)  # loaded at 7 GB + 6.2 GB of the 17 GB beyond the reserve
    machine.free = 18 * GB
    with pytest.raises(DoesNotFit, match=r"needs 11.0 GB beyond what the build holds; the machine has 10.0 GB"):
        again.predict("a", BIG, never_gone)


def test_a_load_beside_another_request_is_counted_at_what_an_earlier_load_held(tmp_path):
    """From review: a load not measured was taken to hold its whole figure, so its requests needed
    nothing more and ran unchecked — a 1024x1024 one after a load let in for 768x768 included."""
    again, machine = after_a_restart(tmp_path)
    again._active = 1  # a request in another build is running: this load is not measured
    again.predict("a", MID, never_gone)
    again._active = 0
    build = again.builds["a"]
    assert not build.measured and build.held == 7 * GB and build.working == 11 * GB
    machine.free = 18 * GB
    with pytest.raises(DoesNotFit, match=r"needs 11.0 GB beyond what the build holds; the machine has 10.0 GB"):
        again.predict("a", BIG, never_gone)


def test_a_load_refused_for_a_smaller_picture_says_what_that_picture_needs(tmp_path):
    again, machine = after_a_restart(tmp_path)
    machine.free = 20 * GB  # 12 GB beyond the reserve: short of 768x768's 13.2 GB
    with pytest.raises(DoesNotFit, match=r"does_not_fit: needs 13.2 GB for this picture \(18.0 GB for the largest\); "
                                         r"the machine has 12.0 GB available beyond its reserve"):
        again.predict("a", MID, never_gone)
