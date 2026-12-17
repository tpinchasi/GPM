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
import subprocess
import sys
import threading
import time
import types
import weakref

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


def test_each_steps_check_waits_for_the_work_queued_on_the_device_first():
    """Seen live on a Mac (D311): PyTorch's Metal backend queued a picture's sixteen steps in a fifth
    of a second, each checked then while its caller was still there, and the GPU drew on for a minute
    and a half after the caller went. Each check now waits for the device first, so a caller gone
    while the device works through a step is seen at that step's end."""
    made, _ = server()
    runtime = made.runtime
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True)))
    said = []

    def finish_queued():
        said.append("waited")

    runtime.finish_queued = finish_queued

    def gone():
        said.append("checked")
        return len([w for w in said if w == "checked"]) > 1  # the caller goes during the second step

    with pytest.raises(Cancelled, match="the caller went"):
        made.predict("a", {"prompt": "x", "steps": 50}, gone)
    assert said == ["waited", "checked", "waited", "checked"], "each check after the device caught up"
    # A check that follows no work on the device — a clip's frame encoded from memory, a voice's
    # stage — does not wait: the wait is the whole device's, other builds' steps included.
    said.clear()
    made._stepper(made.clock() + 60, never_gone)()
    assert said == []


def test_the_device_waited_for_is_the_gpu_on_a_mac_and_nothing_on_a_card(caplog):
    from gpm_agent.pytorch_server import CudaRuntime, MpsRuntime

    class Device:
        synchronized = 0

        def synchronize(self, *args):
            self.synchronized += 1

    torch = types.SimpleNamespace(mps=Device(), cuda=Device())
    MpsRuntime(torch).finish_queued()
    assert torch.mps.synchronized == 1
    CudaRuntime.finish_queued(object.__new__(CudaRuntime))
    assert torch.cuda.synchronized == 0, "a card's bounded queue keeps the host near it: nothing waited for"
    # A failure to wait is said once, never raised: the check goes on where the host is.
    torch.mps.synchronize = lambda: (_ for _ in ()).throw(RuntimeError("no Metal"))
    mac = MpsRuntime(torch)
    with caplog.at_level("WARNING"):
        mac.finish_queued()
        mac.finish_queued()
    assert [r.getMessage() for r in caplog.records].count(
        "the GPU's queued work could not be waited for, so a request is checked where the host is, not the GPU: no Metal") == 1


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

    class ModelMixin:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            raise AssertionError("a diffusers model is the pipeline's to load, or the 8-bit loader's (D292)")

    class UNet2DConditionModel(ModelMixin):
        pass

    transformers = types.ModuleType("transformers")
    transformers.PreTrainedModel = PreTrainedModel
    transformers.CLIPTextModel = CLIPTextModel
    transformers.CLIPTextModelWithProjection = CLIPTextModelWithProjection
    transformers.CLIPTokenizer = CLIPTokenizer
    diffusers = types.ModuleType("diffusers")
    diffusers.StableDiffusionXLPipeline = StableDiffusionXLPipeline
    diffusers.DiffusionPipeline = DiffusionPipeline
    diffusers.ModelMixin = ModelMixin
    diffusers.UNet2DConditionModel = UNet2DConditionModel
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)


@pytest.mark.parametrize("task,said,can,tiles", [
    ("text-to-video", None, True, True),      # unset: in tiles where its decoder can (DTILES-DEFAULT)
    ("text-to-video", None, False, False),    # and whole, never refused, where it cannot
    ("text-to-video", True, True, True),
    ("text-to-video", False, True, False),    # the opt-out: whole
    ("text-to-image", None, True, False),     # a picture's decoder is left as it is
])
def test_a_build_loaded_whole_decodes_a_clip_in_tiles_by_default_where_its_decoder_can(
        tmp_path, monkeypatch, task, said, can, tiles):
    calls, told = [], []
    stand_in_libraries(monkeypatch, calls)
    (tmp_path / "model_index.json").write_text(json.dumps(INDEX))
    pipeline_class = sys.modules["diffusers"].StableDiffusionXLPipeline
    made_from = pipeline_class.from_pretrained

    def with_its_decoder(path, **kwargs):
        made = made_from(path, **kwargs)
        made.vae = types.SimpleNamespace(enable_tiling=lambda: told.append("tiles")) if can else object()
        return made

    monkeypatch.setattr(pipeline_class, "from_pretrained", with_its_decoder)
    said_of = {"decode_in_tiles": said} if said is not None else {}
    loaded = pytorch_server.load_pipeline({**entry("a", GB), "path": str(tmp_path), "task": task, **said_of},
                                          Runtime())
    assert loaded.decodes_in_tiles is tiles and told == (["tiles"] if tiles else [])
    if said is True:
        monkeypatch.setattr(pipeline_class, "from_pretrained", made_from)  # a decoder that cannot
        with pytest.raises(ModelFault, match="cannot"):
            pytorch_server.load_pipeline({**entry("a", GB), "path": str(tmp_path), "task": task, **said_of},
                                         Runtime())


@pytest.mark.parametrize("said,tiles", [(None, True), (True, True), (False, False)])
def test_a_clips_build_in_turns_tiles_its_image_halfs_decoder_and_its_text_half_holds_none(
        tmp_path, monkeypatch, said, tiles):
    """DTILES-DEFAULT: in turns, the image half holds the decoder and tiles it as a build loaded whole
    does — `false` decoding whole though its decoder could tile; the text half loads no decoder."""
    stand_in_libraries(monkeypatch, [])

    class Decoder:
        def __init__(self):
            self.tiled = False

        def enable_tiling(self):
            self.tiled = True

    class WanImageToVideoPipeline:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            made = cls()
            made.to = lambda device: None
            made.vae = None if "vae" in kwargs else Decoder()  # left out: given as None
            return made

        def __call__(self, num_inference_steps=50, **kwargs):
            raise AssertionError("not drawn here")

    monkeypatch.setattr(sys.modules["diffusers"], "WanImageToVideoPipeline", WanImageToVideoPipeline, raising=False)
    (tmp_path / "model_index.json").write_text(json.dumps({
        "_class_name": "WanImageToVideoPipeline", "scheduler": ["diffusers", "UniPCMultistepScheduler"],
        "text_encoder": ["transformers", "UMT5EncoderModel"], "tokenizer": ["transformers", "T5TokenizerFast"],
        "image_processor": ["transformers", "CLIPImageProcessor"],
        "transformer": ["diffusers", "WanTransformer3DModel"], "vae": ["diffusers", "AutoencoderKLWan"]}))
    classes = {"pipelines": ["WanImageToVideoPipeline"],
               "transformers": ["UMT5EncoderModel", "T5TokenizerFast", "CLIPImageProcessor"],
               "diffusers": ["WanTransformer3DModel", "AutoencoderKLWan", "UniPCMultistepScheduler"]}
    clip = {**entry("w", GB), "path": str(tmp_path), "task": "text-to-video", "dtype": "bfloat16",
            "pipeline": "WanImageToVideoPipeline", "classes": classes, "turns": ["text_encoder"],
            **({"decode_in_tiles": said} if said is not None else {})}
    made = pytorch_server.ClipInTurns(clip, Runtime())
    assert "vae" not in made.text and "vae" in made.drawing
    assert made.image.vae.tiled is tiles and made.decodes_in_tiles is tiles
    text = made.load(clip, Runtime(), leave_out=made.drawing)  # the text half, as a turn loads it
    assert text.vae is None and not hasattr(text, "decodes_in_tiles"), "no decoder in the text half to tile"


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


def test_a_plan_naming_only_the_builds_own_classes_loads_those_and_no_other(tmp_path, monkeypatch):
    """D236: the agent hands the server the build's pipeline and the pairs its model_index.json
    names, not every class the libraries ship; the server loads by them and by nothing else."""
    stand_in_libraries(monkeypatch, [])
    (tmp_path / "model_index.json").write_text(json.dumps(INDEX))
    own = {"pipelines": [INDEX["_class_name"]]}
    for key, value in INDEX.items():
        if not key.startswith("_") and isinstance(value, list) and value[0]:
            own.setdefault(value[0], []).append(value[1])
    assert len(own["transformers"]) < len(CLASSES["transformers"])
    pytorch_server.load_pipeline({**entry("a", GB), "path": str(tmp_path), "classes": own}, Runtime())
    narrowed = {**own, "transformers": [c for c in own["transformers"] if c != "CLIPTextModelWithProjection"]}
    with pytest.raises(ModelFault, match="CLIPTextModelWithProjection is not one this task loads"):
        pytorch_server.load_pipeline({**entry("a", GB), "path": str(tmp_path), "classes": narrowed}, Runtime())


def test_the_loader_refuses_a_model_index_naming_another_pipeline_or_an_unlisted_encoder(tmp_path, monkeypatch):
    stand_in_libraries(monkeypatch, [])
    (tmp_path / "model_index.json").write_text(json.dumps({**INDEX, "_class_name": "DiffusionPipeline"}))
    with pytest.raises(ModelFault, match="another pipeline"):
        pytorch_server.load_pipeline({**entry("a", GB), "path": str(tmp_path)}, Runtime())
    (tmp_path / "model_index.json").write_text(json.dumps({**INDEX, "text_encoder": ["transformers", "AutoModel"]}))
    with pytest.raises(ModelFault, match="AutoModel is not one this task loads"):
        pytorch_server.load_pipeline({**entry("a", GB), "path": str(tmp_path)}, Runtime())


# --- a scheduler that draws its noise from torchsde (D356) ---


def test_a_build_whose_scheduler_this_python_holds_only_as_a_stand_in_is_refused_by_name_before_it_loads(
        tmp_path, monkeypatch):
    """diffusers exports its SDE schedulers only beside torchsde, and a stand-in otherwise: an engine
    without torchsde refuses the build at its load, by name, before any weights."""
    calls = []
    stand_in_libraries(monkeypatch, calls)

    class DummyObject(type):
        pass

    class CosineDPMSolverMultistepScheduler(metaclass=DummyObject):
        _backends = ["torch", "torchsde"]

    sys.modules["diffusers"].CosineDPMSolverMultistepScheduler = CosineDPMSolverMultistepScheduler
    real = pytorch_server.missing_backends
    monkeypatch.setattr(pytorch_server, "missing_backends", lambda diffusers, index, **options: real(
        diffusers, index, find=lambda name: None if name == "torchsde" else object(), **options))
    index = {**INDEX, "scheduler": ["diffusers", "CosineDPMSolverMultistepScheduler"]}
    (tmp_path / "model_index.json").write_text(json.dumps(index))
    with pytest.raises(ModelFault, match="CosineDPMSolverMultistepScheduler needs torchsde, not importable here or too old"):
        pytorch_server.load_pipeline({**entry("a", GB), "path": str(tmp_path)}, Runtime())
    assert calls == [], "refused before anything loads"
    diffusers = sys.modules["diffusers"]
    assert real(diffusers, INDEX) == [], "a real class is no stand-in"
    assert real(diffusers, index, find=lambda name: object()) == [
        "CosineDPMSolverMultistepScheduler needs torch, torchsde, not importable here or too old"], \
        "both found yet a stand-in (too old): every package it needs is said"
    assert real(diffusers, index, find=lambda name: None, leave_out=("scheduler",)) == [], "a component never loaded"


@pytest.mark.parametrize(("ta", "tb", "tol", "empty"), [
    (0.0, 0.30000001192092896, 1e-6, True),  # the last step: from 0 to 0.3 held in 32 bits, a hair above the start
    (0.0, 0.30000000000000004, 1e-6, True),  # in 64 bits, the same
    (0.0, 0.29999998211860657, 1e-6, True),  # a hair below: torchsde answers zero there itself
    (0.0, 0.3, 1e-6, True),
    (0.3, 3.5569, 1e-6, False),
    (42.17, 500.00006103515625, 1e-6, False),  # past the end, held to it
    (500.0, 600.0, 1e-6, True),                # wholly past the end
    (1.0000001, 1.0000004, 1e-6, True),        # within the tolerance once rounded
    (1.0000001, 1.0000004, 0.0, False),        # no tolerance: nothing is rounded
    (3.0, 1.0, 1e-6, False),                   # the wrong order is left to torchsde
    (float("nan"), 1.0, 1e-6, False),
])
def test_an_increment_over_no_time_once_held_and_rounded_is_empty(ta, tb, tol, empty):
    assert pytorch_server.empty_brownian_query(0.3, 500.0, tol, ta, tb) is empty


def test_without_torchsde_the_mend_does_nothing_and_does_not_fail():
    if __import__("importlib").util.find_spec("torchsde") is not None:
        pytest.skip("torchsde is installed here")
    pytorch_server.mend_brownian_interval()


def test_an_sde_scheduler_whose_least_sigma_rounds_above_its_trees_start_runs_every_step_once_mended(monkeypatch):
    """Where torch, diffusers and torchsde are installed (an engine's environment, not the plain
    suite). Stable Audio Open 1.0's own scheduler configuration: unmended, the last step asks
    torchsde for 0 to its least sigma, which 32 bits hold a hair above 0.3, and torchsde recurses
    without end; mended, all 4, 10 and 100 steps run, and a configuration that never failed gives the
    same samples."""
    torch = pytest.importorskip("torch")
    torchsde = pytest.importorskip("torchsde")
    schedulers = pytest.importorskip("diffusers.schedulers")
    interval = torchsde.BrownianInterval
    original = getattr(interval.__call__, "__wrapped_original__", interval.__call__)
    monkeypatch.setattr(interval, "__call__", original)  # unmended here; as it was when the test ends
    config = {"euler_at_final": False, "final_sigmas_type": "zero", "lower_order_final": True,
              "num_train_timesteps": 1000, "prediction_type": "v_prediction", "rho": 7.0, "sigma_data": 1.0,
              "sigma_max": 500, "sigma_min": 0.3, "sigma_schedule": "exponential", "solver_order": 2,
              "solver_type": "midpoint"}

    def run(steps, **change):
        scheduler = schedulers.CosineDPMSolverMultistepScheduler(**{**config, **change})
        scheduler.set_timesteps(steps)
        generator = torch.Generator().manual_seed(3)
        x = torch.randn(1, 8, 16, generator=generator) * scheduler.init_noise_sigma
        for t in scheduler.timesteps:
            x = scheduler.step(scheduler.scale_model_input(x, t) * 0.01, t, x, generator=generator).prev_sample
        return x

    probe = schedulers.CosineDPMSolverMultistepScheduler(**config)
    probe.set_timesteps(10)
    least = probe.sigmas[-2].item()
    if least > 0.3:
        with pytest.raises(RecursionError):
            run(10)
    unmended = run(10, sigma_min=0.25)
    pytorch_server.mend_brownian_interval()
    assert getattr(interval.__call__, "_gpm_mended", False)
    assert torch.equal(run(10, sigma_min=0.25), unmended), "the noise is the same wherever it did not fail"
    for steps in (4, 10, 100):
        made = run(steps)
        assert bool(torch.isfinite(made).all()) and torch.equal(made, run(steps))
    if least <= 0.3:
        pytest.skip(f"here the least sigma is {least!r}, not above 0.3: torchsde never failed on this platform")


def test_the_real_stand_in_of_an_sde_scheduler_is_said_by_name():
    """Where diffusers is installed: its own stand-in class for the Cosine scheduler is found."""
    pytest.importorskip("torch")
    stand_ins = pytest.importorskip("diffusers.utils.dummy_torch_and_torchsde_objects")
    library = types.SimpleNamespace(CosineDPMSolverMultistepScheduler=stand_ins.CosineDPMSolverMultistepScheduler)
    assert pytorch_server.missing_backends(library, {"scheduler": ["diffusers", "CosineDPMSolverMultistepScheduler"]},
                                           find=lambda name: None if name == "torchsde" else object()) == [
        "CosineDPMSolverMultistepScheduler needs torchsde, not importable here or too old"]


# --- a build of GPM's own 8-bit linear layers (D292) ---
#
# `Int8Linear` and `load_int8_model` need PyTorch, which the suite never imports: what is read here
# is which components the loader hands them, and the server's own reading of the format.


def weights_file(tensors: dict) -> bytes:
    """A safetensors file of these (dtype, shape) tensors, its data zeros."""
    sizes = {"I8": 1, "F32": 4, "BF16": 2, "F16": 2}
    header, offset = {}, 0
    for name, (dtype, shape) in tensors.items():
        length = sizes[dtype]
        for n in shape:
            length *= n
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + length]}
        offset += length
    raw = json.dumps(header).encode()
    return len(raw).to_bytes(8, "little") + raw + b"\0" * offset


EIGHT_BIT = {"down.0.proj.weight": ("I8", [32, 64]), "down.0.proj.weight_scale": ("F32", [32]),
             "down.0.proj.bias": ("F16", [32]), "conv_in.weight": ("F16", [8, 4, 3, 3])}


def quantized_build(tmp_path, monkeypatch, *, quantized="int8"):
    """An SDXL-shaped build whose unet holds an 8-bit layer, the libraries stood in for and
    `load_int8_model` recording what it was handed."""
    calls, int8 = [], []
    stand_in_libraries(monkeypatch, calls)
    (tmp_path / "model_index.json").write_text(json.dumps(INDEX))
    for folder, tensors in (("unet", EIGHT_BIT), ("vae", {"decoder.weight": ("F16", [8, 8])}),
                            ("text_encoder", {"embed.weight": ("F16", [8, 8])})):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "diffusion_pytorch_model.safetensors").write_bytes(weights_file(tensors))
        (tmp_path / folder / "config.json").write_text("{}")

    def load_int8_model(model_class, folder, dtype, runtime):
        int8.append((model_class.__name__, folder, dtype))
        return f"8-bit {model_class.__name__}"

    monkeypatch.setattr(pytorch_server, "load_int8_model", load_int8_model)
    built = {**entry("a", GB), "path": str(tmp_path), **({"quantized": quantized} if quantized else {})}
    return built, calls, int8


def test_a_quantized_builds_diffusers_model_holding_8bit_weights_is_loaded_by_the_servers_own_code(
        tmp_path, monkeypatch):
    built, calls, int8 = quantized_build(tmp_path, monkeypatch)
    pytorch_server.load_pipeline(built, Runtime())
    assert int8 == [("UNet2DConditionModel", str(tmp_path / "unet"), "float16")], \
        "only the model whose files hold 8-bit weights, in the build's precision"
    _, _, kwargs = next(c for c in calls if c[0] == "StableDiffusionXLPipeline")
    assert kwargs["unet"] == "8-bit UNet2DConditionModel" and "vae" not in kwargs, \
        "handed to the pipeline as its component; the rest it loads itself as before"
    assert kwargs["trust_remote_code"] is False and kwargs["use_safetensors"] is True


def test_the_8bit_loader_is_not_used_for_a_build_that_does_not_say_it_or_for_a_component_left_out(
        tmp_path, monkeypatch):
    built, calls, int8 = quantized_build(tmp_path, monkeypatch, quantized=None)
    pytorch_server.load_pipeline(built, Runtime())
    assert int8 == [] and "unet" not in calls[-1][2], "a build that does not say int8 loads as it always did"
    (tmp_path / "turns").mkdir()
    built, calls, int8 = quantized_build(tmp_path / "turns", monkeypatch)
    pytorch_server.load_pipeline(built, Runtime(), leave_out=("unet",))
    assert int8 == [] and calls[-1][2]["unet"] is None, "a turn without the model loads none of it"


def test_a_quantized_build_whose_transformers_component_or_unlisted_model_holds_8bit_weights_is_refused(
        tmp_path, monkeypatch):
    built, _, int8 = quantized_build(tmp_path, monkeypatch)
    (tmp_path / "text_encoder" / "diffusion_pytorch_model.safetensors").write_bytes(weights_file(EIGHT_BIT))
    with pytest.raises(ModelFault, match="the component text_encoder holds 8-bit weights; only a diffusers model"):
        pytorch_server.load_pipeline(built, Runtime())
    (tmp_path / "text_encoder" / "diffusion_pytorch_model.safetensors").write_bytes(
        weights_file({"embed.weight": ("F16", [8, 8])}))
    unlisted = {**built, "classes": {**CLASSES, "diffusers": [c for c in CLASSES["diffusers"]
                                                              if c != "UNet2DConditionModel"]}}
    with pytest.raises(ModelFault, match="UNet2DConditionModel is not a model this server loads 8-bit"):
        pytorch_server.load_pipeline(unlisted, Runtime())
    assert int8 == []


def test_8bit_weights_outside_the_files_a_diffusers_model_loads_from_are_not_taken_for_its_own(
        tmp_path, monkeypatch):
    """Found only where its loader reads (D292): a stray file of 8-bit weights beside an index of
    full-precision shards does not send the model to the 8-bit loader, which would find none of them."""
    built, calls, int8 = quantized_build(tmp_path, monkeypatch)
    unet = tmp_path / "unet"
    (unet / "diffusion_pytorch_model-00001-of-00001.safetensors").write_bytes(
        weights_file({"down.0.proj.weight": ("F16", [32, 64])}))
    (unet / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"down.0.proj.weight": "diffusion_pytorch_model-00001-of-00001.safetensors"}}))
    pytorch_server.load_pipeline(built, Runtime())
    assert int8 == [], "the 8-bit file is not one the model loads from"


def test_the_server_reads_the_8bit_format_from_headers_alone(tmp_path):
    (tmp_path / "a.safetensors").write_bytes(weights_file(
        {**EIGHT_BIT, "codes.weight": ("BF16", [4, 4]), "table": ("I8", [16])}))
    (tmp_path / "config.json").write_text("{}")
    assert pytorch_server.int8_layout_of(str(tmp_path)) == {"down.0.proj.weight": (32, 64)}, \
        "an I8 tensor not named as a weight is not one of the format's"
    (tmp_path / "b.safetensors").write_bytes(weights_file({"up.weight": ("I8", [16, 8])}))
    with pytest.raises(ModelFault, match="the 8-bit weight up.weight is not in the engine's format"):
        pytorch_server.int8_layout_of(str(tmp_path))
    (tmp_path / "b.safetensors").write_bytes(weights_file({"up.weight": ("I8", [16, 8]),
                                                           "up.weight_scale": ("F32", [8])}))
    with pytest.raises(ModelFault, match="not in the engine's format"):
        pytorch_server.int8_layout_of(str(tmp_path))
    (tmp_path / "b.safetensors").write_bytes(b"\xff" * 16)
    with pytest.raises(ModelFault, match="the header of b.safetensors could not be read"):
        pytorch_server.int8_layout_of(str(tmp_path))


def test_a_plan_entry_says_int8_only_for_a_pipeline_of_model_index_json():
    from fakes.speech import speech_entry

    assert pytorch_server._checked_entry("a", entry("a", GB, quantized="int8"))["quantized"] == "int8"
    for bad in ("int4", True, 8):
        with pytest.raises(ModelFault, match="not a build this server loads 8-bit"):
            pytorch_server._checked_entry("a", entry("a", GB, quantized=bad))
    for other in (speech_entry(quantized="int8"),):
        with pytest.raises(ModelFault, match="not a build this server loads 8-bit"):
            pytorch_server._checked_entry("s", other)
    modular = {**entry("m", GB), "pipeline": "DrawModularPipeline", "quantized": "int8",
               "modular": {"blocks": "DrawBlocks", "drop": [], "components": {}}}
    with pytest.raises(ModelFault, match="not a build this server loads 8-bit"):
        pytorch_server._checked_entry("m", modular)


def test_the_quantized_form_is_part_of_what_a_builds_figures_are_kept_by_and_nothing_else_changes():
    built = entry("a", GB)
    before = {k: built[k] for k in ("path", "task", "dtype", "variant", "pipeline", "classes") if k in built}
    assert pytorch_server._identity(built) == hashlib.sha256(
        json.dumps(before, sort_keys=True, default=str).encode()).hexdigest(), \
        "a build that does not say it keeps the figures a server before D292 measured"
    assert pytorch_server._identity({**built, "quantized": "int8"}) != pytorch_server._identity(built)


def test_the_environment_is_offline_with_remote_code_off_before_either_library_is_imported():
    environ = {"TRUST_REMOTE_CODE": "1", "HF_TOKEN": "hf_not_a_real_token", "PATH": "/usr/bin"}
    pytorch_server.harden_environment(environ)
    assert "TRUST_REMOTE_CODE" not in environ and "HF_TOKEN" not in environ
    assert environ["HF_HUB_OFFLINE"] == "1" and environ["DIFFUSERS_DISABLE_REMOTE_CODE"] == "1"
    source = pathlib.Path(pytorch_server.__file__).read_text()
    main = inspect.getsource(pytorch_server.main)
    assert main.index("harden_environment()") < main.index("TorchRuntime()")
    assert "\nimport torch" not in source and "\nimport diffusers" not in source, "imported only once hardened"


def test_nothing_a_build_loads_is_compiled():
    # AudioSeal compiles its SEANet lazily; on Metal the recompile for a second length failed
    # VoxCPM2's load (2026-12-05). PyTorch's own switches, and AudioSeal's, are set with the rest.
    environ = {"TORCH_COMPILE_DISABLE": "0", "PATH": "/usr/bin"}
    pytorch_server.harden_environment(environ)
    assert environ["TORCH_COMPILE_DISABLE"] == "1" and environ["TORCHDYNAMO_DISABLE"] == "1"
    assert environ["NO_TORCH_COMPILE"] == "1", "AudioSeal's own, read as its modules are defined"


def test_the_server_imports_nothing_of_the_agent():
    source = pathlib.Path(pytorch_server.__file__).read_text()
    assert "gpm_agent" not in source and "from ." not in source


VM_STAT = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:  100000.\n"
           "Pages active:  900000.\nPages inactive:  200000.\nPages speculative:  5.\nPages purgeable:  30000.\n")


def mac_facts(level):
    said = {("sysctl", "-n", "hw.memsize"): "51539607552\n", ("sysctl", "-n", "kern.memorystatus_level"): level,
            ("vm_stat",): VM_STAT}
    return memory(Probes(system=lambda: "Darwin", run=lambda argv: said.get(tuple(argv))))


def test_available_memory_is_read_as_the_agents_facts_read_it():
    # What macOS counts free, its file cache and what it would compress included (D251) ...
    assert pytorch_server.parse_memory_level("87\n", 51539607552) == mac_facts("87\n")["available_bytes"] \
        == 51539607552 * 87 // 100
    # ... and vm_stat's free, inactive and purgeable pages only where that cannot be read.
    for unreadable in (None, "", "eighty", "101", "-1"):
        assert pytorch_server.parse_memory_level(unreadable, 51539607552) is None
        assert mac_facts(unreadable)["available_bytes"] == pytorch_server.parse_vm_stat(VM_STAT) == 330000 * 16384
    assert pytorch_server.parse_memory_level("87", None) is None
    assert pytorch_server.parse_meminfo("MemTotal: 100 kB\nMemAvailable: 40 kB\n") == 40 * 1024


def test_a_mac_counts_what_it_can_free_and_falls_back_to_its_pages(monkeypatch, tmp_path):
    ran = []

    def run(argv, **_):
        ran.append(argv)
        out = {"sysctl": said["level"], "vm_stat": VM_STAT}[argv[0]]
        if isinstance(out, BaseException):
            raise out
        return subprocess.CompletedProcess(argv, 0 if out is not None else 1, out or "", "")

    monkeypatch.setattr(pytorch_server.sys, "platform", "darwin")
    monkeypatch.setattr(pytorch_server.subprocess, "run", run)
    monkeypatch.setattr(pytorch_server, "total_memory", lambda: 48 * GB)
    said = {"level": "78\n"}
    assert pytorch_server.available_memory() == 48 * GB * 78 // 100
    assert ran == [["sysctl", "-n", "kern.memorystatus_level"]]
    # The kernel takes what this server's builds hold for free; it is counted less that (D251) ...
    assert pytorch_server.available_memory(lambda: 20 * GB) == 48 * GB * 78 // 100 - 20 * GB
    assert pytorch_server.available_memory(lambda: 48 * GB) == 0
    assert pytorch_server.read_available(lambda: 20 * GB) == (48 * GB * 78 // 100 - 20 * GB, True), \
        "said to be the level less what the builds hold: an unload's room is read, not assumed (D305)"
    # ... and the server reads it so unless it was given a reading of its own.
    made = Server(str(tmp_path / "plan.json"), runtime=Runtime(40 * GB), loader=None)
    made.held = lambda: 15 * GB
    assert made.available() == 48 * GB * 78 // 100 - 15 * GB
    # Where the level cannot be read — no answer, no `sysctl`, or too slow — vm_stat's pages are,
    # as they always counted the server's own pages.
    for said["level"] in (None, FileNotFoundError("sysctl"), subprocess.TimeoutExpired("sysctl", 5)):
        ran.clear()
        assert pytorch_server.available_memory(lambda: 20 * GB) == 330000 * 16384
        assert ran == [["sysctl", "-n", "kern.memorystatus_level"], ["vm_stat"]]
        assert pytorch_server.read_available(lambda: 20 * GB) == (330000 * 16384, False)



def test_a_build_loading_and_a_build_loaded_are_not_counted_free(monkeypatch, tmp_path):
    """The kernel takes this server's own memory for free (D251): while a build loads it is counted
    at what it was let in at, once loaded at what it holds — so another build's request is never
    let in on the strength of weights already in memory."""
    monkeypatch.setattr(pytorch_server.sys, "platform", "darwin")
    monkeypatch.setattr(pytorch_server.subprocess, "run",
                        lambda argv, **_: subprocess.CompletedProcess(argv, 0, "80\n", ""))
    monkeypatch.setattr(pytorch_server, "total_memory", lambda: 50 * GB)
    runtime = Runtime(36 * GB)
    machine = Machine(runtime, 40 * GB)
    made = Server(str(tmp_path / "plan.json"), runtime=runtime, loader=None)
    seen = []

    def loader(entry, runtime):
        seen.append(made.available())
        return machine.loader(entry, runtime)

    made.loader = loader
    made.apply_plan(plan(a=entry("a", 12 * GB, pinned=True, size=9 * GB)))
    assert seen == [40 * GB - 12 * GB], "while it loads: at the figure it was let in at"
    assert made.builds["a"].held == 9 * GB
    assert made.available() == 40 * GB - 9 * GB, "loaded: at what it holds"
    assert made._loading_need == 0


# --- an unload's room on a Mac is read, not assumed (D305) ---

#: The checked Mac's memory (48 GiB), and its figures on 2026-12-07: an idle build of 12.7 GB, a
#: picture build holding 21.1 GB, whose 1024x1024 load needs 29.4 GB and whose whole figure is
#: 31.14 GB; Metal's budget and the reserve.
MAC_TOTAL = 51539607552
IDLE_HOLDS, PICTURE_HOLDS = 12_700_000_000, 21_100_000_000
PICTURE_WHOLE, PICTURE_1024 = 31_140_000_000, 29_400_000_000
MAC_BUDGET = 38_600_000_000


class Kernel:
    """`kern.memorystatus_level` as macOS answers it (D251): the share of memory the kernel counts
    free. What of each build it counts as used — once it has compressed it — comes back to the level
    when the build is unloaded; what it still counts free comes back as nothing (D305). `lag` reads
    pass after an unload before the level shows it."""

    def __init__(self, level, lag=0):
        self.level, self.lag, self.reads = level, lag, 0
        #: Points of the level each build is counted used at.
        self.used: dict[str, int] = {}
        self.rise, self.rises_at = 0, 0

    def run(self, argv, **_):
        assert argv == ["sysctl", "-n", "kern.memorystatus_level"], argv
        if self.rise and self.reads >= self.rises_at:
            self.level, self.rise = self.level + self.rise, 0
        self.reads += 1
        return subprocess.CompletedProcess(argv, 0, f"{self.level}\n", "")

    def unloaded(self, tag):
        self.rise += self.used.pop(tag, 0)
        self.rises_at = self.reads + self.lag

    def compressed(self, tag, points):
        """macOS compressed the build through later peaks: the level counts it used."""
        self.level -= points
        self.used[tag] = points


def on_a_mac(monkeypatch, kernel, *, settle_s=0.0, clock=None, sleep=None, budget=MAC_BUDGET):
    """A server reading the kernel's level as it does on macOS, its builds' memory taken off it."""
    monkeypatch.setattr(pytorch_server.sys, "platform", "darwin")
    monkeypatch.setattr(pytorch_server.subprocess, "run", kernel.run)
    monkeypatch.setattr(pytorch_server, "total_memory", lambda: MAC_TOTAL)
    runtime = Runtime(budget)
    machine = Machine(runtime)
    made = Server(None, runtime=runtime, loader=machine.loader, total=lambda: MAC_TOTAL, settle_s=settle_s,
                  **({"clock": clock} if clock else {}), **({"sleep": sleep} if sleep else {}))
    original = made._unload

    def unload(build):
        if build.pipeline is not None:
            runtime.allocated_now -= build.pipeline.size
            kernel.unloaded(build.tag)
        original(build)

    made._unload = unload
    return made


def idle_and_picture(made, *, pinned=False, idle=IDLE_HOLDS):
    """The idle build loaded by a request (or pinned), and the picture build planned, its 1024x1024
    load measured before (D234)."""
    made.apply_plan(plan(reserve=2 * GB, idle=entry("idle", idle, pinned=pinned),
                         picture=entry("picture", PICTURE_WHOLE, size=PICTURE_HOLDS)))
    if not pinned:
        made.predict("idle", {"prompt": "x", "steps": 1}, never_gone)
    picture = made.builds["picture"]
    picture.known_held = picture.known_load = PICTURE_HOLDS
    picture.by_pixels = {1024 * 1024: PICTURE_1024 - PICTURE_HOLDS}
    assert picture.load_need(1024 * 1024) == PICTURE_1024
    return made.builds["idle"], picture


def test_an_idle_build_the_kernel_counts_used_is_unloaded_for_a_load_that_then_fits(monkeypatch):
    """The 2026-12-07 check: an idle build of 12.7 GB, compressed by macOS through earlier peaks,
    and a picture build asked for. The level, 58, counted it used, and the server took it off again:
    every request was refused and the idle build never unloaded. Unloaded, the level rose to 81."""
    kernel = Kernel(81)
    made = on_a_mac(monkeypatch, kernel)
    idle, picture = idle_and_picture(made)
    kernel.compressed("idle", 23)
    made.predict("picture", BIG, never_gone)
    assert picture.loaded and not idle.loaded, "the idle build made room, and the picture loaded"
    assert picture.pipeline.calls[-1]["width"] == 1024 and kernel.level == 81


def test_after_an_unload_the_figure_is_read_again_until_it_shows_the_room(monkeypatch):
    settling = Settling(types.SimpleNamespace(free=0), back_after=0, to=0)
    kernel = Kernel(81, lag=3)
    made = on_a_mac(monkeypatch, kernel, settle_s=30.0, clock=settling.clock, sleep=settling.sleep)
    idle, picture = idle_and_picture(made)
    kernel.compressed("idle", 23)
    made.predict("picture", BIG, never_gone)
    assert picture.loaded and not idle.loaded
    assert settling.sleeps == 3, "read again each second until the level showed what the unload gave back"
    # Not waited for, the level not yet risen: the load is refused, its idle build gone for the next.
    kernel = Kernel(81, lag=1)
    made = on_a_mac(monkeypatch, kernel)
    idle, picture = idle_and_picture(made)
    kernel.compressed("idle", 23)
    with pytest.raises(DoesNotFit, match="1 idle build unloaded for it first"):
        made.predict("picture", BIG, never_gone)
    made.predict("picture", BIG, never_gone)
    assert picture.loaded


def test_the_wait_for_an_unloads_room_ends_when_the_caller_goes(monkeypatch):
    settling = Settling(types.SimpleNamespace(free=0), back_after=0, to=0)
    kernel = Kernel(81, lag=10**6)
    made = on_a_mac(monkeypatch, kernel, settle_s=30.0, clock=settling.clock, sleep=settling.sleep)
    _, picture = idle_and_picture(made)
    kernel.compressed("idle", 23)
    asked = {"n": 0}

    def goes_after_two():
        asked["n"] += 1
        return asked["n"] > 2

    with pytest.raises(Cancelled, match="the caller went"):
        made.predict("picture", BIG, goes_after_two)
    assert settling.now == pytest.approx(2.0) and not picture.loaded and picture.error is None, \
        "not the build's fault: nothing of it loaded"


def test_an_idle_build_the_kernel_counts_free_is_unloaded_once_at_most_and_the_load_refused(monkeypatch):
    """The level already counted the idle build free: unloading it gives back nothing beyond the
    level as read. The load is refused after that one unload, and the next is refused at once."""
    kernel = Kernel(58)
    made = on_a_mac(monkeypatch, kernel)
    idle, picture = idle_and_picture(made)
    with pytest.raises(DoesNotFit, match=r"does_not_fit: needs 29.4 GB for this picture \(31.1 GB for the largest\); "
                                         r"the machine has 27.9 GB available beyond its reserve \(29.9 GB available, "
                                         r"2.0 GB reserved\); 1 idle build unloaded for it first$"):
        made.predict("picture", BIG, never_gone)
    assert not idle.loaded and not picture.loaded
    reads = kernel.reads
    with pytest.raises(DoesNotFit):
        made.predict("picture", BIG, never_gone)
    assert kernel.reads == reads + 1, "read once and refused: nothing left to unload, no loop"


def test_a_pinned_build_or_one_serving_a_request_is_never_unloaded_for_a_load(monkeypatch):
    kernel = Kernel(81)
    made = on_a_mac(monkeypatch, kernel)
    idle, picture = idle_and_picture(made, pinned=True)
    assert idle.loaded
    kernel.compressed("idle", 23)
    with pytest.raises(DoesNotFit, match=r"needs 29.4 GB for this picture") as refused:
        made.predict("picture", BIG, never_gone)
    assert idle.loaded and "unload" not in str(refused.value) and refused.value.figures["yielding_bytes"] == 0
    kernel = Kernel(81)
    made = on_a_mac(monkeypatch, kernel)
    idle, picture = idle_and_picture(made)
    kernel.compressed("idle", 23)
    idle.busy += 1  # a request in it now
    with pytest.raises(DoesNotFit):
        made.predict("picture", BIG, never_gone)
    assert idle.loaded and not picture.loaded
    idle.busy -= 1
    made.predict("picture", BIG, never_gone)
    assert picture.loaded and not idle.loaded


def two_idle_and_picture(made, kernel, points):
    """Two idle builds of 6 GB, `a` the least recently used, each compressed to `points` of the level."""
    made.apply_plan(plan(reserve=2 * GB, a=entry("a", 6 * GB), b=entry("b", 6 * GB),
                         picture=entry("picture", PICTURE_WHOLE, size=PICTURE_HOLDS)))
    made.predict("a", {"prompt": "x", "steps": 1}, never_gone)
    made.predict("b", {"prompt": "x", "steps": 1}, never_gone)
    picture = made.builds["picture"]
    picture.known_held = picture.known_load = PICTURE_HOLDS
    picture.by_pixels = {1024 * 1024: PICTURE_1024 - PICTURE_HOLDS}
    for tag in ("a", "b"):
        kernel.compressed(tag, points)
    return made.builds["a"], made.builds["b"], picture


def test_idle_builds_are_unloaded_least_recently_used_first_and_only_until_the_load_fits(monkeypatch):
    clock = Clock()
    kernel = Kernel(86)
    made = on_a_mac(monkeypatch, kernel, clock=clock, budget=40 * GB)
    a, b, picture = two_idle_and_picture(made, kernel, 12)
    assert kernel.level == 62
    made.predict("picture", BIG, never_gone)
    assert picture.loaded and not a.loaded and b.loaded, "a, the least recently used, was enough"


def test_memory_something_else_took_during_the_wait_is_not_counted_as_still_there(monkeypatch):
    """From review: a figure kept from before an unload's wait let a second build be unloaded and the
    load start on memory another process had taken meanwhile."""
    kernel = Kernel(78)
    made = on_a_mac(monkeypatch, kernel)
    a, b, picture = two_idle_and_picture(made, kernel, 6)
    assert kernel.level == 66
    kernel.used["a"] = -20  # as a is unloaded, something else on the machine takes 10 GB
    with pytest.raises(DoesNotFit, match="1 idle build unloaded for it first") as refused:
        made.predict("picture", BIG, never_gone)
    assert not a.loaded and b.loaded and not picture.loaded, "b is not unloaded for a load that cannot fit"
    assert refused.value.figures["available_bytes"] == MAC_TOTAL * 46 // 100 - 6 * GB


def test_past_the_requests_deadline_nothing_more_is_unloaded(monkeypatch):
    """From review: once the deadline cut a wait short, the rest were unloaded back to back."""
    settling = Settling(types.SimpleNamespace(free=0), back_after=0, to=0)
    kernel = Kernel(78, lag=10**6)
    made = on_a_mac(monkeypatch, kernel, settle_s=30.0, clock=settling.clock, sleep=settling.sleep)
    made.deadline_s = 5.0
    a, b, picture = two_idle_and_picture(made, kernel, 6)
    with pytest.raises(DoesNotFit, match="1 idle build unloaded for it first; the request's deadline came before "
                                         "more could be unloaded; unloading the idle build that may yield"):
        made.predict("picture", BIG, never_gone)
    assert not a.loaded and b.loaded and not picture.loaded
    assert settling.now <= 5.0, "never past the request's deadline"


def test_a_request_is_still_let_in_by_the_level_less_what_the_builds_hold(monkeypatch):
    """The request's check is the level less what the builds hold (D251), which errs toward refusing;
    an idle build that may yield is unloaded for it (D361), and what that gives back is read:
    here the level counted the small build free, so its unload gives back what it holds and no more."""
    kernel = Kernel(81)
    made = on_a_mac(monkeypatch, kernel)
    small, picture = idle_and_picture(made, idle=3 * GB)
    made.predict("picture", BIG, never_gone)
    calls = len(picture.pipeline.calls)
    kernel.compressed("picture", 23)
    with pytest.raises(DoesNotFit, match=r"does_not_fit: a request to picture needs 8.3 GB beyond what the build holds "
                                         r"for a 1024x1024 picture; the machine has 6.8 GB available beyond its reserve "
                                         r"\(8.8 GB available, 2.0 GB reserved\); 1 idle build unloaded for it first$"):
        made.predict("picture", BIG, never_gone)
    assert len(picture.pipeline.calls) == calls and not small.loaded and picture.loaded


def test_an_idle_build_the_kernel_counts_used_is_unloaded_for_a_request_that_then_runs(monkeypatch):
    """The 2026-12-12 check: a sound build already loaded was refused six times — 9.2 GB needed beyond
    what it holds, 6.5 GB available beyond the reserve — while two idle speech builds held on demand
    stayed loaded. Unloaded, the one macOS compressed gives back what it holds twice over (D305)."""
    settling = Settling(types.SimpleNamespace(free=0), back_after=0, to=0)
    kernel = Kernel(81, lag=3)
    made = on_a_mac(monkeypatch, kernel, settle_s=30.0, clock=settling.clock, sleep=settling.sleep)
    small, picture = idle_and_picture(made, idle=3 * GB)
    made.predict("picture", BIG, never_gone)
    calls = len(picture.pipeline.calls)
    kernel.compressed("picture", 18)
    kernel.compressed("idle", 6)  # 3.2 GB beyond the reserve: 5.1 GB short of the picture's 8.3
    made.predict("picture", BIG, never_gone)
    assert len(picture.pipeline.calls) == calls + 1 and not small.loaded and picture.loaded
    assert settling.sleeps == 3, "read again each second until the level showed what the unload gave back"


def test_a_load_refused_says_what_its_picture_needs_and_what_unloading_would_give_back(monkeypatch):
    kernel = Kernel(81)
    made = on_a_mac(monkeypatch, kernel)
    idle, picture = idle_and_picture(made)
    kernel.compressed("idle", 51)  # the level at 30: even all it holds given back would not do
    with pytest.raises(DoesNotFit) as refused:
        made.predict("picture", BIG, never_gone)
    assert str(refused.value) == (
        "does_not_fit: needs 29.4 GB for this picture (31.1 GB for the largest, which the budget is checked at); "
        "the budget has 23.9 GB left (38.6 GB, less the 2.0 GB reserve and the 12.7 GB this server's loaded builds "
        "may use); the machine has 0.8 GB available beyond its reserve (2.8 GB available, 2.0 GB reserved); "
        "unloading the idle build that may yield would give back 12.7 GB to the budget and 12.7 GB to what the "
        "machine has beyond its reserve, up to 25.4 GB where the kernel counts the 12.7 GB it holds as used")
    assert idle.loaded, "not unloaded for nothing"
    figures = refused.value.figures
    assert figures["need_bytes"] == PICTURE_1024, "the budget would have the whole figure with the idle build gone"
    assert figures["yielding_bytes"] == IDLE_HOLDS and figures["counted_bytes"] == IDLE_HOLDS
    # Where the budget would not have it even then, its figure is the one that binds.
    kernel = Kernel(81)
    made = on_a_mac(monkeypatch, kernel, budget=30 * GB)
    idle, picture = idle_and_picture(made)
    kernel.compressed("idle", 23)
    with pytest.raises(DoesNotFit, match=r"^does_not_fit: needs 29.4 GB for this picture \(31.1 GB for the largest, "
                                         r"which the budget is checked at\); the budget has 15.3 GB left") as refused:
        made.predict("picture", BIG, never_gone)
    assert refused.value.figures["need_bytes"] == PICTURE_WHOLE and idle.loaded


def test_where_the_reading_leaves_this_servers_memory_out_an_unload_gives_back_what_it_holds_once():
    """A card's free memory, or `vm_stat`'s pages: what an unload gives back is what the build
    holds, and nothing is unloaded where that would not be enough."""
    made, _ = server(budget=100 * GB, available=30 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 10 * GB), new=entry("new", 25 * GB)))
    made.predict("a", {"prompt": "x", "steps": 1}, never_gone)
    with pytest.raises(DoesNotFit) as refused:
        made.predict("new", {"prompt": "x", "steps": 1}, never_gone)
    assert made.builds["a"].loaded
    assert str(refused.value).endswith("; unloading the idle build that may yield would give back 10.0 GB to the "
                                       "budget and 10.0 GB to what the machine has beyond its reserve")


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
                     headers={"Content-Type": "application/json", "Connection": "close"}).status_code == 413
    # The server closes the connection after a body it would not read; a new one asks the next.
    assert http.get("/v1/other", headers={"Connection": "close"}).status_code == 404


# --- unloading one idle build for another engine on the machine (D274) ---


def test_an_idle_on_demand_build_is_unloaded_when_asked_and_stays_planned():
    made, machine = server()
    made.apply_plan(plan(pinned=entry("pinned", 10 * GB, pinned=True, size=9 * GB), idle=entry("idle", 10 * GB, size=7 * GB)))
    made.predict("idle", {"prompt": "x", "steps": 1}, never_gone)
    assert made.unload_idle("idle") == {"unloaded": True, "freed_bytes": 7 * GB}
    assert not made.builds["idle"].loaded and "idle" in made.builds, "still planned: loaded again on its next request"
    assert made.unload_idle("idle") == {"unloaded": False, "freed_bytes": 0}
    made.predict("idle", {"prompt": "x", "steps": 1}, never_gone)
    assert made.builds["idle"].loaded


def test_a_pinned_build_or_one_with_a_request_in_it_is_never_unloaded_when_asked():
    made, machine = server()
    made.apply_plan(plan(pinned=entry("pinned", 10 * GB, pinned=True), busy=entry("busy", 10 * GB)))
    made.predict("busy", {"prompt": "x", "steps": 1}, never_gone)
    with pytest.raises(pytorch_server.BuildPinned):
        made.unload_idle("pinned")
    made.builds["busy"].busy += 1  # a request in it now
    with pytest.raises(pytorch_server.BuildBusy):
        made.unload_idle("busy")
    assert made.builds["pinned"].loaded and made.builds["busy"].loaded
    with pytest.raises(LookupError):
        made.unload_idle("nobody")


def test_the_unload_is_asked_over_http_and_refused_in_its_codes(http):
    http.post("/v1/predict", json={"model": "a", "inputs": {"prompt": "x", "steps": 1}})
    pinned = http.post("/v1/unload", json={"model": "a"})
    assert pinned.status_code == 409 and pinned.json()["error"]["type"] == "pinned"
    assert http.post("/v1/unload", json={"model": "big"}).json() == {"unloaded": False, "freed_bytes": 0}
    assert http.post("/v1/unload", json={"model": "nobody"}).status_code == 404
    assert http.post("/v1/unload", json={}).status_code == 400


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
    with pytest.raises(DoesNotFit, match="needs 29.0 GB") as refused:
        made.predict("huge", {"prompt": "x", "steps": 1}, never_gone)
    assert made.builds["a"].loaded, "28 GB is all there would be with a gone: a is not unloaded for nothing"
    assert refused.value.figures["yielding_bytes"] == 18 * GB and refused.value.figures["counted_bytes"] == 18 * GB, \
        "the refusal says what its own idle builds would give back of the budget (D273)"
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
    figures = answer.json()["error"]["memory"]
    assert figures["need_bytes"] == 11 * GB and figures["reserve_bytes"] == 8 * GB and figures["kept_bytes"] == 0, \
        "its figures as numbers, for the pool's request log (D261)"
    assert figures["need_bytes"] > figures["available_bytes"] - figures["reserve_bytes"]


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


# --- a request short of memory unloads the server's idle builds first (D361) ---


def beside_idle_builds(**pins):
    """`a`, a build whose request needs 11 GB beyond the 7 GB it holds, beside two idle builds held
    on demand — `b` (6 GB), the least recently used, then `c` (5 GB) — or pinned where `pins` says."""
    made, machine = server(budget=100 * GB, available=60 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, size=7 * GB, grows=11 * GB),
                         b=entry("b", 6 * GB, pinned=pins.get("b", False)),
                         c=entry("c", 5 * GB, pinned=pins.get("c", False))))
    made.predict("a", BIG, never_gone)
    for tag in ("b", "c"):
        if not made.builds[tag].loaded:
            made.predict(tag, {"prompt": "x", "steps": 1}, never_gone)
    return made, machine


def test_a_request_short_of_memory_unloads_the_least_recently_used_idle_build_and_runs():
    made, machine = beside_idle_builds()
    machine.free = 15 * GB  # 7 GB beyond the reserve: 4 GB short of a's 11
    calls = len(made.builds["a"].pipeline.calls)
    made.predict("a", BIG, never_gone)
    assert len(made.builds["a"].pipeline.calls) == calls + 1, "run"
    assert not made.builds["b"].loaded and made.builds["c"].loaded, "b, the least recently used, was enough"
    assert made.builds["a"].loaded, "never the build the request is for"


def test_idle_builds_are_unloaded_one_at_a_time_until_the_request_fits():
    made, machine = beside_idle_builds()
    machine.free = 10 * GB  # 2 GB beyond the reserve: 9 GB short; b and c give back 11 together
    made.predict("a", BIG, never_gone)
    assert not made.builds["b"].loaded and not made.builds["c"].loaded and made.builds["a"].loaded


def test_a_pinned_build_or_one_with_a_request_in_it_is_never_unloaded_for_a_request():
    made, machine = beside_idle_builds(b=True)
    inside, release = threading.Event(), threading.Event()
    original = made.builds["c"].pipeline

    def held(**kwargs):
        inside.set()
        release.wait(5)
        return original(**kwargs)

    made.builds["c"].pipeline = HeldPipeline(held)
    beside = threading.Thread(target=made.predict, args=("c", {"prompt": "x", "steps": 1}, never_gone))
    beside.start()
    assert inside.wait(5)
    try:
        machine.free = 15 * GB
        with pytest.raises(DoesNotFit, match=r"needs 11.0 GB beyond what the build holds; the machine has 7.0 GB "
                                             r"available beyond its reserve \(15.0 GB available, 8.0 GB reserved\)$") \
                as refused:
            made.predict("a", BIG, never_gone)
    finally:
        release.set()
        beside.join(5)
    assert made.builds["b"].loaded and made.builds["c"].loaded and made.builds["a"].loaded
    assert "yielding_bytes" not in refused.value.figures


def test_idle_builds_that_would_not_make_room_are_not_unloaded_and_the_refusal_says_what_they_hold():
    made, machine = beside_idle_builds()
    machine.free = 7 * GB  # 1 GB below the reserve: b and c's 11 GB would leave the request 1 GB short
    with pytest.raises(DoesNotFit) as refused:
        made.predict("a", BIG, never_gone)
    assert made.builds["b"].loaded and made.builds["c"].loaded, "not unloaded for nothing"
    assert str(refused.value) == (
        "does_not_fit: a request to a needs 11.0 GB beyond what the build holds; the machine has 0.0 GB available "
        "beyond its reserve (7.0 GB available, 8.0 GB reserved); unloading the idle 2 builds that may yield would "
        "give back 11.0 GB to what the machine has beyond its reserve")
    assert refused.value.figures["yielding_bytes"] == 11 * GB, "netted out of the pool's shortfall (D273)"


def test_with_nothing_to_unload_a_request_is_refused_as_before():
    made, machine, settling = settling_server(back_after=10**6, to=0)
    machine.free = 15 * GB
    with pytest.raises(DoesNotFit, match=r"needs 11.0 GB beyond what the build holds; the machine has 7.0 GB "
                                         r"available beyond its reserve \(15.0 GB available, 8.0 GB reserved\)$") \
            as refused:
        made.predict("a", BIG, never_gone)
    assert set(refused.value.figures) == {"need_bytes", "available_bytes", "reserve_bytes", "kept_bytes"}
    assert settling.now == pytest.approx(30.0)


def test_after_an_unload_for_a_request_the_figure_is_read_again_before_the_next_is_unloaded():
    """On memory the machine shares, its count lags what an unload gave back (D222, D305): the next
    build is unloaded only once the wait for the first's room has ended."""
    box = {}
    made, machine = server(budget=100 * GB, available=60 * GB, reserve=8 * GB, clock=lambda: box["s"].clock(),
                           sleep=lambda t: box["s"].sleep(t), settle_s=30.0)
    box["s"] = settling = Settling(machine, back_after=10**6, to=0)
    made.apply_plan(plan(a=entry("a", 7 * GB, size=7 * GB, grows=11 * GB), b=entry("b", 6 * GB),
                         c=entry("c", 5 * GB)))
    made.predict("a", BIG, never_gone)
    made.predict("b", {"prompt": "x", "steps": 1}, never_gone)
    made.predict("c", {"prompt": "x", "steps": 1}, never_gone)
    original = made._unload

    def lags(build):
        size = build.pipeline.size if build.pipeline is not None else 0
        original(build)
        machine.free -= size  # not yet shown
        settling.back_after, settling.to = settling.sleeps + 3, machine.free + size

    made._unload = lags
    machine.free = 10 * GB  # 9 GB short: b (6) and c (5) together cover it
    made.predict("a", BIG, never_gone)
    assert not made.builds["b"].loaded and not made.builds["c"].loaded
    assert settling.now == pytest.approx(30.0 + 3.0), "b's room awaited its whole 30 s, then c unloaded and read"


def test_past_a_requests_deadline_nothing_more_is_unloaded_for_it():
    box = {}
    made, machine = server(budget=100 * GB, available=60 * GB, reserve=8 * GB, clock=lambda: box["s"].clock(),
                           sleep=lambda t: box["s"].sleep(t), settle_s=30.0, deadline_s=5.0)
    box["s"] = settling = Settling(machine, back_after=10**6, to=0)
    made.apply_plan(plan(a=entry("a", 7 * GB, size=7 * GB, grows=11 * GB), b=entry("b", 6 * GB),
                         c=entry("c", 5 * GB)))
    made.predict("a", BIG, never_gone)
    made.predict("b", {"prompt": "x", "steps": 1}, never_gone)
    made.predict("c", {"prompt": "x", "steps": 1}, never_gone)
    original = made._unload

    def shows_some(build):
        original(build)
        machine.free -= 2 * GB  # of b's 6 GB, 4 shown: 5 GB short, which c's would cover

    made._unload = shows_some
    machine.free = 10 * GB
    start = settling.now
    with pytest.raises(DoesNotFit, match="; 1 idle build unloaded for it first; the request's deadline came before "
                                         "more could be unloaded; unloading the idle build that may yield would give "
                                         "back 5.0 GB to what the machine has beyond its reserve$"):
        made.predict("a", BIG, never_gone)
    assert not made.builds["b"].loaded and made.builds["c"].loaded
    assert settling.now - start <= 5.0, "never past the request's deadline"


def test_the_wait_after_an_unload_for_a_request_ends_when_the_caller_goes():
    made, machine = beside_idle_builds()
    made.settle_s = 30.0
    original = made._unload

    def shows_nothing(build):
        size = build.pipeline.size if build.pipeline is not None else 0
        original(build)
        machine.free -= size

    made._unload = shows_nothing
    made.sleep = lambda _: None
    machine.free = 15 * GB
    asked = {"n": 0}

    def goes_after_three():
        asked["n"] += 1
        return asked["n"] > 3

    with pytest.raises(Cancelled, match="the caller went"):
        made.predict("a", BIG, goes_after_three)
    assert not made.builds["b"].loaded and made.builds["c"].loaded, "c not unloaded once the caller went"


class Lagging:
    """A server whose clock stands still and whose machine shows nothing an unload gives back until
    `show()`: what a request's 30 s wait for an unload's room looks like to a second caller arriving
    within it. Every reading counted, so a test knows a caller has looked."""

    def __init__(self, **builds):
        self.made, self.machine = server(budget=100 * GB, available=60 * GB, reserve=8 * GB, clock=lambda: 100.0,
                                         sleep=lambda _: time.sleep(0.002), settle_s=30.0)
        self.made.apply_plan(plan(**builds))
        self.hidden, self.reads = 0, 0
        frees, read = self.made._unload, self.machine.available

        def unload(build):
            size = build.pipeline.size if build.pipeline is not None else 0
            frees(build)
            self.machine.free -= size
            self.hidden += size

        def counted():
            self.reads += 1
            return read()

        self.made._unload, self.made.available = unload, counted
        self.made._reading = lambda: (counted(), False)

    def show(self):
        self.machine.free, self.hidden = self.machine.free + self.hidden, 0

    def looked(self, times=20):
        """Until `times` more readings were taken."""
        start = self.reads
        for _ in range(5000):
            if self.reads >= start + times:
                return
            time.sleep(0.001)
        raise AssertionError("no caller looked")


def in_thread(call, *args):
    failed = []

    def run():
        try:
            call(*args)
        except Exception as exc:  # noqa: BLE001 — said by the test
            failed.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, failed


def until_true(check):
    for _ in range(5000):
        if check():
            return
        time.sleep(0.001)
    raise AssertionError("never")


def test_two_requests_short_at_once_unload_one_build_where_one_is_enough():
    """From review: a second request arriving within the first's wait for its unload's room read the
    lagging figure and unloaded another build too. No build is unloaded, by anyone, until what the
    last unload gave back may show (D361)."""
    lag = Lagging(a=entry("a", 7 * GB, size=7 * GB, grows=2 * GB), d=entry("d", 7 * GB, size=7 * GB, grows=2 * GB),
                  b=entry("b", 6 * GB), c=entry("c", 5 * GB))
    made = lag.made
    for tag, ask in (("a", BIG), ("d", BIG), ("b", {"prompt": "x", "steps": 1}), ("c", {"prompt": "x", "steps": 1})):
        made.predict(tag, ask, never_gone)
    for at, tag in enumerate(("b", "c", "d")):
        made.builds[tag].last_used = float(at)  # b the least recently used; the clock stands still
    lag.machine.free = 9 * GB  # 1 GB beyond the reserve: each request needs 2
    first, first_failed = in_thread(made.predict, "a", BIG, never_gone)
    until_true(lambda: not made.builds["b"].loaded)
    second, second_failed = in_thread(made.predict, "d", BIG, never_gone)
    lag.looked()
    assert made.builds["c"].loaded, "c not unloaded while b's room may not show yet"
    lag.show()
    first.join(5)
    second.join(5)
    assert not first_failed and not second_failed
    assert not made.builds["b"].loaded and made.builds["c"].loaded, "b alone was enough for both"


def test_a_load_beside_a_requests_unload_waits_for_its_room_rather_than_unload_another():
    lag = Lagging(a=entry("a", 7 * GB, size=7 * GB, grows=2 * GB), b=entry("b", 6 * GB), c=entry("c", 5 * GB),
                  n=entry("n", 3 * GB))
    made = lag.made
    for tag, ask in (("a", BIG), ("b", {"prompt": "x", "steps": 1}), ("c", {"prompt": "x", "steps": 1})):
        made.predict(tag, ask, never_gone)
    made.builds["b"].last_used, made.builds["c"].last_used = 0.0, 1.0
    lag.machine.free = 9 * GB
    request, request_failed = in_thread(made.predict, "a", BIG, never_gone)
    until_true(lambda: not made.builds["b"].loaded)
    load, load_failed = in_thread(made.predict, "n", {"prompt": "x", "steps": 1}, never_gone)
    lag.looked()
    assert made.builds["c"].loaded and not made.builds["n"].loaded
    lag.show()
    request.join(5)
    load.join(5)
    assert not request_failed and not load_failed
    assert made.builds["n"].loaded and made.builds["c"].loaded, "the room b gave back was enough"


def test_on_a_card_a_reading_taken_before_another_callers_unload_is_read_again():
    """On a card nothing waits after an unload, but a reading taken before another caller's unload is
    stale: it is read again before anything more is unloaded."""
    made, machine = beside_idle_builds()
    made.own_memory = True
    original = machine.available
    unloaded_meanwhile = {"done": False}

    def reads_then_another_unloads():
        figure = original()
        if not unloaded_meanwhile["done"]:
            # Another caller unloads b between this reading and the check under the state lock.
            unloaded_meanwhile["done"] = True
            with made._state:
                made._unload(made.builds["b"])
        return figure

    made._reading = lambda: (reads_then_another_unloads(), False)
    machine.free = 15 * GB  # 4 GB short of a's 11: b's 6 cover it
    made.predict("a", BIG, never_gone)
    assert not made.builds["b"].loaded and made.builds["c"].loaded, "c not unloaded on the stale reading"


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


# --- a build loaded in turns (D235) ---

FLUX_INDEX = {"_class_name": "FluxPipeline", "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
              "text_encoder": ["transformers", "CLIPTextModel"], "text_encoder_2": ["transformers", "T5EncoderModel"],
              "tokenizer": ["transformers", "CLIPTokenizer"], "tokenizer_2": ["transformers", "T5TokenizerFast"],
              "transformer": ["diffusers", "FluxTransformer2DModel"], "vae": ["diffusers", "AutoencoderKL"]}


class Embedding(str):
    """An encoding's tensor: recorded for gradients, it keeps its encoder alive, as autograd does."""


class Encoders:
    """Flux's text half: encodes a prompt, as its pipeline does — keeping a hold on itself through
    what it returns unless nothing is recorded for gradients."""

    def __init__(self, runtime):
        self.runtime = runtime

    def __call__(self, prompt=None, max_sequence_length=512):
        raise AssertionError("the text half never draws")

    def encode_prompt(self, prompt, prompt_2, max_sequence_length):
        embeds, pooled = Embedding(f"embeds:{prompt}"), Embedding(f"pooled:{prompt}")
        if not getattr(self.runtime, "inferring", False):
            embeds.graph = pooled.graph = self
        return (embeds, pooled, "ids")


class Drawing:
    def __init__(self, runtime, grows):
        self.runtime, self.grows, self.calls = runtime, grows, []

    def __call__(self, num_inference_steps=28, **kwargs):
        """Its own default steps, as Flux's call has."""
        self.calls.append({**kwargs, "num_inference_steps": num_inference_steps})
        self.runtime.allocated_now += self.grows
        self.runtime.cache += self.grows
        if kwargs.get("callback_on_step_end"):
            kwargs["callback_on_step_end"](self, 0, 0, {})
        return types.SimpleNamespace(images=[Picture()])


class Halves:
    """A loader of Flux's halves on the fake runtime: what each takes, and every load in order."""

    def __init__(self, runtime, image=24 * GB, text=10 * GB, grows=8 * GB):
        self.runtime, self.sizes, self.grows, self.loads = runtime, {"image": image, "text": text}, grows, []
        self.before_image: list[int] = []

    def __call__(self, entry, runtime, leave_out=()):
        half = "text" if "transformer" in leave_out else "image"
        assert ("text_encoder_2" in leave_out) == (half == "image"), "each half leaves out the other"
        if half == "image" and self.loads and self.loads[-1] == "text":
            # What the process holds when the image half is loaded again: the text half must be gone.
            self.before_image.append(self.runtime.allocated_now)
        self.loads.append(half)
        self.runtime.allocated_now += self.sizes[half]
        made = Encoders(self.runtime) if half == "text" else Drawing(self.runtime, self.grows)
        made.half = half
        weakref.finalize(made, self._free, self.sizes[half])  # given back once nothing refers to it
        return made

    def _free(self, size):
        self.runtime.allocated_now -= size


class Inferring(Runtime):
    """The runtime's context in which nothing is recorded for gradients."""

    inferring = False

    def inference(self):
        runtime = self

        class Context:
            def __enter__(self):
                runtime.inferring = True

            def __exit__(self, *exc):
                runtime.inferring = False

        return Context()


def flux_entry(tmp_path, need=33 * GB, **extra):
    (tmp_path / "model_index.json").write_text(json.dumps(FLUX_INDEX))
    return {**entry("flux", need, **extra), "path": str(tmp_path), "pipeline": "FluxPipeline",
            "turns": ["text_encoder", "text_encoder_2"]}


def test_a_build_in_turns_holds_its_image_model_and_encodes_each_prompt_with_the_encoders_alone(tmp_path):
    runtime = Inferring()
    halves = Halves(runtime)
    made = pytorch_server.InTurns(flux_entry(tmp_path), runtime, load=halves)
    assert halves.loads == ["image"]
    held = runtime.allocated_now
    answer = made(prompt="a kid in bed", num_inference_steps=4, width=768, height=768, guidance_scale=0.0,
                  generator="g")
    assert halves.loads == ["image", "text", "image"], "set aside, encoded alone, loaded again to draw"
    assert halves.before_image == [0], "the encoders were gone before the image half was loaded again"
    drawn = made.image.calls[-1]
    assert drawn["prompt_embeds"] == "embeds:a kid in bed" and drawn["pooled_prompt_embeds"] == "pooled:a kid in bed"
    assert drawn["max_sequence_length"] == 512 and drawn["num_inference_steps"] == 4 and drawn["width"] == 768
    assert "prompt" not in drawn, "the image half is never given the text"
    assert answer.images and held == 24 * GB
    assert made.reached == 24 * GB + 8 * GB, "the drawing's turn, its cache included: the most it held"
    runtime.release()
    assert runtime.allocated_now == 24 * GB, "the encoders went back; the image model is held"


def test_a_build_in_turns_refuses_what_its_turns_do_not_take(tmp_path):
    runtime = Runtime()
    made = pytorch_server.InTurns(flux_entry(tmp_path), runtime, load=Halves(runtime))
    with pytest.raises(pytorch_server.BadInput, match="negative_prompt"):
        pytorch_server.text_to_image(made, {"prompt": "x", "negative_prompt": "y"}, runtime, lambda: None)
    answer = pytorch_server.text_to_image(made, {"prompt": "x"}, runtime, lambda: None)
    assert answer["steps"] == 28, "the pipeline's own default steps, said back"
    drawn = made.image.calls[-1]
    assert drawn["num_inference_steps"] == 28 and "guidance_scale" not in drawn, \
        "D237: what the request did not say is left to the pipeline's own defaults, as whole"


def test_only_a_pipeline_the_server_encodes_apart_and_encoders_the_build_has_are_taken_in_turns(tmp_path):
    runtime = Runtime()
    with pytest.raises(ModelFault, match="does not have"):
        pytorch_server.InTurns({**flux_entry(tmp_path), "turns": ["text_encoder_3"]}, runtime, load=Halves(runtime))
    with pytest.raises(ModelFault, match="not one this server loads in turns"):
        pytorch_server.InTurns({**flux_entry(tmp_path), "pipeline": "StableDiffusionXLPipeline"}, runtime,
                               load=Halves(runtime))
    for bad in ([], "text_encoder", ["../x"]):
        with pytest.raises(ModelFault, match="component names"):
            pytorch_server._checked_entry("flux", {**flux_entry(tmp_path), "turns": bad})


class Flux2KleinText:
    """FLUX.2 [klein]'s text half, shaped as its pipeline is: its call's defaults say how it encodes."""

    def __init__(self, distilled):
        self.config = types.SimpleNamespace(is_distilled=distilled)
        self.asked = []

    def __call__(self, prompt=None, prompt_embeds=None, negative_prompt_embeds=None, max_sequence_length=512,
                 text_encoder_out_layers=(9, 18, 27)):
        raise AssertionError("the text half never draws")

    def encode_prompt(self, prompt, max_sequence_length, text_encoder_out_layers):
        self.asked.append((prompt, max_sequence_length, text_encoder_out_layers))
        return (f"embeds:{prompt}", "ids")


def test_flux2_klein_is_encoded_at_its_own_settings_and_guided_by_the_empty_prompt_only_when_not_distilled():
    """D237: as its own pipeline would encode it, so the picture is the one it would draw whole."""
    distilled = Flux2KleinText(distilled=True)
    found = pytorch_server.ENCODERS["Flux2KleinPipeline"](distilled, "a plane")
    assert found == {"prompt_embeds": "embeds:a plane", "max_sequence_length": 512,
                     "text_encoder_out_layers": (9, 18, 27)}
    assert distilled.asked == [("a plane", 512, (9, 18, 27))]
    base = Flux2KleinText(distilled=False)
    found = pytorch_server.ENCODERS["Flux2KleinPipeline"](base, "a plane")
    assert found["negative_prompt_embeds"] == "embeds:" and [a[0] for a in base.asked] == ["a plane", ""]
    accepts = inspect.signature(Flux2KleinText.__call__).parameters
    assert set(found) <= set(accepts), "everything encoded is something the drawing takes"


def test_every_pipeline_the_task_may_load_in_turns_has_its_encoding_here():
    assert set(pytorch_builds.tasks()["text-to-image"]["in_turns"]["pipelines"]) <= set(pytorch_server.ENCODERS)


def test_a_build_in_turns_is_measured_at_the_most_its_turn_held(tmp_path):
    """The server measures a request by what the process holds when it ends; a build in turns
    says the most it held at any point, so an encoder freed mid-request is still counted."""
    made, machine = server(budget=40 * GB, available=45 * GB, reserve=6 * GB)
    made.runtime.inference = Inferring.inference.__get__(made.runtime)
    halves = Halves(made.runtime, image=24 * GB, text=30 * GB, grows=2 * GB)  # its text half larger than drawing
    made.loader = lambda built, runtime: pytorch_server.InTurns(built, runtime, load=halves)
    built = flux_entry(tmp_path, need=34 * GB, pinned=True)
    made.apply_plan(plan(reserve=6 * GB, flux=built))
    build = made.builds["flux"]
    assert build.loaded and build.measured
    assert build.peak == 30 * GB, "its encoders' turn, though freed before it ended, not the drawing's 26 GB"
    assert build.held == 24 * GB



def test_an_encoding_recorded_for_gradients_would_keep_the_encoders_through_the_drawing(tmp_path):
    """From review: Flux's `encode_prompt` runs with gradients on, and what it returns held T5's
    weights while the image half loaded. The server encodes without them; here, a runtime with no
    such context shows what it would cost."""
    runtime = Runtime()  # no `inference`: as if encoded with gradients recorded
    halves = Halves(runtime)
    made = pytorch_server.InTurns(flux_entry(tmp_path), runtime, load=halves)
    made(prompt="x", num_inference_steps=1)
    assert halves.before_image == [10 * GB], "the text half still held when the image half came back"


def flux_server(tmp_path, available=60 * GB):
    made, machine = server(budget=40 * GB, available=available, reserve=6 * GB)
    made.runtime.inference = Inferring.inference.__get__(made.runtime)
    halves = Halves(made.runtime, image=24 * GB, text=10 * GB, grows=8 * GB)
    made.loader = lambda built, runtime: pytorch_server.InTurns(built, runtime, load=halves)
    made.apply_plan(plan(reserve=6 * GB, flux=flux_entry(tmp_path, need=34 * GB, pinned=True)))
    return made, halves


def test_a_request_in_turns_is_measured_as_any_other(tmp_path):
    made, halves = flux_server(tmp_path)
    build = made.builds["flux"]
    assert (build.held, build.peak) == (24 * GB, 32 * GB), "loaded and warmed up: 24 GB held, 8 more to draw"
    made.predict("flux", BIG, never_gone)
    assert build.by_pixels == {1024 * 1024: 8 * GB} and build.peak == 32 * GB


def test_a_turn_that_failed_is_not_measured_and_neither_is_the_next_that_began_without_its_image_half(tmp_path):
    """From review: a turn that failed after setting its image half aside left nothing held; the next
    request measured from there took the image half's reload for its own, a 57 GB figure."""
    made, halves = flux_server(tmp_path)
    build = made.builds["flux"]
    real = halves.__call__

    def image_will_not_load(entry, runtime, leave_out=()):
        if "transformer" not in leave_out:
            raise RuntimeError("MPS backend out of memory")
        return real(entry, runtime, leave_out)

    halves.__class__ = type("Failing", (Halves,), {"__call__": lambda self, e, r, leave_out=(): image_will_not_load(e, r, leave_out)})
    with pytest.raises(RuntimeError):
        made.predict("flux", BIG, never_gone)
    halves.__class__ = Halves
    assert build.pipeline.image is None
    made.predict("flux", BIG, never_gone)  # begins without its image half: drawn, not measured
    assert build.peak == 32 * GB and build.by_pixels == {}
    made.predict("flux", BIG, never_gone)  # a whole turn again
    assert build.peak == 32 * GB and build.by_pixels == {1024 * 1024: 8 * GB}


def test_a_request_that_never_ran_a_turn_is_not_measured_by_the_last_one(tmp_path):
    made, _ = flux_server(tmp_path)
    build = made.builds["flux"]
    build.pipeline.reached, build.pipeline.whole_turn = 50 * GB, True  # left over, as from a turn not measured
    with pytest.raises(BadInput):
        made.predict("flux", {"prompt": "x", "negative_prompt": "y", "width": 1024, "height": 1024}, never_gone)
    assert build.peak == 32 * GB, "refused before it drew: nothing measured"


# --- a modular pipeline (D239) ---


def stand_in_modular(monkeypatch, calls):
    """Libraries shaped as diffusers' modular pipelines are: blocks of named steps, a pipeline made
    from them that takes its components afterwards, inputs by name."""
    class PreTrainedModel:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls.append((cls.__name__, path, kwargs))
            return cls()

    class Encoder(PreTrainedModel):
        pass

    class Processor:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls.append((cls.__name__, path, kwargs))
            return cls()

    class ModelMixin:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls.append((cls.__name__, path, kwargs))
            return cls()

    class Painter(ModelMixin):
        pass

    class Built:
        def __init__(self, steps):
            self.steps, self.given, self.moved, self.asked = steps, {}, [], []

        def update_components(self, **components):
            self.given.update(components)

        def to(self, device):
            self.moved.append(device)

        def __call__(self, prompt, output, **kwargs):
            self.asked.append({"prompt": prompt, "output": output, **kwargs})
            return [Picture()]

    class ModularPipelineBlocks:
        pass

    class DrawBlocks(ModularPipelineBlocks):
        def __init__(self):
            self.sub_blocks = {"upsample": "u", "encode": "e", "draw": "d"}
            self.inputs = [types.SimpleNamespace(name="prompt", default=None),
                           types.SimpleNamespace(name="num_inference_steps", default=16),
                           types.SimpleNamespace(name="height", default=None),
                           types.SimpleNamespace(name="width", default=None),
                           types.SimpleNamespace(name="generator", default=None)]

        def init_pipeline(self):
            return Built(list(self.sub_blocks))

    class DrawModularPipeline:
        default_blocks_name = "DrawBlocks"

    transformers = types.ModuleType("transformers")
    transformers.PreTrainedModel, transformers.Encoder, transformers.Processor = PreTrainedModel, Encoder, Processor
    diffusers = types.ModuleType("diffusers")
    diffusers.ModelMixin, diffusers.Painter = ModelMixin, Painter
    diffusers.DrawBlocks, diffusers.DrawModularPipeline = DrawBlocks, DrawModularPipeline
    modular = types.ModuleType("diffusers.modular_pipelines")
    modular.ModularPipelineBlocks = ModularPipelineBlocks
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)
    monkeypatch.setitem(sys.modules, "diffusers.modular_pipelines", modular)


def modular_entry(tmp_path):
    (tmp_path / "modular_model_index.json").write_text(json.dumps(
        {"_class_name": "DrawModularPipeline", "_blocks_class_name": "DrawBlocks"}))
    return {**entry("m", GB), "path": str(tmp_path), "pipeline": "DrawModularPipeline", "dtype": "bfloat16",
            "classes": {"pipelines": ["DrawModularPipeline"], "transformers": ["Encoder", "Processor"],
                        "diffusers": ["Painter"]},
            "modular": {"blocks": "DrawBlocks", "drop": ["upsample"], "components": {
                "text_encoder": ["transformers", "Encoder", "text_encoder"],
                "tokenizer": ["transformers", "Processor", "text_encoder"],
                "transformer": ["diffusers", "Painter", "transformer"]}}}


def test_a_modular_build_is_made_from_its_blocks_without_the_steps_left_out_and_its_own_components(tmp_path, monkeypatch):
    calls = []
    stand_in_modular(monkeypatch, calls)
    made = pytorch_server.load_build(modular_entry(tmp_path), Runtime())
    built = made.pipeline
    assert built.steps == ["encode", "draw"], "the step that needs another repository is left out"
    assert set(built.given) == {"text_encoder", "tokenizer", "transformer"} and built.moved == ["mps"]
    by_name = {name: (path, kwargs) for name, path, kwargs in calls}
    assert by_name["Encoder"] == (str(tmp_path / "text_encoder"), {
        "dtype": "bfloat16", "use_safetensors": True, "local_files_only": True, "trust_remote_code": False,
        "attn_implementation": "sdpa"})
    assert by_name["Painter"] == (str(tmp_path / "transformer"),
                                  {"torch_dtype": "bfloat16", "use_safetensors": True, "local_files_only": True})
    assert by_name["Processor"] == (str(tmp_path / "text_encoder"), {"local_files_only": True, "trust_remote_code": False})
    answer = pytorch_server.text_to_image(made, {"prompt": "a plane", "width": 64, "height": 48, "seed": 1},
                                          Runtime(), lambda: None)
    assert answer["steps"] == 16, "its blocks' own default steps, said back"
    assert built.asked[-1]["output"] == "images" and built.asked[-1]["width"] == 64
    with pytest.raises(pytorch_server.BadInput, match="guidance"):
        pytorch_server.text_to_image(made, {"prompt": "x", "guidance": 2.0}, Runtime(), lambda: None)


@pytest.mark.parametrize(("change", "said"), [
    (lambda e: e["modular"].update(blocks="OtherBlocks"), "not the ones"),
    (lambda e: e["modular"].update(drop=["nonesuch"]), "do not have"),
    (lambda e: e["modular"]["components"].update(text_encoder=["transformers", "AutoModel", "text_encoder"]),
     "not one this task loads"),
    (lambda e: e["classes"].update(transformers=["Processor"]), "Encoder is not one this task loads"),
])
def test_a_modular_build_is_refused_by_the_server_unless_its_plan_holds(tmp_path, monkeypatch, change, said):
    stand_in_modular(monkeypatch, [])
    planned = modular_entry(tmp_path)
    change(planned)
    with pytest.raises(ModelFault, match=said):
        pytorch_server.load_build(planned, Runtime())


def test_the_server_refuses_a_modular_plan_of_other_than_plain_names(tmp_path):
    planned = modular_entry(tmp_path)
    pytorch_server._checked_entry("m", planned)
    planned["modular"]["components"]["vae"] = ["diffusers", "Painter", "../vae"]
    with pytest.raises(ModelFault, match="plain names"):
        pytorch_server._checked_entry("m", planned)


# --- a modular pipeline checked between steps (D310) ---


class Scheduler:
    """A scheduler as the library's are: `step` a method of its class, called once a denoising step."""

    def __init__(self):
        self.stepped = 0

    def step(self, model_output, timestep, sample, return_dict=True):
        self.stepped += 1
        return (sample,)


class Denoiser:
    """The model that denoises, with PyTorch's pre-hooks: each one registered runs before a pass,
    until its handle removes it. It may fail at a pass, or wait at one until it is let go."""

    def __init__(self, fails_at=None, waits_at=None):
        self.hooks, self.passes, self.fails_at, self.waits_at = {}, 0, fails_at, waits_at
        self.waiting, self.go_on = threading.Event(), threading.Event()

    def register_forward_pre_hook(self, hook):
        key = object()
        self.hooks[key] = hook
        return types.SimpleNamespace(remove=lambda: self.hooks.pop(key, None))

    def __call__(self, latents):
        for hook in list(self.hooks.values()):
            hook(self, (latents,))
        self.passes += 1
        if self.passes == self.fails_at:
            raise RuntimeError("out of memory")
        if self.passes == self.waits_at:
            self.waiting.set()
            self.go_on.wait(10)
        return latents


class ModularLoop:
    """A modular pipeline as diffusers 0.43.0's are, as far as a step check goes: called with
    `(state, output, **inputs)` and no step callback, its loop a block that runs the model that
    denoises and then the scheduler's `step`, each by the pipeline's own component, once a step;
    and a block logs what it raises and raises it again."""

    def __init__(self, scheduler=True, **denoiser):
        self.scheduler = Scheduler() if scheduler else None
        self.transformer = Denoiser(**denoiser)
        self.ended = threading.Event()

    def __call__(self, state=None, output=None, **inputs):
        try:
            latents = 0
            for index in range(inputs.get("num_inference_steps", 16)):
                noise = self.transformer(latents)
                if self.scheduler is not None:
                    latents = self.scheduler.step(noise, index, latents, return_dict=False)[0]
            return [Picture()]
        except Exception:
            pytorch_server.log.error("Error in block: the denoising loop")
            raise
        finally:
            self.ended.set()


MODULAR_INPUTS = {"prompt": None, "generator": None, "num_inference_steps": 16, "width": None, "height": None}


def modular_drawing(**loop):
    return pytorch_server.ModularDrawing(ModularLoop(**loop), MODULAR_INPUTS)


def left_as_it_was(loop):
    """Nothing of a request is left on the pipeline: its scheduler's `step` is its class's again,
    and its model that denoises has no hook."""
    if loop.scheduler is not None:
        assert "step" not in vars(loop.scheduler) and loop.scheduler.step.__func__ is Scheduler.step
    assert loop.transformer.hooks == {}
    return True


def test_a_modular_drawing_is_checked_once_a_step_and_left_as_it_was():
    drawing, checked = modular_drawing(), []
    assert "callback_on_step_end" in inspect.signature(drawing.__call__).parameters, "so a step check is attached"
    answer = pytorch_server.text_to_image(drawing, checked_inputs({"prompt": "x", "steps": 6}, SHAPE), Runtime(GB),
                                          lambda: checked.append(drawing.pipeline.scheduler.stepped))
    assert answer["steps"] == 6 and drawing.pipeline.scheduler.stepped == 6
    assert checked == [0, 1, 2, 3, 4, 5], "once a step, after its pass and before the step is taken"
    assert left_as_it_was(drawing.pipeline)
    # Drawn with no check (as before): nothing is put on it.
    drawing.pipeline.scheduler.step = marked = Scheduler().step
    drawing(prompt="x", num_inference_steps=2)
    assert drawing.pipeline.scheduler.step is marked and drawing.pipeline.scheduler.stepped == 6
    # A `step` its scheduler already held on itself is the one called under the check, and put back.
    pytorch_server.text_to_image(drawing, checked_inputs({"prompt": "x", "steps": 3}, SHAPE), Runtime(GB),
                                 lambda: checked.append("again"))
    assert checked[-3:] == ["again"] * 3 and drawing.pipeline.scheduler.step is marked
    assert marked.__self__.stepped == 5


def test_a_modular_call_that_ran_no_step_it_could_check_is_said_in_the_log(caplog):
    drawing = pytorch_server.ModularDrawing(lambda **asked: [Picture()], MODULAR_INPUTS)
    pytorch_server.text_to_image(drawing, checked_inputs({"prompt": "x"}, SHAPE), Runtime(GB), lambda: None)
    assert "ended with no step its server could check" in caplog.text
    caplog.clear()
    pytorch_server.text_to_image(modular_drawing(), checked_inputs({"prompt": "x"}, SHAPE), Runtime(GB), lambda: None)
    assert "no step" not in caplog.text


@pytest.mark.parametrize("scheduler", [True, False], ids=["at its scheduler", "at its model that denoises"])
def test_a_modular_drawing_stops_at_the_step_after_its_caller_went(scheduler):
    drawing, asked = modular_drawing(scheduler=scheduler), []

    def gone_after_three():
        asked.append(1)
        if len(asked) > 3:
            raise Cancelled("the caller went")

    with pytest.raises(Cancelled, match="the caller went") as stopped:
        pytorch_server.text_to_image(drawing, checked_inputs({"prompt": "x", "steps": 50}, SHAPE), Runtime(GB),
                                     gone_after_three)
    assert type(stopped.value) is Cancelled, "raised through the blocks as it was"
    if scheduler:
        assert (drawing.pipeline.transformer.passes, drawing.pipeline.scheduler.stepped) == (4, 3), \
            "three steps taken; the fourth's pass ran, its step never"
    else:
        assert drawing.pipeline.transformer.passes == 3, "checked before the fourth pass, which never ran"
    assert left_as_it_was(drawing.pipeline)


def test_a_modular_drawing_that_fails_mid_run_is_left_as_it_was_too():
    for scheduler in (True, False):
        drawing = modular_drawing(scheduler=scheduler, fails_at=3)
        with pytest.raises(RuntimeError, match="out of memory"):
            pytorch_server.text_to_image(drawing, checked_inputs({"prompt": "x", "steps": 8}, SHAPE), Runtime(GB),
                                         lambda: None)
        assert left_as_it_was(drawing.pipeline)


def test_a_modular_request_stops_within_a_step_when_its_caller_goes_or_its_deadline_passes():
    """The live sighting (2026-12-08): a picture's caller went 61 s into a 127 s drawing, the router
    freed its slot, and the GPU drew on to the end — a modular pipeline was checked at no step."""
    clock = Clock()
    made, _ = server(clock=clock, deadline_s=10)
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True)))
    build = made.builds["a"]
    build.pipeline = modular_drawing()
    calls = []

    def goes_after_two():
        calls.append(1)
        return len(calls) > 2

    with pytest.raises(Cancelled, match="the caller went"):
        made.predict("a", {"prompt": "x", "steps": 50}, goes_after_two)
    assert build.pipeline.pipeline.scheduler.stepped == 2 and left_as_it_was(build.pipeline.pipeline)
    build.pipeline = modular_drawing()

    def slow():
        clock.now += 4
        return False

    with pytest.raises(pytorch_server.DeadlinePassed, match="deadline"):
        made.predict("a", {"prompt": "x", "steps": 50}, slow)
    assert build.pipeline.pipeline.scheduler.stepped == 3, "stopped at the first step past its deadline"
    assert left_as_it_was(build.pipeline.pipeline)
    assert build.busy == 0 and not build.worker.locked()
    build.pipeline = modular_drawing()
    assert made.predict("a", {"prompt": "x", "steps": 2}, never_gone)["steps"] == 2, "the next request draws whole"


def test_a_modular_drawing_whose_caller_hangs_up_is_stopped_within_the_step():
    import socket

    made, _ = server()
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True)))
    build = made.builds["a"]
    build.pipeline = modular_drawing(waits_at=3)
    loop = build.pipeline.pipeline
    listening = pytorch_server.serve(made, 0)
    threading.Thread(target=listening.serve_forever, daemon=True).start()
    try:
        body = json.dumps({"model": "a", "inputs": {"prompt": "x", "steps": 50}}).encode()
        caller = socket.create_connection(("127.0.0.1", listening.server_address[1]), timeout=10)
        caller.sendall(b"POST /v1/predict HTTP/1.1\r\nHost: engine\r\nContent-Type: application/json\r\n"
                       b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        assert loop.transformer.waiting.wait(10), "drawing its third step"
        caller.close()
        threading.Event().wait(0.1)  # for the hang-up to reach the server
        loop.transformer.go_on.set()
        assert loop.ended.wait(10)
        for _ in range(200):
            if build.busy == 0:
                break
            threading.Event().wait(0.01)
    finally:
        listening.shutdown()
        listening.server_close()
    assert loop.scheduler.stepped < 50 and loop.transformer.passes == loop.scheduler.stepped + 1, \
        "stopped within the step it was seen gone in: its pass ran, its step never"
    assert build.busy == 0 and not build.worker.locked() and left_as_it_was(loop)


# --- every pipeline's call checked between steps, by what it takes (D312) ---


class OlderCallback:
    """A pipeline whose call takes only the library's older step callback, called every
    `callback_steps` steps with the step, its timestep and the latents."""

    def __init__(self):
        self.steps_run = 0

    def __call__(self, prompt, num_inference_steps=30, generator=None, callback=None, callback_steps=1):
        self.asked_every = callback_steps
        for index in range(num_inference_steps):
            self.steps_run += 1
            if callback is not None and index % callback_steps == 0:
                callback(index, 1000 - index, None)
        return types.SimpleNamespace(images=[Picture()])


class NoCallback:
    """A whole pipeline whose call takes no step callback at all, its loop stepping its scheduler
    once a step; one that makes a second scheduler for its sound copies its own, as the library's do."""

    def __init__(self, copies=False):
        self.scheduler, self.copies = Scheduler(), copies

    def __call__(self, prompt, num_inference_steps=30, generator=None):
        import copy

        sound = copy.deepcopy(self.scheduler) if self.copies else None
        for index in range(num_inference_steps):
            self.scheduler.step(None, index, 0)
            if sound is not None:
                sound.step(None, index, 0)
        self.sound = sound
        return types.SimpleNamespace(images=[Picture()])


class TwoStages:
    """A pipeline of two: its prior's steps first, by its `prior_scheduler`, then its decoder's,
    by its `scheduler` — each stage calling back as its call says it takes."""

    def __init__(self):
        self.prior_scheduler, self.scheduler = Scheduler(), Scheduler()

    def decode(self, steps, back):
        for index in range(steps):
            self.scheduler.step(None, index, 0)
            back(index)
        return types.SimpleNamespace(images=[Picture()])


class PriorCalledBack(TwoStages):
    def __call__(self, prompt, num_inference_steps=30, generator=None, callback_on_step_end=None,
                 prior_callback_on_step_end=None):
        for index in range(10):
            self.prior_scheduler.step(None, index, 0)
            if prior_callback_on_step_end is not None:
                prior_callback_on_step_end(self, index, index, {})
        return self.decode(num_inference_steps,
                           lambda index: callback_on_step_end and callback_on_step_end(self, index, index, {}))


class PriorUnheard(TwoStages):
    """Its call takes the older callback, which only its decoder calls."""

    def __call__(self, prompt, num_inference_steps=30, generator=None, callback=None, callback_steps=1):
        for index in range(10):
            self.prior_scheduler.step(None, index, 0)
        return self.decode(num_inference_steps, lambda index: callback and callback(index, index, None))


def gone_after(n):
    asked = []

    def step():
        asked.append(1)
        if len(asked) > n:
            raise Cancelled("the caller went")

    return step, asked


def test_a_pipeline_that_takes_only_the_older_callback_is_asked_every_step_and_stopped():
    drawing = OlderCallback()
    step, asked = gone_after(3)
    with pytest.raises(Cancelled, match="the caller went"):
        pytorch_server.text_to_image(drawing, checked_inputs({"prompt": "x", "steps": 50}, SHAPE), Runtime(GB), step)
    assert drawing.asked_every == 1 and drawing.steps_run == 4, "stopped at the fourth step, not the fiftieth"


def test_a_whole_pipeline_that_takes_no_step_callback_is_checked_at_its_schedulers_step():
    drawing = NoCallback()
    step, asked = gone_after(3)
    with pytest.raises(Cancelled):
        pytorch_server.text_to_image(drawing, checked_inputs({"prompt": "x", "steps": 50}, SHAPE), Runtime(GB), step)
    assert drawing.scheduler.stepped == 3 and "step" not in vars(drawing.scheduler)
    pytorch_server.text_to_image(drawing, checked_inputs({"prompt": "x", "steps": 5}, SHAPE), Runtime(GB), lambda: None)
    assert drawing.scheduler.stepped == 8


def test_a_scheduler_the_pipeline_copies_during_the_call_steps_itself_checked_too():
    """The library makes a clip's sound scheduler as a copy of its own (diffusers 0.43.0): a check
    put on the scheduler must not have the copy step the original."""
    drawing, checked = NoCallback(copies=True), []
    pytorch_server.text_to_image(drawing, checked_inputs({"prompt": "x", "steps": 4}, SHAPE), Runtime(GB),
                                 lambda: checked.append(1))
    assert drawing.scheduler.stepped == 4 and drawing.sound.stepped == 4, "each stepped itself"
    assert len(checked) == 8, "both checked"
    assert "step" not in vars(drawing.scheduler)
    loop = ModularLoop()
    import copy

    with pytorch_server._checked_steps(loop, lambda index, timestep: None):
        twin = copy.deepcopy(loop.scheduler)
        twin.step(None, 0, 0)
    assert (loop.scheduler.stepped, twin.stepped) == (0, 1) and left_as_it_was(loop)


@pytest.mark.parametrize("kind, steps", [(OlderCallback, 3), (NoCallback, 3), (PriorCalledBack, 10 + 3),
                                         (PriorUnheard, 10 + 3)],
                         ids=["older callback", "at its scheduler", "prior by its own callback", "prior at its scheduler"])
def test_every_step_the_rule_checks_is_checked_once_the_device_has_done_it(kind, steps):
    """D311 on every path of the rule, either stage: each check follows a wait for the work queued on
    the device, so a caller gone is seen at the step the device is at."""
    said = []
    runtime = Runtime(GB)
    runtime.finish_queued = lambda: said.append("waited")
    pytorch_server.text_to_image(kind(), checked_inputs({"prompt": "x", "steps": 3}, SHAPE), runtime,
                                 lambda: said.append("checked"))
    assert said == ["waited", "checked"] * steps, said


def test_a_checked_schedulers_step_keeps_its_signature_so_the_library_still_hands_it_the_generator():
    """The library reads a scheduler's `step` signature to decide whether to hand it the request's
    generator and `eta` (diffusers' `prepare_extra_step_kwargs`, a modular pipeline's
    `prepare_extra_kwargs`): a wrapped step showing `(*args, **kwargs)` would be handed neither, and a
    seeded picture would draw its noise from the process's own generator."""

    class Seeded(Scheduler):
        def step(self, model_output, timestep, sample, eta=0.0, generator=None, return_dict=True):
            self.given = generator
            return super().step(model_output, timestep, sample, return_dict)

    pipeline, checked = types.SimpleNamespace(scheduler=Seeded()), []
    with pytorch_server._checked_steps(pipeline, lambda index, timestep: checked.append(timestep)):
        taken = inspect.signature(pipeline.scheduler.step).parameters
        assert list(taken) == ["model_output", "timestep", "sample", "eta", "generator", "return_dict"]
        extra = {name: value for name, value in (("eta", 0.0), ("generator", "the request's")) if name in taken}
        pipeline.scheduler.step(None, 7, 0, **extra)
    assert pipeline.scheduler.given == "the request's" and checked == [7]
    assert "step" not in vars(pipeline.scheduler)


@pytest.mark.parametrize("kind", [PriorCalledBack, PriorUnheard], ids=["by its own callback", "at its prior scheduler"])
def test_the_first_stage_of_a_pipeline_of_two_is_checked_too(kind):
    drawing = kind()
    step, asked = gone_after(3)
    with pytest.raises(Cancelled):
        pytorch_server.text_to_image(drawing, checked_inputs({"prompt": "x", "steps": 20}, SHAPE), Runtime(GB), step)
    assert drawing.scheduler.stepped == 0, "stopped in the prior: the decoder never began"
    assert drawing.prior_scheduler.stepped <= 4 and "step" not in vars(drawing.prior_scheduler)


class PatchedSpeaker:
    """A speech model as its loader holds it: a decoder of patches the generation loop passes
    through once a patch, which calls back after none."""

    def __init__(self, patches=40):
        self.feat_decoder, self.patches, self.sample_rate = Denoiser(), patches, 16_000

    def build_prompt_cache(self, **kwargs):
        return {"sample": kwargs}

    def generate_with_prompt_cache(self, **kwargs):
        for _ in range(self.patches):
            self.feat_decoder(0)
        return Wave(), None, None


class Wave:
    """What the package hands back: a tensor, brought to the processor as numbers."""

    def squeeze(self, axis):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        import numpy

        return numpy.zeros(160, dtype="float32")


def test_speech_is_stopped_within_a_patch_when_its_caller_goes():
    model = PatchedSpeaker()
    speaker = pytorch_server.VoxCPM2Speech(model, types.SimpleNamespace(manual_seed=lambda seed: None))
    step, asked = gone_after(5)
    with pytest.raises(Cancelled):
        speaker.speak("hello", None, None, 7, step=step)
    assert model.feat_decoder.passes == 5 and model.feat_decoder.hooks == {}, "stopped before the sixth patch"
    samples, rate = speaker.speak("hello", None, None, 7, step=lambda: None)
    assert len(samples) == 160 and rate == 16_000 and model.feat_decoder.hooks == {}
    speaker.speak("hello", None, None, 7)
    assert model.feat_decoder.passes == 5 + 40 + 40


def test_a_speech_request_hands_its_step_check_to_the_speaking():
    seen = {}

    class Speaking:
        voices = {"default": {"seed": 1}}
        hebrew = None

        @staticmethod
        def watermark(samples, rate):
            return samples

        class model:  # noqa: N801 — the attribute the runner reads
            @staticmethod
            def speak(text, sample_path, sample_text, seed, step=None):
                seen["step"] = step
                raise Cancelled("the caller went")

    step = lambda: None  # noqa: E731
    with pytest.raises(Cancelled):
        pytorch_server.text_to_speech(Speaking, {"text": "hello"}, None, step)
    assert seen["step"] is step


# --- reference pictures (D242) ---


def a_picture(width=64, height=48, kind="PNG", mode="RGB", colour=(200, 30, 30)):
    import io

    from PIL import Image

    out = io.BytesIO()
    Image.new(mode, (width, height), colour).save(out, format=kind)
    return base64.b64encode(out.getvalue()).decode("ascii")


class ReferencePipeline(Pipeline):
    """A pipeline that draws from pictures too, under the name the library's take them by."""

    def __call__(self, prompt, num_inference_steps=30, width=1024, height=1024, guidance_scale=5.0,
                 negative_prompt=None, generator=None, callback_on_step_end=None, image=None):
        self.images = image
        return super().__call__(prompt, num_inference_steps, width, height, guidance_scale, negative_prompt,
                                generator, callback_on_step_end)


def reference_server(**settings):
    made, machine = server(**settings)

    def loader(entry, runtime):
        pipeline = machine.loader(entry, runtime)
        pipeline.__class__ = ReferencePipeline
        return pipeline

    made.loader = loader
    return made, machine


def test_reference_pictures_reach_the_pipeline_as_pictures_no_larger_than_a_megapixel():
    made, _ = reference_server()
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True, reference_pictures=True)))
    made.predict("a", {"prompt": "the same man, older", "width": 512, "height": 512,
                       "images": [a_picture(), a_picture(2048, 1024, "JPEG"), a_picture(40, 40, "WEBP", "RGBA", (0, 0, 0, 0))]},
                 never_gone)
    small, large, clear = made.builds["a"].pipeline.images
    assert (small.size, small.mode) == ((64, 48), "RGB"), "a small one is never scaled up"
    assert large.width * large.height <= pytorch_server.REFERENCE_PIXELS and large.width == 2 * large.height
    assert clear.mode == "RGB" and clear.getpixel((5, 5)) == (255, 255, 255), "what was clear is white"


def test_a_build_whose_pipeline_takes_no_pictures_refuses_them_in_words():
    made, machine = server()
    made.apply_plan(plan(a=entry("a", 10 * GB), b=entry("b", 10 * GB, pinned=True, reference_pictures=True)))
    with pytest.raises(BadInput, match="this build takes no reference pictures"):
        made.predict("a", {"prompt": "x", "images": [a_picture()]}, never_gone)
    assert "/models/a" not in machine.loaded, "said before the build is loaded"
    # A build on the list whose pipeline's call still takes none (another version of the library).
    with pytest.raises(BadInput, match="this build takes no reference pictures"):
        made.predict("b", {"prompt": "x", "width": 256, "height": 256, "images": [a_picture()]}, never_gone)
    drawing = pytorch_server.ModularDrawing(lambda **asked: [Picture()], {"prompt": None, "generator": None, "num_inference_steps": 16})
    with pytest.raises(BadInput, match="this build takes no reference pictures"):
        pytorch_server.text_to_image(drawing, checked_inputs({"prompt": "x", "images": [a_picture()]}, SHAPE),
                                     Runtime(GB), lambda: None)


def test_a_modular_pipeline_is_given_reference_pictures_under_its_own_name():
    asked = {}
    drawing = pytorch_server.ModularDrawing(lambda **given: asked.update(given) or [Picture()],
                                            {"prompt": None, "image": None, "generator": None, "num_inference_steps": 16})
    pytorch_server.text_to_image(drawing, checked_inputs({"prompt": "x", "images": [a_picture(), a_picture()]}, SHAPE),
                                 Runtime(GB), lambda: None)
    assert [p.size for p in asked["image"]] == [(64, 48), (64, 48)] and asked["prompt"] == "x"


@pytest.mark.parametrize(("images", "said"), [
    ("a picture", "list of 1 to 4 pictures"),
    ([], "list of 1 to 4 pictures"),
    (["x"] * 5, "list of 1 to 4 pictures"),
    ([7], "a picture as base64"),
    (["not base64 !"], "a picture as base64"),
    ([base64.b64encode(b"GIF89a" + b"\0" * 64).decode()], "PNG, JPEG or WebP"),
    ([base64.b64encode(b"<svg xmlns='http://www.w3.org/2000/svg'/>").decode()], "PNG, JPEG or WebP"),
    ([base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 64).decode()], "PNG, JPEG or WebP"),
    (["A" * (pytorch_server.PICTURE_BYTES * 4 // 3 + 8)], "at most 4 MB"),
])
def test_what_is_not_a_picture_is_refused_before_anything_is_loaded(images, said):
    made, machine = server()
    made.apply_plan(plan(a=entry("a", 10 * GB)))
    with pytest.raises(BadInput, match=said):
        made.predict("a", {"prompt": "x", "images": images}, never_gone)
    assert machine.loaded == [], "read before the build is loaded"


def test_a_picture_that_declares_more_pixels_than_are_read_is_refused_undecoded():
    import io

    from PIL import Image

    out = io.BytesIO()
    Image.new("L", (8000, 6000)).save(out, format="PNG")  # 48 megapixels in a few kilobytes
    with pytest.raises(BadInput, match="at most 16 megapixels"):
        checked_inputs({"prompt": "x", "images": [base64.b64encode(out.getvalue()).decode()]}, SHAPE)


def test_a_picture_far_longer_than_it_is_wide_is_refused_and_none_comes_out_over_a_megapixel():
    """Found in review: a 40,000,000x1 picture, a few kilobytes, was scaled to 6,476,344x1 — its
    one-pixel side cannot shrink — at over 2 GB held to do it."""
    import io

    from PIL import Image

    out = io.BytesIO()
    Image.new("1", (9000, 1000)).save(out, format="PNG")
    with pytest.raises(BadInput, match="no more than 8 times as long as it is wide"):
        checked_inputs({"prompt": "x", "images": [base64.b64encode(out.getvalue()).decode()]}, SHAPE)
    for size, kind in (((4000, 500), "PNG"), ((3999, 4001), "JPEG"), ((1024, 1025), "WEBP"), ((2896, 362), "PNG")):
        read = checked_inputs({"prompt": "x", "images": [a_picture(*size, kind)]}, SHAPE)["images"][0]
        assert read.width * read.height <= pytorch_server.REFERENCE_PIXELS, size
        assert abs(read.width / read.height - size[0] / size[1]) < 0.02, "its shape is kept"


def test_a_request_with_reference_pictures_is_counted_as_one_picture_of_all_its_pixels():
    """Within what was seen, the picture and its references together are a picture of that many
    pixels; past the largest seen, the picture alone and its references at the rate a request with
    references was seen to take, else a picture alone's (D252)."""
    sized = pytorch_server._sized_with
    seen = {1024 * 1024: 8 * GB}
    megapixel = 1024 * 1024
    assert sized(seen, 8 * GB, 512 * 512, 0) == 2 * GB, "no references: as before"
    assert sized(seen, 8 * GB, 512 * 512, 512 * 512) == 4 * GB, "two quarters of what was seen"
    assert sized(seen, 8 * GB, megapixel, megapixel) == 16 * GB, "none with references seen: at a picture's rate"
    assert sized({megapixel: 6 * GB}, 8 * GB, megapixel, megapixel) == 12 * GB, \
        "from what the sizes seen took, not the whole figure"
    assert sized(seen, 8 * GB, None, megapixel) == 16 * GB, "no size named: the largest seen, and the references"
    assert sized({}, 8 * GB, None, megapixel) == 16 * GB, "nothing seen: the whole figure is taken as a megapixel's"
    assert sized({}, 8 * GB, 512 * 512, 512 * 512) == 8 * GB, "nothing seen: never less than the picture alone"
    assert sized(seen, 8 * GB, 2 * megapixel, megapixel) == 24 * GB, \
        "a picture larger than any seen: never below all its pixels at the rate seen"
    # The 2026-12-04 edit on a 48 GB Mac: a megapixel and its megapixel reference took 9.5 GB, where
    # the picture alone took 8.3 — references cost far less than pictures drawn.
    flux = {megapixel: 8_288_239_616, 589824: 4_412_686_336, 262144: 1_348_714_496}
    edits = {2 * megapixel: 9_500_000_000}
    assert sized(flux, 10 * GB, megapixel, megapixel, edits) == 9_500_000_000, "as measured"
    two, three = (sized(flux, 10 * GB, megapixel, n * megapixel, edits) for n in (2, 3))
    assert round(two / GB, 1) == 17.8 and round(three / GB, 1) == 22.5, "the picture, and each reference at 4.75 GB"
    assert sized(flux, 10 * GB, megapixel, megapixel) == 16_576_479_232, "none measured yet: at a picture's rate"
    # A size measured mostly of references never counts a larger picture below what it alone took,
    # and more references on the same picture are never counted lower.
    mixed = {512 * 512 + 4 * megapixel: 6 * GB}
    assert sized(seen, 10 * GB, megapixel, 4 * megapixel, mixed) > 13 * GB
    for pixels in (512 * 512, megapixel, 2 * megapixel):
        counted = [sized(seen, 10 * GB, pixels, n * megapixel, mixed) for n in range(1, 6)]
        assert counted == sorted(counted)
    assert sized(seen, 10 * GB, megapixel, 4 * megapixel, mixed) >= sized(seen, 10 * GB, 512 * 512, 4 * megapixel, mixed)


def test_past_the_largest_size_seen_references_count_at_what_they_took_beyond_their_picture():
    """Found when a 1024² picture drawn from a 1024² reference was counted at 13.4 GB (2026-12-05):
    its 2,097,152 pixels were 5% past the largest request with references measured (9.7 GB), and its
    picture alone with its reference at a whole request's rate counted what drawing costs twice.
    Measured with the picture's pixels apart, a reference is counted at what references took
    beyond their picture (D261)."""
    sized = pytorch_server._sized_with
    megapixel = 1024 * 1024
    flux = {megapixel: 8_313_405_440, 589824: 4_412_686_336, 262144: 1_348_714_496}
    whole = 10_025_368_640
    totals = {1_990_656: 9_734_586_368}
    assert round(sized(flux, whole, megapixel, megapixel, totals) / 1e9, 2) == 13.44, "none measured apart: as D252"
    splits = {(995_328, 786_432): 9_400_000_000}
    counted = sized(flux, whole, megapixel, megapixel, totals, splits)
    assert round(counted / 1e9, 2) == 10.33 and counted >= totals[1_990_656], \
        "never below a smaller request with references"
    assert sized(flux, whole, 995_328, 995_328, totals, splits) == totals[1_990_656], "within what was seen: as before"
    assert sized(flux, whole, megapixel, megapixel, totals, {(megapixel, 10): 1}) >= sized(flux, whole, megapixel, 0), \
        "a picture that took less with references than alone counts them at nothing, never below the picture"
    # A request measured mostly of references counts them at their own rate, never at nothing: 6 GB
    # for a quarter megapixel (2 GB alone) and four of references is 1 GB a reference megapixel.
    seen = {megapixel: 8 * GB}
    mixed_total, mixed_split = {512 * 512 + 4 * megapixel: 6 * GB}, {(512 * 512, 4 * megapixel): 6 * GB}
    assert sized(seen, 10 * GB, megapixel, 4 * megapixel, mixed_total, mixed_split) == 12 * GB
    for pixels in (512 * 512, megapixel, 2 * megapixel):
        counted_by = [sized(seen, 10 * GB, pixels, n * megapixel, mixed_total, mixed_split) for n in range(1, 6)]
        assert counted_by == sorted(counted_by), "more references are never counted lower"
    assert sized(seen, 10 * GB, megapixel, 4 * megapixel, mixed_total, mixed_split) >= \
        sized(seen, 10 * GB, 512 * 512, 4 * megapixel, mixed_total, mixed_split), "nor a larger picture"
    # Found in review: a split whose picture's size alone was never measured says nothing of what its
    # references took (the whole figure stands in for it), and a light one says too little of many.
    assert sized({}, 12 * GB, megapixel, 4 * megapixel, {2 * megapixel: 12 * GB}, {(megapixel, megapixel): 12 * GB}) == \
        sized({}, 12 * GB, megapixel, 4 * megapixel, {2 * megapixel: 12 * GB}), "not covered: as D252"
    covered = {megapixel: 10 * GB}
    wide = {(3 * megapixel // 2, megapixel // 2): 12 * GB}
    assert sized(covered, 12 * GB, megapixel, 4 * megapixel, {2 * megapixel: 12 * GB}, wide) == \
        sized(covered, 12 * GB, megapixel, 4 * megapixel, {2 * megapixel: 12 * GB})
    light = {(megapixel, 4096): 4 * GB}
    assert sized({megapixel: 4 * GB}, 4 * GB, megapixel, 8 * megapixel, {megapixel + 4096: 4 * GB}, light) == \
        sized({megapixel: 4 * GB}, 4 * GB, megapixel, 8 * megapixel, {megapixel + 4096: 4 * GB}), "past its reach: as D252"
    assert sized(flux, whole, megapixel, 2 * 786_432, totals, splits) < sized(flux, whole, megapixel, 2 * 786_432, totals)
    assert sized(flux, whole, megapixel, 2 * 786_432 + 16, totals, splits) == \
        sized(flux, whole, megapixel, 2 * 786_432 + 16, totals), "twice its references' pixels, and no further"
    # Found in the second review: one reference pixel more is never counted lower — past the reach,
    # where the measured rate is above D252's, nor past the sizes seen into D252's count.
    cheap, costly = {megapixel: 2 * GB}, {(megapixel, megapixel // 4): 4 * GB}
    at, past = (sized(cheap, 6 * GB, megapixel, r, {5 * megapixel // 4: 4 * GB}, costly)
                for r in (megapixel // 2, megapixel // 2 + 1))
    assert past >= at
    seen_three = {megapixel: 4 * GB, 5 * megapixel // 2: 10 * GB, 7 * megapixel // 2: 14 * GB}
    within, beyond = (sized(seen_three, 14 * GB, 128 * 1024, r, {3 * megapixel: 21 * GB // 2},
                            {(2 * megapixel, megapixel): 21 * GB // 2}) for r in (27 * megapixel // 8, 7 * megapixel // 2))
    assert beyond >= within


def test_what_a_request_with_references_took_is_kept_by_its_picture_and_references_apart(tmp_path):
    """D261: kept across a restart beside the total, for the same build only; entries not of the
    file's shape are left out."""
    plan_path = str(tmp_path / "pytorch-plan.json")
    planned = plan(a=entry("a", 15 * GB, pinned=True, size=7 * GB, grows=8 * GB, scales=True, reference_pictures=True))
    made, _ = reference_server(available=60 * GB, reserve=8 * GB, plan_path=plan_path)
    made.apply_plan(planned)
    made.predict("a", BIG, never_gone)
    made.predict("a", {**BIG, "images": [a_picture(1024, 1024)]}, never_gone)
    megapixel = 1024 * 1024
    assert made.builds["a"].by_split == {(megapixel, megapixel): 8 * GB}
    kept = json.loads((tmp_path / "pytorch-plan.json.sizes.json").read_text())["builds"]["a"]
    assert kept["by_split"] == {f"{megapixel}+{megapixel}": 8 * GB}
    again, _ = reference_server(available=60 * GB, reserve=8 * GB, plan_path=plan_path)
    again.apply_plan(planned)
    assert again.builds["a"].by_split == {(megapixel, megapixel): 8 * GB}
    nameless = {"prompt": "x", "steps": 2, "images": [a_picture(512, 512)]}
    made.predict("a", nameless, never_gone)
    assert made.builds["a"].by_split == {(megapixel, megapixel): 8 * GB}, \
        "a request that names no size is not kept apart: its picture's size is a guess (found in review)"
    assert pytorch_server._kept_by_split({"1+2": 3, "x+2": 3, "1+": 3, "+2": 3, "0+2": 3, "1+2+3": 3, "4+5": "6",
                                          7: 8, "\u0661+2": 3}) == {(1, 2): 3}


def test_a_refusal_for_memory_carries_its_figures():
    made, machine = reference_server(available=40 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=8 * GB, scales=True,
                                 reference_pictures=True)))
    made.predict("a", BIG, never_gone)
    machine.free = 18 * GB
    with pytest.raises(DoesNotFit) as refused:
        made.predict("a", {**BIG, "images": [a_picture(768, 576)]}, never_gone)
    figures = refused.value.figures
    assert set(figures) == {"need_bytes", "available_bytes", "reserve_bytes", "kept_bytes"}
    assert figures["reserve_bytes"] == 8 * GB and all(type(v) is int for v in figures.values())
    assert figures["need_bytes"] > figures["available_bytes"] - figures["reserve_bytes"] - figures["kept_bytes"]


def test_a_request_with_reference_pictures_that_does_not_fit_is_refused_and_measures_nothing():
    made, machine = reference_server(available=40 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=8 * GB, scales=True,
                                 reference_pictures=True)))
    made.predict("a", BIG, never_gone)
    assert made.builds["a"].by_pixels == {1024 * 1024: 8 * GB}
    machine.free = 18 * GB  # 10 GB beyond the reserve
    with pytest.raises(DoesNotFit, match=r"needs 11.4 GB .* with its reference pictures \(0.44 megapixels\)"):
        made.predict("a", {**BIG, "images": [a_picture(768, 576)]}, never_gone)
    made.predict("a", {"prompt": "x", "steps": 2, "width": 512, "height": 512, "images": [a_picture(512, 512)]}, never_gone)
    build = made.builds["a"]
    assert build.by_pixels == {1024 * 1024: 8 * GB}, "drawn beside pictures: not what its size takes"
    assert list(build.by_total) == [2 * 512 * 512], "kept apart, by the pixels of both"


def test_what_a_request_with_references_took_is_what_the_next_one_of_that_size_is_counted_at():
    """Past the largest size seen the first is counted at a picture's rate; once one ran, what it took is
    what the next of as many pixels is counted at — and a picture alone is counted as before."""
    made, machine = reference_server(available=60 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=8 * GB, scales=True,
                                 reference_pictures=True)))
    made.predict("a", BIG, never_gone)
    build = made.builds["a"]
    with_one = {**BIG, "images": [a_picture(1024, 1024)]}
    assert build.working_with(1024 * 1024, 1024 * 1024) == 16 * GB
    made.predict("a", with_one, never_gone)
    assert build.by_total == {2 * 1024 * 1024: 8 * GB}, "the stand-in takes by the picture drawn alone"
    assert build.working_with(1024 * 1024, 1024 * 1024) == 8 * GB
    assert build.working_with(512 * 512, 512 * 512) == 4 * GB and build.working_for(1024 * 1024) == 8 * GB
    assert build.by_pixels == {1024 * 1024: 8 * GB}


def test_what_a_request_with_references_took_is_kept_across_a_restart_for_the_same_build_only(tmp_path):
    """Found when an edit was refused after the server restarted (2026-12-05): what the last such
    edit took was known only for that run, and the first edit after a restart, counted from the
    picture alone, could not run to be measured again (D252)."""
    plan_path = str(tmp_path / "pytorch-plan.json")
    # The plan's figure as the pool says it once measured: 7 GB held and 8 GB a request takes.
    planned = plan(a=entry("a", 15 * GB, pinned=True, size=7 * GB, grows=8 * GB, scales=True, reference_pictures=True))
    made, _ = reference_server(available=60 * GB, reserve=8 * GB, plan_path=plan_path)
    made.apply_plan(planned)
    made.predict("a", BIG, never_gone)
    made.predict("a", {**BIG, "images": [a_picture(1024, 1024)]}, never_gone)
    kept = json.loads((tmp_path / "pytorch-plan.json.sizes.json").read_text())["builds"]["a"]
    assert kept["by_total"] == {str(2 * 1024 * 1024): 8 * GB} and kept["by_pixels"] == {str(1024 * 1024): 8 * GB}

    again, machine = reference_server(available=60 * GB, reserve=8 * GB, plan_path=plan_path)
    again.apply_plan(planned)
    assert again.builds["a"].by_total == {2 * 1024 * 1024: 8 * GB}
    assert again.builds["a"].working_with(1024 * 1024, 1024 * 1024) == 8 * GB, "what it took, not 16 GB scaled up"
    again.builds["a"].by_total, splits, again.builds["a"].by_split = {}, again.builds["a"].by_split, {}
    assert again.builds["a"].working_with(1024 * 1024, 1024 * 1024) == 16 * GB
    again.builds["a"].by_total, again.builds["a"].by_split = {2 * 1024 * 1024: 8 * GB}, splits
    machine.free = 18 * GB  # 10 GB beyond the reserve: the 16 GB scaled up would not fit, the 8 GB measured does
    again.predict("a", {**BIG, "images": [a_picture(1024, 1024)]}, never_gone)

    other, _ = reference_server(available=60 * GB, reserve=8 * GB, plan_path=plan_path)
    other.apply_plan(plan(a=entry("a", 15 * GB, pinned=True, size=7 * GB, grows=8 * GB, scales=True,
                                  reference_pictures=True, dtype="bfloat16")))
    assert other.builds["a"].by_total == {}, "another build under the same name starts with nothing known"
    assert Server._known_totals({"a": {"build": pytorch_server._identity(other.builds["a"].entry), "by_total": {"2097152": "8 GB", "x": 1}}},
                                "a", other.builds["a"].entry) == {}, "entries not of the file's shape are left out"


def test_the_servers_body_limit_holds_the_pictures_a_request_may_send():
    shape = SHAPE["images"]
    assert shape == {"type": "pictures", "max": 4, "max_bytes": pytorch_server.PICTURE_BYTES}
    assert pytorch_server.MAX_BODY > shape["max"] * (shape["max_bytes"] * 4 // 3 + 4) + 64 * 1024


def test_an_edit_that_names_no_size_is_counted_the_same_after_it_ran_as_before():
    """Found in review: it raised the build's whole figure and was then counted by the square of
    that — 32 GB before it ran, 48 GB after, refused right after it had succeeded (D242). Counted as
    the picture and its references beside it (D252), it is 16 GB before and 8 GB, as measured, after."""
    made, machine = reference_server(available=60 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=8 * GB, scales=True,
                                 reference_pictures=True)))
    made.predict("a", BIG, never_gone)
    build = made.builds["a"]
    nameless = {"prompt": "x", "steps": 2, "images": [a_picture(1024, 1024)]}
    megapixel = 1024 * 1024
    assert build.working_with(megapixel, megapixel) == 16 * GB
    made.predict("a", nameless, never_gone)
    assert build.by_total == {2 * megapixel: 8 * GB}, "kept as the largest picture seen and its references"
    assert build.working_with(megapixel, megapixel) == 8 * GB and build.working_for(None) == 8 * GB
    unguided = {**nameless, "guidance": 1.0, "images": [a_picture(1024, 1024), a_picture(1024, 1024)]}
    before = build.peak
    made.predict("a", unguided, never_gone)
    assert build.peak == before and list(build.by_total) == [2 * megapixel], "unguided: kept nowhere, raises nothing"


def test_figures_kept_before_the_task_took_pictures_are_still_read():
    """Found in the live check: the new input changed every build's digest, so a machine forgot
    what it had measured — and one that fits a build only by those figures could not load it."""
    now = entry("a", 10 * GB, reference_pictures=True)
    del now["size"]  # this file's own stand-in for what a build takes: never in an agent's plan
    before = {k: v for k, v in now.items() if k != "reference_pictures"}
    before["inputs"] = {k: v for k, v in SHAPE.items() if k != "images"}
    old_digest = hashlib.sha256(json.dumps({k: v for k, v in before.items() if k not in ("pinned", "memory_bytes")},
                                           sort_keys=True, default=str).encode()).hexdigest()
    kept = {"a": {"build": old_digest, "by_pixels": {str(1024 * 1024): 8 * GB}, "held": 21 * GB, "load": 22 * GB}}
    assert Server._known_sizes(kept, "a", now) == ({1024 * 1024: 8 * GB}, 21 * GB, 22 * GB)
    assert Server._known_sizes(kept, "a", {**now, "answers": ANSWERS}) == ({1024 * 1024: 8 * GB}, 21 * GB, 22 * GB)
    assert pytorch_server._identity(now) == pytorch_server._identity({**now, "inputs": {}, "reference_pictures": False})
    # Found in the next live check: a field the plan gained (`answers`) changed the digest again.
    assert pytorch_server._identity(now) == pytorch_server._identity({**now, "answers": ANSWERS, "a_later_field": 1})
    assert pytorch_server._identity(now) != pytorch_server._identity({**now, "modular": {"blocks": "B", "drop": [], "components": {}}})
    other = {**now, "dtype": "bfloat16"}
    assert Server._known_sizes(kept, "a", other) == ({}, 0, 0), "another build's figures are not this one's"


# --- a build that also answers in words (D243) ---

ANSWERS = {"model": "text_encoder", "processor": "tokenizer",
           "inputs": pytorch_builds.tasks()["text-to-image"]["answers"]["inputs"]}


class Tokens(list):
    """Token ids, as the libraries hand them: indexable, with a shape."""

    @property
    def shape(self):
        return (1, len(self[0]))


class Processor:
    def __init__(self):
        self.templated = []

    def apply_chat_template(self, messages, **how):
        self.templated.append((messages, how))
        return {"input_ids": Tokens([[1, 2, 3, 4, 5]])}

    def decode(self, tokens, skip_special_tokens):
        assert skip_special_tokens is True
        return f"  words for {len(tokens)} tokens  "


class Reader:
    device = "mps"

    def __init__(self):
        self.generated = []

    def generate(self, input_ids, max_new_tokens, do_sample, stopping_criteria):
        self.generated.append({"max_new_tokens": max_new_tokens, "do_sample": do_sample})
        new = []
        for token in range(min(max_new_tokens, 6)):
            new.append(100 + token)
            if any(stop(None, None) for stop in stopping_criteria):
                break
        return [input_ids[0] + new]


def answering_server(**settings):
    made, machine = server(**settings)

    def loader(entry, runtime):
        pipeline = machine.loader(entry, runtime)
        pipeline.components = {"text_encoder": Reader(), "tokenizer": Processor()}
        return pipeline

    made.loader = loader
    return made, machine


def conversation(*pictures, words="What is on this cover?"):
    return {"messages": [{"role": "system", "content": "Be brief."},
                         {"role": "user", "content": words, **({"images": list(pictures)} if pictures else {})}]}


def test_a_build_answers_in_words_from_its_own_component_about_the_pictures_it_is_shown():
    made, _ = answering_server()
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True, answers=ANSWERS)))
    outputs = made.predict("a", {**conversation(a_picture(2048, 1024, "JPEG")), "max_tokens": 4}, never_gone, "answer")
    assert outputs["text"] == "words for 4 tokens" and outputs["stopped"] == "length"
    assert (outputs["prompt_tokens"], outputs["completion_tokens"]) == (5, 4)
    drawing = made.builds["a"].pipeline
    messages, how = drawing.components["tokenizer"].templated[-1]
    assert how == {"add_generation_prompt": True, "tokenize": True, "return_dict": True, "return_tensors": "pt"}
    assert messages[0] == {"role": "system", "content": [{"type": "text", "text": "Be brief."}]}
    shown, said = messages[1]["content"]
    assert shown["type"] == "image" and shown["image"].width * shown["image"].height <= pytorch_server.REFERENCE_PIXELS
    assert said == {"type": "text", "text": "What is on this cover?"}
    assert drawing.components["text_encoder"].generated == [{"max_new_tokens": 4, "do_sample": False}], "never sampled"
    assert drawing.calls[-1]["steps"] == 1, "and it drew nothing for it but its warm-up"
    whole = made.predict("a", conversation(), never_gone, "answer")
    assert whole["stopped"] == "stop" and drawing.components["text_encoder"].generated[-1]["max_new_tokens"] == pytorch_server.ANSWER_TOKENS


def test_a_build_with_no_answering_component_refuses_before_it_is_loaded():
    made, machine = server()
    made.apply_plan(plan(a=entry("a", 10 * GB)))
    with pytest.raises(BadInput, match="this build answers no questions in words"):
        made.predict("a", conversation(), never_gone, "answer")
    assert machine.loaded == []
    with pytest.raises(BadInput, match="`ask` is left out"):
        made.predict("a", {"prompt": "x"}, never_gone, "summarise")


@pytest.mark.parametrize(("inputs", "said"), [
    ({"messages": []}, "list of 1 to 32 messages"),
    ({"messages": "hello"}, "list of 1 to 32 messages"),
    ({"messages": [{"role": "tool", "content": "x"}]}, "role: system, user or assistant"),
    ({"messages": [{"role": "user", "content": ["x"]}]}, "content: text"),
    ({"messages": [{"role": "user", "content": "x", "name": "n"}]}, "role: system, user or assistant"),
    ({"messages": [{"role": "assistant", "content": "x", "images": ["aGk="]}, {"role": "user", "content": "y"}]}, "a user message's list of pictures"),
    ({"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]}, "ends with the user's message"),
    ({"messages": [{"role": "user", "content": "x" * 16001}]}, "at most 16000 characters and 16 pictures"),
    ({"messages": [{"role": "user", "content": "x", "images": ["not a picture"]}]}, "picture as base64"),
    ({"messages": [{"role": "user", "content": "x"}], "max_tokens": 5000}, "max_tokens is from 1 to 2048"),
    ({"messages": [{"role": "user", "content": "x"}], "prompt": "y"}, "inputs this task does not take: prompt"),
    ({"prompt": "y"}, "inputs this task does not take: prompt"),
])
def test_a_conversation_outside_the_shape_is_refused_in_words(inputs, said):
    made, _ = answering_server()
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True, answers=ANSWERS)))
    with pytest.raises(BadInput, match=said):
        made.predict("a", inputs, never_gone, "answer")


def test_an_answer_is_counted_as_a_picture_of_what_it_is_shown_and_measures_nothing():
    made, machine = answering_server(available=40 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=8 * GB, scales=True, answers=ANSWERS)))
    made.predict("a", BIG, never_gone)
    build = made.builds["a"]
    figure = (dict(build.by_pixels), build.peak)
    machine.free = 10 * GB  # 2 GB beyond the reserve
    with pytest.raises(DoesNotFit, match=r"needs 8.0 GB"):
        made.predict("a", conversation(a_picture(1024, 1024)), never_gone, "answer")
    made.predict("a", conversation(a_picture(256, 256)), never_gone, "answer")   # a sixteenth: 0.5 GB
    made.predict("a", conversation(), never_gone, "answer")
    assert (dict(build.by_pixels), build.peak) == figure and build.by_total == {}


def test_a_videos_frames_are_shown_as_they_are_and_large_pictures_are_held_together_to_four_of_a_megapixel():
    """D249: up to 16 pictures in an answer, their pixels together within four of 1 MP — a clip's
    frames pass as they are; many large pictures are scaled down alike, their shapes kept."""
    made, _ = answering_server()
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True, answers=ANSWERS)))
    frames = [a_picture(448, 252, "JPEG") for _ in range(16)]
    made.predict("a", conversation(*frames), never_gone, "answer")
    messages, _ = made.builds["a"].pipeline.components["tokenizer"].templated[-1]
    shown = [part["image"] for part in messages[1]["content"] if part["type"] == "image"]
    assert [p.size for p in shown] == [(448, 252)] * 16, "frames well within the bound are not touched"
    with pytest.raises(BadInput, match="16 pictures in all"):
        made.predict("a", conversation(*frames, frames[0]), never_gone, "answer")

    large = [a_picture(2048, 1024) for _ in range(8)]
    made.predict("a", conversation(*large[:4], words="first"), never_gone, "answer")
    made.predict("a", {"messages": [{"role": "user", "content": "a", "images": large[:4]},
                                    {"role": "assistant", "content": "b"},
                                    {"role": "user", "content": "c", "images": large[4:]}]}, never_gone, "answer")
    messages, _ = made.builds["a"].pipeline.components["tokenizer"].templated[-1]
    shown = [part["image"] for m in messages for part in m["content"] if part["type"] == "image"]
    assert len(shown) == 8 and sum(p.width * p.height for p in shown) <= 4 * pytorch_server.REFERENCE_PIXELS
    assert len({p.size for p in shown}) == 1 and abs(shown[0].width / shown[0].height - 2) < 0.02, "alike, shapes kept"
    # Counted on the grid a pipeline pads each picture to: sixteen awkward sizes, held all the same.
    awkward = [a_picture(1000, 1000 - 7 * n) for n in range(16)]
    made.predict("a", conversation(*awkward), never_gone, "answer")
    messages, _ = made.builds["a"].pipeline.components["tokenizer"].templated[-1]
    shown = [part["image"] for part in messages[1]["content"] if part["type"] == "image"]
    assert pytorch_server.reference_pixels(shown) <= 4 * pytorch_server.REFERENCE_PIXELS


def test_sixteen_pictures_are_never_counted_above_four_large_ones():
    """D249 widens the count of pictures, not what an answer may be counted at: whatever is shown is
    held to four of 1 MP, and a request past the largest one measured is counted at the build's
    figure (D233) — the Mac's live check is what says that figure holds for reading them."""
    made, machine = answering_server(available=60 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=8 * GB, scales=True, answers=ANSWERS)))
    made.predict("a", BIG, never_gone)
    shown = {"four large": [a_picture(1024, 1024) for _ in range(4)],
             "sixteen large": [a_picture(1024, 1024) for _ in range(16)],
             "a clip's sixteen frames": [a_picture(448, 252, "JPEG") for _ in range(16)]}
    machine.free = 16 * GB - 1
    for pictures in shown.values():
        with pytest.raises(DoesNotFit, match=r"needs 8.0 GB"):
            made.predict("a", conversation(*pictures), never_gone, "answer")
    machine.free = 16 * GB
    for pictures in shown.values():
        made.predict("a", conversation(*pictures), never_gone, "answer")


def test_an_answer_stops_when_its_caller_goes():
    made, _ = answering_server()
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True, answers=ANSWERS)))
    gone = iter([False] * 3 + [True] * 50)
    with pytest.raises(Cancelled, match="the caller went"):
        made.predict("a", {**conversation(), "max_tokens": 6}, lambda: next(gone), "answer")


def test_a_plan_that_names_its_answering_component_by_a_path_is_refused():
    made, _ = server()
    made.apply_plan(plan(a=entry("a", 10 * GB, answers={**ANSWERS, "model": "../text_encoder"})))
    assert "a" not in made.builds or made.builds["a"].fault


def test_the_server_answers_a_request_that_asks_for_words(tmp_path):
    made, _ = answering_server()
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True, answers=ANSWERS)))
    http_server = pytorch_server.serve(made, 0)
    threading.Thread(target=http_server.serve_forever, daemon=True).start()
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{http_server.server_address[1]}") as http:
            answer = http.post("/v1/predict", json={"model": "a", "ask": "answer", "inputs": conversation()})
            assert answer.status_code == 200 and answer.json()["outputs"]["text"].startswith("words for")
            refused = http.post("/v1/predict", json={"model": "a", "ask": "draw", "inputs": conversation()})
            assert refused.status_code == 400 and refused.json()["error"]["type"] == "bad_input"
    finally:
        http_server.shutdown()


def test_a_long_conversation_is_counted_as_the_many_tokens_it_is_and_one_too_long_is_refused():
    """Found in review: a conversation with no picture was counted as a 256x256 drawing however
    long it was."""
    made, machine = answering_server(available=40 * GB, reserve=8 * GB)
    made.apply_plan(plan(a=entry("a", 7 * GB, pinned=True, size=7 * GB, grows=8 * GB, scales=True, answers=ANSWERS)))
    made.predict("a", BIG, never_gone)
    machine.free = 12 * GB  # 4 GB beyond the reserve
    made.predict("a", {**conversation(words="hi"), "max_tokens": 64}, never_gone, "answer")
    with pytest.raises(DoesNotFit):
        made.predict("a", {**conversation(words="x" * 12000), "max_tokens": 2048}, never_gone, "answer")
    machine.free = 40 * GB

    class Long(Processor):
        def apply_chat_template(self, messages, **how):
            return {"input_ids": Tokens([[1] * (pytorch_server.ANSWER_PROMPT_TOKENS + 1)])}

    made.builds["a"].pipeline.components["tokenizer"] = Long()
    with pytest.raises(BadInput, match="this build answers one of 8192 at most"):
        made.predict("a", conversation(), never_gone, "answer")

    class Refusing(Processor):
        def apply_chat_template(self, messages, **how):
            raise ValueError("System message must be at the beginning.")

    made.builds["a"].pipeline.components["tokenizer"] = Refusing()
    with pytest.raises(BadInput, match="chat template does not take the conversation"):
        made.predict("a", conversation(), never_gone, "answer")


def test_no_picture_is_decoded_before_every_message_is_held_to_its_shape(monkeypatch):
    decoded = []
    monkeypatch.setattr(pytorch_server, "read_picture", lambda *a: decoded.append(1) or object())
    with pytest.raises(BadInput, match="ends with the user's message"):
        pytorch_server.read_messages([{"role": "user", "content": "x", "images": ["aGk="]}, {"role": "assistant", "content": "y"}],
                                     "messages", ANSWERS["inputs"]["messages"])
    assert decoded == []


def test_an_answer_that_ends_itself_on_the_limit_is_not_said_to_be_cut():
    made, _ = answering_server()
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True, answers=ANSWERS)))
    made.predict("a", conversation(), never_gone, "answer")
    reader = made.builds["a"].pipeline.components["text_encoder"]
    reader.generation_config = types.SimpleNamespace(eos_token_id=[103, 999])
    assert made.predict("a", {**conversation(), "max_tokens": 4}, never_gone, "answer")["stopped"] == "stop"
    assert made.predict("a", {**conversation(), "max_tokens": 3}, never_gone, "answer")["stopped"] == "length"


def test_the_server_counts_a_request_in_a_build_set_aside_by_a_new_plan():
    """From review (D281): a newer agent's plan with a changed entry sets the running build aside
    for a fresh one; the request still in the old one is counted, so the agent does not take the
    server for idle and stop it under a clip."""
    made, machine = server()
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True)))
    build = made.builds["a"]
    build.busy += 1  # a clip running in it
    made.apply_plan(plan(a=entry("a", 10 * GB, pinned=True, deadline_s=1800)))
    said = made.describe()
    assert [row["busy"] for row in said["data"]] == [0] and build in made._retiring
    assert said["busy"] == 1
    build.busy -= 1
    assert made.describe()["busy"] == 0


def test_an_8_bit_model_is_read_only_from_the_files_diffusers_would_read(tmp_path):
    """Its index's shards, or its one file — a variant's shards beside them are never read, so their
    full-precision tensors cannot take an 8-bit layer's place (D292)."""
    folder = tmp_path / "transformer"
    folder.mkdir()
    for name in ("m-00001-of-00002.safetensors", "m-00002-of-00002.safetensors", "m-00001-of-00002.fp16.safetensors"):
        (folder / name).write_bytes(b"")
    index = folder / "diffusion_pytorch_model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"a.weight": "m-00002-of-00002.safetensors",
                                                "b.weight": "m-00001-of-00002.safetensors"}}))
    assert pytorch_server.diffusers_weight_files(str(folder)) == \
        ["m-00001-of-00002.safetensors", "m-00002-of-00002.safetensors"]
    for named in ({"a.weight": "absent.safetensors"}, {"a.weight": "../m-00001-of-00002.safetensors"}):
        index.write_text(json.dumps({"weight_map": named}))
        with pytest.raises(pytorch_server.ModelFault, match="names a file it does not hold"):
            pytorch_server.diffusers_weight_files(str(folder))
    index.write_text("{}")
    with pytest.raises(pytorch_server.ModelFault, match="names no shards"):
        pytorch_server.diffusers_weight_files(str(folder))
    index.unlink()
    with pytest.raises(pytorch_server.ModelFault, match="holds neither"):
        pytorch_server.diffusers_weight_files(str(folder))
    (folder / "diffusion_pytorch_model.safetensors").write_bytes(b"")
    assert pytorch_server.diffusers_weight_files(str(folder)) == ["diffusion_pytorch_model.safetensors"]
