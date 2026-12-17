"""A clip from words or a picture, on the pool's own `pytorch` server (S25 stage 2; D262 to D264).

The pipeline is a stand-in for diffusers' Wan pipelines: it draws a few small frames, calls back
after each step as Wan's pipelines do, and hands its frames back as Wan does (`output_type="np"`).
Everything after it is the real server's — its input bounds, its deadline, its memory count and
the run-alone rule, its stream of step events, its cancelling — and the frames are encoded by PyAV
for real and read back. The last tests run the real server behind a pool, through the stage-1 job
runner. No model, no GPU, no network.
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
import socket
import threading
import time
import types

import httpx
import pytest
import test_video_jobs as stage_one
from fakes.harness import APP_KEY, EngineSpec, pool_harness
from gpm_agent import pytorch_builds, pytorch_server
from gpm_agent.pytorch_server import BadInput, Cancelled, DeadlinePassed, DoesNotFit, Server
from gpm_server.config import VideoJobsConfig
from gpm_server.router import videos

av = pytest.importorskip("av")
numpy = pytest.importorskip("numpy")
PIL_Image = pytest.importorskip("PIL.Image")

GB = 10**9
TASK = pytorch_builds.tasks()["text-to-video"]
SHAPE = TASK["predict"]["inputs"]
PICTURE_SHAPE = pytorch_builds.tasks()["text-to-image"]["predict"]["inputs"]
CLASSES = {"pipelines": TASK["pipelines"], **TASK["classes"]}


def wan_frames(count: int) -> int:
    """The frames a clip's pipeline makes for a count asked, as diffusers 0.43.0's Wan and Kandinsky 6
    pipelines round it: to one more than a multiple of four, `count // 4 * 4 + 1` — one more than
    asked where the count is a multiple of four (8 asked, 9 made), fewer where it is two or three past
    one (11 asked, 9 made)."""
    return count // 4 * 4 + 1


class FakeWan:
    """A Wan text-to-video pipeline that draws small frames: one colour a frame, so a clip read back
    can be told apart; it calls back after every step and takes, while it runs, what a test says a
    clip of its size takes on the GPU (Metal's cache, until the server releases it)."""

    def __init__(self, runtime, takes=0, step_delay_s=0.0):
        self.runtime, self.takes, self.step_delay_s = runtime, takes, step_delay_s
        self.calls: list[dict] = []
        self.steps_done = 0
        #: Set by a test to hold the pipeline inside its first step, until let go.
        self.hold: threading.Event | None = None
        self.inside = threading.Event()

    def __call__(self, prompt=None, negative_prompt=None, num_inference_steps=50, width=832, height=480, num_frames=81,
                 guidance_scale=5.0, generator=None, callback_on_step_end=None, output_type="np"):
        self.calls.append({"prompt": prompt, "negative_prompt": negative_prompt, "steps": num_inference_steps,
                           "width": width, "height": height, "frames": num_frames, "guidance": guidance_scale,
                           "output_type": output_type})
        if num_frames > 1:  # a clip past the warm-up's one frame takes what the test says
            self.runtime.allocated_now += self.takes
            self.runtime.cache += self.takes
        for index in range(num_inference_steps):
            if index == 0 and self.hold is not None:
                self.inside.set()
                self.hold.wait(10)
            time.sleep(self.step_delay_s)
            if callback_on_step_end is not None:
                callback_on_step_end(self, index, 1000 - index, {"latents": None})
            self.steps_done += 1
        made = wan_frames(num_frames)
        shades = numpy.linspace(0.1, 0.9, made, dtype=numpy.float32)
        frames = numpy.ones((1, made, height, width, 3), dtype=numpy.float32) * shades[None, :, None, None, None]
        return types.SimpleNamespace(frames=frames)


class FakeWanFromPicture(FakeWan):
    """Wan's picture-to-video pipeline: it takes the picture a clip starts from."""

    def __call__(self, image, prompt=None, negative_prompt=None, num_inference_steps=50, width=832, height=480,
                 num_frames=81, guidance_scale=5.0, generator=None, callback_on_step_end=None, output_type="np"):
        self.pictures = getattr(self, "pictures", []) + [image]
        return super().__call__(prompt, negative_prompt, num_inference_steps, width, height, num_frames,
                                guidance_scale, generator, callback_on_step_end, output_type)


class FakeWanWhole(FakeWan):
    """Wan's text-to-video pipeline loaded whole: it encodes its own prompts too, and draws from
    embeddings where it is handed them, as diffusers' does."""

    def encode_prompt(self, prompt, negative_prompt=None, do_classifier_free_guidance=True, max_sequence_length=226):
        self.encoded = getattr(self, "encoded", []) + [(prompt, negative_prompt, do_classifier_free_guidance,
                                                        max_sequence_length)]
        return f"embeds:{prompt}", (f"negative:{negative_prompt or ''}" if do_classifier_free_guidance else None)

    def __call__(self, prompt=None, negative_prompt=None, num_inference_steps=50, width=832, height=480, num_frames=81,
                 guidance_scale=5.0, generator=None, callback_on_step_end=None, output_type="np",
                 prompt_embeds=None, negative_prompt_embeds=None, max_sequence_length=512):
        self.embedded = getattr(self, "embedded", []) + [(prompt_embeds, negative_prompt_embeds)]
        return super().__call__(prompt, negative_prompt, num_inference_steps, width, height, num_frames,
                                guidance_scale, generator, callback_on_step_end, output_type)


class FakeKandinsky6(FakeWan):
    """Kandinsky 6's TI2VA pipeline, as diffusers 0.43.0's: its own call takes a picture to start from
    or none, and the rate its frames play at; with its frames it hands back one mono waveform a clip at
    `audio_sample_rate`, a little longer than its frames last (its audio latents rounded up)."""

    audio_sample_rate = 44_100
    channels = 1

    def __call__(self, prompt=None, image=None, negative_prompt=None, height=512, width=768, num_frames=121,
                 frame_rate=24.0, num_inference_steps=50, guidance_scale=5.0, generator=None, output_type="pil",
                 callback_on_step_end=None, sample_audio=True):
        self.frame_rates = getattr(self, "frame_rates", []) + [frame_rate]
        self.pictures = getattr(self, "pictures", []) + [image]
        self.sample_audio = getattr(self, "sample_audio", []) + [sample_audio]
        made = super().__call__(prompt, negative_prompt, num_inference_steps, width, height, num_frames,
                                guidance_scale, generator, callback_on_step_end, output_type)
        if not sample_audio:
            # As diffusers 0.43.0's: no sound latents drawn, its audio VAE and vocoder never run.
            return types.SimpleNamespace(frames=made.frames, audio=None)
        count = made.frames.shape[1]
        samples = math.ceil(count / frame_rate * self.audio_sample_rate / 1024) * 1024
        wave = 0.5 * numpy.sin(2 * numpy.pi * 440 * numpy.arange(samples) / self.audio_sample_rate)
        audio = numpy.stack([wave] * self.channels)[None].astype(numpy.float32)
        return types.SimpleNamespace(frames=made.frames, audio=audio[:, 0] if self.channels == 1 else audio)


class Picture:
    width, height = 64, 64

    def save(self, out, format):  # noqa: A002 — Pillow's own name
        out.write(b"\x89PNG not a real picture")


class Drawing:
    """A text-to-image pipeline, held inside its first step where a test says, to run beside a clip."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.hold: threading.Event | None = None
        self.inside = threading.Event()

    def __call__(self, prompt, num_inference_steps=4, width=256, height=256, guidance_scale=5.0, generator=None,
                 callback_on_step_end=None):
        if self.hold is not None:
            self.inside.set()
            self.hold.wait(10)
        for index in range(num_inference_steps):
            if callback_on_step_end is not None:
                callback_on_step_end(self, index, index, {})
        return types.SimpleNamespace(images=[Picture()])


class Runtime:
    """PyTorch's Metal backend, as the server sees it: a budget, and the memory builds hold."""

    device = "mps"

    def __init__(self, budget=36 * GB):
        self.recommended, self.allocated_now, self.cache, self.released = budget, 0, 0, 0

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
        self.runtime, self.free, self.loaded, self.pipelines = runtime, available, [], {}

    def loader(self, entry, runtime):
        runtime.allocated_now += entry["size"]
        self.free -= entry["size"]
        self.loaded.append(entry["path"])
        if entry["task"] == "text-to-video":
            kind = (FakeWanFromPicture if entry["pipeline"] == "WanImageToVideoPipeline"
                    else FakeKandinsky6 if entry["pipeline"] == "Kandinsky6TI2VAPipeline"
                    else FakeWanWhole if entry.get("picture_pipeline") else FakeWan)
            made = kind(runtime, entry.get("takes", 0), entry.get("step_delay_s", 0.0))
        else:
            made = Drawing(runtime)
        made.size = entry["size"]
        self.pipelines[entry["path"]] = made
        return made

    def available(self):
        return self.free


def clip_entry(name, need=13 * GB, *, size=None, pipeline="WanPipeline", **extra):
    return {"path": f"/models/{name}", "task": "text-to-video", "dtype": "bfloat16", "variant": None,
            "pipeline": pipeline, "classes": CLASSES, "inputs": SHAPE, "deadline_s": TASK["deadline_s"],
            "start_picture": pipeline in TASK["start_picture"]["pipelines"], "memory_bytes": need, "pinned": True,
            "size": size if size is not None else need, **extra}


def picture_entry(name, need=8 * GB, **extra):
    return {"path": f"/models/{name}", "task": "text-to-image", "dtype": "float16", "variant": None,
            "pipeline": "StableDiffusionXLPipeline",
            "classes": {"pipelines": pytorch_builds.tasks()["text-to-image"]["pipelines"], **TASK["classes"]},
            "inputs": PICTURE_SHAPE, "memory_bytes": need, "pinned": True, "size": need, **extra}


def server(*, available=40 * GB, reserve=4 * GB, plan_path=None, **settings):
    runtime = Runtime()
    machine = Machine(runtime, available)
    settings.setdefault("settle_s", 0.0)
    made = Server(plan_path, runtime=runtime, loader=machine.loader, available=machine.available,
                  total=lambda: 48 * GB, sleep=lambda s: time.sleep(0.01), **settings)
    made.reserve = reserve
    return made, machine


def plan(reserve=4 * GB, **builds):
    return json.dumps({"reserve_bytes": reserve, "builds": builds}).encode()


def never_gone():
    return False


def ask(width=64, height=64, frames=5, **more):
    return {"prompt": "a red kite over the sea", "width": width, "height": height, "frames": frames, "fps": 8,
            "steps": 3, "seed": 7, **more}


def read_clip(data: bytes) -> tuple[int, int, int, str]:
    """A clip read back with PyAV: its frames, width, height and codec."""
    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.video[0]
        frames = [frame for frame in container.decode(stream)]
        return len(frames), frames[0].width, frames[0].height, stream.codec_context.name


def png(width, height, colour=(200, 30, 30)) -> str:
    out = io.BytesIO()
    PIL_Image.new("RGB", (width, height), colour).save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode()


# --- the inputs, held to the task's shape (D262) ---


@pytest.mark.parametrize(("inputs", "said"), [
    ({"width": 64, "height": 64, "frames": 5}, "'prompt' is missing"),
    ({"prompt": "x", "height": 64, "frames": 5}, "'width' is missing"),
    ({"prompt": "x", "width": 64, "height": 64}, "'frames' is missing"),
    ({**ask(), "frames": 0}, "frames is from 1 to 241"),
    ({**ask(), "frames": 242}, "frames is from 1 to 241"),
    ({**ask(), "width": 1936}, "from 64 to 1920"),
    ({**ask(), "height": 72}, "multiple of 16"),
    ({**ask(), "fps": 0}, "fps is from 1 to 120"),
    ({**ask(), "fps": 121}, "fps is from 1 to 120"),
    ({**ask(), "steps": 101}, "steps is from 1 to 100"),
    ({**ask(), "guidance": 51}, "guidance is from 0 to 50"),
    ({**ask(), "seed": -1}, "seed is from 0"),
    ({**ask(), "prompt": "x" * 4001}, "prompt is text of 1 to 4000"),
    ({**ask(), "negative_prompt": "x" * 4001}, "negative_prompt is text of 0 to 4000"),
    ({**ask(), "seconds": 5}, "does not take: seconds"),
    ({**ask(), "frames": True}, "a whole number"),
])
def test_a_clips_inputs_outside_the_shape_are_refused_in_words(inputs, said):
    with pytest.raises(BadInput, match=said):
        pytorch_server.checked_inputs(inputs, SHAPE)


@pytest.mark.parametrize(("picture", "said"), [
    ("A" * (4 * 1024 * 1024 * 4 // 3 + 100), "image is a picture as base64, of at most 4 MB"),
    (png(5000, 4000), "image is a picture of at most 16 megapixels"),
    (png(900, 100), "no more than 8 times as long as it is wide"),
    (base64.b64encode(b"not a picture at all").decode(), "image is a PNG, JPEG or WebP picture"),
    (["a list"], "image is a picture as base64"),
])
def test_a_picture_to_start_from_over_the_bounds_is_refused_before_anything_is_loaded(picture, said):
    """D242's bounds, on the one picture a clip starts from: its bytes before it is decoded, its
    declared pixels before its pixels are read — and all before the build is loaded."""
    made, machine = server()
    made.apply_plan(plan(clip=clip_entry("clip", pipeline="WanImageToVideoPipeline", pinned=False)))
    with pytest.raises(BadInput, match=said):
        made.predict("clip", ask(image=picture), never_gone)
    assert machine.loaded == [], "refused before the build was loaded or its memory counted"


def test_a_picture_reaches_a_pipeline_that_starts_from_one_and_is_refused_by_one_that_does_not():
    made, machine = server()
    made.apply_plan(plan(i2v=clip_entry("i2v", pipeline="WanImageToVideoPipeline", pinned=False),
                         t2v=clip_entry("t2v", pinned=False)))
    with pytest.raises(BadInput, match="takes no picture to start from"):
        made.predict("t2v", ask(image=png(64, 64)), never_gone)
    assert machine.loaded == [], "refused before it was loaded"
    with pytest.raises(BadInput, match="send `image`"):
        made.predict("i2v", ask(), never_gone)
    assert machine.loaded == [], "a clip from a picture with none is refused before it is loaded"
    out = made.predict("i2v", ask(image=png(2048, 1024)), never_gone)
    pipeline = machine.pipelines["/models/i2v"]
    assert pipeline.pictures[0] is not None, "warmed up with a picture: its pipeline requires one"
    given = pipeline.pictures[-1]
    assert given.width * given.height <= pytorch_server.REFERENCE_PIXELS, "scaled down as D242's pictures are"
    assert out["frames"] == 5


# --- a build that also starts a clip from a picture, by a pipeline built from it (D282) ---


class FakeImageToVideo:
    """diffusers' picture-to-video pipeline, as a build's own components make it: it holds what it
    was built with and draws by the transformer it was given, the picture beside the rest."""

    built: list = []

    def __init__(self, tokenizer, text_encoder, vae, scheduler, image_processor=None, image_encoder=None,
                 transformer=None, transformer_2=None, boundary_ratio=None, expand_timesteps=False):
        self.parts = {"tokenizer": tokenizer, "text_encoder": text_encoder, "vae": vae, "scheduler": scheduler,
                      "image_processor": image_processor, "image_encoder": image_encoder, "transformer": transformer,
                      "transformer_2": transformer_2, "boundary_ratio": boundary_ratio,
                      "expand_timesteps": expand_timesteps}
        self.progress = None
        FakeImageToVideo.built.append(self)

    def set_progress_bar_config(self, **settings):
        self.progress = settings

    def to(self, *args, **kwargs):
        raise AssertionError("a pipeline built from a loaded one casts nothing: its modules are the build's")

    def __call__(self, image, prompt=None, negative_prompt=None, num_inference_steps=None, width=None, height=None,
                 num_frames=None, guidance_scale=None, generator=None, callback_on_step_end=None, output_type=None,
                 prompt_embeds=None, negative_prompt_embeds=None):
        said = {k: v for k, v in dict(
            prompt=prompt, negative_prompt=negative_prompt, num_inference_steps=num_inference_steps, width=width,
            height=height, num_frames=num_frames, guidance_scale=guidance_scale, generator=generator,
            callback_on_step_end=callback_on_step_end, output_type=output_type, prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds).items() if v is not None}
        drawing = self.parts["transformer"]
        drawing.pictures = getattr(drawing, "pictures", []) + [image]
        return drawing(**said)


def wan_components(pipeline, text_encoder=None):
    """What a loaded text-to-video Wan build holds, as diffusers names it: its modules (a text
    encoder where it was loaded with one), and its settings (where a component's name stands for
    its class, as in its model_index.json)."""
    pipeline.components = {"tokenizer": "tokenizer" if text_encoder else None, "text_encoder": text_encoder,
                           "vae": ("vae", id(pipeline)), "scheduler": "scheduler", "transformer": pipeline,
                           "transformer_2": None}
    pipeline.config = {"_class_name": "WanPipeline", "_diffusers_version": "0.35.0", "boundary_ratio": None,
                       "expand_timesteps": True, "transformer": ["diffusers", "WanTransformer3DModel"]}
    return pipeline


@pytest.fixture
def fake_diffusers(monkeypatch):
    module = types.ModuleType("diffusers")
    module.WanImageToVideoPipeline = FakeImageToVideo
    monkeypatch.setitem(__import__("sys").modules, "diffusers", module)
    monkeypatch.setattr(FakeImageToVideo, "built", [])
    return FakeImageToVideo


def test_the_pipelines_built_from_a_build_are_the_tasks_own():
    built_from = TASK["start_picture"]["built_from"]["pipelines"]
    assert pytorch_server.PICTURE_PIPELINES == {name: rule["pipeline"] for name, rule in built_from.items()}
    assert set(pytorch_server.PICTURE_PIPELINES) <= set(pytorch_server.ENCODERS), \
        "a build loaded whole encodes its prompts by its own pipeline for a clip from a picture"


def test_a_pipeline_built_from_a_loaded_one_holds_its_very_modules_and_casts_nothing(fake_diffusers):
    loaded = wan_components(FakeWan(Runtime()))
    built = pytorch_server.picture_pipeline_of(loaded, "WanImageToVideoPipeline")
    assert built.parts["transformer"] is loaded and built.parts["vae"] is loaded.components["vae"], "shared, not copied"
    assert built.parts["expand_timesteps"] is True and built.parts["boundary_ratio"] is None, "its settings carried"
    assert built.parts["image_encoder"] is None and built.parts["image_processor"] is None, "none it lacks is made"
    assert built.progress == {"disable": True}
    for name in ("DiffusionPipeline", "AutoPipelineForText2Image", "os.system", "NoSuchPipeline"):
        with pytest.raises(pytorch_server.ModelFault, match="not one this server builds"):
            pytorch_server.picture_pipeline_of(loaded, name)


def test_a_pipeline_built_from_a_build_that_lacks_what_it_needs_is_the_runs_fault(fake_diffusers):
    loaded = wan_components(FakeWan(Runtime()))
    del loaded.components["scheduler"]
    with pytest.raises(pytorch_server.ModelFault, match="no scheduler"):
        pytorch_server.picture_pipeline_of(loaded, "WanImageToVideoPipeline")


def test_one_loaded_build_makes_a_clip_from_words_and_one_from_a_picture(fake_diffusers):
    """D282: a build of a text-to-video pipeline whose plan names a pipeline built from it takes a
    picture or none. From words it draws by its own pipeline — warmed up so, with no picture; from a
    picture, by the pipeline built from it for that clip, holding the same modules: loaded once.
    Loaded whole, its prompts are encoded by its own pipeline and the picture pipeline is handed the
    embeddings — never the text, which diffusers 0.43.0's picture pipeline cleans with a library the
    engine's set does not carry."""
    made, machine = server()
    made.apply_plan(plan(both=clip_entry("both", start_picture=True, picture_pipeline="WanImageToVideoPipeline",
                                         pinned=False)))
    original = machine.loader

    def loader(entry, runtime):
        return wan_components(original(entry, runtime), text_encoder="umt5")

    made.loader = loader
    out = made.predict("both", ask(), never_gone)
    pipeline = machine.pipelines["/models/both"]
    assert out["frames"] == 5 and fake_diffusers.built == [], "from words: its own pipeline, no picture asked"
    assert not getattr(pipeline, "pictures", None), "warmed up from words: its own pipeline requires no picture"
    out = made.predict("both", ask(image=png(2048, 1024)), never_gone)
    assert out["frames"] == 5 and len(fake_diffusers.built) == 1
    assert fake_diffusers.built[0].parts["transformer"] is pipeline, "built from the very build loaded"
    given = pipeline.pictures[-1]
    assert given.width * given.height <= pytorch_server.REFERENCE_PIXELS, "scaled down as D242's pictures are"
    assert pipeline.encoded[-1] == ("a red kite over the sea", None, True, 512), "encoded by its own pipeline"
    assert pipeline.embedded[-1] == ("embeds:a red kite over the sea", "negative:")
    assert pipeline.calls[-1]["prompt"] is None and pipeline.calls[-1]["steps"] == 3, "drawn from the embeddings"
    made.predict("both", ask(), never_gone)
    assert len(fake_diffusers.built) == 1, "a clip from words after one from a picture is its own pipeline's again"
    assert machine.loaded == ["/models/both"], "one load serves both kinds of clip"


def test_a_clips_build_in_turns_draws_a_clip_from_a_picture_by_the_pipeline_built_from_its_image_half(
        tmp_path, fake_diffusers):
    (tmp_path / "model_index.json").write_text(json.dumps({**WAN_INDEX, "_class_name": "WanPipeline",
                                                           "image_processor": [None, None]}))
    loads = []

    def load(entry, runtime, leave_out=()):
        loads.append(frozenset(leave_out))
        return WanText() if "transformer" in leave_out else wan_components(
            WanDrawing(), text_encoder=None if "text_encoder" in leave_out else "umt5")

    entry = {**clip_entry("wan", start_picture=True, picture_pipeline="WanImageToVideoPipeline"),
             "path": str(tmp_path), "turns": ["text_encoder"]}
    made = pytorch_server.ClipInTurns(entry, Runtime(), load=load)
    made(prompt="a kite", num_inference_steps=4, width=64, height=64, num_frames=5, guidance_scale=5.0)
    assert fake_diffusers.built == [] and "image" not in made.image.calls[-1], "from words: its own image half"
    picture = object()
    made(prompt="a kite", negative_prompt="fog", num_inference_steps=4, width=64, height=64, num_frames=5,
         guidance_scale=5.0, image=picture)
    built = fake_diffusers.built[-1]
    assert built.parts["transformer"] is made.image, "built from the image half loaded for this turn"
    assert built.parts["text_encoder"] is None, "built from the half loaded without its text encoder"
    drawn = made.image.calls[-1]
    assert made.image.pictures == [picture]
    assert drawn["prompt_embeds"] == "embeds:a kite" and drawn["negative_prompt_embeds"] == "negative:fog"
    assert "image" not in drawn and "prompt" not in drawn


@pytest.mark.parametrize(("change", "why"), [
    ({"picture_pipeline": "StableDiffusionPipeline"}, "a class the plan chose"),
    ({"picture_pipeline": "WanImageToVideoPipeline", "start_picture": False}, "a build said to take no picture"),
    ({"picture_pipeline": "WanImageToVideoPipeline", "pipeline": "WanImageToVideoPipeline"}, "not built from itself"),
    ({"picture_pipeline": 7}, "not a name"),
])
def test_a_plan_naming_a_pipeline_this_server_does_not_build_from_the_build_is_that_builds_failure(change, why):
    made, machine = server()
    made.apply_plan(plan(clip=clip_entry("clip", **{"start_picture": True, **change})))
    row = made.describe()["data"][0]
    assert not row["loaded"] and "start a clip from a picture" in row["error"] and machine.loaded == [], why


def test_a_build_that_takes_no_picture_refuses_one_and_each_clip_build_says_what_it_takes(fake_diffusers):
    made, machine = server()
    made.apply_plan(plan(t2v=clip_entry("t2v", pinned=False), pic=picture_entry("pic", pinned=False),
                         both=clip_entry("both", start_picture=True, picture_pipeline="WanImageToVideoPipeline",
                                         pinned=False),
                         i2v=clip_entry("i2v", pipeline="WanImageToVideoPipeline", pinned=False)))
    with pytest.raises(BadInput, match="takes no picture to start from"):
        made.predict("t2v", ask(image=png(64, 64)), never_gone)
    said = {row["id"]: row.get("inputs") for row in made.describe()["data"]}
    assert said == {"t2v": ["no_sound"], "both": ["image", "no_sound"], "i2v": ["image", "no_sound"], "pic": None}, \
        "what a clip's build takes besides text, from the plan applied; a picture's build says nothing (D282)"
    assert pytorch_server.warm_up_of(clip_entry("x", start_picture=True, picture_pipeline="WanImageToVideoPipeline")
                                     ).get("image") is None
    assert pytorch_server.warm_up_of(clip_entry("x", pipeline="WanImageToVideoPipeline")).get("image") is not None


# --- a build that draws what reference pictures show into a clip (D284) ---


VACE_INDEX = {"_class_name": "WanVACEPipeline", "_diffusers_version": "0.34.0.dev0",
              "scheduler": ["diffusers", "UniPCMultistepScheduler"],
              "text_encoder": ["transformers", "UMT5EncoderModel"], "tokenizer": ["transformers", "T5TokenizerFast"],
              "transformer": ["diffusers", "WanVACETransformer3DModel"], "vae": ["diffusers", "AutoencoderKLWan"]}


class ReferenceText:
    """The text half of a build that draws from reference pictures: its tokenizer and text encoder,
    its own call reading a longer sequence than its family's encoding pipeline's default — and its
    own encoding, which cleans the prompt with a library the engine's set does not carry."""

    def __init__(self):
        self.components = {"tokenizer": "t5-tokenizer", "text_encoder": "umt5", "vae": None, "scheduler": "unipc",
                           "transformer": None, "transformer_2": None}
        self.config = {"_class_name": "WanVACEPipeline", "_diffusers_version": "0.43.0", "boundary_ratio": None}

    def __call__(self, prompt=None, reference_images=None, max_sequence_length=512):
        raise AssertionError("the text half never draws")

    def encode_prompt(self, *args, **kwargs):
        raise AssertionError("its own encoding cleans the prompt with ftfy, which the engine's set does not carry")


class FakeEncoding:
    """diffusers' text-to-video pipeline, built from a reference build's text half to encode for it."""

    built: list = []

    def __init__(self, tokenizer, text_encoder, vae, scheduler, transformer=None, transformer_2=None,
                 boundary_ratio=None, expand_timesteps=False):
        self.parts = {"tokenizer": tokenizer, "text_encoder": text_encoder, "vae": vae, "scheduler": scheduler,
                      "transformer": transformer, "transformer_2": transformer_2, "boundary_ratio": boundary_ratio}
        self.asked: list = []
        FakeEncoding.built.append(self)

    def set_progress_bar_config(self, **settings):
        pass

    def __call__(self, prompt=None, max_sequence_length=226):
        raise AssertionError("built only to encode")

    def encode_prompt(self, prompt, negative_prompt=None, do_classifier_free_guidance=True, max_sequence_length=226):
        self.asked.append((prompt, negative_prompt, do_classifier_free_guidance, max_sequence_length))
        return f"embeds:{prompt}", (f"negative:{negative_prompt or ''}" if do_classifier_free_guidance else None)


class ReferenceDrawing:
    """The image half: it draws from embeddings with the reference pictures, as diffusers 0.43.0's
    pipeline takes them — never an empty list, which it cannot read — and takes, while a clip runs,
    what a test says."""

    def __init__(self, runtime=None, takes=0):
        self.runtime, self.takes = runtime, takes
        self.calls: list = []

    def __call__(self, prompt=None, negative_prompt=None, video=None, mask=None, reference_images=None,
                 conditioning_scale=1.0, height=480, width=832, num_frames=81, num_inference_steps=50,
                 guidance_scale=5.0, generator=None, output_type="np", callback_on_step_end=None,
                 prompt_embeds=None, negative_prompt_embeds=None, max_sequence_length=512):
        assert reference_images != [], "diffusers 0.43.0 cannot read an empty list of reference pictures"
        self.calls.append({"prompt": prompt, "reference_images": reference_images, "prompt_embeds": prompt_embeds,
                           "negative_prompt_embeds": negative_prompt_embeds, "num_frames": num_frames,
                           "width": width, "height": height, "output_type": output_type})
        if self.runtime is not None and num_frames > 1:
            self.runtime.allocated_now += self.takes
            self.runtime.cache += self.takes
        for index in range(num_inference_steps):
            if callback_on_step_end is not None:
                callback_on_step_end(self, index, 1000 - index, {"latents": None})
        # The clip's frames alone: the pipeline drops the references' before it decodes.
        return types.SimpleNamespace(frames=numpy.zeros((1, wan_frames(num_frames), height, width, 3),
                                                        dtype=numpy.float32))


@pytest.fixture
def encoding_diffusers(monkeypatch):
    module = types.ModuleType("diffusers")
    module.WanPipeline = FakeEncoding
    monkeypatch.setitem(__import__("sys").modules, "diffusers", module)
    monkeypatch.setattr(FakeEncoding, "built", [])
    return FakeEncoding


def reference_entry(path, need=13 * GB, **extra):
    return {**clip_entry("refs", need, pipeline="WanVACEPipeline", reference_pictures=True, turns=["text_encoder"]),
            "path": str(path), **extra}


def reference_server(tmp_path, takes=0, **settings):
    """A server whose loader makes a reference build in turns, as the real one does, of the halves above."""
    (tmp_path / "model_index.json").write_text(json.dumps(VACE_INDEX))
    made, machine = server(**settings)

    def loader(entry, runtime):
        if entry["pipeline"] != "WanVACEPipeline":
            return machine.loader(entry, runtime)
        runtime.allocated_now += entry["size"]
        machine.free -= entry["size"]
        machine.loaded.append(entry["path"])
        built = pytorch_server.ClipInTurns(entry, runtime, load=lambda e, r, leave_out=(): (
            ReferenceText() if "transformer" in leave_out else ReferenceDrawing(r, takes)))
        machine.pipelines[entry["path"]] = built
        return built

    made.loader = loader
    return made, machine


def test_the_pipelines_that_draw_from_reference_pictures_are_the_tasks_own():
    assert set(pytorch_server.CLIP_REFERENCES) == set(TASK["reference_pictures"]["pipelines"])
    assert all(type(n) is int and n > 0 for n in pytorch_server.CLIP_REFERENCES.values())
    assert set(TASK["reference_pictures"]["pipelines"]) <= set(TASK["in_turns"]["pipelines"]), \
        "loaded in turns, where its prompts are encoded by its family's pipeline"
    for own, by in pytorch_server.ENCODED_BY.items():
        assert own in pytorch_server.ENCODERS and by in pytorch_server.ENCODERS and by not in pytorch_server.ENCODED_BY
    assert SHAPE["images"]["max"] == 3 and SHAPE["images"]["min_side"] == 16


@pytest.mark.parametrize(("images", "said"), [
    ("one", "images is a list of 1 to 3 pictures"),
    ([], "images is a list of 1 to 3 pictures"),
    ([png(64, 64)] * 4, "images is a list of 1 to 3 pictures"),
    ([png(15, 64)], "each of images is a picture at least 16 pixels on its shorter side"),
    ([png(5000, 4000)], "each of images is a picture of at most 16 megapixels"),
    ([png(64, 64), base64.b64encode(b"not a picture at all").decode()], "each of images is a PNG, JPEG or WebP"),
])
def test_reference_pictures_outside_the_shape_are_refused_in_words(images, said):
    with pytest.raises(BadInput, match=said):
        pytorch_server.checked_inputs(ask(images=images), SHAPE)


def saved(kind, frames, **options) -> bytes:
    out = io.BytesIO()
    frames[0].save(out, format=kind, save_all=len(frames) > 1, append_images=frames[1:], **options)
    return out.getvalue()


def test_a_jpeg_carrying_further_images_is_read_by_its_first_and_an_animated_picture_is_refused():
    """A phone's JPEG may carry further images (MPF: a gain map, a depth map): the picture is its
    first, which is read; an animated PNG or WebP is no still picture (D284, D242)."""
    first, second = PIL_Image.new("RGB", (64, 48), (200, 30, 30)), PIL_Image.new("RGB", (32, 24), (30, 30, 200))
    mpo = base64.b64encode(saved("MPO", [first, second])).decode()
    read = pytorch_server.checked_inputs(ask(images=[mpo], image=mpo), SHAPE)
    for picture in (read["images"][0], read["image"]):
        red, green, blue = picture.getpixel((20, 20))
        assert picture.size == (64, 48) and red > 150 and blue < 100, "its first image, the picture itself"
    for kind in ("PNG", "WEBP"):
        moving = base64.b64encode(saved(kind, [first, PIL_Image.new("RGB", (64, 48), (30, 30, 200))])).decode()
        with pytest.raises(BadInput, match="each of images is one still picture"):
            pytorch_server.checked_inputs(ask(images=[moving]), SHAPE)


def test_reference_pictures_are_read_as_pictures_each_flattened_and_scaled_as_d242s_are():
    read = pytorch_server.checked_inputs(ask(images=[png(64, 64), png(2048, 1024)]), SHAPE)["images"]
    assert [p.mode for p in read] == ["RGB", "RGB"] and read[0].size == (64, 64)
    assert read[1].width * read[1].height <= pytorch_server.REFERENCE_PIXELS


def test_reference_pictures_are_refused_before_loading_by_a_build_that_draws_from_none():
    made, machine = server()
    made.apply_plan(plan(t2v=clip_entry("t2v", pinned=False),
                         i2v=clip_entry("i2v", pipeline="WanImageToVideoPipeline", pinned=False)))
    for tag, more in (("t2v", {}), ("i2v", {"image": png(64, 64)})):
        with pytest.raises(BadInput, match="takes no reference pictures"):
            made.predict(tag, ask(images=[png(64, 64)], **more), never_gone)
    assert machine.loaded == [], "refused before it was loaded or its memory counted"
    with pytest.raises(BadInput, match="takes no reference pictures"):
        pytorch_server.text_to_video(FakeWan(Runtime()), {**ask(), "images": ["a picture"]}, Runtime(), lambda *_: None)


@pytest.mark.parametrize(("change", "said"), [
    ({"pipeline": "WanVACEPipeline", "reference_pictures": True}, "served in turns only"),
    ({"reference_pictures": True, "turns": ["text_encoder"]}, "not a pipeline this server hands reference pictures to"),
    ({"pipeline": "WanVACEPipeline", "turns": ["text_encoder"], "reference_pictures": "yes"}, "true or false"),
])
def test_a_plan_for_a_reference_build_this_server_cannot_serve_is_that_builds_failure(change, said):
    made, machine = server()
    made.apply_plan(plan(clip=clip_entry("clip", **change)))
    row = made.describe()["data"][0]
    assert not row["loaded"] and said in row["error"] and machine.loaded == [], row


def test_a_reference_build_in_turns_encodes_by_its_familys_pipeline_and_hands_its_pictures_to_the_image_half(
        tmp_path, encoding_diffusers):
    """Its own encoding cleans prompts with a library the engine's set does not carry (diffusers
    0.43.0): the text half's own tokenizer and encoder are handed to its family's pipeline, which
    encodes — at the build's own longest sequence. The references go to the image half with the
    embeddings; a clip from words hands it none, never an empty list."""
    (tmp_path / "model_index.json").write_text(json.dumps(VACE_INDEX))
    loads = []

    def load(entry, runtime, leave_out=()):
        loads.append(frozenset(leave_out))
        return ReferenceText() if "transformer" in leave_out else ReferenceDrawing()

    made = pytorch_server.ClipInTurns(reference_entry(tmp_path), Runtime(), load=load)
    assert loads[0] == {"text_encoder", "tokenizer"}
    references = [object(), object()]
    made(prompt="two friends on a beach", negative_prompt="blur", num_inference_steps=4, width=64, height=64,
         num_frames=5, guidance_scale=5.0, reference_images=references, output_type="np")
    assert loads[1] == {"transformer", "vae"}, "the text half alone: no drawing models"
    encoding = encoding_diffusers.built[-1]
    assert (encoding.parts["tokenizer"], encoding.parts["text_encoder"]) == ("t5-tokenizer", "umt5"), \
        "built from the text half's very own"
    assert encoding.parts["transformer"] is None and encoding.parts["vae"] is None
    assert encoding.asked == [("two friends on a beach", "blur", True, 512)], \
        "at the build's own longest sequence, not the encoding pipeline's default"
    drawn = made.image.calls[-1]
    assert drawn["reference_images"] is references and drawn["prompt"] is None
    assert drawn["prompt_embeds"] == "embeds:two friends on a beach" and drawn["negative_prompt_embeds"] == "negative:blur"
    made(prompt="a beach", num_inference_steps=4, width=64, height=64, num_frames=5, guidance_scale=5.0)
    assert made.image.calls[-1]["reference_images"] is None, "from words: no list at all"
    out = pytorch_server.text_to_video(made, {**ask(), "images": ["a", "b"]}, Runtime(), lambda *_: None)
    assert out["frames"] == 5 and made.image.calls[-1]["reference_images"] == ["a", "b"]
    # Unguided: no negative prompt encoded or handed over — and none for the image half to encode
    # itself, which it could not (no text encoder, and its own cleaning's missing library).
    made(prompt="a beach", num_inference_steps=4, width=64, height=64, num_frames=5, guidance_scale=1.0,
         reference_images=references)
    assert encoding_diffusers.built[-1].asked == [("a beach", None, False, 512)]
    assert made.image.calls[-1]["negative_prompt_embeds"] is None and made.image.calls[-1]["reference_images"] is references


def test_a_clip_with_reference_pictures_is_counted_as_the_frames_its_pipeline_draws_them_as(
        tmp_path, encoding_diffusers):
    """Each reference picture is drawn as frames of its own ahead of the clip's (four, read in diffusers
    0.43.0): its size is measured, kept and counted by those frames; the frames handed back, the
    server's own memory, are the clip's alone. A reference build says it takes them, and is warmed up
    with one plain reference, so the path only references take runs at load."""
    made, machine = reference_server(tmp_path, takes=2 * GB)
    made.apply_plan(plan(refs=reference_entry(tmp_path)))
    row = made.describe()["data"][0]
    assert row["loaded"] and row["inputs"] == ["reference_images", "no_sound"], row
    pipeline = machine.pipelines[str(tmp_path)]
    warmed = pipeline.image.calls[-1]
    assert len(warmed["reference_images"]) == 1 and warmed["num_frames"] == 1, "warmed up with one reference"
    assert warmed["reference_images"][0].size == (warmed["width"], warmed["height"])
    warm_up = pytorch_server.warm_up_of(reference_entry(tmp_path))
    assert "image" not in warm_up and len(warm_up["images"]) == 1
    assert "images" not in pytorch_server.warm_up_of(clip_entry("t2v")), "a build that takes none: from words"
    assert "images" not in pytorch_server.warm_up_of(picture_entry("pic", reference_pictures=True)), \
        "a picture's build drawing from references (D242) is warmed up as before"
    assert made.builds["refs"].by_clip == {}, "a warm-up sets no clip's figure"
    out = made.predict("refs", ask(images=[png(96, 64)]), never_gone)
    given = pipeline.image.calls[-1]["reference_images"]
    assert out["frames"] == 5 and len(given) == 1 and given[0].size == (96, 64)
    build = made.builds["refs"]
    assert set(build.by_clip) == {(64 * 64, 5 + 4)}, "measured by the frames drawn: the clip's and its reference's"
    made.predict("refs", ask(images=[png(64, 64), png(64, 64)]), never_gone)
    assert set(build.by_clip) == {(64 * 64, 9), (64 * 64, 13)}
    # Refused where the frames drawn do not fit: said so, the server's own share by the clip's frames.
    build.peak = build.held + 20 * GB
    build.by_clip[(1280 * 704, 125)] = 10 * GB
    machine.free = 16 * GB
    with pytest.raises(DoesNotFit, match=r"a clip of 121 frames \(and 4 more drawn for its reference pictures\) "
                                         r"of 0\.90 megapixels") as refused:
        made.predict("refs", ask(width=1280, height=704, frames=121, images=[png(64, 64)]), never_gone)
    assert refused.value.figures["need_bytes"] == 10 * GB + pytorch_server.clip_frames_bytes(1280 * 704, 121)


# --- the deadline: the task's own, bounded by the request's (D262) ---


def test_a_clip_runs_to_its_tasks_deadline_never_past_what_the_request_says():
    made, _ = server(deadline_s=600.0)
    made.apply_plan(plan(clip=clip_entry("clip"), pic=picture_entry("pic")))
    clip, pic = made.builds["clip"], made.builds["pic"]
    assert made._deadline_s(clip, None) == 24 * 3600, "its task's own, not the server's 600 s"
    assert made._deadline_s(clip, 3600) == 3600, "the job's, where shorter"
    assert made._deadline_s(clip, 30 * 3600) == 24 * 3600, "never longer than its task's"
    assert made._deadline_s(pic, None) == 600 and made._deadline_s(pic, 30) == 30
    for bad in (0, -1, True, "3600", float("nan")):
        with pytest.raises(BadInput, match="deadline_s"):
            made._deadline_s(clip, bad)


def test_the_pools_run_limit_takes_the_place_of_the_tasks_deadline_and_the_request_still_shortens_it():
    """D314: a workload may raise or lift a clip's limit; only the pool says so, in its own header."""
    made, _ = server(deadline_s=600.0)
    made.apply_plan(plan(clip=clip_entry("clip"), pic=picture_entry("pic")))
    clip, pic = made.builds["clip"], made.builds["pic"]
    assert made._deadline_s(clip, None, 2 * 86400.0) == 2 * 86400, "past its task's 24 h"
    assert made._deadline_s(clip, 3600, 2 * 86400.0) == 3600, "the request's, where shorter"
    assert made._deadline_s(pic, None, 30.0) == 30, "shorter than the server's too"
    assert pytorch_server.run_limit_of(None) is None
    assert pytorch_server.run_limit_of("172800") == 172800.0
    assert pytorch_server.run_limit_of(" None ") == pytorch_server.MOST_DEADLINE_S, "no limit: the longest here"
    for bad in ("0", "-1", "soon", "nan", "inf", str(8 * 86400), ""):
        with pytest.raises(BadInput, match="X-GPM-Run-Limit-S"):
            pytorch_server.run_limit_of(bad)


def test_a_clip_past_its_deadline_stops_between_steps_said_as_its_deadline():
    clock = [100.0]

    def slow():
        clock[0] += 400
        return False

    made, machine = server(clock=lambda: clock[0])
    made.apply_plan(plan(clip=clip_entry("clip")))
    with pytest.raises(DeadlinePassed, match="deadline"):
        made.predict("clip", ask(steps=50), slow, deadline_s=1000)
    assert machine.pipelines["/models/clip"].steps_done < 50
    assert made.builds["clip"].busy == 0 and not made.builds["clip"].worker.locked() and made._alone is None


@pytest.mark.parametrize("deadline", [0, -5, 7 * 86400 + 1, "long", True])
def test_a_plan_naming_a_deadline_out_of_bounds_is_that_builds_failure(deadline):
    made, machine = server()
    made.apply_plan(plan(clip=clip_entry("clip", deadline_s=deadline)))
    row = made.describe()["data"][0]
    assert not row["loaded"] and "deadline" in row["error"] and machine.loaded == []


def test_without_pyav_a_clips_build_is_refused_before_it_loads(monkeypatch):
    monkeypatch.setattr(pytorch_server, "encoder_missing", lambda: "this engine's environment holds no video encoder")
    made, machine = server()
    made.apply_plan(plan(clip=clip_entry("clip"), pic=picture_entry("pic")))
    rows = {r["id"]: r for r in made.describe()["data"]}
    assert "no video encoder" in rows["clip"]["error"] and not rows["clip"]["loaded"]
    assert rows["pic"]["loaded"], "a picture's build needs no encoder"
    assert machine.loaded == ["/models/pic"]


# --- the clip, its steps and its encoding ---


def test_a_clip_is_drawn_with_the_tasks_inputs_encoded_and_reads_back_as_asked():
    made, machine = server()
    made.apply_plan(plan(clip=clip_entry("clip")))
    seen = []
    out = made.predict("clip", ask(width=96, height=64, frames=8, negative_prompt="fog", guidance=4.0), never_gone,
                       progress=lambda done, total: seen.append((done, total)))
    call = machine.pipelines["/models/clip"].calls[-1]
    assert call == {"prompt": "a red kite over the sea", "negative_prompt": "fog", "steps": 3, "width": 96,
                    "height": 64, "frames": 8, "guidance": 4.0, "output_type": "np"}
    assert seen == [(0, 3), (1, 3), (2, 3), (3, 3)], "each step said as it ends, the first before it starts"
    assert set(out) == {"video", "format", "frames", "fps", "width", "height", "seed", "steps", "seconds"}
    assert (out["format"], out["frames"], out["width"], out["height"], out["fps"], out["seed"], out["steps"]) == \
        ("mp4", 9, 96, 64, 8, 7, 3), "the frames the pipeline made (Wan rounds 8 to 9), not the count asked"
    assert read_clip(base64.b64decode(out["video"])) == (9, 96, 64, "h264")


def test_the_clips_codec_is_one_name_and_each_named_encodes_a_clip_that_reads_back():
    """D264: changing the codec is changing `CLIP_CODEC`; each it names works with the installed PyAV."""
    assert pytorch_server.CLIP_CODEC == "libx264"
    frames = numpy.zeros((3, 32, 48, 3), dtype=numpy.uint8)
    for codec, (container, name) in {"libx264": ("mp4", "h264"), "libvpx-vp9": ("webm", "vp9"),
                                     "libsvtav1": ("mp4", "av1")}.items():
        try:
            av.codec.Codec(codec, "w")
        except Exception:  # noqa: BLE001 — an encoder this PyAV's build does not carry
            continue
        clip, made_as, count, width, height = pytorch_server.encode_clip(frames, 8, lambda: None, codec=codec)
        assert made_as == container and (count, width, height) == (3, 48, 32)
        assert read_clip(clip)[0] == 3 and read_clip(clip)[3] in (name, "libdav1d", "libvpx-vp9"), codec
    with pytest.raises(pytorch_server.OutputFault, match="even"):
        pytorch_server.encode_clip(numpy.zeros((1, 33, 48, 3), dtype=numpy.uint8), 8, lambda: None)


def test_an_mp4_clip_has_its_index_at_its_front_so_a_player_starts_before_it_is_all_in():
    clip, *_ = pytorch_server.encode_clip(numpy.zeros((3, 32, 32, 3), dtype=numpy.uint8), 8, lambda: None)
    assert clip.find(b"moov") < clip.find(b"mdat")


def test_a_clip_is_cancelled_between_steps_when_its_caller_goes_and_what_it_held_is_given_back():
    made, machine = server()
    made.apply_plan(plan(clip=clip_entry("clip", takes=2 * GB)))
    looks = []

    def goes_after_two_steps():
        looks.append(1)
        return len(looks) > 3  # the look before the first step, then one after each

    with pytest.raises(Cancelled, match="the caller went"):
        made.predict("clip", ask(steps=20), goes_after_two_steps)
    assert machine.pipelines["/models/clip"].steps_done == 1 + 2, \
        "the warm-up's step, then the clip's first two: stopped at the end of the step it was seen gone"
    build = made.builds["clip"]
    assert build.busy == 0 and not build.worker.locked() and not build.running and build.extra == 0
    assert made._alone is None
    assert made.runtime.cache == 0, "what the run took went back to the machine"


def test_a_clip_whose_caller_goes_while_it_is_encoded_stops_between_frames():
    made, machine = server()
    made.apply_plan(plan(clip=clip_entry("clip")))
    looks = []

    def goes_while_encoding():
        looks.append(1)
        return len(looks) > 1 + 3 + 2  # before the first step, after each of three, then two frames

    with pytest.raises(Cancelled, match="the caller went"):
        made.predict("clip", ask(frames=9), goes_while_encoding)
    assert machine.pipelines["/models/clip"].steps_done == 1 + 3, \
        "the warm-up's step and every step of the clip ran; the stop came in the encoding"


# --- memory: by pixels and frames, its frames counted, the first of a size alone (D263) ---


def test_a_clips_frames_are_counted_beside_what_it_takes_on_the_gpu():
    """The frames the pipeline hands back are the server's own memory, which Metal's figure does
    not see: a clip whose GPU share fits is still refused where its frames do not."""
    made, machine = server(available=40 * GB, reserve=4 * GB)
    made.apply_plan(plan(clip=clip_entry("clip", need=13 * GB)))
    build = made.builds["clip"]
    build.peak = build.held + 20 * GB  # what a clip may take at most, from its figure
    build.by_clip[(1280 * 704, 121)] = 10 * GB  # measured once
    machine.free = 16 * GB  # 12 GB beyond the reserve: the GPU share fits, not with its frames
    frames = pytorch_server.clip_frames_bytes(1280 * 704, 121)
    assert 3 * GB < frames < 4 * GB
    with pytest.raises(DoesNotFit, match=r"needs 13\.\d GB — what its size takes, with 3\.\d GB of it for its frames") as refused:
        made.predict("clip", ask(width=1280, height=704, frames=121), never_gone)
    # The figures it was refused by, for the pool's request log (D261).
    assert refused.value.figures == {"need_bytes": 10 * GB + frames, "available_bytes": 16 * GB,
                                     "reserve_bytes": 4 * GB, "kept_bytes": 0}


def test_a_clip_short_of_memory_unloads_an_idle_build_that_may_yield_first():
    """As a picture's request does (D361): never a pinned build, and only where it makes room."""
    made, machine = server(available=40 * GB, reserve=4 * GB)
    original = made._unload

    def frees(build):
        if build.pipeline is not None:
            machine.free += build.pipeline.size
        original(build)

    made._unload = frees
    made.apply_plan(plan(clip=clip_entry("clip", need=13 * GB), idle=picture_entry("idle", 6 * GB, pinned=False),
                         kept=picture_entry("kept", 6 * GB)))
    made.predict("idle", {"prompt": "x", "steps": 1}, never_gone)
    build = made.builds["clip"]
    build.peak = build.held + 20 * GB
    build.by_clip[(1280 * 704, 121)] = 10 * GB
    frames = pytorch_server.clip_frames_bytes(1280 * 704, 121)
    machine.free = 4 * GB + 10 * GB + frames - 5 * GB  # 5 GB short; the idle build gives back 6
    answer = made.predict("clip", ask(width=1280, height=704, frames=121), never_gone)
    assert answer["frames"] == 121
    assert not made.builds["idle"].loaded and made.builds["kept"].loaded and build.loaded


def test_a_clip_below_a_size_measured_is_counted_at_that_figure_scaled_by_pixels_and_frames():
    made, _ = server()
    made.apply_plan(plan(clip=clip_entry("clip", need=13 * GB)))
    build = made.builds["clip"]
    build.peak = build.held + 20 * GB
    build.by_clip[(1280 * 704, 121)] = 16 * GB
    build.by_clip[(64 * 64, 5)] = 1 * GB
    half = build.clip_working(640 * 704, 121)
    assert half == 8 * GB, "half the pixels, half the figure"
    assert build.clip_working(1280 * 704, 121) == 16 * GB, "a size measured, at what it took"
    assert build.clip_working(64 * 64, 3) == 1 * GB, "fewer frames: not scaled down by frames, only by pixels"
    assert build.clip_working(1280 * 704, 25) == 16 * GB
    assert build.clip_working(96 * 64, 5) >= 1 * GB, "never below a smaller clip measured"
    assert build.clip_working(1280 * 704, 241) is None, "more frames than any measured: never measured, alone"
    assert build.clip_working(1920 * 1088, 121) is None, "more pixels than any measured: alone"


def test_the_first_clip_of_a_size_runs_alone_and_then_its_size_is_known():
    """D263: a clip of a size never measured here waits for what runs to end, nothing else begins
    while it waits and runs, and what it took is then what that size is counted at."""
    made, machine = server(available=40 * GB, reserve=4 * GB)
    made.apply_plan(plan(clip=clip_entry("clip", need=10 * GB, takes=3 * GB), pic=picture_entry("pic", 6 * GB),
                         other=picture_entry("other", 4 * GB)))
    drawing = machine.pipelines["/models/pic"]
    drawing.hold = threading.Event()
    picture = threading.Thread(target=made.predict, args=("pic", {"prompt": "x", "steps": 1}, never_gone))
    picture.start()
    assert drawing.inside.wait(5)
    answers = {}
    clip = threading.Thread(target=lambda: answers.setdefault("clip", made.predict("clip", ask(), never_gone)))
    clip.start()
    deadline = time.monotonic() + 5
    while made._alone is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert made._alone is made.builds["clip"], "it claimed the machine while the picture ran"
    assert machine.pipelines["/models/clip"].calls[1:] == [], "and waits for the picture to end"
    with pytest.raises(DoesNotFit, match="runs alone"):
        made.predict("other", {"prompt": "y", "steps": 1}, never_gone)
    drawing.hold.set()
    picture.join(5)
    clip.join(10)
    assert answers["clip"]["frames"] == 5
    build = made.builds["clip"]
    assert build.by_clip == {(64 * 64, 5): 3 * GB}, "measured: it ran alone"
    assert made._alone is None
    # Now its size is known: it runs beside a picture, counted at what it took.
    drawing.hold = threading.Event()
    drawing.inside.clear()
    picture = threading.Thread(target=made.predict, args=("pic", {"prompt": "x", "steps": 1}, never_gone))
    picture.start()
    assert drawing.inside.wait(5)
    assert made.predict("clip", ask(), never_gone)["frames"] == 5
    assert picture.is_alive(), "it ran beside the picture, not after it"
    assert made._alone is None
    drawing.hold.set()
    picture.join(5)


def test_a_clip_of_a_size_never_measured_that_does_not_fit_even_alone_is_refused_with_the_numbers():
    made, machine = server(available=40 * GB, reserve=4 * GB)
    made.apply_plan(plan(clip=clip_entry("clip", need=13 * GB)))
    machine.free = 4 * GB + 1 * GB  # 1 GB beyond the reserve
    with pytest.raises(DoesNotFit, match="the build's whole figure, a size not measured here"):
        made.predict("clip", ask(width=1280, height=704, frames=121), never_gone)
    assert made._alone is None and not made.builds["clip"].running


def test_a_clip_waiting_to_run_alone_stops_when_its_caller_goes():
    made, machine = server()
    made.apply_plan(plan(clip=clip_entry("clip"), pic=picture_entry("pic")))
    drawing = machine.pipelines["/models/pic"]
    drawing.hold = threading.Event()
    picture = threading.Thread(target=made.predict, args=("pic", {"prompt": "x", "steps": 1}, never_gone))
    picture.start()
    assert drawing.inside.wait(5)
    looks = []

    def goes_soon():
        looks.append(1)
        return len(looks) > 5

    with pytest.raises(Cancelled, match="the caller went"):
        made.predict("clip", ask(), goes_soon)
    assert made._alone is None, "its claim on the machine let go"
    drawing.hold.set()
    picture.join(5)


def test_a_clip_that_waited_for_what_ran_to_end_still_waits_for_the_machines_figure_to_settle():
    """D222's wait counts from when what it waited for ended: the machine's figure lags what was
    just given back, and a clip that waited long must not be refused at its first look."""
    made, machine = server(settle_s=0.5)
    made.apply_plan(plan(clip=clip_entry("clip"), pic=picture_entry("pic")))
    drawing = machine.pipelines["/models/pic"]
    drawing.hold = threading.Event()
    picture = threading.Thread(target=made.predict, args=("pic", {"prompt": "x", "steps": 1}, never_gone))
    picture.start()
    assert drawing.inside.wait(5)
    answers = {}
    clip = threading.Thread(target=lambda: answers.setdefault("clip", made.predict("clip", ask(), never_gone)))
    clip.start()
    stage_one.until(lambda: made._alone is not None)
    time.sleep(0.7)  # longer than the settling wait, from when the clip came
    machine.free = made.reserve  # what the picture gave back is not counted yet
    drawing.hold.set()
    picture.join(5)
    threading.Timer(0.2, lambda: setattr(machine, "free", 40 * GB)).start()
    clip.join(10)
    assert answers.get("clip", {}).get("frames") == 5, "it waited for the figure, then ran"


def test_a_clip_for_a_build_not_loaded_waits_for_a_clip_running_alone_rather_than_being_refused():
    made, machine = server()
    made.apply_plan(plan(a=clip_entry("a"), b=clip_entry("b", pinned=False)))
    first = machine.pipelines["/models/a"]
    first.hold = threading.Event()
    running = threading.Thread(target=made.predict, args=("a", ask(), never_gone))
    running.start()
    assert first.inside.wait(5) and made._alone is made.builds["a"]
    answers = {}
    waiting = threading.Thread(target=lambda: answers.setdefault("b", made.predict("b", ask(), never_gone)))
    waiting.start()
    time.sleep(0.3)
    assert waiting.is_alive() and not made.builds["b"].loaded, "it waits; nothing loads while a clip runs alone"
    first.hold.set()
    running.join(5)
    waiting.join(10)
    assert answers["b"]["frames"] == 5


def test_the_first_clip_of_a_build_whose_load_was_not_measured_is_counted_at_the_plans_figure():
    """Not measured, what the build holds was taken as its whole figure, leaving nothing as its
    working memory: its first clip, alone, is counted at the plan's figure, not at its frames alone."""
    made, machine = server(available=40 * GB, reserve=4 * GB)
    made.apply_plan(plan(clip=clip_entry("clip", need=13 * GB)))
    build = made.builds["clip"]
    build.measured, build.known_held, build.held = False, 0, build.need
    machine.free = 4 * GB + 6 * GB
    with pytest.raises(DoesNotFit, match=r"needs 13\.0 GB — the build's whole figure"):
        made.predict("clip", ask(), never_gone)
    machine.free = 4 * GB + 14 * GB
    assert made.predict("clip", ask(), never_gone)["frames"] == 5


def test_a_clips_figure_is_kept_even_where_its_builds_load_was_not_measured():
    made, _ = server()
    made.apply_plan(plan(clip=clip_entry("clip", takes=2 * GB)))
    made.builds["clip"].measured = False  # loaded beside another build's request
    made.predict("clip", ask(), never_gone)
    assert made.builds["clip"].by_clip == {(64 * 64, 5): 2 * GB}, "else every clip of it would run alone"


def test_a_clip_of_a_build_held_at_a_figure_stated_in_turns_is_counted_at_that_figure_less_what_it_holds():
    """D290, at the owner's numbers: Wan 2.1 VACE 14B in turns at the 37.5 GB its entry states, the
    half it holds 35.0 GB, Metal's working set 40.2 GB, a 2 GB reserve, 42.3 GB available before it
    loads (82 % of 48 GiB). Its load fits (37.5 within 38.2 and 40.3); a clip of 832×480 of a size not
    measured runs alone, counted at the build's working memory — 37.5 less the 35.0 it holds — and the
    frames it hands back, one more than asked, 32 bytes a pixel a frame: 2.7 GB at 16 (1 s at 16 fps,
    17 made), 3.5 GB at 80 (5 s at 16 fps, 81 made), 4.0 GB at 120 (5 s at the pool's default 24, 121
    made); 5.3 GB is available beyond the reserve."""
    made, machine = server(available=int(42.3 * GB), reserve=2 * GB)
    machine.runtime.recommended = int(40.2 * GB)
    made.apply_plan(plan(reserve=2 * GB, vace=clip_entry("vace", need=int(37.5 * GB), size=int(35.0 * GB))))
    build = made.builds["vace"]
    assert build.loaded and build.measured and build.held == int(35.0 * GB)
    assert build.figure == int(37.5 * GB) and build.working == int(2.5 * GB)
    pixels = 832 * 480
    counted = {}
    machine.free = 2 * GB + 1 * GB  # 1 GB beyond the reserve: each refused, saying what it is counted at
    for frames in (16, 80, 120):
        with pytest.raises(DoesNotFit, match="the build's whole figure, a size not measured here") as refused:
            made.predict("vace", ask(width=832, height=480, frames=frames, steps=1), never_gone)
        counted[frames] = refused.value.figures["need_bytes"]
    assert counted == {frames: int(2.5 * GB) + pytorch_server.clip_frames_bytes(pixels, frames) for frames in counted}
    assert [round(n / GB, 2) for n in counted.values()] == [2.72, 3.54, 4.05]
    assert pytorch_server.clip_frames_bytes(pixels, 16) == pixels * wan_frames(16) * 32, \
        "the frames the pipeline hands back, 17 for 16 asked — never fewer than it makes"
    machine.free = int(42.3 * GB) - int(35.0 * GB)  # as it was once the build loaded: 5.3 GB beyond the reserve
    made_clip = made.predict("vace", ask(width=832, height=480, frames=16, steps=1), never_gone)
    assert made_clip["frames"] == wan_frames(16)
    assert (pixels, 16) in build.by_clip, "what it took is that size's figure from now on"


def test_what_each_clip_size_took_is_kept_across_a_restart_for_the_same_build_only(tmp_path):
    path = tmp_path / "plan.json"
    made, _ = server(plan_path=str(path))
    raw = plan(clip=clip_entry("clip", takes=2 * GB))
    path.write_bytes(raw)
    made.read_plan_if_changed()
    made.predict("clip", ask(), never_gone)
    kept = json.loads((tmp_path / "plan.json.sizes.json").read_text())
    assert kept["builds"]["clip"]["by_clip"] == {f"{64 * 64}:5": 2 * GB}
    again, _ = server(plan_path=str(path))
    again.read_plan_if_changed()
    assert again.builds["clip"].by_clip == {(64 * 64, 5): 2 * GB}
    other = plan(clip=clip_entry("clip", takes=2 * GB, dtype="float16"))
    path.write_bytes(other)
    third, _ = server(plan_path=str(path))
    third.read_plan_if_changed()
    assert third.builds["clip"].by_clip == {}, "another build under the same name knows nothing"


def tiling(made, machine):
    """The server's loader as `load_pipeline` says what it found: a decoder that tiles."""
    def loader(entry, runtime):
        loaded = machine.loader(entry, runtime)
        loaded.decodes_in_tiles = True
        return loaded

    made.loader = loader


def test_tiled_and_whole_clip_figures_are_kept_apart_and_an_older_reader_sees_only_whole_ones(tmp_path):
    """DTILES-DEFAULT: a whole decode takes more than a tiled one, so a tiled figure must never
    admit a whole clip — after `decode_in_tiles: false`, or on a server before it (gpm-agent 0.84.0)
    reading the same sizes file, which reads `by_clip` alone. Tiled figures go under `by_clip_tiled`."""
    path, sizes = tmp_path / "plan.json", tmp_path / "plan.json.sizes.json"
    path.write_bytes(plan(clip=clip_entry("clip", takes=2 * GB)))
    made, machine = server(plan_path=str(path))
    tiling(made, machine)
    made.read_plan_if_changed()
    made.predict("clip", ask(), never_gone)
    build = made.builds["clip"]
    assert build.by_clip_tiled == {(64 * 64, 5): 2 * GB} and build.by_clip == {}
    record = json.loads(sizes.read_text())["builds"]["clip"]
    assert record["by_clip"] == {} and record["by_clip_tiled"] == {f"{64 * 64}:5": 2 * GB}
    assert pytorch_server._kept_by_clip(record.get("by_clip")) == {}, \
        "what gpm-agent 0.84.0 reads of it: no tiled figure taken for a whole one"
    # Kept across a restart, apart.
    again, machine = server(plan_path=str(path))
    tiling(again, machine)
    again.read_plan_if_changed()
    assert again.builds["clip"].by_clip_tiled == {(64 * 64, 5): 2 * GB} and again.builds["clip"].by_clip == {}
    # Said `false`: decoded whole, its tiled figure not used — a size never measured, so it runs alone.
    path.write_bytes(plan(clip=clip_entry("clip", takes=3 * GB, decode_in_tiles=False)))
    again.read_plan_if_changed()
    whole = again.builds["clip"]
    assert whole.loaded and whole.clip_working(64 * 64, 5) is None
    again.predict("clip", ask(), never_gone)
    assert whole.by_clip == {(64 * 64, 5): 3 * GB} and whole.by_clip_tiled == {(64 * 64, 5): 2 * GB}
    record = json.loads(sizes.read_text())["builds"]["clip"]
    assert record["by_clip"] == {f"{64 * 64}:5": 3 * GB} and record["by_clip_tiled"] == {f"{64 * 64}:5": 2 * GB}


def test_clip_figures_kept_by_a_server_before_tiles_by_default_are_read_as_tiled_ones_alone(tmp_path):
    """A sizes file of gpm-agent 0.84.0 or older keeps every clip under `by_clip`, a build saying
    `decode_in_tiles: true` its tiled ones among them: read as tiled figures alone — an over-count
    where they were whole — and a whole clip is measured again (DTILES-DEFAULT)."""
    path, sizes = tmp_path / "plan.json", tmp_path / "plan.json.sizes.json"
    path.write_bytes(plan(clip=clip_entry("clip", takes=2 * GB, decode_in_tiles=False)))
    made, _ = server(plan_path=str(path))
    made.read_plan_if_changed()
    made.predict("clip", ask(), never_gone)
    kept = json.loads(sizes.read_text())
    del kept["builds"]["clip"]["by_clip_tiled"]  # as an older server wrote it
    sizes.write_text(json.dumps(kept))
    again, _ = server(plan_path=str(path))
    again.read_plan_if_changed()
    assert again.builds["clip"].by_clip == {} and again.builds["clip"].by_clip_tiled == {(64 * 64, 5): 2 * GB}
    assert pytorch_server._kept_clips({"by_clip": {"4096:5": 1}, "by_clip_tiled": {}}) == ({(4096, 5): 1}, {})


@pytest.mark.parametrize("kept", [{"4096:5": 1}, {"4096": 1, "x:5": 2, "4096:0": 3, "4096:5": -1, "4096:5:1": 4}])
def test_clip_figures_are_read_only_in_their_own_shape(kept):
    found = pytorch_server._kept_by_clip(kept)
    assert found == ({(4096, 5): 1} if kept == {"4096:5": 1} else {})


# --- a clip's build in turns (D262) ---


class WanText:
    """Wan's text half: encodes the prompt and the negative one, as its pipeline does."""

    def __call__(self, prompt=None, negative_prompt=None, max_sequence_length=512, num_frames=81):
        raise AssertionError("the text half never draws")

    def encode_prompt(self, prompt, negative_prompt=None, do_classifier_free_guidance=True, max_sequence_length=226):
        self.asked = (prompt, negative_prompt, do_classifier_free_guidance, max_sequence_length)
        negative = f"negative:{negative_prompt or ''}" if do_classifier_free_guidance else None
        return f"embeds:{prompt}", negative


class WanDrawing:
    def __init__(self):
        self.calls = []

    def __call__(self, num_inference_steps=50, num_frames=81, **kwargs):
        self.calls.append({**kwargs, "num_inference_steps": num_inference_steps, "num_frames": num_frames})
        return types.SimpleNamespace(frames=numpy.zeros((1, wan_frames(num_frames), 32, 32, 3), dtype=numpy.float32))


WAN_INDEX = {"_class_name": "WanImageToVideoPipeline", "scheduler": ["diffusers", "UniPCMultistepScheduler"],
             "text_encoder": ["transformers", "UMT5EncoderModel"], "tokenizer": ["transformers", "T5TokenizerFast"],
             "image_processor": ["transformers", "CLIPImageProcessor"],
             "transformer": ["diffusers", "WanTransformer3DModel"], "transformer_2": [None, None],
             "vae": ["diffusers", "AutoencoderKLWan"]}


def test_a_clips_build_in_turns_encodes_both_prompts_alone_and_draws_from_them_with_its_picture(tmp_path):
    (tmp_path / "model_index.json").write_text(json.dumps(WAN_INDEX))
    loads = []

    def load(entry, runtime, leave_out=()):
        loads.append(frozenset(leave_out))
        return WanText() if "transformer" in leave_out else WanDrawing()

    entry = {**clip_entry("wan", pipeline="WanImageToVideoPipeline"), "path": str(tmp_path), "turns": ["text_encoder"]}
    made = pytorch_server.ClipInTurns(entry, Runtime(), load=load)
    assert loads[0] == {"text_encoder", "tokenizer"}, "the image half keeps its image processor"
    picture = object()
    made(prompt="a kite", negative_prompt="fog", num_inference_steps=4, width=64, height=64, num_frames=5,
         guidance_scale=5.0, generator="g", image=picture, output_type="np")
    assert loads[1] == {"transformer", "vae", "image_processor"}, "the text half alone: no drawing models"
    drawn = made.image.calls[-1]
    assert drawn["prompt_embeds"] == "embeds:a kite" and drawn["negative_prompt_embeds"] == "negative:fog"
    assert drawn["image"] is picture and drawn["num_frames"] == 5 and drawn["output_type"] == "np"
    assert "prompt" not in drawn and "negative_prompt" not in drawn, "the image half is never given the text"
    made(prompt="a kite", num_inference_steps=4, width=64, height=64, num_frames=5, guidance_scale=1.0)
    assert "negative_prompt_embeds" not in made.image.calls[-1], "unguided: no negative prompt to draw from"
    out = pytorch_server.text_to_video(made, ask(), Runtime(), lambda *_: None)
    assert out["frames"] == 5 and out["steps"] == 3


def test_a_clips_step_is_checked_once_the_device_has_done_it():
    """On a Mac PyTorch queues a pipeline's steps without waiting for them (D311): each step's end
    waits for the device's queued work, then checks the request — so a caller gone is seen at the
    step the device is at. The check before the first step, and each frame's, wait for nothing."""
    said = []
    runtime = Runtime()
    runtime.finish_queued = lambda: said.append("waited")
    pytorch_server.text_to_video(FakeWan(runtime), ask(steps=2), runtime,
                                 lambda done=None, total=None: said.append(f"checked {done}"))
    assert said[:5] == ["checked 0", "waited", "checked 1", "waited", "checked 2"], said
    # Its frames, encoded from memory, are checked each without a wait: the wait is the whole
    # device's, other builds' steps included.
    assert said[5:] and set(said[5:]) == {"checked None"}, said


def test_every_pipeline_a_task_may_load_in_turns_has_its_encoding_here():
    for name, task in pytorch_builds.tasks().items():
        # A model package's task (speech, D265) loads nothing in turns.
        assert set(task.get("in_turns", {}).get("pipelines", ())) <= set(pytorch_server.ENCODERS), name


# --- a clip's sound, a picture or none, and a build that draws unguided (D297) ---


def kandinsky_entry(name="sound", **extra):
    """A Kandinsky 6 TI2VA build's plan entry: its own pipeline takes a picture or none; distilled."""
    return clip_entry(name, pipeline="Kandinsky6TI2VAPipeline", **{"start_picture": True, "unguided": True, **extra})


def read_sound(data: bytes):
    """A clip's sound read back with PyAV: its codec, rate, channels and samples — None where it has none."""
    with av.open(io.BytesIO(data)) as container:
        if not container.streams.audio:
            return None
        stream = container.streams.audio[0]
        samples = sum(frame.samples for frame in container.decode(stream))
        context = stream.codec_context
        return context.name, context.sample_rate, len(context.layout.channels), samples


def test_the_servers_sound_and_picture_tables_are_the_tasks_lists():
    """Each a decision read in the library's source, said once in the task's list and held equal here."""
    assert set(pytorch_server.CLIP_SOUND) == set(TASK["sound"]["pipelines"])
    assert set(pytorch_server.PICTURE_OR_NONE) == set(TASK["start_picture"]["optional"]["pipelines"])
    assert all(type(n) is int and n > 0 for n in pytorch_server.PICTURE_OR_NONE.values())
    assert set(pytorch_server.CLIP_SOUND) | set(pytorch_server.PICTURE_OR_NONE) <= set(TASK["pipelines"])
    assert {spec["audio"] for spec in pytorch_server.CLIP_ENCODERS.values()} <= {"aac", "libopus"}, \
        "a sound encoder every player of its container reads"
    assert (pytorch_server.sound_rate("aac", 44_100), pytorch_server.sound_rate("libopus", 44_100),
            pytorch_server.sound_rate("aac", 50_000), pytorch_server.sound_rate("libopus", 96_000)) == \
        (44_100, 48_000, 64_000, 48_000), "its own rate where the encoder takes it, else the next it takes up"


def test_a_clip_from_a_build_that_makes_sound_carries_it_at_its_rate_cut_to_its_frames():
    """The pipeline is told the clip's frame rate (a float, as its call takes it) and its sound — a
    little longer than its frames, as Kandinsky 6's is — goes in the clip as AAC, cut to the frames."""
    made, machine = server()
    made.apply_plan(plan(sound=kandinsky_entry()))
    out = made.predict("sound", ask(frames=8), never_gone)
    pipeline = machine.pipelines["/models/sound"]
    assert pipeline.frame_rates == [8.0, 8.0] and type(pipeline.frame_rates[-1]) is float, \
        "warmed up and drawn at the clip's own rate"
    clip = base64.b64decode(out["video"])
    assert read_clip(clip) == (9, 64, 64, "h264"), "its frames as any clip's: 8 asked, 9 made"
    assert read_sound(clip) == ("aac", 44_100, 1, round(9 * 44_100 / 8)), \
        "AAC at its own rate, one channel, exactly as long as the 9 frames it made at 8 a second"
    assert (out["audio_rate"], out["audio_channels"]) == (44_100, 1)
    assert set(out) == {"video", "format", "frames", "fps", "width", "height", "seed", "steps", "seconds",
                        "audio_rate", "audio_channels"}


def test_a_clip_from_a_build_that_makes_no_sound_is_as_it_was():
    made, machine = server()
    made.apply_plan(plan(clip=clip_entry("clip")))
    out = made.predict("clip", ask(), never_gone)
    assert read_sound(base64.b64decode(out["video"])) is None and "audio_rate" not in out
    # A pipeline off the list is never told a frame rate nor read for sound, whatever it hands back.
    noisy = FakeKandinsky6(Runtime())
    out = pytorch_server.text_to_video(noisy, ask(), Runtime(), lambda *_: None)
    assert noisy.frame_rates == [24.0], "its own default: never told the clip's rate"
    assert read_sound(base64.b64decode(out["video"])) is None and "audio_channels" not in out


class FakeSoundWithoutSwitch(FakeKandinsky6):
    """A pipeline that makes its clip's sound, as Kandinsky 6's does, but whose call has no switch to
    make none: its sound is made, and is left out of a clip asked for without it."""

    def __call__(self, prompt=None, image=None, negative_prompt=None, height=512, width=768, num_frames=121,
                 frame_rate=24.0, num_inference_steps=50, guidance_scale=5.0, generator=None, output_type="pil",
                 callback_on_step_end=None):
        return super().__call__(prompt, image, negative_prompt, height, width, num_frames, frame_rate,
                                num_inference_steps, guidance_scale, generator, output_type, callback_on_step_end)


def test_a_clip_asked_for_without_sound_has_no_sound_stream_and_kandinsky6_draws_none():
    """D376: `sound: false` reaches the pipeline as its own switch (`sample_audio=False`,
    diffusers 0.43.0's Kandinsky 6), so no sound is drawn, and the clip is muxed with frames alone."""
    made, machine = server()
    made.apply_plan(plan(sound=kandinsky_entry()))
    pipeline = machine.pipelines["/models/sound"]
    out = made.predict("sound", ask(frames=8, sound=False), never_gone)
    assert pipeline.sample_audio[-1] is False, "told its own switch: no sound drawn"
    clip = base64.b64decode(out["video"])
    assert read_clip(clip) == (9, 64, 64, "h264") and read_sound(clip) is None, "its frames, and no sound stream"
    assert "audio_rate" not in out and "audio_channels" not in out
    # `sound: true` is its own way: told nothing, its sound in the clip.
    out = made.predict("sound", ask(frames=8, sound=True), never_gone)
    assert pipeline.sample_audio[-1] is True
    assert read_sound(base64.b64decode(out["video"])) == ("aac", 44_100, 1, round(9 * 44_100 / 8))


def test_a_pipeline_without_a_switch_makes_its_sound_and_it_is_left_out():
    noisy = FakeSoundWithoutSwitch(Runtime())
    out = pytorch_server.text_to_video(noisy, ask(frames=8, sound=False), Runtime(), lambda *_: None,
                                       sound="audio_sample_rate")
    assert read_sound(base64.b64decode(out["video"])) is None and "audio_rate" not in out
    assert noisy.sample_audio == [True], "made, as it always is: its call has no switch"
    out = pytorch_server.text_to_video(noisy, ask(frames=8), Runtime(), lambda *_: None, sound="audio_sample_rate")
    assert read_sound(base64.b64decode(out["video"]))[0] == "aac", "asked nothing, its sound is in the clip"


def test_a_build_that_makes_no_sound_takes_sound_false_and_hands_back_what_it_always_does():
    made, machine = server()
    made.apply_plan(plan(clip=clip_entry("clip")))
    out = made.predict("clip", ask(sound=False), never_gone)
    assert read_sound(base64.b64decode(out["video"])) is None
    assert "sample_audio" not in machine.pipelines["/models/clip"].calls[-1], "a pipeline off the list is told nothing"


@pytest.mark.parametrize("value", ["no", "false", 0, 1, None])
def test_sound_is_a_boolean_or_left_out(value):
    made, _ = server()
    made.apply_plan(plan(sound=kandinsky_entry()))
    if value is None:
        assert made.predict("sound", ask(sound=value), never_gone)["audio_rate"] == 44_100, "null is left out"
        return
    with pytest.raises(BadInput, match="sound is true or false"):
        made.predict("sound", ask(sound=value), never_gone)


def test_every_clips_build_says_it_takes_sound_false():
    """The pool sends `sound: false` only to a build whose engine says it takes it (`no_sound`):
    an older server refuses an input it does not know."""
    made, _ = server()
    made.apply_plan(plan(sound=kandinsky_entry(), clip=clip_entry("clip")))
    rows = {row["id"]: row for row in made.describe()["data"]}
    assert rows["sound"]["inputs"] == ["image", "no_sound"] and rows["clip"]["inputs"] == ["no_sound"]
    assert SHAPE["sound"] == {"type": "boolean"}


@pytest.mark.parametrize("channels", [1, 2])
def test_each_codecs_sound_encoder_carries_a_clips_sound_that_reads_back(channels):
    """D264's codecs, each with its sound's: AAC beside H.264 and AV1, Opus beside VP9 (48 kHz, its own)."""
    frames = numpy.zeros((6, 32, 48, 3), dtype=numpy.uint8)
    wave = (0.5 * numpy.sin(numpy.linspace(0, 400, 30_000))).astype(numpy.float32)
    sound = (numpy.stack([wave] * channels), 24_000)
    for codec, (heard_as, rate) in {"libx264": ("aac", 24_000), "libvpx-vp9": ("opus", 48_000),
                                    "libsvtav1": ("aac", 24_000)}.items():
        try:
            av.codec.Codec(codec, "w")
            av.codec.Codec(pytorch_server.CLIP_ENCODERS[codec]["audio"], "w")
        except Exception:  # noqa: BLE001 — an encoder this PyAV's build does not carry
            continue
        clip, _, count, *_ = pytorch_server.encode_clip(frames, 8, lambda: None, codec=codec, sound=sound)
        name, heard_rate, heard_channels, samples = read_sound(clip)
        assert (name, heard_rate, heard_channels) == (heard_as, rate, channels), codec
        assert abs(samples / heard_rate - 6 / 8) < 0.01, f"{codec}: cut to its 6 frames at 8 a second"
        assert count == 6 and read_clip(clip)[0] == 6


def test_a_long_clips_sound_lies_beside_its_frames_in_the_file_and_is_exactly_as_long():
    """Fed a frame's worth after each frame: past a muxer's 10 s interleaving window the file still
    holds sound and frames side by side — a player streaming it never waits on one for the other —
    and the sound, stamped at its own place, is cut exactly to the frames' 15 seconds."""
    rate, frames = 16_000, numpy.zeros((120, 32, 32, 3), dtype=numpy.uint8)
    wave = (0.5 * numpy.sin(numpy.arange(16 * rate) * 0.1)).astype(numpy.float32)[None]
    clip, *_ = pytorch_server.encode_clip(frames, 8, lambda: None, sound=(wave, rate))
    assert read_sound(clip) == ("aac", rate, 1, 15 * rate)
    with av.open(io.BytesIO(clip)) as container:
        # By their bytes' place in the file: the demuxer of a file it can seek reorders by time.
        laid = sorted((packet.pos, packet.stream.type, float(packet.dts * packet.time_base))
                      for packet in container.demux() if packet.dts is not None and packet.size)
    latest, worst = {"video": 0.0, "audio": 0.0}, 0.0
    for _, kind, at in laid:
        latest[kind] = max(latest[kind], at)
        worst = max(worst, abs(latest["video"] - latest["audio"]))
    # All the sound after all the frames lies 4.5 s apart here; fed after each frame, 0.35 s.
    assert min(latest.values()) > 14 and worst < 1, f"sound and frames {worst:.1f} s apart in the file"


def test_a_clips_sound_shorter_than_its_frames_is_never_lengthened():
    short = (numpy.zeros((1, 4000), dtype=numpy.float32), 16_000)  # a quarter second beside 0.75 s of frames
    clip, *_ = pytorch_server.encode_clip(numpy.zeros((6, 32, 32, 3), dtype=numpy.uint8), 8, lambda: None,
                                          sound=short)
    assert read_sound(clip) == ("aac", 16_000, 1, 4000)


class Tensor:
    """A tensor on the GPU, as PyTorch's: copied off it at 32 bits."""

    def __init__(self, array):
        self.array = array

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.array


@pytest.mark.parametrize(("audio", "rate", "words"), [
    (None, 44_100, "no sound"),
    ([], 44_100, "no sound"),
    ([numpy.zeros((3, 10))], 44_100, "one or two channels"),
    ([numpy.zeros((1, 2, 10))], 44_100, "one or two channels"),
    ([numpy.array([0.0, numpy.nan])], 44_100, "not numbers"),
    ([numpy.zeros(10)], 4_000, "rate"),
    ([numpy.zeros(10)], 400_000, "rate"),
    ([numpy.zeros(10)], True, "rate"),
    ([numpy.zeros(10)], 44_100.0, "rate"),
    ([numpy.zeros(10)], None, "rate"),
])
def test_sound_a_pipeline_hands_back_of_another_shape_or_rate_is_never_put_in_a_clip(audio, rate, words):
    """The build's output at fault, as a picture of the wrong shape is: the run's, never the machine's."""
    with pytest.raises(pytorch_server.OutputFault, match=words):
        pytorch_server.clip_sound(types.SimpleNamespace(audio=audio), rate)


def test_a_pipelines_sound_is_read_off_its_tensor_as_channels_within_one():
    samples, rate = pytorch_server.clip_sound(
        types.SimpleNamespace(audio=[Tensor(numpy.array([0.5, 2.0, -3.0]))]), numpy.int64(44_100))
    assert rate == 44_100 and type(rate) is int
    assert samples.dtype == numpy.float32 and samples.tolist() == [[0.5, 1.0, -1.0]], "one channel, clipped to [-1, 1]"


def test_a_build_distilled_to_draw_without_guidance_draws_at_one_and_is_refused_more_or_a_negative_prompt():
    made, machine = server()
    made.apply_plan(plan(sound=kandinsky_entry(pinned=False)))
    for more, words in (({"guidance": 5.0}, "guidance of 1 or none"), ({"negative_prompt": "fog"}, "no negative")):
        with pytest.raises(BadInput, match=words):
            made.predict("sound", ask(**more), never_gone)
    assert machine.loaded == [], "refused before it is loaded"
    made.predict("sound", ask(), never_gone)
    made.predict("sound", ask(guidance=0.5), never_gone)
    pipeline = machine.pipelines["/models/sound"]
    assert [call["guidance"] for call in pipeline.calls] == [1.0, 1.0, 1.0], \
        "warmed up and drawn at 1, never at its pipeline's own 5"
    assert set(made.builds["sound"].by_clip) == {(64 * 64, 5)}, "it never draws with guidance: its clips are measured"
    assert pytorch_server.warm_up_of(kandinsky_entry())["guidance"] == 1.0
    assert "guidance" not in pytorch_server.warm_up_of(clip_entry("wan")), "any other build: its pipeline's own"
    # A build that draws with guidance is measured only where it does, as before (D233).
    made.apply_plan(plan(clip=clip_entry("clip")))
    made.predict("clip", ask(guidance=1.0), never_gone)
    assert made.builds["clip"].by_clip == {}


def test_a_build_that_draws_without_guidance_says_so_beside_what_it_takes():
    """D326: the server says on the build's row of its `/v1/models` that it draws without
    guidance, beside its `inputs`, from the plan it applied — so the pool sends it no job asking for
    guidance. A build that draws with guidance says nothing of it."""
    made, _ = server()
    made.apply_plan(plan(sound=kandinsky_entry(pinned=False), clip=clip_entry("clip", pinned=False)))
    rows = {row["id"]: row for row in made.describe()["data"]}
    assert rows["sound"]["inputs"] == ["image", "no_sound"] and rows["sound"]["unguided"] is True
    assert rows["clip"]["inputs"] == ["no_sound"] and "unguided" not in rows["clip"]


def test_a_loaded_clips_build_says_whether_its_decoder_decodes_in_tiles():
    """DTILES-DEFAULT: beside what it takes, once loaded — as its entry says, else as its load found;
    a build not loaded, or a picture's, says nothing of it."""
    made, machine = server()
    original = machine.loader

    def loader(entry, runtime):
        loaded = original(entry, runtime)
        loaded.decodes_in_tiles = entry["path"] == "/models/found"  # what `load_pipeline` found
        return loaded

    made.loader = loader
    made.apply_plan(plan(found=clip_entry("found", GB), whole=clip_entry("whole", GB),
                         said=clip_entry("said", GB, decode_in_tiles=True),
                         out=clip_entry("out", GB, decode_in_tiles=False),
                         idle=clip_entry("idle", GB, pinned=False), picture=picture_entry("picture", GB)))
    rows = {row["id"]: row for row in made.describe()["data"]}
    assert {tag: rows[tag].get("decode_in_tiles") for tag in rows} == {
        "found": True, "whole": False, "said": True, "out": False, "idle": None, "picture": None}


@pytest.mark.parametrize("entry", [clip_entry("c", unguided=False), clip_entry("c", unguided="yes"),
                                   picture_entry("p", unguided=True)])
def test_only_a_clips_build_says_it_draws_without_guidance_and_only_as_true(entry):
    with pytest.raises(pytorch_server.ModelFault, match="without guidance"):
        pytorch_server._checked_entry("b", entry)


def test_a_build_whose_own_pipeline_starts_from_a_picture_or_none_takes_either_counting_the_picture_as_frames():
    made, machine = server()
    made.apply_plan(plan(sound=kandinsky_entry(), silent=kandinsky_entry("silent", start_picture=False,
                                                                         pinned=False)))
    assert "image" not in pytorch_server.warm_up_of(kandinsky_entry()), "it requires no picture: warmed up from words"
    made.predict("sound", ask(), never_gone)
    pipeline = machine.pipelines["/models/sound"]
    made.predict("sound", ask(image=png(96, 64)), never_gone)
    assert pipeline.pictures[:2] == [None, None] and pipeline.pictures[-1].size == (96, 64), \
        "from words, then from the picture — by its own pipeline, none built from it"
    assert set(made.builds["sound"].by_clip) == {(64 * 64, 5), (64 * 64, 5 + 4)}, \
        "a clip from a picture measured as its frames and the picture's 4 drawn after them"
    with pytest.raises(BadInput, match="takes no picture"):
        made.predict("silent", ask(image=png(64, 64)), never_gone)
    assert "/models/silent" not in machine.loaded, "a build whose model takes no picture refuses one before it loads"


K6_INDEX = {"_class_name": "Kandinsky6TI2VAPipeline", "transformer": ["diffusers", "Kandinsky6Transformer3DModel"],
            "vae": ["diffusers", "AutoencoderKLHunyuanVideo"], "scheduler": ["diffusers", "PiflowScheduler"],
            "text_encoder": ["transformers", "Qwen2_5_VLForConditionalGeneration"],
            "tokenizer": ["transformers", "Qwen2_5_VLProcessor"], "text_encoder_2": ["transformers", "CLIPTextModel"],
            "tokenizer_2": ["transformers", "CLIPTokenizer"], "_kandinsky6": {"format_version": 1},
            "audio_vae": ["diffusers", "MMAudioVAE"], "vocoder": ["diffusers", "MMAudioVocoder"]}


class Kandinsky6Text:
    """Kandinsky 6's text half, encoding as its pipeline does: Qwen's tokens padded to its longest
    sequence with their mask (the prompt's own first), and CLIP's pooled embedding."""

    def __call__(self, prompt=None, max_sequence_length=1024, frame_rate=24.0):
        raise AssertionError("the text half never draws")

    def encode_prompt(self, prompt, negative_prompt=None, do_classifier_free_guidance=True, max_sequence_length=1024,
                      **_):
        self.asked = getattr(self, "asked", []) + [(prompt, negative_prompt, do_classifier_free_guidance,
                                                    max_sequence_length)]

        def one(text, tokens):
            embeds, mask = numpy.zeros((1, 12, 4), dtype=numpy.float32), numpy.zeros((1, 12), dtype=bool)
            embeds[:, :tokens], mask[:, :tokens] = 1.0, True
            return embeds, f"pooled:{text}", mask

        negative = one(negative_prompt or "its own", 3) if do_classifier_free_guidance else (None, None, None)
        return (*one(prompt, 5), *negative)


class Kandinsky6Drawing(WanDrawing):
    audio_sample_rate = 16_000

    def __call__(self, num_inference_steps=50, num_frames=121, **kwargs):
        made = super().__call__(num_inference_steps=num_inference_steps, num_frames=num_frames, **kwargs)
        audio = numpy.zeros((1, 16_000), dtype=numpy.float32)
        return types.SimpleNamespace(frames=made.frames, audio=audio)


def test_kandinsky6_in_turns_hands_its_image_half_the_prompts_own_tokens_its_pooled_embedding_and_frame_rate(tmp_path):
    """Its call takes no padding mask with embeddings handed to it: each is cut to the prompt's own
    tokens, which is what the mask would have hidden (D297)."""
    (tmp_path / "model_index.json").write_text(json.dumps(K6_INDEX))
    loads, text = [], Kandinsky6Text()

    def load(entry, runtime, leave_out=()):
        loads.append(frozenset(leave_out))
        return text if "transformer" in leave_out else Kandinsky6Drawing()

    entry = {**kandinsky_entry("k6"), "path": str(tmp_path), "turns": ["text_encoder", "text_encoder_2"]}
    made = pytorch_server.ClipInTurns(entry, Runtime(), load=load)
    assert loads[0] == {"text_encoder", "text_encoder_2", "tokenizer", "tokenizer_2"}, "the text half: both encoders"
    out = pytorch_server.text_to_video(made, ask(guidance=1.0), Runtime(), lambda *_: None,
                                       **pytorch_server.clip_options(entry))
    assert loads[1] == {"transformer", "vae", "audio_vae", "vocoder"}, "the drawing half, its sound's models with it"
    drawn = made.image.calls[-1]
    assert drawn["prompt_embeds"].shape == (1, 5, 4) and drawn["prompt_embeds"].all(), "its own 5 tokens, no padding"
    assert drawn["pooled_prompt_embeds"] == "pooled:a red kite over the sea"
    assert text.asked[-1] == ("a red kite over the sea", None, False, 1024), "at its own longest sequence, unguided"
    assert "negative_prompt_embeds" not in drawn and "prompt" not in drawn
    assert drawn["frame_rate"] == 8.0 and (out["audio_rate"], out["audio_channels"]) == (16_000, 1)
    # Guided — a build of it not distilled: the negative prompt's own tokens and pooled embedding too.
    made(prompt="a kite", negative_prompt="fog", num_inference_steps=2, width=64, height=64, num_frames=5,
         guidance_scale=5.0, frame_rate=8.0)
    drawn = made.image.calls[-1]
    assert drawn["negative_prompt_embeds"].shape == (1, 3, 4) and drawn["negative_pooled_prompt_embeds"] == "pooled:fog"


def test_kandinsky6_in_turns_hands_its_image_half_sample_audio_false_for_a_clip_without_sound(tmp_path):
    """D376: a Kandinsky 6 build served in turns passes its own switch to the drawing half."""
    (tmp_path / "model_index.json").write_text(json.dumps(K6_INDEX))
    text = Kandinsky6Text()

    def load(entry, runtime, leave_out=()):
        return text if "transformer" in leave_out else Kandinsky6Drawing()

    entry = {**kandinsky_entry("k6"), "path": str(tmp_path), "turns": ["text_encoder", "text_encoder_2"]}
    made = pytorch_server.ClipInTurns(entry, Runtime(), load=load)
    out = pytorch_server.text_to_video(made, ask(guidance=1.0, sound=False), Runtime(), lambda *_: None,
                                       **pytorch_server.clip_options(entry))
    assert made.image.calls[-1]["sample_audio"] is False and "audio_rate" not in out
    assert read_sound(base64.b64decode(out["video"])) is None
    pytorch_server.text_to_video(made, ask(guidance=1.0), Runtime(), lambda *_: None,
                                 **pytorch_server.clip_options(entry))
    assert "sample_audio" not in made.image.calls[-1], "asked nothing, told nothing: its own way"


@pytest.mark.parametrize("mask", [[[True, False, True]], [[False, True]], [[True], [True]], [[False, False]],
                                  numpy.zeros((1, 0), dtype=bool)])
def test_a_padding_mask_other_than_one_prompts_tokens_then_padding_is_the_builds_fault(mask):
    with pytest.raises(pytorch_server.ModelFault, match="padding mask"):
        pytorch_server._unpadded(numpy.zeros((1, 3, 2)), numpy.array(mask))
    embeds = numpy.zeros((1, 3, 2))
    assert pytorch_server._unpadded(embeds, None) is embeds, "nothing padded: as it is"


# --- over HTTP: the stream of step events (D262) ---


@pytest.fixture
def http_server(monkeypatch):
    monkeypatch.setattr(pytorch_server, "KEEPALIVE_S", 0.05)
    made, machine = server()
    made.apply_plan(plan(clip=clip_entry("clip", step_delay_s=0.04), slow=clip_entry("slow", step_delay_s=0.3)))
    listening = pytorch_server.serve(made, 0)
    threading.Thread(target=listening.serve_forever, daemon=True).start()
    yield made, machine, f"http://127.0.0.1:{listening.server_address[1]}"
    listening.shutdown()


def stream_lines(url, body):
    with httpx.Client(base_url=url, timeout=10) as client, client.stream("POST", "/v1/predict", json=body) as answer:
        assert answer.status_code == 200 and answer.headers["content-type"] == "application/x-ndjson"
        return [json.loads(line) for line in answer.iter_lines() if line.strip()]


def test_a_clip_asked_with_progress_streams_its_steps_keep_alives_and_then_the_clip(http_server):
    made, machine, url = http_server
    lines = stream_lines(url, {"model": "clip", "inputs": ask(steps=6), "progress": True, "deadline_s": 3600})
    steps = [line for line in lines if "step" in line]
    assert steps == [{"step": n, "steps": 6} for n in range(7)]
    assert {} in lines, "a keep-alive between steps"
    last = lines[-1]
    assert last["model"] == "clip" and last["outputs"]["format"] == "mp4"
    assert read_clip(base64.b64decode(last["outputs"]["video"]))[:3] == (5, 64, 64)


def test_a_refusal_before_the_stream_begins_is_a_plain_answer(http_server, monkeypatch):
    _, _, url = http_server
    monkeypatch.setattr(pytorch_server, "KEEPALIVE_S", 30)  # no keep-alive line goes out before it
    with httpx.Client(base_url=url, timeout=10) as client:
        refused = client.post("/v1/predict", json={"model": "clip", "inputs": {**ask(), "frames": 999}, "progress": True})
        assert refused.status_code == 400 and "frames is from 1 to 241" in refused.json()["error"]["message"]
        missing = client.post("/v1/predict", json={"model": "nobody", "inputs": ask(), "progress": True})
        assert missing.status_code == 404


def test_a_refusal_before_the_stream_begins_leaves_the_connection_open_for_the_next_request(http_server, monkeypatch):
    """A plain refusal is a whole answer of known length: the connection carries the caller's next
    request, as the pool's router — which keeps its connections — sends it. Asked on one raw
    socket, which retries nothing, unlike a client library."""
    _, _, url = http_server
    monkeypatch.setattr(pytorch_server, "KEEPALIVE_S", 30)  # no keep-alive line goes out before it
    host, port = url.split("//", 1)[1].rstrip("/").split(":")

    def post(raw, body: dict) -> str:
        data = json.dumps(body).encode()
        raw.sendall(b"POST /v1/predict HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                    b"Content-Length: %d\r\n\r\n%s" % (len(data), data))
        head, _, rest = raw.recv(65536).partition(b"\r\n\r\n")
        length = int(re.search(rb"content-length: *(\d+)", head.lower()).group(1))
        while len(rest) < length:
            more = raw.recv(65536)
            assert more, "the server closed the connection before the whole answer"
            rest += more
        return head.decode().lower()

    with socket.create_connection((host, int(port)), timeout=10) as raw:
        first = post(raw, {"model": "clip", "inputs": {**ask(), "frames": 999}, "progress": True})
        assert first.startswith("http/1.1 400") and "connection: close" not in first
        time.sleep(0.3)  # time for a server that meant to close it to have closed it
        second = post(raw, {"model": "nobody", "inputs": ask(), "progress": True})
        assert second.startswith("http/1.1 404")


def test_a_body_too_large_says_it_closes_the_connection(http_server):
    """The body is never read, so the connection cannot carry another request: said in the
    answer, so a client that keeps connections does not send its next one into it."""
    _, _, url = http_server
    host, port = url.split("//", 1)[1].rstrip("/").split(":")
    with socket.create_connection((host, int(port)), timeout=10) as raw:
        raw.sendall(b"POST /v1/predict HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                    b"Content-Length: %d\r\n\r\n{}" % (pytorch_server.MAX_BODY + 1))
        head = raw.recv(65536).split(b"\r\n\r\n", 1)[0].decode().lower()
    assert head.startswith("http/1.1 413") and "\r\nconnection: close" in head


def test_a_clip_that_cannot_be_handed_back_is_the_runs_failure_not_a_machine_with_no_room(http_server, monkeypatch):
    """Running it again would make the same clip: said as `model_fault`, which the runner fails
    the job on, never `not_loaded`, which it would queue again."""
    _, _, url = http_server
    monkeypatch.setattr(pytorch_server, "MOST_CLIP_BYTES", 10)
    lines = stream_lines(url, {"model": "clip", "inputs": ask(), "progress": True})
    assert lines[-1]["error"]["type"] == "model_fault" and "more than this server hands back" in \
        lines[-1]["error"]["message"]


def test_a_clips_line_is_written_in_pieces_and_reads_back_as_one_json_line():
    video = base64.b64encode(bytes(range(256)) * 9000).decode()
    answer = {"model": "m", "outputs": {"video": video, "format": "mp4", "frames": 5}}
    length, parts = pytorch_server._line_parts(answer)
    pieces = list(parts)
    assert len(pieces) > 3 and sum(len(p) for p in pieces) == length
    assert json.loads(b"".join(pieces)) == answer and b"".join(pieces).endswith(b"\n")
    error = {"error": {"message": "x", "type": "deadline"}}
    length, parts = pytorch_server._line_parts(error)
    assert json.loads(b"".join(parts)) == error


def test_a_deadline_passed_mid_stream_is_said_as_a_deadline(http_server):
    _, _, url = http_server
    lines = stream_lines(url, {"model": "slow", "inputs": ask(steps=20), "progress": True, "deadline_s": 0.5})
    assert lines[-1]["error"]["type"] == "deadline" and "deadline" in lines[-1]["error"]["message"]


def test_the_pools_run_limit_said_in_its_header_ends_a_clip_at_it(http_server):
    _, _, url = http_server
    with httpx.Client(base_url=url, timeout=10) as client, client.stream(
            "POST", "/v1/predict", json={"model": "slow", "inputs": ask(steps=20), "progress": True},
            headers={pytorch_server.RUN_LIMIT_HEADER: "0.5"}) as answer:
        lines = [json.loads(line) for line in answer.iter_lines() if line.strip()]
    assert lines[-1]["error"]["type"] == "deadline", "the pool's limit, with no deadline_s in the body"
    refused = httpx.post(f"{url}/v1/predict", json={"model": "clip", "inputs": ask(steps=2), "progress": True},
                         headers={pytorch_server.RUN_LIMIT_HEADER: "forever"}, timeout=10)
    assert refused.status_code == 400 and "X-GPM-Run-Limit-S" in refused.json()["error"]["message"]


def test_closing_the_connection_mid_stream_cancels_the_clip_between_steps(http_server):
    made, machine, url = http_server
    with httpx.Client(base_url=url, timeout=10) as client:
        with client.stream("POST", "/v1/predict", json={"model": "slow", "inputs": ask(steps=40),
                                                        "progress": True}) as answer:
            for line in answer.iter_lines():
                if json.loads(line).get("step", 0) >= 1:
                    break  # the job was deleted: the runner closes the engine's connection
    build = made.builds["slow"]
    deadline = time.monotonic() + 10
    while (build.busy or build.worker.locked()) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert build.busy == 0 and not build.worker.locked() and made._alone is None
    assert machine.pipelines["/models/slow"].steps_done < 40, "stopped between steps, not run to its end"


# --- end to end: the real server behind a pool, through the stage-1 job runner (D256, D262) ---


def test_the_run_a_job_asks_of_a_clip_build_is_its_tasks_deadline_or_max_run_s_whichever_is_shorter():
    """What the runner sends the engine as `deadline_s`, and waits (a minute more): never past what
    the task names, which is what the engine stops at."""
    clip = types.SimpleNamespace(engine="pytorch", task="text-to-video")
    assert videos.run_seconds(clip, VideoJobsConfig()) == 4 * 3600
    assert videos.run_seconds(clip, VideoJobsConfig(max_run_s=8 * 3600)) == 8 * 3600, "the pool's, where shorter (D293)"
    assert videos.run_seconds(clip, VideoJobsConfig(max_run_s=7 * 86400)) == 24 * 3600, "the task's own is the most"
    assert videos.run_seconds(clip, VideoJobsConfig(max_run_s=1800)) == 1800
    assert videos.run_seconds(types.SimpleNamespace(engine="container", task=None),
                              VideoJobsConfig(max_run_s=8 * 3600)) == 8 * 3600


def test_the_pools_clip_bounds_by_default_ask_nothing_the_task_refuses():
    settings = VideoJobsConfig()
    assert settings.max_side == SHAPE["width"]["max"] == SHAPE["height"]["max"]
    assert settings.max_frames == SHAPE["frames"]["max"]
    assert settings.fps <= SHAPE["fps"]["max"]
    assert settings.max_run_s <= TASK["deadline_s"]


@pytest.fixture
def real_engine(monkeypatch):
    """The real `pytorch` server, its build a stand-in Wan pipeline, listening where a pool reaches it."""
    monkeypatch.setattr(pytorch_server, "KEEPALIVE_S", 0.05)
    made, machine = server()
    made.apply_plan(plan(clipper=clip_entry("clipper", step_delay_s=0.02)))
    listening = pytorch_server.serve(made, 0)
    threading.Thread(target=listening.serve_forever, daemon=True).start()
    yield made, machine, f"http://127.0.0.1:{listening.server_address[1]}"
    listening.shutdown()


def engine_pool(monkeypatch, url, clipper=stage_one.CLIPPER):
    """Stage 1's pool, its `mac` host the real server rather than the fake predict server."""
    monkeypatch.setenv("CLIP_AGENT_KEY", "test-agent-key")
    return pool_harness(
        [EngineSpec(id="mac", resident={"clipper"}, engine="pytorch"), EngineSpec(id="box", resident={"llama:7b"})],
        model_set=["clips", "llama"], catalog={"clips": {"variants": [clipper]}},
        pool_settings={"models_per_host": "declared", "videos": {"poll_s": 0.05, "fps": 8}},
        host_overrides={"mac": {"models": ["clips"], "transport": {"base_url": url},
                                "agent": {"url": "http://127.0.0.1:8099", "bearer_env": "CLIP_AGENT_KEY"}},
                        "box": {"models": ["llama"]}},
        extra_config={"auth": {"app_keys": [APP_KEY]}},
    )


def test_a_job_runs_on_the_real_server_its_steps_reach_the_job_and_its_clip_reads_back(monkeypatch, real_engine):
    made, machine, url = real_engine
    pipeline = machine.pipelines["/models/clipper"]
    pipeline.step_delay_s = 0.1
    seen = []
    with engine_pool(monkeypatch, url) as pool:
        stage_one.ready(pool)
        started = stage_one.start(pool, seconds="1", size="96x64", seed=11)
        assert started.status_code == 202, started.text
        job = started.json()
        deadline = time.monotonic() + 60
        with pool.client() as client:
            while time.monotonic() < deadline:
                said = client.get(f"/v1/videos/{job['id']}").json()
                seen.append(said["progress"])
                if said["status"] in ("completed", "failed"):
                    break
                time.sleep(0.02)
            assert said["status"] == "completed", said
            clip = client.get(f"/v1/videos/{job['id']}/content")
        assert clip.status_code == 200 and clip.headers["content-type"] == "video/mp4"
        assert read_clip(clip.content) == (9, 96, 64, "h264"), "8 frames asked (1 s at 8 a second); Wan made 9"
    assert any(0 < p < 100 for p in seen), f"its steps reached the job as progress: {sorted(set(seen))}"
    assert seen[-1] == 100
    call = pipeline.calls[-1]
    assert (call["width"], call["height"], call["frames"]) == (96, 64, 8)
    assert made.builds["clipper"].busy == 0 and made._alone is None


def clip_rate(data: bytes) -> float:
    """The frames a second a clip's video stream says it plays at."""
    with av.open(io.BytesIO(data)) as container:
        return float(container.streams.video[0].average_rate)


def run_job(pool, **fields):
    started = stage_one.start(pool, **fields)
    assert started.status_code == 202, started.text
    done = stage_one.wait_for(pool, started.json()["id"], timeout=60)
    assert done["status"] == "completed", done
    with pool.client() as client:
        return client.get(f"/v1/videos/{done['id']}/content").content


@pytest.mark.parametrize(("stated", "asked", "made", "rate"), [
    (12, 12, 13, 12.0),     # its entry's 12 a second, past the pool's 8: Wan makes 13 for the 12 asked
    (None, 8, 9, 8.0),      # none stated: the pool's videos.fps, as before
])
def test_a_models_own_frame_rate_reaches_the_pipeline_and_the_clip_plays_at_it(monkeypatch, real_engine, stated,
                                                                               asked, made, rate):
    """D296, end to end: the job's frames counted at the model's rate, the engine told it, and the
    clip encoded at it — one rate from the catalog entry to the file."""
    _, machine, url = real_engine
    clipper = {**stage_one.CLIPPER, **({"fps": stated} if stated else {})}
    with engine_pool(monkeypatch, url, clipper) as pool:
        stage_one.ready(pool)
        clip = run_job(pool, seconds="1", size="96x64")
    assert machine.pipelines["/models/clipper"].calls[-1]["frames"] == asked
    assert read_clip(clip)[0] == made and clip_rate(clip) == rate


@pytest.fixture
def real_sound_engine(monkeypatch):
    """The real `pytorch` server, its build a stand-in Kandinsky 6 pipeline that makes sound."""
    monkeypatch.setattr(pytorch_server, "KEEPALIVE_S", 0.05)
    made, machine = server()
    made.apply_plan(plan(clipper=kandinsky_entry("clipper", step_delay_s=0.02)))
    listening = pytorch_server.serve(made, 0)
    threading.Thread(target=listening.serve_forever, daemon=True).start()
    yield made, machine, f"http://127.0.0.1:{listening.server_address[1]}"
    listening.shutdown()


def test_a_job_on_a_build_that_makes_sound_hands_the_app_a_clip_that_carries_it(monkeypatch, real_sound_engine):
    """D297 with D296, end to end: the model's own rate reaches the pipeline as the rate its sound is
    made at, and the app's mp4 carries the sound beside the frames — nothing new in the job."""
    _, machine, url = real_sound_engine
    with engine_pool(monkeypatch, url, {**stage_one.CLIPPER, "fps": 12}) as pool:
        stage_one.ready(pool)
        clip = run_job(pool, seconds="1", size="96x64")
    assert machine.pipelines["/models/clipper"].frame_rates[-1] == 12.0
    frames = read_clip(clip)[0]
    assert frames == 13 and clip_rate(clip) == 12.0, "12 asked (1 s at its 12 a second); it made 13"
    assert read_sound(clip) == ("aac", 44_100, 1, round(13 * 44_100 / 12)), "its sound as long as the frames made"


def test_a_job_asking_no_sound_reaches_the_real_server_and_the_apps_clip_has_none(monkeypatch, real_sound_engine):
    """D376 end to end: the agent says the build takes `sound: false` (`no_sound`, as the
    server's own `/v1/models` says it), the job's `sound: false` reaches the pipeline as its switch,
    and the app's mp4 has frames alone."""
    made, machine, url = real_sound_engine
    said = next(row for row in made.describe()["data"] if row["id"] == "clipper")["inputs"]
    with engine_pool(monkeypatch, url, {**stage_one.CLIPPER, "fps": 12}) as pool:
        stage_one.ready(pool, agent=stage_one.ClipAgent(inputs=said))
        clip = run_job(pool, seconds="1", size="96x64", sound=False)
    assert machine.pipelines["/models/clipper"].sample_audio[-1] is False
    assert read_clip(clip)[0] == 13 and read_sound(clip) is None


def test_a_job_deleted_while_it_runs_on_the_real_server_stops_it_between_steps(monkeypatch, real_engine):
    made, machine, url = real_engine
    pipeline = machine.pipelines["/models/clipper"]
    pipeline.step_delay_s = 0.2
    before = pipeline.steps_done
    with engine_pool(monkeypatch, url) as pool:
        stage_one.ready(pool)
        job = stage_one.start(pool, seconds="1", size="96x64").json()
        stage_one.until(lambda: pipeline.steps_done > before, timeout=20)
        with pool.client() as client:
            assert client.delete(f"/v1/videos/{job['id']}").status_code == 200
        build = made.builds["clipper"]
        stage_one.until(lambda: build.busy == 0 and not build.worker.locked(), timeout=15)
    assert pipeline.steps_done - before < 50, "stopped between steps, not run to the pipeline's 50"
    assert made._alone is None
