"""A clip and its sound from a modular pipeline of two halves (D390), on the pool's own `pytorch` server.

The library's blocks are stand-ins with the real ones' shape: workflows of named steps, each of its own
components, joined by a state; they refuse a step whose component is not loaded, so a half loaded short
shows. The check, the plan, the turn, the frame counts, the sound and the job path are the real ones.
No model, no GPU, no network.
"""

from __future__ import annotations

import copy
import json
import types

import pytest
import test_agent_pytorch as agents
import test_text_to_video as clips
import test_video_jobs as stage_one
from fakes.serving import serve_in_thread
from gpm_agent import pytorch_builds, pytorch_server
from gpm_agent.pytorch_builds import Refused, check_repository
from gpm_agent.pytorch_server import (
    BadInput,
    Cancelled,
    ModelFault,
    ModularClipHalf,
    ModularClipInTurns,
)
from gpm_server.router import videos

numpy = pytest.importorskip("numpy")
pytest.importorskip("av")
PIL_Image = pytest.importorskip("PIL.Image")

GB = 10**9
NAME = "MiniMaxH3ModularPipeline"
REPO = agents.REPO
TASK = pytorch_builds.tasks()["text-to-video"]
RULE = TASK["modular_clips"]["pipelines"][NAME]
COMPONENTS = {
    "text_encoder": ["transformers", "Qwen3VLForConditionalGeneration", "text_encoder"],
    "tokenizer": ["transformers", "Qwen2TokenizerFast", "tokenizer"],
    "processor": ["transformers", "Qwen3VLProcessor", "processor"],
    "vae": ["diffusers", "AutoencoderKLMiniMaxH3", "vae"],
    "audio_vae": ["diffusers", "AutoencoderKLMiniMaxH3Audio", "audio_vae"],
    "transformer": ["diffusers", "MiniMaxH3Transformer3DModel", "transformer"],
    "scheduler": ["diffusers", "MiniMaxH3Scheduler", "scheduler"],
    "audio_scheduler": ["diffusers", "MiniMaxH3Scheduler", "audio_scheduler"],
}
TEXT = {"text_encoder", "tokenizer", "processor"}


# --- the repository ---


def repository(**changed) -> dict[str, bytes]:
    """The shape of the first such model's repository: both index files with the same words, a second
    transformer for a workflow the task does not run, and the makers' own code in folders of their own."""
    parts = {**COMPONENTS, "transformer_ref": ["diffusers", "MiniMaxH3Transformer3DModel", "transformer_ref"]}
    index = {"_class_name": NAME, "_blocks_class_name": "MiniMaxH3Blocks", "_diffusers_version": "0.36.0",
             **{key: [library, name, {"pretrained_model_name_or_path": REPO, "subfolder": folder, "revision": None,
                                      "variant": None, "type_hint": [library, name]}]
                for key, (library, name, folder) in parts.items()}}
    files = {"modular_model_index.json": json.dumps(index).encode(), "model_index.json": json.dumps(index).encode(),
             "README.md": b"words", "Whole/vae/attention.py": b"import os", "Whole/transformer/model.safetensors": b"o" * 900,
             "tokenizer/tokenizer_config.json": json.dumps({"tokenizer_class": "Qwen2Tokenizer"}).encode(),
             "processor/preprocessor_config.json": b"{}"}
    for _key, (library, name, folder) in parts.items():
        if folder in ("tokenizer", "processor"):
            continue
        if name.endswith("Scheduler"):
            files[f"{folder}/scheduler_config.json"] = json.dumps({"_class_name": name}).encode()
            continue
        said = {"architectures": [name]} if library == "transformers" else {"_class_name": name}
        files[f"{folder}/config.json"] = json.dumps(said).encode()
        stem = "model" if library == "transformers" else "diffusion_pytorch_model"
        files[f"{folder}/{stem}.safetensors"] = b"w" * {"text_encoder": 700, "transformer": 600}.get(folder, 100)
    files.update({k: v for k, v in changed.items() if v is not None})
    return files


def checked(files, **more):
    return check_repository("text-to-video", {p: len(b) for p, b in files.items()},
                            {p: b for p, b in files.items() if p.endswith(".json")}, repository=REPO, **more)


def test_only_the_components_of_the_tasks_workflows_are_fetched_and_the_text_steps_are_the_other_half():
    found = checked(repository())
    assert (found.task, found.class_name) == ("text-to-video", NAME)
    assert {path.split("/")[0] for path in found.files} == {"modular_model_index.json", *COMPONENTS}, \
        "no other workflow's transformer, no folder of the makers' own, one index"
    assert not [path for path in found.files if path.endswith(".py")]
    assert found.modular == {"blocks": "MiniMaxH3Blocks", "drop": [], "components": COMPONENTS}
    assert set(found.encoders) == TEXT and found.optional_picture and found.picture_pipeline is None
    text = sum(size for path, size in found.file_sizes if path.split("/")[0] in TEXT)
    assert found.encoder_bytes == text and 700 < text < found.size_bytes - 700, "each half counted on its own"


def test_what_was_fetched_is_held_to_the_same_rules_on_the_machine(tmp_path):
    files = repository()
    for path in checked(files).files:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_bytes(files[path])
    assert pytorch_builds.check_tree("text-to-video", tmp_path, repository=REPO).class_name == NAME
    (tmp_path / "vae" / "more.py").write_text("import os")
    with pytest.raises(Refused, match="Python code"):
        pytorch_builds.check_tree("text-to-video", tmp_path, repository=REPO)


@pytest.mark.parametrize("path", ["pipeline.py", "vae/attention.py", "text_encoder/deep/modeling.py"])
def test_code_at_the_root_or_in_a_components_folder_still_refuses_the_repository(path):
    with pytest.raises(Refused, match="Python code"):
        checked(repository(**{path: b"import os"}))


def test_a_component_a_workflow_runs_must_be_the_repositorys_own():
    files = repository()
    index = json.loads(files["modular_model_index.json"])
    del index["audio_vae"]
    files["modular_model_index.json"] = json.dumps(index).encode()
    with pytest.raises(Refused, match="needs the component audio_vae"):
        checked(files)


def test_only_the_modular_pipelines_the_task_names_are_loaded():
    registered = pytorch_builds.library()["tasks"]["text-to-video"]["modular"]
    named = set(TASK["speech_driven"]["pipelines"]) | set(TASK["modular_clips"]["pipelines"])
    assert set(TASK["modular"]) == named and set(registered) > named, "the library's others are no decision yet"
    needed = {c for step in TASK["modular"][NAME]["steps"] for c in step["components"]}
    assert needed - set(registered[NAME]["made"]) == set(COMPONENTS)


async def test_the_agent_fetches_plans_and_counts_such_a_build_in_turns(tmp_path):
    hub = agents.Hub({**repository()})
    spec = {**agents.SPEC, "task": "text-to-video", "dtype": "bfloat16",
            "weights": [{"hub": REPO, "revision": agents.COMMIT, "include": None, "role": "main"}]}
    engine = agents.engine_for(tmp_path, hub, spec=spec)
    await agents.pull(engine)
    fetched = hub.fetched()
    assert not [p for p in fetched if p.startswith(("Whole/", "transformer_ref/")) and p.endswith((".py", ".safetensors"))]
    engine.set_residency("pinned")
    engine._wanted = {agents.TAG}
    build = engine._plan()["builds"][agents.TAG]
    assert set(build["turns"]) == TEXT and build["modular"]["components"] == COMPONENTS
    assert build["start_picture"] is True and build["unguided"] is True and "picture_pipeline" not in build
    assert build["inputs"]["frames"]["max"] == 345 and TASK["predict"]["inputs"]["frames"]["max"] == 241
    assert pytorch_server._checked_entry(agents.TAG, build) is build, "its server takes what its agent plans"


async def test_another_repository_with_code_is_refused_before_anything_is_fetched(tmp_path):
    files = repository()
    del files["modular_model_index.json"]
    hub = agents.Hub(files)
    spec = {**agents.SPEC, "task": "text-to-video", "dtype": "bfloat16"}
    with pytest.raises(Exception, match="Python code"):
        await agents.pull(agents.engine_for(tmp_path, hub, spec=spec))
    assert not hub.fetched()


def test_the_two_halves_are_weighed_apart_the_larger_one_the_figure(tmp_path):
    from gpm_agent.pytorch_engine import memory_estimate_bytes

    engine = agents.engine_for(tmp_path, total=200 * GB)
    sizes = (("text_encoder/a.safetensors", 60 * GB), ("transformer/a.safetensors", 70 * GB))
    found = pytorch_builds.Checked("text-to-video", NAME, tuple(p for p, _ in sizes), 130 * GB, encoder_bytes=60 * GB,
                                   encoders=("text_encoder",), file_sizes=sizes)
    spec = {"task": "text-to-video", "dtype": "bfloat16", "memory_bytes": None, "memory_in_turns_bytes": None}
    need, turns = engine._planned(spec, tmp_path, found)
    assert turns and need == memory_estimate_bytes(70 * GB), "never the sum of the halves"


# --- the server's own table and plan ---


def test_the_servers_table_is_the_tasks_list():
    assert pytorch_server.MODULAR_CLIPS == TASK["modular_clips"]["pipelines"]


def entry(name="film", **extra):
    shape = {**clips.SHAPE, "frames": {**clips.SHAPE["frames"], "max": RULE["frames"]["max"]}}
    classes = {"pipelines": [NAME], "diffusers": ["MiniMaxH3Transformer3DModel"], "transformers": []}
    return {**clips.clip_entry(name, pipeline=NAME), "classes": classes, "inputs": shape, "start_picture": True,
            "unguided": True, "turns": sorted(TEXT),
            "modular": {"blocks": "MiniMaxH3Blocks", "drop": [], "components": COMPONENTS}, **extra}


@pytest.mark.parametrize(("change", "said"), [
    ({"turns": None}, "in turns"),
    ({"unguided": None}, "without guidance"),
    ({"modular": None}, "modular pipelines"),
    ({"pipeline": "PikaH3FlexModularPipeline"}, "modular pipelines"),
])
def test_a_plan_that_would_load_such_a_build_otherwise_is_refused(change, said):
    made = {k: v for k, v in {**entry(), **change}.items() if v is not None}
    with pytest.raises(ModelFault, match=said):
        pytorch_server._checked_entry("film", made)
    assert pytorch_server._checked_entry("film", entry())


# --- the library's blocks, stood in for ---


class Scheduler:
    def step(self, noise, timestep, latents):
        return latents


class Blocks:
    """`MiniMaxH3Blocks` by its shape: workflows of steps with the components each needs, as the class
    list records them from the library, and a pipeline that runs the steps left, over a state."""

    class Input:
        def __init__(self, name, default=None):
            self.name, self.default = name, default

    INPUTS = {"before_encode": ["image", "width", "height"], "text_encoder": ["prompt"],
              "denoise.prepare_layout": ["num_frames", "width", "height"], "denoise.prepare_latents": ["generator"],
              "denoise.set_timesteps": ["num_inference_steps"], "decode.video": ["output_type"]}
    runs: list = []

    def __init__(self, workflow=None):
        self.workflow = workflow
        said = pytorch_builds.library()["tasks"]["text-to-video"]["modular"][NAME]["workflows"]
        self.sub_blocks = {s["name"]: s["components"] for s in said[workflow or "t2va"]["steps"]}

    def get_workflow(self, workflow):
        return type(self)(workflow)

    @property
    def inputs(self):
        return [self.Input(name, 50 if name == "num_inference_steps" else None)
                for step in self.sub_blocks for name in self.INPUTS.get(step, [])]

    @property
    def expected_components(self):
        return [types.SimpleNamespace(name=name) for parts in self.sub_blocks.values() for name in parts]

    def init_pipeline(self):
        return Pipeline(self)


class Pipeline:
    def __init__(self, blocks):
        self.blocks = blocks

    def update_components(self, **parts):
        self.parts = parts
        for name, part in parts.items():
            setattr(self, name, part)

    def __call__(self, state=None, output=None, **given):
        state = {**copy.copy(state or {}), **given}
        Blocks.runs.append((self.blocks.workflow, list(self.blocks.sub_blocks), given))
        for name, needs in self.blocks.sub_blocks.items():
            assert set(needs) - {"image_processor", "video_processor"} <= set(self.parts), f"{name} without its parts"
            if name == "text_encoder":
                state["prompt_embeds"] = f"embeds:{state['prompt']}"
            elif name == "denoise.denoise":
                assert state["prompt_embeds"].startswith("embeds:")
                for index in range(state["num_inference_steps"] - 1):
                    self.scheduler.step(None, index, None)
                    self.audio_scheduler.step(None, index, None)
            elif name == "decode.video":
                count = state["num_frames"]
                assert count % 17 == 5 and 124 <= count <= 345, "the library raises for any other"
                shades = numpy.linspace(0.1, 0.9, count, dtype=numpy.float32)[:, None, None, None]
                state["videos"] = [numpy.ones((count, state["height"], state["width"], 3), dtype=numpy.float32) * shades]
            elif name == "decode.audio":
                state["audio"] = numpy.full((1, 2, round(state["num_frames"] / 24 * 32_000)), 0.1, dtype=numpy.float32)
                state["sampling_rate"] = 32_000
        return state if output is None else {name: state.get(name) for name in output}


@pytest.fixture
def film(monkeypatch):
    """The real server on such a build, each half's components stand-ins; what each load took."""
    monkeypatch.setattr(Blocks, "runs", [])
    made, machine = clips.server()
    loads = []

    def load(entry, runtime, leave_out=()):
        kept = {name for name in COMPONENTS if name not in leave_out}
        loads.append(kept)
        return ModularClipHalf(Blocks(), {name: Scheduler() if "scheduler" in name else object() for name in kept})

    def loader(entry, runtime):
        runtime.allocated_now += entry["size"]
        machine.free -= entry["size"]
        return ModularClipInTurns(entry, runtime, load=load)

    made.loader = loader
    made.apply_plan(clips.plan(film=entry()))
    made.loads = loads
    return made


def ask(**more):
    return {"prompt": "a red kite over the sea", "width": 64, "height": 64, "frames": 120, "fps": 24, "steps": 4,
            "seed": 7, **more}


def png():
    return clips.png(40, 30)


def predict(made, inputs, progress=None, gone=clips.never_gone):
    return made.predict("film", inputs, gone=gone, **({"progress": progress} if progress else {}))


def test_five_seconds_are_drawn_at_the_next_count_the_model_makes_and_cut_to_what_was_asked(film):
    import base64

    steps = []
    answer = predict(film, ask(), progress=lambda done, total: steps.append((done, total)))
    clip = base64.b64decode(answer["video"])
    assert clips.read_clip(clip)[:3] == (120, 64, 64) and answer["frames"] == 120 and answer["fps"] == 24
    codec, rate, channels, samples = clips.read_sound(clip)
    assert (codec, rate, channels) == ("aac", 32_000, 2) and samples == 5 * 32_000, "its sound cut with its frames"
    text, drawing = Blocks.runs[-2:]
    assert text[:2] == ("t2va", ["text_encoder"]) and text[2] == {"prompt": "a red kite over the sea"}
    assert drawing[0] == "t2va" and "text_encoder" not in drawing[1] and drawing[1][-1] == "decode.audio"
    assert drawing[2]["num_frames"] == 124 and drawing[2]["num_inference_steps"] == 4
    assert "guidance_scale" not in drawing[2] and "prompt" not in drawing[2]
    assert steps[0] == (0, 3) and film.loads[-2:] == [TEXT, set(COMPONENTS) - TEXT], "one half, then the other"


def test_a_step_is_checked_once_and_a_caller_gone_stops_the_run_there(film):
    predict(film, ask())
    left = []

    def gone():
        left.append(1)
        return len(left) > 4

    with pytest.raises(Cancelled):
        predict(film, ask(steps=100), gone=gone)
    assert film.builds["film"].busy == 0


def test_a_picture_is_the_librarys_own_workflow_its_canvas_made_with_the_prompt(film):
    predict(film, ask(image=png()))
    text, drawing = Blocks.runs[-2:]
    assert text[:2] == ("fl2va", ["before_encode", "text_encoder"])
    assert (text[2]["width"], text[2]["height"]) == (64, 64) and text[2]["image"].size == (40, 30)
    assert drawing[1][0] == "vae_encoder" and "image" not in drawing[2], "handed on in the blocks' own state"
    assert (64 * 64, 128) in film.builds["film"].clips, "counted at the frames drawn, the picture's among them"


def test_a_clip_asked_for_without_sound_runs_no_sound_decoder(film):
    import base64

    answer = predict(film, ask(sound=False))
    assert "decode.audio" not in Blocks.runs[-1][1] and Blocks.runs[-1][1][-1] == "decode.video"
    assert "audio_rate" not in answer
    import io

    import av

    with av.open(io.BytesIO(base64.b64decode(answer["video"]))) as container:
        assert not container.streams.audio


@pytest.mark.parametrize(("more", "said"), [
    ({"frames": 107}, "108 to 345 frames"), ({"frames": 24}, "108 to 345 frames"), ({"frames": 360}, "345"),
    ({"fps": 16}, "24 frames a second only"), ({"height": 720, "width": 1280}, "a multiple of 32"),
    ({"steps": 1}, "no fewer than 2 steps"), ({"guidance": 5.0}, "without guidance"),
    ({"negative_prompt": "fog"}, "no negative prompt"),
])
def test_what_the_model_cannot_draw_is_refused_before_it_is_loaded(film, more, said):
    film.apply_plan(clips.plan(cold=entry("cold", pinned=False)))
    film.loads.clear()
    with pytest.raises(BadInput, match=said):
        film.predict("cold", ask(**more), gone=clips.never_gone)
    assert not film.loads and not film.builds["cold"].loaded


@pytest.mark.parametrize(("asked", "drawn"), [(108, 124), (120, 124), (124, 124), (125, 141), (240, 243), (336, 345),
                                              (345, 345)])
def test_the_frames_drawn_are_the_next_count_the_model_makes(asked, drawn):
    assert pytorch_server.drawn_frames(RULE, asked) == drawn


def test_a_decoder_that_tiles_by_itself_decodes_whole_where_its_entry_says_so():
    class Decoder:
        tiles = True

        def enable_tiling(self):
            self.tiles = True

        def disable_tiling(self):
            self.tiles = False

    for said, tiles in ((None, True), (True, True), (False, False)):
        decoder = Decoder()
        assert pytorch_server.decode_in_tiles({"task": "text-to-video", "decode_in_tiles": said}, decoder) is tiles
        assert decoder.tiles is tiles, "what is said is what it does"


def test_such_a_build_says_what_it_takes(film):
    row = film.describe()["data"][0]
    assert row["inputs"] == ["image", "no_sound"] and row["unguided"] is True


def test_a_five_second_job_of_the_pool_is_a_clip_with_its_sound(monkeypatch, film):
    monkeypatch.setattr(pytorch_server, "KEEPALIVE_S", 0.05)
    monkeypatch.setattr(videos, "RETRY_AFTER_LOST_S", 0.05)
    monkeypatch.setattr(videos, "RETRY_AFTER_NO_MACHINE_S", 0.1)
    film.apply_plan(clips.plan(clipper=entry("clipper")))
    listening = pytorch_server.serve(film, 0)
    serve_in_thread(listening)
    try:
        url = f"http://127.0.0.1:{listening.server_address[1]}"
        clipper = {**stage_one.CLIPPER, "fps": 24, "unguided": True, "makes_sound": True, "memory_in_turns_gb": 78,
                   "steps": 6}
        with clips.engine_pool(monkeypatch, url, clipper) as pool:
            stage_one.ready(pool)
            clip = clips.run_job(pool, seconds="5", size="96x64")
    finally:
        listening.shutdown()
    assert clips.read_clip(clip)[:3] == (120, 96, 64) and clips.clip_rate(clip) == 24.0
    assert clips.read_sound(clip)[1:] == (32_000, 2, 5 * 32_000)
    assert Blocks.runs[-1][2]["num_inference_steps"] == 6, "the catalog's own steps"
