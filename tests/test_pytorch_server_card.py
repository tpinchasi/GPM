"""The pool's own PyTorch server on one NVIDIA card (D295): its runtime chosen, the card's memory
as the budget and what is available, PyTorch held to the card less the reserve, a clip's frames
counted against the machine's own memory apart from the card, and bfloat16 refused on a card below
compute capability 8.0.

No PyTorch, no GPU: the runtime is the server's real `CudaRuntime` over a stand-in `torch` whose
`cuda` namespace counts the memory it is told builds take. The Mac's own tests
(`test_pytorch_server.py`, `test_text_to_video.py`) run unchanged beside these.
"""

from __future__ import annotations

import io
import json
import sys
import types

import pytest
import test_pytorch_server as mac
import test_text_to_video as clips
from gpm_agent import pytorch_engine, pytorch_install, pytorch_server
from gpm_agent.pytorch_server import CudaRuntime, DoesNotFit, ModelFault, MpsRuntime, Server

GB = 10**9
#: What PyTorch 2.15.0's wheels say they are built for, by processor (`torch.cuda.get_arch_list()`).
X86_ARCHES = ("sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120")
ARM_ARCHES = ("sm_80", "sm_90", "sm_100", "sm_110", "sm_120")


@pytest.fixture(autouse=True)
def on_linux(monkeypatch):
    """The server's CUDA runtime runs builds on Linux only, whatever machine runs the test."""
    monkeypatch.setattr(pytorch_server.sys, "platform", "linux")


class Card:
    """`torch.cuda` on one card: its memory, what PyTorch holds on it (its cache within), and every
    call that changes anything recorded."""

    def __init__(self, total=24 * GB, capability=(8, 6), available=True, arches=X86_ARCHES):
        self.total, self.free, self.reserved, self.cached = total, total, 0, 0
        self.capability, self.available, self.arches, self.calls = capability, available, arches, []

    def is_available(self):
        return self.available

    def mem_get_info(self, device=None):
        self.calls.append(("mem_get_info", device))
        return self.free, self.total

    @property
    def reserved(self):
        return self._reserved

    @reserved.setter
    def reserved(self, value):
        # PyTorch's peak statistics: the most reserved since they were last reset.
        self._reserved = value
        self.peak = max(getattr(self, "peak", 0), value)

    def memory_reserved(self, device=None):
        return self.reserved

    def reset_peak_memory_stats(self, device=None):
        self.calls.append(("reset_peak", device))
        self.peak = self._reserved

    def max_memory_reserved(self, device=None):
        return self.peak

    def synchronize(self, device=None):
        self.calls.append(("synchronize", device))

    def empty_cache(self):
        self.calls.append(("empty_cache",))
        self.reserved -= self.cached
        self.free += self.cached
        self.cached = 0

    def set_per_process_memory_fraction(self, fraction, device=None):
        self.calls.append(("fraction", round(fraction, 6), device))

    def get_device_capability(self, device=None):
        return self.capability

    def get_arch_list(self):
        if self.arches is None:
            raise RuntimeError("not said")
        return list(self.arches)


def fake_torch(card=None, *, mps=False, cuda_version="13.2"):
    torch = types.SimpleNamespace(
        cuda=card or Card(), version=types.SimpleNamespace(cuda=cuda_version),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps)),
        mps=types.SimpleNamespace(), float16="float16", bfloat16="bfloat16", float32="float32")
    return torch


class Tight(mac.Pipeline):
    """A request that meets PyTorch's limit part-way: the caching allocator frees `drops` of its
    cache and tries again, so what is reserved at the end is below the most it reserved."""

    drops = 0

    def __call__(self, prompt, num_inference_steps=30, width=1024, height=1024, guidance_scale=5.0,
                 negative_prompt=None, generator=None, callback_on_step_end=None):
        answer = super().__call__(prompt, num_inference_steps, width, height, guidance_scale, negative_prompt,
                                  generator, callback_on_step_end)
        self.runtime.cache -= self.drops
        self.runtime.allocated_now -= self.drops
        return answer


class CardRuntime(CudaRuntime):
    """The server's CUDA runtime over the stand-in, with the two figures the Mac tests' pipelines
    move: what the process holds, and of that the cache kept until it is emptied."""

    @property
    def allocated_now(self):
        return self.torch.cuda.reserved

    @allocated_now.setter
    def allocated_now(self, value):
        grew = value - self.torch.cuda.reserved
        self.torch.cuda.reserved += grew
        self.torch.cuda.free -= grew

    @property
    def cache(self):
        return self.torch.cuda.cached

    @cache.setter
    def cache(self, value):
        self.torch.cuda.cached = value

    def generator(self, seed):
        return ("generator", seed)


def card_server(*, card=None, host=64 * GB, host_total=64 * GB, settle_s=0.0, **settings):
    """A server on a card: what it has available read from the card alone, the machine's own memory
    from `host` (a list, so a test may change it)."""
    runtime = CardRuntime(fake_torch(card))
    machine = {"host": host}

    def loader(entry, runtime):
        runtime.dtype(entry["dtype"])  # as the real loader asks for the build's precision
        runtime.allocated_now += entry["size"]
        if entry["task"] == "text-to-video":
            made = clips.FakeWan(runtime, entry.get("takes", 0))
        elif entry.get("drops"):
            made = Tight(entry["path"], runtime, entry.get("grows", 0))
            made.drops = entry["drops"]
        else:
            made = mac.Pipeline(entry["path"], runtime, entry.get("grows", 0))
        made.size = entry["size"]
        return made

    made = Server(None, runtime=runtime, loader=loader, host_available=lambda: machine["host"],
                  host_total=lambda: host_total, settle_s=settle_s, sleep=lambda s: None, **settings)
    return made, runtime, machine


# --- the runtime, chosen ---


def test_mps_is_chosen_where_metal_is_available_else_cuda_on_linux(monkeypatch):
    monkeypatch.setattr(pytorch_server.sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "torch", fake_torch(mps=True))
    assert isinstance(pytorch_server.TorchRuntime(), MpsRuntime)
    monkeypatch.setattr(pytorch_server.sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "torch", fake_torch())
    chosen = pytorch_server.TorchRuntime()
    assert isinstance(chosen, CudaRuntime) and chosen.device == "cuda:0" and chosen.unavailable() is None
    assert pytorch_server.TorchRuntime(card=1).device == "cuda:1", "the card a value passed in, not assumed"


@pytest.mark.parametrize(("platform", "torch", "says"), [
    ("linux", fake_torch(cuda_version=None), "this PyTorch is not a CUDA build (torch.version.cuda is not set)"),
    ("linux", fake_torch(Card(available=False)), "PyTorch (CUDA 13.2) sees no NVIDIA card here "
                                                 "(torch.cuda.is_available() is false)"),
    ("linux", fake_torch(Card(capability=(6, 0))), "the NVIDIA card has compute capability 6.0; PyTorch's CUDA here "
                                                   "runs on 7.5 or higher"),
    ("linux", fake_torch(Card(capability=(7, 5), arches=ARM_ARCHES)),
     "this PyTorch has no kernels for the NVIDIA card's compute capability 7.5 (it is built for sm_80, sm_90, sm_100, "
     "sm_110, sm_120): no build is run on it"),
    ("darwin", fake_torch(), "PyTorch's Metal backend (MPS) is not available here: the pytorch engine runs builds "
                             "on an Apple-silicon Mac's GPU, or on Linux on an NVIDIA card"),
    ("win32", fake_torch(), "PyTorch's Metal backend (MPS) is not available here: the pytorch engine runs builds "
                            "on an Apple-silicon Mac's GPU, or on Linux on an NVIDIA card"),
])
def test_where_neither_runs_the_server_says_why(monkeypatch, platform, torch, says):
    monkeypatch.setattr(pytorch_server.sys, "platform", platform)
    monkeypatch.setitem(sys.modules, "torch", torch)
    runtime = pytorch_server.TorchRuntime()
    assert says in runtime.unavailable()
    made = Server(None, runtime=runtime, loader=None)
    made.apply_plan(mac.plan(a=mac.entry("a", 1 * GB, pinned=True)))
    assert says in made.builds["a"].error and says in made.describe()["unavailable"]


def test_a_card_its_pytorch_has_kernels_for_is_run_on_and_one_whose_list_is_unread_is_left_to_the_install_check(
        monkeypatch):
    """From review: the card's capability against what this PyTorch is built for — the install's
    check ran a kernel on the card already, so a list not read is no reason to refuse."""
    for card in (Card(capability=(8, 7), arches=ARM_ARCHES), Card(capability=(7, 5)), Card(arches=None)):
        monkeypatch.setitem(sys.modules, "torch", fake_torch(card))
        assert pytorch_server.TorchRuntime().unavailable() is None


def test_the_server_still_picks_its_runtime_after_its_environment_is_hardened():
    import inspect

    main = inspect.getsource(pytorch_server.main)
    assert main.index("harden_environment()") < main.index("TorchRuntime()") < main.index("hold_to_budget()")


# --- the card's memory ---


def test_on_a_card_the_budget_is_the_cards_memory_and_what_is_available_its_free_memory():
    made, runtime, _ = card_server(card=Card(total=24 * GB))
    made.apply_plan(mac.plan(reserve=1 * GB, a=mac.entry("a", 10 * GB, pinned=True, size=9 * GB)))
    memory = made.describe()["memory"]
    assert memory["budget_bytes"] == 24 * GB and memory["budget_from"] == "card"
    assert memory["total_bytes"] == 24 * GB, "the card's, not the machine's"
    # What the build holds is on the card already: its free memory says so, and nothing is taken off
    # it again (D251's subtraction is a Mac's).
    assert memory["held_bytes"] == 9 * GB and memory["available_bytes"] == 15 * GB
    assert ("mem_get_info", 0) in runtime.torch.cuda.calls
    assert made._reading() == (15 * GB, False), "an unload gives back what a build holds, once (D305)"


def test_what_a_build_held_is_read_after_a_synchronize_its_cache_included_then_given_back():
    made, runtime, _ = card_server()
    made.apply_plan(mac.plan(reserve=1 * GB, a=mac.entry("a", 10 * GB, pinned=True, size=9 * GB, grows=4 * GB)))
    calls = runtime.torch.cuda.calls
    calls.clear()
    made.predict("a", mac.BIG, mac.never_gone)
    build = made.builds["a"]
    assert build.peak == 13 * GB, "the cache kept until emptied is the most the request held (D220)"
    assert calls.index(("synchronize", 0)) < calls.index(("empty_cache",))
    assert runtime.torch.cuda.reserved == 9 * GB and runtime.torch.cuda.free == 15 * GB, "the cache given back"


def test_a_runs_peak_on_a_card_is_the_most_pytorch_reserved_since_it_began_alone_not_what_is_left_at_its_end():
    """From review: at PyTorch's limit the caching allocator frees its cache and tries again, so the
    reserved figure at a request's end is below its peak exactly when memory is tight. The peak
    statistics are reset as a run begins alone — the only runs whose figures are kept — and read at
    its end."""
    made, runtime, _ = card_server()
    made.apply_plan(mac.plan(reserve=1 * GB, a=mac.entry("a", 10 * GB, pinned=True, size=9 * GB, grows=6 * GB,
                                                         drops=4 * GB)))
    calls = runtime.torch.cuda.calls
    calls.clear()
    made.predict("a", mac.BIG, mac.never_gone)
    assert made.builds["a"].peak == 15 * GB, "9 GB held and the 6 GB it reached, not the 2 GB left at its end"
    assert ("reset_peak", 0) in calls
    assert runtime.allocated() == 9 * GB, "what is held now is still the reserved figure"


def test_a_run_that_did_not_begin_alone_resets_no_peak_and_keeps_no_figure():
    made, runtime, _ = card_server()
    made.apply_plan(mac.plan(reserve=1 * GB, a=mac.entry("a", 10 * GB, pinned=True, size=9 * GB, grows=6 * GB)))
    calls = runtime.torch.cuda.calls
    calls.clear()
    with made._state:
        other = made._begin()  # another request running
    made.predict("a", mac.BIG, mac.never_gone)
    made._end(other)
    assert ("reset_peak", 0) not in calls and made.builds["a"].peak < 15 * GB


def test_a_run_begun_beside_another_reads_no_peak_left_from_an_older_runs_reset():
    """From review: once a run alone has reset the peak, one begun beside another must not read the
    peak since that older reset — what is held now stands for it, so nothing can over-count."""
    made, runtime, _ = card_server()
    made.apply_plan(mac.plan(reserve=1 * GB, a=mac.entry("a", 10 * GB, pinned=True, size=9 * GB, grows=6 * GB)))
    made.predict("a", mac.BIG, mac.never_gone)  # alone: the peak reset, 15 GB reached
    assert runtime.torch.cuda.max_memory_reserved(0) == 15 * GB
    with made._state:
        other = made._begin()
        beside = made._begin()
    made._from_here(beside)
    assert runtime.peak() == runtime.allocated() == runtime.torch.cuda.reserved
    made._end(beside)
    made._end(other)


def test_where_the_peak_cannot_be_reset_the_figure_held_at_the_end_is_read_as_before():
    runtime = CardRuntime(fake_torch())
    runtime.torch.cuda.reset_peak_memory_stats = None  # not callable: an older PyTorch, say
    runtime.allocated_now += 5 * GB
    runtime.reset_peak()
    runtime.allocated_now -= 2 * GB
    assert runtime.peak() == 3 * GB


def test_pytorch_is_held_to_the_card_less_the_reserve_and_again_as_the_reserve_moves():
    made, runtime, _ = card_server(card=Card(total=20 * GB))
    calls = runtime.torch.cuda.calls
    runtime.hold_to_budget()  # as the server starts, before any plan
    made.apply_plan(mac.plan(reserve=1 * GB))
    made.apply_plan(json.dumps({"reserve_bytes": 1 * GB, "builds": {}, "attempt": 2}).encode())
    made.apply_plan(mac.plan(reserve=2 * GB))
    assert [c for c in calls if c[0] == "fraction"] == [("fraction", 1.0, 0), ("fraction", 0.95, 0),
                                                        ("fraction", 0.9, 0)], "set once for each reserve"


def test_a_build_that_does_not_fit_the_card_is_refused_with_the_cards_numbers():
    made, runtime, _ = card_server(card=Card(total=24 * GB))
    runtime.torch.cuda.free = 20 * GB  # another process holds 4 GB of the card
    made.apply_plan(mac.plan(reserve=1 * GB, a=mac.entry("a", 21 * GB, pinned=True)))
    error = made.builds["a"].error
    assert error == ("does_not_fit: needs 21.0 GB; the card has 19.0 GB available beyond its reserve "
                     "(20.0 GB available, 1.0 GB reserved)")


def test_the_mac_runtime_keeps_its_own_measure():
    runtime = MpsRuntime(fake_torch(mps=True))
    assert runtime.device == "mps" and runtime.budget_from == "metal" and runtime.own_memory is False
    made = Server(None, runtime=mac.Runtime(36 * GB), loader=None, total=lambda: 48 * GB)
    assert made.own_memory is False and made.budget() == (36 * GB, "metal")


def test_on_a_card_the_machines_memory_is_read_from_meminfo_with_nothing_taken_off(monkeypatch):
    monkeypatch.setattr(pytorch_server.sys, "platform", "linux")
    meminfo = "MemTotal:       65536000 kB\nMemFree:         1000000 kB\nMemAvailable:   50000000 kB\n"
    monkeypatch.setattr(pytorch_server, "open", lambda path, encoding=None: io.StringIO(meminfo), raising=False)
    made = Server(None, runtime=CardRuntime(fake_torch()), loader=None)
    made.held = lambda: 15 * GB  # what its builds hold is on the card, not in the machine's memory
    assert made.host_available() == 50000000 * 1024


def test_the_servers_floors_and_margin_are_the_agents():
    assert pytorch_server.MIN_CAPABILITY == pytorch_install.MIN_CAPABILITY
    assert pytorch_server.BFLOAT16_CAPABILITY == pytorch_engine.BFLOAT16_CAPABILITY
    assert pytorch_server.HOST_MARGIN_SHARE == pytorch_engine.RESERVE_SHARE
    assert pytorch_server.LEAST_HOST_MARGIN == pytorch_engine.LEAST_RESERVE


# --- bfloat16 below compute capability 8.0 ---


def test_a_bfloat16_build_is_refused_on_a_card_below_8_0_before_anything_of_it_loads():
    made, runtime, _ = card_server(card=Card(capability=(7, 5)))
    made.apply_plan(mac.plan(reserve=1 * GB, bf=mac.entry("bf", 4 * GB, pinned=True, dtype="bfloat16"),
                             half=mac.entry("half", 4 * GB, pinned=True)))
    said = ("bf: bfloat16 is not run on this card: it has compute capability 7.5, and a card below 8.0 has no "
            "bfloat16 of its own — serve the build in float16 or float32 here")
    assert made.builds["bf"].fault == said and not made.builds["bf"].loaded
    assert made.builds["half"].loaded, "float16 runs on Turing"
    with pytest.raises(ModelFault, match="bfloat16 is not run on this card"):
        runtime.dtype("bfloat16")  # and the precision itself, should a load ever ask for it
    row = next(r for r in made.describe()["data"] if r["id"] == "bf")
    assert row["loaded"] is False and row["error"] == said


def test_a_bfloat16_build_runs_on_a_card_of_8_0_or_higher():
    made, _, _ = card_server(card=Card(capability=(8, 0)))
    made.apply_plan(mac.plan(reserve=1 * GB, bf=mac.entry("bf", 4 * GB, pinned=True, dtype="bfloat16")))
    assert made.builds["bf"].loaded and made.builds["bf"].fault is None


# --- a clip's frames, the machine's memory beside the card (D263 on a card) ---


def clip_server(*, card_free=None, host=64 * GB):
    made, runtime, machine = card_server(card=Card(total=48 * GB), host=host)
    made.apply_plan(clips.plan(reserve=1 * GB, clip=clips.clip_entry("clip", need=13 * GB)))
    build = made.builds["clip"]
    build.peak = build.held + 20 * GB  # what a clip may take at most, from its figure
    build.by_clip[(1280 * 704, 121)] = 10 * GB  # measured once
    if card_free is not None:
        runtime.torch.cuda.free = card_free
    return made, runtime, machine


def test_on_a_card_a_clips_frames_are_not_counted_against_the_card():
    frames = pytorch_server.clip_frames_bytes(1280 * 704, 121)
    assert 3 * GB < frames < 4 * GB
    # 11.5 GB of the card beyond its 1 GB reserve: its 10 GB on the card fits; with its frames, it
    # would not — and on a card the frames are not the card's.
    made, _, _ = clip_server(card_free=int(12.5 * GB))
    answer = made.predict("clip", clips.ask(width=1280, height=704, frames=121), clips.never_gone)
    assert answer["frames"] == 121


def test_on_a_card_a_clips_frames_are_counted_against_the_machines_own_memory():
    frames = pytorch_server.clip_frames_bytes(1280 * 704, 121)
    # The machine has 64 GB, of which a fifth (12.8 GB) is kept for the system: 15 GB available
    # leaves 2.2 GB for frames that take 3.5 GB.
    made, _, _ = clip_server(host=15 * GB)
    with pytest.raises(DoesNotFit) as refused:
        made.predict("clip", clips.ask(width=1280, height=704, frames=121), clips.never_gone)
    assert str(refused.value) == (
        "does_not_fit: a clip of 121 frames of 0.90 megapixels on clip needs 3.5 GB of the machine's own memory for "
        "its frames, beside the card; the machine has 2.2 GB available beyond the 12.8 GB kept for the system "
        "(15.0 GB available)")
    assert refused.value.figures == {"need_bytes": frames, "available_bytes": 15 * GB,
                                     "reserve_bytes": int(12.8 * GB), "kept_bytes": 0}


def test_on_a_card_a_clip_the_card_cannot_take_is_refused_in_the_cards_words():
    made, _, _ = clip_server(card_free=10 * GB)
    with pytest.raises(DoesNotFit) as refused:
        made.predict("clip", clips.ask(width=1280, height=704, frames=121), clips.never_gone)
    assert str(refused.value) == (
        "does_not_fit: a clip of 121 frames of 0.90 megapixels on clip needs 10.0 GB — what its size takes; the card "
        "has 9.0 GB available beyond its reserve (10.0 GB available, 1.0 GB reserved)")
    assert refused.value.figures == {"need_bytes": 10 * GB, "available_bytes": 10 * GB,
                                     "reserve_bytes": 1 * GB, "kept_bytes": 0}


def test_on_a_card_idle_builds_are_unloaded_for_a_request_one_after_another_without_a_wait():
    """A card's free memory shows an unload at once (D295): where one idle build is not enough, the
    next is unloaded at once, not after the 30 s a shared memory's lagging count is given (DPH-UNLOAD)."""
    now = {"t": 0.0}
    made, runtime, _ = card_server(card=Card(total=48 * GB), settle_s=30.0, clock=lambda: now["t"])
    made.sleep = lambda s: now.__setitem__("t", now["t"] + s)
    original = made._unload

    def frees(build):
        if build.pipeline is not None:
            runtime.allocated_now -= build.pipeline.size
        original(build)

    made._unload = frees
    made.apply_plan(mac.plan(reserve=1 * GB, a=mac.entry("a", 7 * GB, size=7 * GB, grows=11 * GB),
                             b=mac.entry("b", 6 * GB), c=mac.entry("c", 5 * GB)))
    made.predict("a", mac.BIG, mac.never_gone)
    made.predict("b", {"prompt": "x", "steps": 1}, mac.never_gone)
    made.predict("c", {"prompt": "x", "steps": 1}, mac.never_gone)
    runtime.torch.cuda.free = 3 * GB  # 2 GB beyond the reserve: 9 GB short of a's 11
    made.predict("a", mac.BIG, mac.never_gone)
    assert not made.builds["b"].loaded and not made.builds["c"].loaded and made.builds["a"].loaded
    assert now["t"] == 0.0, "read again at once after each unload"


def test_the_margin_kept_of_the_machines_memory_is_a_fifth_and_at_least_4_gb():
    assert card_server(host_total=64 * GB)[0].host_margin() == int(12.8 * GB)
    assert card_server(host_total=16 * GB)[0].host_margin() == 4 * GB
    assert card_server(host_total=None)[0].host_margin() == 4 * GB, "unread: the least"
