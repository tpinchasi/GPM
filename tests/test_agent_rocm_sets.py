"""The agent's sets for AMD's cards (D335, D336): an AMD card's LLVM target read from
the kernel's compute driver (D329's nodes) where AMD's tools are not installed; PyTorch's ROCm set and ONNX Runtime's
taken on a Linux machine whose AMD card they run on — NVIDIA's CUDA set first where a card runs it —
installed with the card's own libraries alone, from the set's own indexes beside the main one, and
kept only where the installed set runs a kernel on the card HIP puts first; the engine's budget on an
AMD card, never pinned; the server's ROCm runtime; ONNX Runtime's MIGraphX provider registered from
its own wheel.

No card, no network: the cards are the facts' stand-ins, the commands a stand-in runner's, PyTorch a
stand-in module."""

from __future__ import annotations

import json
import pathlib
import re
import sys
import types

import pytest
import test_agent_pytorch as agent
from gpm_agent import facts as agent_facts
from gpm_agent import (
    installs,
    onnx_install,
    pytorch_engine,
    pytorch_install,
    pytorch_server,
    rocm_devices,
    rocm_sets,
)
from gpm_agent.installs import InstallRefused, Release, Target
from gpm_agent.onnx_install import OnnxRuntimeSource, OnnxSet
from gpm_agent.platform import LINUX, Ran
from gpm_agent.pytorch_engine import PytorchFacts, checked_spec
from gpm_agent.pytorch_install import PytorchSet
from gpm_agent.rocm_sets import Device
from test_agent_amd_cards import MI300X, KernelFiles, machine
from test_pytorch_server_card import Card

GB = 10**9
TORCH_INDEX = "https://download.pytorch.org/whl/rocm10.0"
AMD_INDEXES = ("https://stable.repo.amd.com/rocm/onnxruntime/whl-next",
               "https://stable.repo.amd.com/rocm/core/whl-next")


def pinned(name, version, digit):
    return f"{name}=={version} \\\n    --hash=sha256:{digit * 64}\n"


GFX942 = Device("gfx942", pinned("rocm-sdk-device-gfx942", "10.0.0", "4"), 1_600_000_000)
GFX1100 = Device("gfx1100", pinned("rocm-sdk-device-gfx1100", "10.0.0", "5"), 228_000_000)
#: PyTorch's ROCm set: its common wheels 2.4 GB, and with gfx942's, the largest, 4 GB.
ROCM_SET = PytorchSet(
    torch="2.15.0", python="3.12", system="linux", platform="x86_64", accelerator="rocm",
    requirements=pinned("torch", "2.15.0+rocm10.0", "b") + pinned("rocm-sdk-core", "10.0.0", "c"),
    size_bytes=4 * GB, release="2.15.0.3", glibc="2.28", rocm_runtime="10.0.0", extra_indexes=(TORCH_INDEX,),
    devices=(GFX1100, GFX942))
INSTINCT = {"kind": "rocm", "name": "AMD Instinct MI300X", "memory_bytes": 192 * GB, "unified": False,
            "pci_address": "0000:c1:00.0", "target": "gfx942"}
RADEON = {"kind": "rocm", "name": "AMD Radeon RX 7900 XTX", "memory_bytes": 24 * GB, "unified": False,
          "pci_address": "0000:03:00.0", "target": "gfx1100"}
GRAPHICS = {"kind": "rocm", "name": "AMD Radeon Graphics", "memory_bytes": GB // 2, "unified": False,
            "pci_address": "0000:7c:00.0", "target": "gfx1036"}
UNREAD = {"kind": "rocm", "name": "AMD card 1002:74a1", "memory_bytes": 192 * GB, "unified": False,
          "pci_address": "0000:c1:00.0"}


def on_amd(*, amd=(INSTINCT,), nvidia=None, sets=(agent.LINUX_SET, ROCM_SET), run=None, environ=None, glibc="2.35"):
    return pytorch_install.PytorchSource(
        Target(LINUX, "x86_64"), python="3.12", sets=list(sets),
        cards=lambda: None if nvidia is None else [dict(c) for c in nvidia], glibc=lambda: glibc,
        run=run or agent.never_run, environ=environ or {}, amd_cards=lambda: [dict(c) for c in amd])


# --- the card's target, from the kernel's compute driver ---


def kfd_node(kernel, number, target_version, address=None):
    """A node of the kernel's compute-driver topology: a processor (target 0, no address) or a card."""
    home = kernel.root.joinpath(*rocm_devices.NODES, str(number))
    home.mkdir(parents=True)
    lines = ["cpu_cores_count 0", "simd_count 304", f"gfx_target_version {target_version}"]
    if address is not None:
        domain, bus, rest = address.split(":")
        slot, function = rest.split(".")
        lines += [f"location_id {(int(bus, 16) << 8) | (int(slot, 16) << 3) | int(function)}",
                  f"domain {int(domain, 16)}"]
    (home / "properties").write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize(("number", "target"), [
    (90402, "gfx942"), (90010, "gfx90a"), (90008, "gfx908"), (90500, "gfx950"), (100300, "gfx1030"),
    (110000, "gfx1100"), (110001, "gfx1101"), (120001, "gfx1201"), (0, None), (91600, None), (-1, None),
    (None, None)])
def test_the_kernels_number_for_a_target_is_read_as_amds_tools_name_it(number, target):
    assert rocm_devices.target_of(number) == target


@pytest.mark.skipif(sys.platform == "win32", reason="the kernel's file names cannot be made on Windows")
def test_a_card_in_a_container_with_none_of_amds_tools_takes_its_target_from_the_kernel(tmp_path):
    kernel = KernelFiles(tmp_path / "machine")
    kernel.module()
    kernel.device("0000:c1:00.0", **MI300X)
    kfd_node(kernel, 0, 0)
    kfd_node(kernel, 1, 90402, "0000:c1:00.0")
    kfd_node(kernel, 2, 110000, "0000:03:00.0")  # a card this agent was not given: no card of the facts
    probes, asked = machine(kernel)
    (card,) = agent_facts.accelerators(probes)
    assert (card["pci_address"], card["target"]) == ("0000:c1:00.0", "gfx942")
    assert rocm_devices.targets(probes) == {"0000:c1:00.0": "gfx942", "0000:03:00.0": "gfx1100"}


@pytest.mark.skipif(sys.platform == "win32", reason="the kernel's file names cannot be made on Windows")
def test_an_address_the_kernel_gives_two_targets_says_none(tmp_path):
    kernel = KernelFiles(tmp_path / "machine")
    kfd_node(kernel, 1, 90402, "0000:c1:00.0")
    kfd_node(kernel, 2, 90010, "0000:c1:00.0")
    kfd_node(kernel, 3, 110000, "0000:03:00.0")
    (kernel.root.joinpath(*rocm_devices.NODES, "4")).mkdir()  # a node whose files cannot be read says nothing
    probes, _ = machine(kernel)
    assert rocm_devices.targets(probes) == {"0000:03:00.0": "gfx1100"}
    nowhere, _ = machine(KernelFiles(tmp_path / "nowhere"))
    assert rocm_devices.targets(nowhere) == {}


# --- PyTorch's ROCm set ---


def rocm_json(**changes):
    data = {"torch": "2.15.0", "release": "2.15.0.3", "python": "3.12", "system": "linux", "platform": "x86_64",
            "accelerator": "rocm", "requirements": ROCM_SET.requirements, "size_bytes": 4 * GB, "glibc": "2.28",
            "rocm_runtime": "10.0.0", "extra_indexes": [TORCH_INDEX],
            "devices": {"gfx942": {"requirements": GFX942.requirements, "size_bytes": GFX942.size_bytes}}}
    data.update(changes)
    return {k: v for k, v in data.items() if v is not None}


def test_a_rocm_set_says_its_runtime_its_indexes_and_each_targets_wheels_or_is_no_set():
    made = PytorchSet.from_json(rocm_json())
    assert (made.accelerator, made.targets(), made.extra_indexes) == ("rocm", ("gfx942",), (TORCH_INDEX,))
    for missing in ("rocm_runtime", "extra_indexes", "devices", "glibc"):
        with pytest.raises(ValueError, match=f"says no .*{missing}"):
            PytorchSet.from_json(rocm_json(**{missing: None}))
    for index in ("http://download.pytorch.org/whl/rocm10.0", "https://user:secret@mirror.example/simple",
                  "https://mirror.example/simple --trusted-host x"):
        with pytest.raises(ValueError, match="not an https address without a credential"):
            PytorchSet.from_json(rocm_json(extra_indexes=[index]))
    with pytest.raises(ValueError, match="not hash-locked"):
        PytorchSet.from_json(rocm_json(devices={"gfx942": {"requirements": "rocm-sdk-device-gfx942==10.0.0\n",
                                                           "size_bytes": 1}}))
    with pytest.raises(ValueError, match="not an LLVM target"):
        PytorchSet.from_json(rocm_json(devices={"942": {"requirements": GFX942.requirements, "size_bytes": 1}}))
    with pytest.raises(ValueError, match="the agent installs mps, cuda, rocm"):
        PytorchSet.from_json(rocm_json(accelerator="vulkan"))


async def test_a_linux_machine_with_an_amd_card_takes_the_rocm_set_and_with_an_nvidia_card_the_cuda_set():
    assert (await on_amd().choose("2.15.0.3")).accelerator == "rocm"
    assert (await on_amd(nvidia=(agent.ADA,)).choose("2.15.0.3")).accelerator == "cuda", "CUDA's first"
    assert (await on_amd(nvidia=(agent.PASCAL,)).choose("2.15.0.3")).accelerator == "rocm", \
        "an NVIDIA card the CUDA set does not run on leaves the AMD card's"
    assert pytorch_install.sets_for("3.12", "linux", "x86_64", [ROCM_SET, agent.LINUX_SET]) == [agent.LINUX_SET,
                                                                                                ROCM_SET]
    assert pytorch_install.sets_for("3.12", "linux", "x86_64", [ROCM_SET, agent.LINUX_SET],
                                    accelerator="cuda") == [agent.LINUX_SET]


@pytest.mark.parametrize(("amd", "says"), [
    ((), "its ROCm set (AMD's cards): no AMD card here for the agent: the kernel's amdgpu driver holds none, or this "
         "agent was not given /dev/kfd and the card's render node"),
    ((GRAPHICS,), "no AMD card here that this PyTorch runs on — AMD Radeon Graphics (card 0): its LLVM target, "
                  "gfx1036, is not one this set has AMD's libraries for (gfx1100, gfx942)"),
    ((UNREAD,), "AMD card 1002:74a1 (card 0): its LLVM target could not be read"),
])
async def test_a_machine_neither_set_runs_on_is_refused_with_both_reasons_before_anything_is_fetched(amd, says):
    with pytest.raises(InstallRefused) as refused:
        await on_amd(amd=amd).choose("2.15.0.3")
    said = str(refused.value)
    assert said.startswith("PyTorch 2.15.0.3 is not installed here: its CUDA set (NVIDIA's cards): nvidia-smi does "
                           "not answer here") and says in said
    assert said.endswith("`gpm-agent prerequisites` at a terminal here says what the CUDA set needs (it does not "
                         "check an AMD card)"), "the command checks the CUDA set alone, and says so"
    with pytest.raises(InstallRefused) as refused:
        await on_amd(amd=amd, sets=(ROCM_SET,)).choose("2.15.0.3")
    assert "prerequisites" not in str(refused.value), "a ROCm set alone: the command would check nothing of it"


def rocm_check(target="gfx942", arches="gfx1100,gfx90a,gfx942", kernel="kernel ran"):
    return f"torch 2.15.0+rocm10.0\nhip 7.15.26333 True\ntarget {target} {arches}\n{kernel}\n"


async def stage_on_amd(commands, tmp_path, amd=(INSTINCT,), environ=None, asked=None):
    into = tmp_path / "pytorch" / "8192" / "2.15.0.3.partial"
    into.mkdir(parents=True)
    await on_amd(run=commands, amd=amd, environ=environ).stage(
        None, Release("2.15.0.3", "v2.15.0.3", ()), into, lambda *a: None,
        (lambda needed, what: asked.append(needed)) if asked is not None else None)
    return into


async def test_a_rocm_set_installs_the_libraries_of_its_cards_targets_alone_from_its_own_index_beside_pypi(tmp_path):
    commands, asked = agent.Commands(rocm_check()), []
    into = await stage_on_amd(commands, tmp_path, asked=asked)
    assert (into / "requirements.txt").read_text() == ROCM_SET.requirements + GFX942.requirements, "not gfx1100's"
    pip = next(call for call in commands.calls if call[1:5] == ["-I", "-m", "pip", "install"])
    assert pip[pip.index("--index-url") + 1] == "https://pypi.org/simple"
    assert pip[pip.index("--extra-index-url") + 1] == TORCH_INDEX
    assert "--require-hashes" in pip and "--no-deps" in pip, "every file still checked against its digest"
    assert asked == [4 * GB * 4], "its common wheels and gfx942's, held while they install, four times over"
    check = commands.calls[-1][-1]
    assert "print('hip', hip, seen)" in check and "gcnArchName" in check and "c.synchronize(0)" in check
    assert "CUDA_VISIBLE_DEVICES" not in commands.environments[-1], "never pinned: the card HIP puts first"
    assert pytorch_install.accelerator_in(into) == "rocm"


async def test_two_amd_cards_of_two_targets_install_both_and_an_owners_directory_needs_no_other_index(tmp_path):
    commands, asked = agent.Commands(rocm_check()), []
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    into = await stage_on_amd(commands, tmp_path, amd=(RADEON, INSTINCT), asked=asked,
                              environ={"GPM_PYPI_INDEX": str(wheels)})
    assert (into / "requirements.txt").read_text() == ROCM_SET.requirements + GFX1100.requirements + GFX942.requirements
    pip = next(call for call in commands.calls if call[1:5] == ["-I", "-m", "pip", "install"])
    assert "--no-index" in pip and "--extra-index-url" not in pip
    assert asked == [(4 * GB + GFX1100.size_bytes) * 4]


@pytest.mark.parametrize(("says", "refused"), [
    ("torch 2.15.0+cu132\nhip None False\n", "is not a ROCm build (torch.version.hip is not set)"),
    ("torch 2.15.0+rocm10.0\nhip 7.15.26333 False\n",
     "sees no AMD card (torch.cuda.is_available() is false; its HIP is 7.15.26333): the amdgpu driver does not run "
     "this ROCm"),
    (rocm_check(target="gfx1036"), "has no kernels for the card HIP puts first, which its server would run on (LLVM "
                                   "target gfx1036; AMD's libraries were installed for gfx942"),
    (rocm_check(arches="gfx90a,gfx1100"), "its PyTorch is built for gfx90a, gfx1100"),
    (rocm_check(kernel="kernel failed: RuntimeError HIP error: invalid device function"),
     "could not run a kernel on the card HIP puts first (failed: RuntimeError HIP error: invalid device function)"),
    (rocm_check(kernel=""), "could not run a kernel on the card HIP puts first (nothing said)"),
])
async def test_an_installed_rocm_set_that_does_not_run_on_the_card_hip_puts_first_is_refused_in_words(
        says, refused, tmp_path):
    with pytest.raises(InstallRefused) as said:
        await stage_on_amd(agent.Commands(says), tmp_path)
    assert refused in str(said.value) and str(said.value).endswith("nothing of it is kept")


def test_a_rocm_check_is_read_from_its_own_lines():
    assert rocm_sets.hip_seen("hip 7.15.26333 True\n") == ("7.15.26333", True)
    assert rocm_sets.hip_seen("hip None False") == (None, False)
    assert rocm_sets.target_seen(rocm_check()) == ("gfx942", ["gfx1100", "gfx90a", "gfx942"], "ran")
    assert rocm_sets.target_seen("target - -\n") == (None, [], None)
    assert pytorch_install.check_argv(pathlib.Path("/v"))[-1].endswith("print('torch', torch.__version__)")
    assert pytorch_install.accelerator_in(pathlib.Path("/nowhere")) is None


# --- the engine on an AMD card ---


def amd_engine(tmp_path, monkeypatch, cards, spec=agent.SPEC, **settings) -> PytorchFacts:
    monkeypatch.setattr(pytorch_engine.machine_facts, "amd_cards", lambda probes: [dict(c) for c in cards])
    probes = agent_facts.Probes(system=lambda: "Linux", machine=lambda: "x86_64", run=lambda argv: None,
                                read=lambda path: "MemTotal: 65536000 kB\nMemAvailable: 50000000 kB\n"
                                if path == "/proc/meminfo" else None)
    engine = PytorchFacts(agent.settings_for(tmp_path, **settings), hub_transport=agent.Hub().transport(),
                          probes=probes, environ={})
    engine.set_specs({agent.TAG: checked_spec(agent.TAG, spec)})
    return engine


async def test_on_amd_cards_the_budget_is_the_least_card_it_may_run_on_never_pinned_and_each_other_said(
        tmp_path, monkeypatch):
    engine = amd_engine(tmp_path, monkeypatch, (INSTINCT, RADEON, UNREAD))
    async with agent.client(engine) as c:
        facts = await engine.describe(c)
    assert facts["memory"] == {"budget_bytes": 24 * GB, "budget_from": "card", "reserve_bytes": GB,
                               "total_bytes": 24 * GB}, "HIP may put either first: the lesser counts"
    assert facts["card"] is None and facts["card_not_pinned"] == rocm_sets.UNPINNED
    assert facts["cards_not_used"] == [{"card": 2, "name": "AMD card 1002:74a1", "why": (
        "its LLVM target could not be read (AMD's amd-smi does not say it, nor the kernel's compute driver)")}]
    assert engine._card() is None and pytorch_engine.server_environment(tmp_path, None).get("CUDA_VISIBLE_DEVICES") \
        is None


async def test_on_an_amd_card_no_build_is_refused_for_bfloat16(tmp_path, monkeypatch):
    engine = amd_engine(tmp_path, monkeypatch, (RADEON,), spec=agent.SPEC | {"dtype": "bfloat16"})
    assert engine._card_refusal({"dtype": "bfloat16"}) is None


def test_the_engine_reads_which_set_its_version_was_made_from(tmp_path):
    (tmp_path / pytorch_install.ACCELERATOR_FILE).write_text("rocm\n")
    assert pytorch_install.accelerator_in(tmp_path) == "rocm"
    (tmp_path / pytorch_install.ACCELERATOR_FILE).write_text("vulkan\n")
    assert pytorch_install.accelerator_in(tmp_path) is None


# --- the server's ROCm runtime ---


class AmdCard(Card):
    """`torch.cuda` as a ROCm build answers it: an AMD card, named by its LLVM target and features."""

    def __init__(self, arch="gfx942:sramecc+:xnack-", arches=("gfx90a", "gfx942", "gfx1100"), **more):
        super().__init__(arches=arches, **more)
        self.arch = arch

    def get_device_properties(self, device=None):
        return types.SimpleNamespace(gcnArchName=self.arch)

    def get_device_capability(self, device=None):
        return (9, 4)  # what HIP answers, which is no NVIDIA compute capability


def rocm_torch(card=None):
    return types.SimpleNamespace(
        cuda=card or AmdCard(), version=types.SimpleNamespace(cuda=None, hip="7.15.26333"),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
        mps=types.SimpleNamespace(), float16="float16", bfloat16="bfloat16", float32="float32")


def test_a_rocm_build_of_pytorch_runs_builds_on_an_amd_card_through_torch_cuda(monkeypatch):
    monkeypatch.setattr(pytorch_server.sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "torch", rocm_torch(AmdCard(total=192 * GB)))
    runtime = pytorch_server.TorchRuntime()
    assert isinstance(runtime, pytorch_server.RocmRuntime) and runtime.device == "cuda:0"
    assert runtime.unavailable() is None and runtime.target() == "gfx942"
    assert (runtime.budget(), runtime.budget_from, runtime.own_memory) == (192 * GB, "card", True)
    assert runtime.dtype("bfloat16") == "bfloat16" and runtime.refusal({"dtype": "bfloat16"}) is None, \
        "every card ROCm supports runs bfloat16"


@pytest.mark.parametrize(("platform", "card", "says"), [
    ("linux", AmdCard(available=False), "PyTorch (HIP 7.15.26333) sees no AMD card here"),
    ("linux", AmdCard(arch="gfx1036"), "this PyTorch has no kernels for the AMD card's LLVM target gfx1036 (it is "
                                       "built for gfx1100, gfx90a, gfx942)"),
    ("linux", AmdCard(arch="unknown"), "the AMD card's LLVM target could not be read"),
    ("darwin", AmdCard(), "PyTorch's ROCm runs builds on an AMD card on Linux only"),
])
def test_where_a_rocm_build_cannot_run_the_server_says_why(monkeypatch, platform, card, says):
    monkeypatch.setattr(pytorch_server.sys, "platform", platform)
    monkeypatch.setitem(sys.modules, "torch", rocm_torch(card))
    assert says in pytorch_server.RocmRuntime(rocm_torch(card)).unavailable()


# --- ONNX Runtime's ROCm set ---


ONNX_GFX942 = Device("gfx942", pinned("rocm-sdk-device-gfx942", "10.2.0", "6"), 1_500_000_000)


def onnx_sets():
    common = dict(python="3.12", system="linux", platform="x86_64", glibc="2.28")
    return [OnnxSet(onnxruntime="1.32.0", accelerator="cpu", requirements=pinned("onnxruntime", "1.32.0", "1"),
                    size_bytes=50 * 10**6, **common),
            OnnxSet(onnxruntime="1.32.0", accelerator="cuda", requirements=pinned("onnxruntime-gpu", "1.32.0", "2"),
                    size_bytes=15 * 10**8, driver_floor="580.65.06", **common),
            OnnxSet(onnxruntime="1.29.0", accelerator="rocm", size_bytes=2 * GB, rocm_runtime="10.2.0",
                    requirements=pinned("onnxruntime", "1.29.0", "3") + pinned("onnxruntime-ep-migraphx",
                                                                              "1.0.0+rocm10.2.0", "7"),
                    extra_indexes=AMD_INDEXES, devices=(ONNX_GFX942,), **common)]


def onnx_on(*, amd=(INSTINCT,), nvidia=None, run=None, rented=False):
    return OnnxRuntimeSource(Target(LINUX, "x86_64"), python="3.12", sets=onnx_sets(),
                             cards=lambda: None if nvidia is None else [dict(c) for c in nvidia],
                             glibc=lambda: "2.35", run=run or agent.never_run, environ={},
                             amd_cards=lambda: [dict(c) for c in amd], rented=rented)


async def test_an_amd_machines_latest_onnx_runtime_is_the_newest_its_card_runs_and_others_keep_the_newest():
    assert (await onnx_on().latest(None)).version == "1.29.0", "AMD's provider is for 1.29: a card over a release"
    assert (await onnx_on(nvidia=(agent.ADA,)).latest(None)).version == "1.32.0"
    assert (await onnx_on(amd=()).latest(None)).version == "1.32.0", "no card: the processor's newest"
    assert (await onnx_on(amd=(GRAPHICS,)).latest(None)).version == "1.32.0"
    chosen, _ = await onnx_on().choose("1.29.0")
    assert chosen.accelerator == "rocm"
    chosen, not_a_card = await onnx_on(amd=(GRAPHICS,)).choose("1.32.0")
    assert chosen.accelerator == "cpu" and "nvidia-smi does not answer" in "; ".join(not_a_card)
    with pytest.raises(InstallRefused, match="gfx1036, is not one this set has AMD's libraries for"):
        await onnx_on(amd=(GRAPHICS,)).choose("1.29.0")


def test_an_onnx_rocm_set_that_does_not_say_its_runtime_indexes_or_targets_is_no_set():
    data = {"onnxruntime": "1.29.0", "python": "3.12", "system": "linux", "platform": "x86_64",
            "accelerator": "rocm", "requirements": "", "size_bytes": 1, "glibc": "2.28", "rocm_runtime": "10.2.0",
            "extra_indexes": list(AMD_INDEXES),
            "devices": {"gfx942": {"requirements": ONNX_GFX942.requirements, "size_bytes": 1}}}
    assert OnnxSet.from_json(data).targets() == ("gfx942",)
    for missing in ("rocm_runtime", "extra_indexes", "devices", "glibc"):
        with pytest.raises(ValueError, match=missing):
            OnnxSet.from_json({k: v for k, v in data.items() if k != missing})


class OnnxCommands:
    def __init__(self, says):
        self.says, self.calls = says, []

    async def __call__(self, argv, **options):
        self.calls.append(list(argv))
        if argv[1:4] == ["-I", "-m", "venv"]:
            (pathlib.Path(argv[4]) / "bin").mkdir(parents=True)
            (pathlib.Path(argv[4]) / "bin" / "python").write_text("")
            return Ran(0, "")
        if argv[1:5] == ["-I", "-m", "pip", "install"]:
            return Ran(0, "")
        return Ran(0, self.says)


async def stage_onnx(commands, tmp_path, rented=False):
    into = tmp_path / "onnx" / "8190" / "1.29.0.partial"
    into.mkdir(parents=True)
    await onnx_on(run=commands, rented=rented).stage(None, Release("1.29.0", "v1.29.0", ()), into, lambda *a: None)
    return into


class ProviderCommands(OnnxCommands):
    def __init__(self, provider, code=0):
        super().__init__("onnxruntime 1.29.0\n")
        self.provider, self.code = provider, code

    async def __call__(self, argv, **options):
        if onnx_install.ROCM_CHECK in argv:
            self.calls.append(list(argv))
            return Ran(self.code, self.provider)
        return await super().__call__(argv, **options)


async def test_an_onnx_rocm_set_installs_its_cards_libraries_and_serves_on_amds_provider_where_a_session_ran(tmp_path):
    commands = ProviderCommands("amd provider ran\n")
    into = await stage_onnx(commands, tmp_path)
    assert (into / "requirements.txt").read_text() == onnx_sets()[2].requirements + ONNX_GFX942.requirements
    pip = next(call for call in commands.calls if call[1:5] == ["-I", "-m", "pip", "install"])
    assert [pip[i + 1] for i, arg in enumerate(pip) if arg == "--extra-index-url"] == list(AMD_INDEXES)
    check = commands.calls[-1]
    assert check[-2:] == [onnx_install.ROCM_CHECK, str(into)], "the server copied into the version, run as it runs"
    assert (into / "onnx_server.py").is_file() and "onnx_server.amd_device" in onnx_install.ROCM_CHECK
    assert (into / "amd-provider-proved").is_file(), "the server registers AMD's provider"
    assert onnx_install.accelerator_in(into) == "rocm"


@pytest.mark.parametrize(("says", "code", "why"), [
    ("amd provider AMD's MIGraphXExecutionProvider finds no card here\n", 0, "finds no card here"),
    ("amd provider AMD's MIGraphXExecutionProvider could not run a session on the card: RuntimeError: hipErrorNoBinary\n",
     0, "hipErrorNoBinary"),
    ("", -11, "the check ended with -11"),
])
async def test_an_onnx_rocm_set_whose_provider_does_not_run_on_the_card_is_kept_and_serves_on_the_processor(
        tmp_path, says, code, why):
    """D336: the facts prove the card's target, not its driver, its device files or the provider —
    only the install's session does. The set holds ONNX Runtime itself, so a version whose provider
    did not run is kept, as the processor's set would serve: never a machine left serving nothing."""
    into = await stage_onnx(ProviderCommands(says, code), tmp_path)
    assert not (into / "amd-provider-proved").exists(), "the server never registers it"
    assert onnx_install.accelerator_in(into) == "rocm"
    log = (tmp_path / "onnx" / "8190" / "logs" / onnx_install.INSTALL_LOG).read_text()
    assert "is kept, and serves on the processor" in log and why in log


@pytest.mark.parametrize(("says", "code", "why"), [
    ("amd provider AMD's MIGraphXExecutionProvider finds no card here\n", 0, "finds no card here"),
    ("", -11, "the check ended with -11"),
])
async def test_on_a_machine_the_pool_rents_an_onnx_rocm_set_whose_provider_does_not_run_is_refused(
        tmp_path, says, code, why):
    """D336 (3): rented, refused — the pool releases the machine (D304) rather than pay for a
    card its builds would not use (D303, D81); owned, kept on the processor (the test above)."""
    with pytest.raises(InstallRefused, match="could not run a session on the AMD card") as said:
        await stage_onnx(ProviderCommands(says, code), tmp_path, rented=True)
    assert why in str(said.value) and "nothing of it is kept" in str(said.value)


def test_the_agent_says_its_machine_is_rented_where_the_pool_set_up_its_dead_man_timer(tmp_path, monkeypatch):
    """A machine the pool rents is one whose heartbeat file it set (D63); an owned one has none."""
    from gpm_agent import app as agent_app
    from gpm_agent.settings import Settings

    assert installs.source_for("onnx", Target(LINUX, "x86_64")).rented is False, "owned: off unless said"
    assert installs.source_for("onnx", Target(LINUX, "x86_64"), rented=True).rented is True
    seen = []
    real = installs.source_for
    monkeypatch.setattr(agent_app.installs, "source_for",
                        lambda engine, target, **options: (seen.append(options.get("rented")),
                                                           real(engine, target, **options))[1])
    for heartbeat in (None, str(tmp_path / "heartbeat")):
        settings = Settings(key_hash="x", engine="onnx", install_engines=True, engines_path=str(tmp_path / "engines"),
                            models_path=str(tmp_path / "models"), heartbeat_file=heartbeat)
        agent_app.default_installer(settings, None)
    assert seen == [False, True]


def test_the_provider_check_runs_the_servers_own_code_and_says_where_the_provider_is_not_installed(tmp_path):
    """The check's text, run for real by an interpreter with ONNX Runtime and no provider wheel."""
    pytest.importorskip("onnxruntime")
    import subprocess

    (tmp_path / "onnx_server.py").write_bytes(onnx_install.server_source())
    ran = subprocess.run([sys.executable, "-I", "-c", onnx_install.ROCM_CHECK, str(tmp_path)],
                         capture_output=True, text=True, timeout=60, check=False)
    assert ran.returncode == 0, ran.stderr
    assert onnx_install.provider_said(ran.stdout) == "not installed"
    assert onnx_install.provider_said("onnxruntime 1.29.0\n") is None


# --- an AMD machine moves to the ROCm set's older release, and is never stuck there ---


def onnx_installer(tmp_path, source, running, accelerator=None):
    engine_dir = tmp_path / "onnx" / "8190"
    (engine_dir / running).mkdir(parents=True)
    if accelerator is not None:
        (engine_dir / running / onnx_install.ACCELERATOR_FILE).write_text(accelerator + "\n")
    from test_agent_installs import StandInServer

    installer = installs.Installer(source, engine_dir, StandInServer())
    installer.record.running = running
    return installer


@pytest.mark.parametrize("accelerator", ["cpu", None])
async def test_an_amd_host_running_the_processors_newer_set_moves_to_the_rocm_sets_release(tmp_path, accelerator):
    """D336: the ROCm set for an AMD card is a move up from the processor's set of a newer
    release — or from an install of before the file said its set — never a downgrade refused."""
    source = onnx_on()
    installer = onnx_installer(tmp_path, source, "1.32.0", accelerator)
    installer.record.latest = (await source.latest(None)).version
    assert installer.record.latest == "1.29.0"
    assert installer._latest_is_older() is None, "not ignored as older"
    assert installer._older_than_running("1.29.0") is False, "and not refused when asked for by name"
    with pytest.raises(installs.Refused, match="no newer version is staged here yet"):
        installer._switch_target(installs.LATEST)
    assert installer._needs_work(installs.LATEST), "it is staged"


async def test_a_version_asked_for_by_name_after_a_restart_reads_the_cards_off_the_event_loop(tmp_path):
    """The card tools take seconds: a version asked for before any `latest` (an agent just restarted)
    is compared with the cards read in a thread, never on the loop — and moves up all the same."""
    import threading

    seen = []
    source = onnx_on()
    source.amd_cards = lambda: (seen.append(threading.current_thread().name), [dict(INSTINCT)])[1]
    source.cards = lambda: (seen.append(threading.current_thread().name), None)[1]
    installer = onnx_installer(tmp_path, source, "1.32.0", "cpu")
    assert source.moves_up_to("1.29.0", installer.engine_dir / "1.32.0") is False, "unread: by number, no tool run"
    assert seen == []

    async def staged(version):
        return None

    installer._stage_job = staged
    await installer.want("1.29.0", False)
    assert seen and threading.current_thread().name not in seen, "read in a thread"
    assert source.moves_up_to("1.29.0", installer.engine_dir / "1.32.0") is True, "and the move up holds"


def test_amds_tools_are_asked_again_only_as_the_facts_ask_them(monkeypatch):
    """`rocm_sets.amd_cards` keeps its probes, so what AMD's tools said is reused (`facts`'s rule)."""
    made = []

    class Probes:
        def __init__(self):
            made.append(self)

        @staticmethod
        def system():
            return "Linux"

    monkeypatch.setattr(agent_facts, "Probes", Probes)
    monkeypatch.setattr(agent_facts, "amd_cards", lambda probes: [{"probes": id(probes)}])
    monkeypatch.setattr(rocm_sets, "_PROBES", None)
    first, second = rocm_sets.amd_cards(), rocm_sets.amd_cards()
    assert len(made) == 1 and first == second


async def test_a_card_install_is_never_replaced_by_an_older_release_and_no_card_keeps_the_numbers(tmp_path):
    on_cuda = onnx_installer(tmp_path / "a", onnx_on(), "1.32.0", "cuda")
    on_cuda.record.latest = "1.29.0"
    assert on_cuda._latest_is_older() is not None and on_cuda._older_than_running("1.29.0")
    no_card = onnx_on(amd=(GRAPHICS,))
    plain = onnx_installer(tmp_path / "b", no_card, "1.32.0", "cpu")
    plain.record.latest = (await no_card.latest(None)).version
    assert plain.record.latest == "1.32.0" and plain._older_than_running("1.29.0"), "no card it runs: by number"


# --- what the pool reads of the agent's sets ---


def test_the_install_need_and_the_accelerators_carried_are_read_per_accelerator(monkeypatch):
    rocm = PytorchSet.from_json(rocm_json())
    monkeypatch.setattr(pytorch_install, "load_sets", lambda sets_dir=None: [agent.LINUX_SET, rocm])
    assert installs.carried_accelerators("pytorch", "linux", "x86_64") == frozenset({"cuda", "rocm"})
    assert installs.newest_install_need_bytes("pytorch", "linux", "x86_64") == 4 * GB * 4, "the most of every set"
    assert installs.newest_install_need_bytes("pytorch", "linux", "x86_64", "cuda") == 3 * GB * 4
    assert installs.newest_install_need_bytes("pytorch", "linux", "x86_64", "rocm") == 4 * GB * 4
    monkeypatch.setattr(onnx_install, "load_sets", lambda sets_dir=None: onnx_sets())
    assert installs.newest_install_need_bytes("onnx", "linux", "x86_64", "rocm") == 2 * GB * 4, \
        "the ROCm set's own newest, though older than the processor's"
    assert installs.newest_install_need_bytes("onnx", "linux", "x86_64", "cuda") == 15 * 10**8 * 4
    assert installs.carried_accelerators("whisper.cpp", "linux", "x86_64") is None


# --- ONNX Runtime's server on AMD's provider ---


def amd_runtime(monkeypatch, tmp_path, devices=("card 0", "card 1"), *, proved=True, takes=True, answer=2.0):
    """ONNX Runtime, a stand-in, with AMD's provider's wheel beside it: what is registered, and the
    sessions made — on the devices they were given."""
    import numpy
    from gpm_agent import onnx_server

    registered, sessions = [], []

    class Options:
        def __init__(self):
            self.devices = None

        def add_provider_for_devices(self, found, options):
            self.devices = [d.device for d in found]

    class Session:
        def __init__(self, model, sess_options=None, providers=None):
            self.devices, self.model = getattr(sess_options, "devices", None), model
            sessions.append(self)

        def get_providers(self):
            return ["MIGraphXExecutionProvider", "CPUExecutionProvider"] if takes and self.devices else \
                ["CPUExecutionProvider"]

        def run(self, names, feeds):
            return [numpy.full((1, 4), answer, numpy.float32)]

    runtime = types.SimpleNamespace(
        SessionOptions=Options, InferenceSession=Session, get_available_providers=lambda: ["CPUExecutionProvider"],
        register_execution_provider_library=lambda name, path: registered.append((name, path)),
        get_ep_devices=lambda: [types.SimpleNamespace(ep_name="MIGraphXExecutionProvider", device=d) for d in devices]
        + [types.SimpleNamespace(ep_name="CPUExecutionProvider", device="cpu")])
    plugin = types.ModuleType("onnxruntime_ep_migraphx")
    plugin.get_ep_names = lambda: ["MIGraphXExecutionProvider"]
    plugin.get_library_paths = lambda: ["/env/lib/onnxruntime_ep_migraphx/libmigraphx_ep.so"]
    plugin.__spec__ = importlib_spec("onnxruntime_ep_migraphx")
    monkeypatch.setitem(sys.modules, "onnxruntime_ep_migraphx", plugin)
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    monkeypatch.setattr(onnx_server, "_PLUGIN_DEVICES", {})
    monkeypatch.setattr(onnx_server, "__file__", str(tmp_path / "onnx_server.py"))
    if proved:
        (tmp_path / onnx_server.AMD_PROVED).write_text("MIGraphXExecutionProvider\n")
    return onnx_server, runtime, registered, sessions


def importlib_spec(name):
    import importlib.machinery

    return importlib.machinery.ModuleSpec(name, None)


def test_amds_provider_proved_at_install_runs_every_session_on_one_card_it_ran_a_session_on(monkeypatch, tmp_path):
    onnx_server, runtime, registered, sessions = amd_runtime(monkeypatch, tmp_path)
    assert onnx_server.providers_here() == ["MIGraphXExecutionProvider", "CPUExecutionProvider"]
    assert registered == [("MIGraphXExecutionProvider", "/env/lib/onnxruntime_ep_migraphx/libmigraphx_ep.so")]
    assert [(s.devices, s.model) for s in sessions] == [(["card 0"], onnx_server.CHECK_MODEL)], \
        "the small graph, run on the first card alone at the start"
    made = onnx_server.session_for(runtime, "/m.onnx", runtime.SessionOptions(),
                                   ["MIGraphXExecutionProvider", "CPUExecutionProvider"])
    assert made.devices == ["card 0"], "a build's session on that one card, never on every card the provider lists"


@pytest.mark.parametrize(("change", "says"), [
    ({"proved": False}, None),
    ({"devices": ()}, "finds no card here"),
    ({"takes": False}, "took no session on the card (ONNX Runtime ran it on CPUExecutionProvider)"),
    ({"answer": 3.0}, "answered wrong"),
])
def test_amds_provider_not_proved_or_not_running_on_the_card_leaves_the_processor_serving(
        monkeypatch, tmp_path, capsys, change, says):
    onnx_server, _, registered, _ = amd_runtime(monkeypatch, tmp_path, **change)
    assert onnx_server.providers_here() == ["CPUExecutionProvider"]
    if says is None:
        assert registered == [], "unproved at install: never registered, so it can break nothing"
    else:
        assert says in capsys.readouterr().err


def test_the_graph_a_provider_is_proved_with_runs_and_answers(monkeypatch):
    onnxruntime = pytest.importorskip("onnxruntime")
    import numpy
    from gpm_agent import onnx_server

    session = onnxruntime.InferenceSession(onnx_server.CHECK_MODEL, providers=["CPUExecutionProvider"])
    assert float(session.run(None, {"x": numpy.ones((1, 4), numpy.float32)})[0].sum()) == 8.0


def test_a_build_on_amds_provider_runs_requests_one_at_a_time(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    import test_onnx_server as served
    from gpm_agent import onnx_server

    real = onnx_server.session_for

    class OnMigraphx:
        def __init__(self, session):
            self.session = session

        def __getattr__(self, name):
            return getattr(self.session, name)

        def get_providers(self):
            return ["MIGraphXExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.setattr(onnx_server, "session_for", lambda *a: OnMigraphx(real(*a)))
    build = onnx_server.Build("a/b/i.onnx", served.identity(tmp_path / "i.onnx"), served.TENSOR_SPEC, 8, served.CPU)
    assert build.max_batch == 1, "MIGraphX compiles for each shape: a new batch size would compile under a request"
    monkeypatch.setattr(onnx_server, "session_for", real)
    assert onnx_server.Build("a/b/i.onnx", tmp_path / "i.onnx", served.TENSOR_SPEC, 8, served.CPU).max_batch == 8


def test_the_sets_carried_today_are_json_the_agent_reads():
    for path in sorted((agent.ROOT / "agent/src/gpm_agent/pytorch_sets").glob("*.json")):
        PytorchSet.from_json(json.loads(path.read_text()))


def test_once_a_rocm_set_is_carried_every_newer_release_carries_one_for_each_python():
    """An AMD machine is told the newest version (`latest`), as every machine is: a release whose CUDA
    set had no ROCm set beside it would leave AMD's cards none, and the pool would still rent them
    (D335)."""
    carried = pytorch_install.load_sets()
    rocm = {(s.version, s.python) for s in carried if s.accelerator == "rocm"}
    if not rocm:
        return
    first = min(installs.version_key(version) for version, _ in rocm)
    for locked in carried:
        if (locked.system, locked.platform, locked.accelerator) == ("linux", "x86_64", "cuda") \
                and installs.version_key(locked.version) >= first:
            assert (locked.version, locked.python) in rocm, f"PyTorch {locked.version} for Python {locked.python}"


#: The LLVM targets every carried ROCm set has AMD's libraries for (D335 (1)): `tools/rocm-lock`'s.
TARGETS = ("gfx1030", "gfx1100", "gfx1101", "gfx1102", "gfx1200", "gfx1201", "gfx908", "gfx90a", "gfx942", "gfx950")
PINNED = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==(\S+) \\\n    --hash=sha256:([0-9a-f]{64})$", re.MULTILINE)


def pins_of(requirements):
    """Each requirement of a set as (name, version, digest) — and the text holds nothing else."""
    found = PINNED.findall(requirements)
    assert len(found) == requirements.count("==") == requirements.count("--hash=sha256:"), "one digest a pin"
    return found


def test_the_rocm_sets_carried_are_whole_for_every_python_the_cuda_sets_are_and_every_target():
    """The ROCm sets the agent ships (D335, D336): read by the agent as it reads every set, each
    for every target, each target's wheel pinned to the digest read from AMD's index, the same file
    and digest for every Python."""
    carried = pytorch_install.load_sets()
    # A set holding a package not yet published (DPH-SEMAMBA-OUT) is never chosen: held by its own test.
    rocm = [s for s in carried if s.accelerator == "rocm" and not s.pending()]
    assert rocm, "this release carries PyTorch's ROCm sets"
    for release in {s.version for s in rocm}:
        cuda = {s.python for s in carried if (s.version, s.platform, s.accelerator) == (release, "x86_64", "cuda")}
        assert {s.python for s in rocm if s.version == release} == cuda, f"every Python {release}'s CUDA set has"
    onnx = [s for s in onnx_install.load_sets() if s.accelerator == "rocm"]
    assert {(s.onnxruntime, s.python) for s in onnx} == {("1.29.0", p) for p in ("3.11", "3.12", "3.13", "3.14")}, \
        "the release AMD's provider is built for (D336 (2))"

    for engine, sets, runtime, own in (
            ("pytorch", rocm, "10.0.0", {"torch": "2.15.0+rocm10.0", "triton-rocm": "3.9.0"}),
            ("onnx", onnx, "10.2.0", {"onnxruntime": "1.29.0", "onnxruntime-ep-migraphx": "1.0.0+rocm10.2.0",
                                      "migraphx-libs": "2.19.0+rocm10.2.0"})):
        digests = {}
        for locked in sets:
            assert (locked.system, locked.platform, locked.glibc, locked.rocm_runtime) == ("linux", "x86_64", "2.28",
                                                                                        runtime)
            assert all(index.startswith(("https://download.pytorch.org/whl/rocm", "https://stable.repo.amd.com/rocm/"))
                       for index in locked.extra_indexes)
            assert locked.targets() == tuple(sorted(TARGETS)), f"{engine} {locked.python}"
            pins = {name: version for name, version, _ in pins_of(locked.requirements)}
            assert {**pins, **own} == pins, f"{engine} {locked.python}: {own}"
            assert pins["rocm-sdk-core"] == pins["rocm-sdk-libraries"] == runtime
            assert not [name for name in pins if name.startswith(("nvidia-", "cuda-")) or name == "triton"]
            for device in locked.devices:
                [(name, version, digest)] = pins_of(device.requirements)
                assert (name, version) == (f"rocm-sdk-device-{device.target}", runtime)
                assert digests.setdefault(device.target, (digest, device.size_bytes)) == (digest, device.size_bytes), \
                    "one file for every Python"
            assert locked.size_bytes > max(device.size_bytes for device in locked.devices)
