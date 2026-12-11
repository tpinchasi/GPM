"""The release's tool that makes the sets for AMD's cards, `tools/rocm-lock` (D335,
D336): PyTorch's ROCm set held to the Mac set of its release, ONNX Runtime's processor set
with AMD's MIGraphX provider beside it — each with AMD's runtime, and AMD's per-card libraries apart,
one a target — every file pinned to its digest, and a wheel an index gives no digest for hashed only
where the maintainer asks, the sets the agent reads.

uv, PyPI and the indexes are stand-ins: nothing is fetched."""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import io
import json
import re
import zipfile

import pytest
from gpm_agent import onnx_install, pytorch_install
from test_agent_pytorch import ROOT


def load_tool():
    loader = importlib.machinery.SourceFileLoader("rocm_lock", str(ROOT / "tools" / "rocm-lock"))
    spec = importlib.util.spec_from_loader("rocm_lock", loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


TOOL = load_tool()
SETS = ROOT / "agent/src/gpm_agent/pytorch_sets"
MAC = TOOL.P.matched_versions(SETS, "2.15.0.3", "3.12", "macos-aarch64-mps")
OWN = ("torch", "torchvision", "torchaudio")
SIZES = {"rocm-sdk-core": 900_000_000, "rocm-sdk-libraries": 1_500_000_000,
         "rocm-sdk-device-gfx942": 1_600_000_000, "rocm-sdk-device-gfx1100": 228_000_000}


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def resolver(*, moved=None, extra=None, from_level="2.28"):
    """uv for PyTorch's ROCm set: the Mac set's pins, PyTorch's own with ROCm's local version, and
    PyTorch's ROCm compiler — refusing every glibc below `from_level`."""
    asked = []

    def compile(requirements, python, level, indexes, exclude_newer, overrides, constraints):
        asked.append({"requirements": requirements, "level": level, "indexes": indexes, "overrides": overrides,
                      "constraints": constraints})
        if tuple(map(int, level.split("."))) < tuple(map(int, from_level.split("."))):
            raise TOOL.LockFailed(f"no solution at glibc {level}")
        pins = {name: (f"{pinned}+rocm10.0" if name in OWN else pinned) for name, pinned in MAC.items()}
        pins.update({"triton-rocm": "3.9.0", **(moved or {}), **(extra or {})})
        return "".join(f"{name}=={pinned} \\\n    --hash=sha256:{digest(name + pinned)}\n"
                       for name, pinned in sorted(pins.items()))

    return compile, asked


def plugin_wheel(*requires):
    """AMD's provider as a wheel holding only its metadata."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("onnxruntime_ep_migraphx-1.0.0.dist-info/METADATA",
                         "Metadata-Version: 2.1\nName: onnxruntime-ep-migraphx\n"
                         + "".join(f"Requires-Dist: {line}\n" for line in requires))
    return out.getvalue()


PLUGIN = plugin_wheel("onnxruntime~=1.29.0", "migraphx-libs==2.19.0+rocm10.2.0", "rocm[libraries]==10.2.0")


def indexes(*, hash_unlisted=True, targets=TOOL.TARGETS, plugin=PLUGIN):
    """PyPI, with a digest and a size for each file; PyTorch's index, with a digest and no size;
    AMD's, with neither — downloaded to be hashed, and counted, where that is asked."""
    fetched = []

    def files(name, version):
        filename = f"{name.replace('-', '_')}-{version}-py3-none-any.whl"
        return [{"filename": filename, "url": f"https://files.example/{filename}", "sha256": digest(name + version),
                 "size": 10**8, "packagetype": "bdist_wheel"}]

    def listed(where, name, version):
        if name.startswith("rocm-sdk-device-") and name.rsplit("-", 1)[1] not in targets:
            return []
        amds = name.startswith(("rocm-sdk-", "onnxruntime-ep-", "migraphx-"))
        tag = "py3-none-linux_x86_64" if amds else "cp312-cp312-manylinux_2_28_x86_64"
        filename = f"{name.replace('-', '_')}-{version}-{tag}.whl"
        return [{"filename": filename, "url": f"https://index.example/{name}/{filename}",
                 "sha256": None if amds else digest(name + version), "size": None, "packagetype": "bdist_wheel"}]

    def fetch(url):
        fetched.append(url)
        name = url.split("/")[-2]
        return digest(url), SIZES.get(name, 50_000_000), plugin if name == "onnxruntime-ep-migraphx" else b""

    def make(engine, python, level, *, hash_unlisted=hash_unlisted, hashed=None):
        return TOOL.Wheels(engine, python, level, hash_unlisted=hash_unlisted, files=files, listed=listed,
                           fetch=fetch, size=lambda url: 2 * 10**8, hashed=hashed)

    return make, fetched


# --- PyTorch's ROCm set ---


def test_pytorchs_rocm_set_is_held_to_the_mac_set_and_holds_amds_libraries_one_target_apart():
    compile, asked = resolver(from_level="2.31")
    make, fetched = indexes()
    locked = TOOL.lock_pytorch("2.15.0", "3.12", "2.15.0.3", sets_dir=SETS, compile=compile,
                               wheels=lambda level: make("pytorch", "3.12", level))
    assert [a["level"] for a in asked] == ["2.28", "2.31"], "the oldest glibc it resolves at"
    first = asked[-1]
    assert {"torch==2.15.0+rocm10.0", "torchvision==0.29.2+rocm10.0", "torchaudio==2.11.1+rocm10.0"} <= \
        set(first["requirements"])
    assert first["indexes"] == ("https://download.pytorch.org/whl/rocm10.0",)
    assert "rocm ; sys_platform == 'never'" in first["overrides"], "the source-only meta-package is left out"
    assert "diffusers==0.43.0" in first["constraints"] and not any(c.startswith("torch==") for c in first["constraints"])

    assert (locked["accelerator"], locked["glibc"], locked["rocm_runtime"]) == ("rocm", "2.31", "10.0.0")
    assert locked["extra_indexes"] == ["https://download.pytorch.org/whl/rocm10.0"]
    assert locked["versions"]["torch"] == "2.15.0", "the public versions, as the Mac set says them"
    assert "driver_floor" not in locked and "cuda_runtime" not in locked
    assert "torch==2.15.0+rocm10.0 \\" in locked["requirements"]
    assert "rocm-sdk-core==10.0.0 \\" in locked["requirements"] and "rocm-sdk-libraries==10.0.0" in locked["requirements"]
    assert "rocm-sdk-device" not in locked["requirements"], "a target's libraries are apart"
    assert set(locked["devices"]) == set(TOOL.TARGETS), "every target, each with its own wheel"
    assert locked["devices"]["gfx942"]["size_bytes"] == SIZES["rocm-sdk-device-gfx942"]
    assert "rocm-sdk-device-gfx942==10.0.0 \\" in locked["devices"]["gfx942"]["requirements"]
    # Every file of the set: PyPI's at their size, PyTorch's own at what its server says, AMD's as read.
    pypi = len([n for n in MAC if n not in OWN]) * 10**8
    torchs = (len(OWN) + 1) * 2 * 10**8
    common = SIZES["rocm-sdk-core"] + SIZES["rocm-sdk-libraries"]
    assert locked["size_bytes"] == pypi + torchs + common + SIZES["rocm-sdk-device-gfx942"], "with the largest target's"
    assert locked["wheels"] == len(MAC) + 1 + 2
    assert all("index.example/rocm-sdk-" in url for url in fetched), "only AMD's files, which have no digest"
    assert TOOL.file_name("pytorch", locked) == "pytorch-2.15.0.3-py3.12-linux-x86_64-rocm.json"

    made = pytorch_install.PytorchSet.from_json(json.loads(json.dumps(locked)))
    assert made.targets() == tuple(sorted(TOOL.TARGETS)) and made.extra_indexes == (TOOL.ENGINES["pytorch"]["indexes"][0],)
    assert not made.missing(), "the agent reads what the tool writes"


@pytest.mark.parametrize(("change", "says"), [
    ({"extra": {"nvidia-nccl-cu13": "2.28.9"}}, "holds nvidia-nccl-cu13, which it may not"),
    ({"extra": {"bitsandbytes": "0.49.0"}}, "holds bitsandbytes, which it may not"),
    ({"moved": {"diffusers": "0.44.0"}}, "moves diffusers 0.44.0 (not 0.43.0) from the Mac set of 2.15.0.3"),
    ({"moved": {"torch": "2.15.0"}}, "does not pin torch==2.15.0+rocm10.0"),
])
def test_a_resolution_that_is_not_the_mac_sets_on_amds_cards_is_refused(change, says):
    compile, _ = resolver(**change)
    make, _ = indexes()
    with pytest.raises(TOOL.LockFailed, match=re.escape(says)):
        TOOL.lock_pytorch("2.15.0", "3.12", "2.15.0.3", sets_dir=SETS, compile=compile,
                          wheels=lambda level: make("pytorch", "3.12", level))


def test_without_leave_to_download_the_tool_says_which_of_amds_wheels_it_would_and_writes_nothing(tmp_path):
    compile, _ = resolver()
    make, fetched = indexes(hash_unlisted=False)
    with pytest.raises(TOOL.LockFailed, match=rf"{2 + len(TOOL.TARGETS)} wheels are published with no digest .*rocm_sdk_core-10\.0\.0-py3-none-"
                                              r"linux_x86_64\.whl.*: run again with --hash-unlisted"):
        TOOL.lock_pytorch("2.15.0", "3.12", "2.15.0.3", sets_dir=SETS, compile=compile,
                          wheels=lambda level: make("pytorch", "3.12", level))
    assert fetched == [], "nothing downloaded"

    # And the command: a set directory with the Mac set it is held to, left as it was.
    (tmp_path / "pytorch_sets").mkdir()
    mac = SETS / "pytorch-2.15.0.3-py3.12-macos-aarch64-mps.json"
    (tmp_path / "pytorch_sets" / mac.name).write_bytes(mac.read_bytes())
    code = TOOL.main(["pytorch", "2.15.0", "--release", "2.15.0.3", "--python", "3.12", "--out",
                      str(tmp_path / "pytorch_sets")], compile=compile,
                     wheels=lambda engine, python, level, **options: make(engine, python, level, **options),
                     clock=lambda: "2026-12-11T00:00:00Z")
    assert code == 1 and sorted(p.name for p in (tmp_path / "pytorch_sets").iterdir()) == [mac.name]


def test_resolving_alone_fetches_no_file_and_writes_nothing(tmp_path, capsys):
    compile, _ = resolver()
    make, fetched = indexes()
    code = TOOL.main(["pytorch", "2.15.0", "--release", "2.15.0.3", "--python", "3.12", "--resolve-only"],
                     compile=compile, wheels=lambda *a, **k: pytest.fail("no wheel is looked up"),
                     clock=lambda: "2026-12-11T00:00:00Z")
    assert code == 0 and fetched == []
    said = capsys.readouterr().out
    assert said.startswith("Python 3.12, glibc 2.28: ") and "torch 2.15.0+rocm10.0" in said and "triton-rocm 3.9.0" in said


@pytest.mark.parametrize(("argv", "says"), [
    (["onnx", "1.29.0", "--resolve-only"], "--release and --resolve-only are PyTorch's"),
    (["onnx", "1.29.0", "--release", "1.29.0.1"], "--release and --resolve-only are PyTorch's"),
    (["pytorch", "2.15.0", "--python", "3.10"], "no set is made for Python 3.10"),
    (["pytorch", "2.15;rm"], "is not a version of digits and dots"),
])
def test_what_the_tool_cannot_make_is_refused_before_anything_is_asked(argv, says, capsys):
    with pytest.raises(SystemExit):
        TOOL.main(argv, compile=lambda *a: pytest.fail("nothing resolved"))
    assert says in capsys.readouterr().err


# --- ONNX Runtime's ROCm set ---


def cpu_set(version, python, target, *, exclude_newer=None):
    assert (version, target) == ("1.29.0", "linux-x86_64-cpu")
    lines = "".join(f"{name}=={pinned} \\\n    --hash=sha256:{digest(name)}\n"
                    for name, pinned in (("numpy", "2.4.1"), ("onnxruntime", "1.29.0"), ("pillow", "13.0.0")))
    return {"onnxruntime": version, "python": python, "glibc": "2.28", "size_bytes": 50_000_000, "requirements": lines}


def test_onnx_runtimes_rocm_set_is_the_processors_with_amds_provider_its_libraries_and_runtime():
    make, fetched = indexes()
    locked = TOOL.lock_onnx("1.29.0", "3.12", wheels=lambda level: make("onnx", "3.12", level), cpu_lock=cpu_set)
    assert (locked["accelerator"], locked["glibc"], locked["rocm_runtime"]) == ("rocm", "2.28", "10.2.0")
    assert locked["requirements"].startswith("numpy==2.4.1"), "the processor's set, as it is"
    for pin in ("onnxruntime==1.29.0", "onnxruntime-ep-migraphx==1.0.0+rocm10.2.0", "migraphx-libs==2.19.0+rocm10.2.0",
                "rocm-sdk-core==10.2.0", "rocm-sdk-libraries==10.2.0"):
        assert f"{pin} \\" in locked["requirements"], pin
    assert locked["wheels"] == 3 + 2 + 2 and set(locked["devices"]) == set(TOOL.TARGETS)
    assert locked["size_bytes"] == (50_000_000 + 2 * 50_000_000 + SIZES["rocm-sdk-core"] + SIZES["rocm-sdk-libraries"]
                                    + SIZES["rocm-sdk-device-gfx942"])
    assert len(fetched) == 2 + 2 + len(TOOL.TARGETS), "AMD's files alone, each read once"
    assert TOOL.file_name("onnx", locked) == "onnxruntime-1.29.0-py3.12-linux-x86_64-rocm.json"

    made = onnx_install.OnnxSet.from_json(json.loads(json.dumps(locked)))
    assert made.targets() == tuple(sorted(TOOL.TARGETS)) and len(made.extra_indexes) == 3


def test_a_provider_that_asks_for_what_the_set_does_not_hold_is_refused():
    make, _ = indexes(plugin=plugin_wheel("onnxruntime~=1.29.0", "migraphx-libs", "hipblaslt>=1.0"))
    with pytest.raises(TOOL.LockFailed, match="AMD's provider requires hipblaslt, which the set does not hold"):
        TOOL.lock_onnx("1.29.0", "3.12", wheels=lambda level: make("onnx", "3.12", level), cpu_lock=cpu_set)


def served(pages, *, moved=None, failing=None, said=None, cut=None):
    """`urlopen` over `pages`: an address not there is a 404; `moved` sends an address elsewhere;
    `failing` answers with that error; `said` is the length the server says, where not the page's;
    `cut` is raised where the body is read."""

    class Page:
        def __init__(self, request, timeout):
            self.url = (moved or {}).get(request.full_url, request.full_url)
            if failing is not None:
                raise failing
            if request.full_url not in pages:
                raise TOOL.urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)
            self.body = pages[request.full_url].encode()
            self.headers = {"Content-Length": str(len(self.body) if said is None else said)}

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def geturl(self):
            return self.url

        def read(self, *_):
            if cut is not None:
                raise cut
            body, self.body = self.body, b""
            return body

    return Page


def test_an_index_page_is_read_for_one_release_its_digests_where_it_gives_them(monkeypatch):
    pages = {
        "https://index.example/simple/torch/": (
            '<a href="torch-2.15.0%2Brocm10.0-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=' + "a" * 64 + '">t</a>'
            '<a href="torch-2.14.0%2Brocm10.0-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=' + "b" * 64 + '">old</a>'
            '<a href="torch-2.15.0%2Brocm10.0.tar.gz">source</a>'),
        "https://amd.example/simple/torch/": (
            '<a href="https://files.amd.example/torch-2.15.0%2Brocm10.0-cp313-cp313-manylinux_2_28_x86_64.whl">t</a>'),
    }

    monkeypatch.setattr(TOOL.urllib.request, "urlopen", served(pages))
    found = TOOL.index_files(("https://index.example/simple", "https://amd.example/simple", "https://none.example"),
                             "torch", "2.15.0+rocm10.0")
    assert [(f["filename"], f["sha256"]) for f in found] == [
        ("torch-2.15.0+rocm10.0-cp312-cp312-manylinux_2_28_x86_64.whl", "a" * 64),
        ("torch-2.15.0+rocm10.0-cp313-cp313-manylinux_2_28_x86_64.whl", None)]
    assert found[1]["url"].startswith("https://files.amd.example/"), "a link to another server is followed as given"


TORCH_PAGE = "https://index.example/simple/torch/"


@pytest.mark.parametrize(("page", "options", "says"), [
    ('<a href="http://files.example/torch-2.15.0-cp312-cp312-manylinux_2_28_x86_64.whl">t</a>', {},
     "torch-2.15.0-cp312-cp312-manylinux_2_28_x86_64.whl, as https://index.example/simple/torch/ links it, is not "
     "an https address"),
    ("", {"moved": {TORCH_PAGE: "http://index.example/simple/torch/"}}, "redirected, is not an https address"),
    ("", {"failing": OSError("connection reset")}, "could not be read: connection reset"),
    ("", {"failing": TOOL.urllib.error.HTTPError(TORCH_PAGE, 503, "Unavailable", {}, None)},
     "could not be read: HTTP 503"),
])
def test_an_index_read_off_https_or_not_read_at_all_makes_no_set(monkeypatch, page, options, says):
    monkeypatch.setattr(TOOL.urllib.request, "urlopen", served({TORCH_PAGE: page}, **options))
    with pytest.raises(TOOL.LockFailed, match=re.escape(says)):
        TOOL.index_files(("https://index.example/simple",), "torch", "2.15.0")
    with pytest.raises(TOOL.LockFailed, match="an index is not an https address"):
        TOOL.index_files(("http://index.example/simple",), "torch", "2.15.0")


def test_a_wheel_read_to_be_hashed_is_refused_where_it_is_redirected_off_https(monkeypatch):
    wheel = "https://files.example/rocm_sdk_core-10.0.0-py3-none-linux_x86_64.whl"
    monkeypatch.setattr(TOOL.urllib.request, "urlopen",
                        served({wheel: "bytes"}, moved={wheel: "http://mirror.example/rocm_sdk_core.whl"}))
    with pytest.raises(TOOL.LockFailed, match="redirected, is not an https address"):
        TOOL.download_digest(wheel)
    monkeypatch.setattr(TOOL.urllib.request, "urlopen", served({wheel: "bytes"}))
    assert TOOL.download_digest(wheel)[:2] == (hashlib.sha256(b"bytes").hexdigest(), 5)
    for asked in (TOOL.download_digest, TOOL.head_size):
        with pytest.raises(TOOL.LockFailed, match="a wheel is not an https address"):
            asked("http://files.example/x.whl")


def test_a_set_missing_a_targets_libraries_is_not_written():
    compile, _ = resolver()
    make, _ = indexes(targets=tuple(t for t in TOOL.TARGETS if t != "gfx1201"))
    with pytest.raises(TOOL.LockFailed, match="no runtime wheel of AMD's is found for gfx1201: no set is written"):
        TOOL.lock_pytorch("2.15.0", "3.12", "2.15.0.3", sets_dir=SETS, compile=compile,
                          wheels=lambda level: make("pytorch", "3.12", level))


def test_amds_wheels_are_read_once_a_run_however_many_pythons_it_makes_sets_for(tmp_path, capsys):
    """AMD's runtime wheels are one file for every Python (`py3-none`): several GB read once, not
    once a Python."""
    make, fetched = indexes()
    code = TOOL.main(["onnx", "1.29.0", "--python", "3.12", "3.13", "--hash-unlisted", "--out", str(tmp_path)],
                     wheels=lambda engine, python, level, **options: make(engine, python, level, **options),
                     cpu_lock=cpu_set, clock=lambda: "2026-12-11T00:00:00Z")
    assert code == 0, capsys.readouterr().err
    assert len(fetched) == len(set(fetched)) == 2 + 2 + len(TOOL.TARGETS), "each file once, for both Pythons"
    made = sorted(p.name for p in tmp_path.iterdir())
    assert made == ["onnxruntime-1.29.0-py3.12-linux-x86_64-rocm.json", "onnxruntime-1.29.0-py3.13-linux-x86_64-rocm.json"]
    first, second = (json.loads((tmp_path / name).read_text()) for name in made)
    assert first["devices"] == second["devices"], "the same digests, read once"


WHEEL = "https://files.example/rocm_sdk_core-10.0.0-py3-none-linux_x86_64.whl"


@pytest.mark.parametrize(("options", "says"), [
    ({"said": 9}, "was read to 5 bytes of the 9 its server said: not hashed"),
    ({"cut": TOOL.http.client.IncompleteRead(b"byt", 2)}, "could not be read whole: IncompleteRead"),
    ({"cut": ConnectionResetError("connection reset")}, "could not be read whole: connection reset"),
    ({"failing": TimeoutError("timed out")}, "could not be read whole: timed out"),
])
def test_a_wheel_not_read_whole_is_never_hashed(monkeypatch, options, says):
    monkeypatch.setattr(TOOL.urllib.request, "urlopen", served({WHEEL: "bytes"}, **options))
    with pytest.raises(TOOL.LockFailed, match=re.escape(says)):
        TOOL.download_digest(WHEEL)


def test_a_wheels_metadata_is_read_in_memory_and_only_up_to_its_limit(monkeypatch):
    assert TOOL.requires_of(PLUGIN) == ["onnxruntime", "migraphx-libs", "rocm"]
    monkeypatch.setattr(TOOL, "MOST_METADATA", 100)
    with pytest.raises(TOOL.LockFailed, match="a wheel whose metadata is larger than 100 bytes"):
        TOOL.requires_of(PLUGIN)
    with pytest.raises(TOOL.LockFailed, match="a wheel that is not a zip archive"):
        TOOL.requires_of(b"not a zip")
    monkeypatch.setattr(TOOL, "MOST_METADATA", 10**6)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("p-1.0.dist-info/METADATA", "Requires-Dist: onnxruntime\n" * 20)
    broken = bytearray(out.getvalue())
    start = broken.index(b"p-1.0.dist-info/METADATA") + len("p-1.0.dist-info/METADATA")
    broken[start:start + 8] = b"\xff" * 8  # the member's compressed bytes, broken
    with pytest.raises(TOOL.LockFailed, match="a wheel that is not a zip archive"):
        TOOL.requires_of(bytes(broken))
