"""Rented hosts start from the engine's newest release, kept current (D177).

Found by the owner renting gemma4:31b: the pool's shipped Ollama image was 0.34.2, older than
the model, and an image named by hand started nothing on Vast. Now a pool that names no image
rents from the newest stable release of the engine's official image, found in the registry; a new
release is on trial until a host from it serves, and dropped after two hosts from it never answer.
Every test here runs without the network: the registry is a fake.
"""

from __future__ import annotations

import asyncio
import json
import textwrap

from gpm_server import engine_images
from gpm_server.config import PoolConfig
from gpm_server.db import Database
from gpm_server.engine_images import ImageTracker, Track, newest
from gpm_server.ledger import EventLog

OLLAMA, (VLLM, VLLM_ROCM) = engine_images.TRACKS["ollama"][0], engine_images.TRACKS["vllm"]


def tags(*names, arch="amd64"):
    return [{"name": n, "digest": f"sha256:{i:064x}", "images": [{"architecture": arch}]} for i, n in enumerate(names, 1)]


def releases(*versions):
    """Ollama's releases as its registry lists them: each with the same version's ROCm image beside it."""
    return tags(*(name for v in versions for name in (v, f"{v}-rocm")))


def registry(listing: dict):
    calls = []

    async def fetch(url: str) -> bytes:
        calls.append(url)
        repo = url.split("/repositories/")[1].split("/tags")[0]
        return json.dumps({"results": listing[repo]}).encode()

    return fetch, calls


def tracker(tmp_path, fetch):
    db = Database(tmp_path / "gpm.sqlite3")
    return ImageTracker(db, EventLog(db), fetch), db


def test_only_release_tags_are_taken_newest_by_number():
    listed = tags("latest", "rocm", "0.40.15-rc2", "0.40.15-rocm", "0.40.9", "0.40.15", "0.40.14", "nightly")
    assert newest(listed, OLLAMA)[0] == "0.40.15", "never a floating tag, a candidate or another accelerator's build"
    assert newest(listed, OLLAMA, {"0.40.15"})[0] == "0.40.14", "a dropped release is not taken again"
    vllm = tags("nightly", "v0.33.0", "v0.33.0-x86_64", "v0.33.0-efa", "v0.32.0", "v0.32.0-cu129", "cu134-nightly")
    assert newest(vllm, VLLM)[0] == "v0.33.0"
    assert all(newest(tags("v0.32.0-cu129"), t) is None for t in engine_images.tracked("vllm")), \
        "the CUDA 12.9 build is pinned, never followed (D-CU129-PINNED)"
    assert newest(tags("0.41.0", arch="arm64") + tags("0.40.15"), OLLAMA)[0] == "0.40.15", "x86-64 builds only"
    assert newest(tags("0.9.0", "0.10.0"), OLLAMA)[0] == "0.10.0", "by number, never as text"


def test_a_new_release_is_taken_on_trial_proven_by_a_host_that_serves(tmp_path):
    fetch, calls = registry({"ollama/ollama": releases("0.40.14", "0.40.15")})
    images, db = tracker(tmp_path, fetch)
    try:
        assert images.due(["ollama"])
        asyncio.run(images.refresh(["ollama"]))
        assert images.images("ollama", []) == [("ollama/ollama:0.40.15", None, "Ollama's own image — new, on trial")]
        assert not images.due(["ollama"]) and len(calls) == 1, "asked again only after REFRESH_S"
        images.outcome("ollama/ollama:0.40.15", served=True)
        assert images.view("ollama")[0]["on_trial"] is False
        # Kept across a restart: the database holds it.
        again = ImageTracker(db, EventLog(db), fetch)
        assert again.images("ollama", [])[0][0] == "ollama/ollama:0.40.15" and not again.due(["ollama"])
    finally:
        db.close()


def test_a_release_whose_hosts_never_answer_is_dropped_for_the_one_before(tmp_path):
    listing = {"ollama/ollama": releases("0.40.14")}
    fetch, _ = registry(listing)
    images, db = tracker(tmp_path, fetch)
    try:
        asyncio.run(images.refresh(["ollama"]))
        images.outcome("ollama/ollama:0.40.14", served=True)
        listing["ollama/ollama"] = releases("0.40.14", "0.40.15")
        images.state["ollama"]["checked_at"] = 0
        asyncio.run(images.refresh(["ollama"]))
        assert images.images("ollama", [])[0][0] == "ollama/ollama:0.40.15"
        images.outcome("ollama/ollama:0.40.15", served=False)
        assert images.images("ollama", [])[0][0] == "ollama/ollama:0.40.15", "one bad machine does not drop a release"
        images.outcome("ollama/ollama:0.40.15", served=False)
        assert images.images("ollama", [])[0][0] == "ollama/ollama:0.40.14"
        kinds = [e["kind"] for e in EventLog(db).recent(10)]
        assert "engine_image_dropped" in kinds
        images.state["ollama"]["checked_at"] = 0
        asyncio.run(images.refresh(["ollama"]))
        assert images.images("ollama", [])[0][0] == "ollama/ollama:0.40.14", "never taken again on its own"
        images.outcome("ollama/ollama:0.40.13", served=False)  # not the one on trial: changes nothing
        assert images.view("ollama")[0]["dropped"] == ["0.40.15"]
    finally:
        db.close()


ROCM = {"ollama": ("-rocm",)}


def asked_again(images, also=None):
    """The registry asked again, as six hours on."""
    for state in images.state.values():
        state["checked_at"] = 0
    asyncio.run(images.refresh(["ollama"], also))


def test_each_platform_follows_the_newest_release_whose_own_image_is_listed(tmp_path):
    """Ollama's machines on AMD's cards start from Ollama's image built for ROCm (`-rocm`, D309),
    followed as a line of its own (D316): AMD's takes a release only where its `-rocm` image is
    listed for x86-64; NVIDIA's takes the newest release, never held back by AMD's image. A pool
    that never searches for AMD's cards follows Ollama's releases as before."""
    assert newest(tags("0.41.0", "0.40.15", "0.40.15-rocm"), OLLAMA, suffix="-rocm") == ("0.40.15", f"sha256:{3:064x}"), \
        "the release, without the suffix, and its ROCm image's digest"
    assert newest(tags("0.41.0") + tags("0.41.0-rocm", arch="arm64") + releases("0.40.15"), OLLAMA,
                  suffix="-rocm")[0] == "0.40.15", "its ROCm image built for x86-64"
    assert newest(releases("0.41.0", "0.40.15"), OLLAMA, {"0.41.0"}, "-rocm")[0] == "0.40.15", "never one dropped"
    assert newest(tags("0.41.0", "rocm", "0.41.0-rc1-rocm"), OLLAMA, suffix="-rocm") is None, "only a release's"
    assert newest(tags("0.41.0", "0.40.15"), OLLAMA)[0] == "0.41.0", "nothing more asked where none is said"

    listing = {"ollama/ollama": tags("0.41.0") + tags("0.41.0-rocm", arch="arm64") + releases("0.40.15")}
    fetch, calls = registry(listing)
    images, db = tracker(tmp_path, fetch)
    try:
        asyncio.run(images.refresh(["ollama"], ROCM))
        assert images.images("ollama", [])[0][0] == "ollama/ollama:0.41.0", "NVIDIA's line never waits on AMD's"
        assert images.platform_image("ollama", "-rocm") == ("ollama/ollama:0.40.15-rocm", "Ollama's own image — new, on trial"), \
            "a version whose ROCm image is not listed for x86-64 is not taken for AMD's machines"
        listing["ollama/ollama"] = releases("0.41.0", "0.40.15")
        asked_again(images, ROCM)
        assert images.platform_image("ollama", "-rocm")[0] == "ollama/ollama:0.41.0-rocm", "once it is listed"
        # An answer that names no ROCm image says nothing of AMD's line: kept.
        listing["ollama/ollama"] = tags("0.41.0")
        asked_again(images, ROCM)
        assert images.platform_image("ollama", "-rocm")[0] == "ollama/ollama:0.41.0-rocm"
        listing["ollama/ollama"] = {"oops": 1}
        asked_again(images, ROCM)
        assert images.images("ollama", [])[0][0] == "ollama/ollama:0.41.0"
        listing["ollama/ollama"] = tags("0.41.0") + releases("0.40.15")
    finally:
        db.close()

    (tmp_path / "nvidia").mkdir()
    nvidia_only, db = tracker(tmp_path / "nvidia", fetch)
    try:
        asyncio.run(nvidia_only.refresh(["ollama"]))
        assert nvidia_only.images("ollama", [])[0][0] == "ollama/ollama:0.41.0", "no search for AMD's: as before"
        assert nvidia_only.platform_image("ollama", "-rocm") is None, "its ROCm image never looked for"
        assert nvidia_only.state["ollama"]["platforms"] == {}

        # A search for AMD's cards put in the file: the registry is asked at once, not in six hours.
        assert not nvidia_only.due(["ollama"]) and nvidia_only.due(["ollama"], ROCM)
        asyncio.run(nvidia_only.refresh(["ollama"], ROCM))
        assert nvidia_only.images("ollama", [])[0][0] == "ollama/ollama:0.41.0", "NVIDIA's line as it was"
        assert nvidia_only.platform_image("ollama", "-rocm")[0] == "ollama/ollama:0.40.15-rocm", \
            "AMD's the newest release whose ROCm image is listed"
        assert not nvidia_only.due(["ollama"], ROCM), "asked once, not every pass"
        assert len(calls) == 6
    finally:
        db.close()


def events_of(db, kind):
    return [e for e in EventLog(db).recent(50) if e["kind"] == kind]


def test_a_release_failing_on_amds_machines_is_dropped_for_amds_alone(tmp_path):
    """A release is judged per maker (D316): two AMD hosts from a new `-rocm` that never answer
    drop it for AMD's machines, which go back to the last good version's `-rocm` image; NVIDIA's
    machines keep the same release, still on trial for them — and the operator is told the two now
    differ."""
    listing = {"ollama/ollama": releases("0.40.14")}
    fetch, _ = registry(listing)
    images, db = tracker(tmp_path, fetch)
    try:
        asyncio.run(images.refresh(["ollama"], ROCM))
        images.outcome("ollama/ollama:0.40.14", served=True)
        images.outcome("ollama/ollama:0.40.14-rocm", served=True)
        listing["ollama/ollama"] = releases("0.40.14", "0.40.15")
        asked_again(images, ROCM)
        assert images.platform_image("ollama", "-rocm") == ("ollama/ollama:0.40.15-rocm", "Ollama's own image — new, on trial")

        images.outcome("ollama/ollama:0.40.15-rocm", served=False)
        assert images.platform_image("ollama", "-rocm")[0] == "ollama/ollama:0.40.15-rocm", "one bad machine drops nothing"
        images.outcome("ollama/ollama:0.40.15-rocm", served=False)
        assert images.platform_image("ollama", "-rocm") == ("ollama/ollama:0.40.14-rocm", "Ollama's own image"), \
            "AMD's machines back to the last good release's ROCm image, proven there"
        assert images.images("ollama", []) == [("ollama/ollama:0.40.15", None, "Ollama's own image — new, on trial")], \
            "NVIDIA's release on trial, untouched"
        assert images.state["ollama"]["failures"] == 0 and images.state["ollama"]["dropped"] == []

        (dropped,) = events_of(db, "engine_image_dropped")
        assert dropped["summary"] == (
            "ollama/ollama:0.40.15-rocm: 2 rocm hosts started from it never answered, so rented rocm hosts go back to "
            "ollama/ollama:0.40.14-rocm; it is not taken again for them on its own; cuda hosts start from "
            "ollama/ollama:0.40.15")
        assert dropped["numbers"]["platform"] == "rocm" and dropped["numbers"]["back_to"] == "0.40.14-rocm"

        (line,) = images.view("ollama", ("-rocm",), "ollama/ollama:0.40.13")
        assert (line["platform"], line["image"], line["on_trial"], line["dropped"]) == (
            "cuda", "ollama/ollama:0.40.15", True, [])
        assert line["platforms"] == [{
            "platform": "rocm", "suffix": "-rocm", "repo": "ollama/ollama", "image": "ollama/ollama:0.40.14-rocm",
            "digest": "", "previous": None, "on_trial": False, "dropped": ["0.40.15-rocm"],
            "changed_at": line["platforms"][0]["changed_at"], "same_release": False,
            "shipped": "ollama/ollama:0.40.13-rocm"}], "the Engine tab says they differ"
        assert line["platform_images"] == ["ollama/ollama:0.40.14-rocm"]

        asked_again(images, ROCM)
        assert images.platform_image("ollama", "-rocm")[0] == "ollama/ollama:0.40.14-rocm", "never taken again on its own"
        images.outcome("ollama/ollama:0.40.15", served=True)
        assert images.view("ollama")[0]["on_trial"] is False, "and NVIDIA's machines still prove it for themselves"
        assert images.platform_image("ollama", "-rocm")[0] == "ollama/ollama:0.40.14-rocm"
    finally:
        db.close()


def test_a_release_serving_on_one_makers_machines_is_proven_for_that_maker_alone(tmp_path):
    """An AMD host that serves proves the release for AMD's machines only; NVIDIA's hosts failing
    on it then drop it for NVIDIA's machines and leave AMD's held release alone (D316)."""
    fetch, _ = registry({"ollama/ollama": releases("0.40.15")})
    images, db = tracker(tmp_path, fetch)
    try:
        asyncio.run(images.refresh(["ollama"], ROCM))
        (new_cuda, new_rocm) = sorted(events_of(db, "engine_image_new"), key=lambda e: e["numbers"]["platform"])
        assert new_rocm["summary"] == ("rented rocm hosts of ollama now start from ollama/ollama:0.40.15-rocm; on trial "
                                       "until a rocm host started from it serves")
        assert (new_cuda["numbers"]["platform"], new_rocm["numbers"]["image"]) == ("cuda", "ollama/ollama:0.40.15-rocm")

        images.outcome("ollama/ollama:0.40.15-rocm", served=True)
        (proven,) = events_of(db, "engine_image_proven")
        assert proven["summary"] == ("ollama/ollama:0.40.15-rocm served on a rented rocm host; no longer on trial for "
                                     "rocm hosts") and proven["numbers"]["platform"] == "rocm"
        (line,) = images.view("ollama", ("-rocm",))
        assert line["on_trial"] is True and line["platforms"][0]["on_trial"] is False, "proven for AMD's alone"

        images.outcome("ollama/ollama:0.40.15", served=False)
        images.outcome("ollama/ollama:0.40.15", served=False)
        assert images.images("ollama", []) == [], "NVIDIA's machines back to the shipped image"
        assert images.view("ollama")[0]["dropped"] == ["0.40.15"]
        assert images.platform_image("ollama", "-rocm") == ("ollama/ollama:0.40.15-rocm", "Ollama's own image"), \
            "AMD's held release alone"
        (dropped,) = events_of(db, "engine_image_dropped")
        assert dropped["numbers"]["platform"] == "cuda" and dropped["summary"].endswith(
            "; rocm hosts start from ollama/ollama:0.40.15-rocm")
        (line,) = images.view("ollama", ("-rocm",), "ollama/ollama:0.40.13")
        assert line["platforms"][0]["same_release"] is False, "NVIDIA's on the shipped 0.40.13, AMD's on 0.40.15"
    finally:
        db.close()


def test_a_platform_that_never_proved_a_release_goes_back_to_the_shipped_versions_image(tmp_path):
    """What AMD's machines go back to is the last release that served on them — and where none did,
    the engine's shipped version's `-rocm` image (`platform_image` None; the fleet adds the suffix).
    A release gone back to that never served on them stays on trial, so it can be dropped in turn."""
    listing = {"ollama/ollama": releases("0.40.14")}
    fetch, _ = registry(listing)
    images, db = tracker(tmp_path, fetch)
    try:
        asyncio.run(images.refresh(["ollama"], ROCM))
        listing["ollama/ollama"] = releases("0.40.14", "0.40.15")
        asked_again(images, ROCM)
        for _ in range(2):
            images.outcome("ollama/ollama:0.40.15-rocm", served=False)
        assert images.platform_image("ollama", "-rocm") == ("ollama/ollama:0.40.14-rocm",
                                                            "Ollama's own image — new, on trial"), "never served there"
        assert not images.due(["ollama"], ROCM)
        for _ in range(2):
            images.outcome("ollama/ollama:0.40.14-rocm", served=False)
        assert images.platform_image("ollama", "-rocm") is None, "the shipped version's"
        assert images.view("ollama", ("-rocm",))[0]["platforms"][0]["dropped"] == ["0.40.14-rocm", "0.40.15-rocm"]
        assert events_of(db, "engine_image_dropped")[0]["summary"].startswith(
            "ollama/ollama:0.40.14-rocm: 2 rocm hosts started from it never answered, so rented rocm hosts go back to "
            "the engine's shipped version's image; it is not taken again for them on its own")
        assert images.images("ollama", [])[0] == ("ollama/ollama:0.40.15", None, "Ollama's own image — new, on trial")
        # The shipped version may be the very one dropped: the registry is asked again at once for
        # the newest release not dropped for AMD's machines.
        assert images.due(["ollama"], ROCM)
        listing["ollama/ollama"] = releases("0.40.13", "0.40.14", "0.40.15")
        asyncio.run(images.refresh(["ollama"], ROCM))
        assert images.platform_image("ollama", "-rocm") == ("ollama/ollama:0.40.13-rocm",
                                                            "Ollama's own image — new, on trial")
    finally:
        db.close()


def test_last_good_is_the_last_release_that_served_on_the_platforms_machines(tmp_path):
    """A release replaced while still on trial is not "good": two new releases taken in a row, the
    second dropped, send AMD's machines back past the first to the last one that served on them —
    and the one never judged is tried again, on trial, at the next ask (D316)."""
    listing = {"ollama/ollama": releases("0.40.14")}
    fetch, _ = registry(listing)
    images, db = tracker(tmp_path, fetch)
    try:
        asyncio.run(images.refresh(["ollama"], ROCM))
        images.outcome("ollama/ollama:0.40.14-rocm", served=True)
        listing["ollama/ollama"] = releases("0.40.14", "0.40.15")
        asked_again(images, ROCM)
        listing["ollama/ollama"] = releases("0.40.14", "0.40.15", "0.40.16")
        asked_again(images, ROCM)
        for _ in range(2):
            images.outcome("ollama/ollama:0.40.16-rocm", served=False)
        assert images.platform_image("ollama", "-rocm") == ("ollama/ollama:0.40.14-rocm", "Ollama's own image"), \
            "0.40.15 never served on AMD's machines"
        assert not images.due(["ollama"], ROCM), "a release to go back to: nothing asked at once"
        asked_again(images, ROCM)
        assert images.platform_image("ollama", "-rocm") == ("ollama/ollama:0.40.15-rocm",
                                                            "Ollama's own image — new, on trial")
        for _ in range(2):
            images.outcome("ollama/ollama:0.40.15-rocm", served=False)
        assert images.platform_image("ollama", "-rocm") == ("ollama/ollama:0.40.14-rocm", "Ollama's own image")
    finally:
        db.close()


def test_state_saved_with_one_line_for_both_makers_is_read_without_a_version_switch(tmp_path):
    """Before D316 a line held one release for every platform, and `with` said which platforms'
    images were seen listed for it. Read after the upgrade, each such platform keeps that release
    as its own line — on trial there, since it was never judged on those machines, and with what
    was dropped then — and nothing else changes: what was dropped, the release before, the asking
    schedule."""
    import time

    db = Database(tmp_path / "gpm.sqlite3")
    old = {
        "ollama": {"repo": "ollama/ollama", "tag": "0.40.21", "digest": "sha256:1", "previous": "0.40.20",
                   "proven": True, "failures": 0, "dropped": ["0.40.19"], "changed_at": 5.0,
                   "checked_at": time.time(), "with": ["-rocm"], "asked_with": ["-rocm"]},
        # Saved before D309: neither `with` nor `asked_with`.
        "vllm": {"repo": "vllm/vllm-openai", "tag": "v0.33.0", "digest": "", "previous": "v0.32.0", "proven": False,
                 "failures": 1, "dropped": [], "changed_at": 1.0, "checked_at": time.time()},
    }
    db.execute("INSERT INTO pool_meta (key, value) VALUES (?, ?)", (engine_images.META_KEY, json.dumps(old)))
    fetch, calls = registry({"ollama/ollama": releases("0.40.21")})
    try:
        images = ImageTracker(db, EventLog(db), fetch)
        assert images.images("ollama", []) == [("ollama/ollama:0.40.21", None, "Ollama's own image")]
        assert images.platform_image("ollama", "-rocm") == ("ollama/ollama:0.40.21-rocm",
                                                            "Ollama's own image — new, on trial"), \
            "AMD's machines start from the release they started from"
        assert not images.due(["ollama"], ROCM), "nothing asked at once"
        assert images.view("ollama")[0]["dropped"] == ["0.40.19"] and "with" not in images.state["ollama"]
        assert images.view("ollama", ("-rocm",))[0]["platforms"][0]["dropped"] == ["0.40.19-rocm"], \
            "a release dropped before is not taken for AMD's machines either"
        assert images.images("vllm", [])[0] == ("vllm/vllm-openai:v0.33.0", "580", "vLLM's own image, CUDA 13 — new, on trial")
        assert images.state["vllm"]["failures"] == 1 and images.state["vllm"]["platforms"] == {}

        # Judged by AMD's machines now: a broken ROCm image is dropped, NVIDIA's release kept.
        images.outcome("ollama/ollama:0.40.21-rocm", served=False)
        images.outcome("ollama/ollama:0.40.21-rocm", served=False)
        assert images.platform_image("ollama", "-rocm") is None and images.due(["ollama"], ROCM), \
            "the shipped version's, the registry asked at once for the newest release not dropped"
        assert images.images("ollama", [])[0][0] == "ollama/ollama:0.40.21"
        # The release before, gone back to, was taken to have served — as a line going back did.
        images.outcome("vllm/vllm-openai:v0.33.0", served=False)
        assert images.images("vllm", [])[0] == ("vllm/vllm-openai:v0.32.0", "580", "vLLM's own image, CUDA 13")
        # Saved in the new form and read back as it was.
        reread = ImageTracker(db, EventLog(db), fetch)
        assert reread.state == images.state and calls == []
    finally:
        db.close()

    db = Database(tmp_path / "unlisted.sqlite3")
    # AMD's machines started from the shipped version's where the release's ROCm image was not seen.
    old["ollama"].update({"with": []})
    db.execute("INSERT INTO pool_meta (key, value) VALUES (?, ?)", (engine_images.META_KEY, json.dumps(old)))
    try:
        images = ImageTracker(db, EventLog(db), fetch)
        assert images.platform_image("ollama", "-rocm") is None, "still the shipped version's"
        assert images.state["ollama"]["platforms"] == {}
    finally:
        db.close()


def test_a_registry_that_cannot_be_asked_keeps_what_is_in_use(tmp_path):
    async def away(url):
        raise ConnectionError("no network")

    images, db = tracker(tmp_path, away)
    try:
        asyncio.run(images.refresh(["ollama"]))
        shipped = [("ollama/ollama:0.40.15", None, "shipped")]
        assert images.images("ollama", shipped) == shipped and "could not be asked" in images.problem
        assert not images.due(["ollama"]), "asked again after RETRY_S, not every pass"
    finally:
        db.close()


def test_an_image_named_by_the_operator_pins_and_latest_tracks():
    base = textwrap.dedent("""
        pool: { model_set: [m], models_per_host: declared }
        auth: { admin_keys: ["gpmx_images_admin"], app_keys: ["gpma_images_app"] }
        engine: ollama
        catalog: { m: { variants: [{ tag: "m:1" }] } }
        hosts: [{ id: h, kind: local, transport: { type: http, base_url: "http://127.0.0.1:1" }, models: [m] }]
        rented:
          providers: { market: { type: fake } }
          engine: ollama
    """)
    import yaml

    def rented(extra: str):
        return PoolConfig.model_validate(yaml.safe_load(base + extra)).rented

    assert rented("").tracks_latest and rented("  image: latest\n").tracks_latest
    assert not rented('  image: "ollama/ollama:0.40.13"\n').tracks_latest
    assert not rented('  images: [{ image: "ollama/ollama:0.40.13", min_driver: "550" }]\n').tracks_latest


def test_a_line_with_a_driver_floor_is_matched_to_the_machine():
    class Offer:
        driver_version = "550.120"

    from gpm_server.config import EngineImage
    from gpm_server.strategies import image_for

    lines = [EngineImage(image="vllm/vllm-openai:v0.33.0", min_driver="580"),
             EngineImage(image="vllm/vllm-openai:v0.32.0-cu129", min_driver="550")]
    assert image_for(Offer(), lines).image == "vllm/vllm-openai:v0.32.0-cu129"
    assert isinstance(VLLM, Track) and VLLM.min_driver == "580" and OLLAMA.min_driver is None


def test_ollama_is_started_by_the_pool_on_any_image():
    from gpm_server.engines import get_engine

    start = get_engine("ollama").default_start_command(port=11434, models_dir="/m", agent_archive="/a", proxy=False)
    # The one server, in the background, wherever the launcher of a server per card does not run
    # (D190): at boot, before the agent's archive is there, and on one card.
    single = start[start.index(" else ") + len(" else "):]
    assert "ollama serve" in single and single.rstrip().endswith("& fi") and "127.0.0.1:11434" in single
