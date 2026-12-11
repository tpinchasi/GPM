"""vLLM's CUDA 12.9 build is pinned to its last release, never followed (D-CU129-PINNED).

vLLM published no `-cu129` image after `v0.32.0-cu129` (2026-10-18), and the release tracker reads
only the newest 100 tags of `vllm/vllm-openai`, so its `-cu129` line found none and every machine on
a 550–579 driver was refused for vLLM. The owner: "-cu129 will be used for older machine, but will
be pinned, we will not bring support of new features to it". Now that line is one fixed image, named
by its digest: a machine whose driver meets 550 but not the plain line's 580 starts from it; one at
580 or later from the plain line, as before; and the registry is never asked about `-cu129` again.

The fake provider and a fake registry: no network, no credential, nothing rented.
"""

from __future__ import annotations

import asyncio
import json
import re

import pytest
import test_rented_maker_match
from gpm_server import engine_images
from gpm_server.db import Database
from gpm_server.engine_images import ImageTracker, newest
from gpm_server.ledger import EventLog
from gpm_server.strategies import driver_below
from test_rented_cuda_placement import says_cuda
from test_rented_maker_match import BUILDS, MODEL, card, config

make_fleet = test_rented_maker_match.make_fleet

TAG = BUILDS["vllm"]["tag"]
PLAIN = engine_images.TRACKS["vllm"][0]
(PINNED,) = engine_images.PINNED["vllm"]
DIGEST = "sha256:bc0445dac61accbf1c3b17fbb524a71eee0b1b32f55ba45952095e3be8991c3f"
IMAGE = f"vllm/vllm-openai:v0.32.0-cu129@{DIGEST}"


def tags(*names):
    return [{"name": n, "digest": f"sha256:{i:064x}", "images": [{"architecture": "amd64"}]} for i, n in enumerate(names, 1)]


def test_the_cuda_12_9_build_is_one_image_named_by_its_digest():
    assert PINNED.image == IMAGE, "the last -cu129 release, by the digest Docker Hub gave for it"
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", PINNED.digest)
    assert PINNED.min_driver == "550" and PLAIN.min_driver == "580"
    # Matched after the followed lines: its floor is below each of theirs, so a machine that can
    # run the newest release is never given the pinned one.
    for line in engine_images.first_platform_tracks("vllm"):
        assert driver_below(PINNED.min_driver, line.min_driver) is True
    assert engine_images.pinned("ollama") == ()


def test_the_tracker_no_longer_searches_for_cu129(tmp_path):
    assert not any(t.key == "vllm-cu129" for t in engine_images.tracked("vllm"))
    assert all(newest(tags("v0.36.0-cu129", "v0.32.0-cu129"), t) is None for t in engine_images.tracked("vllm")), \
        "no followed line takes a -cu129 tag"
    calls = []

    async def fetch(url):
        calls.append(url)
        return json.dumps({"results": tags("v0.36.0-cu129", "v0.35.0", "v0.32.0-cu129")}).encode()

    db = Database(tmp_path / "gpm.sqlite3")
    try:
        images = ImageTracker(db, EventLog(db), fetch)
        asyncio.run(images.refresh(["vllm"]))
        assert len(calls) == 1 and "vllm/vllm-openai/tags" in calls[0], "one listing, of the plain repository"
        assert [i[:2] for i in images.images("vllm", [])] == [("vllm/vllm-openai:v0.35.0", "580"), (IMAGE, "550")], \
            "a -cu129 tag listed later is not taken: the pinned image stays"
        assert "vllm-cu129" not in images.state, "no state is kept for a line that is not followed"
        # A pinned image is never judged: no trial, no drop.
        images.outcome(IMAGE, served=False)
        images.outcome(IMAGE, served=False)
        assert images.images("vllm", [])[-1][0] == IMAGE
        assert not [e for e in EventLog(db).recent(20) if e["kind"] == "engine_image_dropped"]
        # A pool that followed `-cu129` before keeps its state under that line's key: let go on load.
        images.state["vllm-cu129"] = {"repo": "vllm/vllm-openai", "tag": "v0.32.0-cu129", "proven": True}
        images._save()
        again = ImageTracker(db, EventLog(db), fetch)
        assert "vllm-cu129" not in again.state and again.state["vllm"]["tag"] == "v0.35.0"
    finally:
        db.close()


def test_a_560_driver_offer_gets_the_pinned_image(make_fleet):
    fleet = make_fleet(config("vllm"), [])
    fleet.image_tracker.line(PLAIN).update(tag="v0.35.0", proven=True)
    image, why = fleet.image_for(card("older", driver_version="560.35"), [TAG])
    assert image == IMAGE
    assert why.startswith("driver 560.35 meets 550 — vLLM 0.32.0's own image, CUDA 12.9, for older drivers — pinned")


def test_a_590_driver_offer_gets_the_plain_line(make_fleet):
    fleet = make_fleet(config("vllm"), [])
    fleet.image_tracker.line(PLAIN).update(tag="v0.35.0", proven=True)
    assert fleet.image_for(card("newer", driver_version="590.44.01"), [TAG]) == (
        "vllm/vllm-openai:v0.35.0", "driver 590.44.01 meets 580 — vLLM's own image, CUDA 13")


def test_the_refusal_names_both_lines_and_their_floors(make_fleet):
    fleet = make_fleet(config("vllm"), [])
    fleet.image_tracker.line(PLAIN).update(tag="v0.35.0", proven=True)
    assert fleet.image_for(card("old", driver_version="535.104"), [TAG]) == (None, (
        "driver: this machine reports 535.104, and no release of the engine runs on it "
        f"(vllm/vllm-openai:v0.35.0 needs 580, {IMAGE} needs 550)"))
    # A machine that says only the CUDA it runs is held to the next whole major for 550 (D339): a
    # host at CUDA 12.9 is not given the pinned image.
    assert fleet.image_for(says_cuda("cuda129", "12.9"), [TAG]) == (None, (
        "driver: this machine reports no driver and runs CUDA 12.9, and no release of the engine runs on it "
        f"(vllm/vllm-openai:v0.35.0 needs 580, CUDA 13.0 or later, {IMAGE} needs 550, CUDA 13.0 or later)"))


def test_the_pinned_image_stands_beside_the_shipped_one_until_the_registry_answers(make_fleet):
    """Before the registry first answers, every machine starts from the engine's shipped image, as
    before: it has no driver floor, so it is taken first; the pinned line changes nothing there."""
    fleet = make_fleet(config("vllm"), [])
    shipped = fleet.config.rented_image("vllm")
    assert fleet.image_tracker.images("vllm", [(shipped, None, "shipped")])[-1][0] == IMAGE
    assert fleet.image_for(card("older", driver_version="560.35"), [TAG])[0] == shipped


def test_a_build_needing_what_no_pinned_image_carries_is_refused_on_an_older_machine(make_fleet):
    """Speech on vLLM needs an image listed as carrying its audio extra (D146); the pinned image is
    vLLM's own, which says it carries nothing, as the followed line's does. So such a build never
    reaches the lines: a pool that follows them is refused when its file loads, and one that lists
    images is matched to those alone — a machine below their floors refused, saying why, never
    given the pinned image."""
    speech = {MODEL: {"variants": [{"tag": "org/Whisper-v3", "engine": "vllm", "serves": ["transcribe"]}]}}
    with pytest.raises(ValueError, match=r"serves only from an image carrying \['audio-decoding'\], and none of theirs"):
        config("vllm", catalog=speech)
    listed = [{"image": "vllm/vllm-openai:v0.35.0", "min_driver": "580", "capabilities": ["audio-decoding"]}]
    fleet = make_fleet(config("vllm", catalog=speech, images=listed), [])
    assert fleet.image_for(card("older", driver_version="560.35"), ["org/Whisper-v3"]) == (None, (
        "driver: this machine reports 560.35, and no build of the engine runs on it "
        "(vllm/vllm-openai:v0.35.0 needs 580)"))
