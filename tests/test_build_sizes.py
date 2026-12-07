"""The sizes of the pool's own builds (D207): read where they are published, and measured where
they run.

The owner: "we need this info for any new model we use and has this info public" — and, for one
that does not, "find out in the first run ... store the mem size in our db with model hash, so it
will be used next time, but if new tag comes, it will recalc".

What is proved, against stand-ins for Ollama's site and the hub (no network):

- a build in the pool's set whose size the catalog does not state has its one page read — never
  the whole library — cached, read again only once stale, and not at all when the file states
  it, when the operator turns it off, for a hosted build or for a name the library cannot list;
- a page that cannot be read is not asked again for hours;
- what a host's engine says a build took, on disk and loaded, is kept by digest; written only
  when it changes; used as the build's size and memory next time; and set aside when the
  library shows the tag pushed again, until a host holds the new digest;
- a measured memory figure replaces the estimate in what a machine must have.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
from fakes.fake_ollama_site import FakeOllamaSite
from fakes.fake_vllm import FakeHub
from fakes.harness import BackgroundLoop, ServerHandle
from gpm_server import directory as directory_module
from gpm_server.config import DirectoryConfig, Variant
from gpm_server.db import Database
from gpm_server.directory import (
    HUB_SIZE,
    OLLAMA_TAGS,
    Directory,
    build_memory_bytes,
    build_memory_gb,
    build_sizes_gb,
    record_measurements,
)
from gpm_server.sizing import needs_for

BIG = "gemma4:31b"  # 20.0 GB on the recorded page, digest 6316f0629137
REPO = "acme/Some-Model-FP8"
DIGEST = "6316f0629137" + "a" * 52
NEW_DIGEST = "0123456789ab" + "b" * 52


def config(models: dict[str, list[Variant]], **directory) -> SimpleNamespace:
    return SimpleNamespace(
        directory=DirectoryConfig(**directory),
        pool=SimpleNamespace(model_set=list(models)),
        catalog={name: SimpleNamespace(variants=variants) for name, variants in models.items()},
        rented=None,
    )


class Sites:
    def __init__(self, tmp_path, monkeypatch):
        self.loop = BackgroundLoop()
        self.site = FakeOllamaSite()
        self.hub = FakeHub({REPO: {"model-00001.safetensors": b"w" * 3_000_000, "config.json": b"{}"}})
        self.site_server = ServerHandle(self.site.app, self.loop)
        self.hub_server = ServerHandle(self.hub.app, self.loop)
        monkeypatch.setenv("GPM_OLLAMA_SITE", self.site_server.base_url)
        monkeypatch.setenv("HF_ENDPOINT", self.hub_server.base_url)
        self.db = Database(tmp_path / "gpm.sqlite3")
        self.config = config({BIG: [Variant(tag=BIG, engine="ollama")]})
        self.directory = Directory(self.db, lambda: self.config)

    def look_up(self) -> int:
        return self.loop.run(self.directory.look_up_sizes())

    def close(self) -> None:
        self.loop.run(self.directory.aclose())
        for server in (self.site_server, self.hub_server):
            server.stop()
        self.loop.stop()
        self.db.close()


@pytest.fixture
def sites(tmp_path, monkeypatch, allow_size_lookups):
    made = Sites(tmp_path, monkeypatch)
    try:
        yield made
    finally:
        made.close()


# --- read where published ---


def test_a_build_with_no_size_has_its_one_page_read_and_the_size_is_known(sites):
    assert build_sizes_gb(sites.db, {BIG: BIG}) == {BIG: None}
    assert sites.directory.size_lookups() == [("ollama", "gemma4")]
    assert sites.look_up() == 1
    assert sites.site.requests == ["/library/gemma4/tags"], "one page, never the library"
    assert build_sizes_gb(sites.db, {BIG: BIG}) == {BIG: 20.0}


def test_it_is_cached_and_read_again_only_once_stale(sites):
    sites.look_up()
    assert sites.directory.size_lookups() == []
    sites.db.execute("UPDATE model_directory SET fetched_at = fetched_at - ? WHERE source = ?",
                     (8 * 24 * 3600, OLLAMA_TAGS))
    assert sites.directory.size_lookups() == [("ollama", "gemma4")], "a week on, to see a tag pushed again"


def test_two_builds_of_one_model_read_its_page_once(sites):
    sites.config = config({BIG: [Variant(tag=BIG, engine="ollama")], "small": [Variant(tag="gemma4:e4b")]})
    assert sites.directory.size_lookups() == [("ollama", "gemma4")]
    sites.look_up()
    assert build_sizes_gb(sites.db, {BIG: BIG, "small": "gemma4:e4b"}) == {BIG: 20.0, "small": 9.6}


def test_a_bare_name_is_its_latest(sites):
    sites.config = config({"plain": [Variant(tag="gemma4", engine="ollama")]})
    sites.look_up()
    assert build_sizes_gb(sites.db, {"plain": "gemma4"}) == {"plain": 9.6}


def test_a_hub_build_has_its_listing_read(sites):
    sites.config = config({"model": [Variant(tag=REPO, engine="vllm")]})
    assert sites.directory.size_lookups() == [("hub", REPO)]
    sites.look_up()
    assert sites.hub.requests == [f"list {REPO}"], "its file listing, nothing else"
    assert sites.directory.store.get(HUB_SIZE, REPO) is not None, "kept: read once"
    assert sites.directory.size_lookups() == []


@pytest.mark.parametrize("variant", [
    Variant(tag=BIG, engine="ollama", size_gb=19.0),                    # the file says
    Variant(tag="provider-model", engine="openai-api", requires=["hosted:someone"]),  # nothing to download
    Variant(tag="someone/their-model:7b", engine="ollama"),             # not in the library
    Variant(tag="hf.co/acme/model:Q4_K_M", engine="ollama"),           # not in the library
    Variant(tag="acme/whisper-models/ggml-large.bin", engine="vllm"),   # a file inside a repository
    Variant(tag="upload/" + "d" * 64, engine="vllm"),                   # the pool's own store: never sent out
])
def test_nothing_is_read_for_a_build_that_needs_no_lookup_or_cannot_have_one(sites, variant):
    sites.config = config({"model": [variant]})
    assert sites.directory.size_lookups() == []


def test_the_operator_can_turn_it_off(sites):
    sites.config = config({BIG: [Variant(tag=BIG, engine="ollama")]}, look_up_sizes=False)
    assert sites.directory.size_lookups() == []


def test_a_page_that_cannot_be_read_is_not_asked_again_for_hours(sites):
    sites.site.down = True
    assert sites.look_up() == 0
    assert sites.directory.size_lookups() == []
    sites.directory._size_failed["ollama:gemma4"] -= directory_module.SIZE_RETRY_S + 1
    assert sites.directory.size_lookups() == [("ollama", "gemma4")]


def test_a_model_the_library_does_not_have_is_not_asked_again_for_hours(sites):
    sites.config = config({"mine": [Variant(tag="not-published:1b", engine="ollama")]})
    assert sites.look_up() == 0
    assert sites.site.requests == ["/library/not-published/tags"]
    assert sites.directory.size_lookups() == []


def test_the_supervisors_check_starts_it_in_the_background_once_a_minute(sites):
    async def check() -> tuple[bool, bool]:
        first = sites.directory.maybe_look_up_sizes()
        again = sites.directory.maybe_look_up_sizes()
        await sites.directory._sizes_task
        return first, again

    assert sites.loop.run(check()) == (True, False)
    assert build_sizes_gb(sites.db, {BIG: BIG}) == {BIG: 20.0}


# --- measured where they run ---


def engine_report(digest: str = DIGEST, *, loaded: bool = True, disk: int = 19_900_000_000,
                  memory: int = 22_400_000_000) -> dict:
    return {
        "name": "ollama", "answers": True,
        "models_on_disk": [{"tag": BIG, "size_bytes": disk, "digest": digest}],
        "models_loaded": [BIG] if loaded else [],
        "models_loaded_sizes": [{"tag": BIG, "digest": digest, "size_bytes": memory,
                                 "vram_bytes": memory, "context": 8192}] if loaded else [],
    }


def test_what_a_host_measured_is_kept_by_digest_and_used_next_time(tmp_path):
    db = Database(tmp_path / "gpm.sqlite3")
    assert record_measurements(db, engine_report(), "rented-1") == 1
    row = db.query("SELECT * FROM build_measurements")[0]
    assert (row["tag"], row["digest"], row["disk_gb"], row["memory_gb"], row["context"]) == \
        (BIG, DIGEST, 19.9, 22.4, 8192)
    assert build_sizes_gb(db, {BIG: BIG}) == {BIG: 19.9}
    assert build_memory_gb(db, {BIG: BIG}) == {BIG: 22.4}


def test_a_report_that_says_nothing_new_writes_nothing(tmp_path):
    db = Database(tmp_path / "gpm.sqlite3")
    record_measurements(db, engine_report(), "rented-1")
    assert record_measurements(db, engine_report(), "rented-1") == 0
    assert record_measurements(db, engine_report(loaded=False), "rented-1") == 0, "unloaded keeps its memory"
    assert build_memory_gb(db, {BIG: BIG}) == {BIG: 22.4}


def test_an_agent_that_reports_no_digests_leaves_nothing(tmp_path):
    db = Database(tmp_path / "gpm.sqlite3")
    old = {"name": "ollama", "answers": True, "models_on_disk": [{"tag": BIG, "size_bytes": 1}], "models_loaded": [BIG]}
    assert record_measurements(db, old, "h") == 0
    assert record_measurements(db, {"name": "ollama", "answers": False}, "h") == 0
    assert record_measurements(db, None, "h") == 0


def test_a_tag_pushed_again_is_measured_again(sites):
    record_measurements(sites.db, engine_report(digest="ffffffffffff" + "c" * 52), "rented-1")
    assert build_memory_gb(sites.db, {BIG: BIG}) == {BIG: 22.4}, "nothing published to compare with yet"
    sites.look_up()  # the library now shows 31b at 6316f0629137: another build
    assert build_memory_gb(sites.db, {BIG: BIG}) == {BIG: None}, "the old build's memory is set aside"
    assert build_sizes_gb(sites.db, {BIG: BIG}) == {BIG: 20.0}, "the published size stands in"
    record_measurements(sites.db, engine_report(digest=DIGEST, memory=21_000_000_000), "rented-2")
    assert build_memory_gb(sites.db, {BIG: BIG}) == {BIG: 21.0}


# --- what a machine must have ---


def test_a_measured_figure_replaces_the_estimate():
    estimated = needs_for({BIG: 20.0}, 1)
    measured = needs_for({BIG: 20.0}, 1, {BIG: 21.0})
    assert estimated.card_memory_gb == 29.0  # (20 × 1.1 + 3.2) / 0.9, rounded up
    assert measured.card_memory_gb == 24.0   # 21 / 0.9, rounded up
    assert measured.disk_gb == estimated.disk_gb


def test_each_model_is_measured_or_estimated_on_its_own():
    needs = needs_for({"a": 10.0, "b": 4.0}, 2, {"a": 12.0})
    assert needs.card_memory_gb == pytest.approx(-(-(12.0 / 2 + 4.0 * 1.1 / 2 + 3 * 1024**3 / 1e9) // 0.9), abs=1)


# --- what the agent reports ---


async def test_the_agent_reports_each_builds_digest_and_what_it_takes_loaded():
    """Ollama's own answers, as its `/api/tags` and `/api/ps` give them."""
    from gpm_agent.engines import OllamaFacts

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.16"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": BIG, "size": 19_900_000_000, "digest": DIGEST}]})
        return httpx.Response(200, json={"models": [{"name": BIG, "digest": DIGEST, "size": 22_400_000_000,
                                                     "size_vram": 22_400_000_000, "context_length": 8192}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(answer), base_url="http://engine") as client:
        described = await OllamaFacts().describe(client)
    assert described["models_on_disk"] == [{"tag": BIG, "size_bytes": 19_900_000_000, "digest": DIGEST}]
    assert described["models_loaded_sizes"] == [{"tag": BIG, "digest": DIGEST, "size_bytes": 22_400_000_000,
                                                 "size_from": "engine", "reported_bytes": 22_400_000_000,
                                                 "vram_bytes": 22_400_000_000, "context": 8192}]


GEMMA4 = "gemma4:26b-a4b-it-qat"
GEMMA4_DIGEST = "5a6b7c8d9e0f" + "d" * 52


async def gemma4_described(said: int = 970_000_000) -> dict:
    """What an Ollama whose `llama-server` runner under-reports says, as seen live under 0.40.21:
    0.97 GB in `/api/ps` for a model of 15.6 GB on disk whose runner held 17.9 GB (D288)."""
    from gpm_agent.engines import OllamaFacts

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.21"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": GEMMA4, "size": 15_600_000_000,
                                                         "digest": GEMMA4_DIGEST}]})
        return httpx.Response(200, json={"models": [{"name": GEMMA4, "digest": GEMMA4_DIGEST, "size": said,
                                                     "size_vram": said, "context_length": 8192}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(answer), base_url="http://engine") as client:
        return await OllamaFacts().describe(client)


async def test_a_loaded_model_the_engine_says_is_a_sliver_of_its_files_is_counted_at_its_size_on_disk():
    described = await gemma4_described()
    assert described["models_loaded_sizes"] == [{
        "tag": GEMMA4, "digest": GEMMA4_DIGEST, "size_bytes": 15_600_000_000, "size_from": "disk",
        "reported_bytes": 970_000_000, "vram_bytes": 970_000_000, "context": 8192}]
    over_half = await gemma4_described(said=7_800_000_001)
    assert (over_half["models_loaded_sizes"][0]["size_bytes"], over_half["models_loaded_sizes"][0]["size_from"]) == \
        (7_800_000_001, "engine")


@pytest.mark.parametrize(("said", "disk", "counted"), [
    (970_000_000, 15_600_000_000, (15_600_000_000, "disk")),    # Gemma 4 26B-A4B, `llama-server`
    (650_000_000, 5_207_249_170, (5_207_249_170, "disk")),      # Gemma 4 E4B, `llama-server`
    (22_300_000_000, 36_981_026_162, (22_300_000_000, "engine")),  # Qwen4 35B-A3B: right, though under its file
    (22_400_000_000, 19_900_000_000, (22_400_000_000, "engine")),  # over its files
    (5_000_000_000, 10_000_000_000, (5_000_000_000, "engine")),    # half exactly: taken as said
    (None, 10_000_000_000, (10_000_000_000, "disk")),           # said nothing
    (1_000_000_000, None, (1_000_000_000, "engine")),           # its files not listed
])
def test_ollamas_figure_is_raised_to_the_files_only_where_it_is_under_half_of_them(said, disk, counted):
    from gpm_agent.engines import counted_size, sizes_on_disk

    on_disk = sizes_on_disk([{"name": "m:1", "digest": "abc", "size": disk}] if disk else [])
    assert counted_size({"name": "m:1", "size": said}, on_disk) == counted
    assert counted_size({"name": "alias:1", "digest": "abc", "size": said}, on_disk) == counted, "matched by digest"


def test_a_figure_raised_to_the_size_on_disk_is_not_kept_as_measured_and_the_estimate_stands(tmp_path):
    db = Database(tmp_path / "gpm.sqlite3")
    report = engine_report(disk=15_600_000_000, memory=15_600_000_000)
    report["models_loaded_sizes"][0].update(size_from="disk", reported_bytes=970_000_000)
    assert record_measurements(db, report, "laptop") == 1
    assert build_sizes_gb(db, {BIG: BIG}) == {BIG: 15.6}, "its size on disk is still measured"
    assert build_memory_gb(db, {BIG: BIG}) == {BIG: None}
    assert needs_for({BIG: 15.6}, 1, build_memory_gb(db, {BIG: BIG})).card_memory_gb == \
        needs_for({BIG: 15.6}, 1).card_memory_gb, "sized by D207's estimate from its files, not by 15.6 GB"


def raised_report(disk: int = 15_600_000_000, said: int = 970_000_000) -> dict:
    report = engine_report(disk=disk, memory=disk)
    report["models_loaded_sizes"][0].update(size_from="disk", reported_bytes=said)
    return report


def test_an_ollama_figure_under_half_the_files_is_never_kept_whichever_agent_said_it(tmp_path):
    db = Database(tmp_path / "gpm.sqlite3")
    older = engine_report(disk=15_600_000_000, memory=970_000_000)  # an agent before 0.52.0: no `size_from`
    assert record_measurements(db, older, "laptop") == 1
    assert build_memory_gb(db, {BIG: BIG}) == {BIG: None}
    # Two hosts holding the build at once, one agent older than the other: the row settles.
    assert [record_measurements(db, report, host) for _ in range(3)
            for report, host in ((older, "laptop"), (raised_report(), "other"))] == [0] * 6
    # A short figure kept before the line was drawn is dropped at the build's next report, loaded or not.
    db.execute("UPDATE build_measurements SET memory_gb = 0.97, context = 8192")
    assert record_measurements(db, engine_report(disk=15_600_000_000, loaded=False), "laptop") == 1
    row = db.query("SELECT memory_gb, context FROM build_measurements")[0]
    assert (row["memory_gb"], row["context"]) == (None, None)


def test_a_figure_over_half_the_files_stays_kept_beside_a_raised_one_and_the_row_settles(tmp_path):
    """Qwen4 35B-A3B: 22.3 GB said of a 37.0 GB file, and right (D288); another host raising the same
    build — another runner, or an engine that said nothing — neither erases it nor makes it swing."""
    db = Database(tmp_path / "gpm.sqlite3")
    full = engine_report(disk=36_981_026_162, memory=22_300_000_000)
    record_measurements(db, full, "laptop")
    assert [record_measurements(db, report, host) for _ in range(3)
            for report, host in ((raised_report(disk=36_981_026_162, said=0), "other"), (full, "laptop"))] == [0] * 6
    assert build_memory_gb(db, {BIG: BIG}) == {BIG: 22.3}
    # And a figure another host's engine gave above the files is kept through a raised report.
    record_measurements(db, engine_report(disk=36_981_026_162, memory=39_000_000_000), "rented-1")
    assert record_measurements(db, raised_report(disk=36_981_026_162), "other") == 0
    assert build_memory_gb(db, {BIG: BIG}) == {BIG: 39.0}


def test_a_mac_runners_footprint_is_never_kept_and_the_engines_own_figure_is_where_not_short(tmp_path):
    """A Mac's agent counts a model at its runner's footprint (D288), which leaves out the weights
    the runner maps from the file — weights a rented card must hold. The pool keeps the engine's own
    figure beside it instead: Qwen4's 22.3 GB of a 37.0 GB file, not its 22.6 GB footprint; and for
    E4B, whose engine said 0.65 GB of 5.2 GB, nothing — D207's estimate from its files stands."""
    db = Database(tmp_path / "gpm.sqlite3")
    qwen = engine_report(disk=36_981_026_162, memory=22_600_000_000)
    qwen["models_loaded_sizes"][0].update(size_from="footprint", reported_bytes=22_300_000_000)
    record_measurements(db, qwen, "mac")
    assert build_memory_gb(db, {BIG: BIG}) == {BIG: 22.3}
    db.execute("DELETE FROM build_measurements")
    e4b = engine_report(disk=5_207_249_170, memory=2_080_003_448)
    e4b["models_loaded_sizes"][0].update(size_from="footprint", reported_bytes=650_000_000)
    record_measurements(db, e4b, "mac")
    assert build_memory_gb(db, {BIG: BIG}) == {BIG: None}
    # A footprint above the engine's figure does not replace it either.
    over = engine_report(disk=10_000_000_000, memory=12_000_000_000)
    over["models_loaded_sizes"][0].update(size_from="footprint", reported_bytes=9_000_000_000)
    record_measurements(db, over, "mac")
    assert build_memory_gb(db, {BIG: BIG}) == {BIG: 9.0}


def test_the_line_is_ollamas_alone_and_the_pools_copy_of_it_is_the_agents(tmp_path):
    from gpm_agent.engines import OLLAMA_SHORT_SHARE as AGENTS

    assert directory_module.OLLAMA_SHORT_SHARE == AGENTS
    db = Database(tmp_path / "gpm.sqlite3")
    pytorch = engine_report(disk=30_000_000_000, memory=12_000_000_000)  # a float32 file loaded in bfloat16
    pytorch["name"] = "pytorch"
    record_measurements(db, pytorch, "mac", "macos-aarch64-mps")
    assert db.query("SELECT memory_gb FROM build_measurements")[0]["memory_gb"] == 12.0


def test_what_the_agent_reports_is_what_the_pool_keeps(tmp_path):
    db = Database(tmp_path / "gpm.sqlite3")
    report = engine_report()
    assert record_measurements(db, report, "laptop") == 1
    assert build_memory_gb(db, {BIG: BIG}) == {BIG: 22.4}


def test_a_build_with_no_tag_of_its_own_is_measured_under_its_latest(tmp_path):
    """Ollama reports `owner/model` as `owner/model:latest`; the catalog may write either."""
    db = Database(tmp_path / "gpm.sqlite3")
    report = engine_report()
    for key in ("models_on_disk", "models_loaded_sizes"):
        report[key][0]["tag"] = "someone/their-model:latest"
    record_measurements(db, report, "laptop")
    assert build_sizes_gb(db, {"m": "someone/their-model"}) == {"m": 19.9}
    assert build_memory_gb(db, {"m": "someone/their-model"}) == {"m": 22.4}


def test_two_hosts_holding_one_build_keep_the_most_it_took_and_stop_writing(tmp_path):
    db = Database(tmp_path / "gpm.sqlite3")
    record_measurements(db, engine_report(memory=22_400_000_000), "big-context")
    assert record_measurements(db, engine_report(memory=21_000_000_000), "small-context") == 0
    assert record_measurements(db, engine_report(memory=22_400_000_000), "big-context") == 0
    assert build_memory_gb(db, {BIG: BIG}) == {BIG: 22.4}


def test_an_old_build_measured_later_does_not_hide_the_current_one(sites):
    sites.look_up()  # the library shows 31b at 6316f0629137
    record_measurements(sites.db, engine_report(digest=DIGEST, memory=21_000_000_000), "new-host")
    record_measurements(sites.db, engine_report(digest="ffffffffffff" + "c" * 52), "old-host")
    assert build_memory_gb(sites.db, {BIG: BIG}) == {BIG: 21.0}


def test_any_failure_waits_its_hours(sites, monkeypatch):
    async def broken(self, name):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(Directory, "read_tags_page", broken)
    assert sites.look_up() == 0
    assert sites.directory.size_lookups() == []


def test_nothing_is_started_once_closed(sites):
    sites.loop.run(sites.directory.aclose())
    assert sites.directory.maybe_look_up_sizes() is False


# --- figures kept per platform (D296) ---

#: `build_measurements` as every release before D296 made it: no platform, keyed by build and digest.
OLD_TABLE = """CREATE TABLE build_measurements (engine TEXT NOT NULL, tag TEXT NOT NULL, digest TEXT NOT NULL,
    disk_gb REAL, memory_gb REAL, context INTEGER, host_id TEXT, measured_at REAL NOT NULL,
    PRIMARY KEY (engine, tag, digest))"""
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def pytorch_report(memory: int, digest: str = COMMIT) -> dict:
    return {"name": "pytorch", "answers": True,
            "models_on_disk": [{"tag": "drawer", "size_bytes": 6_500_000_000, "digest": digest}],
            "models_loaded_sizes": [{"tag": "drawer", "digest": digest, "size_bytes": memory}]}


def a_file_from_before(path, *rows):
    """A pool's file as the release before made it: every other table as now, this one keyed without
    a platform."""
    import sqlite3

    Database(path)
    old = sqlite3.connect(path)
    old.execute("DROP TABLE build_measurements")
    old.execute(OLD_TABLE)
    for row in rows:
        old.execute("INSERT INTO build_measurements VALUES (?, ?, ?, ?, ?, ?, ?, ?)", row)
    old.commit()
    old.close()
    path.chmod(0o600)


def test_a_file_from_before_keeps_its_pytorch_rows_files_size_and_drops_their_figures(tmp_path):
    """Where an old `pytorch` figure was measured cannot be told — the Linux agent shipped before the
    key had a platform, and the old key kept the largest any host reported — so the figure is dropped,
    and each build sized by its estimate until it is measured again; its files' size, the same
    everywhere, is kept and still sizes the disk. Other engines' rows are kept whole."""
    path = tmp_path / "gpm.sqlite3"
    a_file_from_before(path, ("pytorch", "drawer", COMMIT, 6.5, 8.2, 1024, "mac", 1.0),
                       ("pytorch", "sizeless", COMMIT, None, 4.0, None, "mac", 1.0),
                       ("ollama", BIG, DIGEST, 19.9, 22.4, 8192, "rented-1", 2.0))

    db = Database(path)
    rows = {row["tag"]: dict(row) for row in db.query("SELECT * FROM build_measurements")}
    assert set(rows) == {"drawer", BIG}, "a pytorch row with neither a size nor a figure it may keep goes"
    kept = rows["drawer"]
    assert (kept["platform"], kept["disk_gb"], kept["memory_gb"], kept["context"]) == ("", 6.5, None, None)
    assert rows[BIG]["platform"] == "", "an engine whose figures are not kept apart has no platform"
    assert (rows[BIG]["memory_gb"], rows[BIG]["disk_gb"], rows[BIG]["context"]) == (22.4, 19.9, 8192)
    assert build_memory_gb(db, {BIG: BIG}, "linux-x86_64-cuda") == {BIG: 22.4}, "read as before, wherever sized"
    for platform in ("linux-x86_64-cuda", "macos-aarch64-mps", None):
        assert build_memory_gb(db, {"drawing": "drawer"}, platform) == {"drawing": None}, "no figure, anywhere"
        assert build_memory_bytes(db, "pytorch", "drawer", COMMIT, None, platform) is None, "nor a stored size"
    assert build_sizes_gb(db, {"drawing": "drawer"}) == {"drawing": 6.5}, "its files' size sizes the disk"
    # Opened again — by the other process, or after a restart — nothing changes.
    again = Database(path)
    assert len(again.query("SELECT * FROM build_measurements")) == 2
    # Measured again, each platform's figure is a row of its own under the new key, read before the
    # size-only row, which no measurement writes over.
    assert record_measurements(again, pytorch_report(7_100_000_000), "rented-2", "linux-x86_64-cuda") == 1
    assert record_measurements(again, pytorch_report(8_200_000_000), "mac", "macos-aarch64-mps") == 1
    assert build_memory_gb(again, {"drawing": "drawer"}, "linux-x86_64-cuda") == {"drawing": 7.1}
    assert build_memory_gb(again, {"drawing": "drawer"}, "macos-aarch64-mps") == {"drawing": 8.2}
    assert build_memory_bytes(again, "pytorch", "drawer", COMMIT, None, "linux-x86_64-cuda") == 7_100_000_000
    assert len(again.query("SELECT * FROM build_measurements WHERE platform = ''")) == 2


def test_two_processes_opening_a_file_from_before_make_it_again_once(tmp_path):
    import threading

    path = tmp_path / "gpm.sqlite3"
    a_file_from_before(path, ("pytorch", "drawer", COMMIT, 6.5, 8.2, None, "mac", 1.0),
                       ("ollama", BIG, DIGEST, 19.9, 22.4, 8192, "rented-1", 2.0))
    opened, failed = [], []

    def open_it():
        try:
            opened.append(Database(path))
        except Exception as exc:  # noqa: BLE001 — what the test reports
            failed.append(exc)

    threads = [threading.Thread(target=open_it) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failed and len(opened) == 4
    rows = opened[0].query("SELECT engine, platform, memory_gb FROM build_measurements ORDER BY engine")
    assert [tuple(r) for r in rows] == [("ollama", "", 22.4), ("pytorch", "", None)]


def test_ollamas_figures_are_not_kept_per_platform(tmp_path):
    db = Database(tmp_path / "gpm.sqlite3")
    record_measurements(db, engine_report(), "laptop", "macos-aarch64-mps")
    assert db.query("SELECT platform FROM build_measurements")[0]["platform"] == ""
    assert build_memory_gb(db, {BIG: BIG}, "linux-x86_64-cuda") == {BIG: 22.4}
