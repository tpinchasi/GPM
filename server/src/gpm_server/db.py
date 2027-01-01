"""SQLite state — the one thing the router and the supervisor share.

docs/spec/supervisor.md §1: two processes, one database in WAL mode, and they never call each
other. The supervisor publishes the host table, leases and decisions; the router reads the host
table and writes the request log and per-host counters, which is how the supervisor learns about
idleness.

**No secret is ever written here.** The router builds its own credentials from configuration;
what crosses this boundary is a URL to dial and state. **No prompt or completion text either** —
that is enforced by the shape of `RequestRecord`, not by the caller's discipline
(hosts-routing-capacity.md §6, threat model T16).

The file is created owner-readable only, and the pool refuses to open one that is group- or
world-readable (threat model T19).
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import os
import socket
import sqlite3
import stat
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS request_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              REAL NOT NULL,
    request_id      TEXT NOT NULL,
    session_id      TEXT,
    host_id         TEXT,
    worker_id       TEXT,
    model_requested TEXT,
    model_served    TEXT,
    runtime_class   TEXT,
    queue_wait_ms   REAL,
    latency_ms      REAL,
    status_code     INTEGER,
    outcome         TEXT NOT NULL,
    reason          TEXT,
    -- What the engine reports it generated, and how long it spent generating (D67).
    tokens_out      INTEGER,
    generate_ms     REAL
);
CREATE INDEX IF NOT EXISTS request_log_session ON request_log (session_id, ts);

-- Published by the supervisor, read by the router. The router never writes it.
CREATE TABLE IF NOT EXISTS hosts (
    host_id        TEXT PRIMARY KEY,
    kind           TEXT NOT NULL,
    transport_type TEXT NOT NULL,
    priority       INTEGER NOT NULL,
    dial_url       TEXT NOT NULL,
    state          TEXT NOT NULL,
    workers        INTEGER NOT NULL,
    capabilities   TEXT NOT NULL,   -- JSON array
    variants       TEXT NOT NULL,   -- JSON {logical: [[tag, runtime_class, enforces_schema], ...]}
    resident       TEXT NOT NULL,   -- JSON array of tags loaded right now
    available      TEXT NOT NULL DEFAULT '[]',       -- JSON array of tags on disk
    residency      TEXT NOT NULL DEFAULT 'pinned',   -- pinned | on_demand
    engine         TEXT NOT NULL DEFAULT 'ollama',    -- which engine this machine runs (D93)
    lease_id       TEXT,
    provider_ref   TEXT,            -- JSON, rented hosts only
    hourly_rate    REAL,
    last_error     TEXT,
    updated_at     REAL NOT NULL
);

-- Written by the router, read by the supervisor: what it needs to spot an idle host.
CREATE TABLE IF NOT EXISTS host_counters (
    host_id         TEXT PRIMARY KEY,
    busy            INTEGER NOT NULL DEFAULT 0,
    total           INTEGER NOT NULL DEFAULT 0,
    requests_served INTEGER NOT NULL DEFAULT 0,
    failures        INTEGER NOT NULL DEFAULT 0,
    last_request_at REAL,
    updated_at      REAL NOT NULL
);

-- A lease is the only thing that can spend (supervisor.md §2).
CREATE TABLE IF NOT EXISTS leases (
    lease_id        TEXT PRIMARY KEY,
    workers         INTEGER NOT NULL,
    max_hours       REAL NOT NULL,
    max_spend       REAL NOT NULL,
    allow_rent      INTEGER NOT NULL,
    bid_ceiling     REAL,
    state           TEXT NOT NULL,
    opened_at       REAL NOT NULL,
    closed_at       REAL,
    closed_reason   TEXT
);

-- Facts about the pool's own state, one row each: what a record from before provider
-- connections (D129) belongs to.
CREATE TABLE IF NOT EXISTS pool_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- Each provider connection's daily search quota (D121, D129): offer rows the pool's own
-- searches returned, per UTC day, and what the provider said when it refused.
CREATE TABLE IF NOT EXISTS provider_search_usage (
    connection   TEXT NOT NULL,
    day          TEXT NOT NULL,
    rows         INTEGER NOT NULL DEFAULT 0,
    quota        INTEGER,
    exhausted_at REAL,
    resets_at    REAL,
    updated_at   REAL NOT NULL,
    PRIMARY KEY (connection, day)
);

-- Before connections (D129), one provider's search use: read once into provider_search_usage,
-- under the legacy connection, and not written since.
-- The provider's daily search quota (D121): offer rows the pool's own searches returned, per UTC
-- day, and what the provider said when it refused. Kept here so a restart does not forget it.
CREATE TABLE IF NOT EXISTS search_usage (
    day          TEXT PRIMARY KEY,
    rows         INTEGER NOT NULL DEFAULT 0,
    quota        INTEGER,
    exhausted_at REAL,
    resets_at    REAL,
    updated_at   REAL NOT NULL
);

-- Every decision, with the numbers that produced it (supervisor.md §3).
CREATE TABLE IF NOT EXISTS events (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts       REAL NOT NULL,
    kind     TEXT NOT NULL,
    host_id  TEXT,
    lease_id TEXT,
    summary  TEXT NOT NULL,
    numbers  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_ts ON events (ts);

-- Append-only cost events per host and lease (supervisor.md §4).
CREATE TABLE IF NOT EXISTS spend (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts       REAL NOT NULL,
    lease_id TEXT,
    host_id  TEXT,
    source   TEXT NOT NULL,   -- "estimate" | "reported"
    amount   REAL NOT NULL
);

-- Rented machines released whose provider's charge for them is still asked for (D323): a
-- provider's billing can lag a machine's use, so the supervisor keeps reading it after the
-- release. A row goes once a figure the provider says is whole has been read, or once
-- CHARGES_AFTER_RELEASE_S has passed since the release. Written and read by the supervisor alone.
CREATE TABLE IF NOT EXISTS charges_awaited (
    connection   TEXT NOT NULL,   -- the connection it was rented through, as its host named it
    instance_id  TEXT NOT NULL,   -- the provider's id for it
    label        TEXT,
    machine_id   TEXT,
    host_id      TEXT NOT NULL,
    lease_id     TEXT NOT NULL,
    released_at  REAL NOT NULL,
    -- Of the provider's figure for it, what was another lease's: the host moved leases (D115).
    charges_base REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (connection, instance_id)
);

-- The model directory (D101): what the pool could serve, cached by the supervisor from where
-- models are published, and read by both processes. `source` is 'ollama' or 'hub'.
CREATE TABLE IF NOT EXISTS model_directory (
    source      TEXT NOT NULL,
    name        TEXT NOT NULL,
    data        TEXT NOT NULL,
    fetched_at  REAL NOT NULL,
    PRIMARY KEY (source, name)
);

-- How each source's last refresh went, so a stale or failed one says so.
CREATE TABLE IF NOT EXISTS directory_refresh (
    source        TEXT PRIMARY KEY,
    started_at    REAL,
    finished_at   REAL,
    ok            INTEGER,
    detail        TEXT,
    count         INTEGER,
    last_success  REAL
);

-- What a build was measured to take on a machine that held it (D207), one row per build, digest
-- and platform: the same tag pushed again is a new digest, measured again. `disk_gb` is its files;
-- `memory_gb` what the engine said it took loaded — weights, cache and working space — at
-- `context` tokens. `platform` is where a `pytorch` build's figure was measured (D299):
-- `macos-aarch64-mps`, `linux-x86_64-cuda`, … — a Mac's unified memory never sizes an NVIDIA card,
-- nor the reverse; empty for every other engine, whose figures are not kept apart, and for a
-- `pytorch` row kept from before platforms with its files' size alone (no `memory_gb`). The supervisor
-- writes it from what host agents report; both processes read.
CREATE TABLE IF NOT EXISTS build_measurements (
    engine       TEXT NOT NULL,
    tag          TEXT NOT NULL,
    digest       TEXT NOT NULL,
    platform     TEXT NOT NULL DEFAULT '',
    disk_gb      REAL,
    memory_gb    REAL,
    context      INTEGER,
    host_id      TEXT,
    measured_at  REAL NOT NULL,
    PRIMARY KEY (engine, tag, digest, platform)
);

-- The SSH forwards the supervisor wants kept up, and how the forwarder is keeping them (D110).
-- The supervisor writes a row and removes it when the host is released; the forwarder reads
-- them, runs one `ssh -N -L` per row on the row's fixed local port, and writes back how each
-- is doing. `transport` is the forward's fields as JSON: the command is built from them by
-- the forwarder, so nothing in a row becomes part of a command line.
CREATE TABLE IF NOT EXISTS forwards (
    name        TEXT PRIMARY KEY,
    transport   TEXT NOT NULL,
    local_port  INTEGER NOT NULL,
    wanted_at   REAL NOT NULL,
    state       TEXT NOT NULL DEFAULT 'wanted',
    pid         INTEGER,
    argv        TEXT,
    last_error  TEXT,
    restarts    INTEGER NOT NULL DEFAULT 0,
    updated_at  REAL
);

-- Workloads (D115, workloads.md): named units inside the pool, each with its own lease, hosts
-- and key. The supervisor writes them; the router reads name, state and model to route and to
-- refuse a workload that has ended.
CREATE TABLE IF NOT EXISTS workloads (
    name            TEXT PRIMARY KEY,
    model           TEXT NOT NULL,
    builds          TEXT NOT NULL,           -- JSON {model: build}
    latency_s       REAL NOT NULL,
    parallel        INTEGER NOT NULL,
    kind            TEXT NOT NULL,           -- roi | on_demand | interruptible
    lease_id        TEXT NOT NULL,
    state           TEXT NOT NULL,           -- preparing | serving | ending | ended
    workers_per_host INTEGER NOT NULL,
    hosts_at_start  INTEGER NOT NULL,
    plan            TEXT NOT NULL,           -- JSON: what creation worked out, with its reasons
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL,
    -- When its lease runs out: the router refuses the workload's keys from then, whether or not
    -- the supervisor has noticed yet.
    ends_at         REAL,
    ended_at        REAL
);

-- A workload's keys, hashed as app keys are (app-contract.md §3). Never the key itself.
CREATE TABLE IF NOT EXISTS workload_keys (
    key_id      TEXT PRIMARY KEY,
    workload    TEXT NOT NULL,
    hashed      TEXT NOT NULL UNIQUE,
    created_at  REAL NOT NULL,
    -- A rotated-out key stays valid until this; NULL means for as long as the workload serves.
    not_after   REAL,
    updated_at  REAL NOT NULL
);

-- Volumes the pool made to keep a workload's models on a machine (D116).
CREATE TABLE IF NOT EXISTS workload_volumes (
    volume_id   TEXT PRIMARY KEY,
    workload    TEXT NOT NULL,
    machine_id  TEXT NOT NULL,
    size_gb     REAL NOT NULL,
    hourly      REAL NOT NULL DEFAULT 0,
    lease_id    TEXT,
    created_at  REAL NOT NULL,
    deleted_at  REAL
);

-- Provisioning keys (D117): an operator's grant to one application to create, use and end its
-- own workloads. Only the key's hash is kept; the grant is what the supervisor enforces.
CREATE TABLE IF NOT EXISTS provisioners (
    name        TEXT PRIMARY KEY,
    hashed      TEXT NOT NULL UNIQUE,
    grant_      TEXT NOT NULL,          -- JSON: the limits the operator set
    created_at  REAL NOT NULL,
    expires_at  REAL,
    revoked_at  REAL,
    updated_at  REAL NOT NULL
);

-- What a provisioning key asked for, written by the router and answered by the supervisor
-- (D117): the two processes never call each other. A create is identified by the hash of the
-- workload key the program made, so a create sent twice is one request.
CREATE TABLE IF NOT EXISTS provisioning_requests (
    request_id  TEXT PRIMARY KEY,
    provisioner TEXT NOT NULL,
    kind        TEXT NOT NULL,          -- plan | create | end
    key_hash    TEXT UNIQUE,            -- create only
    workload    TEXT,                   -- end: the one to end; create: the one made
    body        TEXT NOT NULL,          -- JSON, as sent: untrusted until the supervisor checks it
    state       TEXT NOT NULL,          -- pending | done | refused
    answer      TEXT,                   -- JSON
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL
);

-- What is left in each provider account (D188), written by the supervisor alone: the balance its
-- provider last answered, and one an operator typed, each with when. `account` is
-- 'hosted:<host id>' or 'rented:<connection>'. Counted down from the pool's own spend records
-- since; never a credential, never a provider's answer as it came.
CREATE TABLE IF NOT EXISTS provider_balances (
    account     TEXT PRIMARY KEY,
    -- What the account was when this was written: its address, plug-in and credential's source and
    -- moment. Another one under the same name starts with nothing known.
    fingerprint TEXT,
    typed_usd   REAL,
    typed_at    REAL,
    read_usd    REAL,
    read_at     REAL,
    read_detail TEXT,
    asked_at    REAL,
    updated_at  REAL NOT NULL
);

-- Named app keys for the shared pool (D193): several apps on the shared workload, each with a name
-- the request log carries. Only a key's hash is kept. The supervisor writes them; the router
-- reads the hashes in the background. An app key named here has exactly the app key's powers.
CREATE TABLE IF NOT EXISTS app_keys (
    key_id      TEXT PRIMARY KEY,
    app         TEXT NOT NULL,
    hashed      TEXT NOT NULL UNIQUE,
    created_at  REAL NOT NULL,
    revoked_at  REAL,
    updated_at  REAL NOT NULL
);

-- Stats kept (D194): the request log folded into one row per UTC hour and per app, model, host,
-- provider and kind, written by the supervisor alone, never by the router. '' rather than NULL
-- in the key columns, so a row is one row (SQLite holds NULLs distinct in a key).
CREATE TABLE IF NOT EXISTS stats_requests_hourly (
    hour            INTEGER NOT NULL,       -- epoch seconds at the hour's start, UTC
    workload        TEXT NOT NULL,          -- '' the shared workload
    app             TEXT NOT NULL,          -- a named app key's app; '' none (D193)
    model           TEXT NOT NULL,          -- the model asked for
    host_id         TEXT NOT NULL,          -- '' never reached a host
    host_kind       TEXT NOT NULL,          -- owned | rented | hosted | ''
    provider        TEXT NOT NULL,          -- a rented host's connection, a hosted API's id, or ''
    kind            TEXT NOT NULL,          -- chat, embed, transcribe, rerank, predict, ...
    requests        INTEGER NOT NULL DEFAULT 0,
    ok              INTEGER NOT NULL DEFAULT 0,
    rejected        INTEGER NOT NULL DEFAULT 0,
    failed          INTEGER NOT NULL DEFAULT 0,
    cancelled       INTEGER NOT NULL DEFAULT 0,
    status_4xx      INTEGER NOT NULL DEFAULT 0,
    status_5xx      INTEGER NOT NULL DEFAULT 0,
    out_of_funds    INTEGER NOT NULL DEFAULT 0,
    borrowed        INTEGER NOT NULL DEFAULT 0,
    tokens_in       INTEGER NOT NULL DEFAULT 0,
    tokens_out      INTEGER NOT NULL DEFAULT 0,
    latency_n       INTEGER NOT NULL DEFAULT 0,
    latency_sum_ms  REAL NOT NULL DEFAULT 0,
    latency_max_ms  REAL NOT NULL DEFAULT 0,
    latency_hist    TEXT NOT NULL DEFAULT '[]', -- counts per fixed bucket (stats.LATENCY_BUCKETS_MS)
    busy_ms         REAL NOT NULL DEFAULT 0,    -- time workers spent on these requests
    queue_n         INTEGER NOT NULL DEFAULT 0,
    queue_sum_ms    REAL NOT NULL DEFAULT 0,
    cost_usd        REAL NOT NULL DEFAULT 0,    -- hosted answers' cost (D166)
    PRIMARY KEY (hour, workload, app, model, host_id, host_kind, provider, kind)
);

-- Requests per UTC hour by their options and the route that answered them (S19, D201): the same
-- counts as stats_requests_hourly, folded from the same rows in the same transaction, so `by=priority`
-- and `by=route` read without changing that table's key. Rows from before 0.47.0 have none here.
CREATE TABLE IF NOT EXISTS stats_options_hourly (
    hour            INTEGER NOT NULL,
    workload        TEXT NOT NULL,
    app             TEXT NOT NULL,
    model           TEXT NOT NULL,
    kind            TEXT NOT NULL,
    priority        TEXT NOT NULL,          -- '' not recorded (before 0.47.0)
    keep_on         TEXT NOT NULL,
    route           TEXT NOT NULL,          -- '' never reached a host
    requests        INTEGER NOT NULL DEFAULT 0,
    ok              INTEGER NOT NULL DEFAULT 0,
    rejected        INTEGER NOT NULL DEFAULT 0,
    failed          INTEGER NOT NULL DEFAULT 0,
    cancelled       INTEGER NOT NULL DEFAULT 0,
    status_4xx      INTEGER NOT NULL DEFAULT 0,
    status_5xx      INTEGER NOT NULL DEFAULT 0,
    out_of_funds    INTEGER NOT NULL DEFAULT 0,
    borrowed        INTEGER NOT NULL DEFAULT 0,
    tokens_in       INTEGER NOT NULL DEFAULT 0,
    tokens_out      INTEGER NOT NULL DEFAULT 0,
    latency_n       INTEGER NOT NULL DEFAULT 0,
    latency_sum_ms  REAL NOT NULL DEFAULT 0,
    latency_max_ms  REAL NOT NULL DEFAULT 0,
    latency_hist    TEXT NOT NULL DEFAULT '[]',
    busy_ms         REAL NOT NULL DEFAULT 0,
    queue_n         INTEGER NOT NULL DEFAULT 0,
    queue_sum_ms    REAL NOT NULL DEFAULT 0,
    cost_usd        REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (hour, workload, app, model, kind, priority, keep_on, route)
);

-- Requests per UTC hour by what their app attributed them to (`X-GPM-Tag`, D370): the same
-- counts again, folded from the same rows in the same transaction, so `by=tag` reads without
-- changing either table's key. Rows folded before it have none here.
CREATE TABLE IF NOT EXISTS stats_tags_hourly (
    hour            INTEGER NOT NULL,
    workload        TEXT NOT NULL,
    app             TEXT NOT NULL,
    model           TEXT NOT NULL,
    kind            TEXT NOT NULL,
    tag             TEXT NOT NULL,          -- '' none sent
    requests        INTEGER NOT NULL DEFAULT 0,
    ok              INTEGER NOT NULL DEFAULT 0,
    rejected        INTEGER NOT NULL DEFAULT 0,
    failed          INTEGER NOT NULL DEFAULT 0,
    cancelled       INTEGER NOT NULL DEFAULT 0,
    status_4xx      INTEGER NOT NULL DEFAULT 0,
    status_5xx      INTEGER NOT NULL DEFAULT 0,
    out_of_funds    INTEGER NOT NULL DEFAULT 0,
    borrowed        INTEGER NOT NULL DEFAULT 0,
    tokens_in       INTEGER NOT NULL DEFAULT 0,
    tokens_out      INTEGER NOT NULL DEFAULT 0,
    latency_n       INTEGER NOT NULL DEFAULT 0,
    latency_sum_ms  REAL NOT NULL DEFAULT 0,
    latency_max_ms  REAL NOT NULL DEFAULT 0,
    latency_hist    TEXT NOT NULL DEFAULT '[]',
    busy_ms         REAL NOT NULL DEFAULT 0,
    queue_n         INTEGER NOT NULL DEFAULT 0,
    queue_sum_ms    REAL NOT NULL DEFAULT 0,
    cost_usd        REAL NOT NULL DEFAULT 0,
    cache_hits      INTEGER NOT NULL DEFAULT 0,
    cache_misses    INTEGER NOT NULL DEFAULT 0,
    ok_cost_usd     REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (hour, workload, app, model, kind, tag)
);

-- What rented machines (and a workload's volumes) cost per UTC hour (D194): the spend ledger's
-- running totals turned into what each hour added.
CREATE TABLE IF NOT EXISTS stats_rented_hourly (
    hour          INTEGER NOT NULL,
    host_id       TEXT NOT NULL,
    lease_id      TEXT NOT NULL,
    connection    TEXT NOT NULL,
    workload      TEXT NOT NULL,          -- '' the shared workload
    estimate_usd  REAL NOT NULL DEFAULT 0,
    reported_usd  REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (hour, host_id, lease_id, connection)
);

-- Written by the supervisor, read by the router (S19, D198): a replacement being prepared for
-- a workload's model, during which its serving plan's until_ready may be used — from when its
-- ready hosts fell short, until `ends_at` (its plan's max_min) at the latest. The row is gone
-- once the shortfall ends. `ready_hosts` (a JSON list) are the workload's hosts holding the model
-- that were ready as it opened: the router ends the gap itself the moment another one is.
CREATE TABLE IF NOT EXISTS serving_gaps (
    workload     TEXT NOT NULL,
    model        TEXT NOT NULL,
    opened_at    REAL NOT NULL,
    ends_at      REAL NOT NULL,
    ready_hosts  TEXT NOT NULL DEFAULT '[]',
    reason       TEXT NOT NULL DEFAULT 'replacement',  -- replacement | scale_up (S19 stage 3)
    PRIMARY KEY (workload, model)
);

-- Written by the supervisor, read by the router (S19, D200): the rules of a workload's serving
-- plan whose conditions on the pass (a time window, a spend, evictions) held at its last look, by
-- name, as a JSON list. A rule with conditions on a request's options alone is not listed: the
-- router judges those itself. Written only on a change.
CREATE TABLE IF NOT EXISTS plan_rules (
    workload    TEXT PRIMARY KEY,
    armed       TEXT NOT NULL DEFAULT '[]',
    steady      TEXT,                   -- JSON {want, serving}: a rule's steady switch (stage 5b)
    written_at  REAL NOT NULL
);

-- The console's plan chat (S19, D204): a request the control API writes and the router's watcher
-- claims (once), answers through its own dispatch, and writes back; deleted once read or
-- cancelled. One at a time. Nothing else of the chat is kept.
CREATE TABLE IF NOT EXISTS assistant_requests (
    id          TEXT PRIMARY KEY,
    created_at  REAL NOT NULL,
    description TEXT NOT NULL,
    plan        TEXT,                   -- JSON: the plan the builder held, to change
    state       TEXT NOT NULL DEFAULT 'waiting',  -- waiting | claimed | answered
    claimed_by  TEXT,
    claimed_at  REAL,
    answer      TEXT                    -- JSON {plan, readback} or {words, refusals}
);

-- Voices apps registered, with their consent attested (S24, D253). The sample itself is never
-- here: it is sealed under the registering key in a file of the voices' own store, and so is the
-- name the app gave it (`name_sealed`). A row outlives its voice: deleted, it keeps who registered
-- what, when, with which attestation, and when and why it went — its sealed name dropped.
CREATE TABLE IF NOT EXISTS voices (
    voice_id    TEXT PRIMARY KEY,
    workload    TEXT NOT NULL,          -- '' the shared workload
    app         TEXT NOT NULL,          -- a named app key's app; '' the configured key or a workload's
    key_hash    TEXT NOT NULL,          -- the sha256 of the key that registered it, as keys are kept
    name_sealed BLOB,                   -- sealed under that key; NULL once deleted
    bytes       INTEGER NOT NULL,       -- what its sealed file holds
    seconds     REAL NOT NULL,
    format      TEXT NOT NULL,          -- wav | flac | mp3
    consent     TEXT NOT NULL,          -- 'attested': the app said the speaker agreed
    created_at  REAL NOT NULL,
    deleted_at  REAL,
    deleted_why TEXT,                   -- app | operator | key_revoked | not_kept
    -- Since when its key has been found reaching nothing, where nothing says it was revoked (a key
    -- of the pool's file or environment): its voice goes once that has lasted (D255).
    unreached_since REAL
);
CREATE INDEX IF NOT EXISTS voices_owner ON voices (workload, app, deleted_at);

-- How many speech requests each app sent a voice's sample with, each UTC day (D319): counted
-- against `pool.voices.max_inline_per_day`. Counts alone — never the sample, a digest of it, or
-- the text — and only the last `voices.INLINE_DAYS_KEPT` days, pruned as each request is counted.
CREATE TABLE IF NOT EXISTS inline_voice_days (
    workload    TEXT NOT NULL,          -- '' the shared workload
    app         TEXT NOT NULL,          -- a named app key's app; '' the configured key or a workload's
    day         TEXT NOT NULL,          -- YYYY-MM-DD, UTC
    requests    INTEGER NOT NULL,
    PRIMARY KEY (workload, app, day)
);

-- Video as a job (S25, D256, D257): written when the router accepts it, claimed once by a
-- router's job runner, run off the request path, and kept `videos.keep_s` from when it finished. A
-- job is the key's that made it (`owner`, a digest of that key) and found by no other. What the app
-- sent (`request`) is kept only while the job may still run; its clip is sealed to `public_key`
-- (D258), in the clip store (D259), never here.
CREATE TABLE IF NOT EXISTS video_jobs (
    id           TEXT PRIMARY KEY,      -- `video_` and 32 random hex digits: unguessable
    owner        TEXT NOT NULL,         -- sha256 of the key that made it, under the job table's own context
    app          TEXT,                  -- the named app key's app (D193); NULL: the configured app key
    model        TEXT NOT NULL,
    status       TEXT NOT NULL,         -- queued | in_progress | completed | failed
    progress     INTEGER NOT NULL DEFAULT 0,
    seconds      INTEGER NOT NULL,
    size         TEXT NOT NULL,         -- WIDTHxHEIGHT
    request      TEXT,                  -- JSON: the engine's inputs; NULL once the job has ended
    public_key   BLOB NOT NULL,         -- the public half of the job's key pair (X25519, 32 bytes)
    created_at   REAL NOT NULL,
    queued_at    REAL NOT NULL,         -- when it last went into the queue: videos.max_queued_s counts from here
    not_before   REAL NOT NULL DEFAULT 0,  -- not claimed before this: waiting for a machine
    attempts     INTEGER NOT NULL DEFAULT 0,  -- times sent to an engine
    claimed_by   TEXT,                  -- the router running it
    heartbeat_at REAL,                  -- its runner's last word that it still runs it
    started_at   REAL,
    finished_at  REAL,
    expires_at   REAL,                  -- removed, with its clip, from here
    host_id      TEXT,
    served_model TEXT,
    clip_bytes   INTEGER,               -- the sealed clip's size in the store
    media_type   TEXT,                  -- video/mp4 or video/webm
    error_code   TEXT,
    error_message TEXT
);
CREATE INDEX IF NOT EXISTS video_jobs_status ON video_jobs (status, not_before, created_at);
CREATE INDEX IF NOT EXISTS video_jobs_owner ON video_jobs (owner, status);

-- How many speech-driven video jobs each app started, each UTC day (D337): counted against
-- `pool.videos.speech_driven.max_per_day`, as samples sent with speech are (D319). Counts alone,
-- and only the last few days, pruned as each job is counted.
CREATE TABLE IF NOT EXISTS speech_clip_days (
    workload    TEXT NOT NULL,          -- '' the shared workload
    app         TEXT NOT NULL,          -- a named app key's app; '' the configured key
    day         TEXT NOT NULL,          -- YYYY-MM-DD, UTC
    jobs        INTEGER NOT NULL,
    PRIMARY KEY (workload, app, day)
);

-- Each build's slowest recent whole answer on each host, and how many it was learned from (D321):
-- written by the supervisor from the request log, read by the router — which waits 3x it for a
-- whole answer there. Replaced whole at each learning.
CREATE TABLE IF NOT EXISTS whole_answer_runs (
    tag         TEXT NOT NULL,
    host_id     TEXT NOT NULL,
    slowest_ms  REAL NOT NULL,
    runs        INTEGER NOT NULL,
    learned_at  REAL NOT NULL,
    PRIMARY KEY (tag, host_id)
);

-- Container images a rented machine could not pull or serve from (D331), by the build's
-- image by digest and, where it failed on the build's example input, that example's hash (`example`;
-- '' where it failed whatever the example): no machine is rented for it again until the build names
-- another digest (or example), a machine serves it, or an operator clears it. Written and read by
-- the supervisor alone.
CREATE TABLE IF NOT EXISTS failed_images (
    image      TEXT NOT NULL,
    example    TEXT NOT NULL DEFAULT '',
    why        TEXT NOT NULL,
    host_id    TEXT,
    lease_id   TEXT,
    failed_at  REAL NOT NULL,
    PRIMARY KEY (image, example)
);

-- One row per pool. Exactly one supervisor runs at a time (supervisor.md §1).
CREATE TABLE IF NOT EXISTS supervisor_lock (
    pool       TEXT PRIMARY KEY,
    owner      TEXT NOT NULL,
    pid        INTEGER NOT NULL,
    heartbeat  REAL NOT NULL
);
"""


def _secure_path(path: Path) -> None:
    """Owner-readable only, and refuse a file someone else can already read."""
    if not path.exists():
        path.touch(mode=0o600)
        return
    mode = path.stat().st_mode
    if mode & (stat.S_IRGRP | stat.S_IROTH | stat.S_IWGRP | stat.S_IWOTH):
        try:
            os.chmod(path, 0o600)
        except OSError as exc:
            raise PermissionError(
                f"{path} is readable by others and could not be tightened: {exc}"
            ) from exc


def connect(path: str | Path) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _secure_path(path)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.executescript(_SCHEMA)
    _add_missing_columns(conn)
    conn.commit()
    _measurements_by_platform(conn)
    return conn


def _measurements_by_platform(conn: sqlite3.Connection) -> None:
    """`build_measurements` keyed by platform too (D299). A file from before has the old key, which a
    column added in place cannot widen, so the table is made again once: in one transaction taken
    before anything is read, so a router and a supervisor opening the file together make it once and
    either finds it done. Every other engine's row is kept, with no platform. A `pytorch` row keeps
    its files' size alone, with no platform and no memory figure: where its figure was measured cannot
    be told — gpm-agent 0.55.0 runs the engine on Linux with an NVIDIA card too, and the old key kept
    the largest figure any host reported, a Mac's or a card's — so each build is sized by its estimate
    until a host of each platform measures it again, while its files' size, the same everywhere, still
    sizes the disk (the size readers take any platform's row; the memory readers find no figure in it).
    A row with neither is dropped."""
    if "platform" in {row[1] for row in conn.execute("PRAGMA table_info(build_measurements)")}:
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        if "platform" not in {row[1] for row in conn.execute("PRAGMA table_info(build_measurements)")}:
            conn.execute(
                "CREATE TABLE build_measurements_by_platform (engine TEXT NOT NULL, tag TEXT NOT NULL, "
                "digest TEXT NOT NULL, platform TEXT NOT NULL DEFAULT '', disk_gb REAL, memory_gb REAL, "
                "context INTEGER, host_id TEXT, measured_at REAL NOT NULL, "
                "PRIMARY KEY (engine, tag, digest, platform))")
            conn.execute(
                "INSERT INTO build_measurements_by_platform (engine, tag, digest, platform, disk_gb, memory_gb, "
                "context, host_id, measured_at) SELECT engine, tag, digest, '', disk_gb, "
                "CASE WHEN engine = 'pytorch' THEN NULL ELSE memory_gb END, "
                "CASE WHEN engine = 'pytorch' THEN NULL ELSE context END, host_id, measured_at "
                "FROM build_measurements WHERE engine != 'pytorch' OR disk_gb IS NOT NULL")
            conn.execute("DROP TABLE build_measurements")
            conn.execute("ALTER TABLE build_measurements_by_platform RENAME TO build_measurements")
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise


# Columns added after a table first shipped. `CREATE TABLE IF NOT EXISTS` leaves an existing
# file alone, so each is added on open when absent; the default is what a row written by an
# older process would have meant.
_ADDED_COLUMNS = {
    # What the answer cache made of a request (D245, D248): `hit`, `miss` — one it could have
    # given and did not have — or NULL, not one it keeps. Counted by the hourly fold.
    # `ok_cost_usd`: the hosted cost of answers alone, what a hit is estimated to have saved from.
    "stats_requests_hourly": [("cache_hits", "INTEGER NOT NULL DEFAULT 0"), ("cache_misses", "INTEGER NOT NULL DEFAULT 0"),
                              ("ok_cost_usd", "REAL NOT NULL DEFAULT 0")],
    "stats_options_hourly": [("cache_hits", "INTEGER NOT NULL DEFAULT 0"), ("cache_misses", "INTEGER NOT NULL DEFAULT 0"),
                             ("ok_cost_usd", "REAL NOT NULL DEFAULT 0")],
    "request_log": [
        ("cache", "TEXT"),
        # Why an engine refused, in figures only, built by the router from the numbers the engine
        # sent — never its words, which may repeat what the app sent (D261): a refusal for memory
        # says what was needed and what was available.
        ("detail", "TEXT"),
        # Judging a host by throughput needs what it generated, not only how long it took:
        # latency alone cannot tell a slow machine from a long answer (D67).
        ("tokens_out", "INTEGER"),
        ("generate_ms", "REAL"),
        # Which workload the request was for (NULL: the shared one), whether it was served on a
        # host lent by the shared workload, and how many answers its host was serving at once —
        # the concurrency a latency is measured at (D115).
        ("workload", "TEXT"),
        ("borrowed", "INTEGER NOT NULL DEFAULT 0"),
        ("concurrency", "INTEGER"),
        # Of those, how many were of the same model (D118). Where the two are equal nothing else
        # ran on the host: the only answers a model's own latency curve is built from.
        ("model_concurrency", "INTEGER"),
        # What the request asked for — chat, embeddings, transcription, ranking — and its body's
        # size (D145): measures built on output tokens read only the kinds that produce them.
        ("kind", "TEXT"),
        ("request_bytes", "INTEGER"),
        # A hosted API's answer (S11, D166): the input it was charged for, and what it cost the
        # budget it counted towards — read back at start, so a restart forgets nothing spent.
        ("tokens_in", "INTEGER"),
        ("cost_usd", "REAL"),
        # The named app key it came with (D193); NULL: the configured app key, or a workload's.
        ("app", "TEXT"),
        # Its options, as sent or as its plan's defaults gave them, and the role and source that
        # answered (S19, D201): `steady/rented`, `until_ready/shared`, ... NULL before them.
        ("priority", "TEXT"),
        ("keep_on", "TEXT"),
        ("route", "TEXT"),
        # The budget a hosted answer was paid from (S19, §14.2): a serving plan's source's id; NULL
        # the one budget of a workload without a plan, and every row from before.
        ("budget", "TEXT"),
        # Whether a host was asked for its answer whole (1) — the app asked for no stream, so the
        # engine sent nothing until it was done — or as a stream (0); NULL where no host was asked,
        # and every row from before. The wait for a whole answer is learned from these (D321).
        ("whole", "INTEGER"),
        # What the app attributed the request to (`X-GPM-Tag`, D370): opaque to the pool,
        # read by nothing that routes, keeps or admits. NULL: none sent, and every row from before.
        ("tag", "TEXT"),
        # Which limit of its budget turned a request away `hosted_budget_spent` (D375):
        # `per_request`, `per_day` or `per_month` — of a serving plan's source, `<source>/<limit>`;
        # NULL on every other row, and on refusals from before.
        ("budget_limit", "TEXT"),
    ],
    "hosts": [
        ("available", "TEXT NOT NULL DEFAULT '[]'"),
        # What each build accepts besides text, as this host's engine reports it — Ollama does,
        # per version (D143). A column of its own, so a router from before it reads on unchanged.
        ("observed", "TEXT NOT NULL DEFAULT '{}'"),
        ("residency", "TEXT NOT NULL DEFAULT 'pinned'"),
        # The builds held otherwise than `residency` says (D272): JSON {tag: pinned|on_demand}. Empty
        # for every host before it, which is every build held as its host's residency says.
        ("model_residency", "TEXT NOT NULL DEFAULT '{}'"),
        # A pool may run more than one engine (D93). The default is the engine every pool ran
        # before this column existed, so a table written by an older version reads correctly.
        ("engine", "TEXT NOT NULL DEFAULT 'ollama'"),
        # The workload a rented host was bought for (D115); NULL is the shared workload.
        ("workload", "TEXT"),
        # When an operator said a hosted API's money is back (D164): the router routes to it
        # again if its provider said otherwise before then. Written by the supervisor alone,
        # and never by the routine publish, which leaves it as it is.
        ("funds_reset_at", "REAL"),
        # A rented host bought for a workload's burst, not its base (D165): its answers are the
        # serving plan's when_full, not steady (S19). 0 for every host before it, and every other.
        ("burst", "INTEGER NOT NULL DEFAULT 0"),
        # A hosted API whose known or estimated balance reached $0 (D188): why, and since when.
        # The router takes it out of routing as if its provider had said so, until it is cleared or
        # an operator's word (funds_reset_at) is newer. Written by the supervisor alone, and never
        # by the routine publish.
        ("balance_out", "TEXT"),
        ("balance_out_at", "REAL"),
        # Why a build of the host's set is held back while its engine moves to a version that
        # serves it, in its agent's words (D367): JSON {tag: words}. Empty for every
        # host before it, and every other; a router from before it reads on unchanged.
        ("waiting", "TEXT NOT NULL DEFAULT '{}'"),
    ],
    "leases": [
        # The workload a lease belongs to (D115); NULL is the shared workload.
        ("workload", "TEXT"),
    ],
    "workloads": [
        # Who made it (D117): an operator (NULL) or a provisioning key's name; how long it may sit
        # unused before it is ended; and the fingerprint of the one client certificate that
        # reaches it, where it requires one.
        ("provisioner", "TEXT"),
        ("idle_end_minutes", "REAL"),
        ("cert_fingerprint", "TEXT"),
        # When its first host became ready: a program's idle cutoff counts from here, never
        # from while it was still preparing (D117).
        ("serving_at", "REAL"),
        # Every model with its target, how they are placed, and the groups of hosts (D118). NULL
        # for a workload made before: one model, one group, read from the columns above.
        ("targets", "TEXT"),
        ("placement", "TEXT"),
        ("groups", "TEXT"),
        # Its spending policy (D165): `{"hosted": {...}}`, as the app or its operator stated it.
        # NULL: none — it never reaches a hosted API.
        ("policy", "TEXT"),
        # Each model's longest run in seconds (D314), `{model: seconds}`; NULL: none has one. A
        # column of its own, not in `targets`, which a version before reads by every key it holds.
        ("run_limits", "TEXT"),
        # Why it is over (D394), JSON `{code, at, message}`, written in the transaction that
        # fails its unfinished video jobs with that code; NULL while it runs, and for one ended before.
        ("ending", "TEXT"),
        # What the machines of each of its models are doing, as the supervisor's last pass left them
        # (D394): JSON `{model: {code, since, message}}`. NULL until its first pass.
        ("machines", "TEXT"),
    ],
    "workload_keys": [
        # The public half of the pair a clip of the workload is sealed to besides the key that
        # started it (D394), so a key minted later opens it too. NULL: a key a program made — the
        # pool never held it, and never rotates it — or one minted before.
        ("clip_key", "BLOB"),
    ],
    "plan_rules": [
        # A rule's steady switch in force (S19 stage 5b): what the rules want, and where steady is
        # served while it is handed over make-before-break. NULL: as the plan says.
        ("steady", "TEXT"),
    ],
    "serving_gaps": [
        # What a gap covers (S19 stage 3): a replacement, or hosts rented for load (`scale_up`).
        ("reason", "TEXT NOT NULL DEFAULT 'replacement'"),
    ],
    "workload_volumes": [
        # The group's builds the volume holds (D118); NULL for one made before: the workload's.
        ("builds", "TEXT"),
        # The provider connection it is on (D129); NULL for one made before: the legacy connection.
        ("connection", "TEXT"),
        # A data-center volume (D139): its data center; whether it holds its builds (`filling`,
        # `ready`, `empty`, `stale`); and the one host filling it, while one is.
        ("location", "TEXT"),
        ("state", "TEXT"),
        ("filler", "TEXT"),
    ],
    "spend": [
        # The provider connection the money went to (D129); NULL before: the legacy connection.
        ("connection", "TEXT"),
        # When a provider's figure was read, where that was after its machine was released
        # (D323): the figure is then written spread over the hours the machine ran, each row's
        # `ts` one of them. NULL: read when written — every row before, and every figure read
        # while its machine ran.
        ("read_at", "REAL"),
    ],
    "video_jobs": [
        # What a job costs its app, as the job says it (D371): what it was charged, all told —
        # every run's charge added, 0 until one is — and the most a run of it can be charged, as
        # worked out when it was written (a hosted API's clip: its worst case; the pool's own
        # machines: 0). NULL: a job written before the pool kept them — said as unknown.
        ("cost_usd", "REAL"),
        ("cost_max_usd", "REAL"),
        # A job carrying a speech track (D337): `attested` — its app said the people pictured
        # and heard agreed, or are not real people — and the UTC day it was counted on against its
        # app's daily cap, given back where no engine was ever sent it. NULL for every other job.
        ("consent", "TEXT"),
        ("counted_day", "TEXT"),
        # A clip a hosted API makes (D340): the provider's name for the operation making it
        # — what a router that takes the job over reads it by, never starting it again; when it was
        # started there, which its run limit counts from; and what its start held against the hosted
        # budget, held again by the router that takes it over. NULL: none started.
        ("provider_job", "TEXT"),
        ("provider_at", "REAL"),
        ("held_usd", "REAL"),
        # When, and what, its operation was charged — by the transition that ended it, once, in the
        # same transaction as the request log's row of it. NULL: not yet charged.
        ("charged_at", "REAL"),
        ("charged_usd", "REAL"),
        # What the app attributed the job to (`X-GPM-Tag`, D370), carried to every request
        # log row of the job — its charge included. NULL: none sent.
        ("tag", "TEXT"),
        # The app's own reference for the job (`client_ref`, D387): opaque, one per key among
        # the jobs the pool keeps — a unique index below — so an app that lost the answer to its
        # start finds the job by it. NULL: none sent, or let go with a job past its time.
        ("client_ref", "TEXT"),
        # The workload whose key started it (D394): run on that workload's own machines alone, and
        # its `owner` is the workload's, not one key's. NULL: the shared workload's, every job before.
        ("workload", "TEXT"),
        # Of `attempts`, the runs in a row on `host_id`: given back where the provider took that
        # machine away. A workload's job alone counts them.
        ("host_runs", "INTEGER NOT NULL DEFAULT 0"),
        # How many times its runs were given back so (D394): a bounded number, then it has failed.
        ("given_back", "INTEGER NOT NULL DEFAULT 0"),
    ],
    "host_counters": [
        # Of `busy`, how many serve a workload's request on a lent host (D115): load the shared
        # workload did not ask for, and must not scale up for.
        ("borrowed", "INTEGER NOT NULL DEFAULT 0"),
        # A hosted API whose provider said its money had run out (D164), as the router saw it:
        # what it said, and when. NULL: routed to as usual.
        ("out_of_funds", "TEXT"),
        ("out_of_funds_at", "REAL"),
    ],
}


def _add_missing_columns(conn: sqlite3.Connection) -> None:
    for table, columns in _ADDED_COLUMNS.items():
        present = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        for name, definition in columns:
            if name not in present:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")
    # On added columns, so after them: a workload's last request, read every pass (D117).
    conn.execute("CREATE INDEX IF NOT EXISTS request_log_workload ON request_log (workload, ts)")
    # A hosted API's spend since its balance was set or read, counted every half minute (D188).
    conn.execute("CREATE INDEX IF NOT EXISTS request_log_host ON request_log (host_id, ts)")
    # The spend ledger read per host and source — the latest figure, the newest before a moment —
    # by enforcement and by the stats (D194, D195).
    conn.execute("CREATE INDEX IF NOT EXISTS spend_key ON spend (lease_id, host_id, source, id)")
    # A burst's spend today and this month (D165, D323): where each host's rows dated in the period
    # begin, so only those are read, never the whole lease's ledger on every pass.
    conn.execute("CREATE INDEX IF NOT EXISTS spend_period ON spend (lease_id, host_id, source, ts)")
    conn.execute("CREATE INDEX IF NOT EXISTS stats_rented_hour ON stats_rented_hourly (hour)")
    # Whole answers that ended well, by build and host, newest last: what the supervisor learns the
    # wait for a whole answer from (D321) — each pair's newest read from its end, never the rest of
    # the log.
    conn.execute("CREATE INDEX IF NOT EXISTS request_log_whole ON request_log (model_served, host_id, ts) "
                 "WHERE whole = 1 AND outcome = 'ok'")
    # A hosted budget's spending and its refusals this day and month, by workload, read every pass
    # (D375): only the rows that cost something, and only the refusals, are indexed.
    conn.execute("CREATE INDEX IF NOT EXISTS request_log_costed ON request_log (workload, ts, cost_usd) "
                 "WHERE cost_usd > 0")
    # A video job's reference is its key's alone among the jobs kept (D387): two starts naming the
    # same one at once cannot both be written.
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS video_jobs_client_ref ON video_jobs (owner, client_ref) "
                 "WHERE client_ref IS NOT NULL")
    # A workload's jobs, looked over each second by the runner and each pass by the supervisor (D394).
    conn.execute("CREATE INDEX IF NOT EXISTS video_jobs_workload ON video_jobs (workload, status) "
                 "WHERE workload IS NOT NULL")
    conn.execute("CREATE INDEX IF NOT EXISTS request_log_budget_spent ON request_log (workload, budget_limit, ts) "
                 "WHERE reason = 'hosted_budget_spent'")


class Database:
    """A connection plus the lock that keeps writes off each other's toes.

    Both processes open the same file; SQLite in WAL mode handles the rest.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        # Held again by the thread that holds it: what a transaction's block calls writes in it.
        self._lock = threading.RLock()
        self._in_transaction = False
        self._conn = connect(path)
        self._conn.row_factory = sqlite3.Row

    def execute(self, sql: str, params: tuple = ()) -> None:
        """One statement, written at once — or, inside a `transaction()` of this thread's, with the
        rest of it. One that fails leaves nothing open behind it: sqlite3 begins a transaction before
        a write it may then refuse, and the next `transaction()` could not begin its own."""
        with self._lock:
            if self._in_transaction:
                self._conn.execute(sql, params)
                return
            try:
                self._conn.execute(sql, params)
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    def query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    @contextlib.contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Several statements as one: all written or none. `BEGIN IMMEDIATE` takes the file's write
        lock at once, so what is read inside is what the writes are based on — across processes too.
        What the block calls on this same `Database` — `execute`, `query`, another `transaction()` —
        is part of it. The file's write lock is held throughout, so nothing slow belongs inside, and
        never an `await`: another task of this thread would write into it."""
        with self._lock:
            if self._in_transaction:
                yield self._conn
                return
            self._conn.execute("BEGIN IMMEDIATE")
            self._in_transaction = True
            try:
                yield self._conn
                # Inside the `try`: a commit that fails must not leave its writes to the next one.
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise
            finally:
                self._in_transaction = False

    def close(self) -> None:
        with self._lock:
            self._conn.close()


# --- the request log (router) ---


@dataclasses.dataclass(frozen=True)
class RequestRecord:
    request_id: str
    outcome: str
    ts: float = dataclasses.field(default_factory=time.time)
    session_id: Optional[str] = None
    host_id: Optional[str] = None
    worker_id: Optional[str] = None
    model_requested: Optional[str] = None
    model_served: Optional[str] = None
    runtime_class: Optional[str] = None
    queue_wait_ms: Optional[float] = None
    latency_ms: Optional[float] = None
    status_code: Optional[int] = None
    reason: Optional[str] = None
    #: What the engine says it generated, where it says so (D67).
    tokens_out: Optional[int] = None
    generate_ms: Optional[float] = None
    #: The workload it was for (None: the shared one), whether it ran on a lent host, and how
    #: many answers its host was serving when it was dispatched (D115).
    workload: Optional[str] = None
    borrowed: bool = False
    concurrency: Optional[int] = None
    #: Of `concurrency`, the answers of the same model (D118).
    model_concurrency: Optional[int] = None
    #: What it asked for, and the size of its body (D145).
    kind: Optional[str] = None
    request_bytes: Optional[int] = None
    #: A hosted API's answer (D166): the input charged for, and its cost in dollars.
    tokens_in: Optional[int] = None
    cost_usd: Optional[float] = None
    #: The named app key it came with (D193); None for the configured app key or a workload's key.
    app: Optional[str] = None
    #: Its options and the role and source that answered (S19, D201).
    priority: Optional[str] = None
    keep_on: Optional[str] = None
    route: Optional[str] = None
    #: The budget a hosted answer was paid from (S19); None: the workload's one budget.
    budget: Optional[str] = None
    #: What the answer cache made of it (D248): `hit`, `miss`, or None — not one it keeps.
    cache: Optional[str] = None
    #: Why an engine refused, in figures only (D261): `reason` is its code (`does_not_fit`).
    detail: Optional[str] = None
    #: A host was asked for the answer whole (True) or as a stream (False); None where none was
    #: asked (D321).
    whole: Optional[bool] = None
    #: What the app attributed it to (`X-GPM-Tag`, D370); None where it sent none.
    tag: Optional[str] = None
    #: The budget's limit that refused it, on a `hosted_budget_spent` refusal (D375).
    budget_limit: Optional[str] = None


class RequestLog:
    def __init__(self, database: Database):
        self.db = database

    def _insert(self, record: RequestRecord) -> None:
        self.db.execute(
            """
            INSERT INTO request_log (
                ts, request_id, session_id, host_id, worker_id, model_requested,
                model_served, runtime_class, queue_wait_ms, latency_ms, status_code,
                outcome, reason, tokens_out, generate_ms, workload, borrowed, concurrency, model_concurrency,
                kind, request_bytes, tokens_in, cost_usd, app, priority, keep_on, route, budget, cache, detail,
                whole, tag, budget_limit
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.ts,
                record.request_id,
                record.session_id,
                record.host_id,
                record.worker_id,
                record.model_requested,
                record.model_served,
                record.runtime_class,
                record.queue_wait_ms,
                record.latency_ms,
                record.status_code,
                record.outcome,
                record.reason,
                record.tokens_out,
                record.generate_ms,
                record.workload,
                int(record.borrowed),
                record.concurrency,
                record.model_concurrency,
                record.kind,
                record.request_bytes,
                record.tokens_in,
                record.cost_usd,
                record.app,
                record.priority,
                record.keep_on,
                record.route,
                record.budget,
                record.cache,
                record.detail,
                None if record.whole is None else int(record.whole),
                record.tag,
                record.budget_limit,
            ),
        )

    async def record(self, record: RequestRecord) -> None:
        """Write off the event loop: nothing blocking goes on the router's request path."""
        await asyncio.to_thread(self._insert, record)

    def rows(self, limit: int = 100) -> list[sqlite3.Row]:
        return self.db.query("SELECT * FROM request_log ORDER BY id DESC LIMIT ?", (limit,))

    def hosted_spend_of(self, workloads: list[str], since: float) -> float:
        """What these workloads spent on hosted APIs since a moment, in dollars (D165)."""
        if not workloads:
            return 0.0
        marks = ",".join("?" for _ in workloads)
        row = self.db.query(
            f"SELECT SUM(cost_usd) AS spent FROM request_log WHERE workload IN ({marks}) AND ts >= ?",
            (*workloads, since),
        )[0]
        return float(row["spent"] or 0.0)

    def hosted_spend_since(self, since: float) -> list[sqlite3.Row]:
        """Every hosted answer's cost since a moment, by workload (D166)."""
        return self.db.query(
            "SELECT workload, ts, cost_usd, budget FROM request_log WHERE cost_usd IS NOT NULL AND ts >= ?", (since,)
        )


# --- the host table (supervisor writes, router reads) ---


@dataclasses.dataclass(frozen=True)
class HostRow:
    host_id: str
    kind: str
    transport_type: str
    priority: int
    dial_url: str
    state: str
    workers: int
    capabilities: tuple[str, ...]
    #: logical name -> variants in preference order, each (tag, runtime_class, enforces_schema)
    variants: dict[str, tuple[tuple[str, str, Optional[bool]], ...]]
    resident: frozenset[str]
    available: frozenset[str] = frozenset()
    #: tag -> what it accepts besides text, where this host's engine says (D143).
    observed: dict[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    residency: str = "pinned"
    #: Which engine this machine runs (D93). Published so the router can refuse to send a
    #: request to a host whose engine does not serve the path it arrived on.
    engine: str = "ollama"
    lease_id: Optional[str] = None
    #: The builds held otherwise than `residency` says, by tag (D272).
    model_residency: dict[str, str] = dataclasses.field(default_factory=dict)
    provider_ref: Optional[dict[str, Any]] = None
    hourly_rate: Optional[float] = None
    last_error: Optional[str] = None
    updated_at: float = 0.0
    #: The workload this host serves (D115); None is the shared workload.
    workload: Optional[str] = None
    #: When an operator last said this hosted API's money is back (D164).
    funds_reset_at: Optional[float] = None
    #: Its balance reached $0 (D188): the supervisor's words, and since when.
    balance_out: Optional[str] = None
    balance_out_at: Optional[float] = None
    #: Bought for a workload's burst, not its base (S19): its answers are when_full's.
    burst: bool = False
    #: tag -> why that build is held back while its engine moves to a version that serves it, in
    #: the agent's words (D367).
    waiting: dict[str, str] = dataclasses.field(default_factory=dict)


def _waiting(raw: Optional[str]) -> dict[str, str]:
    """The builds held back and why (D367), as written — strings only, so a damaged row
    reads as none held back."""
    try:
        said = json.loads(raw or "{}")
    except ValueError:
        return {}
    if not isinstance(said, dict):
        return {}
    return {tag: words for tag, words in said.items() if isinstance(tag, str) and isinstance(words, str)}


def _model_residency(raw: Optional[str]) -> dict[str, str]:
    """The builds held otherwise than their host's residency says (D272), as written — only
    `pinned` and `on_demand`, so a damaged row reads as every build held as its host says."""
    try:
        said = json.loads(raw or "{}")
    except ValueError:
        return {}
    if not isinstance(said, dict):
        return {}
    return {str(tag): value for tag, value in said.items() if value in ("pinned", "on_demand")}


def _row_to_host(row: sqlite3.Row) -> HostRow:
    return HostRow(
        host_id=row["host_id"],
        kind=row["kind"],
        transport_type=row["transport_type"],
        priority=row["priority"],
        dial_url=row["dial_url"],
        state=row["state"],
        workers=row["workers"],
        capabilities=tuple(json.loads(row["capabilities"])),
        variants={
            name: tuple(tuple(v) for v in variants)
            for name, variants in json.loads(row["variants"]).items()
        },
        resident=frozenset(json.loads(row["resident"])),
        available=frozenset(json.loads(row["available"])),
        observed={tag: tuple(found) for tag, found in json.loads(row["observed"] or "{}").items()},
        residency=row["residency"],
        engine=row["engine"],
        lease_id=row["lease_id"],
        model_residency=_model_residency(row["model_residency"]),
        provider_ref=json.loads(row["provider_ref"]) if row["provider_ref"] else None,
        hourly_rate=row["hourly_rate"],
        last_error=row["last_error"],
        updated_at=row["updated_at"],
        workload=row["workload"],
        funds_reset_at=row["funds_reset_at"],
        balance_out=row["balance_out"],
        balance_out_at=row["balance_out_at"],
        burst=bool(row["burst"]),
        waiting=_waiting(row["waiting"]),
    )


class HostTable:
    def __init__(self, database: Database):
        self.db = database

    def publish(self, host: HostRow) -> None:
        self.db.execute(
            """
            INSERT INTO hosts (
                host_id, kind, transport_type, priority, dial_url, state, workers,
                capabilities, variants, resident, available, residency, engine, lease_id,
                provider_ref, hourly_rate, last_error, updated_at, workload, observed, burst, model_residency,
                waiting
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(host_id) DO UPDATE SET
                kind=excluded.kind, transport_type=excluded.transport_type,
                priority=excluded.priority, dial_url=excluded.dial_url,
                state=excluded.state, workers=excluded.workers,
                capabilities=excluded.capabilities, variants=excluded.variants,
                resident=excluded.resident, available=excluded.available,
                residency=excluded.residency, engine=excluded.engine,
                lease_id=excluded.lease_id,
                provider_ref=excluded.provider_ref, hourly_rate=excluded.hourly_rate,
                last_error=excluded.last_error, updated_at=excluded.updated_at,
                workload=excluded.workload, observed=excluded.observed, burst=excluded.burst,
                model_residency=excluded.model_residency, waiting=excluded.waiting
            """,
            (
                host.host_id,
                host.kind,
                host.transport_type,
                host.priority,
                host.dial_url,
                host.state,
                host.workers,
                json.dumps(list(host.capabilities)),
                json.dumps({name: [list(v) for v in vs] for name, vs in host.variants.items()}),
                json.dumps(sorted(host.resident)),
                json.dumps(sorted(host.available)),
                host.residency,
                host.engine,
                host.lease_id,
                json.dumps(host.provider_ref) if host.provider_ref is not None else None,
                host.hourly_rate,
                host.last_error,
                time.time(),
                host.workload,
                json.dumps({tag: sorted(found) for tag, found in sorted(host.observed.items())}),
                int(host.burst),
                json.dumps(dict(sorted(host.model_residency.items()))),
                json.dumps(dict(sorted(host.waiting.items()))),
            ),
        )

    def remove(self, host_id: str) -> None:
        self.db.execute("DELETE FROM hosts WHERE host_id = ?", (host_id,))

    def all(self) -> list[HostRow]:
        return [_row_to_host(row) for row in self.db.query("SELECT * FROM hosts")]

    def reset_funds(self, host_id: str) -> bool:
        """An operator says a hosted API's money is back (D164): the router reads it with the
        table and routes to the host again. False where no such host is published."""
        now = time.time()
        if not self.db.query("SELECT 1 FROM hosts WHERE host_id = ?", (host_id,)):
            return False
        self.db.execute("UPDATE hosts SET funds_reset_at = ?, updated_at = ? WHERE host_id = ?", (now, now, host_id))
        return True

    def mark_balance(self, host_id: str, words: Optional[str]) -> bool:
        """A hosted API's balance reached $0 (D188), with why — or, with None, no longer. The router
        reads it with the table. Kept as it is when unchanged, so its moment stays the first."""
        rows = self.db.query("SELECT balance_out FROM hosts WHERE host_id = ?", (host_id,))
        if not rows:
            return False
        if (rows[0]["balance_out"] is None) == (words is None):
            return True
        now = time.time()
        self.db.execute("UPDATE hosts SET balance_out = ?, balance_out_at = ?, updated_at = ? WHERE host_id = ?",
                        (words, now if words is not None else None, now, host_id))
        return True

    def revision(self) -> float:
        """The newest publish time — a cheap "has anything changed?" for the router."""
        rows = self.db.query("SELECT COUNT(*) AS n, MAX(updated_at) AS newest FROM hosts")
        row = rows[0]
        return float(row["newest"] or 0.0) + float(row["n"] or 0)


# --- per-host counters (router writes, supervisor reads) ---


@dataclasses.dataclass(frozen=True)
class CounterRow:
    host_id: str
    busy: int
    total: int
    requests_served: int
    failures: int
    last_request_at: Optional[float]
    #: Of `busy`, how many serve a borrowing workload (D115).
    borrowed: int = 0
    #: A hosted API its provider said is out of money (D164): what it said, and when.
    out_of_funds: Optional[str] = None
    out_of_funds_at: Optional[float] = None
    #: When the router wrote this row — read back only, never written from here: what tells the
    #: supervisor the router has looked at the host table since it changed (D306).
    updated_at: Optional[float] = None


class HostCounters:
    def __init__(self, database: Database):
        self.db = database

    def _write(self, counter: CounterRow) -> None:
        self.db.execute(
            """
            INSERT INTO host_counters (
                host_id, busy, total, requests_served, failures, last_request_at, updated_at, borrowed,
                out_of_funds, out_of_funds_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(host_id) DO UPDATE SET
                busy=excluded.busy, total=excluded.total,
                requests_served=excluded.requests_served, failures=excluded.failures,
                last_request_at=excluded.last_request_at, updated_at=excluded.updated_at,
                borrowed=excluded.borrowed, out_of_funds=excluded.out_of_funds,
                out_of_funds_at=excluded.out_of_funds_at
            """,
            (
                counter.host_id,
                counter.busy,
                counter.total,
                counter.requests_served,
                counter.failures,
                counter.last_request_at,
                time.time(),
                counter.borrowed,
                counter.out_of_funds,
                counter.out_of_funds_at,
            ),
        )

    async def publish(self, counters: list[CounterRow]) -> None:
        def write_all() -> None:
            for counter in counters:
                self._write(counter)

        await asyncio.to_thread(write_all)

    def all(self) -> dict[str, CounterRow]:
        rows = self.db.query("SELECT * FROM host_counters")
        return {
            row["host_id"]: CounterRow(
                host_id=row["host_id"],
                busy=row["busy"],
                total=row["total"],
                requests_served=row["requests_served"],
                failures=row["failures"],
                last_request_at=row["last_request_at"],
                borrowed=row["borrowed"],
                out_of_funds=row["out_of_funds"],
                out_of_funds_at=row["out_of_funds_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        }


# --- the supervisor's lock ---


class SupervisorBusy(Exception):
    """Another supervisor holds this pool."""


def _process_alive(pid: int) -> bool:
    """Exists, whoever owns it — asked of Windows itself there (`processes.alive`)."""
    from .processes import alive

    return alive(pid)


class SupervisorLock:
    """Exactly one supervisor per pool. A lock is stale — and may be taken — when its holder
    has stopped refreshing its heartbeat for `stale_after`, or sooner when the holder was a
    process on this host that no longer exists. A crash must not lock the pool out, and
    neither must a restart."""

    def __init__(self, database: Database, pool: str, owner: str, stale_after: float = 60.0):
        self.db = database
        self.pool = pool
        self.owner = owner
        self.stale_after = stale_after

    def _held_by_someone_else(self, row: Any) -> bool:
        if row["owner"] == self.owner:
            return False
        if time.time() - row["heartbeat"] >= self.stale_after:
            return False
        # The owner string is "<hostname>:<pid>:<nonce>"; a dead pid on this host is stale.
        holder_host = str(row["owner"]).split(":", 1)[0]
        if holder_host == socket.gethostname() and not _process_alive(int(row["pid"])):
            return False
        return True

    def acquire(self) -> None:
        now = time.time()
        rows = self.db.query("SELECT * FROM supervisor_lock WHERE pool = ?", (self.pool,))
        if rows and self._held_by_someone_else(rows[0]):
            row = rows[0]
            raise SupervisorBusy(
                f"another supervisor (pid {row['pid']}) holds pool {self.pool!r}"
            )
        self.db.execute(
            """
            INSERT INTO supervisor_lock (pool, owner, pid, heartbeat) VALUES (?, ?, ?, ?)
            ON CONFLICT(pool) DO UPDATE SET
                owner=excluded.owner, pid=excluded.pid, heartbeat=excluded.heartbeat
            """,
            (self.pool, self.owner, os.getpid(), now),
        )

    def beat(self) -> bool:
        """Refresh the heartbeat. False when the lock is no longer this supervisor's — another
        took it while this one was not beating — and this one must stop, not carry on beside it."""
        self.db.execute(
            "UPDATE supervisor_lock SET heartbeat = ? WHERE pool = ? AND owner = ?",
            (time.time(), self.pool, self.owner),
        )
        rows = self.db.query("SELECT owner FROM supervisor_lock WHERE pool = ?", (self.pool,))
        return bool(rows) and rows[0]["owner"] == self.owner

    def release(self) -> None:
        self.db.execute(
            "DELETE FROM supervisor_lock WHERE pool = ? AND owner = ?", (self.pool, self.owner)
        )
