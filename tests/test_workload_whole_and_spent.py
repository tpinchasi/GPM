"""A program's workload is made whole or not at all, and says what it has spent (D397).

Against the fake provider and fake engines: nothing here needs a cloud account or spends.
"""

import hashlib
import secrets
import sqlite3
import time

import httpx
import pytest
from gpm_server.db import Database
from gpm_server.ledger import LeaseStore, SpendLedger
from gpm_server.providers.base import ProviderCapabilities
from gpm_server.workload_store import Volume
from test_provisioning import (
    BIG,
    SPEC,
    answer_now,
    ask,
    grant,
    provisioner,
    refresh,
    stop_answering,
)
from test_provisioning import pool as pool_of_programs

pool = pool_of_programs  # the fixture, by the name the tests ask for

# --- whole, or not at all ---


class Killed(BaseException):
    """The supervisor stopped here: nothing in the pool catches it, as nothing catches a kill."""


#: Everything a create writes, in order, by where it is written.
STEPS = {
    "its row": lambda s: (s.workloads.store, "create"),
    "its lease": lambda s: (s.leases, "open"),
    "its end": lambda s: (s.workloads.store, "set_ends_at"),
    "its key": lambda s: (s.workloads.store, "add_key_hash"),
    "its event": lambda s: (s.workloads, "_created_event"),
    "its answer": lambda s: (s.provisioning.store, "answer"),
}


def break_step(monkeypatch, pool, step, error, after=True):
    """The next call of this step writes (`after`) and then fails; every one after it works."""
    owner, name = STEPS[step](pool.supervisor)
    real, left = getattr(owner, name), [1]

    def broken(*args, **kwargs):
        if not left:
            return real(*args, **kwargs)
        left.clear()
        if after:
            real(*args, **kwargs)
        raise error

    monkeypatch.setattr(owner, name, broken)


def send_create(pool, key, **change):
    """A create recorded by the router and answered by nobody yet: (its request, its key's hash)."""
    refresh(pool)
    key_hash = hashlib.sha256(("gpmw_" + secrets.token_hex(32)).encode()).hexdigest()
    with httpx.Client(base_url=pool.url, headers={"Authorization": f"Bearer {key}"}) as http:
        sent = http.post("/pool/provisioning/requests",
                         json={"kind": "create", "key_hash": key_hash, "model": BIG, **SPEC, **change})
    assert sent.status_code == 202, sent.text
    return sent.json()["request_id"], key_hash


def made(pool):
    count = {t: pool.database.query(f"SELECT COUNT(*) AS n FROM {t}")[0]["n"]
             for t in ("workloads", "leases", "workload_keys")}
    return count, len(pool.supervisor.fleet.provider.instances)


@pytest.mark.parametrize("step", STEPS)
def test_a_create_that_fails_at_any_step_leaves_nothing_and_rents_nothing(pool, monkeypatch, step):
    key = grant(pool)
    stop_answering(pool)
    request_id, key_hash = send_create(pool, key)
    break_step(monkeypatch, pool, step, sqlite3.OperationalError("disk I/O error"))
    answer_now(pool)
    answered = pool.supervisor.provisioning.store.get_request(request_id)
    assert answered.state == "refused"
    if step != "its row":  # said in words of its own, as a name taken is
        assert answered.answer["detail"] == ("could not be answered: OperationalError; nothing was made and nothing "
                                             "is rented for it")
    pool.reprobe()
    assert made(pool) == ({"workloads": 0, "leases": 0, "workload_keys": 0}, 0)
    assert not [e for e in pool.supervisor.events.recent(50) if e["kind"] == "workload_created"]
    # The refusal held nothing: the next one is made, and is the only one.
    again, _ = send_create(pool, key)
    answer_now(pool)
    assert pool.supervisor.provisioning.store.get_request(again).state == "done"
    assert made(pool)[0] == {"workloads": 1, "leases": 1, "workload_keys": 1}


@pytest.mark.parametrize("step", STEPS)
def test_a_create_cut_off_by_a_kill_is_made_once_by_the_next_supervisor(pool, monkeypatch, step):
    key = grant(pool, max_open=1)
    stop_answering(pool)
    request_id, key_hash = send_create(pool, key)
    break_step(monkeypatch, pool, step, Killed())
    with pytest.raises(Killed):
        answer_now(pool)
    store = pool.supervisor.provisioning.store
    assert store.get_request(request_id).state == "pending"
    assert made(pool) == ({"workloads": 0, "leases": 0, "workload_keys": 0}, 0)
    answer_now(pool)
    answered = store.get_request(request_id)
    assert answered.state == "done", answered.answer
    assert answered.workload == pool.supervisor.workloads.store.workload_of_key_hash(key_hash)
    assert made(pool)[0] == {"workloads": 1, "leases": 1, "workload_keys": 1}


def test_nothing_that_fails_once_it_stands_has_its_program_told_it_was_refused(pool, monkeypatch):
    """The answer is written with the workload: whatever the supervisor does next, it is the answer."""
    key = grant(pool)
    stop_answering(pool)
    request_id, key_hash = send_create(pool, key)
    create = pool.supervisor.workloads.create

    async def made_and_cut_off(*args, **kwargs):
        await create(*args, **kwargs)
        raise Killed()

    monkeypatch.setattr(pool.supervisor.workloads, "create", made_and_cut_off)
    with pytest.raises(Killed):
        answer_now(pool)
    answered = pool.supervisor.provisioning.store.get_request(request_id)
    assert answered.state == "done"
    assert answered.answer["workload"] == pool.supervisor.workloads.store.workload_of_key_hash(key_hash)


def test_a_certificate_that_cannot_be_signed_leaves_nothing(pool):
    from gpm_server.supervisor.workloads import WorkloadRefused, WorkloadRequest
    from gpm_server.workload_store import ModelTarget

    class BrokenCA:
        public_key_of = staticmethod(lambda csr: None)

        def sign(self, *args):
            raise OSError("the key file is gone")

    req = WorkloadRequest.of("signed", [ModelTarget(BIG, 30.0, 2)], 1, max_spend=2.0)
    with pytest.raises(WorkloadRefused, match="could not be signed: OSError"):
        pool.loop.run(pool.supervisor.workloads.create(req, csr="a request", ca=BrokenCA()))
    pool.reprobe()
    assert made(pool) == ({"workloads": 0, "leases": 0, "workload_keys": 0}, 0)


def test_a_name_whose_lease_was_refused_is_free_again(pool):
    from gpm_server.supervisor.workloads import WorkloadRefused, WorkloadRequest
    from gpm_server.workload_store import ModelTarget

    fleet, workloads = pool.supervisor.fleet, pool.supervisor.workloads
    req = WorkloadRequest.of("nightly", [ModelTarget(BIG, 30.0, 2)], 1, max_spend=2.0)
    open_lease = fleet.open_lease
    fleet.open_lease = lambda **kwargs: open_lease(**{**kwargs, "max_spend": -1})
    with pytest.raises(WorkloadRefused, match="above zero"):
        pool.loop.run(workloads.create(req))
    fleet.open_lease = open_lease
    assert workloads.store.get("nightly") is None
    pool.loop.run(workloads.create(req))
    assert workloads.get("nightly").state == "preparing"


# --- the database's transactions ---


@pytest.fixture
def db(tmp_path):
    database = Database(tmp_path / "gpm.sqlite3")
    database.execute("CREATE TABLE t (x INTEGER UNIQUE)")
    yield database
    database.close()


def rows(db):
    """As another process reads them: only what was committed."""
    other = sqlite3.connect(db.path)
    try:
        return [r[0] for r in other.execute("SELECT x FROM t ORDER BY x")]
    finally:
        other.close()


def test_what_a_transaction_calls_is_part_of_it(db):
    with db.transaction():
        db.execute("INSERT INTO t VALUES (1)")
        with db.transaction() as conn:
            conn.execute("INSERT INTO t VALUES (2)")
        assert len(db.query("SELECT x FROM t")) == 2, "read inside it"
        assert rows(db) == [], "and nowhere else yet"
    assert rows(db) == [1, 2]
    with pytest.raises(RuntimeError), db.transaction():
        db.execute("INSERT INTO t VALUES (3)")
        raise RuntimeError
    db.execute("INSERT INTO t VALUES (4)")
    assert rows(db) == [1, 2, 4], "undone, and not written by the statement after it"


def test_a_refused_statement_leaves_no_transaction_open(db):
    db.execute("INSERT INTO t VALUES (1)")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("INSERT INTO t VALUES (1)")
    with db.transaction():
        db.execute("INSERT INTO t VALUES (2)")
    assert rows(db) == [1, 2]


def test_a_commit_that_fails_writes_nothing_later(db):
    class FullDisk:
        def __init__(self, conn):
            self.conn = conn

        def __getattr__(self, name):
            return getattr(self.conn, name)

        def commit(self):
            raise sqlite3.OperationalError("database or disk is full")

    real = db._conn
    for write in ("transaction", "execute"):
        db._conn = FullDisk(real)
        with pytest.raises(sqlite3.OperationalError):
            if write == "transaction":
                with db.transaction():
                    db.execute("INSERT INTO t VALUES (1)")
            else:
                db.execute("INSERT INTO t VALUES (1)")
        db._conn = real
        db.execute("INSERT INTO t VALUES (2) ON CONFLICT DO NOTHING")
        assert rows(db) == [2], write


# --- what it has spent ---


def status(pool, key, name):
    refresh(pool)
    with httpx.Client(base_url=pool.url, headers={"Authorization": f"Bearer {key}"}) as http:
        answer = http.get(f"/pool/provisioning/workloads/{name}")
    assert answer.status_code == 200, answer.text
    return answer.json()


def spending(pool, key, name):
    said = status(pool, key, name)
    return said["max_spend"], said["spent_usd"], said["spent_final"]


@pytest.mark.timeout(120)
def test_a_workload_says_its_cap_what_it_spent_and_when_that_is_final(pool):
    fleet = pool.supervisor.fleet
    provider = fleet.provider
    provider.capabilities = ProviderCapabilities(interruptible=True, self_terminate=True, reports_charges=True)
    provider.charges_posted_after_s = 3600.0  # posted some time after the machine is gone
    fleet.charges_after_release_every_s = 0
    key = grant(pool)
    side = provisioner(pool, key)
    w = side.workload(BIG, **SPEC)
    assert spending(pool, key, w.name) == (2.0, 0.0, False), "nothing rented yet"
    for _ in range(40):
        pool.reprobe()
        if fleet.hosts_of(w.name):
            break
    host, = fleet.hosts_of(w.name)
    host.created_at -= 1800
    provider.instances[host.instance.instance_id].created_at = host.created_at
    pool.reprobe()
    lease = pool.supervisor.leases.get(pool.supervisor.workloads.get(w.name).lease_id)
    _, running, final = spending(pool, key, w.name)
    assert running == round(fleet.lease_spend(lease)[0], 4) > 0.05 and final is False
    pool.loop.run(_extend(pool, w.name))
    assert spending(pool, key, w.name)[0] == 3.5, "the cap as it stands now"

    w.end()
    for _ in range(60):
        pool.reprobe()
        if pool.supervisor.workloads.get(w.name).state == "ended":
            break
        time.sleep(0.05)
    assert pool.supervisor.workloads.get(w.name).state == "ended" and not fleet.hosts_of(w.name)
    cap, spent, final = spending(pool, key, w.name)
    assert (cap, final) == (3.5, False) and spent >= running, "over, and its machine's charge still to come"

    # What the provider posts is what it cost, where that is higher; then nothing more is asked.
    provider.charges_posted_after_s = 0.0
    provider.posted_charges_final = True
    provider.ended[host.instance.instance_id] = (0.75, time.time())
    pool.loop.run(_read_late(fleet))
    assert spending(pool, key, w.name) == (3.5, 0.75, True)
    assert pool.supervisor.provisioning.usage("evals")["committed_today"] == 0.75, "what its day counts"
    with side:
        assert w.spending() == {"max_spend": 3.5, "spent_usd": 0.75, "spent_final": True}


async def _extend(pool, name):
    pool.supervisor.workloads.extend(name, max_spend=3.5, confirm=True)


async def _read_late(fleet):
    await fleet.read_charges_after_release()


def test_time_up_is_not_yet_final(pool):
    """The router says `ending` from the clock alone; its machines are still the supervisor's to release."""
    key = grant(pool)
    w = ask(pool, key)
    stop_answering(pool)
    pool.database.execute("UPDATE workloads SET ends_at = ?, updated_at = ? WHERE name = ?",
                          (time.time() - 5, time.time(), w.name))
    said = status(pool, key, w.name)
    assert said["state"] == "ending" and said["spent_final"] is False


def test_what_was_spent_is_the_figure_caps_are_held_to(tmp_path):
    db = Database(tmp_path / "gpm.sqlite3")
    spend = SpendLedger(db)
    lease = LeaseStore(db).open(workers=1, max_hours=1, max_spend=5, allow_rent=True).lease_id
    for host, source, amount in [
        ("a", "estimate", 0.1), ("a", "estimate", 0.4), ("a", "reported", 0.3),   # running totals: the newest
        ("b", "estimate", 0.2), ("b", "reported", 0.5),                           # the higher of the two
        ("volume:v", "estimate", 0.05),
    ]:
        spend.record(lease_id=lease, host_id=host, source=source, amount=amount)
    spend.record(lease_id="another", host_id="a", source="estimate", amount=9.0)
    assert spend.spent_on(lease) == (pytest.approx(0.95), True)
    assert spend.spent_on("lease-with-nothing") == (0.0, True)
    db.close()


@pytest.mark.parametrize("left", ["a machine", "a charge", "a volume"])
def test_nothing_is_settled_while_something_of_its_lease_is_open(tmp_path, left):
    db = Database(tmp_path / "gpm.sqlite3")
    spend = SpendLedger(db)
    if left == "a machine":
        db.execute("INSERT INTO hosts (host_id, kind, transport_type, priority, dial_url, state, workers, capabilities, "
                   "variants, resident, lease_id, updated_at) VALUES ('h', 'rented', 'direct', 1, '', 'draining', 1, "
                   "'[]', '{}', '[]', 'L', 0)")
        close = "DELETE FROM hosts"
    elif left == "a charge":
        spend.await_charges(connection="c", instance_id="i", label=None, machine_id=None, host_id="h", lease_id="L",
                            released_at=1.0)
        close = "DELETE FROM charges_awaited"
    else:
        from gpm_server.workload_store import WorkloadStore

        WorkloadStore(db).add_volume(Volume("v", "w", "m", 10.0, 0.01, "L", 1.0))
        close = "UPDATE workload_volumes SET deleted_at = 2"
    assert spend.spent_on("L")[1] is False
    assert spend.spent_on("another")[1] is True
    db.execute(close)
    assert spend.spent_on("L")[1] is True
    db.close()
