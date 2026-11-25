"""A key works from the moment the control API answers with it (found in the live check of S19).

The router reads workloads' keys from the database on a poll; a key made between two polls was
refused `401` until the next one — up to `host_table_poll_s`, 2 s by default. An app that uses
its key at once, as the console's code samples do, was refused. Now a key the router does not
know makes it look again before refusing, at most every `CATCH_UP_S`. Nothing here spends."""

import time

import httpx
from fakes.harness import EngineSpec, pool_harness
from gpm_server.router import registry as registry_module
from gpm_server.serving_plan import compile_policy, parse_serve
from gpm_server.workload_store import Workload, WorkloadStore

MODEL = "m1"


def ask(pool, key):
    return httpx.post(f"{pool.url}/v1/chat/completions", timeout=30, headers={"Authorization": f"Bearer {key}"},
                      json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "stream": False})


def test_a_workload_key_works_the_moment_it_is_made_and_unknown_keys_cost_little(monkeypatch):
    # The router's own poll is a minute here: only the look on an unknown key can find the key.
    with pool_harness([EngineSpec(id="laptop", resident={MODEL}, workers=2)], model_set=[MODEL],
                      pool_settings={"host_table_poll_s": 60}) as pool:
        pool.reprobe()
        store = WorkloadStore(pool.database)
        now = time.time()
        store.create(Workload(
            name="night", model=MODEL, builds={MODEL: MODEL}, latency_s=20, parallel=2, kind="roi",
            lease_id="lease-night", state="preparing", workers_per_host=0, hosts_at_start=0,
            plan={"may_borrow": True}, created_at=now, updated_at=now,
            policy=compile_policy(parse_serve({"until_ready": ["shared"]})),
        ))
        _, key = store.mint_key("night")
        answer = ask(pool, key)
        assert answer.status_code == 200, answer.text
        assert pool.wait_for_log(1)[-1]["workload"] == "night", "known as its workload's at once"

        looks = []
        registry = pool.state.registry
        original = registry.refresh_workloads

        async def counted():
            looks.append(time.monotonic())
            return await original()

        monkeypatch.setattr(registry, "refresh_workloads", counted)
        started = time.monotonic()
        refused = [ask(pool, f"gpmx_nothing_{n}").status_code for n in range(20)]
        took = time.monotonic() - started
        assert refused == [401] * 20
        assert len(looks) <= took / registry_module.CATCH_UP_S + 1, "keys that reach nothing cost a few looks a second"
