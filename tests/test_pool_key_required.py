"""A provider that puts no account key on its machines is not rented from without the pool's own
key (D210; docs/spec/plugin-interfaces.md, providers.md §1).

Found in live checks 10 and 12: every pod a provider started refused the pool's SSH connection,
billed while it waited out the start limit and was destroyed as never answering — until
`rented.ssh_key` was set. Against the fake provider; nothing here rents or spends.
"""

import dataclasses

import httpx
import pytest
from gpm_server.db import Database
from gpm_server.ledger import EventLog, LeaseStore, SpendLedger
from gpm_server.providers import FakeProvider, ProviderCapabilities, presentation
from gpm_server.providers.runpod import RunPodProvider
from gpm_server.providers.vast import VastProvider
from gpm_server.providers.verda import VerdaProvider
from gpm_server.supervisor.renting import Fleet
from test_provider_credentials import AUTH, pool  # noqa: F401 - the fixture
from test_renting import make_config, open_lease


def keyless(provider: FakeProvider) -> FakeProvider:
    provider.capabilities = dataclasses.replace(provider.capabilities, needs_pool_ssh_key=True)
    return provider


def a_key(tmp_path, with_public_half: bool = True) -> str:
    private = tmp_path / "pool_key"
    private.write_text("not a real key\n")
    if with_public_half:
        (tmp_path / "pool_key.pub").write_text("ssh-ed25519 AAAAnotarealkey pool\n")
    return str(private)


def a_fleet(tmp_path, **rented) -> Fleet:
    database = Database(tmp_path / "gpm.sqlite3")
    config = make_config(**rented)
    return Fleet(config, config.rented, keyless(FakeProvider()), LeaseStore(database), EventLog(database),
                 SpendLedger(database))


def test_the_provider_that_was_seen_doing_it_declares_it_and_the_others_do_not():
    assert RunPodProvider.capabilities.needs_pool_ssh_key
    assert not VastProvider.capabilities.needs_pool_ssh_key
    assert not VerdaProvider.capabilities.needs_pool_ssh_key
    assert not ProviderCapabilities().needs_pool_ssh_key, "a plug-in that says nothing keeps today's behaviour"


async def test_without_the_pools_key_its_market_is_not_asked_and_nothing_is_rented(tmp_path):
    fleet = a_fleet(tmp_path)
    open_lease(fleet)
    await fleet.pass_once(ready_workers_higher_tiers=1, idle_seconds={})

    assert fleet.hosts == {}
    assert "search_offers" not in fleet.provider.calls and "create" not in fleet.provider.calls
    said = fleet.searching[fleet.connection].error
    assert "rented.ssh_key is not set" in said and "D210" in said
    assert fleet.last_offer_error == said, "said as the reason nothing was found, not as an empty market"


async def test_a_key_without_its_public_half_beside_it_is_no_key(tmp_path):
    fleet = a_fleet(tmp_path, ssh_key=a_key(tmp_path, with_public_half=False))
    open_lease(fleet)
    await fleet.pass_once(ready_workers_higher_tiers=1, idle_seconds={})

    assert fleet.hosts == {}
    assert ".pub is not there" in fleet.searching[fleet.connection].error


async def test_with_the_pools_key_it_rents_and_the_machine_is_given_that_key(tmp_path):
    fleet = a_fleet(tmp_path, ssh_key=a_key(tmp_path))
    open_lease(fleet)
    await fleet.pass_once(ready_workers_higher_tiers=1, idle_seconds={})

    assert len(fleet.hosts) == 1 and "create" in fleet.provider.calls
    assert fleet.searching[fleet.connection].error is None
    instance = next(iter(fleet.provider.instances.values()))
    assert "AAAAnotarealkey" in instance.spec.onstart


async def test_an_offer_found_before_the_key_went_missing_is_not_rented(tmp_path):
    fleet = a_fleet(tmp_path, ssh_key=a_key(tmp_path))
    offers = await fleet._offers()
    assert offers
    (tmp_path / "pool_key.pub").unlink()
    open_lease(fleet)
    # The pass would search again; the guard at create is what holds an offer already in hand.
    fleet._offers = _answering(offers)
    await fleet.pass_once(ready_workers_higher_tiers=1, idle_seconds={})

    assert fleet.hosts == {} and "create" not in fleet.provider.calls
    assert ".pub is not there" in (fleet.last_refusal or "")


def _answering(offers):
    async def offers_in_hand(*args, **kwargs):
        return list(offers)
    return offers_in_hand


# --- the file ---


def _install_keyless_plugin(monkeypatch, supervisor=None, market=None):
    """A plug-in `nokeys` that declares it, listed as the framework's own; where a pool is given,
    a connection to it is built declaring it too, as the real plug-in would be."""
    import gpm_server.supervisor.connections as connections

    if supervisor is not None:
        supervisor.accounts.factory = lambda type_name, settings: (
            keyless(market.twin()) if type_name == "nokeys" else market.twin())

    cls = type("NoKeys", (FakeProvider,), {"capabilities": ProviderCapabilities(needs_pool_ssh_key=True)})
    listed = {**connections.installed_plugins(),
              "nokeys": {"package": "gpm-server", "version": "test", "loaded": True, **presentation(cls, "nokeys")}}
    monkeypatch.setattr(connections, "installed_plugins", lambda: listed)


OLD_SHAPE = "provider: fake   # the old shape: the console's first save rewrites it"


def _with_connection(text: str, enabled: bool = True, ssh_key: str | None = None) -> str:
    connection = "{ type: nokeys }" if enabled else "{ type: nokeys, enabled: false }"
    added = f"providers:\n    fake: {{ type: fake }}\n    nokeys: {connection}"
    if ssh_key is not None:
        added += f"\n  ssh_key: {ssh_key}"
    return text.replace(OLD_SHAPE, added)


@pytest.mark.parametrize("ssh_key", [None, "missing-public-half"])
def test_a_file_enabling_such_a_connection_without_the_pools_key_is_refused_however_it_arrives(
        pool, monkeypatch, tmp_path, ssh_key):  # noqa: F811
    supervisor, market, base, path, database = pool
    _install_keyless_plugin(monkeypatch, supervisor, market)
    plain, version = supervisor.store.read()
    key = a_key(tmp_path, with_public_half=False) if ssh_key else None
    adding = _with_connection(plain, ssh_key=key)

    # A raw save.
    raw = httpx.put(f"{base}/pool/config", headers=AUTH, json={"text": adding, "version": version})
    assert raw.status_code == 409 and raw.json()["error"] == "change_refused", raw.text
    assert "rented.ssh_key" in raw.json()["detail"] and "nokeys" in raw.json()["detail"]
    assert "nokeys" not in path.read_text(), "nothing written"

    # An edit the supervisor follows.
    path.write_text(adding)
    supervisor.reload_config()
    assert "nokeys" not in supervisor.config.rented.providers, "the running configuration is kept"
    refused = [e for e in supervisor.events.recent(20) if e["kind"] == "config_refused"]
    assert refused and "rented.ssh_key" in refused[0]["summary"]
    path.write_text(plain)


def test_with_the_pools_key_or_the_connection_off_the_file_is_taken(pool, monkeypatch, tmp_path):  # noqa: F811
    supervisor, market, base, path, database = pool
    _install_keyless_plugin(monkeypatch, supervisor, market)
    plain, version = supervisor.store.read()

    off = httpx.put(f"{base}/pool/config", headers=AUTH, json={"text": _with_connection(plain, enabled=False),
                                                               "version": version})
    assert off.status_code == 200, off.text

    _, version = supervisor.store.read()
    keyed = _with_connection(plain, ssh_key=a_key(tmp_path))
    on = httpx.put(f"{base}/pool/config", headers=AUTH, json={"text": keyed, "version": version})
    assert on.status_code == 200, on.text
    assert "nokeys" in supervisor.config.rented.enabled_connections


async def test_a_private_key_that_is_not_there_is_no_key_either(tmp_path):
    key = a_key(tmp_path)
    (tmp_path / "pool_key").unlink()
    fleet = a_fleet(tmp_path, ssh_key=key)
    open_lease(fleet)
    await fleet.pass_once(ready_workers_higher_tiers=1, idle_seconds={})

    assert fleet.hosts == {}
    assert "is not there to sign in with" in fleet.searching[fleet.connection].error


def test_adding_such_an_account_from_the_console_is_refused_and_its_preview_says_so(pool, monkeypatch):  # noqa: F811
    """Found by review: the Providers screen's preview said the account would be rented from, and
    saving it was refused."""
    import gpm_server.supervisor.connections as connections
    import gpm_server.supervisor.providers_api as providers_api

    supervisor, market, base, path, database = pool
    _install_keyless_plugin(monkeypatch, supervisor, market)
    monkeypatch.setattr(providers_api, "installed_plugins", connections.installed_plugins)
    asked = {"name": "rp", "type": "nokeys", "credential_env": "NOT_SET_ENV"}

    preview = httpx.post(f"{base}/pool/providers", headers=AUTH, json={**asked, "plan_only": True})
    assert preview.status_code == 200, preview.text
    refused = [c for c in preview.json()["changes"] if c["refused"]]
    assert refused and "rented.ssh_key" in refused[0]["refused"]

    saved = httpx.post(f"{base}/pool/providers", headers=AUTH, json=asked)
    assert saved.status_code == 409 and saved.json()["error"] == "change_refused", saved.text
    assert "rp:" not in path.read_text()


def test_a_rollback_to_a_file_that_would_leave_it_unreachable_is_refused(pool, monkeypatch, tmp_path):  # noqa: F811
    supervisor, market, base, path, database = pool
    _install_keyless_plugin(monkeypatch, supervisor, market)
    plain, version = supervisor.store.read()
    keyed = _with_connection(plain, ssh_key=a_key(tmp_path))
    assert httpx.put(f"{base}/pool/config", headers=AUTH, json={"text": keyed, "version": version}).status_code == 200
    # The key goes, then a rollback to the version that names it — whose key is no longer there.
    (tmp_path / "pool_key.pub").unlink()
    _, version = supervisor.store.read()
    assert httpx.put(f"{base}/pool/config", headers=AUTH, json={"text": plain, "version": version}).status_code == 200
    back = httpx.post(f"{base}/pool/config/rollback", headers=AUTH,
                      json={"version": next(v["version"] for v in supervisor.store.history()
                                            if "nokeys" in (supervisor.store.text_of(v["version"]) or ""))})
    assert back.status_code == 409 and back.json()["error"] == "change_refused", back.text


def test_a_pool_already_unreachable_there_still_takes_every_other_edit(pool, monkeypatch):  # noqa: F811
    """Found by review: refusing the whole file, a pool started without the key could not even
    lower a ceiling. Only a change that makes a connection unreachable is refused; meanwhile it
    rents nothing there."""
    supervisor, market, base, path, database = pool
    _install_keyless_plugin(monkeypatch, supervisor, market)
    plain, _ = supervisor.store.read()
    started = _with_connection(plain)
    path.write_text(started)
    supervisor.apply_config(supervisor.store.parse(started))
    assert supervisor.fleet.unreachable("nokeys"), "it rents nothing there"

    _, version = supervisor.store.read()
    lower = started.replace("max_all_in_hourly: 0.60", "max_all_in_hourly: 0.50")
    assert lower != started
    taken = httpx.put(f"{base}/pool/config", headers=AUTH, json={"text": lower, "version": version})
    assert taken.status_code == 200, taken.text
