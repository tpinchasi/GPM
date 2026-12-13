"""A certificate given when the pool starts, and clients that trust a private CA (D368).

Every certificate and key here is made by the test, in its own temporary directory: nothing is
read from or written to the repository, and no network is used beyond this machine's loopback.
"""

import argparse
import asyncio
import datetime
import ipaddress
import logging
import os
import sys
import textwrap
import time
import types

import httpx
import pytest
import uvicorn
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from fakes.harness import unused_port
from gpm_client import (
    AsyncPoolClient,
    PoolClient,
    PoolUnavailable,
    RetryPolicy,
    WorkloadProvisioner,
)
from gpm_server import cli, processes, tls
from gpm_server.config import ConfigError, load_config
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from test_console import client, console  # noqa: F401, F811 - the fixture

PASSWORD = "not-a-real-password"


def _name(text):
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, text)])


def make_certificate(directory, stem="server", days=30, password=None, ca=None):
    """A certificate for 127.0.0.1 signed by a throwaway CA (made here unless given), and its key.
    Returns (ca certificate path, certificate path, key path, (ca, ca key))."""
    directory.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc)
    if ca is None:
        ca_key = ec.generate_private_key(ec.SECP256R1())
        ca_cert = (x509.CertificateBuilder().subject_name(_name("test CA")).issuer_name(_name("test CA"))
                   .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
                   .not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=60))
                   .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
                   .add_extension(x509.KeyUsage(digital_signature=False, key_cert_sign=True, crl_sign=True,
                                                content_commitment=False, key_encipherment=False,
                                                data_encipherment=False, key_agreement=False,
                                                encipher_only=False, decipher_only=False), critical=True)
                   .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
                   .sign(ca_key, hashes.SHA256()))
        ca = (ca_cert, ca_key)
    ca_cert, ca_key = ca
    key = ec.generate_private_key(ec.SECP256R1())
    end = now + datetime.timedelta(days=days)
    cert = (x509.CertificateBuilder().subject_name(_name("127.0.0.1")).issuer_name(ca_cert.subject)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(min(now - datetime.timedelta(days=2), end - datetime.timedelta(days=1)))
            .not_valid_after(end)
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
                           critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
            .sign(ca_key, hashes.SHA256()))
    ca_path = directory / "ca.pem"
    ca_path.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    cert_path, key_path = directory / f"{stem}.pem", directory / f"{stem}.key"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    encryption = (serialization.BestAvailableEncryption(password.encode()) if password
                  else serialization.NoEncryption())
    key_path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, encryption))
    return ca_path, cert_path, key_path, ca


def pool_file(tmp_path, listen="{host: 127.0.0.1, port: 8080}", control="{host: 127.0.0.1, port: 8081}"):
    path = tmp_path / "pool.yaml"
    path.write_text(textwrap.dedent(f"""
        pool: {{name: tls, model_set: [m1]}}
        auth: {{app_keys: ["gpmx_app_example"]}}
        hosts:
          - {{id: local-1, kind: local, workers: 1, transport: {{type: http, base_url: "http://127.0.0.1:1"}}}}
        request_log: {tmp_path / 'gpm.sqlite3'}
        listen: {listen}
        control: {control}
    """))
    return path


def startup_args(*argv):
    parser = argparse.ArgumentParser()
    tls.add_arguments(parser)
    return parser.parse_args(list(argv))


def start(argv=(), environ=None):
    startup = tls.resolve(startup_args(*argv), environ or {})
    tls.set_startup(startup)
    return startup


# --- precedence: flag, then environment, then the file ---

def test_a_flag_outranks_the_environment_which_outranks_the_file(tmp_path):
    path = pool_file(tmp_path, listen="{host: 127.0.0.1, port: 8080, tls_certfile: file.pem, tls_keyfile: file.key}")
    assert load_config(path).listen.tls_certfile == "file.pem"
    env = {"GPM_TLS_CERTFILE": "env.pem", "GPM_TLS_KEYFILE": "env.key"}
    start(environ=env)
    config = load_config(path)
    assert (config.listen.tls_certfile, config.listen.tls_keyfile) == ("env.pem", "env.key")
    assert tls.sources(config)["listen"] == {"tls_certfile": "environment", "tls_keyfile": "environment"}
    start(["--tls-certfile", "flag.pem", "--tls-keyfile", "flag.key"], env)
    config = load_config(path)
    assert (config.listen.tls_certfile, config.listen.tls_keyfile) == ("flag.pem", "flag.key")
    # One certificate for both listeners by default.
    assert (config.control.tls_certfile, config.control.tls_keyfile) == ("flag.pem", "flag.key")
    assert tls.sources(config) == {"listen": {"tls_certfile": "flag", "tls_keyfile": "flag"},
                                   "control": {"tls_certfile": "flag", "tls_keyfile": "flag"}}
    tls.set_startup(None)
    assert tls.sources(load_config(path)) == {"listen": {"tls_certfile": "file", "tls_keyfile": "file"}}


def test_the_control_api_may_be_given_its_own_certificate(tmp_path):
    path = pool_file(tmp_path)
    start(["--tls-certfile", "both.pem", "--tls-keyfile", "both.key",
           "--control-tls-certfile", "ctl.pem", "--control-tls-keyfile", "ctl.key"])
    config = load_config(path)
    assert config.listen.tls_certfile == "both.pem" and config.control.tls_certfile == "ctl.pem"
    # By layer first: a flag for both outranks the control API's own in the environment.
    start(["--tls-certfile", "both.pem", "--tls-keyfile", "both.key"],
          {"GPM_CONTROL_TLS_CERTFILE": "env-ctl.pem", "GPM_CONTROL_TLS_KEYFILE": "env-ctl.key"})
    assert load_config(path).control.tls_certfile == "both.pem"


def test_a_certificate_and_its_key_are_given_together(tmp_path):
    with pytest.raises(ConfigError, match="--tls-certfile was given without --tls-keyfile"):
        start(["--tls-certfile", "a.pem"])
    with pytest.raises(ConfigError, match="GPM_CONTROL_TLS_KEYFILE was given without GPM_CONTROL_TLS_CERTFILE"):
        start(environ={"GPM_CONTROL_TLS_KEYFILE": "a.key"})


def test_the_files_password_never_unlocks_a_key_given_at_startup(tmp_path):
    path = pool_file(tmp_path, listen="{host: 127.0.0.1, port: 8080, tls_certfile: f.pem, tls_keyfile: f.key, "
                                      "tls_keyfile_password_file: f.pass}")
    start(["--tls-certfile", "s.pem", "--tls-keyfile", "s.key"])
    assert load_config(path).listen.tls_keyfile_password_file is None
    # ...but a password file given at startup unlocks the file's key.
    tls.set_startup(None)
    start(environ={"GPM_TLS_KEYFILE_PASSWORD_FILE": "env.pass"})
    config = load_config(path)
    assert config.listen.tls_certfile == "f.pem" and config.listen.tls_keyfile_password_file == "env.pass"
    assert tls.sources(config)["listen"]["tls_keyfile_password_file"] == "environment"


# --- the same rules for what was given at startup ---

def test_off_loopback_without_tls_is_still_refused_and_startup_tls_lets_it_load(tmp_path):
    path = pool_file(tmp_path, listen="{host: 0.0.0.0, port: 8443}")
    with pytest.raises(ConfigError, match="requires TLS.*--tls-certfile"):
        load_config(path)
    start(["--tls-certfile", "c.pem", "--tls-keyfile", "c.key"])
    config = load_config(path)
    assert config.listen.tls_certfile == "c.pem"
    # A control API off loopback is refused alike, and let load alike.
    tls.set_startup(None)
    path = pool_file(tmp_path, control="{host: 0.0.0.0, port: 8444}")
    with pytest.raises(ConfigError, match="control API off loopback requires TLS"):
        load_config(path)
    start(environ={"GPM_CONTROL_TLS_CERTFILE": "c.pem", "GPM_CONTROL_TLS_KEYFILE": "c.key"})
    assert load_config(path).control.tls_certfile == "c.pem"


def test_a_client_ca_still_needs_tls(tmp_path):
    path = pool_file(tmp_path, listen="{host: 127.0.0.1, port: 8080, client_ca_certfile: ca.pem}")
    with pytest.raises(ConfigError, match="client_ca_certfile needs TLS"):
        load_config(path)
    start(["--tls-certfile", "c.pem", "--tls-keyfile", "c.key"])
    assert load_config(path).listen.client_ca_certfile == "ca.pem"


def test_a_password_file_needs_a_key(tmp_path):
    with pytest.raises(ConfigError, match="tls_keyfile_password_file is the password of a key"):
        load_config(pool_file(tmp_path, control="{host: 127.0.0.1, port: 8081, tls_keyfile_password_file: p}"))


def test_the_router_links_to_itself_with_https_when_tls_was_given_at_startup(tmp_path):
    path = pool_file(tmp_path, listen="{host: 127.0.0.1, port: 8100}", control="{host: 127.0.0.1, port: 8101}")
    assert load_config(path).try_models().router_url.startswith("http://")
    start(["--tls-certfile", "c.pem", "--tls-keyfile", "c.key"])
    trying = load_config(path).try_models()
    assert trying.router_url == "https://127.0.0.1:8100"
    assert all(origin.startswith("https://") for origin in trying.console_origins)


def test_the_settings_view_says_where_each_tls_setting_came_from(console):  # noqa: F811
    supervisor, url, config_path, _ = console
    with client(url) as http:
        assert http.get("/pool/config").json()["tls_sources"] == {}
        start(["--tls-certfile", "c.pem", "--tls-keyfile", "c.key"])
        text = config_path.read_text()
        checked = http.post("/pool/config/validate", json={"text": text}).json()
        assert checked["ok"] and checked["tls_sources"]["control"] == {"tls_certfile": "flag", "tls_keyfile": "flag"}
        # A candidate moving the router off loopback loads, as the startup certificate covers it.
        moved = text + "\nlisten: {host: 0.0.0.0, port: 8443}\n"
        assert http.post("/pool/config/validate", json={"text": moved}).json()["ok"]
        tls.set_startup(None)
        assert not http.post("/pool/config/validate", json={"text": moved}).json()["ok"]


# --- the supervisor `gpm serve` starts gets the same ---

def test_the_supervisor_beside_the_router_is_started_with_the_same_flags(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(processes, "pool_command", lambda *args: seen.append(args) or [sys.executable, "-c", "pass"])
    monkeypatch.setattr(cli, "RESTART_FIRST_S", 3600.0)
    startup = start(["--tls-certfile", "c.pem", "--tls-keyfile", "c.key", "--tls-keyfile-password-file", "p"],
                    {"GPM_CONTROL_TLS_CERTFILE": "e.pem", "GPM_CONTROL_TLS_KEYFILE": "e.key"})
    config = types.SimpleNamespace(request_log=str(tmp_path / "requests.sqlite3"))
    cli._supervisor_child(config, str(tmp_path / "pool.yaml"), "info", startup.flags).stop()
    args = seen[0]
    assert args[-2:] == ("--exit-with", str(os.getpid()))
    flags = [word for word in args if word.startswith("--tls") or word.startswith("--control-tls")]
    assert flags == ["--tls-certfile=c.pem", "--tls-keyfile=c.key", "--tls-keyfile-password-file=p"], \
        "paths alone, the password's file and never the password; the environment is inherited, not copied"
    # The supervisor, reading the flags it is given and the environment it inherits, has the same.
    again = tls.resolve(startup_args(*flags), {"GPM_CONTROL_TLS_CERTFILE": "e.pem", "GPM_CONTROL_TLS_KEYFILE": "e.key"})
    assert again.values == startup.values


def test_the_forwarder_and_key_commands_load_a_file_that_needs_the_startup_certificate(tmp_path, monkeypatch):
    path = pool_file(tmp_path, listen="{host: 0.0.0.0, port: 8443}")
    keys = tmp_path / "admin.keys"
    path.write_text(path.read_text().replace("auth: {", f"auth: {{admin_keys_file: {keys}, "))
    assert cli.main(["key", "list", "--role", "admin", "-c", str(path)]) == 2, "refused without TLS"
    assert cli.main(["key", "list", "--role", "admin", "-c", str(path),
                     "--tls-certfile=c.pem", "--tls-keyfile=c.key"]) == 0
    # The forwarder the supervisor starts is given the supervisor's startup flags.
    seen = []
    monkeypatch.setattr(processes, "pool_command", lambda *args: seen.append(args) or [sys.executable, "-c", "pass"])
    from gpm_server.supervisor.service import Supervisor

    start(["--tls-certfile", "c.pem", "--tls-keyfile", "c.key"])
    fake = types.SimpleNamespace(config_path=path, config=types.SimpleNamespace(request_log=str(tmp_path / "x.sqlite3")),
                                 events=types.SimpleNamespace(record=lambda *a, **k: None))
    Supervisor._spawn_forwarder(fake)
    assert seen[0][-2:] == ("--tls-certfile=c.pem", "--tls-keyfile=c.key")


def test_a_startup_password_file_is_taken_from_the_most_specific_scope_then_layer(tmp_path):
    def password(section, argv=(), environ=None):
        return tls.resolve(startup_args(*argv), environ or {}).values[section]["tls_keyfile_password_file"][0]

    # A pair from the environment, its password file by flag: a service unit's usual shape.
    assert password("listen", ["--tls-keyfile-password-file", "/pw"],
                    {"GPM_TLS_CERTFILE": "c", "GPM_TLS_KEYFILE": "k"}) == "/pw"
    # The control API's own password file is its own, whoever gave the pair.
    assert password("control", ["--tls-certfile", "c", "--tls-keyfile", "k",
                                "--control-tls-keyfile-password-file", "/cpw"]) == "/cpw"
    assert password("listen", ["--tls-certfile", "c", "--tls-keyfile", "k",
                               "--control-tls-keyfile-password-file", "/cpw"]) is None
    # Both listeners' password file serves a control key given no password of its own.
    assert password("control", ["--control-tls-certfile", "c", "--control-tls-keyfile", "k"],
                    {"GPM_TLS_KEYFILE_PASSWORD_FILE": "/pw"}) == "/pw"


def test_a_home_relative_path_is_served_as_it_was_checked(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    _, cert, key, _ = make_certificate(tmp_path / "certs")
    config = load_config(pool_file(tmp_path, listen="{host: 127.0.0.1, port: 8080, tls_certfile: ~/certs/server.pem, "
                                                     "tls_keyfile: ~/certs/server.key}"))
    assert tls.check_config(config, ("listen",)) == []
    options = cli.listener_options(config)
    assert (options["ssl_certfile"], options["ssl_keyfile"]) == (str(cert), str(key))


def test_a_password_file_that_is_not_text_is_said_without_quoting_it(tmp_path):
    binary = tmp_path / "p"
    binary.write_bytes(b"\xff\xfe secret")
    with pytest.raises(ConfigError) as refused:
        tls.read_password(str(binary))
    assert str(refused.value).endswith("is not UTF-8 text") and "xff" not in str(refused.value)


def test_serve_refuses_a_certificate_that_cannot_serve_before_starting_anything(tmp_path, monkeypatch, capsys):
    started = []
    monkeypatch.setattr(cli, "_supervisor_child", lambda *a, **k: started.append(a))
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: started.append("bound"))
    path = pool_file(tmp_path)
    code = cli.main(["serve", "-c", str(path), "--tls-certfile", str(tmp_path / "missing.pem"),
                     "--tls-keyfile", str(tmp_path / "missing.key")])
    assert code == 2 and started == []
    assert "the router's TLS certificate file" in capsys.readouterr().err


# --- the check before binding ---

def test_a_good_pair_passes_and_is_served(tmp_path):
    _, cert, key, _ = make_certificate(tmp_path)
    assert tls.check("listen", str(cert), str(key), None) == []


def test_a_missing_file_is_said(tmp_path):
    _, cert, _, _ = make_certificate(tmp_path)
    with pytest.raises(ConfigError, match=r"the router's TLS key file .*nope.key cannot be read"):
        tls.check("listen", str(cert), str(tmp_path / "nope.key"), None)
    with pytest.raises(ConfigError, match=r"the control API's TLS certificate file .*nope.pem cannot be read"):
        tls.check("control", str(tmp_path / "nope.pem"), str(cert), None)


def test_a_key_that_does_not_match_its_certificate_is_said(tmp_path):
    _, cert, _, _ = make_certificate(tmp_path / "one")
    _, _, other_key, _ = make_certificate(tmp_path / "two")
    with pytest.raises(ConfigError, match="does not belong to the certificate"):
        tls.check("listen", str(cert), str(other_key), None)


def test_an_encrypted_key_needs_its_password_file_and_the_right_password(tmp_path):
    _, cert, key, _ = make_certificate(tmp_path, password=PASSWORD)
    with pytest.raises(ConfigError, match="is encrypted: name a file holding its password with --tls-keyfile-password-file"):
        tls.check("listen", str(cert), str(key), None)
    wrong = tmp_path / "wrong.pass"
    wrong.write_text("something-else\n")
    with pytest.raises(ConfigError, match="does not open with the password in .*wrong.pass: a wrong password") as refused:
        tls.check("listen", str(cert), str(key), str(wrong))
    assert "something-else" not in str(refused.value)
    right = tmp_path / "right.pass"
    right.write_text(PASSWORD + "\n")
    assert tls.check("control", str(cert), str(key), str(right)) == []
    empty = tmp_path / "empty.pass"
    empty.write_text("\n")
    with pytest.raises(ConfigError, match="is empty"):
        tls.check("listen", str(cert), str(key), str(empty))


def test_a_password_for_a_key_that_is_not_encrypted_is_unused(tmp_path):
    _, cert, key, _ = make_certificate(tmp_path)
    password = tmp_path / "p"
    password.write_text("unused")
    assert tls.check("listen", str(cert), str(key), str(password)) == []


def test_a_certificate_ending_soon_or_ended_is_warned_of_with_its_date(tmp_path, caplog):
    _, soon, soon_key, _ = make_certificate(tmp_path / "soon", days=5)
    with caplog.at_level(logging.WARNING, logger="gpm"):
        warned = tls.check("listen", str(soon), str(soon_key), None)
    assert len(warned) == 1 and "expires on" in warned[0]
    assert "in 4 day(s)" in warned[0] or "in 5 day(s)" in warned[0]
    end = x509.load_pem_x509_certificate(soon.read_bytes()).not_valid_after_utc
    assert f"{end:%Y-%m-%d}" in warned[0] and warned[0] in caplog.text
    _, ended, ended_key, _ = make_certificate(tmp_path / "ended", days=-1)
    warned = tls.check("control", str(ended), str(ended_key), None, warn=False)
    assert len(warned) == 1 and "expired on" in warned[0], "warned of, never refused"
    _, fine, fine_key, _ = make_certificate(tmp_path / "fine", days=15)
    assert tls.check("listen", str(fine), str(fine_key), None) == []


def test_the_password_is_never_logged_nor_on_a_command_line(tmp_path, monkeypatch, caplog, capsys):
    _, cert, key, _ = make_certificate(tmp_path, password=PASSWORD, days=3)
    password = tmp_path / "key.pass"
    password.write_text(PASSWORD)
    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: seen.update(options))
    monkeypatch.setattr(cli, "_supervisor_child", lambda *a, **k: None)
    with caplog.at_level(logging.DEBUG):
        code = cli.main(["serve", "-c", str(pool_file(tmp_path)), "--router-only", "--log-level", "debug",
                         "--tls-certfile", str(cert), "--tls-keyfile", str(key),
                         "--tls-keyfile-password-file", str(password)])
    assert code == 0
    assert seen["ssl_keyfile_password"] == PASSWORD, "uvicorn is handed the password, read from its file"
    assert seen["ssl_certfile"] == str(cert)
    said = caplog.text + "".join(capsys.readouterr())
    assert "expires on" in said and PASSWORD not in said
    assert "PRIVATE KEY" not in said


# --- clients that trust a private CA ---

@pytest.fixture
def https_pool(tmp_path):
    """A stand-in for a pool's status on HTTPS, on a free loopback port, with a throwaway CA."""
    ca, cert, key, _ = make_certificate(tmp_path / "pool")

    async def status(request):
        return JSONResponse({"model_set": ["m1"], "said_by": "stand-in"})

    port = unused_port()
    server = uvicorn.Server(uvicorn.Config(Starlette(routes=[Route("/pool/status", status)]), host="127.0.0.1",
                                           port=port, ssl_certfile=str(cert), ssl_keyfile=str(key),
                                           log_level="warning"))
    loop = asyncio.new_event_loop()
    import threading

    thread = threading.Thread(target=loop.run_until_complete, args=(server.serve(),), daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "the stand-in did not start"
        time.sleep(0.01)
    yield types.SimpleNamespace(url=f"https://127.0.0.1:{port}", ca=ca, tmp_path=tmp_path)
    server.should_exit = True
    thread.join(timeout=10)


QUICK = RetryPolicy(max_wait_s=30.0)


def test_pool_client_trusts_a_ca_file_given_to_it(https_pool):
    with PoolClient(https_pool.url, api_key="gpmx_app_example", verify=str(https_pool.ca)) as pool:
        assert pool.status()["said_by"] == "stand-in"


def test_pool_client_trusts_the_ca_file_the_environment_names(https_pool, monkeypatch):
    monkeypatch.setenv("GPM_CA_FILE", str(https_pool.ca))
    with PoolClient(https_pool.url, api_key="gpmx_app_example") as pool:
        assert pool.status()["said_by"] == "stand-in"

    async def asynchronously():
        client = AsyncPoolClient(https_pool.url, api_key="gpmx_app_example")
        try:
            return await client.status()
        finally:
            await client.aclose()

    assert asyncio.run(asynchronously())["said_by"] == "stand-in"


def test_an_untrusted_certificate_is_said_at_once_never_waited_for(https_pool):
    other_ca, _, _, _ = make_certificate(https_pool.tmp_path / "other")
    began = time.monotonic()
    with PoolClient(https_pool.url, api_key="gpmx_app_example", verify=str(other_ca), retry_policy=QUICK) as pool:
        with pytest.raises(PoolUnavailable) as refused:
            pool.status()
    assert refused.value.reason == "certificate_untrusted" and "GPM_CA_FILE" in str(refused.value)
    assert time.monotonic() - began < 10, "no wait makes a certificate trusted"


def test_checking_the_certificate_cannot_be_turned_off():
    with pytest.raises(ValueError, match="always checked"):
        PoolClient("https://127.0.0.1:1", api_key="k", verify=False)
    with pytest.raises(ValueError, match="always checked"):
        AsyncPoolClient("https://127.0.0.1:1", api_key="k", verify=False)
    with pytest.raises(ValueError, match="always checked"):
        WorkloadProvisioner("https://127.0.0.1:1", "gpmp_example", verify=False)
    with pytest.raises(ValueError, match="a transport given"):
        PoolClient("https://127.0.0.1:1", api_key="k", verify="ca.pem", transport=httpx.HTTPTransport())


def test_the_cli_trusts_a_ca_file_by_flag_or_environment(https_pool, monkeypatch, capsys):
    monkeypatch.setenv("GPM_API_KEY", "gpmx_app_example")
    assert cli.main(["status", "--url", https_pool.url, "--ca-file", str(https_pool.ca)]) == 0
    assert "stand-in" in capsys.readouterr().out
    monkeypatch.setenv("GPM_CA_FILE", str(https_pool.ca))
    assert cli.main(["status", "--url", https_pool.url]) == 0
    monkeypatch.setenv("GPM_ADMIN_KEY", "gpmx_admin_example")
    # A control verb takes the same: here it reaches the stand-in, which has no such path.
    assert cli.main(["account", "--url", https_pool.url]) == 1
    assert "could not reach" not in capsys.readouterr().err
    monkeypatch.delenv("GPM_CA_FILE")
    assert cli.main(["account", "--url", https_pool.url]) == 1
    assert "could not reach the control API" in capsys.readouterr().err
    assert cli.main(["account", "--url", https_pool.url, "--ca-file", str(https_pool.tmp_path / "none.pem")]) == 2
    assert "cannot be read as PEM certificates" in capsys.readouterr().err
