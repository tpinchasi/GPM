"""gpm-mcp's settings and files (S28 §3, §8): the key's rules, refused at start naming the role and
never the key; the address; the folders read; files written without ever overwriting one."""

import os
import stat

import pytest
from gpm_mcp import files as files_module
from gpm_mcp.files import Files, picture_kind, recording_kind
from gpm_mcp.settings import Settings, SettingsError


def from_env(tmp_path, **env):
    return Settings.from_env({"GPM_API_KEY": "gpma_test", **env}, cwd=str(tmp_path), home=str(tmp_path / "home"))


@pytest.mark.parametrize("key, role", [("gpmx_testadmin", "the admin key"), ("gpmp_testprov", "a provisioning key"),
                                       ("gpmg_testagent", "an agent's key")])
def test_another_roles_key_is_refused_at_start_by_its_role_never_shown(tmp_path, key, role):
    with pytest.raises(SettingsError) as refused:
        from_env(tmp_path, GPM_API_KEY=key)
    assert role in str(refused.value) and key not in str(refused.value)


def test_an_app_key_a_named_app_key_and_a_workloads_key_are_taken_and_never_in_a_repr(tmp_path):
    # A workload's key too (D353): its workload decides the models and the best of them.
    for key in ("test-app-key", "gpma_test", "gpmw_testwork"):
        settings = from_env(tmp_path, GPM_API_KEY=key)
        assert settings.key == key and key not in repr(settings)


@pytest.mark.parametrize("env, says", [
    ({"GPM_API_KEY": ""}, "no key"),
    ({"GPM_API_KEY": "two words"}, "spaces"),
    ({"GPM_API_KEY_FILE": "/no/such/file"}, "GPM_API_KEY_FILE names no file"),
])
def test_a_missing_or_malformed_key_is_refused(tmp_path, env, says):
    with pytest.raises(SettingsError, match=says):
        Settings.from_env(env, cwd=str(tmp_path), home=str(tmp_path))


def test_the_key_may_come_from_an_owner_only_file_and_not_from_one_others_read(tmp_path):
    path = tmp_path / "key"
    path.write_text("gpma_fromfile\n")
    path.chmod(0o600)
    settings = Settings.from_env({"GPM_API_KEY_FILE": str(path)}, cwd=str(tmp_path), home=str(tmp_path))
    assert settings.key == "gpma_fromfile"
    with pytest.raises(SettingsError, match="set one of them"):
        Settings.from_env({"GPM_API_KEY_FILE": str(path), "GPM_API_KEY": "gpma_test"}, cwd=str(tmp_path),
                          home=str(tmp_path))
    if os.name == "posix":
        path.chmod(0o644)
        with pytest.raises(SettingsError, match="owner-only") as refused:
            Settings.from_env({"GPM_API_KEY_FILE": str(path)}, cwd=str(tmp_path), home=str(tmp_path))
        assert "gpma_fromfile" not in str(refused.value)
        path.chmod(0o600)
    path.write_text("gpmx_fromfile\n")
    with pytest.raises(SettingsError, match="the admin key") as refused:
        Settings.from_env({"GPM_API_KEY_FILE": str(path)}, cwd=str(tmp_path), home=str(tmp_path))
    assert "gpmx_fromfile" not in str(refused.value)


@pytest.mark.parametrize("url, ok", [
    ("http://127.0.0.1:8100", True), ("http://localhost:8100/v1", True), ("http://[::1]:8100", True),
    ("https://pool.example", True), ("http://pool.example", False), ("http://192.168.1.10:8100", False),
    ("ftp://pool.example", False), ("https://user:pass@pool.example", False), ("pool.example", False),
])
def test_plain_http_off_this_machine_is_refused(tmp_path, url, ok):
    if ok:
        assert not from_env(tmp_path, GPM_URL=url).url.endswith("/v1")
    else:
        with pytest.raises(SettingsError, match="GPM_URL"):
            from_env(tmp_path, GPM_URL=url)


def test_an_address_holding_a_credential_or_another_scheme_is_refused_without_repeating_it(tmp_path):
    for url in ("https://someone:not-a-password@pool.example", "ftp://not-a-password.example/"):
        with pytest.raises(SettingsError, match="GPM_URL") as refused:
            from_env(tmp_path, GPM_URL=url)
        assert "not-a-password" not in str(refused.value)


def test_an_output_folder_that_is_the_root_the_home_folder_or_holds_it_is_refused(tmp_path):
    home = tmp_path / "people" / "someone"
    home.mkdir(parents=True)
    for output in ("/", str(home), str(tmp_path / "people"), str(home) + "/"):
        with pytest.raises(SettingsError, match="GPM_MCP_OUTPUT"):
            Settings.from_env({"GPM_API_KEY": "gpma_test", "GPM_MCP_OUTPUT": output}, cwd="/", home=str(home))
    inside = Settings.from_env({"GPM_API_KEY": "gpma_test", "GPM_MCP_OUTPUT": str(home / "out")}, cwd="/",
                               home=str(home))
    assert str(inside.output).endswith("out")


@pytest.mark.parametrize("name, value", [("GPM_MCP_MAX_FILE_MB", "lots"), ("GPM_MCP_MAX_WAIT_S", "-1"),
                                         ("GPM_MCP_INLINE_PICTURE_KB", "nan"), ("GPM_MCP_KEEP_ON", "anywhere")])
def test_a_setting_out_of_its_bounds_stops_the_server_naming_it(tmp_path, name, value):
    with pytest.raises(SettingsError, match=name):
        from_env(tmp_path, **{name: value})


def test_the_folders_named_or_else_the_start_folder_never_the_root_or_home(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    named = Settings.from_env({"GPM_API_KEY": "gpma_test", "GPM_MCP_FOLDERS": f"{a}{os.pathsep}{b}"},
                              cwd="/", home=str(home))
    assert named.folders == (a.resolve(), b.resolve())
    started = Settings.from_env({"GPM_API_KEY": "gpma_test"}, cwd=str(a), home=str(home))
    assert started.folders == (a.resolve(),)
    for cwd, word in (("/", "root"), (str(home), "home folder")):
        neither = Settings.from_env({"GPM_API_KEY": "gpma_test"}, cwd=cwd, home=str(home))
        assert neither.folders == () and word in neither.no_folders_because
    with pytest.raises(SettingsError, match="not a folder"):
        Settings.from_env({"GPM_API_KEY": "gpma_test", "GPM_MCP_FOLDERS": str(tmp_path / "none")}, cwd="/",
                          home=str(home))
    with pytest.raises(SettingsError, match="whole path"):
        Settings.from_env({"GPM_API_KEY": "gpma_test", "GPM_MCP_FOLDERS": "relative/one"}, cwd="/", home=str(home))
    default = Settings.from_env({"GPM_API_KEY": "gpma_test"}, cwd=str(a), home=str(home))
    assert default.output == home / "gpm-output" and default.max_wait_s == 600 and default.inline_picture_bytes == 1024 * 1024
    assert default.max_file_bytes == 24 * 1024 * 1024


def test_a_file_written_never_overwrites_one(tmp_path, monkeypatch):
    monkeypatch.setattr(files_module.time, "strftime", lambda fmt: "20261211-153012")
    settings = from_env(tmp_path, GPM_MCP_OUTPUT=str(tmp_path / "out" / "pictures"))
    files = Files(settings)
    (tmp_path / "out" / "pictures").mkdir(parents=True)
    (tmp_path / "out" / "pictures" / "picture-20261211-153012-1.png").write_bytes(b"kept")
    written = files.write("picture", b"new", ".png")
    assert written.name == "picture-20261211-153012-2.png" and written.read_bytes() == b"new"
    assert (tmp_path / "out" / "pictures" / "picture-20261211-153012-1.png").read_bytes() == b"kept"
    if os.name == "posix":
        assert stat.S_IMODE(written.stat().st_mode) == 0o600


def test_kinds_are_read_from_first_bytes_alone():
    assert picture_kind(b"\x89PNG\r\n\x1a\n...") == "image/png"
    assert picture_kind(b"\xff\xd8\xff\xe0...") == "image/jpeg"
    assert picture_kind(b"RIFF\0\0\0\0WEBPVP8 ") == "image/webp"
    assert picture_kind(b"GIF89a") is None and picture_kind(b"-----BEGIN OPENSSH PRIVATE KEY-----") is None
    assert recording_kind(b"RIFF\0\0\0\0WAVEfmt ") == "audio/wav"
    assert recording_kind(b"fLaC") == "audio/flac" and recording_kind(b"ID3\x04") == "audio/mpeg"
    assert recording_kind(b"OggS") == "audio/ogg" and recording_kind(b"\x1a\x45\xdf\xa3") == "audio/webm"
    assert recording_kind(b"\0\0\0\x20ftypM4A ") == "audio/mp4"
    assert recording_kind(b"RIFF\0\0\0\0WEBPVP8 ") is None and recording_kind(b"#!/bin/sh") is None
