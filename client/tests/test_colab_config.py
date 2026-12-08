from __future__ import annotations

import json
from pathlib import Path

import pytest
from crux_client.colab_api import ColabError, resolve_desktop_config

CLIENT_ID = "dummy.apps.googleusercontent.com"
SECRET_PLACEHOLDER = "dummy-http-secret-placeholder"


@pytest.fixture
def desktop_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLAB_OAUTH_CLIENT_ID", CLIENT_ID)
    monkeypatch.setenv("COLAB_OAUTH_CLIENT_SECRET", SECRET_PLACEHOLDER)


@pytest.mark.usefixtures("desktop_environment")
def test_colab_resolves_desktop_oauth_environment_without_writing_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)

    assert resolve_desktop_config() == {
        "installed": {
            "client_id": CLIENT_ID,
            "client_secret": SECRET_PLACEHOLDER,
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
        }
    }
    assert not list(tmp_path.iterdir())
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("missing", ["COLAB_OAUTH_CLIENT_ID", "COLAB_OAUTH_CLIENT_SECRET"])
@pytest.mark.usefixtures("desktop_environment")
def test_colab_requires_both_desktop_oauth_environment_settings(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    monkeypatch.delenv(missing)
    with pytest.raises(
        ColabError, match="COLAB_OAUTH_CLIENT_ID.+COLAB_OAUTH_CLIENT_SECRET"
    ) as error:
        resolve_desktop_config()
    assert CLIENT_ID not in str(error.value)
    assert SECRET_PLACEHOLDER not in str(error.value)


@pytest.mark.usefixtures("desktop_environment")
def test_oauth_json_wins_over_the_environment(tmp_path: Path) -> None:
    path = tmp_path / "desktop.json"
    file_config = {
        "installed": {
            "client_id": "test-file.apps.googleusercontent.com",
            "client_secret": "test-file-secret",
            "auth_uri": "https://accounts.google.com/o/oauth2/v2/auth",
            "token_uri": "https://accounts.google.com/o/oauth2/token",
        }
    }
    path.write_text(json.dumps(file_config), encoding="utf-8")
    assert resolve_desktop_config(path) == file_config


def test_colab_rejects_a_mixed_desktop_and_web_oauth_config(tmp_path: Path) -> None:
    path = tmp_path / "mixed.json"
    installed = {
        "client_id": CLIENT_ID,
        "client_secret": SECRET_PLACEHOLDER,
        "auth_uri": "https://accounts.google.com/o/oauth2/v2/auth",
        "token_uri": "https://oauth2.googleapis.com/token",
    }
    path.write_text(json.dumps({"installed": installed, "web": installed}), encoding="utf-8")

    with pytest.raises(ColabError, match="Google Desktop OAuth client JSON"):
        resolve_desktop_config(path)


@pytest.mark.parametrize("file_contents", [None, '{"web": {}}'])
@pytest.mark.usefixtures("desktop_environment")
def test_missing_or_invalid_oauth_json_does_not_fall_back_to_environment(
    tmp_path: Path, file_contents: str | None
) -> None:
    path = tmp_path / "desktop.json"
    if file_contents is not None:
        path.write_text(file_contents, encoding="utf-8")
    with pytest.raises(ColabError, match="Google Desktop OAuth client JSON") as error:
        resolve_desktop_config(path)
    if file_contents is None:
        assert f"does not exist at {path}" in str(error.value)
