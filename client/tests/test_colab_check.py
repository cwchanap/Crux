from __future__ import annotations

import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from crux_client import cli, colab_check
from crux_client.colab_api import Allocation, ColabError, open_colab_api


@pytest.fixture()
def checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Mock, Mock]:
    json_path = tmp_path / "desktop-oauth.json"
    json_path.write_text("{}", encoding="utf-8")
    api = Mock()
    api.eligible_runtime_spec.return_value = {
        "variant": "VARIANT_GPU",
        "accelerator": "T4",
        "shape": "SHAPE_STANDARD",
    }
    api.release.return_value = True
    monkeypatch.setattr(colab_check, "find_spec", lambda _: object())
    monkeypatch.setattr(colab_check, "open_colab_api", Mock(return_value=nullcontext(api)))
    probe = Mock()
    monkeypatch.setitem(
        sys.modules, "crux_client.colab_jupyter", SimpleNamespace(probe_jupyter=probe)
    )
    return json_path, api, probe


@pytest.mark.parametrize("command", ["auth", "check"])
def test_colab_help_leaves_optional_imports_unloaded(command: str) -> None:
    code = """
import sys
sys.path.insert(0, sys.argv[1])
from crux_client.cli import main
try:
    main(["colab", sys.argv[2], "--help"])
except SystemExit as error:
    assert error.code == 0
else:
    raise AssertionError("argparse should exit after help")
optional = {"google_auth_oauthlib", "httpx", "websockets", "crux_client.colab_api", "crux_client.colab_check"}
assert not optional & set(sys.modules)
"""
    source_root = Path(cli.__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(source_root), command],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--oauth-client" in result.stdout
    if command == "auth":
        assert "--no-browser" in result.stdout


def test_colab_check_rejects_missing_client_json_before_allocating(
    checkpoint: tuple[Path, Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    json_path, _, probe = checkpoint
    json_path.unlink()
    monkeypatch.setattr(colab_check, "open_colab_api", open_colab_api)

    assert cli.main(["colab", "check", "--oauth-client", str(json_path)]) == 1

    assert "Google Desktop OAuth client JSON does not exist" in capsys.readouterr().err
    probe.assert_not_called()


def test_colab_check_rejects_missing_extra_before_opening_api(
    checkpoint: tuple[Path, Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    json_path, api, _ = checkpoint
    monkeypatch.setattr(colab_check, "find_spec", lambda _: None)

    assert cli.main(["colab", "check", "--oauth-client", str(json_path)]) == 1

    assert "./client[colab]" in capsys.readouterr().err
    api.eligible_runtime_spec.assert_not_called()


def test_colab_check_runs_jupyter_and_confirms_owned_runtime_cleanup(
    checkpoint: tuple[Path, Mock, Mock],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    json_path, api, probe = checkpoint
    credential_cache = tmp_path / "google-credential.json"
    connection = object()
    refreshed_connection = object()
    api.connection_info.return_value = refreshed_connection

    def allocate(allocation: Allocation) -> object:
        progress = capsys.readouterr().out
        assert allocation.runtime_name in progress
        assert str(allocation.request_id) in progress
        allocation.operation_name = "operations/create-crux-test"
        return connection

    def check_jupyter(initial_connection, *, refresh_connection):
        assert initial_connection is connection
        api.release.assert_not_called()
        assert refresh_connection() is refreshed_connection

    api.allocate.side_effect = allocate
    probe.side_effect = check_jupyter
    assert (
        cli.main(
            [
                "colab",
                "check",
                "--oauth-client",
                str(json_path),
                "--credentials",
                str(credential_cache),
            ]
        )
        == 0
    )

    colab_check.open_colab_api.assert_called_once_with(json_path, credential_cache)
    probe.assert_called_once()
    allocation = api.allocate.call_args.args[0]
    api.connection_info.assert_called_once_with(allocation)
    assert api.release.call_args.args[0] is allocation
    progress = capsys.readouterr().out
    assert "operations/create-crux-test" in progress
    assert "Verified Jupyter execution and password input." in progress
    assert f"Confirmed cleanup for {allocation.runtime_name}" in progress


def test_colab_check_stops_when_the_t4_spec_is_ineligible(
    checkpoint: tuple[Path, Mock, Mock], capsys: pytest.CaptureFixture[str]
) -> None:
    json_path, api, probe = checkpoint
    api.eligible_runtime_spec.side_effect = ColabError("T4 standard memory is unavailable")

    assert cli.main(["colab", "check", "--oauth-client", str(json_path)]) == 1

    assert "T4 standard memory is unavailable" in capsys.readouterr().err
    api.allocate.assert_not_called()
    probe.assert_not_called()
    api.release.assert_not_called()


def test_colab_check_does_not_claim_cleanup_after_create_conflict(
    checkpoint: tuple[Path, Mock, Mock], capsys: pytest.CaptureFixture[str]
) -> None:
    json_path, api, probe = checkpoint
    api.allocate.side_effect = ColabError("Colab reported that the runtime ID already exists")
    api.release.return_value = False

    assert cli.main(["colab", "check", "--oauth-client", str(json_path)]) == 1

    progress = capsys.readouterr()
    assert "Confirmed cleanup" not in progress.out
    assert "runtime ID already exists" in progress.err
    probe.assert_not_called()


@pytest.mark.parametrize("stage", ["allocation", "jupyter"])
def test_colab_check_releases_owned_runtime_after_interrupt(
    checkpoint: tuple[Path, Mock, Mock], stage: str, capsys: pytest.CaptureFixture[str]
) -> None:
    json_path, api, probe = checkpoint
    interrupted = api.allocate if stage == "allocation" else probe
    interrupted.side_effect = KeyboardInterrupt

    assert cli.main(["colab", "check", "--oauth-client", str(json_path)]) == 130

    api.release.assert_called_once_with(api.allocate.call_args.args[0])
    progress = capsys.readouterr()
    assert "Confirmed cleanup" in progress.out
    assert "cancelled" in progress.err


@pytest.mark.parametrize("probe_fails", [False, True])
def test_colab_check_reports_unconfirmed_cleanup(
    checkpoint: tuple[Path, Mock, Mock], probe_fails: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    json_path, api, probe = checkpoint
    if probe_fails:
        probe.side_effect = RuntimeError("Jupyter check failed")
    api.release.side_effect = ColabError("Could not confirm cleanup for runtimes/crux-test")

    assert cli.main(["colab", "check", "--oauth-client", str(json_path)]) == 1

    progress = capsys.readouterr()
    assert "Confirmed cleanup" not in progress.out
    assert "Could not confirm cleanup for runtimes/crux-test" in progress.err
    assert ("Jupyter check failed" in progress.err) is probe_fails
