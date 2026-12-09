import hashlib
import io
import json
import subprocess
import sys
import tarfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np
import pytest

from src.transcribe import preflight, spleeter_worker


def test_spleeter_checkpoint_manifest_matches_evidence():
    manifest = json.loads(preflight._SPLEETER_MANIFEST.read_bytes())
    provenance = manifest["provenance"]
    archive = preflight._ROOT / provenance["evidence_archive"]
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == provenance["evidence_archive_sha256"]
    with ZipFile(archive) as evidence:
        member = evidence.read(provenance["evidence_member"])
    assert hashlib.sha256(member).hexdigest() == provenance["evidence_member_sha256"]
    assert manifest["model_files"] == json.loads(member)["model_files"]


def test_missing_token_fails_before_subprocesses_or_model_preparation(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(preflight, "run_logged_process", unexpected_call)
    monkeypatch.setattr(preflight, "prepare_muscriptor_checkpoint", unexpected_call)

    with pytest.raises(
        preflight.RuntimePreflightError, match="Missing MuScriptor and Spleeter.*HF_TOKEN"
    ):
        prepare(tmp_path)


def test_incomplete_spleeter_cache_requires_repair_before_gpu(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "private")
    monkeypatch.setattr(preflight, "run_logged_process", unexpected_call)
    monkeypatch.setattr(preflight, "prepare_muscriptor_checkpoint", unexpected_call)
    (tmp_path / "cache/spleeter/4stems").mkdir(parents=True)

    with pytest.raises(
        preflight.RuntimePreflightError, match="inventory is incomplete.*Move the.*spleeter"
    ):
        prepare(tmp_path)


def test_tensorflow_gpu_failure_stops_before_downloads(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "private")
    monkeypatch.setattr(preflight, "prepare_muscriptor_checkpoint", unexpected_call)
    captured = []

    def run(argv, **kwargs):
        assert "HF_TOKEN" not in kwargs["env"]
        assert "private" not in " ".join(argv)
        captured.append(argv)
        if argv[-1] == "probe":
            raise subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(preflight, "run_logged_process", run)
    with pytest.raises(
        preflight.RuntimePreflightError, match="Spleeter TensorFlow CUDA preflight failed"
    ):
        prepare(tmp_path)
    assert len(captured) == 2
    assert "import torch" in captured[0][-2]
    assert captured[0][-1] == "cuda"


@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_cold_cache_publication_then_token_free_reuse(tmp_path, monkeypatch, device):
    monkeypatch.setenv("HF_TOKEN", "private")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("MODEL_PATH", raising=False)
    manifest = json.loads(preflight._SPLEETER_MANIFEST.read_bytes())
    for item in manifest["model_files"]:
        item["sha256"] = hashlib.sha256(item["name"].encode()).hexdigest()
    manifest_path = tmp_path / "checkpoint.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(preflight, "_SPLEETER_MANIFEST", manifest_path)
    calls = []

    def prepare_checkpoint(lock, path, *, download):
        assert lock.device == device
        calls.append(("muscriptor", download))
        if download:
            path.mkdir()
            for filename in (lock.checkpoint_filename, lock.checkpoint_config_filename):
                (path / filename).touch()

    fail_download = True

    def run(argv, *, env, log, timeout):
        nonlocal fail_download
        del log
        assert "HF_TOKEN" not in env
        assert env["CUDA_VISIBLE_DEVICES"] == ("-1" if device == "cpu" else "0")
        if "-c" in argv:
            calls.append("torch-probe")
            assert "MODEL_PATH" not in env
            assert argv[-1] == device
        elif argv[-2] == "checkpoint":
            calls.append("spleeter-checkpoint")
            assert timeout == preflight._SPLEETER_DOWNLOAD_TIMEOUT
            root = Path(env["MODEL_PATH"])
            assert root.name.startswith(".spleeter-")
            (root / "4stems").mkdir()
            if fail_download:
                fail_download = False
                raise subprocess.TimeoutExpired(argv, timeout)
            for item in manifest["model_files"]:
                (root / item["name"]).write_bytes(item["name"].encode())
        elif argv[-1] == "probe":
            calls.append("spleeter-probe")
            assert env["SPLEETER_DEVICE"] == device
        else:
            calls.append("spleeter-separate")
            assert Path(env["MODEL_PATH"]) == tmp_path / "cache/spleeter"
            assert argv[-5] == "separate"
            assert argv[-4] == "spleeter:4stems"
            assert 601 < float(argv[-1]) < 601.001
            assert env["SPLEETER_DEVICE"] == device

    monkeypatch.setattr(preflight, "run_logged_process", run)
    monkeypatch.setattr(preflight, "prepare_muscriptor_checkpoint", prepare_checkpoint)
    with pytest.raises(preflight.RuntimePreflightError, match="checkpoint preparation timed out"):
        prepare(tmp_path, device=device)
    assert not list((tmp_path / "cache").glob(".spleeter-*"))
    assert not (tmp_path / "cache/spleeter").exists()
    calls.clear()
    runtime = prepare(tmp_path, device=device)
    assert calls == [("muscriptor", False), "torch-probe", "spleeter-probe", "spleeter-checkpoint"]
    assert runtime.muscriptor_model["device"] == device
    assert runtime.spleeter_model["device"] == device
    assert (
        runtime.spleeter_model["checkpoint_manifest_sha256"]
        == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    )
    assert not list((tmp_path / "cache").glob(".spleeter-*"))
    sidecar = tmp_path / "cache/spleeter/4stems/._checkpoint"
    assert not sidecar.exists()

    monkeypatch.delenv("HF_TOKEN")
    calls.clear()
    runtime = prepare(tmp_path, device=device)
    assert calls == [("muscriptor", False), "torch-probe", "spleeter-probe"]
    stem_dir = tmp_path / "stems"
    assert runtime.separate(tmp_path / "bgm.wav", stem_dir, 601.0) == stem_dir / "drums.wav"
    assert calls[-1] == "spleeter-separate"
    sidecar.write_bytes(b"AppleDouble in an existing cache")
    with pytest.raises(preflight.RuntimePreflightError, match="inventory is incomplete"):
        prepare(tmp_path, device=device)
    assert sidecar.read_bytes() == b"AppleDouble in an existing cache"


@pytest.mark.parametrize("case", ["valid", "wrong-digest", "nonregular"])
def test_spleeter_acquisition_verifies_archive_before_installing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    body = io.BytesIO()
    with tarfile.open(fileobj=body, mode="w:gz") as archive:
        for name in ("checkpoint", "./._checkpoint"):
            member = tarfile.TarInfo(name)
            member.size = 1
            if case == "nonregular" and name == "checkpoint":
                member.type = tarfile.SYMTYPE
                member.linkname = "unused"
                member.size = 0
            archive.addfile(member, io.BytesIO(b"x"))
    content = body.getvalue()
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "model_release": "v1.4.0",
                "model_files": [{"name": "4stems/checkpoint"}, {"name": "4stems/.probe"}],
                "archive_byte_length": len(content),
                "archive_sha256": "0" * 64
                if case == "wrong-digest"
                else hashlib.sha256(content).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(spleeter_worker, "urlopen", lambda *args, **kwargs: io.BytesIO(content))
    model = tmp_path / "4stems"
    if case == "valid":
        spleeter_worker.acquire_checkpoint(tmp_path, manifest_path)
        assert {path.name for path in model.iterdir()} == {"checkpoint", ".probe"}
        assert (model / ".probe").read_bytes() == b"OK"
    else:
        with pytest.raises(ValueError, match="pinned identity|Unexpected Spleeter archive member"):
            spleeter_worker.acquire_checkpoint(tmp_path, manifest_path)
        assert not (model / "checkpoint").exists()
        assert not (model / ".probe").exists()


@pytest.fixture
def spleeter_cli(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "verified"))
    monkeypatch.setenv("SPLEETER_PACKAGE_VERSION", "2.4.2")
    monkeypatch.setattr(spleeter_worker.importlib.metadata, "version", lambda name: "2.4.2")
    config = Mock()
    config.list_physical_devices.return_value = ["GPU"]
    config.experimental.get_device_details.return_value = {"device_name": "Test GPU"}
    tensorflow = SimpleNamespace(
        config=config,
        device=Mock(side_effect=lambda target: nullcontext()),
        ones=Mock(),
        float32=object(),
        nn=SimpleNamespace(conv2d=Mock()),
        __version__="test",
    )
    monkeypatch.setitem(sys.modules, "tensorflow", tensorflow)
    return tensorflow


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_spleeter_probe_and_separator_share_device_policy(
    spleeter_cli, device, monkeypatch, capsys
):
    target = f"{device.upper()}:0".replace("CUDA", "GPU")
    spleeter_cli.nn.conv2d.return_value = SimpleNamespace(
        device=f"/device:{target}", numpy=lambda: np.full((1, 1, 1, 1), 4.0)
    )
    monkeypatch.setenv("SPLEETER_DEVICE", device)
    monkeypatch.delenv("TF_FORCE_GPU_ALLOW_GROWTH", raising=False)
    monkeypatch.setattr(sys, "argv", ["spleeter_worker", "probe"])
    spleeter_worker.main()
    spleeter_cli.device.assert_called_once_with(f"/{target}")
    assert "verified" in capsys.readouterr().out

    class Provider:
        pass

    separator = Mock()
    configure_logger = Mock()
    monkeypatch.setitem(
        sys.modules, "spleeter.model.provider", SimpleNamespace(ModelProvider=Provider)
    )
    monkeypatch.setitem(sys.modules, "spleeter.separator", SimpleNamespace(Separator=separator))
    monkeypatch.setitem(
        sys.modules, "spleeter.utils.logging", SimpleNamespace(configure_logger=configure_logger)
    )
    monkeypatch.setattr(
        sys, "argv", ["spleeter_worker", "separate", "spleeter:4stems", "mix.wav", "out", "1.1"]
    )
    spleeter_worker.main()
    separator.assert_called_once_with("spleeter:4stems", multiprocess=False)
    separator.return_value.separate_to_file.assert_called_once_with(
        "mix.wav", "out", duration=1.1, filename_format="{instrument}.{codec}"
    )
    with pytest.raises(RuntimeError, match="Verified Spleeter cache"):
        Provider.default().download("4stems", "out")
    if device == "cuda":
        assert spleeter_worker.os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] == "true"
        spleeter_cli.config.experimental.set_memory_growth.assert_called_once_with("GPU", True)
    else:
        assert spleeter_cli.config.set_visible_devices.call_count == 2


def test_spleeter_cuda_probe_rejects_missing_gpu(spleeter_cli, monkeypatch):
    monkeypatch.setenv("SPLEETER_DEVICE", "cuda")
    monkeypatch.setattr(sys, "argv", ["spleeter_worker", "probe"])
    spleeter_cli.config.list_physical_devices.return_value = []
    with pytest.raises(SystemExit, match="cannot see an NVIDIA GPU"):
        spleeter_worker.main()


def prepare(tmp_path, *, device="cuda"):
    return preflight.prepare_runtime(
        model_cache=tmp_path / "cache", spleeter_python=tmp_path / "python", device=device
    )


def unexpected_call(*args, **kwargs):
    pytest.fail("GPU or model preparation ran before cache and credentials were checked")
