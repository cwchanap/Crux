import hashlib
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest

from src.transcribe import preflight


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

    def run(argv, *, env, log, timeout):
        del log, timeout
        assert "HF_TOKEN" not in env
        assert env["CUDA_VISIBLE_DEVICES"] == ("-1" if device == "cpu" else "0")
        if "-c" in argv:
            calls.append("torch-probe")
            assert "MODEL_PATH" not in env
            assert argv[-1] == device
        elif argv[-1] == "checkpoint":
            calls.append("spleeter-checkpoint")
            root = Path(env["MODEL_PATH"])
            if root.name.startswith(".spleeter-"):
                (root / "4stems").mkdir()
                for item in manifest["model_files"]:
                    (root / item["name"]).write_bytes(item["name"].encode())
                (root / "4stems" / "._checkpoint").write_bytes(b"AppleDouble")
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
    runtime = prepare(tmp_path, device=device)
    assert calls == ["torch-probe", "spleeter-probe", ("muscriptor", True), "spleeter-checkpoint"]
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
    assert calls == [("muscriptor", False), "torch-probe", "spleeter-probe", "spleeter-checkpoint"]
    stem_dir = tmp_path / "stems"
    assert runtime.separate(tmp_path / "bgm.wav", stem_dir, 601.0) == stem_dir / "drums.wav"
    assert calls[-1] == "spleeter-separate"
    sidecar.write_bytes(b"AppleDouble in an existing cache")
    with pytest.raises(preflight.RuntimePreflightError, match="inventory is incomplete"):
        prepare(tmp_path, device=device)
    assert sidecar.read_bytes() == b"AppleDouble in an existing cache"


def prepare(tmp_path, *, device="cuda"):
    return preflight.prepare_runtime(
        model_cache=tmp_path / "cache", spleeter_python=tmp_path / "python", device=device
    )


def unexpected_call(*args, **kwargs):
    pytest.fail("GPU or model preparation ran before cache and credentials were checked")
