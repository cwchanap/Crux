import json
import os
import shutil
import warnings
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
from crux_client.contract import DEFAULT_CPU_IMAGE, DEFAULT_IMAGE, JobSpec, hash_file
from crux_client.validation import validate_package

from src.benchmark.backends.base import NativeEvent
from src.transcribe import __main__ as worker


def _configure_job(tmp_path, monkeypatch, device="cuda"):
    source = tmp_path / "title! (2026).mp3"
    source.write_bytes(b"controlled input")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "numba"))
    image = DEFAULT_CPU_IMAGE if device == "cpu" else DEFAULT_IMAGE
    job = JobSpec(hash_file(source), source.name, source.stem, 150.0, image, device=device)
    return job, source, tmp_path / "output", tmp_path / "cache", Path("isolated-spleeter")


@pytest.mark.parametrize(("device", "fails"), [("cuda", False), ("cpu", False), ("cpu", True)])
def test_worker_preserves_inference_warnings_and_validates_success(
    tmp_path, monkeypatch, capsys, device, fails
):
    job, source, output, cache, spleeter = _configure_job(tmp_path, monkeypatch, device)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "shared-hub"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    token = "controlled-secret-should-never-appear"
    monkeypatch.setenv("HF_TOKEN", token)
    message = "chunk 4 (seek=20.0s) did not emit EOS within 2000 tokens"
    lock = SimpleNamespace(checkpoint_variant="medium", device=device, dtype="float32")

    def prepare_runtime(*, model_cache, spleeter_python, device, log):
        assert model_cache == cache and spleeter_python == spleeter
        assert device == job.device
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ("-1" if device == "cpu" else "0")
        assert not (tmp_path / "shared-hub").exists()
        source.write_bytes(b"changed after the worker verified the input copy")
        log("controlled model verification\rmodel cache ready")
        return SimpleNamespace(
            muscriptor_lock=lock,
            checkpoint_path=cache / "muscriptor",
            spleeter_model={"checkpoint_manifest_sha256": "a" * 64, "device": device},
            muscriptor_model={"checkpoint_sha256": "b" * 64, "device": device},
            separate=separate,
        )

    def decode(actual_source, mix, *, log):
        assert actual_source.suffix == source.suffix
        assert hash_file(actual_source) == job.source_sha256
        log("controlled decode")
        with wave.open(str(mix), "wb") as audio:
            audio.setparams((2, 2, 44100, 0, "NONE", "not compressed"))
            audio.writeframes(bytes(4410 * 4))
        return worker.inspect_wav(mix)

    def separate(mix, stems, duration):
        assert duration == 0.1
        stems.mkdir()
        for name in ("drums", "bass", "vocals", "other"):
            shutil.copyfile(mix, stems / f"{name}.wav")
        return stems / "drums.wav"

    class FakeBackend:
        def __init__(self, *, model_lock_path, checkpoint_dir):
            assert model_lock_path is lock and checkpoint_dir == cache / "muscriptor"

        def transcribe(self, audio):
            assert audio.source_audio_sha256 == job.source_sha256
            assert audio.input_audio_sha256 != job.source_sha256
            warnings.warn(f"{message} ({token})", RuntimeWarning, stacklevel=2)
            if fails:
                raise RuntimeError("controlled inference failure")
            return SimpleNamespace(
                events=(NativeEvent(0.025, "drums:midi_36", None, 36, {}, None, None),)
            )

        def close(self):
            pass

    def check_package(directory, *, job, report):
        assert json.loads((directory / "run.json").read_text())["status"] == "running"
        return validate_package(directory, job=job, report=report)

    monkeypatch.setattr(worker, "prepare_runtime", prepare_runtime)
    monkeypatch.setattr(worker, "decode_mix", decode)
    monkeypatch.setattr(worker, "MuscriptorBackend", FakeBackend)
    monkeypatch.setattr(worker, "validate_package", check_package)

    previous_showwarning = warnings.showwarning
    assert worker.run_job(job, source, output, cache, spleeter) == int(fails)
    assert warnings.showwarning is previous_showwarning
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    report_text = (output / "run.json").read_text(encoding="utf-8")
    log = (output / "pipeline.log").read_text(encoding="utf-8")
    report = json.loads(report_text)
    warning = f"MuScriptor RuntimeWarning: {message} ([redacted])"
    assert warning in report["warnings"]
    assert f"warning: {warning}" in log
    console = capsys.readouterr()
    assert f"warning: {warning}" in console.out
    assert all(token not in text for text in (report_text, log, console.out, console.err))
    if fails:
        assert report["status"] == report["stages"]["infer"] == "failed"
        assert report["error"] == "controlled inference failure"
        assert not (output / "package.zip").exists()
        return

    report = validate_package(output, job=job)
    assert set(report["stages"].values()) == {"success"}
    assert report["tempo"] == {"resolved_bpm": 150.0, "method": "provided", "effective_bpm": 150.0}
    assert report["midi"]["written_note_count"] == 1
    assert "Transcription complete" in log
    assert b"\r" not in (output / "pipeline.log").read_bytes()


def test_worker_records_redacted_preflight_failure_before_decoding(tmp_path, monkeypatch):
    job, source, output, cache, spleeter = _configure_job(tmp_path, monkeypatch)
    sentinel = "controlled-secret-should-never-appear"
    monkeypatch.setenv("HF_TOKEN", sentinel)

    def prepare_runtime(*, model_cache, spleeter_python, device, log):
        log(f"preflight log for {sentinel}")
        raise RuntimeError(f"controlled failure for {sentinel}")

    def unexpected_decode(*args, **kwargs):
        raise AssertionError("decode must follow preflight")

    monkeypatch.setattr(worker, "prepare_runtime", prepare_runtime)
    monkeypatch.setattr(worker, "decode_mix", unexpected_decode)

    assert worker.run_job(job, source, output, cache, spleeter) == 1
    report = json.loads((output / "run.json").read_text())
    assert report["status"] == "failed"
    assert report["stages"] == {"source": "success", "preflight": "failed"}
    assert report["error"] == "controlled failure for [redacted]"
    assert sentinel not in (output / "pipeline.log").read_text()
    assert not (output / "package.zip").exists()
