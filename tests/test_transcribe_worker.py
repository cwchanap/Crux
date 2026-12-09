import json
import os
import shutil
import subprocess
import sys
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


@pytest.mark.parametrize(
    ("device", "failure"),
    [
        ("cuda", None),
        ("cpu", None),
        ("cpu", "infer"),
        ("cpu", "validate"),
        ("cpu", "cancelled"),
    ],
)
def test_worker_preserves_inference_warnings_and_validates_success(
    tmp_path, monkeypatch, capsys, device, failure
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
            if failure == "cancelled":
                raise KeyboardInterrupt
            if failure == "infer":
                raise RuntimeError("controlled inference failure")
            return SimpleNamespace(
                events=(NativeEvent(0.025, "drums:midi_36", None, 36, {}, None, None),)
            )

        def close(self):
            pass

    def check_package(directory, *, job, report):
        assert json.loads((directory / "run.json").read_text())["status"] == "running"
        if failure == "validate":
            raise ValueError("controlled validation failure")
        return validate_package(directory, job=job, report=report)

    monkeypatch.setattr(worker, "prepare_runtime", prepare_runtime)
    monkeypatch.setattr(worker, "decode_mix", decode)
    monkeypatch.setattr(worker, "MuscriptorBackend", FakeBackend)
    monkeypatch.setattr(worker, "validate_package", check_package)

    previous_showwarning = warnings.showwarning
    status = {"infer": 1, "validate": 1, "cancelled": 130}.get(failure, 0)
    assert worker.run_job(job, source, output, cache, spleeter) == status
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
    if failure == "cancelled":
        assert report["status"] == report["stages"]["infer"] == "cancelled"
        assert not (output / "package.zip").exists()
        return
    if failure in ("infer", "validate"):
        assert report["status"] == report["stages"][failure] == "failed"
        if failure == "infer":
            assert report["error"] == "controlled inference failure"
            assert not (output / "package.zip").exists()
        else:
            assert report["error"] == "controlled validation failure"
            assert (output / "package.zip").is_file()
        return

    report = validate_package(output, job=job)
    assert set(report["stages"].values()) == {"success"}
    assert report["tempo"] == {"resolved_bpm": 150.0, "method": "provided", "effective_bpm": 150.0}
    assert report["midi"]["written_note_count"] == 1
    assert "Transcription complete" in log
    assert b"\r" not in (output / "pipeline.log").read_bytes()


@pytest.mark.parametrize(
    ("status", "exit_code", "message"),
    [
        ("success", 0, "Transcription complete"),
        ("cancelled", 130, "Transcription interrupted"),
        ("failed", 1, "controlled inference failure"),
    ],
)
def test_worker_exit_code_survives_closed_stdout(tmp_path, monkeypatch, status, exit_code, message):
    job, source, output, cache, _ = _configure_job(tmp_path, monkeypatch, "cpu")
    job_path = tmp_path / "job.json"
    job.write(job_path)
    monkeypatch.delenv("PYTHONUNBUFFERED", raising=False)
    program = """
import os
import sys
from src.transcribe import __main__ as worker

assert not sys.stdout.write_through
status = sys.argv.pop(1)
write_report = worker._write_report

def close_stdout_after_report(output, report):
    write_report(output, report)
    if report['status'] == status:
        reader, writer = os.pipe()
        os.close(reader)
        os.dup2(writer, sys.stdout.fileno())
        os.close(writer)

def run_pipeline(*args):
    if status == 'cancelled':
        raise KeyboardInterrupt
    if status == 'failed':
        raise RuntimeError('controlled inference failure')

worker._write_report = close_stdout_after_report
worker._run_pipeline = run_pipeline
worker.validate_package = lambda *args, **kwargs: None
sys.exit(worker.main())
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            program,
            status,
            "--job",
            str(job_path),
            "--input",
            str(source),
            "--output",
            str(output),
            "--model-cache",
            str(cache),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    assert result.returncode == exit_code, result.stderr
    assert "BrokenPipeError" not in result.stderr
    report = json.loads((output / "run.json").read_text(encoding="utf-8"))
    assert report["status"] == status
    assert message in (output / "pipeline.log").read_text(encoding="utf-8")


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


def test_worker_cli_rejects_an_invalid_job_before_preflight(tmp_path, monkeypatch, capsys):
    job_path = tmp_path / "job.json"
    job_path.write_text('{"schema":"unknown"}', encoding="utf-8")
    output = tmp_path / "out"
    monkeypatch.setattr(worker.signal, "signal", lambda *args: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "src.transcribe",
            "--job",
            str(job_path),
            "--input",
            str(tmp_path / "song.mp3"),
            "--output",
            str(output),
            "--model-cache",
            str(tmp_path / "cache"),
        ],
    )
    assert worker.main() == 1
    assert "unsupported transcription job schema" in capsys.readouterr().err
    assert not output.exists()
