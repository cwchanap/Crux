"""Run one explicit Crux transcription job inside its processing environment."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory, TemporaryFile
from typing import Any

from crux_client.contract import DEFAULT_BPM, RUN_SCHEMA, JobSpec, hash_file, source_suffix
from crux_client.validation import validate_package

from src.benchmark.backends.muscriptor import MuscriptorBackend
from src.transcribe.audio import decode_mix, inspect_wav, prepare_drum_audio, resolve_bpm
from src.transcribe.package import write_package
from src.transcribe.preflight import prepare_runtime

DEFAULT_SPLEETER_PYTHON = "/opt/crux/spleeter/bin/python"


def _write_report(output: Path, report: dict[str, Any]) -> None:
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=output, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.close()
            temporary.replace(output / "run.json")
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def _stage(stages: dict[str, str], name: str, log: Callable[[str], None]) -> Iterator[None]:
    log(f"{name}: started")
    try:
        yield
    except KeyboardInterrupt:
        stages[name] = "cancelled"
        raise
    except Exception:
        stages[name] = "failed"
        raise
    else:
        stages[name] = "success"
        log(f"{name}: complete")


def _check_writable(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryFile(dir=directory) as probe:
            probe.write(b"crux")
    except OSError as error:
        raise ValueError(f"Runtime directory is not writable: {directory}") from error


@contextmanager
def _configure_job_cache(work: Path, model_cache: Path, device: str) -> Iterator[None]:
    hub = work / "huggingface"
    numba = Path(os.environ.get("NUMBA_CACHE_DIR") or work / "numba")
    for directory in (model_cache, Path.home(), hub, numba):
        _check_writable(directory)
    settings = {
        "HF_HOME": str(hub),
        "HF_HUB_CACHE": str(hub / "hub"),
        "HUGGINGFACE_HUB_CACHE": str(hub / "hub"),
        "HF_XET_CACHE": str(hub / "xet"),
        "HF_TOKEN_PATH": str(hub / "token"),
        "NUMBA_CACHE_DIR": str(numba),
    }
    if device == "cpu":
        settings["CUDA_VISIBLE_DEVICES"] = "-1"
    previous = {key: os.environ.get(key) for key in settings}
    os.environ.update(settings)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _run_pipeline(
    job: JobSpec,
    source: Path,
    output: Path,
    model_cache: Path,
    spleeter_python: Path,
    work: Path,
    report: dict[str, Any],
    log: Callable[[str], None],
    warn: Callable[[str], None],
) -> None:
    stages = report["stages"]
    input_copy = work / f"input{source_suffix(job.source_name)}"
    with _stage(stages, "source", log):
        if source.suffix.lower() != input_copy.suffix:
            raise ValueError("Input extension differs from the job source extension")
        if not source.is_file():
            raise ValueError("Input audio is missing")
        shutil.copyfile(source, input_copy)
        if hash_file(input_copy) != job.source_sha256:
            raise ValueError("Input SHA-256 differs from the job")

    with _stage(stages, "preflight", log):
        runtime = prepare_runtime(
            model_cache=model_cache, spleeter_python=spleeter_python, device=job.device, log=log
        )
        report["models"] = {
            "spleeter": runtime.spleeter_model,
            "muscriptor": runtime.muscriptor_model,
        }
        report["defaults"]["muscriptor"] = {
            "variant": runtime.muscriptor_lock.checkpoint_variant,
            "device": runtime.muscriptor_lock.device,
            "dtype": runtime.muscriptor_lock.dtype,
        }

    mix_path = work / "mix.wav"
    with _stage(stages, "decode", log):
        mix = decode_mix(input_copy, mix_path, log=log)
        report["source"].update(decoded_frames=mix.frame_count, sample_rate=mix.sample_rate)
        for warning in mix.warnings:
            warn(f"Decoded mix: {warning}")

    with _stage(stages, "separate", log):
        stem_dir = work / "stems"
        drums = runtime.separate(mix_path, stem_dir, mix.duration_seconds)
        for stem_path in (
            drums,
            *(stem_dir / f"{stem}.wav" for stem in ("bass", "vocals", "other")),
        ):
            stem = inspect_wav(stem_path, expected_frames=mix.frame_count)
            for warning in stem.warnings:
                warn(f"{stem_path.stem} stem: {warning}")

    with _stage(stages, "normalize", log):
        audio = prepare_drum_audio(drums, work / "drums-mono.wav", source_sha256=job.source_sha256)
        report["prepared_audio"] = {
            "sha256": audio.input_audio_sha256,
            "frames": audio.audio_frame_count,
        }

    with _stage(stages, "infer", log), warnings.catch_warnings():

        def forward_warning(message: Warning | str, category: type[Warning], *_: object) -> None:
            warn(f"MuScriptor {category.__name__}: {message}")

        warnings.showwarning = forward_warning
        backend = MuscriptorBackend(
            model_lock_path=runtime.muscriptor_lock, checkpoint_dir=runtime.checkpoint_path
        )
        try:
            prediction = backend.transcribe(audio)
        finally:
            backend.close()

    with _stage(stages, "tempo", log):
        bpm, warning = resolve_bpm(mix_path, job.bpm)
        method = "provided" if job.bpm is not None else "estimated"
        if warning is not None:
            method = "fallback"
            warn(warning)
        report["tempo"] = {"resolved_bpm": bpm, "method": method}

    with _stage(stages, "package", log):
        package = write_package(
            prediction.events, mix_path, mix.frame_count, bpm, job.title, output
        )
        report.update(midi=package.midi, converter=package.converter)
        report["tempo"]["effective_bpm"] = package.converter["bpm"]
        for warning in package.warnings:
            warn(warning)


def run_job(
    job: JobSpec, source: Path, output: Path, model_cache: Path, spleeter_python: Path
) -> int:
    """Run one job and report success only after validating the archived package."""
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Output directory must be empty: {output}")

    token = os.environ.get("HF_TOKEN")

    def redact(message: str) -> str:
        return message.replace(token, "[redacted]") if token else message

    with (output / "pipeline.log").open("x", encoding="utf-8", newline="\n") as stream:
        console_open = True

        def log(message: str) -> None:
            nonlocal console_open
            message = redact(message.replace("\r\n", "\n").replace("\r", "\n").rstrip())
            print(message, file=stream, flush=True)
            if console_open:
                try:
                    print(message, flush=True)
                except OSError:
                    console_open = False
                    # Python retries a failed stdout flush at shutdown.
                    with suppress(OSError), open(os.devnull, "wb") as discard:
                        os.dup2(discard.fileno(), sys.stdout.fileno())

        report: dict[str, Any] = {
            "schema": RUN_SCHEMA,
            "job": job.to_dict(),
            "status": "running",
            "source_revision": os.environ.get("CRUX_SOURCE_REVISION", "working-tree"),
            "source": {"sha256": job.source_sha256},
            "defaults": {
                "spleeter": "4stems",
                "fallback_bpm": DEFAULT_BPM,
                "time_signature": [4, 4],
            },
            "warnings": [],
            "stages": {},
        }

        def warn(message: str) -> None:
            message = redact(message)
            report["warnings"].append(message)
            log(f"warning: {message}")

        _write_report(output, report)
        try:
            with TemporaryDirectory(prefix="crux-job-") as temporary:
                work = Path(temporary)
                with _configure_job_cache(work, model_cache, job.device):
                    _run_pipeline(
                        job, source, output, model_cache, spleeter_python, work, report, log, warn
                    )
            stages = report["stages"]
            with _stage(stages, "validate", log):
                success = {
                    **report,
                    "status": "success",
                    "stages": {**stages, "validate": "success"},
                }
                validate_package(output, job=job, report=success)
            _write_report(output, success)
        except KeyboardInterrupt:
            report.update(status="cancelled", error="Transcription interrupted")
            _write_report(output, report)
            with suppress(OSError):
                log(report["error"])
            return 130
        except Exception as error:
            report.update(status="failed", error=redact(str(error) or type(error).__name__))
            _write_report(output, report)
            with suppress(OSError):
                log(report["error"])
            return 1

        with suppress(OSError):
            log("Transcription complete")
        return 0


def _interrupt(_signum: int, _frame: Any) -> None:
    raise KeyboardInterrupt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-cache", type=Path, required=True)
    args = parser.parse_args()
    spleeter_python = Path(os.environ.get("CRUX_SPLEETER_PYTHON", DEFAULT_SPLEETER_PYTHON))
    signal.signal(signal.SIGTERM, _interrupt)
    try:
        return run_job(
            JobSpec.read(args.job), args.input, args.output, args.model_cache, spleeter_python
        )
    except (OSError, ValueError) as error:
        print(f"crux worker: {error}", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
