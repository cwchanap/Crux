from __future__ import annotations

import json
import os
import struct
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import click
import pytest
from click.testing import CliRunner

from runtime.oaf_tf1 import model as oaf_model
from src.benchmark import checkpoint_acquisition
from src.benchmark.backend_identity import (
    OAF_BACKEND_ID,
    OAF_DESCRIPTOR_SCHEMA,
    build_descriptor,
    sha256_hex,
)
from src.benchmark.backends import CanonicalAudio, NativeEvent, NativePrediction
from src.benchmark.mapping import map_oaf_prediction
from src.benchmark.oaf_corpus_run import OafCorpusRunOutcome
from src.benchmark.oaf_smoke_oracle import render_smoke_oracle
from src.benchmark.prediction_artifact import (
    publish_prediction_artifact,
    read_prediction_artifact,
)
from src.benchmark.r2_corpus_models import MAX_SIMFILE_ID, PublishedManifest
from src.benchmark.reviewed_subset import (
    FinalizeReviewedSubsetOutcome,
    PrepareReviewedSubsetOutcome,
    ScoreReviewedSubsetOutcome,
)
from src.cli.main import main
from tests.benchmark.muscriptor_run_fixtures import _write_lock as _write_muscriptor_lock


@pytest.mark.parametrize(
    ("options", "cache_root", "download", "archive"),
    [
        ([], Path("artifacts/benchmark/model-cache"), False, None),
        (["--download"], Path("artifacts/benchmark/model-cache"), True, None),
        (["--cache-root", ""], Path("artifacts/benchmark/model-cache"), False, None),
        (
            ["--cache-root", "custom-cache", "--archive", "checkpoint.zip"],
            Path("custom-cache"),
            False,
            Path("checkpoint.zip"),
        ),
    ],
)
def test_prepare_backend_oaf_preserves_cache_and_acquisition_modes(
    monkeypatch, options, cache_root, download, archive
) -> None:
    config = oaf_model.load_model_config()
    checkpoint_dir = cache_root / "sha256" / config.checkpoint.archive_sha256
    prepare = Mock(return_value=checkpoint_dir)
    monkeypatch.setattr(checkpoint_acquisition, "prepare_oaf_checkpoint", prepare)

    result = CliRunner().invoke(main, ["benchmark", "prepare-backend", *options])

    assert result.exit_code == 0, result.output
    prepare.assert_called_once_with(config, cache_root, download=download, archive_path=archive)
    assert json.loads(result.stdout) == {
        "backend": "oaf",
        "checkpoint_path": str(checkpoint_dir),
        "status": "ready",
    }


def test_prepare_backend_oaf_rejects_download_with_archive() -> None:
    result = CliRunner().invoke(
        main, ["benchmark", "prepare-backend", "--download", "--archive", "checkpoint.zip"]
    )

    assert result.exit_code == 2
    assert result.stdout == ""
    assert "--download and --archive are mutually exclusive" in result.stderr


@pytest.mark.parametrize("explicit", [False, True])
def test_prepare_backend_oaf_rejects_file_as_cache_root(tmp_path, monkeypatch, explicit) -> None:
    monkeypatch.chdir(tmp_path)
    cache_root = Path("artifacts/benchmark/model-cache")
    cache_root.parent.mkdir(parents=True)
    cache_root.touch()

    options = ["--cache-root", str(cache_root)] if explicit else []
    result = CliRunner().invoke(main, ["benchmark", "prepare-backend", *options])

    assert result.exit_code == 2
    assert result.stdout == ""
    assert "--cache-root" in result.stderr
    assert "is a file" in result.stderr


def test_prepare_backend_rejects_unknown_backend() -> None:
    result = CliRunner().invoke(main, ["benchmark", "prepare-backend", "--backend", "unknown"])

    assert result.exit_code == 2
    assert "backend_selection_invalid" in result.stderr
    assert json.loads(result.stdout) == {
        "backend": "unknown",
        "checkpoint_path": None,
        "status": "integrity_failed",
    }


@pytest.mark.parametrize("status", ["integrity_failed", "acquisition_failed"])
def test_prepare_backend_oaf_preserves_error_status(monkeypatch, status) -> None:
    prepare = Mock(side_effect=checkpoint_acquisition.CheckpointAcquisitionError("invalid cache"))
    monkeypatch.setattr(checkpoint_acquisition, "prepare_oaf_checkpoint", prepare)
    if status == "integrity_failed":
        load = Mock(side_effect=oaf_model.OafModelConfigError("invalid model config"))
        monkeypatch.setattr(oaf_model, "load_model_config", load)

    result = CliRunner().invoke(main, ["benchmark", "prepare-backend"])

    assert result.exit_code == (2 if status == "integrity_failed" else 1)
    assert result.stderr == ""
    assert json.loads(result.stdout) == {
        "backend": "oaf",
        "checkpoint_path": None,
        "status": status,
    }
    assert prepare.call_count == (0 if status == "integrity_failed" else 1)


@pytest.mark.parametrize(
    ("options", "configured_dir", "expected_dir", "download"),
    [
        ([], None, "artifacts/muscriptor/checkpoint", False),
        ([], "", "artifacts/muscriptor/checkpoint", False),
        ([], "env-checkpoint", "env-checkpoint", False),
        (
            ["--download", "--cache-root", ""],
            None,
            "artifacts/muscriptor/checkpoint",
            True,
        ),
        (["--download", "--cache-root", ""], "env-checkpoint", "env-checkpoint", True),
        (["--cache-root", "."], "env-checkpoint", ".", False),
        (["--download", "--cache-root", "explicit"], "env-checkpoint", "explicit", True),
    ],
)
def test_prepare_backend_muscriptor_resolves_checkpoint_directory(
    tmp_path, monkeypatch, options, configured_dir, expected_dir, download
) -> None:
    lock_path, _, lock = _write_muscriptor_lock(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CRUX_MUSCRIPTOR_MODEL_LOCK", lock_path.name)
    if configured_dir is None:
        monkeypatch.delenv("CRUX_MUSCRIPTOR_CHECKPOINT_DIR", raising=False)
    else:
        monkeypatch.setenv("CRUX_MUSCRIPTOR_CHECKPOINT_DIR", configured_dir)
    prepare = Mock(return_value=Path(expected_dir))
    monkeypatch.setattr(
        checkpoint_acquisition, "prepare_muscriptor_checkpoint", prepare, raising=False
    )

    result = CliRunner().invoke(
        main, ["benchmark", "prepare-backend", "--backend", "muscriptor", *options]
    )

    assert result.exit_code == 0, result.output
    prepare.assert_called_once_with(lock, Path(expected_dir), download=download)
    assert json.loads(result.stdout) == {
        "backend": "muscriptor",
        "checkpoint_path": expected_dir,
        "status": "ready",
    }


@pytest.mark.parametrize(
    ("state", "exit_code", "status"),
    [
        ("valid", 0, "ready"),
        ("missing-lock", 2, "integrity_failed"),
        ("malformed-lock", 2, "integrity_failed"),
        ("missing-checkpoint", 1, "acquisition_failed"),
        ("corrupt-checkpoint", 1, "acquisition_failed"),
    ],
)
def test_prepare_backend_muscriptor_distinguishes_lock_and_checkpoint_errors(
    tmp_path, monkeypatch, state, exit_code, status
) -> None:
    lock_path, checkpoint_dir, lock = _write_muscriptor_lock(tmp_path)
    if state == "missing-lock":
        lock_path.unlink()
    elif state == "malformed-lock":
        lock_path.write_bytes(b"invalid lock")
    elif state == "missing-checkpoint":
        checkpoint_dir = tmp_path / "missing"
    elif state == "corrupt-checkpoint":
        (checkpoint_dir / lock.checkpoint_config_filename).write_bytes(b"corrupt")
    monkeypatch.setenv("CRUX_MUSCRIPTOR_MODEL_LOCK", str(lock_path))
    monkeypatch.setenv("CRUX_MUSCRIPTOR_CHECKPOINT_DIR", str(checkpoint_dir))

    result = CliRunner().invoke(main, ["benchmark", "prepare-backend", "--backend", "muscriptor"])

    assert result.exit_code == exit_code, result.output
    assert "backend_selection_invalid" not in result.stderr
    if status == "integrity_failed":
        assert str(lock_path) in result.stderr
    if state == "corrupt-checkpoint":
        assert "checkpoint config file byte length differs" in result.stderr
    assert json.loads(result.stdout) == {
        "backend": "muscriptor",
        "checkpoint_path": str(checkpoint_dir) if status == "ready" else None,
        "status": status,
    }


@pytest.mark.parametrize(("explicit", "valid_lock"), [(True, True), (False, True), (True, False)])
def test_prepare_backend_muscriptor_validates_file_destination_after_lock(
    tmp_path, monkeypatch, explicit, valid_lock
) -> None:
    lock_path, _, _ = _write_muscriptor_lock(tmp_path)
    checkpoint_file = tmp_path / "existing-file"
    checkpoint_file.touch()
    if not valid_lock:
        lock_path.write_bytes(b"invalid lock")
    monkeypatch.setenv("CRUX_MUSCRIPTOR_MODEL_LOCK", str(lock_path))
    options = []
    if explicit:
        options = ["--cache-root", str(checkpoint_file)]
    else:
        monkeypatch.setenv("CRUX_MUSCRIPTOR_CHECKPOINT_DIR", str(checkpoint_file))

    result = CliRunner().invoke(
        main, ["benchmark", "prepare-backend", "--backend", "muscriptor", *options]
    )

    assert result.exit_code == (1 if valid_lock else 2), result.output
    assert json.loads(result.stdout) == {
        "backend": "muscriptor",
        "checkpoint_path": None,
        "status": "acquisition_failed" if valid_lock else "integrity_failed",
    }


@pytest.mark.parametrize("http_status", [None, 401, 403])
def test_prepare_backend_muscriptor_reports_safe_download_error(
    tmp_path, monkeypatch, http_status
) -> None:
    lock_path, _, _ = _write_muscriptor_lock(tmp_path)
    monkeypatch.setenv("CRUX_MUSCRIPTOR_MODEL_LOCK", str(lock_path))
    monkeypatch.setenv("CRUX_MUSCRIPTOR_CHECKPOINT_DIR", str(tmp_path / "missing"))
    raw_detail = "private authorization detail"
    if http_status is None:
        monkeypatch.setitem(sys.modules, "huggingface_hub", None)
        expected = "Install with --extra muscriptor."
    else:
        error = RuntimeError(raw_detail)
        error.response = SimpleNamespace(status_code=http_status)
        hub = SimpleNamespace(hf_hub_download=Mock(side_effect=error))
        monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
        expected = f"HTTP {http_status}"

    result = CliRunner().invoke(
        main, ["benchmark", "prepare-backend", "--backend", "muscriptor", "--download"]
    )

    assert result.exit_code == 1, result.output
    assert json.loads(result.stdout) == {
        "backend": "muscriptor",
        "checkpoint_path": None,
        "status": "acquisition_failed",
    }
    assert expected in result.stderr
    assert raw_detail not in result.output


def test_prepare_backend_muscriptor_rejects_archive() -> None:
    result = CliRunner().invoke(
        main,
        ["benchmark", "prepare-backend", "--backend", "muscriptor", "--archive", "checkpoint.zip"],
    )

    assert result.exit_code == 2
    assert result.stdout == ""
    assert "--archive" in result.stderr
    assert "muscriptor" in result.stderr


def _descriptor() -> object:
    payload = {
        "architecture_id": "magenta-oaf-model-tpu-drums-v1",
        "backend_id": OAF_BACKEND_ID,
        "descriptor_schema": OAF_DESCRIPTOR_SCHEMA,
        "model_id": "magenta-egmd-ckpt-569400-v1",
        "native_metadata_schema_id": "magenta-oaf-native-metadata-v1",
        "native_output_space_id": "magenta-oaf-midi88-a0-v1",
        "prediction_schema": "crux.drum-prediction-events/v2",
        "training_data_map_id": "magenta-egmd-data-8hit-94529798-v1",
        "upstream_source_commit": "94529798dfbbb14c27ddfd76f23027dc8e2ce185",
    }
    return build_descriptor(payload, frozenset(payload), OAF_DESCRIPTOR_SCHEMA)


def _audio(tmp_path: Path) -> CanonicalAudio:
    content = (
        struct.pack("<4sI4s", b"RIFF", 40, b"WAVE")
        + struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, 44100, 88200, 2, 16)
        + struct.pack("<4sI", b"data", 4)
        + b"\x00\x00\x00\x00"
    )
    path = tmp_path / "canonical.wav"
    path.write_bytes(content)
    digest = sha256_hex(content)
    return CanonicalAudio(
        path, "oaf-smoke", digest, "oaf-smoke-v1", digest, len(content), 44100, 1, 2, 2
    )


def _prediction(tmp_path: Path) -> NativePrediction:
    audio = _audio(tmp_path)
    events = (
        NativeEvent(
            time_sec=0.5,
            native_class_id="midi_46",
            model_output_bin=25,
            native_midi_note=46,
            native_metadata={"upstream_8hit_group_id": "hihat"},
            confidence=0.75,
            velocity_midi=96,
        ),
        NativeEvent(
            time_sec=1.25,
            native_class_id="midi_75",
            model_output_bin=54,
            native_midi_note=75,
            native_metadata={"upstream_8hit_group_id": "sticks"},
            confidence=0.5,
            velocity_midi=80,
        ),
    )
    return NativePrediction(audio, _descriptor(), events)


@dataclass
class _FakeBackend:
    prediction: NativePrediction

    def descriptor(self):
        return self.prediction.descriptor

    def transcribe(self, audio: CanonicalAudio) -> NativePrediction:
        return NativePrediction(audio, self.prediction.descriptor, self.prediction.events)

    def close(self) -> None:
        return None


class _FakeRegistry:
    def __init__(self, backend: _FakeBackend) -> None:
        self.backend = backend

    def create(self, backend_id: str | None = None, **kwargs: object) -> _FakeBackend:
        assert backend_id == "oaf"
        del kwargs
        return self.backend


class _ControllableClock:
    def __init__(self) -> None:
        self.calls = 0
        self.now = 10.0
        self.inference_stopped = False
        self.post_timer_operations: list[str] = []

    def perf_counter(self) -> float:
        self.calls += 1
        if self.calls == 1:
            return self.now
        if self.calls == 2:
            self.now = 12.0
            self.inference_stopped = True
            return self.now
        raise AssertionError("smoke benchmark timer should stop exactly once")

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_smoke_backend_times_only_backend_inference_and_publishes_v2(
    tmp_path: Path, monkeypatch
) -> None:
    output_root = tmp_path / "input"
    output_root.mkdir()
    prediction = _prediction(output_root)
    import src.cli.benchmark as benchmark_module

    fake_registry = _FakeRegistry(_FakeBackend(prediction))
    clock = _ControllableClock()
    original_map = benchmark_module.map_oaf_prediction
    original_publish = benchmark_module.publish_prediction_artifact

    def map_after_timer_stop(native_prediction: NativePrediction):
        assert clock.inference_stopped
        clock.post_timer_operations.append("mapping")
        clock.advance(100.0)
        return original_map(native_prediction)

    def publish_after_timer_stop(path: Path, mapped_prediction):
        assert clock.inference_stopped
        clock.post_timer_operations.append("publication")
        clock.advance(100.0)
        return original_publish(path, mapped_prediction)

    monkeypatch.setattr(benchmark_module, "default_backend_registry", lambda: fake_registry)
    monkeypatch.setattr(benchmark_module, "map_oaf_prediction", map_after_timer_stop)
    monkeypatch.setattr(benchmark_module, "publish_prediction_artifact", publish_after_timer_stop)
    monkeypatch.setattr(
        benchmark_module,
        "load_model_config",
        lambda: type(
            "Config",
            (),
            {
                "max_input_audio_frames": None,
                "checkpoint": type("Checkpoint", (), {"archive_sha256": "a" * 64})(),
            },
        )(),
    )
    monkeypatch.setattr(
        benchmark_module, "load_direct_audio", lambda *args, **kwargs: prediction.audio
    )
    monkeypatch.setattr(benchmark_module.time, "perf_counter", clock.perf_counter)

    result = CliRunner().invoke(
        main,
        ["benchmark", "smoke-backend", "--backend", "oaf"],
        catch_exceptions=False,
    )

    assert result.exit_code == 0
    summary = json.loads(result.output)
    assert summary["status"] == "ok"
    assert summary["mapped_event_count"] == 1
    assert summary["unmapped_event_count"] == 1
    assert summary["inference_elapsed_seconds"] == 2.0
    assert summary["real_time_factor"] == 2.0 / (
        prediction.audio.audio_frame_count / prediction.audio.sample_rate
    )
    assert clock.calls == 2
    assert clock.post_timer_operations == ["mapping", "publication"]
    assert summary["oracle_status"] == "not_checked"
    prediction_path = Path(summary["prediction_path"])
    assert prediction_path.exists()
    assert b'"schema":"crux.drum-prediction-events/v2"' in prediction_path.read_bytes()


def test_smoke_backend_matches_optional_oracle_and_rejects_missing_or_mismatching(
    tmp_path: Path, monkeypatch
) -> None:
    input_root = tmp_path / "input"
    input_root.mkdir()
    prediction = _prediction(input_root)
    oracle_path = tmp_path / "oracle.json"
    oracle_path.write_bytes(render_smoke_oracle(map_oaf_prediction(prediction)[0]))

    import src.cli.benchmark as benchmark_module

    fake_registry = _FakeRegistry(_FakeBackend(prediction))
    monkeypatch.setattr(benchmark_module, "default_backend_registry", lambda: fake_registry)
    monkeypatch.setattr(
        benchmark_module,
        "load_model_config",
        lambda: type(
            "Config",
            (),
            {
                "max_input_audio_frames": None,
                "checkpoint": type("Checkpoint", (), {"archive_sha256": "a" * 64})(),
            },
        )(),
    )
    monkeypatch.setattr(
        benchmark_module, "load_direct_audio", lambda *args, **kwargs: prediction.audio
    )
    monkeypatch.setattr(benchmark_module.time, "perf_counter", iter((10.0, 12.0)).__next__)

    matching = CliRunner().invoke(
        main,
        ["benchmark", "smoke-backend", "--backend", "oaf", "--oracle", str(oracle_path)],
        catch_exceptions=False,
    )
    assert matching.exit_code == 0
    assert json.loads(matching.output)["oracle_status"] == "matched"

    missing = CliRunner().invoke(
        main,
        ["benchmark", "smoke-backend", "--backend", "oaf", "--oracle", str(tmp_path / "missing")],
    )
    assert missing.exit_code != 0

    oracle_path.write_bytes(oracle_path.read_bytes().replace(b"midi_46", b"midi_47"))
    monkeypatch.setattr(benchmark_module.time, "perf_counter", iter((10.0, 12.0)).__next__)
    mismatching = CliRunner().invoke(
        main,
        ["benchmark", "smoke-backend", "--backend", "oaf", "--oracle", str(oracle_path)],
    )
    assert mismatching.exit_code != 0


def test_smoke_backend_compares_oracle_to_canonical_published_prediction(
    tmp_path: Path, monkeypatch
) -> None:
    input_root = tmp_path / "input"
    input_root.mkdir()
    base_prediction = _prediction(input_root)
    raw_prediction = replace(
        base_prediction,
        events=(
            replace(
                base_prediction.events[0],
                time_sec=0.123456789,
                confidence=0.987654321,
            ),
            *base_prediction.events[1:],
        ),
    )
    mapped_prediction = map_oaf_prediction(raw_prediction)[0]
    oracle_source_path = tmp_path / "oracle-source.jsonl"
    publish_prediction_artifact(oracle_source_path, mapped_prediction)
    canonical_prediction = read_prediction_artifact(oracle_source_path.read_bytes()).prediction
    oracle_path = tmp_path / "oracle.json"
    oracle_path.write_bytes(render_smoke_oracle(canonical_prediction))

    assert mapped_prediction.events[0].native.time_sec == 0.123456789
    assert canonical_prediction.events[0].native.time_sec == 0.123457
    assert mapped_prediction.events[0].native.confidence == 0.987654321
    assert canonical_prediction.events[0].native.confidence == 0.987654

    import src.cli.benchmark as benchmark_module

    fake_registry = _FakeRegistry(_FakeBackend(raw_prediction))
    monkeypatch.setattr(benchmark_module, "default_backend_registry", lambda: fake_registry)
    monkeypatch.setattr(
        benchmark_module,
        "load_model_config",
        lambda: type(
            "Config",
            (),
            {
                "max_input_audio_frames": None,
                "checkpoint": type("Checkpoint", (), {"archive_sha256": "a" * 64})(),
            },
        )(),
    )
    monkeypatch.setattr(
        benchmark_module, "load_direct_audio", lambda *args, **kwargs: raw_prediction.audio
    )
    monkeypatch.setattr(benchmark_module.time, "perf_counter", iter((10.0, 12.0)).__next__)
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(
        main,
        ["benchmark", "smoke-backend", "--backend", "oaf", "--oracle", str(oracle_path)],
    )

    assert result.exit_code == 0
    summary = json.loads(result.output)
    assert summary["oracle_status"] == "matched"
    persisted = Path(summary["prediction_path"]).read_bytes()
    assert summary["prediction_sha256"] == sha256_hex(persisted)
    assert read_prediction_artifact(persisted).prediction == canonical_prediction


@pytest.mark.parametrize("limit", [None, 3])
def test_prepare_stem_pilot_inputs_builds_request(tmp_path: Path, monkeypatch, limit) -> None:
    from src.benchmark import stem_pilot_inputs

    paths = {
        "scope": tmp_path / "scope.json",
        "reference_manifest": tmp_path / "reference.jsonl",
        "timing_manifest": tmp_path / "timing.jsonl",
        "cache_dir": tmp_path / "sources",
        "output_root": tmp_path / "prepared",
        "spleeter_lock": tmp_path / "spleeter.json",
        "spleeter_interpreter": tmp_path / "spleeter-venv/bin/python",
        "spleeter_model_root": tmp_path / "spleeter-models",
        "htdemucs_lock": tmp_path / "htdemucs.json",
        "htdemucs_interpreter": tmp_path / "htdemucs-venv/bin/python",
        "htdemucs_model_root": tmp_path / "htdemucs-models",
    }
    manifests = {
        view: paths["output_root"] / view / "prepared-input-manifest.json"
        for view in ("full_mix", "spleeter", "htdemucs")
    }
    prepare = Mock(return_value=manifests)
    monkeypatch.setattr(stem_pilot_inputs, "prepare_stem_pilot_inputs", prepare)
    args = ["benchmark", "prepare-stem-pilot-inputs"]
    for name, path in paths.items():
        args.extend(("--" + name.replace("_", "-"), str(path)))
    if limit is not None:
        args.extend(("--limit", str(limit)))

    result = CliRunner().invoke(main, args, catch_exceptions=False)

    assert result.exit_code == 0, result.output
    prepare.assert_called_once_with(**paths, limit=limit)
    assert json.loads(result.stdout) == {view: str(path) for view, path in manifests.items()}


@pytest.mark.parametrize("prepared", [False, True])
def test_run_oaf_corpus_builds_request_and_emits_quantized_canonical_summary(
    tmp_path: Path, monkeypatch, prepared: bool
) -> None:
    import src.benchmark.oaf_corpus_run as runner_module

    manifest_path = tmp_path / "hpa324.jsonl"
    timing_manifest_path = tmp_path / "hpa323.jsonl"
    cache_dir = tmp_path / "cache"
    output_dir = tmp_path / "output"
    prepared_manifest = tmp_path / "prepared.json" if prepared else None
    run_path = output_dir / "runs" / "run-123" / "run.json"
    reports_path = output_dir / "runs" / "run-123" / "reports"
    captured: list[object] = []

    def fake_run(request: object) -> OafCorpusRunOutcome:
        captured.append(request)
        return OafCorpusRunOutcome(
            overall_status="complete",
            exit_code=0,
            run_id="run-123",
            run_path=run_path,
            reports_path=reports_path,
            success_count=2,
            failed_count=0,
            skipped_count=0,
            quarantined_count=0,
            aggregate_rtf=1.23456789,
            projected_full_wall_time_sec=12.34567891,
            scoring_wall_seconds=0.1234567 if prepared else None,
        )

    monkeypatch.setattr(runner_module, "run_oaf_corpus", fake_run)
    result = CliRunner().invoke(
        main,
        [
            "benchmark",
            "run-oaf-corpus",
            "--manifest",
            str(manifest_path),
            "--timing-manifest",
            str(timing_manifest_path),
            "--cache-dir",
            str(cache_dir),
            "--output-dir",
            str(output_dir),
            "--include-simfile-id",
            "10",
            "--include-simfile-id",
            "20",
            "--exclude-simfile-id",
            "30",
            "--resume",
            *(["--prepared-input-manifest", str(prepared_manifest)] if prepared else []),
        ],
        catch_exceptions=False,
    )

    assert result.exit_code == 0
    assert len(captured) == 1
    request = captured[0]
    assert request.reference_manifest_path == manifest_path
    assert request.timing_manifest_path == timing_manifest_path
    assert request.cache_dir == cache_dir
    assert request.output_dir == output_dir
    assert request.include_simfile_ids == (10, 20)
    assert request.exclude_simfile_ids == (30,)
    assert request.resume is True
    assert request.prepared_input_manifest_path == prepared_manifest

    summary = json.loads(result.output)
    if prepared:
        assert summary.pop("scoring_wall_seconds") == 0.123457
    assert set(summary) == {
        "aggregate_rtf",
        "exit_code",
        "failed_count",
        "projected_full_wall_time_sec",
        "quarantined_count",
        "reports_path",
        "run_id",
        "run_path",
        "skipped_count",
        "status",
        "success_count",
    }
    assert summary["status"] == "complete"
    assert summary["exit_code"] == 0
    assert summary["aggregate_rtf"] == 1.234568
    assert summary["projected_full_wall_time_sec"] == 12.345679
    assert summary["run_path"] == str(run_path)
    assert summary["reports_path"] == str(reports_path)


def test_run_oaf_corpus_preserves_domain_preflight_exit_code(tmp_path: Path, monkeypatch) -> None:
    import src.benchmark.oaf_corpus_run as runner_module

    def fake_run(_request: object) -> OafCorpusRunOutcome:
        return OafCorpusRunOutcome(
            overall_status="failed",
            exit_code=2,
            run_id=None,
            run_path=None,
            reports_path=None,
            success_count=0,
            failed_count=0,
            skipped_count=0,
            quarantined_count=0,
            aggregate_rtf=None,
            projected_full_wall_time_sec=None,
        )

    monkeypatch.setattr(runner_module, "run_oaf_corpus", fake_run)
    result = CliRunner().invoke(
        main,
        [
            "benchmark",
            "run-oaf-corpus",
            "--manifest",
            str(tmp_path / "hpa324.jsonl"),
            "--timing-manifest",
            str(tmp_path / "hpa323.jsonl"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--output-dir",
            str(tmp_path / "output"),
            "--include-simfile-id",
            "10",
            "--include-simfile-id",
            "10",
        ],
        catch_exceptions=False,
    )

    assert result.exit_code == 2
    assert "Usage:" not in result.output
    summary = json.loads(result.output)
    assert summary["status"] == "failed"
    assert summary["exit_code"] == 2
    assert summary["run_id"] is None
    assert summary["run_path"] is None
    assert summary["reports_path"] is None
    assert summary["success_count"] == 0
    assert summary["failed_count"] == 0
    assert summary["skipped_count"] == 0
    assert summary["quarantined_count"] == 0
    assert summary["aggregate_rtf"] is None
    assert summary["projected_full_wall_time_sec"] is None


def _oaf_corpus_cli_args(tmp_path: Path) -> list[str]:
    return [
        "benchmark",
        "run-oaf-corpus",
        "--manifest",
        str(tmp_path / "reference.jsonl"),
        "--timing-manifest",
        str(tmp_path / "timing.jsonl"),
        "--cache-dir",
        str(tmp_path / "cache"),
        "--output-dir",
        str(tmp_path / "output"),
    ]


@pytest.mark.parametrize("backend", ["oaf", "oaf-tf215"])
def test_run_oaf_corpus_emits_bounded_preflight_failure(
    tmp_path: Path, monkeypatch, backend
) -> None:
    import src.benchmark.oaf_corpus_run as runner_module

    def bad_manifest(_):
        raise ValueError("broken\x00manifest " + "x" * 540)

    monkeypatch.setattr(runner_module, "load_reference_set_manifest", bad_manifest)
    args = [*_oaf_corpus_cli_args(tmp_path), "--backend", backend]
    if backend == "oaf-tf215":
        args.extend(["--python311", "venv/bin/python", "--runtime-root", "scratch/runtime"])
    result = CliRunner().invoke(main, args, catch_exceptions=False)
    assert result.exit_code == 2
    assert result.stderr == ""
    summary = json.loads(result.stdout)
    assert summary["status"] == "failed"
    assert summary["failure_code"] == "preflight_failed"
    assert summary["failure_detail"].startswith("broken manifest ")
    assert len(summary["failure_detail"]) == 512
    assert summary["run_path"] is None


def test_run_oaf_corpus_dispatches_candidate_with_checkpoint_override(
    tmp_path: Path, monkeypatch
) -> None:
    import src.benchmark.oaf_corpus_run as runner_module

    def run(request):
        assert request.backend == "oaf-tf215"
        assert request.python311 == Path("venv/bin/python")
        assert request.runtime_root == Path("scratch/runtime")
        assert request.checkpoint_cache == Path("checkpoints")
        return runner_module._fatal_outcome()

    monkeypatch.setattr(runner_module, "run_oaf_corpus", run)
    result = CliRunner().invoke(
        main,
        [
            *_oaf_corpus_cli_args(tmp_path),
            "--backend",
            "oaf-tf215",
            "--python311",
            "venv/bin/python",
            "--runtime-root",
            "scratch/runtime",
            "--checkpoint-cache",
            "checkpoints",
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 2
    assert result.stderr == ""
    assert json.loads(result.stdout)["status"] == "failed"


@pytest.mark.parametrize(
    "extra_flags, detail",
    [
        (["--backend", "oaf-tf215", "--runtime-root", "scratch/runtime"], "--python311"),
        (["--backend", "oaf-tf215", "--python311", "venv/bin/python"], "--runtime-root"),
        (["--checkpoint-cache", "checkpoints"], "--backend oaf-tf215"),
    ],
)
def test_run_oaf_corpus_rejects_incomplete_or_incompatible_backend_flags(
    tmp_path: Path, monkeypatch, extra_flags, detail
) -> None:
    import src.benchmark.oaf_corpus_run as runner_module

    def unexpected_run(_):
        pytest.fail("invalid backend flags must be rejected before dispatch")

    monkeypatch.setattr(runner_module, "run_oaf_corpus", unexpected_run)
    result = CliRunner().invoke(
        main, [*_oaf_corpus_cli_args(tmp_path), *extra_flags], catch_exceptions=False
    )
    assert result.exit_code == 2
    assert result.stdout == ""
    assert "Usage:" in result.stderr
    assert detail in result.stderr


def test_run_oaf_corpus_overlap_scope_is_canonical_fatal(tmp_path: Path, monkeypatch) -> None:
    import src.benchmark.oaf_corpus_run as runner_module

    def unexpected_run(_request: object) -> OafCorpusRunOutcome:
        raise AssertionError("domain runner must not run for invalid request scope")

    monkeypatch.setattr(runner_module, "run_oaf_corpus", unexpected_run)
    result = CliRunner().invoke(
        main,
        [
            "benchmark",
            "run-oaf-corpus",
            "--manifest",
            str(tmp_path / "hpa324.jsonl"),
            "--timing-manifest",
            str(tmp_path / "hpa323.jsonl"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--output-dir",
            str(tmp_path / "output"),
            "--include-simfile-id",
            "10",
            "--exclude-simfile-id",
            "10",
        ],
    )

    assert result.exit_code == 2
    assert json.loads(result.output)["exit_code"] == 2
    assert json.loads(result.output)["status"] == "failed"


def test_run_oaf_corpus_non_positive_scope_is_canonical_fatal(tmp_path: Path, monkeypatch) -> None:
    import src.benchmark.oaf_corpus_run as runner_module

    def unexpected_run(_request: object) -> OafCorpusRunOutcome:
        raise AssertionError("domain runner must not run for invalid request scope")

    monkeypatch.setattr(runner_module, "run_oaf_corpus", unexpected_run)
    result = CliRunner().invoke(
        main,
        [
            "benchmark",
            "run-oaf-corpus",
            "--manifest",
            str(tmp_path / "hpa324.jsonl"),
            "--timing-manifest",
            str(tmp_path / "hpa323.jsonl"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--output-dir",
            str(tmp_path / "output"),
            "--include-simfile-id",
            "0",
        ],
    )

    assert result.exit_code == 2
    assert json.loads(result.output)["exit_code"] == 2
    assert json.loads(result.output)["status"] == "failed"


@pytest.mark.parametrize("prepared", [False, True])
def test_run_muscriptor_corpus_builds_frozen_request_and_emits_summary(
    tmp_path: Path, monkeypatch, prepared: bool
) -> None:
    import src.benchmark.muscriptor_corpus_run as runner_module
    from src.benchmark.muscriptor_corpus_run import MuscriptorCorpusRunOutcome

    manifest_path = tmp_path / "hpa324.jsonl"
    timing_manifest_path = tmp_path / "hpa323.jsonl"
    cache_dir = tmp_path / "cache"
    output_dir = tmp_path / "output"
    prepared_manifest = tmp_path / "prepared.json" if prepared else None
    run_path = output_dir / "runs" / "run-123" / "run.json"
    reports_path = output_dir / "runs" / "run-123" / "reports"
    captured: list[object] = []

    def fake_run(request: object) -> MuscriptorCorpusRunOutcome:
        captured.append(request)
        return MuscriptorCorpusRunOutcome(
            overall_status="complete",
            exit_code=0,
            run_id="run-123",
            run_path=run_path,
            reports_path=reports_path,
            success_count=2,
            failed_count=0,
            skipped_count=0,
            quarantined_count=0,
            aggregate_rtf=1.23456789,
            projected_full_wall_time_sec=12.34567891,
            peak_process_rss_bytes=123,
            device_peak_memory_bytes=None,
            scoring_wall_seconds=0.1234567 if prepared else None,
        )

    monkeypatch.setattr(runner_module, "run_muscriptor_corpus", fake_run)
    result = CliRunner().invoke(
        main,
        [
            "benchmark",
            "run-muscriptor-corpus",
            "--manifest",
            str(manifest_path),
            "--timing-manifest",
            str(timing_manifest_path),
            "--cache-dir",
            str(cache_dir),
            "--output-dir",
            str(output_dir),
            "--include-simfile-id",
            "10",
            "--include-simfile-id",
            "20",
            "--exclude-simfile-id",
            "30",
            "--resume",
            *(["--prepared-input-manifest", str(prepared_manifest)] if prepared else []),
        ],
        catch_exceptions=False,
    )

    assert result.exit_code == 0
    assert len(captured) == 1
    request = captured[0]
    assert request.reference_manifest_path == manifest_path
    assert request.timing_manifest_path == timing_manifest_path
    assert request.cache_dir == cache_dir
    assert request.output_dir == output_dir
    assert request.include_simfile_ids == (10, 20)
    assert request.exclude_simfile_ids == (30,)
    assert request.resume is True
    assert request.prepared_input_manifest_path == prepared_manifest

    summary = json.loads(result.output)
    if prepared:
        assert summary.pop("scoring_wall_seconds") == 0.123457
    assert set(summary) == {
        "aggregate_rtf",
        "device_peak_memory_bytes",
        "exit_code",
        "failed_count",
        "fatal_reason",
        "peak_process_rss_bytes",
        "projected_full_wall_time_sec",
        "quarantined_count",
        "reports_path",
        "run_id",
        "run_path",
        "skipped_count",
        "status",
        "success_count",
    }
    assert summary["status"] == "complete"
    assert summary["exit_code"] == 0
    assert summary["fatal_reason"] is None
    assert summary["aggregate_rtf"] == 1.234568
    assert summary["projected_full_wall_time_sec"] == 12.345679
    assert summary["peak_process_rss_bytes"] == 123
    assert summary["device_peak_memory_bytes"] is None
    assert summary["run_path"] == str(run_path)
    assert summary["reports_path"] == str(reports_path)


def test_run_muscriptor_corpus_summary_includes_fatal_reason(tmp_path: Path, monkeypatch) -> None:
    import src.benchmark.muscriptor_corpus_run as runner_module
    from src.benchmark.muscriptor_corpus_run import MuscriptorCorpusRunOutcome

    detail = "worker_start_failed: backend construction failed"
    monkeypatch.setattr(
        runner_module,
        "run_muscriptor_corpus",
        lambda request: MuscriptorCorpusRunOutcome(
            overall_status="failed",
            exit_code=2,
            run_id="run-123",
            run_path=tmp_path / "output" / "runs" / "run-123" / "run.json",
            reports_path=None,
            success_count=0,
            failed_count=0,
            skipped_count=0,
            quarantined_count=0,
            aggregate_rtf=None,
            projected_full_wall_time_sec=None,
            fatal_reason=detail,
        ),
    )
    result = CliRunner().invoke(
        main,
        [
            "benchmark",
            "run-muscriptor-corpus",
            "--manifest",
            str(tmp_path / "hpa324.jsonl"),
            "--timing-manifest",
            str(tmp_path / "hpa323.jsonl"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--output-dir",
            str(tmp_path / "output"),
        ],
        catch_exceptions=False,
    )

    assert result.exit_code == 2
    summary = json.loads(result.stdout)
    assert summary["fatal_reason"] == detail
    assert detail in result.stderr


def test_score_muscriptor_reviewed_subset_command_builds_request_and_emits_summary(
    tmp_path: Path, monkeypatch
) -> None:
    import src.benchmark.reviewed_subset as reviewed_module

    run_path = tmp_path / "run.json"
    reference_manifest_path = tmp_path / "hpa324.jsonl"
    timing_manifest_path = tmp_path / "hpa323.jsonl"
    subset_manifest_path = tmp_path / "subset.jsonl"
    output_dir = tmp_path / "reports"
    for path in (
        run_path,
        reference_manifest_path,
        timing_manifest_path,
        subset_manifest_path,
    ):
        path.write_bytes(b"x")
    captured: list[object] = []

    def fake_score(request: object) -> ScoreReviewedSubsetOutcome:
        captured.append(request)
        return ScoreReviewedSubsetOutcome(
            exit_code=0,
            cohort_id="c" * 64,
            reports_path=output_dir,
            success_count=20,
            failed_count=0,
            skipped_count=0,
            quarantined_count=0,
        )

    monkeypatch.setattr(reviewed_module, "score_muscriptor_reviewed_subset", fake_score)
    result = CliRunner().invoke(
        main,
        [
            "benchmark",
            "score-muscriptor-reviewed-subset",
            "--run",
            str(run_path),
            "--manifest",
            str(reference_manifest_path),
            "--timing-manifest",
            str(timing_manifest_path),
            "--subset-manifest",
            str(subset_manifest_path),
            "--output-dir",
            str(output_dir),
        ],
        catch_exceptions=False,
    )

    assert result.exit_code == 0
    assert len(captured) == 1
    request = captured[0]
    assert request.run_path == run_path
    assert request.reference_manifest_path == reference_manifest_path
    assert request.timing_manifest_path == timing_manifest_path
    assert request.subset_manifest_path == subset_manifest_path
    assert request.output_dir == output_dir

    summary = json.loads(result.output)
    assert set(summary) == {
        "cohort_id",
        "exit_code",
        "failed_count",
        "quarantined_count",
        "reports_path",
        "skipped_count",
        "success_count",
    }
    assert summary["cohort_id"] == "c" * 64
    assert summary["success_count"] == 20
    assert summary["reports_path"] == str(output_dir)


def test_reviewed_subset_commands_declare_exact_options() -> None:
    expected_options = {
        "prepare-reviewed-subset": {
            "--manifest",
            "--timing-manifest",
            "--output-file",
            "--prior-ledger",
        },
        "finalize-reviewed-subset": {
            "--manifest",
            "--timing-manifest",
            "--review-file",
            "--output-dir",
            "--prior-ledger",
        },
        "score-oaf-reviewed-subset": {
            "--run",
            "--manifest",
            "--timing-manifest",
            "--subset-manifest",
            "--output-dir",
        },
        "run-muscriptor-corpus": {
            "--manifest",
            "--timing-manifest",
            "--cache-dir",
            "--output-dir",
            "--include-simfile-id",
            "--exclude-simfile-id",
            "--prepared-input-manifest",
            "--resume",
        },
        "score-muscriptor-reviewed-subset": {
            "--run",
            "--manifest",
            "--timing-manifest",
            "--subset-manifest",
            "--output-dir",
        },
        "compare-oaf-muscriptor": {
            "--left-run",
            "--right-run",
            "--oaf-run",
            "--muscriptor-run",
            "--left-label",
            "--right-label",
            "--mode",
            "--scope",
            "--manifest",
            "--timing-manifest",
            "--output-dir",
            "--subset-manifest",
        },
        "run-oaf-separation-pilot": {
            "--manifest",
            "--timing-manifest",
            "--subset-manifest",
            "--oaf-run",
            "--cache-dir",
            "--output-dir",
            "--spleeter-python",
            "--demucs-python",
            "--spleeter-model-root",
            "--demucs-model-root",
            "--resume",
        },
        "finalize-oaf-separation-pilot": {
            "--run",
            "--subset-manifest",
            "--output-manifest",
            "--decision",
            "--rationale",
        },
    }
    benchmark_group = main.commands["benchmark"]
    for command, expected in expected_options.items():
        declared = {
            opt
            for param in benchmark_group.commands[command].params
            if isinstance(param, click.Option)
            for opt in param.opts
            if opt.startswith("--")
        }
        message = f"{command} declared options {sorted(declared)}"
        message += f" != expected {sorted(expected)}"
        assert declared == expected, message
        # The help output must agree with the introspected option set and must
        # not advertise any unsupported selector such as --model-path.
        result = CliRunner().invoke(main, ["benchmark", command, "--help"])
        assert result.exit_code == 0
        for option in expected:
            assert option in result.output
        assert "--model-path" not in result.output
        for selector in (
            "--seed",
            "--count",
            "--threshold",
            "--model",
            "--backend",
            "--model-size",
            "--device",
            "--dtype",
            "--temperature",
            "--beam",
            "--instrument",
            "--map-version",
            "--model-path",
            "--model-id",
            "--model-lock",
            "--qc",
            "--qc-policy",
            "--tolerance",
            "--tolerance-ms",
            "--full-corpus",
            "--third-separator",
            "--third-separator-python",
            "--cost-rate",
            "--cost-per-minute",
            "--dollar-cost-rate",
        ):
            assert selector not in result.output


def test_separation_pilot_commands_keep_domain_imports_lazy() -> None:
    import subprocess
    import sys

    probe = """
import json
import sys

from click.testing import CliRunner

from src.cli.main import main

for command in ("run-oaf-separation-pilot", "finalize-oaf-separation-pilot"):
    result = CliRunner().invoke(main, ["benchmark", command, "--help"])
    if result.exit_code != 0:
        raise SystemExit(result.output)

print(json.dumps({
    "pilot_imported": "src.benchmark.separation_pilot" in sys.modules,
    "handoff_imported": "src.benchmark.separation_handoff" in sys.modules,
}))
"""
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert json.loads(result.stdout) == {"pilot_imported": False, "handoff_imported": False}


def test_run_oaf_separation_pilot_command_builds_request_and_propagates_partial_exit(
    tmp_path: Path, monkeypatch
) -> None:
    import src.benchmark.separation_pilot as pilot_module
    import src.cli.benchmark as benchmark_module

    manifest = tmp_path / "reference.jsonl"
    timing_manifest = tmp_path / "timing.jsonl"
    subset_manifest = tmp_path / "subset.jsonl"
    oaf_run = tmp_path / "oaf" / "run.json"
    cache_dir = tmp_path / "cache"
    output_dir = tmp_path / "output"
    spleeter_python = tmp_path / "spleeter-python"
    demucs_python = tmp_path / "demucs-python"
    spleeter_model_root = tmp_path / "spleeter-model-root"
    demucs_model_root = tmp_path / "demucs-model-root"
    for path in (manifest, timing_manifest, subset_manifest, spleeter_python, demucs_python):
        path.write_bytes(b"fixture")
    oaf_run.parent.mkdir()
    oaf_run.write_bytes(b"fixture")
    cache_dir.mkdir()
    output_dir.mkdir()
    spleeter_model_root.mkdir()
    demucs_model_root.mkdir()
    captured: list[object] = []
    run_path = output_dir / "runs" / "pilot" / "run.json"
    monkeypatch.setattr(benchmark_module, "_current_crux_commit", lambda: "a" * 40)

    def fake_run(request: object) -> pilot_module.OafSeparationPilotOutcome:
        captured.append(request)
        return pilot_module.OafSeparationPilotOutcome(
            overall_status="partial",
            exit_code=1,
            run_id="oaf-separation-1234567890abcdef",
            run_path=run_path,
            reports_path=run_path.parent / "reports",
            full_mix_reports_path=run_path.parent / "full-mix-reports",
            success_count=3,
            failed_count=1,
            skipped_count=2,
            quarantined_count=4,
            failure_code=None,
        )

    monkeypatch.setattr(pilot_module, "run_oaf_separation_pilot", fake_run)
    result = CliRunner().invoke(
        main,
        [
            "benchmark",
            "run-oaf-separation-pilot",
            "--manifest",
            str(manifest),
            "--timing-manifest",
            str(timing_manifest),
            "--subset-manifest",
            str(subset_manifest),
            "--oaf-run",
            str(oaf_run),
            "--cache-dir",
            str(cache_dir),
            "--output-dir",
            str(output_dir),
            "--spleeter-python",
            str(spleeter_python),
            "--demucs-python",
            str(demucs_python),
            "--spleeter-model-root",
            str(spleeter_model_root),
            "--demucs-model-root",
            str(demucs_model_root),
            "--resume",
        ],
        catch_exceptions=False,
    )

    assert result.exit_code == 1
    assert len(captured) == 1
    request = captured[0]
    assert request.reference_manifest_path == manifest
    assert request.timing_manifest_path == timing_manifest
    assert request.subset_manifest_path == subset_manifest
    assert request.oaf_run_path == oaf_run
    assert request.cache_dir == cache_dir
    assert request.output_dir == output_dir
    assert request.spleeter_python == spleeter_python
    assert request.demucs_python == demucs_python
    assert request.spleeter_model_root == spleeter_model_root
    assert request.demucs_model_root == demucs_model_root
    assert request.resume is True
    assert request.crux_commit == "a" * 40
    assert json.loads(result.output) == {
        "exit_code": 1,
        "failed_count": 1,
        "failure_code": None,
        "full_mix_reports_path": str(run_path.parent / "full-mix-reports"),
        "quarantined_count": 4,
        "reports_path": str(run_path.parent / "reports"),
        "run_id": "oaf-separation-1234567890abcdef",
        "run_path": str(run_path),
        "skipped_count": 2,
        "status": "partial",
        "success_count": 3,
    }


def test_current_crux_commit_accepts_canonical_git_revision(
    monkeypatch,
) -> None:
    import src.cli.benchmark as benchmark_module

    class Result:
        stdout = "a" * 40 + "\n"

    monkeypatch.setattr(benchmark_module.subprocess, "run", lambda *_args, **_kwargs: Result())

    assert benchmark_module._current_crux_commit() == "a" * 40


def test_run_oaf_separation_pilot_command_preserves_complete_and_fatal_exit_codes(
    tmp_path: Path, monkeypatch
) -> None:
    import src.benchmark.separation_pilot as pilot_module
    import src.cli.benchmark as benchmark_module

    monkeypatch.setattr(benchmark_module, "_current_crux_commit", lambda: "a" * 40)
    outcomes = [
        pilot_module.OafSeparationPilotOutcome(
            overall_status="complete",
            exit_code=0,
            run_id="oaf-separation-1234567890abcdef",
            run_path=tmp_path / "complete.json",
            reports_path=None,
            full_mix_reports_path=None,
            success_count=20,
            failed_count=0,
            skipped_count=0,
            quarantined_count=0,
            failure_code=None,
        ),
        pilot_module.OafSeparationPilotOutcome(
            overall_status="failed",
            exit_code=2,
            run_id=None,
            run_path=None,
            reports_path=None,
            full_mix_reports_path=None,
            success_count=0,
            failed_count=0,
            skipped_count=0,
            quarantined_count=0,
            failure_code="separator_environment_mismatch",
        ),
    ]

    def fake_run(_request: object) -> pilot_module.OafSeparationPilotOutcome:
        return outcomes.pop(0)

    monkeypatch.setattr(pilot_module, "run_oaf_separation_pilot", fake_run)
    args = [
        "benchmark",
        "run-oaf-separation-pilot",
        "--manifest",
        str(tmp_path / "reference.jsonl"),
        "--timing-manifest",
        str(tmp_path / "timing.jsonl"),
        "--subset-manifest",
        str(tmp_path / "subset.jsonl"),
        "--oaf-run",
        str(tmp_path / "oaf-run.json"),
        "--cache-dir",
        str(tmp_path / "cache"),
        "--output-dir",
        str(tmp_path / "output"),
        "--spleeter-python",
        str(tmp_path / "spleeter-python"),
        "--demucs-python",
        str(tmp_path / "demucs-python"),
        "--spleeter-model-root",
        str(tmp_path / "spleeter-model-root"),
        "--demucs-model-root",
        str(tmp_path / "demucs-model-root"),
    ]

    complete = CliRunner().invoke(main, args, catch_exceptions=False)
    fatal = CliRunner().invoke(main, args, catch_exceptions=False)

    assert complete.exit_code == 0
    assert json.loads(complete.output)["exit_code"] == 0
    assert json.loads(complete.output)["failure_code"] is None
    assert fatal.exit_code == 2
    fatal_payload = json.loads(fatal.output)
    assert fatal_payload == {
        "exit_code": 2,
        "failed_count": 0,
        "failure_code": "separator_environment_mismatch",
        "full_mix_reports_path": None,
        "quarantined_count": 0,
        "reports_path": None,
        "run_id": None,
        "run_path": None,
        "skipped_count": 0,
        "status": "failed",
        "success_count": 0,
    }
    assert fatal_payload["failure_code"] in {
        "separator_lock_companion_mismatch",
        "separator_interpreter_mismatch",
        "separator_environment_mismatch",
        "separator_model_root_invalid",
        "separator_environment_probe_failed",
    }


def test_run_oaf_separation_pilot_command_sanitizes_native_fatal_detail(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import src.benchmark.separation_pilot as pilot_module
    import src.cli.benchmark as benchmark_module
    from src.benchmark.separators import SeparatorExecutionError
    from tests.benchmark.reviewed_subset_fixtures import build_reviewed_subset_oaf_fixture
    from tests.benchmark.test_separation_pilot import _subset_path, _task6_seams

    fixture = build_reviewed_subset_oaf_fixture(tmp_path, eligible_count=20, failed_count=0)
    subset_manifest = _subset_path(tmp_path, fixture)
    calls = _task6_seams(tmp_path, fixture, monkeypatch)
    del calls

    private_runtime_path = (tmp_path / "private-runtime" / "spleeter" / "python").resolve()

    def failing_attest(*_args: object, **_kwargs: object) -> object:
        raise SeparatorExecutionError(
            "separator_environment_mismatch",
            f"private runtime detail: {private_runtime_path}",
        )

    monkeypatch.setattr(pilot_module, "attest_separator_runtime", failing_attest)
    monkeypatch.setattr(benchmark_module, "_current_crux_commit", lambda: "a" * 40)
    args = [
        "benchmark",
        "run-oaf-separation-pilot",
        "--manifest",
        str(fixture.reference_manifest_path),
        "--timing-manifest",
        str(fixture.timing_manifest_path),
        "--subset-manifest",
        str(subset_manifest),
        "--oaf-run",
        str(fixture.run_path),
        "--cache-dir",
        str(tmp_path / "cache"),
        "--output-dir",
        str(tmp_path / "separation-output"),
        "--spleeter-python",
        str(private_runtime_path),
        "--demucs-python",
        str(tmp_path / "private-runtime" / "demucs" / "python"),
        "--spleeter-model-root",
        str(tmp_path / "private-runtime" / "spleeter-model-root"),
        "--demucs-model-root",
        str(tmp_path / "private-runtime" / "demucs-model-root"),
    ]

    result = CliRunner().invoke(main, args, catch_exceptions=False)

    assert result.exit_code == 2
    assert json.loads(result.output) == {
        "exit_code": 2,
        "failed_count": 0,
        "failure_code": "separator_environment_mismatch",
        "full_mix_reports_path": None,
        "quarantined_count": 0,
        "reports_path": None,
        "run_id": None,
        "run_path": None,
        "skipped_count": 0,
        "status": "failed",
        "success_count": 0,
    }
    assert str(private_runtime_path) not in result.output
    assert "private runtime detail" not in result.output


def test_finalize_oaf_separation_pilot_command_publishes_manifest_summary(
    tmp_path: Path, monkeypatch
) -> None:
    import src.benchmark.separation_handoff as handoff_module

    run_path = tmp_path / "run.json"
    subset_manifest = tmp_path / "subset.jsonl"
    output_manifest = tmp_path / "handoff.jsonl"
    run_path.write_bytes(b"fixture")
    subset_manifest.write_bytes(b"fixture")
    published_path = tmp_path / "manifests" / ("a" * 64 + ".jsonl")
    published = type(
        "Published",
        (),
        {"path": published_path, "manifest_sha256": "a" * 64},
    )()
    captured: list[object] = []

    def fake_finalize(request: object) -> handoff_module.FinalizeSeparationPilotOutcome:
        captured.append(request)
        return handoff_module.FinalizeSeparationPilotOutcome(exit_code=0, manifest=published)

    monkeypatch.setattr(handoff_module, "finalize_separation_pilot", fake_finalize)
    result = CliRunner().invoke(
        main,
        [
            "benchmark",
            "finalize-oaf-separation-pilot",
            "--run",
            str(run_path),
            "--subset-manifest",
            str(subset_manifest),
            "--output-manifest",
            str(output_manifest),
            "--decision",
            "use_htdemucs",
            "--rationale",
            "The retained evidence supports the reviewed HTDemucs choice.",
        ],
        catch_exceptions=False,
    )

    assert result.exit_code == 0
    assert len(captured) == 1
    request = captured[0]
    assert request.run_path == run_path
    assert request.subset_manifest_path == subset_manifest
    assert request.output_manifest == output_manifest
    assert request.decision == "use_htdemucs"
    assert request.rationale == "The retained evidence supports the reviewed HTDemucs choice."
    assert json.loads(result.output) == {
        "exit_code": 0,
        "manifest_path": str(published_path),
        "manifest_sha256": "a" * 64,
        "failure_reason": None,
    }


def test_finalize_oaf_separation_pilot_command_rejects_unpublished_success(
    tmp_path: Path, monkeypatch
) -> None:
    import src.benchmark.separation_handoff as handoff_module

    run_path = tmp_path / "run.json"
    subset_manifest = tmp_path / "subset.jsonl"
    output_manifest = tmp_path / "handoff.jsonl"
    run_path.write_bytes(b"fixture")
    subset_manifest.write_bytes(b"fixture")

    def fake_finalize(_request: object) -> handoff_module.FinalizeSeparationPilotOutcome:
        return handoff_module.FinalizeSeparationPilotOutcome(exit_code=0, manifest=None)

    monkeypatch.setattr(handoff_module, "finalize_separation_pilot", fake_finalize)
    result = CliRunner().invoke(
        main,
        [
            "benchmark",
            "finalize-oaf-separation-pilot",
            "--run",
            str(run_path),
            "--subset-manifest",
            str(subset_manifest),
            "--output-manifest",
            str(output_manifest),
            "--decision",
            "keep_full_mix",
            "--rationale",
            "No immutable decision artifact was published.",
        ],
        catch_exceptions=False,
    )

    assert result.exit_code == 2
    payload = json.loads(result.output)
    assert payload["exit_code"] == 2
    assert payload["manifest_path"] is None
    assert payload["manifest_sha256"] is None
    assert payload["failure_reason"] is None


def test_prepare_reviewed_subset_command_builds_request_and_emits_canonical_summary(
    tmp_path: Path, monkeypatch
) -> None:
    import src.benchmark.reviewed_subset as reviewed_module

    reference_manifest_path = tmp_path / "hpa324.jsonl"
    timing_manifest_path = tmp_path / "hpa323.jsonl"
    prior_ledger_path = tmp_path / "prior.csv"
    output_file = tmp_path / "prepared.csv"
    for path in (reference_manifest_path, timing_manifest_path, prior_ledger_path):
        path.write_bytes(b"x")
    captured: list[object] = []

    def fake_prepare(request: object) -> PrepareReviewedSubsetOutcome:
        captured.append(request)
        return PrepareReviewedSubsetOutcome(
            exit_code=0,
            output_file=output_file,
            candidate_count=30,
            carried_include_count=4,
            replacement_count=26,
        )

    monkeypatch.setattr(reviewed_module, "prepare_reviewed_subset", fake_prepare)
    result = CliRunner().invoke(
        main,
        [
            "benchmark",
            "prepare-reviewed-subset",
            "--manifest",
            str(reference_manifest_path),
            "--timing-manifest",
            str(timing_manifest_path),
            "--output-file",
            str(output_file),
            "--prior-ledger",
            str(prior_ledger_path),
        ],
        catch_exceptions=False,
    )

    assert result.exit_code == 0
    assert len(captured) == 1
    request = captured[0]
    assert request.reference_manifest_path == reference_manifest_path
    assert request.timing_manifest_path == timing_manifest_path
    assert request.output_file == output_file
    assert request.prior_ledger_path == prior_ledger_path

    summary = json.loads(result.output)
    assert set(summary) == {
        "candidate_count",
        "carried_include_count",
        "exit_code",
        "output_file",
        "replacement_count",
    }
    assert summary["exit_code"] == 0
    assert summary["candidate_count"] == 30
    assert summary["carried_include_count"] == 4
    assert summary["replacement_count"] == 26
    assert summary["output_file"] == str(output_file)

    captured.clear()
    omitted = CliRunner().invoke(
        main,
        [
            "benchmark",
            "prepare-reviewed-subset",
            "--manifest",
            str(reference_manifest_path),
            "--timing-manifest",
            str(timing_manifest_path),
            "--output-file",
            str(output_file),
        ],
        catch_exceptions=False,
    )
    assert omitted.exit_code == 0
    assert len(captured) == 1
    assert captured[0].prior_ledger_path is None


def test_finalize_reviewed_subset_command_builds_request_and_emits_canonical_summary(
    tmp_path: Path, monkeypatch
) -> None:
    import src.benchmark.reviewed_subset as reviewed_module

    reference_manifest_path = tmp_path / "hpa324.jsonl"
    timing_manifest_path = tmp_path / "hpa323.jsonl"
    review_file = tmp_path / "review.csv"
    output_dir = tmp_path / "subset"
    for path in (reference_manifest_path, timing_manifest_path, review_file):
        path.write_bytes(b"x")
    manifest = PublishedManifest(
        corpus_version="sha256:" + "a" * 64,
        manifest_sha256="b" * 64,
        relative_path="manifests/" + "b" * 64 + ".jsonl",
        path=output_dir / "manifests" / ("b" * 64 + ".jsonl"),
        latest_path=output_dir / "latest.json",
    )
    review_ledger_path = output_dir / "review-ledger.csv"
    captured: list[object] = []

    def fake_finalize(request: object) -> FinalizeReviewedSubsetOutcome:
        captured.append(request)
        return FinalizeReviewedSubsetOutcome(
            exit_code=0,
            manifest=manifest,
            review_ledger_path=review_ledger_path,
            included_count=20,
            excluded_count=10,
        )

    monkeypatch.setattr(reviewed_module, "finalize_reviewed_subset", fake_finalize)
    result = CliRunner().invoke(
        main,
        [
            "benchmark",
            "finalize-reviewed-subset",
            "--manifest",
            str(reference_manifest_path),
            "--timing-manifest",
            str(timing_manifest_path),
            "--review-file",
            str(review_file),
            "--output-dir",
            str(output_dir),
        ],
        catch_exceptions=False,
    )

    assert result.exit_code == 0
    assert len(captured) == 1
    request = captured[0]
    assert request.reference_manifest_path == reference_manifest_path
    assert request.timing_manifest_path == timing_manifest_path
    assert request.review_file == review_file
    assert request.output_dir == output_dir
    assert request.prior_ledger_path is None

    summary = json.loads(result.output)
    assert set(summary) == {
        "excluded_count",
        "exit_code",
        "included_count",
        "manifest_path",
        "review_ledger_path",
    }
    assert summary["manifest_path"] == str(manifest.path)
    assert summary["review_ledger_path"] == str(review_ledger_path)
    assert summary["included_count"] == 20
    assert summary["excluded_count"] == 10


def test_score_oaf_reviewed_subset_command_builds_request_and_emits_canonical_summary(
    tmp_path: Path, monkeypatch
) -> None:
    import src.benchmark.reviewed_subset as reviewed_module

    run_path = tmp_path / "run.json"
    reference_manifest_path = tmp_path / "hpa324.jsonl"
    timing_manifest_path = tmp_path / "hpa323.jsonl"
    subset_manifest_path = tmp_path / "subset.jsonl"
    output_dir = tmp_path / "reports"
    for path in (
        run_path,
        reference_manifest_path,
        timing_manifest_path,
        subset_manifest_path,
    ):
        path.write_bytes(b"x")
    captured: list[object] = []

    def fake_score(request: object) -> ScoreReviewedSubsetOutcome:
        captured.append(request)
        return ScoreReviewedSubsetOutcome(
            exit_code=0,
            cohort_id="c" * 64,
            reports_path=output_dir,
            success_count=20,
            failed_count=0,
            skipped_count=0,
            quarantined_count=0,
        )

    monkeypatch.setattr(reviewed_module, "score_oaf_reviewed_subset", fake_score)
    result = CliRunner().invoke(
        main,
        [
            "benchmark",
            "score-oaf-reviewed-subset",
            "--run",
            str(run_path),
            "--manifest",
            str(reference_manifest_path),
            "--timing-manifest",
            str(timing_manifest_path),
            "--subset-manifest",
            str(subset_manifest_path),
            "--output-dir",
            str(output_dir),
        ],
        catch_exceptions=False,
    )

    assert result.exit_code == 0
    assert len(captured) == 1
    request = captured[0]
    assert request.run_path == run_path
    assert request.reference_manifest_path == reference_manifest_path
    assert request.timing_manifest_path == timing_manifest_path
    assert request.subset_manifest_path == subset_manifest_path
    assert request.output_dir == output_dir

    summary = json.loads(result.output)
    assert set(summary) == {
        "cohort_id",
        "exit_code",
        "failed_count",
        "quarantined_count",
        "reports_path",
        "skipped_count",
        "success_count",
    }
    assert summary["cohort_id"] == "c" * 64
    assert summary["success_count"] == 20
    assert summary["failed_count"] == 0
    assert summary["skipped_count"] == 0
    assert summary["quarantined_count"] == 0
    assert summary["reports_path"] == str(output_dir)


def test_reviewed_subset_commands_propagate_domain_exit_code(tmp_path: Path, monkeypatch) -> None:
    import src.benchmark.reviewed_subset as reviewed_module

    reference_manifest_path = tmp_path / "hpa324.jsonl"
    timing_manifest_path = tmp_path / "hpa323.jsonl"
    review_file = tmp_path / "review.csv"
    run_path = tmp_path / "run.json"
    subset_manifest_path = tmp_path / "subset.jsonl"
    for path in (
        reference_manifest_path,
        timing_manifest_path,
        review_file,
        run_path,
        subset_manifest_path,
    ):
        path.write_bytes(b"x")

    def fake_prepare(_request: object) -> PrepareReviewedSubsetOutcome:
        return PrepareReviewedSubsetOutcome(
            exit_code=2,
            output_file=None,
            candidate_count=0,
            carried_include_count=0,
            replacement_count=0,
        )

    def fake_finalize(_request: object) -> FinalizeReviewedSubsetOutcome:
        return FinalizeReviewedSubsetOutcome(
            exit_code=2,
            manifest=None,
            review_ledger_path=None,
            included_count=0,
            excluded_count=0,
        )

    def fake_score(_request: object) -> ScoreReviewedSubsetOutcome:
        return ScoreReviewedSubsetOutcome(
            exit_code=2,
            cohort_id=None,
            reports_path=None,
            success_count=0,
            failed_count=0,
            skipped_count=0,
            quarantined_count=0,
        )

    monkeypatch.setattr(reviewed_module, "prepare_reviewed_subset", fake_prepare)
    monkeypatch.setattr(reviewed_module, "finalize_reviewed_subset", fake_finalize)
    monkeypatch.setattr(reviewed_module, "score_oaf_reviewed_subset", fake_score)

    prepare = CliRunner().invoke(
        main,
        [
            "benchmark",
            "prepare-reviewed-subset",
            "--manifest",
            str(reference_manifest_path),
            "--timing-manifest",
            str(timing_manifest_path),
            "--output-file",
            str(tmp_path / "prepared.csv"),
        ],
        catch_exceptions=False,
    )
    assert prepare.exit_code == 2
    assert json.loads(prepare.output)["exit_code"] == 2

    finalize = CliRunner().invoke(
        main,
        [
            "benchmark",
            "finalize-reviewed-subset",
            "--manifest",
            str(reference_manifest_path),
            "--timing-manifest",
            str(timing_manifest_path),
            "--review-file",
            str(review_file),
            "--output-dir",
            str(tmp_path / "subset"),
        ],
        catch_exceptions=False,
    )
    assert finalize.exit_code == 2
    assert json.loads(finalize.output)["exit_code"] == 2

    score = CliRunner().invoke(
        main,
        [
            "benchmark",
            "score-oaf-reviewed-subset",
            "--run",
            str(run_path),
            "--manifest",
            str(reference_manifest_path),
            "--timing-manifest",
            str(timing_manifest_path),
            "--subset-manifest",
            str(subset_manifest_path),
            "--output-dir",
            str(tmp_path / "reports"),
        ],
        catch_exceptions=False,
    )
    assert score.exit_code == 2
    assert json.loads(score.output)["exit_code"] == 2


def test_run_oaf_corpus_rejects_out_of_range_id_as_click_error(tmp_path: Path, monkeypatch) -> None:
    import src.benchmark.oaf_corpus_run as runner_module

    def unexpected_run(_request: object) -> OafCorpusRunOutcome:
        raise AssertionError("domain runner must not run for a syntax-range violation")

    monkeypatch.setattr(runner_module, "run_oaf_corpus", unexpected_run)
    result = CliRunner().invoke(
        main,
        [
            "benchmark",
            "run-oaf-corpus",
            "--manifest",
            str(tmp_path / "hpa324.jsonl"),
            "--timing-manifest",
            str(tmp_path / "hpa323.jsonl"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--output-dir",
            str(tmp_path / "output"),
            "--include-simfile-id",
            str(MAX_SIMFILE_ID + 1),
        ],
    )

    assert result.exit_code == 2
    assert "Invalid value for '--include-simfile-id'" in result.output


@pytest.mark.parametrize("pilot", [False, True])
def test_compare_oaf_muscriptor_command_builds_request_and_emits_summary(
    tmp_path: Path, monkeypatch, pilot: bool
) -> None:
    import src.benchmark.muscriptor_comparison as comparison_module

    oaf_run = tmp_path / "oaf" / "run.json"
    muscriptor_run = tmp_path / "muscriptor" / "run.json"
    manifest = tmp_path / "hpa324.jsonl"
    timing_manifest = tmp_path / "hpa323.jsonl"
    scope = tmp_path / "scope.json"
    output_dir = tmp_path / "comparison"
    for path in (oaf_run, muscriptor_run, manifest, timing_manifest, scope):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    captured: list[object] = []

    def fake_compare(request: object):
        captured.append(request)
        return type(
            "Outcome",
            (),
            {
                "exit_code": 0,
                "output_dir": output_dir,
                "pairable_success_count": 7,
                "paired_song_count": 14,
                "paired_class_count": 28,
            },
        )()

    monkeypatch.setattr(comparison_module, "compare_oaf_muscriptor", fake_compare)
    result = CliRunner().invoke(
        main,
        [
            "benchmark",
            "compare-oaf-muscriptor",
            "--left-run" if pilot else "--oaf-run",
            str(oaf_run),
            "--right-run" if pilot else "--muscriptor-run",
            str(muscriptor_run),
            "--manifest",
            str(manifest),
            "--timing-manifest",
            str(timing_manifest),
            "--output-dir",
            str(output_dir),
            *(
                [
                    "--scope",
                    str(scope),
                    "--mode",
                    "same-model",
                    "--left-label",
                    "oaf_full_mix",
                    "--right-label",
                    "oaf_spleeter",
                ]
                if pilot
                else []
            ),
        ],
        catch_exceptions=False,
    )

    assert result.exit_code == 0
    assert len(captured) == 1
    request = captured[0]
    assert request.left_run_path == oaf_run
    assert request.right_run_path == muscriptor_run
    assert request.left_label == ("oaf_full_mix" if pilot else "oaf")
    assert request.right_label == ("oaf_spleeter" if pilot else "muscriptor")
    assert request.mode == ("same-model" if pilot else "same-input")
    assert request.scope_path == (scope if pilot else None)
    assert request.reference_manifest_path == manifest
    assert request.timing_manifest_path == timing_manifest
    assert request.output_dir == output_dir
    assert request.subset_manifest_path is None

    summary = json.loads(result.output)
    assert summary == {
        "exit_code": 0,
        "output_dir": str(output_dir),
        "paired_class_count": 28,
        "paired_song_count": 14,
        "pairable_success_count": 7,
    }


def _paired_comparison_cli_args(tmp_path: Path, output_dir: Path) -> list[str]:
    input_paths = (
        tmp_path / "oaf-run.json",
        tmp_path / "muscriptor-run.json",
        tmp_path / "separation-run.json",
        tmp_path / "idm-run.json",
        tmp_path / "reference.jsonl",
        tmp_path / "timing.jsonl",
        tmp_path / "subset.jsonl",
    )
    for path in input_paths:
        path.write_bytes(b"fixture")
    cache_dir = tmp_path / "separation-cache"
    cache_dir.mkdir()
    return [
        "benchmark",
        "publish-paired-comparisons",
        "--oaf-run",
        str(input_paths[0]),
        "--muscriptor-run",
        str(input_paths[1]),
        "--separation-run",
        str(input_paths[2]),
        "--idm-run",
        str(input_paths[3]),
        "--manifest",
        str(input_paths[4]),
        "--timing-manifest",
        str(input_paths[5]),
        "--subset-manifest",
        str(input_paths[6]),
        "--separation-cache-dir",
        str(cache_dir),
        "--output-dir",
        str(output_dir),
    ]


def test_publish_paired_comparisons_emits_canonical_summary(tmp_path: Path, monkeypatch) -> None:
    import src.benchmark.cross_comparison as comparison_module

    output_dir = tmp_path / "publication"
    expected_counts = {
        "oaf_muscriptor_full_mix": 11,
        "oaf_separation_pilot.spleeter": 12,
        "oaf_separation_pilot.htdemucs": 13,
        "oaf_idm_htdemucs": 14,
    }
    fake_outcome = type(
        "Outcome",
        (),
        {
            "comparison_paths": {
                "oaf_idm_htdemucs": output_dir / "comparisons/oaf-idm",
                "oaf_muscriptor_full_mix": output_dir / "comparisons/oaf-muscriptor",
                "oaf_separation_pilot": output_dir / "comparisons/oaf-separation",
            },
            "headline_matrix_path": output_dir / "headline_matrix.csv",
            "output_dir": output_dir,
            "pairable_success_counts": expected_counts,
        },
    )()
    captured: list[object] = []

    def fake_publish(request: object) -> object:
        captured.append(request)
        return fake_outcome

    monkeypatch.setattr(comparison_module, "publish_cross_comparisons", fake_publish)
    result = CliRunner().invoke(
        main,
        _paired_comparison_cli_args(tmp_path, output_dir),
        catch_exceptions=False,
    )

    assert result.exit_code == 0
    assert result.stderr == ""
    assert len(captured) == 1
    request = captured[0]
    assert request.oaf_run_path == tmp_path / "oaf-run.json"
    assert request.muscriptor_run_path == tmp_path / "muscriptor-run.json"
    assert request.separation_run_path == tmp_path / "separation-run.json"
    assert request.idm_run_path == tmp_path / "idm-run.json"
    assert request.reference_manifest_path == tmp_path / "reference.jsonl"
    assert request.timing_manifest_path == tmp_path / "timing.jsonl"
    assert request.subset_manifest_path == tmp_path / "subset.jsonl"
    assert request.separation_cache_dir == tmp_path / "separation-cache"
    assert request.output_dir == output_dir
    assert json.loads(result.stdout) == {
        "comparison_paths": {
            "oaf_idm_htdemucs": str(output_dir / "comparisons/oaf-idm"),
            "oaf_muscriptor_full_mix": str(output_dir / "comparisons/oaf-muscriptor"),
            "oaf_separation_pilot": str(output_dir / "comparisons/oaf-separation"),
        },
        "exit_code": 0,
        "headline_matrix_path": str(output_dir / "headline_matrix.csv"),
        "output_dir": str(output_dir),
        "pairable_success_counts": expected_counts,
    }


def test_publish_paired_comparisons_emits_integrity_failure(tmp_path: Path, monkeypatch) -> None:
    import src.benchmark.cross_comparison as comparison_module
    from src.benchmark.published_comparison import ComparisonIntegrityError

    def fake_publish(_request: object) -> object:
        raise ComparisonIntegrityError("taxonomy_version mismatch")

    monkeypatch.setattr(comparison_module, "publish_cross_comparisons", fake_publish)
    result = CliRunner().invoke(
        main,
        _paired_comparison_cli_args(tmp_path, tmp_path / "publication"),
        catch_exceptions=False,
    )

    assert result.exit_code == 2
    assert "taxonomy_version mismatch" in result.stderr
    assert json.loads(result.stdout) == {
        "comparison_paths": {},
        "error": "ComparisonIntegrityError",
        "exit_code": 2,
        "headline_matrix_path": None,
        "output_dir": None,
        "pairable_success_counts": {},
    }


def test_publish_paired_comparisons_emits_request_validation_failure(
    tmp_path: Path, monkeypatch
) -> None:
    import src.benchmark.cross_comparison as comparison_module

    def raising_request(**_kwargs: object) -> object:
        raise ValueError("invalid comparison request")

    monkeypatch.setattr(comparison_module, "CrossComparisonRequest", raising_request)
    result = CliRunner().invoke(
        main,
        _paired_comparison_cli_args(tmp_path, tmp_path / "publication"),
        catch_exceptions=False,
    )

    assert result.exit_code == 2
    assert "invalid comparison request" in result.stderr
    assert json.loads(result.stdout) == {
        "comparison_paths": {},
        "error": "ValueError",
        "exit_code": 2,
        "headline_matrix_path": None,
        "output_dir": None,
        "pairable_success_counts": {},
    }


def _idm_pilot_cli_args(tmp_path: Path) -> list[str]:
    return [
        "benchmark",
        "run-idm-pilot",
        "--handoff",
        str(tmp_path / "handoff.jsonl"),
        "--manifest",
        str(tmp_path / "reference.jsonl"),
        "--timing-manifest",
        str(tmp_path / "timing.jsonl"),
        "--separation-artifact-root",
        str(tmp_path / "separation-artifacts"),
        "--stem-cache-root",
        str(tmp_path / "stem-cache"),
        "--output-dir",
        str(tmp_path / "output"),
        "--runtime-python",
        str(tmp_path / "idm-python"),
        "--model-lock",
        str(tmp_path / "model.json"),
        "--model-root",
        str(tmp_path / "model-root"),
        "--resume",
    ]


def test_run_idm_pilot_builds_request_compares_and_emits_canonical_summary(
    tmp_path: Path, monkeypatch
) -> None:
    import src.benchmark.idm_comparison as comparison_module
    import src.benchmark.idm_pilot_run as pilot_module
    import src.cli.benchmark as benchmark_module

    output_dir = tmp_path / "output"
    run_path = output_dir / "runs" / "idm-run" / "run.json"
    reports_path = run_path.parent / "reports"
    comparison_path = output_dir / "comparison"
    captured: list[object] = []

    def fake_run(request: object) -> pilot_module.IdmPilotRunOutcome:
        captured.append(request)
        return pilot_module.IdmPilotRunOutcome(
            overall_status="complete",
            exit_code=0,
            run_id="idm-run",
            run_path=run_path,
            reports_path=reports_path,
            success_count=12,
            failed_count=0,
            skipped_count=0,
            quarantined_count=0,
            native_failure_counts=(),
        )

    comparison_requests: list[object] = []

    def fake_compare(request: object) -> Path:
        comparison_requests.append(request)
        return comparison_path

    monkeypatch.setattr(benchmark_module, "_current_crux_commit", lambda: "a" * 40)
    monkeypatch.setattr(pilot_module, "run_idm_pilot", fake_run)
    monkeypatch.setattr(comparison_module, "compare_oaf_idm", fake_compare)

    result = CliRunner().invoke(main, _idm_pilot_cli_args(tmp_path), catch_exceptions=False)

    assert result.exit_code == 0
    assert len(captured) == 1
    request = captured[0]
    assert request.separation_handoff_path == tmp_path / "handoff.jsonl"
    assert request.reference_manifest_path == tmp_path / "reference.jsonl"
    assert request.timing_manifest_path == tmp_path / "timing.jsonl"
    assert request.separation_artifact_root == tmp_path / "separation-artifacts"
    assert request.stem_cache_root == tmp_path / "stem-cache"
    assert request.output_dir == output_dir
    assert request.runtime_python == tmp_path / "idm-python"
    assert request.model_lock_path == tmp_path / "model.json"
    assert request.model_root == tmp_path / "model-root"
    assert request.resume is True
    assert request.crux_commit == "a" * 40
    assert len(comparison_requests) == 1
    comparison_request = comparison_requests[0]
    assert comparison_request.run_path == run_path
    assert comparison_request.output_dir == comparison_path

    summary = json.loads(result.output)
    assert summary["status"] == "complete"
    assert summary["exit_code"] == 0
    assert summary["run_id"] == "idm-run"
    assert summary["comparison_path"] == str(comparison_path)
    assert summary["smoke"] is None
    assert result.output.encode() == benchmark_module.canonical_json_bytes(
        summary, trailing_newline=True
    )


def test_run_idm_pilot_routes_explicit_smoke_group_to_separate_request(
    tmp_path: Path, monkeypatch
) -> None:
    import src.benchmark.idm_comparison as comparison_module
    import src.benchmark.idm_pilot_run as pilot_module
    import src.cli.benchmark as benchmark_module

    output_dir = tmp_path / "output"
    run_path = output_dir / "runs" / "idm-run" / "run.json"
    pilot_requests: list[object] = []
    smoke_requests: list[object] = []

    def fake_run(request: object) -> pilot_module.IdmPilotRunOutcome:
        pilot_requests.append(request)
        return pilot_module.IdmPilotRunOutcome(
            overall_status="complete",
            exit_code=0,
            run_id="idm-run",
            run_path=run_path,
            reports_path=run_path.parent / "reports",
            success_count=12,
            failed_count=0,
            skipped_count=0,
            quarantined_count=0,
        )

    def fake_smoke(request: object) -> pilot_module.IdmFullMixSmokeOutcome:
        smoke_requests.append(request)
        return pilot_module.IdmFullMixSmokeOutcome(
            overall_status="complete",
            exit_code=0,
            run_id="smoke-run",
            run_path=output_dir / "full-mix-smoke" / "run.json",
            reports_path=output_dir / "full-mix-smoke" / "reports",
            success_count=5,
            failed_count=0,
            skipped_count=0,
            quarantined_count=0,
        )

    monkeypatch.setattr(benchmark_module, "_current_crux_commit", lambda: "a" * 40)
    monkeypatch.setattr(pilot_module, "run_idm_pilot", fake_run)
    monkeypatch.setattr(pilot_module, "run_idm_full_mix_smoke", fake_smoke)
    monkeypatch.setattr(
        comparison_module, "compare_oaf_idm", lambda _request: output_dir / "comparison"
    )

    args = _idm_pilot_cli_args(tmp_path) + [
        "--smoke-manifest",
        str(tmp_path / "smoke.json"),
        "--source-cache-dir",
        str(tmp_path / "source-cache"),
    ]
    result = CliRunner().invoke(main, args, catch_exceptions=False)

    assert result.exit_code == 0
    assert len(pilot_requests) == 1
    assert not hasattr(pilot_requests[0], "source_cache_dir")
    assert len(smoke_requests) == 1
    smoke_request = smoke_requests[0]
    assert smoke_request.separation_handoff_path == tmp_path / "handoff.jsonl"
    assert smoke_request.reference_manifest_path == tmp_path / "reference.jsonl"
    assert smoke_request.timing_manifest_path == tmp_path / "timing.jsonl"
    assert smoke_request.smoke_manifest_path == tmp_path / "smoke.json"
    assert smoke_request.source_cache_dir == tmp_path / "source-cache"
    assert smoke_request.output_dir == output_dir
    assert smoke_request.model_lock_path == tmp_path / "model.json"
    assert smoke_request.model_root == tmp_path / "model-root"
    assert smoke_request.runtime_python == tmp_path / "idm-python"
    assert smoke_request.crux_commit == "a" * 40
    assert json.loads(result.output)["smoke"]["run_id"] == "smoke-run"


def test_run_idm_pilot_skips_smoke_when_comparison_fails(tmp_path: Path, monkeypatch) -> None:
    import src.benchmark.idm_pilot_run as pilot_module
    import src.cli.benchmark as benchmark_module

    output_dir = tmp_path / "output"
    run_path = output_dir / "runs" / "idm-run" / "run.json"
    smoke_calls: list[object] = []

    def fake_run(_request: object) -> pilot_module.IdmPilotRunOutcome:
        return pilot_module.IdmPilotRunOutcome(
            overall_status="complete",
            exit_code=0,
            run_id="idm-run",
            run_path=run_path,
            reports_path=run_path.parent / "reports",
            success_count=12,
            failed_count=0,
            skipped_count=0,
            quarantined_count=0,
        )

    def fake_smoke(_request: object) -> pilot_module.IdmFullMixSmokeOutcome:
        smoke_calls.append(_request)
        raise AssertionError("full-mix smoke must not run after comparison failure")

    def fake_compare(_run_path: Path, _output_dir: Path) -> Path:
        raise ValueError("comparison failed")

    monkeypatch.setattr(benchmark_module, "_current_crux_commit", lambda: "a" * 40)
    monkeypatch.setattr(pilot_module, "run_idm_pilot", fake_run)
    monkeypatch.setattr(pilot_module, "run_idm_full_mix_smoke", fake_smoke)
    monkeypatch.setattr(benchmark_module, "_run_idm_comparison", fake_compare)

    args = _idm_pilot_cli_args(tmp_path) + [
        "--smoke-manifest",
        str(tmp_path / "smoke.json"),
        "--source-cache-dir",
        str(tmp_path / "source-cache"),
    ]
    result = CliRunner().invoke(main, args, catch_exceptions=False)

    assert result.exit_code == 2
    summary = json.loads(result.output)
    assert summary["status"] == "failed"
    assert summary["exit_code"] == 2
    assert summary["comparison_error"] == "ValueError: comparison failed"
    assert summary["smoke"] is None
    assert smoke_calls == []


def test_run_idm_pilot_rejects_smoke_options_supplied_alone(tmp_path: Path) -> None:
    args = _idm_pilot_cli_args(tmp_path) + [
        "--smoke-manifest",
        str(tmp_path / "smoke.json"),
    ]
    result = CliRunner().invoke(main, args)

    assert result.exit_code == 2
    assert "--smoke-manifest and --source-cache-dir must be supplied together" in result.output


def _mlflow_publication_cli_args(reports_path: Path, scope: str) -> list[str]:
    return [
        "benchmark",
        "publish-mlflow-cohort",
        "--reports",
        str(reports_path),
        "--scope",
        scope,
    ]


def _write_mlflow_report_files(reports_path: Path) -> None:
    from src.benchmark.mlflow_export import REPORT_ARTIFACT_NAMES

    for name in REPORT_ARTIFACT_NAMES:
        (reports_path / name).write_bytes(name.encode() + b"\n")


@pytest.mark.parametrize("pilot_scope_sha256", [None, "a" * 64])
def test_publish_mlflow_cohort_emits_canonical_publication_summary(
    tmp_path: Path, monkeypatch, pilot_scope_sha256: str | None
) -> None:
    import src.benchmark.mlflow_export as mlflow_module
    import src.benchmark.reports as reports_module
    import src.cli.benchmark as benchmark_module
    from src.benchmark.mlflow_export import MlflowPublication

    reports_path = tmp_path / "reports"
    reports_path.mkdir()
    _write_mlflow_report_files(reports_path)
    sentinel_reports = object()
    sentinel_projection = object()
    sentinel_client = object()
    captured: dict[str, object] = {}

    def fake_load(path: Path) -> object:
        captured["reports_path"] = path
        captured["staged_summary"] = (path / "summary.json").read_bytes()
        return sentinel_reports

    def fake_project(
        reports: object, report_dir: Path, *, scope: str, pilot_scope_sha256: str | None = None
    ) -> object:
        captured["projection"] = (reports, report_dir, scope, pilot_scope_sha256)
        return sentinel_projection

    def fake_client(tracking_uri: str) -> object:
        captured["client_uri"] = tracking_uri
        return sentinel_client

    def fake_publish(projection: object, *, client: object, experiment_name: str) -> object:
        print("vendor stdout noise")
        captured["publish"] = (projection, client, experiment_name)
        return MlflowPublication(
            created=True,
            experiment_id="412",
            experiment_name="crux-benchmark",
            projection_sha256="a" * 64,
            run_id="run-9",
            status="published",
        )

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.com")
    monkeypatch.setattr(reports_module, "load_published_cohort_reports", fake_load)
    monkeypatch.setattr(mlflow_module, "build_mlflow_projection", fake_project)
    monkeypatch.setattr(benchmark_module, "_build_mlflow_client", fake_client)
    monkeypatch.setattr(mlflow_module, "publish_mlflow_projection", fake_publish)

    scope = "pilot" if pilot_scope_sha256 else "reviewed"
    result = CliRunner().invoke(
        main,
        _mlflow_publication_cli_args(reports_path, scope)
        + (["--pilot-scope-sha256", pilot_scope_sha256] if pilot_scope_sha256 else []),
        catch_exceptions=False,
    )

    assert result.exit_code == 0
    assert result.stderr == ""
    assert captured["reports_path"] != reports_path
    assert captured["staged_summary"] == b"summary.json\n"
    assert captured["projection"] == (
        sentinel_reports,
        captured["reports_path"],
        scope,
        pilot_scope_sha256,
    )
    assert captured["client_uri"] == "https://mlflow.example.com"
    assert captured["publish"] == (sentinel_projection, sentinel_client, "crux-benchmark")
    assert json.loads(result.stdout) == {
        "created": True,
        "experiment_id": "412",
        "experiment_name": "crux-benchmark",
        "projection_sha256": "a" * 64,
        "run_id": "run-9",
        "status": "published",
    }


def test_publish_mlflow_cohort_missing_report_dir_emits_canonical_failure(
    tmp_path: Path, monkeypatch
) -> None:
    import src.benchmark.mlflow_export as mlflow_module

    def unexpected(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("MLflow work must not run for a missing report")

    monkeypatch.setattr(mlflow_module, "build_mlflow_projection", unexpected)
    monkeypatch.setattr(mlflow_module, "publish_mlflow_projection", unexpected)

    result = CliRunner().invoke(
        main,
        _mlflow_publication_cli_args(tmp_path / "missing", "broad"),
        catch_exceptions=False,
    )

    assert result.exit_code == 2
    assert json.loads(result.stdout) == {
        "error_code": "report_invalid",
        "exit_code": 2,
        "status": "failed",
    }
    assert result.stderr == "published cohort report is malformed or incomplete\n"


def test_publish_mlflow_cohort_reports_noop_when_already_published(
    tmp_path: Path, monkeypatch
) -> None:
    import src.benchmark.mlflow_export as mlflow_module
    import src.benchmark.reports as reports_module
    import src.cli.benchmark as benchmark_module
    from src.benchmark.mlflow_export import MlflowPublication

    reports_path = tmp_path / "reports"
    reports_path.mkdir()
    _write_mlflow_report_files(reports_path)
    captured: dict[str, object] = {}

    def fake_load(_path: Path) -> object:
        return object()

    def fake_client(tracking_uri: str) -> object:
        captured["client_uri"] = tracking_uri
        return object()

    def fake_publish(projection: object, *, client: object, experiment_name: str) -> object:
        captured["publish"] = (projection, client, experiment_name)
        return MlflowPublication(
            created=False,
            experiment_id="7",
            experiment_name="hosted-experiment",
            projection_sha256="b" * 64,
            run_id="run-1",
            status="already_published",
        )

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.com")
    monkeypatch.setattr(reports_module, "load_published_cohort_reports", fake_load)
    monkeypatch.setattr(
        mlflow_module,
        "build_mlflow_projection",
        lambda reports, report_dir, *, scope, pilot_scope_sha256=None: object(),
    )
    monkeypatch.setattr(benchmark_module, "_build_mlflow_client", fake_client)
    monkeypatch.setattr(mlflow_module, "publish_mlflow_projection", fake_publish)

    result = CliRunner().invoke(
        main,
        _mlflow_publication_cli_args(reports_path, "pilot") + ["--experiment", "hosted-experiment"],
        catch_exceptions=False,
    )

    assert result.exit_code == 0
    assert result.stderr == ""
    assert captured["client_uri"] == "https://mlflow.example.com"
    assert captured["publish"][2] == "hosted-experiment"
    assert json.loads(result.stdout) == {
        "created": False,
        "experiment_id": "7",
        "experiment_name": "hosted-experiment",
        "projection_sha256": "b" * 64,
        "run_id": "run-1",
        "status": "already_published",
    }


def test_publish_mlflow_cohort_invalid_scope_fails_before_domain_work(
    tmp_path: Path, monkeypatch
) -> None:
    import src.benchmark.mlflow_export as mlflow_module
    import src.benchmark.reports as reports_module

    def unexpected(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("domain work must not run for an invalid scope")

    monkeypatch.setattr(reports_module, "load_published_cohort_reports", unexpected)
    monkeypatch.setattr(mlflow_module, "build_mlflow_projection", unexpected)
    monkeypatch.setattr(mlflow_module, "publish_mlflow_projection", unexpected)

    result = CliRunner().invoke(
        main,
        _mlflow_publication_cli_args(tmp_path, "staging"),
        catch_exceptions=False,
    )

    assert result.exit_code == 2
    assert "Invalid value" in result.output
    assert "staging" in result.output


def test_publish_mlflow_cohort_malformed_report_stops_before_mlflow(
    tmp_path: Path, monkeypatch
) -> None:
    import src.benchmark.mlflow_export as mlflow_module
    import src.benchmark.reports as reports_module
    import src.cli.benchmark as benchmark_module
    from src.benchmark.reports import ReportIntegrityError

    reports_path = tmp_path / "reports"
    reports_path.mkdir()
    _write_mlflow_report_files(reports_path)

    def unexpected(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("MLflow work must not run for a malformed report")

    def unexpected_client(_tracking_uri: str) -> object:
        raise AssertionError("mlflow client must not be built for a malformed report")

    def failing_load(_path: Path) -> object:
        raise ReportIntegrityError("summary schema is invalid")

    monkeypatch.setattr(reports_module, "load_published_cohort_reports", failing_load)
    monkeypatch.setattr(mlflow_module, "build_mlflow_projection", unexpected)
    monkeypatch.setattr(benchmark_module, "_build_mlflow_client", unexpected_client)
    monkeypatch.setattr(mlflow_module, "publish_mlflow_projection", unexpected)

    result = CliRunner().invoke(
        main,
        _mlflow_publication_cli_args(reports_path, "broad"),
        catch_exceptions=False,
    )

    assert result.exit_code == 2
    assert json.loads(result.stdout) == {
        "error_code": "report_invalid",
        "exit_code": 2,
        "status": "failed",
    }
    assert result.stderr == "published cohort report is malformed or incomplete\n"


def test_publish_mlflow_cohort_projection_error_emits_canonical_failure(
    tmp_path: Path, monkeypatch
) -> None:
    import src.benchmark.mlflow_export as mlflow_module
    import src.benchmark.reports as reports_module
    import src.cli.benchmark as benchmark_module
    from src.benchmark.mlflow_export import MlflowProjectionError

    reports_path = tmp_path / "reports"
    reports_path.mkdir()
    _write_mlflow_report_files(reports_path)

    def unexpected(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("MLflow work must not run for a projection failure")

    def unexpected_client(_tracking_uri: str) -> object:
        raise AssertionError("mlflow client must not be built for a projection failure")

    def failing_project(
        _reports: object, _report_dir: Path, *, scope: str, pilot_scope_sha256: str | None = None
    ) -> object:
        del scope, pilot_scope_sha256
        raise MlflowProjectionError("required benchmark views are missing")

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.com")
    monkeypatch.setattr(reports_module, "load_published_cohort_reports", lambda _path: object())
    monkeypatch.setattr(mlflow_module, "build_mlflow_projection", failing_project)
    monkeypatch.setattr(benchmark_module, "_build_mlflow_client", unexpected_client)
    monkeypatch.setattr(mlflow_module, "publish_mlflow_projection", unexpected)

    result = CliRunner().invoke(
        main,
        _mlflow_publication_cli_args(reports_path, "broad"),
        catch_exceptions=False,
    )

    assert result.exit_code == 2
    assert json.loads(result.stdout) == {
        "error_code": "projection_failed",
        "exit_code": 2,
        "status": "failed",
    }
    assert result.stderr == "cohort report cannot be projected for MLflow publication\n"


def test_publish_mlflow_cohort_missing_tracking_uri_is_bounded_config_error(
    tmp_path: Path, monkeypatch
) -> None:
    import src.benchmark.mlflow_export as mlflow_module
    import src.benchmark.reports as reports_module
    import src.cli.benchmark as benchmark_module
    from src.benchmark.mlflow_export import MlflowPublicationError

    reports_path = tmp_path / "reports"
    reports_path.mkdir()
    _write_mlflow_report_files(reports_path)
    safe_message = MlflowPublicationError("invalid_config").message

    def unexpected(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("publication must not run without a valid tracking URI")

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(reports_module, "load_published_cohort_reports", lambda _path: object())
    monkeypatch.setattr(
        mlflow_module,
        "build_mlflow_projection",
        lambda reports, report_dir, *, scope, pilot_scope_sha256=None: object(),
    )
    monkeypatch.setattr(benchmark_module, "_build_mlflow_client", unexpected)
    monkeypatch.setattr(mlflow_module, "publish_mlflow_projection", unexpected)

    missing = CliRunner().invoke(
        main,
        _mlflow_publication_cli_args(reports_path, "broad"),
        catch_exceptions=False,
    )

    assert missing.exit_code == 2
    assert json.loads(missing.stdout) == {
        "error_code": "invalid_config",
        "exit_code": 2,
        "status": "failed",
    }
    assert missing.stderr == safe_message + "\n"

    credentialed_uri = "https://operator:hunter2@mlflow.example.com"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", credentialed_uri)
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "hunter2")
    credentialed = CliRunner().invoke(
        main,
        _mlflow_publication_cli_args(reports_path, "broad"),
        catch_exceptions=False,
    )

    assert credentialed.exit_code == 2
    assert json.loads(credentialed.stdout) == {
        "error_code": "invalid_config",
        "exit_code": 2,
        "status": "failed",
    }
    assert credentialed.stderr == safe_message + "\n"
    assert "hunter2" not in credentialed.stdout
    assert "hunter2" not in credentialed.stderr
    assert credentialed_uri not in credentialed.stdout
    assert credentialed_uri not in credentialed.stderr

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.example.com")
    plain_http = CliRunner().invoke(
        main,
        _mlflow_publication_cli_args(reports_path, "broad"),
        catch_exceptions=False,
    )

    assert plain_http.exit_code == 2
    assert json.loads(plain_http.stdout) == {
        "error_code": "invalid_config",
        "exit_code": 2,
        "status": "failed",
    }
    assert plain_http.stderr == safe_message + "\n"


def _clear_mlflow_auth_env(monkeypatch, home: Path) -> None:
    monkeypatch.setenv("HOME", str(home))
    for name in (
        "MLFLOW_TRACKING_USERNAME",
        "MLFLOW_TRACKING_PASSWORD",
        "MLFLOW_TRACKING_TOKEN",
        "MLFLOW_TRACKING_AWS_SIGV4",
        "MLFLOW_TRACKING_AUTH",
        "MLFLOW_TRACKING_INSECURE_TLS",
    ):
        monkeypatch.delenv(name, raising=False)


def _stub_mlflow_publication_path(monkeypatch) -> None:
    import src.benchmark.mlflow_export as mlflow_module
    import src.benchmark.reports as reports_module
    import src.cli.benchmark as benchmark_module

    def unexpected(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("publication must not run with an unsafe configuration")

    monkeypatch.setattr(reports_module, "load_published_cohort_reports", lambda _path: object())
    monkeypatch.setattr(
        mlflow_module,
        "build_mlflow_projection",
        lambda reports, report_dir, *, scope, pilot_scope_sha256=None: object(),
    )
    monkeypatch.setattr(benchmark_module, "_build_mlflow_client", unexpected)
    monkeypatch.setattr(mlflow_module, "publish_mlflow_projection", unexpected)


def test_publish_mlflow_cohort_rejects_plain_http_with_token_credentials(
    tmp_path: Path, monkeypatch
) -> None:
    from src.benchmark.mlflow_export import MlflowPublicationError

    reports_path = tmp_path / "reports"
    reports_path.mkdir()
    _write_mlflow_report_files(reports_path)
    safe_message = MlflowPublicationError("invalid_config").message

    _clear_mlflow_auth_env(monkeypatch, tmp_path)
    _stub_mlflow_publication_path(monkeypatch)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.example.com")
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "token-abc")

    result = CliRunner().invoke(
        main,
        _mlflow_publication_cli_args(reports_path, "broad"),
        catch_exceptions=False,
    )

    assert result.exit_code == 2
    assert json.loads(result.stdout) == {
        "error_code": "invalid_config",
        "exit_code": 2,
        "status": "failed",
    }
    assert result.stderr == safe_message + "\n"
    assert "token-abc" not in result.stdout
    assert "token-abc" not in result.stderr


def test_publish_mlflow_cohort_rejects_plain_http_with_credentials_file(
    tmp_path: Path, monkeypatch
) -> None:
    from src.benchmark.mlflow_export import MlflowPublicationError

    reports_path = tmp_path / "reports"
    reports_path.mkdir()
    _write_mlflow_report_files(reports_path)
    safe_message = MlflowPublicationError("invalid_config").message

    _clear_mlflow_auth_env(monkeypatch, tmp_path)
    _stub_mlflow_publication_path(monkeypatch)
    credentials_dir = tmp_path / ".mlflow"
    credentials_dir.mkdir()
    (credentials_dir / "credentials").write_text(
        "[mlflow]\nmlflow_tracking_username = operator\nmlflow_tracking_password = hunter2\n"
    )
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.example.com")

    result = CliRunner().invoke(
        main,
        _mlflow_publication_cli_args(reports_path, "broad"),
        catch_exceptions=False,
    )

    assert result.exit_code == 2
    assert json.loads(result.stdout) == {
        "error_code": "invalid_config",
        "exit_code": 2,
        "status": "failed",
    }
    assert result.stderr == safe_message + "\n"


def test_publish_mlflow_cohort_rejects_plain_http_with_matching_netrc(
    tmp_path: Path, monkeypatch
) -> None:
    from src.benchmark.mlflow_export import MlflowPublicationError

    reports_path = tmp_path / "reports"
    reports_path.mkdir()
    _write_mlflow_report_files(reports_path)
    safe_message = MlflowPublicationError("invalid_config").message

    _clear_mlflow_auth_env(monkeypatch, tmp_path)
    _stub_mlflow_publication_path(monkeypatch)
    # requests would attach these Basic credentials to a plaintext request
    # without any mlflow credential source being configured.
    (tmp_path / ".netrc").write_text("machine mlflow.example.com login operator password hunter2\n")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.example.com")

    result = CliRunner().invoke(
        main,
        _mlflow_publication_cli_args(reports_path, "broad"),
        catch_exceptions=False,
    )

    assert result.exit_code == 2
    assert json.loads(result.stdout) == {
        "error_code": "invalid_config",
        "exit_code": 2,
        "status": "failed",
    }
    assert result.stderr == safe_message + "\n"
    assert "hunter2" not in result.stdout
    assert "hunter2" not in result.stderr


def test_publish_mlflow_cohort_rejects_insecure_tls(tmp_path: Path, monkeypatch) -> None:
    from src.benchmark.mlflow_export import MlflowPublicationError

    reports_path = tmp_path / "reports"
    reports_path.mkdir()
    _write_mlflow_report_files(reports_path)
    safe_message = MlflowPublicationError("invalid_config").message

    _clear_mlflow_auth_env(monkeypatch, tmp_path)
    _stub_mlflow_publication_path(monkeypatch)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.com")
    monkeypatch.setenv("MLFLOW_TRACKING_INSECURE_TLS", "true")

    result = CliRunner().invoke(
        main,
        _mlflow_publication_cli_args(reports_path, "broad"),
        catch_exceptions=False,
    )

    assert result.exit_code == 2
    assert json.loads(result.stdout) == {
        "error_code": "invalid_config",
        "exit_code": 2,
        "status": "failed",
    }
    assert result.stderr == safe_message + "\n"


def test_publish_mlflow_cohort_disables_redirects_for_mlflow_requests(
    tmp_path: Path, monkeypatch
) -> None:
    import src.benchmark.mlflow_export as mlflow_module
    import src.benchmark.reports as reports_module
    import src.cli.benchmark as benchmark_module
    from src.benchmark.mlflow_export import MlflowPublication

    reports_path = tmp_path / "reports"
    reports_path.mkdir()
    _write_mlflow_report_files(reports_path)
    captured: dict[str, object] = {}

    def fake_client(tracking_uri: str) -> object:
        captured["client_redirects"] = os.environ.get("MLFLOW_ALLOW_HTTP_REDIRECTS")
        return object()

    def fake_publish(projection: object, *, client: object, experiment_name: str) -> object:
        captured["publish_redirects"] = os.environ.get("MLFLOW_ALLOW_HTTP_REDIRECTS")
        return MlflowPublication(
            created=True,
            experiment_id="exp-1",
            experiment_name=experiment_name,
            projection_sha256="b" * 64,
            run_id="run-1",
            status="published",
        )

    _clear_mlflow_auth_env(monkeypatch, tmp_path)
    monkeypatch.delenv("MLFLOW_ALLOW_HTTP_REDIRECTS", raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.com")
    monkeypatch.setattr(reports_module, "load_published_cohort_reports", lambda _path: object())
    monkeypatch.setattr(
        mlflow_module,
        "build_mlflow_projection",
        lambda reports, report_dir, *, scope, pilot_scope_sha256=None: object(),
    )
    monkeypatch.setattr(benchmark_module, "_build_mlflow_client", fake_client)
    monkeypatch.setattr(mlflow_module, "publish_mlflow_projection", fake_publish)

    result = CliRunner().invoke(
        main,
        _mlflow_publication_cli_args(reports_path, "broad"),
        catch_exceptions=False,
    )

    assert result.exit_code == 0
    assert captured["client_redirects"] == "false"
    assert captured["publish_redirects"] == "false"
    assert "MLFLOW_ALLOW_HTTP_REDIRECTS" not in os.environ


def test_publish_mlflow_cohort_missing_mlflow_dependency_is_bounded(
    tmp_path: Path, monkeypatch
) -> None:
    import sys

    import src.benchmark.mlflow_export as mlflow_module
    import src.benchmark.reports as reports_module
    from src.benchmark.mlflow_export import MlflowPublicationError

    reports_path = tmp_path / "reports"
    reports_path.mkdir()
    _write_mlflow_report_files(reports_path)
    safe_message = MlflowPublicationError("missing_optional_dependency").message

    def unexpected(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("publication must not run without the mlflow package")

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.com")
    monkeypatch.setitem(sys.modules, "mlflow", None)
    monkeypatch.delitem(sys.modules, "mlflow.tracking", raising=False)
    monkeypatch.setattr(reports_module, "load_published_cohort_reports", lambda _path: object())
    monkeypatch.setattr(
        mlflow_module,
        "build_mlflow_projection",
        lambda reports, report_dir, *, scope, pilot_scope_sha256=None: object(),
    )
    monkeypatch.setattr(mlflow_module, "publish_mlflow_projection", unexpected)

    result = CliRunner().invoke(
        main,
        _mlflow_publication_cli_args(reports_path, "broad"),
        catch_exceptions=False,
    )

    assert result.exit_code == 2
    assert json.loads(result.stdout) == {
        "error_code": "missing_optional_dependency",
        "exit_code": 2,
        "status": "failed",
    }
    assert result.stderr == safe_message + "\n"


def test_publish_mlflow_cohort_half_broken_mlflow_install_is_bounded(
    tmp_path: Path, monkeypatch
) -> None:
    import sys
    import types

    import src.benchmark.mlflow_export as mlflow_module
    import src.benchmark.reports as reports_module
    from src.benchmark.mlflow_export import MlflowPublicationError

    reports_path = tmp_path / "reports"
    reports_path.mkdir()
    _write_mlflow_report_files(reports_path)
    safe_message = MlflowPublicationError("missing_optional_dependency").message

    def unexpected(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("publication must not run without a usable mlflow install")

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.com")
    monkeypatch.setitem(sys.modules, "mlflow", types.ModuleType("mlflow"))
    monkeypatch.setitem(sys.modules, "mlflow.tracking", None)
    monkeypatch.setattr(reports_module, "load_published_cohort_reports", lambda _path: object())
    monkeypatch.setattr(
        mlflow_module,
        "build_mlflow_projection",
        lambda reports, report_dir, *, scope, pilot_scope_sha256=None: object(),
    )
    monkeypatch.setattr(mlflow_module, "publish_mlflow_projection", unexpected)

    result = CliRunner().invoke(
        main,
        _mlflow_publication_cli_args(reports_path, "broad"),
        catch_exceptions=False,
    )

    assert result.exit_code == 2
    assert json.loads(result.stdout) == {
        "error_code": "missing_optional_dependency",
        "exit_code": 2,
        "status": "failed",
    }
    assert result.stderr == safe_message + "\n"


def test_publish_mlflow_cohort_client_construction_failure_is_bounded(
    tmp_path: Path, monkeypatch
) -> None:
    import sys
    import types

    import src.benchmark.mlflow_export as mlflow_module
    import src.benchmark.reports as reports_module
    from src.benchmark.mlflow_export import MlflowPublicationError

    reports_path = tmp_path / "reports"
    reports_path.mkdir()
    _write_mlflow_report_files(reports_path)
    safe_message = MlflowPublicationError("invalid_config").message

    def unexpected(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("publication must not run when the client cannot be built")

    class ExplodingClient:
        def __init__(self, tracking_uri: str) -> None:
            raise RuntimeError("vendor client construction boom: operator:hunter2")

    tracking = types.ModuleType("mlflow.tracking")
    tracking.MlflowClient = ExplodingClient

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.com")
    monkeypatch.setitem(sys.modules, "mlflow", types.ModuleType("mlflow"))
    monkeypatch.setitem(sys.modules, "mlflow.tracking", tracking)
    monkeypatch.setattr(reports_module, "load_published_cohort_reports", lambda _path: object())
    monkeypatch.setattr(
        mlflow_module,
        "build_mlflow_projection",
        lambda reports, report_dir, *, scope, pilot_scope_sha256=None: object(),
    )
    monkeypatch.setattr(mlflow_module, "publish_mlflow_projection", unexpected)

    result = CliRunner().invoke(
        main,
        _mlflow_publication_cli_args(reports_path, "broad"),
        catch_exceptions=False,
    )

    assert result.exit_code == 2
    assert json.loads(result.stdout) == {
        "error_code": "invalid_config",
        "exit_code": 2,
        "status": "failed",
    }
    assert result.stderr == safe_message + "\n"
    assert "hunter2" not in result.stdout
    assert "hunter2" not in result.stderr


def test_publish_mlflow_cohort_run_conflict_emits_bounded_code_without_secrets(
    tmp_path: Path, monkeypatch
) -> None:
    import src.benchmark.mlflow_export as mlflow_module
    import src.benchmark.reports as reports_module
    import src.cli.benchmark as benchmark_module
    from src.benchmark.mlflow_export import MlflowPublicationError

    reports_path = tmp_path / "reports"
    reports_path.mkdir()
    _write_mlflow_report_files(reports_path)
    safe_message = MlflowPublicationError("run_conflict").message

    def failing_publish(_projection: object, **_kwargs: object) -> object:
        raise MlflowPublicationError("run_conflict") from RuntimeError(
            "vendor cause: GET https://operator:hunter2@mlflow.example.com rejected"
        )

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.com")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "hunter2")
    monkeypatch.setattr(reports_module, "load_published_cohort_reports", lambda _path: object())
    monkeypatch.setattr(
        mlflow_module,
        "build_mlflow_projection",
        lambda reports, report_dir, *, scope, pilot_scope_sha256=None: object(),
    )
    monkeypatch.setattr(benchmark_module, "_build_mlflow_client", lambda _uri: object())
    monkeypatch.setattr(mlflow_module, "publish_mlflow_projection", failing_publish)

    result = CliRunner().invoke(
        main,
        _mlflow_publication_cli_args(reports_path, "broad"),
        catch_exceptions=False,
    )

    assert result.exit_code == 2
    assert json.loads(result.stdout) == {
        "error_code": "run_conflict",
        "exit_code": 2,
        "status": "failed",
    }
    assert result.stderr == safe_message + "\n"
    assert "hunter2" not in result.stdout
    assert "hunter2" not in result.stderr


def test_publish_mlflow_cohort_keeps_reports_and_mlflow_lazy() -> None:
    import json
    import subprocess
    import sys

    probe = """
import json
import sys

from click.testing import CliRunner

from src.cli.main import main

result = CliRunner().invoke(main, ["benchmark", "publish-mlflow-cohort", "--help"])
if result.exit_code != 0:
    raise SystemExit(result.output)

print(json.dumps({
    "mlflow_export_imported": "src.benchmark.mlflow_export" in sys.modules,
    "reports_imported": "src.benchmark.reports" in sys.modules,
    "mlflow_imported": "mlflow" in sys.modules,
}))
"""
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert json.loads(result.stdout) == {
        "mlflow_export_imported": False,
        "reports_imported": False,
        "mlflow_imported": False,
    }
