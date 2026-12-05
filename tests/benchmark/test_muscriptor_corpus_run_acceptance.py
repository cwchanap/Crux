from __future__ import annotations

import wave
from dataclasses import replace
from datetime import datetime, timezone
from itertools import count
from pathlib import Path

import pytest

from src.benchmark import muscriptor_corpus_run as runner
from src.benchmark import stem_pilot_inputs as prepared
from src.benchmark.backend_identity import BackendDescriptor, canonical_json_bytes, sha256_hex
from src.benchmark.backends.base import CanonicalAudio, NativePrediction
from src.benchmark.cohort_scoring import score_cohort
from src.benchmark.corpus_cache import ResolvedSourceAudio
from src.benchmark.input_view import SPLEETER_INPUT_VIEW_ID
from src.benchmark.muscriptor_corpus_run import (
    build_muscriptor_cohort_from_snapshot,
    parse_muscriptor_corpus_run,
    run_muscriptor_corpus,
)
from src.benchmark.reports import read_cohort_reports, write_cohort_reports
from tests.benchmark.muscriptor_run_fixtures import (
    SHA_A,
    SHA_B,
    SHA_C,
    _HealthyBackend,
    _install_seams,
    _manifests,
    _mapping,
    _prediction,
    _request,
)


def test_persisted_muscriptor_run_acceptance_reconstructs_hpa325_reports(
    tmp_path: Path, monkeypatch
) -> None:
    _, descriptor, _, _ = _install_seams(monkeypatch, tmp_path)
    reference_manifest, _ = _manifests()

    class HealthyBackend:
        def descriptor(self) -> BackendDescriptor:
            return descriptor

        def transcribe(self, audio: CanonicalAudio) -> NativePrediction:
            return _prediction(audio, descriptor)

        def close(self) -> None:
            return None

    outcome = run_muscriptor_corpus(
        _request(tmp_path),
        backend_factory=lambda **_: HealthyBackend(),
        perf_counter=lambda: 0.0,
        clock=lambda: datetime(2026, 8, 14, tzinfo=timezone.utc),
    )

    assert outcome.exit_code == 0
    assert outcome.scoring_wall_seconds is None
    assert outcome.run_id is not None
    assert outcome.run_path is not None
    assert outcome.reports_path is not None
    assert outcome.reports_path.is_dir()
    assert (outcome.reports_path / "summary.json").exists()
    assert (outcome.reports_path / "per_song.csv").exists()
    assert (outcome.reports_path / "per_class.csv").exists()

    snapshot = parse_muscriptor_corpus_run(outcome.run_path.read_bytes())
    mappings = {
        row.view.simfile_id: _mapping(row.view.simfile_id) for row in reference_manifest.rows
    }
    identity, items = build_muscriptor_cohort_from_snapshot(
        snapshot,
        mappings=mappings,
        output_dir=tmp_path / "output",
    )
    expected = score_cohort(identity, items, diagnostics_for=())
    expected_reports = tmp_path / "expected-reports"
    write_cohort_reports(expected, expected_reports)
    for name in (
        "summary.json",
        "items.csv",
        "per_song.csv",
        "per_class.csv",
        "event_diagnostics.jsonl",
        "summary.md",
    ):
        assert (outcome.reports_path / name).read_bytes() == (expected_reports / name).read_bytes()


def test_prepared_run_scope_reports_recovery_and_prediction_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, descriptor, _, _ = _install_seams(monkeypatch, tmp_path)
    source = b"original mix"
    source_sha = sha256_hex(source)
    reference, _ = _manifests(source_hash=source_sha)
    mappings = {sid: _mapping(sid, source_hash=source_sha) for sid in (10, 20, 30)}
    monkeypatch.setattr(runner, "preflight_reference_mappings", lambda *args, **kwargs: mappings)
    monkeypatch.setattr(runner, "load_reference_set_manifest", lambda _: reference)
    monkeypatch.setattr(prepared, "RANKED_SIMFILE_IDS", (10, 20, 30))
    monkeypatch.setattr(prepared, "REFERENCE_MANIFEST_SHA256", SHA_A)
    monkeypatch.setattr(prepared, "TIMING_MANIFEST_SHA256", SHA_B)
    shared = tmp_path / "shared"
    shared.mkdir()
    request = replace(
        _request(tmp_path, resume=True), prepared_input_manifest_path=shared / "view.json"
    )

    audio_path = shared / "drums.wav"
    with wave.open(str(audio_path), "wb") as wav:
        wav.setparams((1, 2, 44100, 0, "NONE", ""))
        wav.writeframes(b"\x00\x00" * 100)
    wav_bytes = audio_path.read_bytes()
    source_key = f"sha256/{source_sha[:2]}/{source_sha}"
    source_path = request.cache_dir / source_key
    source_path.parent.mkdir(parents=True)
    source_path.write_bytes(source)

    def resolve(source_row, *args, load_body, **kwargs):
        return ResolvedSourceAudio(
            source_path,
            source_row["source_audio_key"],
            source_sha,
            1.0,
            source if load_body else None,
        )

    monkeypatch.setattr(runner, "resolve_source_audio", resolve)
    calls = []

    class Backend(_HealthyBackend):
        def transcribe(self, audio):
            assert audio.path.read_bytes() == audio_path.read_bytes()
            calls.append(audio.source_audio_id)
            return super().transcribe(audio)

    def write_view(ids, *, failure=None, lock=SHA_A):
        members = [{"rank": rank, "simfile_id": sid} for rank, sid in enumerate(ids, 1)]
        rows = []
        for member in members:
            sid = member["simfile_id"]
            if sid == failure:
                rows.append({**member, "failure_code": "separator_failed"})
                continue
            rows.append(
                {
                    **member,
                    "input_manifest": {
                        "schema": "crux.input-view-manifest/v1",
                        "source_audio_id": f"{sid}/audio.wav",
                        "source_audio_sha256": source_sha,
                        "source_path": source_key,
                        "input_view_id": SPLEETER_INPUT_VIEW_ID,
                        "input_audio_sha256": sha256_hex(audio_path.read_bytes()),
                        "input_audio_path": audio_path.name,
                    },
                }
            )
        request.prepared_input_manifest_path.write_bytes(
            canonical_json_bytes(
                {
                    "schema": prepared.PREPARED_INPUT_SCHEMA,
                    "scope_sha256": prepared.SCOPE_SHA256,
                    "reference_manifest_sha256": reference.manifest_sha256,
                    "timing_manifest_sha256": SHA_B,
                    "input_view_id": SPLEETER_INPUT_VIEW_ID,
                    "separator_lock_sha256": lock,
                    "members": members,
                    "rows": rows,
                }
            )
        )

    def run(expected_code, **options):
        outcome = run_muscriptor_corpus(
            replace(request, **options),
            backend_factory=lambda **_: Backend(descriptor),
            perf_counter=count(0.0, 0.5).__next__,
        )
        assert outcome.exit_code == expected_code
        return outcome

    write_view((10, 20), failure=20)
    run(2, include_simfile_ids=(30,))
    run(2, exclude_simfile_ids=(30,))
    assert not calls
    partial = run(1)
    assert partial.scoring_wall_seconds == 0.5
    snapshot = parse_muscriptor_corpus_run(partial.run_path.read_bytes())
    assert "runtime_environment" not in snapshot and "environment_sha256" not in snapshot
    assert snapshot["overall_status"] == "partial" and "completed_at" not in snapshot
    assert snapshot["include_simfile_ids"] == [10, 20]
    assert snapshot["prepared_input_manifest_sha256"] == sha256_hex(
        request.prepared_input_manifest_path.read_bytes()
    )
    assert snapshot["inference_config"]["separator_lock_sha256"] == SHA_A
    ok, failed = snapshot["items"]
    assert (ok["simfile_id"], failed["simfile_id"]) == (10, 20)
    assert (failed["runner_failure_code"], failed["failure_detail"]) == (
        "prepared_input_failed",
        "separator_failed",
    )
    identity, _ = build_muscriptor_cohort_from_snapshot(
        snapshot,
        mappings=mappings,
        output_dir=request.output_dir,
    )
    reports = read_cohort_reports(partial.reports_path, expected_identity=identity)
    assert reports.identity.input_view_id == SPLEETER_INPUT_VIEW_ID
    assert dict(reports.population.reason_counts) == {"inference_failed": 1}
    assert [(item.simfile_id, item.failure_reason) for item in reports.items] == [
        ("10", None),
        ("20", "inference_failed"),
    ]
    assert calls == ["10/audio.wav"]
    assert audio_path.read_bytes() == wav_bytes
    assert not list((partial.run_path.parent / "inputs").rglob("*.wav"))

    # The expanded, repaired envelope and changed scoring references share song 10's prediction.
    reference = replace(reference, manifest_sha256=SHA_C)
    monkeypatch.setattr(prepared, "REFERENCE_MANIFEST_SHA256", SHA_C)
    write_view((10, 20, 30))
    repaired = run(0, exclude_simfile_ids=(30,))
    recovered = parse_muscriptor_corpus_run(repaired.run_path.read_bytes())
    assert recovered["reference_manifest_sha256"] == SHA_C
    assert repaired.run_id != partial.run_id
    assert recovered["inference_config_sha256"] == snapshot["inference_config_sha256"]
    cached, new = recovered["items"]
    assert cached["simfile_id"] == 10 and cached["execution_disposition"] == "resumed"
    assert cached["prediction_path"] == ok["prediction_path"]
    assert cached["wall_time_sec"] is None and cached["rtf"] is None
    assert new["simfile_id"] == 20 and new["execution_disposition"] == "inferred"
    assert new["wall_time_sec"] is not None
    assert calls == ["10/audio.wav", "20/audio.wav"]

    # A changed input under the same lock cannot replace the existing prediction.
    prediction = request.output_dir / ok["prediction_path"]
    original_prediction = prediction.read_bytes()
    audio_path.write_bytes(wav_bytes[:-2] + b"\x01\x00")
    write_view((10, 20, 30))
    mismatch = run(1, include_simfile_ids=(10,))
    rejected = parse_muscriptor_corpus_run(mismatch.run_path.read_bytes())["items"][0]
    assert rejected["runner_failure_code"] == "prediction_artifact_invalid"
    assert prediction.read_bytes() == original_prediction
    assert calls == ["10/audio.wav", "20/audio.wav"]

    write_view((10, 20, 30), lock=SHA_B)
    changed = run(0, include_simfile_ids=(10,))
    changed_snapshot = parse_muscriptor_corpus_run(changed.run_path.read_bytes())
    assert changed_snapshot["inference_config_sha256"] != recovered["inference_config_sha256"]
    assert changed_snapshot["items"][0]["prediction_path"] != ok["prediction_path"]
    assert calls == ["10/audio.wav", "20/audio.wav", "10/audio.wav"]

    # All-failed inputs can checkpoint the actual default backend's measured runtime
    # without loading its model. A changed runtime cannot resume this snapshot.
    write_view((10,), failure=10)
    environment = {
        "python_version": "3.12.8",
        "torch_version": "2.6.0",
        "cuda_version": None,
        "cudnn_version": None,
        "device": "cpu",
        "device_name": "x86_64",
        "compute_capability": None,
        "nvidia_driver_version": None,
    }
    monkeypatch.setattr(runner, "_measure_runtime_environment", lambda device: dict(environment))
    measured = run_muscriptor_corpus(request)
    assert measured.run_path is not None
    original = measured.run_path.read_bytes()
    checkpoint = parse_muscriptor_corpus_run(original)
    assert checkpoint["runtime_environment"] == environment
    assert checkpoint["environment_sha256"] == sha256_hex(canonical_json_bytes(environment))
    environment["torch_version"] = "2.7.0"
    drift = run_muscriptor_corpus(request)
    assert drift.exit_code == 2 and drift.fatal_reason == "runtime_environment_mismatch"
    assert measured.run_path.read_bytes() == original
