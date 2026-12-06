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
from src.benchmark.prediction_artifact import read_prediction_artifact, render_prediction_artifact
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

    def factory(**kwargs):
        return Backend(descriptor)

    monkeypatch.setattr(runner, "create_backend", factory)

    def run(expected_code, **options):
        outcome = run_muscriptor_corpus(
            replace(request, **options),
            backend_factory=factory,
            perf_counter=count(0.0, 0.5).__next__,
        )
        assert outcome.exit_code == expected_code
        return outcome

    write_view((10, 20), failure=20)
    run(2, include_simfile_ids=(30,))
    run(2, exclude_simfile_ids=(30,))
    assert not calls
    partial_manifest = request.prepared_input_manifest_path.read_bytes()

    def fail_staging(path, content):
        assert path.name == "drums.wav" and content == wav_bytes
        raise OSError("artifact publication failed")

    with monkeypatch.context() as copy_failure:
        copy_failure.setattr(prepared, "atomic_replace_bytes", fail_staging)
        blocked = run(2)
    assert blocked.overall_status == "failed"
    assert blocked.fatal_reason.startswith("prepared_input_staging_failed:")
    checkpoint = parse_muscriptor_corpus_run(blocked.run_path.read_bytes())
    assert "execution_disposition" not in checkpoint["items"][0]
    assert blocked.reports_path is None
    assert not calls

    partial = run(1)
    assert partial.run_id == blocked.run_id
    assert partial.scoring_wall_seconds == 0.5
    assert partial.projected_full_wall_time_sec is None
    snapshot = parse_muscriptor_corpus_run(partial.run_path.read_bytes())
    assert snapshot["environment_sha256"] == sha256_hex(canonical_json_bytes(environment))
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

    # A fresh root can import an independently bound success. Copying a resumed
    # legacy row would only prove where it was reused, not where it was inferred.
    portable_root = tmp_path / "isolated-final"
    env_sha = snapshot["environment_sha256"]
    seeded = runner.seed_prepared_prediction(
        repaired.run_path, 10, portable_root, environment_sha256=env_sha
    )
    assert seeded.relative_to(portable_root).as_posix() == cached["prediction_path"]
    seeded_outcome = run(0, output_dir=portable_root, include_simfile_ids=(10,))
    assert (
        parse_muscriptor_corpus_run(seeded_outcome.run_path.read_bytes())["items"][0][
            "execution_disposition"
        ]
        == "resumed"
    )
    legacy_root = tmp_path / "legacy"
    legacy_id = runner.build_run_id(
        **{
            key: snapshot[key]
            for key in (
                "reference_manifest_sha256",
                "reference_timing_manifest_sha256",
                "backend_descriptor_sha256",
                "model_lock_sha256",
                "checkpoint_revision",
                "checkpoint_sha256",
                "inference_config_sha256",
                "include_simfile_ids",
                "exclude_simfile_ids",
                "reference_manifest_version",
                "reference_timing_version",
                "crux_commit",
                "input_view_id",
                "prepared_input_manifest_sha256",
            )
        }
    )
    assert legacy_id != partial.run_id
    legacy_run = legacy_root / "runs" / legacy_id / "run.json"
    legacy_run.parent.mkdir(parents=True)
    flat = Path(ok["prediction_path"]).relative_to(Path("environments") / env_sha)
    legacy_artifact = legacy_root / flat
    legacy_artifact.parent.mkdir(parents=True)
    legacy_artifact.write_bytes(seeded.read_bytes())
    old_snapshot = {
        **snapshot,
        "run_id": legacy_id,
        "items": [{**ok, "prediction_path": flat.as_posix()}, failed],
    }
    legacy_run.write_bytes(runner.render_muscriptor_corpus_run(old_snapshot))
    assert (
        runner.seed_prepared_prediction(legacy_run, 10, portable_root, environment_sha256=env_sha)
        == seeded
    )
    good_content = legacy_artifact.read_bytes()
    legacy_artifact.write_bytes(b"corrupt prediction")
    with pytest.raises(ValueError):
        runner.seed_prepared_prediction(legacy_run, 10, portable_root, environment_sha256=env_sha)
    assert seeded.read_bytes() == good_content
    legacy_artifact.write_bytes(good_content)
    # Normal same-run recovery can migrate its own strictly inferred row.
    request.prepared_input_manifest_path.write_bytes(partial_manifest)
    prior_reference = reference
    reference = replace(reference, manifest_sha256=SHA_A)
    monkeypatch.setattr(prepared, "REFERENCE_MANIFEST_SHA256", SHA_A)

    def interrupt_after_checkpoint(_):
        raise KeyboardInterrupt

    with monkeypatch.context() as interrupted:
        interrupted.setattr(runner.CacheIndexStore, "load", interrupt_after_checkpoint)
        with pytest.raises(KeyboardInterrupt):
            run(1, output_dir=legacy_root)
    interrupted_snapshot = parse_muscriptor_corpus_run(legacy_run.read_bytes())
    interrupted_song = interrupted_snapshot["items"][0]
    assert "execution_disposition" not in interrupted_song
    for field in runner._RESUME_EVIDENCE_FIELDS:
        assert interrupted_song[field] == ok[field]

    scoped_artifact = legacy_root / ok["prediction_path"]
    original = read_prediction_artifact(scoped_artifact.read_bytes())
    altered = render_prediction_artifact(replace(original.prediction, events=()))
    assert altered != original.content
    scoped_artifact.write_bytes(altered)
    run(1, output_dir=legacy_root)
    rejected = parse_muscriptor_corpus_run(legacy_run.read_bytes())["items"][0]
    assert rejected["runner_failure_code"] == "prediction_artifact_invalid"
    assert rejected["prediction_artifact_sha256"] == original.artifact_sha256
    scoped_artifact.write_bytes(original.content)

    resumed_legacy = run(1, output_dir=legacy_root)
    assert resumed_legacy.run_path == legacy_run
    migrated = parse_muscriptor_corpus_run(resumed_legacy.run_path.read_bytes())
    assert migrated["items"][0]["execution_disposition"] == "resumed"
    assert migrated["items"][0]["prediction_path"] == cached["prediction_path"]
    assert calls == ["10/audio.wav", "20/audio.wav"]

    malformed_legacy = canonical_json_bytes({**old_snapshot, "include_simfile_ids": [-1, 20]})
    legacy_run.write_bytes(malformed_legacy)
    environment["python_version"] = "3.12.9"
    replacement_environment = run(1, output_dir=legacy_root)
    assert replacement_environment.run_path != legacy_run
    new_checkpoint = parse_muscriptor_corpus_run(replacement_environment.run_path.read_bytes())
    assert new_checkpoint["environment_sha256"] == sha256_hex(canonical_json_bytes(environment))
    assert new_checkpoint["items"][0]["execution_disposition"] == "inferred"
    assert legacy_run.read_bytes() == malformed_legacy
    assert calls.pop() == "10/audio.wav"
    environment["python_version"] = "3.12.8"
    reference = prior_reference
    monkeypatch.setattr(prepared, "REFERENCE_MANIFEST_SHA256", SHA_C)
    write_view((10, 20, 30))
    old_snapshot["items"][0]["execution_disposition"] = "resumed"
    legacy_run.write_bytes(runner.render_muscriptor_corpus_run(old_snapshot))
    with pytest.raises(ValueError, match="provenance"):
        runner.seed_prepared_prediction(legacy_run, 10, portable_root, environment_sha256=env_sha)

    # Same model, bytes and config under a different measured environment must
    # infer anew, even across run IDs and with an explicit verified seed.
    environment["python_version"] = "3.12.9"
    other_sha = sha256_hex(canonical_json_bytes(environment))
    with pytest.raises(ValueError, match="environment"):
        runner.seed_prepared_prediction(
            partial.run_path, 10, portable_root, environment_sha256=other_sha
        )
    other = run(0, output_dir=portable_root, exclude_simfile_ids=(20, 30))
    other_row = parse_muscriptor_corpus_run(other.run_path.read_bytes())["items"][0]
    assert other_row["execution_disposition"] == "inferred"
    assert Path(other_row["prediction_path"]).parts[:2] == ("environments", other_sha)
    assert calls.pop() == "10/audio.wav"
    environment["python_version"] = "3.12.8"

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

    # An unmeasured custom adapter cannot consume measured predictions or claim
    # a cache hit from an earlier unmeasured invocation.
    unmeasured_request = replace(
        request, output_dir=tmp_path / "unmeasured", include_simfile_ids=(10,)
    )

    def custom(**kwargs):
        return Backend(descriptor)

    first = run_muscriptor_corpus(unmeasured_request, backend_factory=custom)
    assert first.exit_code == 0
    attempted = run_muscriptor_corpus(unmeasured_request, backend_factory=custom)
    assert attempted.exit_code == 1
    unmeasured = parse_muscriptor_corpus_run(attempted.run_path.read_bytes())
    assert "environment_sha256" not in unmeasured
    assert "measured producer environment" in unmeasured["items"][0]["failure_detail"]

    # All-failed inputs can checkpoint the actual default backend's measured runtime
    # without loading its model. A changed runtime gets a separate snapshot.
    write_view((10,), failure=10)
    measured = run_muscriptor_corpus(request, backend_factory=factory)
    assert measured.run_path is not None
    original = measured.run_path.read_bytes()
    checkpoint = parse_muscriptor_corpus_run(original)
    assert checkpoint["runtime_environment"] == environment
    assert checkpoint["environment_sha256"] == sha256_hex(canonical_json_bytes(environment))
    environment["torch_version"] = "2.7.0"
    drift = run_muscriptor_corpus(request, backend_factory=factory)
    assert drift.exit_code == 1 and drift.run_path != measured.run_path
    assert parse_muscriptor_corpus_run(drift.run_path.read_bytes())[
        "environment_sha256"
    ] == sha256_hex(canonical_json_bytes(environment))
    assert measured.run_path.read_bytes() == original
