import json
from dataclasses import replace
from hashlib import sha256
from io import BytesIO

import numpy as np
import pytest
import soundfile as sf
from click.testing import CliRunner

from src.benchmark import fidelity_audit as audit
from src.benchmark import stem_pilot_inputs as pilot
from src.benchmark.chart_fidelity import inspect_source
from src.benchmark.input_view import FULL_MIX_INPUT_VIEW_ID, load_materialized_audio
from src.benchmark.models import BenchmarkEvent
from src.benchmark.prediction_artifact import render_prediction_artifact
from src.cli.benchmark import benchmark
from tests.benchmark.reviewed_subset_fixtures import (
    ReviewedSubsetRowSpec,
    build_reviewed_subset_oaf_fixture,
    build_reviewed_subset_reference_fixture,
)

CHART = [4000 * i + t for i in range(4) for t in [400, 620, 1050, 1730, 2090, 2400, 3300, 3450]]


def clicks(times):
    samples = np.zeros(16000 * 16)
    samples[np.array(times, dtype=int) * 16] = 0.9
    return samples


def inspect(audio, chart=CHART):
    events = [BenchmarkEvent("fixture", t / 1000, "kick", "ground_truth") for t in chart]
    return inspect_source(clicks(audio), 16000, events)


@pytest.mark.parametrize("shift", [-120, 0, 95])
def test_shift_and_unmatched_attacks(shift):
    row = inspect([t + shift for t in CHART if t != 620] + [1400 + shift])
    assert row["decision"] is None and row["musical_fidelity"] is None
    assert row["timing"]["median_offset_ms"] == pytest.approx(shift, abs=5)
    assert row["timing"]["agreeing_windows"] == 4
    reasons = {p["reason"]: p for p in row["proposals"]}
    assert reasons["suspected_extra_hits"]["chart_ms"] == [620]
    assert reasons["suspected_missing_hits"]["audio_ms"] == pytest.approx([1400 + shift], abs=5)
    assert ("bgm_alignment_problem" in reasons) == bool(shift)
    assert "unknown_completeness" in row["known_limitations"]


def test_drift_aliases_and_silence_never_suggest_correction():
    regular = list(range(200, 16000, 200))
    for row, state in [
        (inspect([t + (t // 4000) * 50 for t in CHART]), "suspected_drift"),
        (inspect(regular, regular), "ambiguous"),
        (inspect([]), "insufficient_evidence"),
    ]:
        assert row["timing"]["state"] == state
        assert not any("chart_shift_ms" in p for p in row["proposals"])
        assert all(w["disposition"] != "plausible_timing" for w in row["timing"]["windows"])
        assert row["decision"] is None


def fixture_inputs(root, monkeypatch):
    buf = BytesIO()
    sf.write(buf, clicks([t + 95 for t in CHART if t != 620] + [1495]), 16000, format="WAV")
    body = buf.getvalue()
    digest = sha256(body).hexdigest()
    path = root / "cache" / "sha256" / digest[:2] / digest
    path.parent.mkdir(parents=True)
    path.write_bytes(body)
    spec = ReviewedSubsetRowSpec(events=tuple(("13", t / 1000) for t in CHART))
    fixture = build_reviewed_subset_reference_fixture(
        root, eligible_count=2, row_specs=(spec, spec), audio_body=body
    )
    ref = fixture.reference_manifest_path
    timing = fixture.timing_manifest_path
    scope = root / "scope.json"
    scope.write_text(
        json.dumps(
            dict(
                ranked_simfile_ids=[101, 100],
                reference_manifest_sha256=ref.stem,
                reference_timing_manifest_sha256=timing.stem,
            )
        )
    )
    for key, value in dict(
        SCOPE_SHA256=sha256(scope.read_bytes()).hexdigest(),
        RANKED_SIMFILE_IDS=(101, 100),
        REFERENCE_MANIFEST_SHA256=ref.stem,
        TIMING_MANIFEST_SHA256=timing.stem,
    ).items():
        monkeypatch.setattr(pilot, key, value)
    return dict(
        scope=scope, reference_manifest=ref, timing_manifest=timing, cache_dir=root / "cache"
    )


def test_cli_reproducible_private_bundle(tmp_path, monkeypatch):
    options = fixture_inputs(tmp_path, monkeypatch)
    output = tmp_path / "first"
    args = ["audit-chart-fidelity", "--output-root", str(output)]
    for k, v in options.items():
        args.extend(["--" + k.replace("_", "-"), str(v)])
    result = CliRunner().invoke(benchmark, args)
    assert result.exit_code == 0, (result.output, result.exception)
    summary = json.loads(result.output)
    assert summary["measured"] == summary["candidates"] == 2
    assert summary["coverage"]["class"]["kick"]["events"] == 64
    assert summary["coverage"]["disposition"]["questionable"]["duration_ms"] == 32000
    private = output / "private"
    data = json.loads((private / "audit.json").read_bytes())
    assert [r["simfile_id"] for r in data["rows"]] == [101, 100]
    assert data["rows"][0]["timing"]["median_offset_ms"] == pytest.approx(95, abs=6)
    assert (private / "101.wav").exists()
    assert "101.wav" not in result.output and data["rows"][0]["source_sha256"] not in result.output
    assert set(p.name for p in output.iterdir()) == {"private", "summary.json"}
    second = tmp_path / "second"
    assert audit.run_audit(**options, output_root=second) == summary
    assert (private / "audit.json").read_bytes() == (second / "private/audit.json").read_bytes()
    assert (private / "index.html").read_bytes() == (second / "private/index.html").read_bytes()
    with pytest.raises(FileExistsError):
        audit.run_audit(**options, output_root=output)
    # Persist valid model artifacts with different confidences for the very same mix.
    model = build_reviewed_subset_oaf_fixture(tmp_path / "model", eligible_count=2)
    snapshot = json.loads(model.run_path.read_bytes())
    item = snapshot["items"][0]
    template = audit.read_prediction_artifact(
        (model.oaf_output_dir / item["prediction_path"]).read_bytes()
    ).prediction
    audio = load_materialized_audio(
        private / "100.wav",
        source_audio_id="100/bgm.wav",
        source_audio_sha256=data["rows"][1]["source_sha256"],
        input_view_id=FULL_MIX_INPUT_VIEW_ID,
        max_input_audio_frames=None,
    )
    event = template.events[0]
    digests = set()
    for score in (0.2, 0.9):
        prediction = replace(
            template,
            audio=audio,
            events=(replace(event, native=replace(event.native, confidence=score)),),
        )
        body = render_prediction_artifact(prediction)
        filename = f"prediction-{score}.jsonl"
        (tmp_path / filename).write_bytes(body)
        item.update(
            prediction_path=filename,
            prediction_artifact_sha256=sha256(body).hexdigest(),
            source_audio_sha256=audio.source_audio_sha256,
            input_audio_sha256=audio.input_audio_sha256,
            source_audio_content_hash=audio.source_audio_sha256,
        )
        snapshot.update(
            reference_manifest_sha256=pilot.REFERENCE_MANIFEST_SHA256,
            reference_timing_manifest_sha256=pilot.TIMING_MANIFEST_SHA256,
        )
        path = tmp_path / f"run-{score}.json"
        path.write_text(json.dumps(snapshot))
        dest = tmp_path / str(score)
        audit.run_audit(
            **options, output_root=dest, prediction_snapshot=path, prediction_root=tmp_path
        )
        absent, updated = json.loads((dest / "private/audit.json").read_bytes())["rows"]
        overlay = updated.pop("prediction")
        assert overlay["events"] == [[500, "kick"]]
        digests.add(overlay["sha256"])
        assert updated == data["rows"][1]
        assert absent == dict(data["rows"][0], unavailable=["prediction_missing_or_unverified"])
    assert len(digests) == 2


def test_missing_inputs_and_changed_lineage(tmp_path, monkeypatch):
    options = fixture_inputs(tmp_path, monkeypatch)
    next((tmp_path / "timing/events").glob("*.jsonl")).write_bytes(b"changed")
    next((tmp_path / "cache/sha256").glob("*/*")).write_bytes(b"changed")
    summary = audit.run_audit(**options, output_root=tmp_path / "missing")
    assert summary["candidates"] == 2 and summary["measured"] == 0
    assert summary["coverage"]["unavailable"]["reference_events"]["songs"] == 1
    assert summary["coverage"]["unavailable"]["source_missing_or_unverified"]["songs"] == 2
    options["scope"].write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        audit.run_audit(**options, output_root=tmp_path / "invalid")


def test_only_exact_prediction_overlay(tmp_path, monkeypatch):
    fixture = build_reviewed_subset_oaf_fixture(tmp_path, eligible_count=2)
    monkeypatch.setattr(pilot, "REFERENCE_MANIFEST_SHA256", fixture.reference_manifest_path.stem)
    monkeypatch.setattr(pilot, "TIMING_MANIFEST_SHA256", fixture.timing_manifest_path.stem)
    _, items = audit._load_snapshot(fixture.run_path)
    item = items[100]
    root = fixture.oaf_output_dir
    audio = audit.read_prediction_artifact(
        (root / item["prediction_path"]).read_bytes()
    ).prediction.audio
    assert audit._overlay(item, root, [audio])["events"] == [[500, "kick"]]
    with pytest.raises(ValueError, match="identity"):
        audit._overlay(item, root, [replace(audio, input_audio_sha256="0" * 64)])
    with pytest.raises(ValueError, match="digest"):
        audit._overlay(dict(item, prediction_artifact_sha256="0" * 64), root, [audio])


def test_silent_and_corrupt_stems_cannot_change_source_findings(tmp_path, monkeypatch):
    options = fixture_inputs(tmp_path, monkeypatch)
    source = next((tmp_path / "cache/sha256").glob("*/*"))
    stem = tmp_path / "silent.wav"
    sf.write(stem, np.zeros(44100 * 16), 44100, subtype="PCM_16")
    digest = sha256(stem.read_bytes()).hexdigest()
    members = pilot._members(2)
    view = pilot.HTDEMUCS_INPUT_VIEW_ID
    manifest = pilot._header(view, "a" * 64, members)
    manifest["rows"] = [
        dict(
            m,
            input_manifest=dict(
                schema="crux.input-view-manifest/v1",
                source_audio_id=f"{m['simfile_id']}/bgm.wav",
                source_audio_sha256=source.name,
                source_path=source.relative_to(options["cache_dir"]).as_posix(),
                input_audio_path=stem.name,
                input_audio_sha256=digest if m["rank"] == 1 else "0" * 64,
                input_view_id=view,
            ),
        )
        for m in members
    ]
    path = tmp_path / "prepared.json"
    path.write_text(json.dumps(manifest))
    output = tmp_path / "stems"
    audit.run_audit(**options, stem_manifest=path, output_root=output)
    private = output / "private"
    silent, corrupt = json.loads((private / "audit.json").read_bytes())["rows"]
    assert silent["stem_sha256"] == digest and silent["unavailable"] == []
    assert (private / "101-stem.wav").read_bytes() == stem.read_bytes()
    assert corrupt["unavailable"] == ["stem_missing_or_unverified"]
    assert not (private / "100-stem.wav").exists()
    assert silent["timing"] == corrupt["timing"]
    assert silent["timing"]["state"] == "offset"
    assert silent["proposals"] == corrupt["proposals"]
