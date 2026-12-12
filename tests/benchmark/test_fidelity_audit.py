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
from src.benchmark.chart_fidelity import _hit_proposals, inspect_source, measure_timing
from src.benchmark.input_view import FULL_MIX_INPUT_VIEW_ID, load_materialized_audio
from src.benchmark.models import BenchmarkEvent
from src.benchmark.oaf_corpus_run import inference_config_sha256, render_oaf_corpus_run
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


def test_strong_peak_still_needs_five_distinct_matches():
    timing = measure_timing(CHART[:8], CHART[:4] + [3600], 4000)
    window = timing["windows"][0]
    assert window["support"] == 0.5
    assert window["state"] == "insufficient_evidence"
    assert window["offset_ms"] is None


@pytest.mark.parametrize("hits", range(6))
def test_sparse_chart_window_affects_disposition_but_not_lag_consensus(hits):
    chart = CHART[:8] + CHART[8 : 8 + hits] + CHART[16:]
    row = inspect(chart, chart)
    timing = row["timing"]
    assert timing["state"] == "consistent"
    assert timing["median_offset_ms"] == pytest.approx(0, abs=5)
    assert timing["active_windows"] == timing["agreeing_windows"] == (4 if hits == 5 else 3)
    window = timing["windows"][1]
    assert window["hits"] == hits
    assert window["disposition"] == ("plausible_timing" if hits == 5 else "unverified")
    assert row["disposition"] == ("questionable" if 0 < hits < 5 else "plausible_timing")


def test_measured_windows_without_consensus_are_ambiguous():
    chart = CHART + [16000 + t for t in CHART[:8]]
    timing = measure_timing(chart, [t if t < 12000 else t + 40 for t in chart], 20000)
    assert timing["measured_windows"] == 5
    assert timing["agreeing_windows"] == 3
    assert timing["state"] == "ambiguous"
    assert not any(w["compare_hits"] for w in timing["windows"])


def test_close_clicks_survive_hit_comparison_while_isolated_omissions_remain_visible():
    chart = sorted([*CHART, 435])
    row = inspect([t for t in chart if t != 1050], chart)
    assert row["timing"]["state"] == "consistent"
    assert row["proposals"] == [dict(reason="suspected_extra_hits", chart_ms=[1050])]


def test_boundary_matches_prefer_minimum_error_without_losing_pairs():
    timing = dict(median_offset_ms=0, windows=[dict(start_ms=4000, end_ms=8000, compare_hits=True)])
    assert not list(_hit_proposals([3970, 4005], [4005], timing, 8000))
    assert not list(_hit_proposals([4005], [3970, 4005], timing, 8000))
    assert not list(_hit_proposals([4000, 4040], [4040, 4090], timing, 8000))


def test_submillisecond_recording_edges_are_classified_before_rounding():
    row = inspect(CHART, [-0.4, *CHART, 15999.6, 16000])
    outside = next(p for p in row["proposals"] if p["reason"] == "chart_outside_recording")
    assert len(outside["chart_ms"]) == 2
    assert outside["chart_ms"][0] < 0
    assert row["timing"]["windows"][0]["hits"] == 8
    assert row["timing"]["windows"][-1]["hits"] == 9
    assert not any(
        p["reason"] == "chart_outside_recording"
        for p in inspect(CHART, [*CHART, 15999.6])["proposals"]
    )


@pytest.mark.parametrize(("shift", "edge"), [(120, 15950), (-120, 50)])
def test_coverage_excludes_attacks_shifted_out_of_recording(shift, edge):
    row = inspect([t + shift for t in CHART], [*CHART, edge])
    summary = audit.coverage([dict(row, density_band="low", unavailable=[])])
    assert summary["hit_comparison"] == {
        "compared": {"windows": 4, "duration_ms": 16000, "attacks": 32},
        "skipped": {"windows": 0, "duration_ms": 0, "attacks": 1},
    }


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


def invoke_audit(output, **options):
    args = ["audit-chart-fidelity", "--output-root", str(output)]
    for k, v in options.items():
        args.extend(["--" + k.replace("_", "-"), str(v)])
    return CliRunner().invoke(benchmark, args)


def test_cli_rejects_unpaired_prediction_arguments(tmp_path, monkeypatch):
    options = fixture_inputs(tmp_path, monkeypatch)
    output = tmp_path / "invalid"
    result = invoke_audit(output, **options, prediction_root=tmp_path)
    assert result.exit_code == 1
    assert "supply both prediction snapshot and prediction root" in result.output
    assert not output.exists()


@pytest.mark.parametrize("missing", [True, False], ids=["deleted", "corrupt"])
def test_cli_partial_audit_retains_duration_and_does_not_rerank(tmp_path, monkeypatch, missing):
    options = fixture_inputs(tmp_path, monkeypatch)
    artifact = next((tmp_path / "timing/events").glob("*.jsonl"))
    if missing:
        artifact.unlink()
    else:
        artifact.write_bytes(b"changed")
    output = tmp_path / "partial"
    result = invoke_audit(output, **options)
    assert result.exit_code == 1
    summary = json.loads(result.output)
    assert summary == json.loads((output / "summary.json").read_bytes())
    assert summary["measured"] == 1
    assert summary["coverage"]["unavailable"]["reference_events"]["duration_ms"] == 16000
    assert summary["coverage"]["density"]["unknown"]["songs"] == 2


def test_cli_invalid_optional_path_types_keep_source_results(tmp_path, monkeypatch):
    options = fixture_inputs(tmp_path, monkeypatch)
    result = invoke_audit(
        tmp_path / "invalid-paths",
        **options,
        stem_manifest=tmp_path,
        prediction_snapshot=tmp_path,
        prediction_root=options["scope"],
    )
    assert result.exit_code == 0, result.output
    summary = json.loads(result.output)
    assert summary["measured"] == 2
    assert summary["coverage"]["unavailable"]["stem_missing_or_unverified"]["songs"] == 2
    assert summary["coverage"]["unavailable"]["prediction_missing_or_unverified"]["songs"] == 2


def test_cli_reproducible_private_bundle(tmp_path, monkeypatch):
    options = fixture_inputs(tmp_path, monkeypatch)
    output = tmp_path / "first"
    result = invoke_audit(output, **options)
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
        path.write_bytes(render_oaf_corpus_run(snapshot))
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

    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    summary = audit.run_audit(
        **options, output_root=tmp_path / "bad-root", prediction_snapshot=path, prediction_root=loop
    )
    assert summary["measured"] == 2
    assert summary["coverage"]["unavailable"]["prediction_missing_or_unverified"]["songs"] == 2

    # An otherwise valid prediction for the same audio but another chart is unusable.
    item["selected_chart_key"] = "100/other.dtx"
    path = tmp_path / "wrong-chart.json"
    path.write_bytes(render_oaf_corpus_run(snapshot))
    dest = tmp_path / "wrong-chart"
    audit.run_audit(**options, output_root=dest, prediction_snapshot=path, prediction_root=tmp_path)
    updated = json.loads((dest / "private/audit.json").read_bytes())["rows"][1]
    assert updated == dict(data["rows"][1], unavailable=["prediction_missing_or_unverified"])


def test_rejects_replaced_manifest_and_quarantined_member(tmp_path, monkeypatch):
    options = fixture_inputs(tmp_path, monkeypatch)
    other = build_reviewed_subset_reference_fixture(tmp_path / "other", eligible_count=2)
    with pytest.raises(ValueError, match="digest mismatch"):
        audit.run_audit(
            **dict(options, reference_manifest=other.reference_manifest_path),
            output_root=tmp_path / "replaced",
        )
    refs = audit.load_reference_set_manifest(options["reference_manifest"])
    first, second = refs.rows
    blocked = replace(first, view=replace(first.view, eligibility_status="quarantined"))
    monkeypatch.setattr(
        audit, "load_reference_set_manifest", lambda _: replace(refs, rows=(blocked, second))
    )
    with pytest.raises(ValueError, match="eligibility changed"):
        audit.run_audit(**options, output_root=tmp_path / "quarantined")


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


@pytest.mark.parametrize("failure", ["missing", "corrupt", "loop", "runtime"])
def test_silent_and_unavailable_stems_cannot_change_source_findings(tmp_path, monkeypatch, failure):
    options = fixture_inputs(tmp_path, monkeypatch)
    source = next((tmp_path / "cache/sha256").glob("*/*"))
    stem = tmp_path / "silent.wav"
    sf.write(stem, np.zeros(44100 * 16), 44100, subtype="PCM_16")
    digest = sha256(stem.read_bytes()).hexdigest()
    members = pilot._members(1 if failure == "missing" else 2)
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
    if failure == "loop":
        loop = tmp_path / "loop.wav"
        loop.symlink_to(loop)
        manifest["rows"][1]["input_manifest"].update(
            input_audio_path=loop.name, input_audio_sha256=digest
        )
    if failure == "runtime":
        materialize = pilot.materialize_prepared_audio

        def stage(prepared, row, *args, **kwargs):
            if row.simfile_id == 100:
                raise RuntimeError("could not stage stem")
            return materialize(prepared, row, *args, **kwargs)

        monkeypatch.setattr(pilot, "materialize_prepared_audio", stage)
    path = tmp_path / "prepared.json"
    path.write_text(json.dumps(manifest))
    output = tmp_path / "stems"
    audit.run_audit(**options, stem_manifest=path, output_root=output)
    private = output / "private"
    silent, unavailable = json.loads((private / "audit.json").read_bytes())["rows"]
    assert silent["stem_sha256"] == digest and silent["unavailable"] == []
    assert (private / "101-stem.wav").read_bytes() == stem.read_bytes()
    assert unavailable["unavailable"] == ["stem_missing_or_unverified"]
    assert not (private / "100-stem.wav").exists()
    assert silent["timing"] == unavailable["timing"]
    assert silent["timing"]["state"] == "offset"
    assert silent["proposals"] == unavailable["proposals"]


def test_unverified_and_off_recording_attacks_are_not_hit_disagreements():
    # Three strong windows must not turn the silent second window into eight errors.
    row = inspect([t for t in CHART if not 4000 <= t < 8000], [-10, *CHART, 17000])
    assert row["timing"]["state"] == "consistent"
    assert row["timing"]["windows"][1]["disposition"] == "unverified"
    assert row["proposals"] == [{"reason": "chart_outside_recording", "chart_ms": [-10, 17000]}]
    assert row["disposition"] == "questionable"


def test_ambiguous_window_does_not_drive_arrangement_review():
    periodic = list(range(4200, 7900, 200))
    stable = [t for t in CHART if not 4000 <= t < 8000]
    row = inspect(stable + periodic, sorted(stable + periodic[::2]))
    assert row["timing"]["state"] == "consistent"
    assert row["timing"]["windows"][1]["state"] == "ambiguous"
    assert not row["proposals"]


def test_only_sufficiently_supported_windows_produce_hit_proposals():
    # The attack at 3.950 s lands in the next audio window after applying the lag.
    chart = sorted([*CHART, 3950])
    row = inspect([t + 120 for t in chart if t != 3950 and not 4000 <= t < 8000] + [4500], chart)
    assert row["timing"]["state"] == "offset"
    reasons = {p["reason"]: p for p in row["proposals"]}
    assert reasons["suspected_extra_hits"]["chart_ms"] == [3950]
    assert "suspected_missing_hits" not in reasons
    assert "check_gameplay_arrangement" not in reasons


def test_invalid_optional_inputs_leave_source_audit_intact(tmp_path, monkeypatch):
    options = fixture_inputs(tmp_path, monkeypatch)
    output = tmp_path / "no-overlays"
    bad = tmp_path / "invalid.json"
    bad.write_text("{}")
    summary = audit.run_audit(
        **options,
        output_root=output,
        stem_manifest=tmp_path / "absent.json",
        prediction_snapshot=bad,
        prediction_root=tmp_path,
    )
    assert summary["measured"] == 2
    assert summary["coverage"]["unavailable"]["stem_missing_or_unverified"]["songs"] == 2
    assert summary["coverage"]["unavailable"]["prediction_missing_or_unverified"]["songs"] == 2
    assert (output / "private/index.html").exists()


def test_malformed_run_and_conflicting_map_rejected(tmp_path, monkeypatch):
    fixture = build_reviewed_subset_oaf_fixture(tmp_path, eligible_count=2)
    with pytest.raises(ValueError, match="lineage mismatch"):
        audit._load_snapshot(fixture.run_path)
    monkeypatch.setattr(pilot, "REFERENCE_MANIFEST_SHA256", fixture.reference_manifest_path.stem)
    monkeypatch.setattr(pilot, "TIMING_MANIFEST_SHA256", fixture.timing_manifest_path.stem)
    original = json.loads(fixture.run_path.read_bytes())
    for change in (
        dict(schema="unexpected"),
        dict(success_count=99),
        dict(prediction_map_version="other"),
    ):
        altered = tmp_path / "altered.json"
        altered.write_bytes(pilot.canonical_json_bytes(dict(original, **change)))
        with pytest.raises(ValueError):
            audit._load_snapshot(altered)


@pytest.mark.parametrize("reason", ["source_decode_failed", "source_analysis_failed"])
def test_source_failure_preserves_remaining_rows(tmp_path, monkeypatch, reason):
    options = fixture_inputs(tmp_path, monkeypatch)
    materialize = audit.materialize_full_mix_audio

    def decode(source, path, **kwargs):
        if path.name == "101.wav" and reason == "source_decode_failed":
            raise RuntimeError("decode failed")
        return materialize(source, path, **kwargs)

    def analyze(samples, rate, events):
        if events[0].chart_id == "101":
            samples[0] = np.nan
        return inspect_source(samples, rate, events)

    monkeypatch.setattr(audit, "materialize_full_mix_audio", decode)
    monkeypatch.setattr(audit, "inspect_source", analyze)
    output = tmp_path / "partial"
    summary = audit.run_audit(**options, output_root=output)
    assert summary["measured"] == 1
    assert summary["coverage"]["disposition"]["missing_input"]["duration_ms"] == 16000
    assert summary["coverage"]["unavailable"][reason]["songs"] == 1
    assert (output / "private/100.wav").exists()
    assert not (output / "private/101.wav").exists()


@pytest.mark.parametrize(
    ("error", "cleanup_fails"), [(OSError, False), (sf.SoundFileError, False), (OSError, True)]
)
def test_decode_error_cleans_partial_mix_and_keeps_other_sources(
    tmp_path, monkeypatch, error, cleanup_fails
):
    options = fixture_inputs(tmp_path, monkeypatch)
    read = sf.read
    output = tmp_path / "partial"
    failed_mix = output / "private/101.wav"

    def read_audio(path, *args, **kwargs):
        if path == failed_mix:
            raise error("cannot read staged mix")
        return read(path, *args, **kwargs)

    monkeypatch.setattr(sf, "read", read_audio)
    if cleanup_fails:
        unlink = type(failed_mix).unlink

        def protected_unlink(path, **kwargs):
            if path == failed_mix:
                raise PermissionError("read-only mix")
            return unlink(path, **kwargs)

        monkeypatch.setattr(type(failed_mix), "unlink", protected_unlink)

    summary = audit.run_audit(**options, output_root=output)
    assert summary["measured"] == 1
    assert summary["coverage"]["unavailable"]["source_decode_failed"]["songs"] == 1
    assert failed_mix.exists() == cleanup_fails
    assert ("mix_cleanup_failed" in summary["coverage"]["unavailable"]) == cleanup_fails
    assert (output / "private/100.wav").exists()


@pytest.mark.parametrize("lag", [-290, 290])
def test_window_keeps_full_match_tolerance_at_extreme_lags(lag):
    chart = [4005, 4760, 5890, 6320, 7995]
    onsets = [t + lag for t in chart]
    if lag > 0:
        onsets[-1] += 35
    else:
        onsets[0] -= 35
    window = measure_timing(chart, onsets, 12000)["windows"][1]
    assert window["offset_ms"] == lag
    assert window["matched"] == 5


@pytest.mark.parametrize(("lag", "attack", "onset"), [(100, 15910, 15980), (-100, 90, 20)])
def test_edge_jitter_can_explain_onset_without_counting_unobservable_attack(lag, attack, onset):
    timing = dict(median_offset_ms=lag, windows=[dict(start_ms=0, end_ms=16000, compare_hits=True)])
    assert not list(_hit_proposals([attack], [onset], timing, 16000))
    assert not list(_hit_proposals([attack], [], timing, 16000))


def test_inclusive_matching_tolerance_is_independent_of_timestamp():
    timing = dict(median_offset_ms=0, windows=[dict(start_ms=0, end_ms=3000, compare_hits=True)])
    times = [100, 500, 1000, 1500, 2000]
    for shift in (-50, 50):
        assert not list(_hit_proposals(times, [t + shift for t in times], timing, 3000))
    assert list(_hit_proposals(times, [t + 51 for t in times], timing, 3000))


def test_out_of_range_shift_cannot_match_an_unobservable_attack():
    timing = dict(median_offset_ms=120, windows=[dict(start_ms=0, end_ms=4000, compare_hits=True)])
    assert not list(_hit_proposals([3950], [], timing, 4000))


def test_jitter_across_unverified_window_edge_is_not_an_omission():
    timing = dict(median_offset_ms=100, windows=[dict(start_ms=0, end_ms=4000, compare_hits=True)])
    assert not list(_hit_proposals([3990], [4105], timing, 8000))
    assert not list(_hit_proposals([4005], [4090], timing, 8000))


def test_coverage_separates_skipped_ranges_from_analyzed_recordings():
    row = inspect([t for t in CHART if not 4000 <= t < 8000])
    summary = audit.coverage([dict(row, density_band="low", unavailable=[])])
    assert summary["hit_comparison"] == {
        "compared": {"windows": 3, "duration_ms": 12000, "attacks": 24},
        "skipped": {"windows": 1, "duration_ms": 4000, "attacks": 8},
    }


def test_derived_prediction_requires_same_prepared_manifest_and_separator(tmp_path, monkeypatch):
    fixture = build_reviewed_subset_oaf_fixture(tmp_path, eligible_count=2)
    monkeypatch.setattr(pilot, "REFERENCE_MANIFEST_SHA256", fixture.reference_manifest_path.stem)
    monkeypatch.setattr(pilot, "TIMING_MANIFEST_SHA256", fixture.timing_manifest_path.stem)
    snapshot = json.loads(fixture.run_path.read_bytes())
    view = pilot.HTDEMUCS_INPUT_VIEW_ID
    config = snapshot["inference_config"]
    config.update(input_view_id=view, separator_lock_sha256="1" * 64)
    snapshot.update(
        input_view_id=view,
        include_simfile_ids=[100, 101],
        inference_config_sha256=inference_config_sha256(config),
        prepared_input_manifest_sha256="2" * 64,
    )
    path = tmp_path / "derived.json"
    path.write_bytes(render_oaf_corpus_run(snapshot))
    stems = pilot.PreparedInputManifest(
        path,
        "2" * 64,
        pilot.SCOPE_SHA256,
        pilot.REFERENCE_MANIFEST_SHA256,
        pilot.TIMING_MANIFEST_SHA256,
        view,
        "1" * 64,
        (),
    )
    assert len(audit._load_snapshot(path, stems)[1]) == 2
    for other in (
        None,
        replace(stems, sha256="3" * 64),
        replace(stems, separator_lock_sha256="4" * 64),
    ):
        with pytest.raises(ValueError, match="prepared stem"):
            audit._load_snapshot(path, other)
