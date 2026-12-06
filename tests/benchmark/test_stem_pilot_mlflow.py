"""End-to-end publication of the seven pair directories with synthetic final evidence."""

from decimal import Decimal

import pytest

from src.benchmark.backend_identity import canonical_json_bytes, sha256_hex, strict_json_loads
from src.benchmark.mlflow_export import (
    MlflowProjectionError,
    MlflowPublicationError,
    build_matching_runs_filter,
)
from src.benchmark.muscriptor_comparison import PILOT_COMPARISON_SCHEMA, PILOT_TOLERANCES_MS
from src.benchmark.stem_pilot_inputs import (
    PREPARED_INPUT_SCHEMA,
    RANKED_SIMFILE_IDS,
    REFERENCE_MANIFEST_SHA256,
    SCOPE_SHA256,
    TIMING_MANIFEST_SHA256,
)
from src.benchmark.stem_pilot_mlflow import (
    BACKENDS,
    COHORT_LABELS,
    PAIR_FILES,
    PAIRS,
    VIEW_IDS,
    build_stem_pilot_projection,
    staged_summary_snapshot,
)
from tests.benchmark.test_mlflow_export import (
    _FakeClient,
    _FakePage,
    _matching_run,
    _publish,
)
from tests.benchmark.test_mlflow_export import (
    mlflow_entities_stub as mlflow_entities_stub,
)


def _digest(label):
    return sha256_hex(label.encode())


def _write(path, value):
    content = canonical_json_bytes(value)
    path.write_bytes(content)
    return sha256_hex(content)


@pytest.fixture
def evidence(tmp_path):
    comparisons, prepared = tmp_path / "comparisons", tmp_path / "prepared"
    members = [{"rank": rank, "simfile_id": i} for rank, i in enumerate(RANKED_SIMFILE_IDS, 1)]
    manifests = {}
    for view, view_id in VIEW_IDS.items():
        directory = prepared / view
        directory.mkdir(parents=True)
        header = {
            "schema": PREPARED_INPUT_SCHEMA,
            "members": members,
            "input_view_id": view_id,
            "scope_sha256": SCOPE_SHA256,
            "reference_manifest_sha256": REFERENCE_MANIFEST_SHA256,
            "timing_manifest_sha256": TIMING_MANIFEST_SHA256,
        }
        derived = view != "full_mix"
        if derived:
            header["separator_lock_sha256"] = _digest(view)
        rows, metrics = [], []
        for member in members:
            source = _digest(str(member["simfile_id"]))
            digest = _digest(source + view)
            row = {
                **member,
                "input_manifest": {
                    "schema": "crux.input-view-manifest/v1",
                    "source_audio_id": str(member["simfile_id"]),
                    "source_audio_sha256": source,
                    "source_path": f"sha256/{source[:2]}/{source}",
                    "input_audio_path": f"audio/{digest}.wav",
                    "input_audio_sha256": digest,
                    "input_view_id": view_id,
                },
            }
            rows.append(row)
            metrics.append(
                {
                    **row,
                    "disposition": "ready",
                    "cold_separation_seconds": 2 if derived else None,
                    "cache_hit": False if derived else None,
                    "stem_bytes": 100 if derived else None,
                    "stem_sha256": digest if derived else None,
                    "qc": {} if derived else None,
                    "canonical_bytes": 100,
                }
            )
        manifests[view] = _write(
            directory / "prepared-input-manifest.json", {**header, "rows": rows}
        )
        _write(
            directory / "preparation-metrics.json",
            {"header": header, "rows": metrics, "prepared_manifest_sha256": manifests[view]},
        )
    models = {}
    for label in COHORT_LABELS:
        family, view = label.split("_", 1)
        models[label] = {
            "model_id": family,
            "cohort_id": label,
            "backend_id": BACKENDS[family],
            "input_view_id": VIEW_IDS[view],
            "model_lock_sha256": _digest(family),
            "prepared_input_manifest_sha256": manifests[view],
            "inference_config_sha256": _digest(label),
            "snapshot_sha256": _digest(label),
            "runtime_sha256": _digest(family) if family == "oaf" else None,
            "environment_sha256": _digest(family) if family == "muscriptor" else None,
            "separator_lock_sha256": None if view == "full_mix" else _digest(view),
            "overall_status": "partial",
            "population": {
                "total_count": 30,
                "success_count": 29,
                "failed_count": 1,
                "skipped_count": 0,
                "quarantined_count": 0,
            },
            "runtime": {"measured_wall_time_sec": 5},
        }
    ids = sorted((str(i) for i in RANKED_SIMFILE_IDS[:-1]), key=int)
    defined, undefined_id = ids[:-1], ids[-1]
    metric_fields = ("precision", "recall", "f1")
    left_scores = dict.fromkeys(metric_fields, Decimal("0.5"))
    right_scores = dict.fromkeys(metric_fields, Decimal("0.666667"))
    for left, right in PAIRS:
        pair = f"{left}_vs_{right}"
        directory = comparisons / pair
        directory.mkdir(parents=True)
        same_model = left.split("_", 1)[0] == right.split("_", 1)[0]
        row = {
            "mode": "raw",
            "tolerance_ms": 50,
            "pairable_song_count": len(ids),
            left: {"tp": len(ids), "fp": len(ids), "fn": len(ids), **left_scores},
            right: {
                "tp": 2 * len(defined),
                "fp": len(defined),
                "fn": len(defined),
                **right_scores,
            },
            "delta": dict.fromkeys(metric_fields, Decimal("0.166667")),
        }
        exclusions = {
            f"{left}_only_success": [],
            f"{right}_only_success": [],
            "source_audio_mismatch": [],
            "both_failed": [str(RANKED_SIMFILE_IDS[-1])],
            "other_neither_success": [],
        }
        summary = {
            "schema": PILOT_COMPARISON_SCHEMA,
            "identity": {
                "scope_sha256": SCOPE_SHA256,
                "mode": "same-model" if same_model else "same-input",
                "reference_manifest_sha256": REFERENCE_MANIFEST_SHA256,
                "reference_timing_manifest_sha256": TIMING_MANIFEST_SHA256,
            },
            "models": {left: models[left], right: models[right]},
            "pairing": {
                "paired_ids": ids,
                "exclusion_ids": exclusions,
                "exclusions": {key: len(members) for key, members in exclusions.items()},
                "paired_song_row_count": 6 * len(ids),
                "paired_class_row_count": 0,
                "pairable_success_intersection": len(ids),
            },
            "primary": row,
            "supporting_raw": [{**row, "tolerance_ms": 30}, {**row, "tolerance_ms": 100}],
            "aligned_diagnostics": [
                {**row, "mode": "aligned", "tolerance_ms": t} for t in (30, 50, 100)
            ],
            "decision": {
                "defined_ids": defined,
                "undefined_ids": [undefined_id],
                "undefined": 1,
                "wins": len(defined),
                "ties": 0,
                "losses": 0,
                "outcome": "pass" if same_model else None,
                "defined_primary": {
                    **row,
                    "pairable_song_count": len(defined),
                    left: {
                        "tp": len(defined),
                        "fp": len(defined),
                        "fn": len(defined),
                        **left_scores,
                    },
                },
            },
        }
        _write(directory / "summary.json", summary)
        (directory / "summary.md").write_text(f"{pair} summary\n")
        header = f"simfile_id,mode,tolerance_ms,{left}_f1,{right}_f1,delta_f1\n"
        count_header = ",".join(
            f"{label}_{key}" for label in (left, right) for key in ("tp", "fp", "fn")
        )
        (directory / "paired_per_song.csv").write_text(
            header.rstrip()
            + f",{count_header}\n"
            + "".join(
                f"{i},{mode},{t},0.5,0.666667,0.166667,1,1,1,2,1,1\n"
                if i != undefined_id
                else f"{i},{mode},{t},0.5,,,1,1,1,0,0,0\n"
                for i in ids
                for t in PILOT_TOLERANCES_MS
                for mode in ("raw", "aligned")
            )
        )
        (directory / "paired_per_class.csv").write_text(header)
    return comparisons, prepared


@pytest.mark.usefixtures("mlflow_entities_stub")
def test_publish_verify_and_repeat_summary(evidence):
    comparisons, prepared = evidence
    with staged_summary_snapshot(comparisons, prepared) as stage:
        projection = build_stem_pilot_projection(stage)
        assert projection.metrics["preparation.spleeter.observed_cold_separation_seconds"] == 60
        assert projection.metrics["oaf_spleeter.observed_separator_plus_model_seconds"] == 65
        assert projection.metrics["muscriptor_spleeter.observed_separator_plus_model_seconds"] == 65
        client = _FakeClient(_FakePage([]))
        first = _publish(projection, client)
        assert first.created
        assert client.searches[0]["filter_string"] == build_matching_runs_filter(
            projection.tags, projection.search_tag_keys
        )
        assert "crux.cohort_id" not in client.searches[0]["filter_string"]
        assert "crux.comparison_id" in client.searches[0]["filter_string"]
        assert len(client.stored_artifacts) == 35
        for left, right in PAIRS:
            pair = f"{left}_vs_{right}"
            for name in PAIR_FILES:
                assert (
                    client.stored_artifacts[f"crux-reports/{pair}__{name}"]
                    == (comparisons / pair / name).read_bytes()
                )
    with staged_summary_snapshot(comparisons, prepared) as stage:
        copy = build_stem_pilot_projection(stage)
        assert projection.tags == copy.tags
        client.page = _FakePage(
            [_matching_run(first.projection_sha256, "FINISHED", run_id=first.run_id)]
        )
        again = _publish(copy, client)
        assert again.status == "already_published" and again.run_id == first.run_id


@pytest.mark.usefixtures("mlflow_entities_stub")
def test_changed_cost_distinguishes_summaries_and_changed_comparison_conflicts(evidence):
    comparisons, prepared = evidence
    with staged_summary_snapshot(comparisons, prepared) as stage:
        original = build_stem_pilot_projection(stage)
    cost_file = prepared / "spleeter" / "preparation-metrics.json"
    costs = strict_json_loads(cost_file.read_bytes())
    costs["rows"][0]["cold_separation_seconds"] += 1
    _write(cost_file, costs)
    with staged_summary_snapshot(comparisons, prepared) as stage:
        revised = build_stem_pilot_projection(stage)
        assert original.tags["crux.pilot_scope_sha256"] == revised.tags["crux.pilot_scope_sha256"]
        assert original.tags["crux.comparison_id"] != revised.tags["crux.comparison_id"]
        client = _FakeClient(_FakePage([]), artifact_error=OSError("interrupted"))
        with pytest.raises(MlflowPublicationError) as raised:
            _publish(revised, client)
        assert raised.value.code == "artifact_upload_failed"
        client.page = _FakePage([_matching_run(revised.tags["crux.projection_sha256"], "FAILED")])
        assert _publish(revised, client).created
    pair = "_vs_".join(PAIRS[0])
    (comparisons / pair / "summary.md").write_text("different generated rendering")
    with staged_summary_snapshot(comparisons, prepared) as stage:
        changed = build_stem_pilot_projection(stage)
        assert changed.tags["crux.comparison_id"] == revised.tags["crux.comparison_id"]
        client.page = _FakePage([_matching_run(revised.tags["crux.projection_sha256"], "FINISHED")])
        with pytest.raises(MlflowPublicationError) as raised:
            _publish(changed, client)
        assert raised.value.code == "run_conflict"


@pytest.mark.parametrize(
    "mutation",
    [
        "manifest",
        "pending",
        "status",
        "complete",
        "empty",
        "labels",
        "exclusions",
        "aliased_exclusions",
        "aligned",
        "supporting",
    ],
)
def test_summary_rejects_incomplete_or_crosswired_evidence(evidence, mutation):
    comparisons, prepared = evidence
    left, right = PAIRS[0]
    with staged_summary_snapshot(comparisons, prepared) as stage:
        path = stage / (
            f"{left}_vs_{right}__summary.json"
            if mutation not in ("manifest", "pending")
            else "spleeter__preparation-metrics.json"
        )
        payload = strict_json_loads(path.read_bytes())
        if mutation == "manifest":
            payload["prepared_manifest_sha256"] = "0" * 64
        elif mutation == "pending":
            payload["rows"][0]["disposition"] = "pending"
        elif mutation == "status":
            payload["models"][left]["overall_status"] = "failed"
        elif mutation == "complete":
            payload["models"][left]["overall_status"] = "complete"
        elif mutation == "empty":
            payload["pairing"].update(paired_ids=[], pairable_success_intersection=0)
        elif mutation == "labels":
            payload["models"][right]["input_view_id"] = VIEW_IDS["htdemucs"]
        elif mutation == "exclusions":
            payload["pairing"].pop("exclusion_ids")
        elif mutation == "aliased_exclusions":
            payload["pairing"]["exclusion_ids"]["both_failed"] = payload["pairing"]["paired_ids"][
                :1
            ]
        elif mutation == "aligned":
            payload["aligned_diagnostics"] = []
        else:
            payload["supporting_raw"].pop()
        _write(path, payload)
        with pytest.raises(MlflowProjectionError):
            build_stem_pilot_projection(stage)


def test_snapshot_bound_pipeline_timing(evidence):
    comparisons, prepared = evidence
    timings = {
        label: {
            "snapshot_sha256": _digest(label),
            "final_run_wall_seconds": 10,
            "scoring_wall_seconds": None,
        }
        for label in COHORT_LABELS
    }
    _write(comparisons / "pipeline-metrics.json", timings)
    with staged_summary_snapshot(comparisons, prepared) as stage:
        projection = build_stem_pilot_projection(stage)
        assert len(projection.artifacts) == 36
        assert projection.metrics["oaf_spleeter.runtime.final_run_wall_seconds"] == 10
        assert "oaf_spleeter.runtime.scoring_wall_seconds" not in projection.metrics
        timings["oaf_spleeter"]["snapshot_sha256"] = "0" * 64
        _write(stage / "pipeline-metrics.json", timings)
        with pytest.raises(MlflowProjectionError, match="timing lineage"):
            build_stem_pilot_projection(stage)


def test_summary_requires_measured_muscriptor_environment(evidence):
    comparisons, prepared = evidence
    left, right = PAIRS[-1]
    with staged_summary_snapshot(comparisons, prepared) as stage:
        path = stage / f"{left}_vs_{right}__summary.json"
        payload = strict_json_loads(path.read_bytes())
        payload["models"][right].pop("environment_sha256")
        _write(path, payload)
        with pytest.raises(MlflowProjectionError, match="missing environment_sha256"):
            build_stem_pilot_projection(stage)


@pytest.mark.parametrize(
    ("family", "key"),
    [
        ("oaf", "runtime_sha256"),
        ("muscriptor", "environment_sha256"),
        ("muscriptor", "model_lock_sha256"),
    ],
)
def test_summary_requires_matching_runtime_and_model_lock_across_views(evidence, family, key):
    comparisons, prepared = evidence
    label = f"{family}_htdemucs"
    with staged_summary_snapshot(comparisons, prepared) as stage:
        for path in stage.glob("*__summary.json"):
            payload = strict_json_loads(path.read_bytes())
            if label in payload["models"]:
                payload["models"][label][key] = _digest("changed identity")
                _write(path, payload)
        with pytest.raises(
            MlflowProjectionError, match=f"inconsistent {family} runtime or model lock across views"
        ):
            build_stem_pilot_projection(stage)


@pytest.mark.parametrize(
    ("section", "side", "field"),
    [
        ("primary", "left", "precision"),
        ("supporting_raw", "right", "recall"),
        ("aligned_diagnostics", "delta", "f1"),
        ("defined_primary", "left", "f1"),
    ],
)
def test_summary_rejects_wrong_pooled_metrics(evidence, section, side, field):
    comparisons, prepared = evidence
    left, right = PAIRS[0]
    with staged_summary_snapshot(comparisons, prepared) as stage:
        path = stage / f"{left}_vs_{right}__summary.json"
        payload = strict_json_loads(path.read_bytes())
        row = payload["decision"][section] if section == "defined_primary" else payload[section]
        if isinstance(row, list):
            row = row[0]
        row[{"left": left, "right": right, "delta": "delta"}[side]][field] = Decimal("0.9")
        _write(path, payload)
        with pytest.raises(
            MlflowProjectionError, match=rf"pooled .* {field} disagrees with event counts"
        ):
            build_stem_pilot_projection(stage)


def test_summary_rejects_song_csv_from_another_generation(evidence):
    comparisons, prepared = evidence
    pair = "_vs_".join(PAIRS[0])
    path = comparisons / pair / "paired_per_song.csv"
    path.write_text(path.read_text().replace(",0.166667,", ",-0.166667,", 1))
    with staged_summary_snapshot(comparisons, prepared) as stage:
        with pytest.raises(MlflowProjectionError, match="delta disagrees with event counts"):
            build_stem_pilot_projection(stage)


@pytest.mark.parametrize(
    "mutation", ["outcome", "counts", "subset_counts", "defined_population", "same_input"]
)
def test_rejects_inconsistent_expansion_evidence(evidence, mutation):
    comparisons, prepared = evidence
    left, right = PAIRS[-1] if mutation == "same_input" else PAIRS[0]
    path = comparisons / f"{left}_vs_{right}" / "summary.json"
    summary = strict_json_loads(path.read_bytes())
    decision = summary["decision"]
    if mutation == "outcome":
        decision["outcome"] = "does_not_pass"
    elif mutation == "counts":
        # Displayed F1 rounds to a +0.020000 delta but the exact delta falls below the threshold.
        for row in (summary["primary"], decision["defined_primary"]):
            row[left].update(tp=50000000, fp=50000000, fn=50000000)
            row[right].update(tp=51999999, fp=48000001, fn=48000001)
    elif mutation == "subset_counts":
        decision["defined_primary"][left]["tp"] += 1
    elif mutation == "defined_population":
        decision["defined_primary"]["pairable_song_count"] -= 1
    else:
        decision["outcome"] = "pass"
    _write(path, summary)
    with (
        staged_summary_snapshot(comparisons, prepared) as stage,
        pytest.raises(MlflowProjectionError),
    ):
        build_stem_pilot_projection(stage)


def test_rejects_incomplete_supporting_song_evidence(evidence):
    comparisons, prepared = evidence
    pair = "_vs_".join(PAIRS[0])
    with staged_summary_snapshot(comparisons, prepared) as stage:
        csv_path = stage / f"{pair}__paired_per_song.csv"
        lines = csv_path.read_text().splitlines(keepends=True)
        lines.pop(next(i for i, line in enumerate(lines) if ",aligned,100," in line))
        csv_path.write_text("".join(lines))
        json_path = stage / f"{pair}__summary.json"
        payload = strict_json_loads(json_path.read_bytes())
        payload["pairing"]["paired_song_row_count"] -= 1
        _write(json_path, payload)
        with pytest.raises(MlflowProjectionError, match="incomplete paired song grid"):
            build_stem_pilot_projection(stage)


def test_pipeline_metrics_bytes_distinguish_summary_lookup_identity(evidence):
    comparisons, prepared = evidence
    path = comparisons / "pipeline-metrics.json"
    timings = {
        label: {
            "snapshot_sha256": _digest(label),
            "final_run_wall_seconds": 10,
            "scoring_wall_seconds": None,
        }
        for label in COHORT_LABELS
    }

    def projected_identity():
        with staged_summary_snapshot(comparisons, prepared) as stage:
            projection = build_stem_pilot_projection(stage)
            body = strict_json_loads((stage / "stem-pilot-summary.json").read_bytes())
            return projection.tags["crux.comparison_id"], body["pipeline_metrics_sha256"]

    without_timing, digest = projected_identity()
    assert digest is None
    original_sha = _write(path, timings)
    original = projected_identity()
    assert original[1] == original_sha
    assert projected_identity() == original
    timings[COHORT_LABELS[0]]["final_run_wall_seconds"] += 1
    changed_sha = _write(path, timings)
    changed = projected_identity()
    assert changed[1] == changed_sha
    assert len({without_timing, original[0], changed[0]}) == 3
