from __future__ import annotations

import csv
import json
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.benchmark.backend_identity import (
    MUSCRIPTOR_BACKEND_ID,
    OAF_BACKEND_ID,
    OAF_TF215_BACKEND_ID,
    canonical_json_bytes,
    sha256_hex,
    strict_json_loads,
)
from src.benchmark.cohort_scoring import SCORING_VERSION
from src.benchmark.input_view import FULL_MIX_INPUT_VIEW_ID, SPLEETER_INPUT_VIEW_ID
from src.benchmark.muscriptor_comparison import (
    ComparisonIntegrityError,
    ComparisonRequest,
    compare_oaf_muscriptor,
)
from src.benchmark.muscriptor_corpus_run import (
    MUSCRIPTOR_CORPUS_RUN_SCHEMA,
    render_muscriptor_corpus_run,
)
from src.benchmark.oaf_corpus_run import OAF_CORPUS_RUN_SCHEMA, render_oaf_corpus_run
from src.benchmark.reports import REPORT_SCHEMA
from src.benchmark.stem_pilot_inputs import (
    RANKED_SIMFILE_IDS,
    REFERENCE_MANIFEST_SHA256,
    TIMING_MANIFEST_SHA256,
)
from src.benchmark.taxonomy import DTX_LANE_MAP_VERSION, TAXONOMY_VERSION

_REPORT_IDENTITY = (
    "cohort_id",
    "model_id",
    "model_lock_sha256",
    "prediction_map_version",
    "input_view_id",
    "scoring_version",
)
_SONG_FIELDS = (
    *_REPORT_IDENTITY,
    "simfile_id",
    "tolerance_ms",
    "mode",
    "tp",
    "fp",
    "fn",
    "precision",
    "recall",
    "f1",
    "prediction_to_reference_ratio",
    "median_abs_error_ms",
    "p95_abs_error_ms",
    "offset_ms",
    "warnings",
)
_CLASS_FIELDS = (
    *_REPORT_IDENTITY,
    "simfile_id",
    "tolerance_ms",
    "mode",
    "common_class",
    "tp",
    "fp",
    "fn",
    "reference_support",
    "prediction_support",
    "precision",
    "recall",
    "f1",
)
_ITEM_FIELDS = (
    "cohort_id",
    "simfile_id",
    "status",
    "failure_reason",
    "warnings",
    "reference_native_event_count",
    "reference_common_event_count",
    "reference_ignored_event_count",
    "reference_unmapped_event_count",
    "reference_duplicate_collapsed_count",
    "prediction_native_event_count",
    "prediction_mapped_event_count",
    "prediction_unmapped_event_count",
    "prediction_mapping_coverage",
    "prediction_native_class_counts",
)


@pytest.fixture
def manifest_loaders(monkeypatch: pytest.MonkeyPatch):
    import src.benchmark.muscriptor_comparison as comparison

    monkeypatch.setattr(
        comparison,
        "load_reference_set_manifest",
        lambda _path: SimpleNamespace(manifest_sha256="a" * 64, corpus_version="hpa324-v1"),
    )
    monkeypatch.setattr(
        comparison,
        "load_reference_timing_manifest",
        lambda _path: SimpleNamespace(manifest_sha256="b" * 64, corpus_version="hpa323-v1"),
    )


def _snapshot(
    schema: str,
    run_id: str,
    model_id: str,
    model_lock: str,
    prediction_map: str,
    *,
    input_view: str = FULL_MIX_INPUT_VIEW_ID,
    input_audio: str = "c" * 64,
    source_audio: str = "d" * 64,
    disposition: str = "inferred",
    item_ids: tuple[int, ...] = (1,),
    item_dispositions: dict[int, str] | None = None,
) -> bytes:
    dispositions = item_dispositions or {simfile_id: disposition for simfile_id in item_ids}
    items = [
        {
            "simfile_id": simfile_id,
            "execution_disposition": dispositions[simfile_id],
            "source_audio_sha256": source_audio,
            "input_audio_sha256": input_audio,
        }
        for simfile_id in item_ids
    ]
    snapshot = {
        "schema": schema,
        "run_id": run_id,
        "reference_manifest_sha256": "a" * 64,
        "reference_manifest_version": "hpa324-v1",
        "reference_timing_manifest_sha256": "b" * 64,
        "reference_timing_version": "hpa323-v1",
        "backend_descriptor": {
            "backend_id": (
                OAF_BACKEND_ID if schema == OAF_CORPUS_RUN_SCHEMA else MUSCRIPTOR_BACKEND_ID
            )
        },
        "backend_descriptor_sha256": "a" * 64,
        "model_id": model_id,
        "model_lock_sha256": model_lock,
        "prediction_map_version": prediction_map,
        "input_view_id": input_view,
        "items": items,
        "overall_status": "complete",
        "success_count": sum(dispositions[simfile_id] == "inferred" for simfile_id in item_ids),
        "failed_count": sum(dispositions[simfile_id] == "failed" for simfile_id in item_ids),
        "skipped_count": sum(dispositions[simfile_id] == "skipped" for simfile_id in item_ids),
        "quarantined_count": sum(
            dispositions[simfile_id] == "quarantined" for simfile_id in item_ids
        ),
    }
    if schema == OAF_CORPUS_RUN_SCHEMA:
        snapshot["inference_config"] = {"prediction_map_version": prediction_map}
        return render_oaf_corpus_run(snapshot)
    return render_muscriptor_corpus_run(snapshot)


def _write_run(
    root: Path,
    *,
    model: str,
    run_id: str,
    schema: str,
    lock: str,
    prediction_map: str,
    **kwargs: object,
) -> Path:
    run_path = root / "run.json"
    run_path.parent.mkdir(parents=True)
    run_path.write_bytes(
        _snapshot(
            schema,
            run_id,
            model,
            lock,
            prediction_map,
            **kwargs,
        )
    )
    return run_path


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _reports(
    root: Path,
    cohort: str,
    model: str,
    lock: str,
    prediction_map: str,
    *,
    precision: str,
    song_f1: str = "0.4",
    view: str = FULL_MIX_INPUT_VIEW_ID,
    backend_id: str | None = None,
    reference_sha: str = "a" * 64,
    descriptor_sha: str = "a" * 64,
    tolerances: tuple[int, ...] = (50,),
    item_ids: tuple[int, ...] = (1,),
    failed_item_ids: frozenset[int] = frozenset(),
):
    reports = root / "reports"
    identity = {
        "cohort_id": cohort,
        "model_id": model,
        "model_lock_sha256": lock,
        "prediction_map_version": prediction_map,
        "input_view_id": view,
        "scoring_version": "crux.single-cohort-scoring/v1",
    }
    _write_csv(
        reports / "items.csv",
        _ITEM_FIELDS,
        [
            {
                **{field: "" for field in _ITEM_FIELDS},
                "cohort_id": cohort,
                "simfile_id": str(simfile_id),
                "status": "failed" if simfile_id in failed_item_ids else "success",
                "failure_reason": ("prediction_missing" if simfile_id in failed_item_ids else ""),
                "reference_native_event_count": "1",
                "reference_common_event_count": "1",
                "reference_ignored_event_count": "0",
                "reference_unmapped_event_count": "0",
                "reference_duplicate_collapsed_count": "0",
                "prediction_native_event_count": ("" if simfile_id in failed_item_ids else "1"),
                "prediction_mapped_event_count": "" if simfile_id in failed_item_ids else "1",
                "prediction_unmapped_event_count": "" if simfile_id in failed_item_ids else "0",
                "prediction_mapping_coverage": "" if simfile_id in failed_item_ids else "1",
                "prediction_native_class_counts": "" if simfile_id in failed_item_ids else "kick=1",
            }
            for simfile_id in item_ids
        ],
    )
    _write_csv(
        reports / "per_song.csv",
        _SONG_FIELDS,
        (
            [
                {
                    **identity,
                    "simfile_id": str(simfile_id),
                    "tolerance_ms": str(tolerance),
                    "mode": mode,
                    "tp": "1",
                    "fp": "1",
                    "fn": "1",
                    "precision": precision,
                    "recall": "0.4",
                    "f1": song_f1,
                    "prediction_to_reference_ratio": "1",
                    "median_abs_error_ms": "",
                    "p95_abs_error_ms": "",
                    "offset_ms": "0",
                    "warnings": "",
                }
                for simfile_id in item_ids
                if simfile_id not in failed_item_ids
                for tolerance in tolerances
                for mode in ("raw", "aligned")
            ]
        ),
    )
    _write_csv(
        reports / "per_class.csv",
        _CLASS_FIELDS,
        (
            [
                {
                    **identity,
                    "simfile_id": str(simfile_id),
                    "tolerance_ms": str(tolerance),
                    "mode": mode,
                    "common_class": "kick",
                    "tp": "1",
                    "fp": "0",
                    "fn": "1",
                    "reference_support": "2",
                    "prediction_support": "1",
                    "precision": precision,
                    "recall": "0.5",
                    "f1": "0.5",
                }
                for simfile_id in item_ids
                if simfile_id not in failed_item_ids
                for tolerance in tolerances
                for mode in ("raw", "aligned")
            ]
        ),
    )
    success_count = len(set(item_ids) - set(failed_item_ids))
    if backend_id is None:
        backend_id = MUSCRIPTOR_BACKEND_ID if "muscriptor" in model else OAF_BACKEND_ID
    summary_identity = {
        "cohort_id": cohort,
        "reference_manifest_sha256": reference_sha,
        "reference_timing_version": "hpa323-v1",
        "taxonomy_version": TAXONOMY_VERSION,
        "lane_map_version": DTX_LANE_MAP_VERSION,
        "backend_id": backend_id,
        "model_id": model,
        "model_lock_sha256": lock,
        "backend_descriptor_sha256": descriptor_sha,
        "prediction_map_version": prediction_map,
        "input_view_id": view,
        "scoring_version": "crux.single-cohort-scoring/v1",
    }
    metric = {
        "tp": 1,
        "fp": 1,
        "fn": 1,
        "precision": Decimal("0.5"),
        "recall": Decimal("0.5"),
        "f1": Decimal("0.5"),
    }
    aggregate = {
        "tolerance_ms": 50,
        "mode": "raw",
        "event_micro": metric,
        "song_macro_f1": Decimal("0.5") if success_count else None,
        "class_macro_f1": Decimal("0.5") if success_count else None,
        "song_f1_distribution": {
            field: Decimal("0.5") if success_count else None
            for field in ("minimum", "p10", "p25", "median", "p75", "p90", "maximum")
        },
        "per_class": [
            {
                "common_class": "kick",
                **metric,
                "reference_support": 2,
                "prediction_support": 1,
            }
        ]
        if success_count
        else [],
        "successful_song_count": success_count,
    }
    summary = {
        "schema": REPORT_SCHEMA,
        "identity": summary_identity,
        "tolerances_ms": list(tolerances),
        "population": {
            "total_count": len(item_ids),
            "success_count": success_count,
            "failed_count": len(failed_item_ids),
            "skipped_count": 0,
            "quarantined_count": 0,
            "reason_counts": {"prediction_missing": len(failed_item_ids)}
            if failed_item_ids
            else {},
        },
        "aggregates": [
            {**aggregate, "mode": mode, "tolerance_ms": tolerance}
            for tolerance in tolerances
            for mode in ("raw", "aligned")
        ],
    }
    (reports / "summary.json").write_bytes(canonical_json_bytes(summary))


def _request(tmp_path: Path, oaf: Path, muscriptor: Path, subset: Path | None = None):
    return ComparisonRequest(
        left_run_path=oaf,
        right_run_path=muscriptor,
        reference_manifest_path=tmp_path / "hpa324.jsonl",
        timing_manifest_path=tmp_path / "hpa323.jsonl",
        output_dir=tmp_path / "comparison",
        subset_manifest_path=subset,
    )


def test_compare_reports_unreadable_run_as_integrity_error(tmp_path: Path, manifest_loaders):
    request = _request(tmp_path, tmp_path / "missing.json", tmp_path / "right.json")
    with pytest.raises(ComparisonIntegrityError, match="invalid run snapshot"):
        compare_oaf_muscriptor(request)
    assert not request.output_dir.exists()


def test_compare_joins_published_song_and_class_rows_without_rescoring(
    tmp_path: Path, manifest_loaders
) -> None:
    oaf_root = tmp_path / "oaf"
    muscriptor_root = tmp_path / "muscriptor"
    oaf = _write_run(
        oaf_root,
        model="oaf-model",
        run_id="oaf-run",
        schema=OAF_CORPUS_RUN_SCHEMA,
        lock="e" * 64,
        prediction_map="oaf-map",
    )
    muscriptor = _write_run(
        muscriptor_root,
        model="muscriptor-model",
        run_id="muscriptor-run",
        schema=MUSCRIPTOR_CORPUS_RUN_SCHEMA,
        lock="f" * 64,
        prediction_map="muscriptor-map",
    )
    _reports(oaf_root, "oaf-run", "oaf-model", "e" * 64, "oaf-map", precision="0.5")
    _reports(
        muscriptor_root,
        "muscriptor-run",
        "muscriptor-model",
        "f" * 64,
        "muscriptor-map",
        precision="0.8",
    )

    result = compare_oaf_muscriptor(_request(tmp_path, oaf, muscriptor))

    assert result.pairable_success_count == 1
    with (result.output_dir / "paired_per_song.csv").open(newline="", encoding="utf-8") as handle:
        song_rows = list(csv.DictReader(handle))
    assert song_rows[0] == {
        "simfile_id": "1",
        "tolerance_ms": "50",
        "mode": "raw",
        "oaf_precision": "0.5",
        "muscriptor_precision": "0.8",
        "delta_precision": "0.3",
        "oaf_recall": "0.4",
        "muscriptor_recall": "0.4",
        "delta_recall": "0",
        "oaf_f1": "0.4",
        "muscriptor_f1": "0.4",
        "delta_f1": "0",
    }
    with (result.output_dir / "paired_per_class.csv").open(newline="", encoding="utf-8") as handle:
        class_rows = list(csv.DictReader(handle))
    assert class_rows[0]["oaf_reference_support"] == "2"
    assert class_rows[0]["muscriptor_prediction_support"] == "1"
    assert class_rows[0]["delta_precision"] == "0.3"

    summary = json.loads((result.output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["schema"] == "crux.oaf-muscriptor-comparison/v1"
    assert summary["pairing"]["exclusions"]["oaf_only_prediction_class"] == 0
    assert summary["pairing"]["exclusions"]["muscriptor_only_prediction_class"] == 0
    assert "mode" not in summary["identity"]
    assert summary["identity"]["taxonomy_version"] == TAXONOMY_VERSION
    assert summary["identity"]["lane_map_version"] == DTX_LANE_MAP_VERSION
    assert summary["identity"]["scoring_version"] == SCORING_VERSION
    assert summary["pairing"]["pairable_success_intersection"] == 1
    assert summary["aggregates"]["song"][0]["mean_delta_precision"] == 0.3
    assert (
        (result.output_dir / "summary.md")
        .read_text(encoding="utf-8")
        .startswith("# OaF/MuScriptor Published Report Comparison\n")
    )
    assert "summary.md" in {path.name for path in result.output_dir.iterdir()}


def test_subset_filters_pairing_but_keeps_full_model_populations(
    tmp_path: Path,
    manifest_loaders,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    oaf_root = tmp_path / "oaf"
    muscriptor_root = tmp_path / "muscriptor"
    common_kwargs = {
        "item_ids": (1, 2),
        "item_dispositions": {1: "inferred", 2: "failed"},
    }
    oaf = _write_run(
        oaf_root,
        model="oaf-model",
        run_id="oaf-run",
        schema=OAF_CORPUS_RUN_SCHEMA,
        lock="e" * 64,
        prediction_map="oaf-map",
        **common_kwargs,
    )
    muscriptor = _write_run(
        muscriptor_root,
        model="muscriptor-model",
        run_id="muscriptor-run",
        schema=MUSCRIPTOR_CORPUS_RUN_SCHEMA,
        lock="f" * 64,
        prediction_map="muscriptor-map",
        **common_kwargs,
    )
    _reports(
        oaf_root,
        "oaf-run",
        "oaf-model",
        "e" * 64,
        "oaf-map",
        precision="0.5",
        item_ids=(1, 2),
        failed_item_ids=frozenset({2}),
    )
    _reports(
        muscriptor_root,
        "muscriptor-run",
        "muscriptor-model",
        "f" * 64,
        "muscriptor-map",
        precision="0.8",
        item_ids=(1, 2),
        failed_item_ids=frozenset({2}),
    )

    import src.benchmark.muscriptor_comparison as comparison

    monkeypatch.setattr(
        comparison,
        "load_reviewed_subset_manifest",
        lambda _path: SimpleNamespace(
            manifest_sha256="s" * 64,
            corpus_version="hpa327-v1",
            review_policy_version="crux.review-policy/v1",
            review_ledger_sha256="t" * 64,
            source_reference_manifest_sha256="a" * 64,
            source_reference_manifest_version="hpa324-v1",
            source_timing_manifest_sha256="b" * 64,
            source_timing_manifest_version="hpa323-v1",
            rows=(SimpleNamespace(view=SimpleNamespace(simfile_id=1)),),
        ),
    )
    result = compare_oaf_muscriptor(
        _request(tmp_path, oaf, muscriptor, subset=tmp_path / "subset.json")
    )

    summary = json.loads((result.output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["models"]["oaf"]["population"] == {
        "total_count": 2,
        "eligible_count": 2,
        "success_count": 1,
        "failed_count": 1,
        "skipped_count": 0,
        "quarantined_count": 0,
    }
    assert summary["models"]["muscriptor"]["population"] == summary["models"]["oaf"]["population"]
    assert summary["subset_manifest"]["path"] == str(tmp_path / "subset.json")
    assert summary["subset_manifest"]["manifest_sha256"] == "s" * 64
    assert result.pairable_success_count == 1


def test_compare_rejects_duplicate_score_keys_and_bad_numbers(
    tmp_path: Path, manifest_loaders
) -> None:
    oaf_root = tmp_path / "oaf"
    muscriptor_root = tmp_path / "muscriptor"
    oaf = _write_run(
        oaf_root,
        model="oaf-model",
        run_id="oaf-run",
        schema=OAF_CORPUS_RUN_SCHEMA,
        lock="e" * 64,
        prediction_map="oaf-map",
    )
    muscriptor = _write_run(
        muscriptor_root,
        model="muscriptor-model",
        run_id="muscriptor-run",
        schema=MUSCRIPTOR_CORPUS_RUN_SCHEMA,
        lock="f" * 64,
        prediction_map="muscriptor-map",
    )
    _reports(oaf_root, "oaf-run", "oaf-model", "e" * 64, "oaf-map", precision="0.5")
    _reports(
        muscriptor_root,
        "muscriptor-run",
        "muscriptor-model",
        "f" * 64,
        "muscriptor-map",
        precision="0.8",
    )
    with (oaf_root / "reports" / "per_song.csv").open("a", encoding="utf-8") as handle:
        handle.write(
            (oaf_root / "reports" / "per_song.csv").read_text(encoding="utf-8").splitlines()[1]
            + "\n"
        )

    with pytest.raises(ComparisonIntegrityError, match="duplicate"):
        compare_oaf_muscriptor(_request(tmp_path, oaf, muscriptor))

    lines = (oaf_root / "reports" / "per_song.csv").read_text(encoding="utf-8").splitlines()
    (oaf_root / "reports" / "per_song.csv").write_text(
        "\n".join([lines[0], lines[1].replace(",0.5,", ",not-a-number,")]) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ComparisonIntegrityError, match="numeric"):
        compare_oaf_muscriptor(_request(tmp_path, oaf, muscriptor))


def test_compare_rejects_report_identity_mismatch_in_published_rows(
    tmp_path: Path, manifest_loaders
) -> None:
    oaf_root = tmp_path / "oaf"
    muscriptor_root = tmp_path / "muscriptor"
    oaf = _write_run(
        oaf_root,
        model="oaf-model",
        run_id="oaf-run",
        schema=OAF_CORPUS_RUN_SCHEMA,
        lock="e" * 64,
        prediction_map="oaf-map",
    )
    muscriptor = _write_run(
        muscriptor_root,
        model="muscriptor-model",
        run_id="muscriptor-run",
        schema=MUSCRIPTOR_CORPUS_RUN_SCHEMA,
        lock="f" * 64,
        prediction_map="muscriptor-map",
    )
    _reports(oaf_root, "oaf-run", "oaf-model", "e" * 64, "oaf-map", precision="0.5")
    _reports(
        muscriptor_root,
        "muscriptor-run",
        "muscriptor-model",
        "f" * 64,
        "muscriptor-map",
        precision="0.8",
    )
    # The altered cohort identity reaches per_song.csv, so the joined report
    # identity no longer matches the run snapshot.
    song_path = oaf_root / "reports" / "per_song.csv"
    song_path.write_text(
        song_path.read_text(encoding="utf-8").replace("oaf-run,", "other-run,"),
        encoding="utf-8",
    )

    with pytest.raises(ComparisonIntegrityError, match="identity mismatch"):
        compare_oaf_muscriptor(_request(tmp_path, oaf, muscriptor))


@pytest.mark.parametrize(
    ("oaf_schema", "muscriptor_schema", "message"),
    [
        (MUSCRIPTOR_CORPUS_RUN_SCHEMA, OAF_CORPUS_RUN_SCHEMA, "--left-run.*OaF"),
        (OAF_CORPUS_RUN_SCHEMA, OAF_CORPUS_RUN_SCHEMA, "--right-run.*MuScriptor"),
        (MUSCRIPTOR_CORPUS_RUN_SCHEMA, MUSCRIPTOR_CORPUS_RUN_SCHEMA, "--left-run.*OaF"),
    ],
)
def test_compare_rejects_swapped_or_same_family_runs(
    tmp_path: Path,
    manifest_loaders,
    oaf_schema: str,
    muscriptor_schema: str,
    message: str,
) -> None:
    oaf_root = tmp_path / "oaf"
    muscriptor_root = tmp_path / "muscriptor"
    oaf = _write_run(
        oaf_root,
        model="oaf-model",
        run_id="oaf-run",
        schema=oaf_schema,
        lock="e" * 64,
        prediction_map="oaf-map",
    )
    muscriptor = _write_run(
        muscriptor_root,
        model="muscriptor-model",
        run_id="muscriptor-run",
        schema=muscriptor_schema,
        lock="f" * 64,
        prediction_map="muscriptor-map",
    )
    _reports(oaf_root, "oaf-run", "oaf-model", "e" * 64, "oaf-map", precision="0.5")
    _reports(
        muscriptor_root,
        "muscriptor-run",
        "muscriptor-model",
        "f" * 64,
        "muscriptor-map",
        precision="0.8",
    )

    with pytest.raises(ComparisonIntegrityError, match=message):
        compare_oaf_muscriptor(_request(tmp_path, oaf, muscriptor))


def test_compare_rejects_canonical_input_mismatch_before_joining(
    tmp_path: Path, manifest_loaders
) -> None:
    oaf_root = tmp_path / "oaf"
    muscriptor_root = tmp_path / "muscriptor"
    oaf = _write_run(
        oaf_root,
        model="oaf-model",
        run_id="oaf-run",
        schema=OAF_CORPUS_RUN_SCHEMA,
        lock="e" * 64,
        prediction_map="oaf-map",
        input_audio="1" * 64,
    )
    muscriptor = _write_run(
        muscriptor_root,
        model="muscriptor-model",
        run_id="muscriptor-run",
        schema=MUSCRIPTOR_CORPUS_RUN_SCHEMA,
        lock="f" * 64,
        prediction_map="muscriptor-map",
        input_audio="2" * 64,
    )
    _reports(oaf_root, "oaf-run", "oaf-model", "e" * 64, "oaf-map", precision="0.5")
    _reports(
        muscriptor_root,
        "muscriptor-run",
        "muscriptor-model",
        "f" * 64,
        "muscriptor-map",
        precision="0.8",
    )

    with pytest.raises(ComparisonIntegrityError, match="canonical-input"):
        compare_oaf_muscriptor(_request(tmp_path, oaf, muscriptor))


def test_compare_rejects_one_sided_missing_per_song_row(tmp_path: Path, manifest_loaders) -> None:
    """A missing per_song row on one side is corrupted evidence, not an exclusion."""
    oaf_root = tmp_path / "oaf"
    muscriptor_root = tmp_path / "muscriptor"
    oaf = _write_run(
        oaf_root,
        model="oaf-model",
        run_id="oaf-run",
        schema=OAF_CORPUS_RUN_SCHEMA,
        lock="e" * 64,
        prediction_map="oaf-map",
    )
    muscriptor = _write_run(
        muscriptor_root,
        model="muscriptor-model",
        run_id="muscriptor-run",
        schema=MUSCRIPTOR_CORPUS_RUN_SCHEMA,
        lock="f" * 64,
        prediction_map="muscriptor-map",
    )
    _reports(oaf_root, "oaf-run", "oaf-model", "e" * 64, "oaf-map", precision="0.5")
    _reports(
        muscriptor_root,
        "muscriptor-run",
        "muscriptor-model",
        "f" * 64,
        "muscriptor-map",
        precision="0.8",
    )
    # Remove the only per_song row from MuScriptor, simulating a one-sided
    # missing score row for an otherwise pairable successful song.
    song_path = muscriptor_root / "reports" / "per_song.csv"
    lines = song_path.read_text(encoding="utf-8").splitlines()
    song_path.write_text(lines[0] + "\n", encoding="utf-8")

    with pytest.raises(ComparisonIntegrityError, match="per_song.*score grid"):
        compare_oaf_muscriptor(_request(tmp_path, oaf, muscriptor))


def test_compare_persists_subset_identity_in_summary(
    tmp_path: Path,
    manifest_loaders,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """summary.json records the immutable subset identity, not only the path."""
    oaf_root = tmp_path / "oaf"
    muscriptor_root = tmp_path / "muscriptor"
    common_kwargs = {
        "item_ids": (1, 2),
        "item_dispositions": {1: "inferred", 2: "failed"},
    }
    oaf = _write_run(
        oaf_root,
        model="oaf-model",
        run_id="oaf-run",
        schema=OAF_CORPUS_RUN_SCHEMA,
        lock="e" * 64,
        prediction_map="oaf-map",
        **common_kwargs,
    )
    muscriptor = _write_run(
        muscriptor_root,
        model="muscriptor-model",
        run_id="muscriptor-run",
        schema=MUSCRIPTOR_CORPUS_RUN_SCHEMA,
        lock="f" * 64,
        prediction_map="muscriptor-map",
        **common_kwargs,
    )
    _reports(
        oaf_root,
        "oaf-run",
        "oaf-model",
        "e" * 64,
        "oaf-map",
        precision="0.5",
        item_ids=(1, 2),
        failed_item_ids=frozenset({2}),
    )
    _reports(
        muscriptor_root,
        "muscriptor-run",
        "muscriptor-model",
        "f" * 64,
        "muscriptor-map",
        precision="0.8",
        item_ids=(1, 2),
        failed_item_ids=frozenset({2}),
    )

    import src.benchmark.muscriptor_comparison as comparison

    subset_sha = "a" * 64
    subset_corpus_version = "hpa327-v1"
    subset_policy_version = "crux.review-policy/v1"
    subset_ledger_sha = "b" * 64
    monkeypatch.setattr(
        comparison,
        "load_reviewed_subset_manifest",
        lambda _path: SimpleNamespace(
            manifest_sha256=subset_sha,
            corpus_version=subset_corpus_version,
            review_policy_version=subset_policy_version,
            review_ledger_sha256=subset_ledger_sha,
            source_reference_manifest_sha256="a" * 64,
            source_reference_manifest_version="hpa324-v1",
            source_timing_manifest_sha256="b" * 64,
            source_timing_manifest_version="hpa323-v1",
            rows=(SimpleNamespace(view=SimpleNamespace(simfile_id=1)),),
        ),
    )
    result = compare_oaf_muscriptor(
        _request(tmp_path, oaf, muscriptor, subset=tmp_path / "subset.json")
    )

    summary = json.loads((result.output_dir / "summary.json").read_text(encoding="utf-8"))
    subset_manifest = summary["subset_manifest"]
    assert subset_manifest["path"] == str(tmp_path / "subset.json")
    assert subset_manifest["manifest_sha256"] == subset_sha
    assert subset_manifest["corpus_version"] == subset_corpus_version
    assert subset_manifest["review_policy_version"] == subset_policy_version
    assert subset_manifest["review_ledger_sha256"] == subset_ledger_sha


def _pilot_oaf_run(root, view, failures, *, right):
    cohort = root.name
    ids = RANKED_SIMFILE_IDS
    config = {
        "schema": "crux.oaf-tf215-inference-config/v1",
        "runtime_sha256": "1" * 64,
        "model_lock_sha256": "e" * 64,
        "backend_descriptor_sha256": "a" * 64,
        "checkpoint_archive_sha256": "b" * 64,
        "adapter_revision": "oaf-adapter",
        "prediction_map_version": "oaf-map",
        "canonicalization_revision": "oaf-pcm",
        "input_view_id": view,
    }
    if right:
        config["separator_lock_sha256"] = "2" * 64
    statuses = {i: "failed" if i in failures else "inferred" for i in ids}
    snapshot = strict_json_loads(
        _snapshot(
            OAF_CORPUS_RUN_SCHEMA,
            cohort,
            "oaf-model",
            "e" * 64,
            "oaf-map",
            input_view=view,
            item_ids=ids,
            item_dispositions=statuses,
            input_audio=("f" if right else "e") * 64,
        )
    )
    snapshot.update(
        backend_descriptor={"backend_id": OAF_TF215_BACKEND_ID},
        include_simfile_ids=list(ids),
        reference_manifest_sha256=REFERENCE_MANIFEST_SHA256,
        reference_timing_manifest_sha256=TIMING_MANIFEST_SHA256,
        inference_config=config,
        inference_config_sha256=sha256_hex(canonical_json_bytes(config)),
        prepared_input_manifest_sha256=("c" if right else "d") * 64,
        overall_status="partial",
    )
    for item in snapshot["items"]:
        item["source_duration_sec"] = 100
        if right and item["simfile_id"] == ids[4]:
            item["source_audio_sha256"] = "0" * 64
    root.mkdir()
    run_path = root / "run.json"
    run_path.write_bytes(render_oaf_corpus_run(snapshot))
    _reports(
        root,
        cohort,
        "oaf-model",
        "e" * 64,
        "oaf-map",
        precision="0.5",
        view=view,
        backend_id=OAF_TF215_BACKEND_ID,
        reference_sha=REFERENCE_MANIFEST_SHA256,
        tolerances=(30, 50, 100),
        item_ids=ids,
        failed_item_ids=failures,
    )
    # One heavily represented song changes the pooled score much more than the song mean.
    path = root / "reports" / "per_song.csv"
    with path.open(newline="", encoding="utf-8") as f:
        songs = list(csv.DictReader(f))
    for row in songs:
        if int(row["simfile_id"]) == ids[5] and right:
            row.update(tp="99", fp="0", fn="1", f1="0.994975")
        elif int(row["simfile_id"]) == ids[6] and right:
            row.update(tp="0", fp="0", fn="0", f1="")
        else:
            row["f1"] = "0.5"
    _write_csv(path, _SONG_FIELDS, songs)
    return run_path


@pytest.fixture
def pilot_request(tmp_path, monkeypatch):
    import src.benchmark.muscriptor_comparison as comparison

    ids = RANKED_SIMFILE_IDS
    left = _pilot_oaf_run(
        tmp_path / "control", FULL_MIX_INPUT_VIEW_ID, {ids[0], ids[2], ids[3]}, right=False
    )
    right = _pilot_oaf_run(
        tmp_path / "drums", SPLEETER_INPUT_VIEW_ID, {ids[1], ids[2], ids[3]}, right=True
    )
    monkeypatch.setattr(comparison, "load_ranked_pilot_scope", lambda path: ids)
    monkeypatch.setattr(
        comparison,
        "load_reference_set_manifest",
        lambda path: SimpleNamespace(
            manifest_sha256=REFERENCE_MANIFEST_SHA256, corpus_version="hpa324-v1"
        ),
    )
    monkeypatch.setattr(
        comparison,
        "load_reference_timing_manifest",
        lambda path: SimpleNamespace(
            manifest_sha256=TIMING_MANIFEST_SHA256, corpus_version="hpa323-v1"
        ),
    )
    return replace(
        _request(tmp_path, left, right),
        mode="same-model",
        left_label="control",
        right_label="drums",
        scope_path=tmp_path / "scope.json",
    )


def test_terminal_pilot_pools_exact_populations_and_regenerates(pilot_request):
    ids = RANKED_SIMFILE_IDS
    out = compare_oaf_muscriptor(pilot_request).output_dir
    summary = json.loads((out / "summary.json").read_bytes())
    primary = summary["primary"]
    assert primary["pairable_song_count"] == 25
    assert primary["duration_seconds"] == 2500
    assert primary["drums"]["tp"] == 122
    assert summary["decision"]["defined_primary"]["pairable_song_count"] == 24
    assert summary["decision"]["defined_primary"]["duration_seconds"] == 2400
    assert summary["decision"]["undefined_ids"] == [str(ids[6])]
    assert summary["decision"]["wins"] == 1
    assert summary["decision"]["ties"] == 23
    assert summary["decision"]["losses"] == 0
    assert summary["decision"]["outcome"] == "does_not_pass"
    assert primary["delta"]["f1"] != next(
        r["mean_delta_f1"]
        for r in summary["aggregates"]["song"]
        if (r["mode"], r["tolerance_ms"]) == ("raw", 50)
    )
    exclusions = summary["pairing"]["exclusion_ids"]
    assert sum(map(len, exclusions.values())) + primary["pairable_song_count"] == len(ids)
    assert exclusions["both_failed"] == sorted(map(str, ids[2:4]), key=int)
    assert exclusions["control_only_success"] == [str(ids[1])]
    assert exclusions["drums_only_success"] == [str(ids[0])]
    assert exclusions["source_audio_mismatch"] == [str(ids[4])]
    assert [r["tolerance_ms"] for r in summary["supporting_raw"]] == [30, 100]
    assert [r["tolerance_ms"] for r in summary["aligned_diagnostics"]] == [30, 50, 100]
    assert summary["models"]["control"]["snapshot_sha256"] == sha256_hex(
        pilot_request.left_run_path.read_bytes()
    )
    second = compare_oaf_muscriptor(
        replace(pilot_request, output_dir=out.with_name("again"))
    ).output_dir
    for path in out.iterdir():
        assert path.read_bytes() == (second / path.name).read_bytes()
        assert str(out.parent).encode() not in path.read_bytes()


@pytest.mark.parametrize(
    "mutate,expected",
    [
        ("duration", "source_duration_sec"),
        ("unequal_duration", "source_duration_sec"),
        ("missing_duration", "source_duration_sec"),
        ("failed", "terminal partial"),
        ("pending", "disposition"),
        ("runtime", "runtime_sha256"),
        ("config", "inference_config"),
        ("empty", "no pairable"),
    ],
)
def test_pilot_rejects_invalid_evidence(pilot_request, mutate, expected):
    path = pilot_request.right_run_path
    snapshot = strict_json_loads(path.read_bytes())
    paired_item = next(r for r in snapshot["items"] if r["simfile_id"] == RANKED_SIMFILE_IDS[5])
    if mutate == "duration":
        paired_item["source_duration_sec"] = 0
    elif mutate == "unequal_duration":
        paired_item["source_duration_sec"] += 1
    elif mutate == "missing_duration":
        paired_item.pop("source_duration_sec")
    elif mutate == "failed":
        snapshot["overall_status"] = "failed"
    elif mutate == "pending":
        snapshot["items"][0].pop("execution_disposition")
    elif mutate in {"runtime", "config"}:
        key = "runtime_sha256" if mutate == "runtime" else "checkpoint_archive_sha256"
        snapshot["inference_config"][key] = "7" * 64
        snapshot["inference_config_sha256"] = sha256_hex(
            canonical_json_bytes(snapshot["inference_config"])
        )
    else:
        for item in snapshot["items"]:
            item["source_audio_sha256"] = "7" * 64
    path.write_bytes(render_oaf_corpus_run(snapshot))
    with pytest.raises(ComparisonIntegrityError, match=expected):
        compare_oaf_muscriptor(pilot_request)
    assert not pilot_request.output_dir.exists()


@pytest.mark.parametrize("wrong_ids", [(1, 2, 3), tuple(range(1, 31))])
def test_pilot_requires_exact_original_members(pilot_request, monkeypatch, wrong_ids):
    import src.benchmark.muscriptor_comparison as comparison

    monkeypatch.setattr(comparison, "load_ranked_pilot_scope", lambda path: wrong_ids)
    with pytest.raises(ComparisonIntegrityError, match="exact ranked scope"):
        compare_oaf_muscriptor(pilot_request)


def test_pilot_verifies_original_scope_bytes(pilot_request, monkeypatch):
    from src.benchmark import muscriptor_comparison, stem_pilot_inputs

    pilot_request.scope_path.write_text(json.dumps({"ranked_simfile_ids": RANKED_SIMFILE_IDS}))
    monkeypatch.setattr(
        muscriptor_comparison, "load_ranked_pilot_scope", stem_pilot_inputs.load_ranked_pilot_scope
    )
    with pytest.raises(ComparisonIntegrityError, match="scope digest mismatch"):
        compare_oaf_muscriptor(pilot_request)
    with pytest.raises(ValueError, match="mutually exclusive"):
        replace(pilot_request, subset_manifest_path=Path("reviewed.json"))


@pytest.mark.parametrize(
    "count,wins,total_events,expected",
    [
        (23, 23, 100_000, "inconclusive"),
        (24, 15, 100_000, "pass"),
        (25, 15, 100_000, "pass"),
        # The two displayed F1s still differ by 0.020000, but 2000/100001 < 0.02.
        (25, 15, 100_001, "does_not_pass"),
        (25, 14, 100_000, "does_not_pass"),
    ],
)
def test_expansion_screen_thresholds(count, wins, total_events, expected):
    from src.benchmark.muscriptor_comparison import expansion_screen_outcome

    left = {"tp": 50_000, "fp": total_events - 50_000, "fn": total_events - 50_000}
    right = {"tp": 52_000, "fp": total_events - 52_000, "fn": total_events - 52_000}
    assert expansion_screen_outcome(count, wins, left, right) == expected


@pytest.mark.parametrize(
    "counts", [None, {}, {"tp": 0, "fp": 0, "fn": 0}, {"tp": 1, "fp": -1, "fn": 0}]
)
def test_expansion_screen_requires_valid_counts_for_covered_pairs(counts):
    from src.benchmark.muscriptor_comparison import expansion_screen_outcome

    with pytest.raises(ValueError):
        expansion_screen_outcome(24, 24, {"tp": 1, "fp": 0, "fn": 0}, counts)


def test_same_input_tf215_and_muscriptor_require_identical_bytes(pilot_request):
    from src.benchmark.backends.muscriptor import descriptor_for_lock
    from src.benchmark.muscriptor_corpus_run import build_inference_config
    from src.benchmark.muscriptor_model import load_muscriptor_model_lock

    source = strict_json_loads(pilot_request.left_run_path.read_bytes())
    lock_path = Path(__file__).resolve().parents[2] / "runtime/muscriptor/model.json"
    lock = load_muscriptor_model_lock(lock_path)
    descriptor = descriptor_for_lock(lock)
    lock_sha = sha256_hex(lock_path.read_bytes())
    config = build_inference_config(lock, descriptor, lock_sha)
    cohort = "muscriptor-full"
    environment = {
        "device": "cuda",
        "device_name": "fixture GPU",
        "python_version": "3.12.1",
        "torch_version": "2.5.1",
        "cuda_version": "12.4",
        "cudnn_version": 90100,
        "nvidia_driver_version": None,
        "compute_capability": [8, 0],
    }
    source.update(
        schema=MUSCRIPTOR_CORPUS_RUN_SCHEMA,
        run_id=cohort,
        device="cuda",
        dtype="float32",
        runtime_environment=environment,
        environment_sha256=sha256_hex(canonical_json_bytes(environment)),
        model_id=lock.model_id,
        model_lock_sha256=lock_sha,
        backend_descriptor_sha256=descriptor.sha256,
        backend_descriptor=dict(descriptor.payload),
        prediction_map_version=config["prediction_map_version"],
        inference_config=config,
        inference_config_sha256=sha256_hex(canonical_json_bytes(config)),
    )
    root = pilot_request.right_run_path.parent.parent / cohort
    root.mkdir()
    path = root / "run.json"
    path.write_bytes(render_muscriptor_corpus_run(source))
    _reports(
        root,
        cohort,
        lock.model_id,
        lock_sha,
        config["prediction_map_version"],
        precision="0.5",
        song_f1="0.5",
        backend_id=MUSCRIPTOR_BACKEND_ID,
        reference_sha=REFERENCE_MANIFEST_SHA256,
        descriptor_sha=descriptor.sha256,
        tolerances=(30, 50, 100),
        item_ids=RANKED_SIMFILE_IDS,
        failed_item_ids={
            r["simfile_id"] for r in source["items"] if r["execution_disposition"] == "failed"
        },
    )
    request = replace(
        pilot_request, mode="same-input", right_run_path=path, right_label="muscriptor"
    )
    summary_path = compare_oaf_muscriptor(request).output_dir / "summary.json"
    summary = json.loads(summary_path.read_bytes())
    assert summary["decision"]["outcome"] is None
    assert summary["models"]["muscriptor"]["environment_sha256"] == source["environment_sha256"]
    assert summary["models"]["control"]["backend_id"] == OAF_TF215_BACKEND_ID
    assert summary["primary"]["pairable_song_count"] == 27
    unmeasured = {
        key: value
        for key, value in source.items()
        if key not in {"runtime_environment", "environment_sha256"}
    }
    path.write_bytes(render_muscriptor_corpus_run(unmeasured))
    with pytest.raises(ComparisonIntegrityError, match="environment_sha256"):
        compare_oaf_muscriptor(request)

    incomplete = {k: v for k, v in config.items() if k != "beam_size"}
    path.write_bytes(
        render_muscriptor_corpus_run(
            {
                **source,
                "inference_config": incomplete,
                "inference_config_sha256": sha256_hex(canonical_json_bytes(incomplete)),
            }
        )
    )
    with pytest.raises(
        ComparisonIntegrityError, match="inference config must contain the exact key set"
    ):
        compare_oaf_muscriptor(request)
    source["items"][0]["input_audio_sha256"] = "9" * 64
    path.write_bytes(render_muscriptor_corpus_run(source))
    with pytest.raises(ComparisonIntegrityError, match="input_audio_sha256 mismatch"):
        compare_oaf_muscriptor(request)


def test_pilot_rejects_raw_f1_inconsistent_with_event_counts(pilot_request):
    path = pilot_request.right_run_path.parent / "reports" / "per_song.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    row = next(
        row
        for row in rows
        if row["simfile_id"] == str(RANKED_SIMFILE_IDS[7])
        and row["mode"] == "raw"
        and row["tolerance_ms"] == "50"
    )
    row["f1"] = "0.6"
    _write_csv(path, _SONG_FIELDS, rows)
    with pytest.raises(ComparisonIntegrityError, match="song F1 disagrees with event counts"):
        compare_oaf_muscriptor(pilot_request)


def test_pilot_rejects_missing_aggregate_mode(pilot_request):
    path = pilot_request.right_run_path.parent / "reports" / "summary.json"
    summary = strict_json_loads(path.read_bytes())
    summary["aggregates"] = [
        row
        for row in summary["aggregates"]
        if (row["mode"], row["tolerance_ms"]) != ("aligned", 30)
    ]
    path.write_bytes(canonical_json_bytes(summary))
    with pytest.raises(ComparisonIntegrityError, match="summary aggregate mode grid is incomplete"):
        compare_oaf_muscriptor(pilot_request)


def test_same_model_requires_both_labels(pilot_request):
    with pytest.raises(ValueError, match="require --left-label and --right-label"):
        replace(pilot_request, right_label=None)


def test_scoped_same_model_muscriptor_requires_measured_environment(pilot_request):
    from src.benchmark.muscriptor_comparison import (
        _load_evidence,
        _pilot_ids,
        _validate_pair_run_identity,
    )

    left = _load_evidence(pilot_request.left_run_path)
    right = _load_evidence(pilot_request.right_run_path)
    left = replace(left, identity=replace(left.identity, backend_id=MUSCRIPTOR_BACKEND_ID))
    right = replace(right, identity=replace(right.identity, backend_id=MUSCRIPTOR_BACKEND_ID))
    with pytest.raises(ComparisonIntegrityError, match="environment_sha256"):
        _pilot_ids(pilot_request.scope_path, left, right, "same-model")
    with pytest.raises(ComparisonIntegrityError, match="environment_sha256"):
        _validate_pair_run_identity(
            replace(left.identity, environment_sha256="1" * 64),
            replace(right.identity, environment_sha256="2" * 64),
            "same-model",
        )
