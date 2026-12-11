"""Join published HPA-325 OaF and MuScriptor reports."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Literal

from src.benchmark.artifact_io import read_regular_file_no_follow
from src.benchmark.backend_identity import (
    MUSCRIPTOR_BACKEND_ID,
    OAF_BACKEND_ID,
    OAF_TF215_BACKEND_ID,
    StrictJsonError,
    canonical_json_bytes,
    require_sha256,
    sha256_hex,
    strict_json_loads,
)
from src.benchmark.cohort_scoring import SCORING_VERSION, CohortIdentity
from src.benchmark.input_view import BENCHMARK_INPUT_VIEW_IDS, FULL_MIX_INPUT_VIEW_ID
from src.benchmark.muscriptor_corpus_run import (
    inference_config_sha256 as muscriptor_inference_config_sha256,
)
from src.benchmark.oaf_corpus_run import inference_config_sha256 as oaf_inference_config_sha256
from src.benchmark.published_comparison import (
    COMPARISON_SCHEMA,
    COMPARISON_TITLE,
    ComparisonIntegrityError,
    _aggregate_rows,
    _csv_decimal,
    _markdown_metric,
    _metric_delta,
    _paired_class_rows,
    _paired_song_rows,
    _population,
    _runtime,
    _summary,
    pairable_success_ids,
    write_comparison_artifacts,
)
from src.benchmark.reference_set_manifest import load_reference_set_manifest
from src.benchmark.reference_timing_manifest import load_reference_timing_manifest
from src.benchmark.reports import (
    _ITEM_FIELDNAMES,
    _PER_CLASS_FIELDNAMES,
    _PER_SONG_FIELDNAMES,
    PublishedCohortReports,
    ReportIntegrityError,
    _bounded_csv_metric,
    _csv_int,
    _json_text,
    _parse_csv_decimal,
    _parse_item_rows,
    _read_report_csv,
    read_cohort_reports,
)
from src.benchmark.reports import (
    _parse_class_rows as _parse_published_class_rows,
)
from src.benchmark.reports import (
    _parse_song_rows as _parse_published_song_rows,
)
from src.benchmark.separation_comparison import aggregate_paired_event_micro
from src.benchmark.stem_pilot_inputs import (
    REFERENCE_MANIFEST_SHA256,
    SCOPE_SHA256,
    TIMING_MANIFEST_SHA256,
    load_ranked_pilot_scope,
)
from src.benchmark.taxonomy import DTX_LANE_MAP_VERSION, TAXONOMY_VERSION

PILOT_COMPARISON_SCHEMA = "crux.oaf-muscriptor-comparison/v2"
PILOT_TOLERANCES_MS = (30, 50, 100)


def load_reviewed_subset_manifest(path: Path):
    """Load HPA-327 only when an optional subset filter is requested."""
    from src.benchmark.reviewed_subset import (  # pylint: disable=import-outside-toplevel
        load_reviewed_subset_manifest as load_manifest,
    )

    return load_manifest(path)


_REPORT_IDENTITY_FIELDS = (
    "cohort_id",
    "model_id",
    "model_lock_sha256",
    "prediction_map_version",
    "input_view_id",
    "scoring_version",
)
# Compatibility aliases for the existing tests; report.py owns the schemas.
_ITEM_FIELDS = _ITEM_FIELDNAMES
_SONG_FIELDS = _PER_SONG_FIELDNAMES
_CLASS_FIELDS = _PER_CLASS_FIELDNAMES
_STATUS_BY_DISPOSITION = {
    "inferred": "success",
    "resumed": "success",
    "failed": "failed",
    "skipped": "skipped",
    "quarantined": "quarantined",
}


@dataclass(frozen=True)
class ComparisonRequest:
    """Inputs for one published-report comparison."""

    left_run_path: Path
    right_run_path: Path
    reference_manifest_path: Path
    timing_manifest_path: Path
    output_dir: Path
    subset_manifest_path: Path | None = None
    mode: Literal["same-input", "same-model"] = "same-input"
    left_label: str | None = None
    right_label: str | None = None
    scope_path: Path | None = None

    def __post_init__(self) -> None:
        for field in (
            "left_run_path",
            "right_run_path",
            "reference_manifest_path",
            "timing_manifest_path",
            "output_dir",
        ):
            if not isinstance(getattr(self, field), Path):
                raise TypeError(f"{field} must be a Path")
        if self.subset_manifest_path is not None and not isinstance(
            self.subset_manifest_path, Path
        ):
            raise TypeError("subset_manifest_path must be a Path or None")

        if self.scope_path is not None and not isinstance(self.scope_path, Path):
            raise TypeError("scope_path must be a Path or None")
        if self.scope_path is not None and self.subset_manifest_path is not None:
            raise ValueError("scope and subset-manifest are mutually exclusive")
        if self.mode not in {"same-input", "same-model"}:
            raise ValueError("invalid comparison mode")
        if self.mode == "same-model" and (self.left_label is None or self.right_label is None):
            raise ValueError("same-model comparisons require --left-label and --right-label")
        if self.left_label is None:
            object.__setattr__(self, "left_label", "oaf")
        if self.right_label is None:
            object.__setattr__(self, "right_label", "muscriptor")
        labels = (self.left_label, self.right_label)
        if any(not isinstance(v, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", v) for v in labels):
            raise ValueError("comparison labels must use letters, digits, underscores or hyphens")
        if self.left_label == self.right_label or set(labels) & {
            "mode",
            "delta",
            "duration_seconds",
            "tolerance_ms",
            "pairable_song_count",
        }:
            raise ValueError("comparison labels collide with each other or a metric field")


@dataclass(frozen=True)
class ComparisonOutcome:
    """Published comparison paths and small CLI-friendly counts."""

    exit_code: Literal[0] = 0
    output_dir: Path = Path()
    pairable_success_count: int = 0
    paired_song_count: int = 0
    paired_class_count: int = 0

    def __post_init__(self) -> None:
        if self.exit_code != 0:
            raise ValueError("successful comparison exit_code must be 0")
        if not isinstance(self.output_dir, Path):
            raise TypeError("output_dir must be a Path")
        for field in (
            "pairable_success_count",
            "paired_song_count",
            "paired_class_count",
        ):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field} must be a nonnegative integer")


@dataclass(frozen=True)
class _RunIdentity:
    cohort_id: str
    model_id: str
    backend_id: str
    model_lock_sha256: str
    prediction_map_version: str
    input_view_id: str
    reference_manifest_sha256: str
    reference_manifest_version: str
    reference_timing_manifest_sha256: str
    reference_timing_version: str
    scoring_version: str
    inference_config: Mapping[str, object] | None = None
    runtime_sha256: str | None = None
    environment_sha256: str | None = None

    def report_values(self) -> dict[str, str]:
        return {
            "cohort_id": self.cohort_id,
            "model_id": self.model_id,
            "model_lock_sha256": self.model_lock_sha256,
            "prediction_map_version": self.prediction_map_version,
            "input_view_id": self.input_view_id,
            "scoring_version": self.scoring_version,
        }


@dataclass(frozen=True)
class _RunItem:
    simfile_id: str
    status: str
    source_audio_sha256: str | None
    input_audio_sha256: str | None
    source_duration_sec: object = None


@dataclass(frozen=True)
class _SongRow:
    simfile_id: str
    tolerance_ms: int
    mode: str
    precision: Decimal | None
    recall: Decimal | None
    f1: Decimal | None


@dataclass(frozen=True)
class _ClassRow:
    simfile_id: str
    tolerance_ms: int
    mode: str
    common_class: str
    reference_support: int
    prediction_support: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: Decimal | None
    recall: Decimal | None
    f1: Decimal | None


@dataclass(frozen=True)
class _RunEvidence:
    identity: _RunIdentity
    items: dict[str, _RunItem]
    reports: PublishedCohortReports
    snapshot: Mapping[str, object]


def _fail(message: str) -> None:
    raise ComparisonIntegrityError(message)


def _compat_report_identity(identity: _RunIdentity) -> CohortIdentity:
    """Build the report-reader identity for legacy private-parser callers."""
    return CohortIdentity(
        cohort_id=identity.cohort_id,
        reference_manifest_sha256=identity.reference_manifest_sha256,
        reference_timing_version=identity.reference_timing_version,
        taxonomy_version=TAXONOMY_VERSION,
        lane_map_version=DTX_LANE_MAP_VERSION,
        backend_id=identity.backend_id,
        model_id=identity.model_id,
        model_lock_sha256=identity.model_lock_sha256,
        backend_descriptor_sha256="0" * 64,
        prediction_map_version=identity.prediction_map_version,
        input_view_id=identity.input_view_id,
        scoring_version=identity.scoring_version,
    )


def _text(value: object, field: str) -> str:
    try:
        return _json_text(value, field)
    except ReportIntegrityError as error:
        _fail(str(error))
    raise AssertionError("unreachable")


def _hash(value: object, field: str) -> str:
    try:
        return require_sha256(_text(value, field), field)
    except (StrictJsonError, ValueError) as error:
        _fail(str(error))
    raise AssertionError("unreachable")


def _parse_simfile_id(value: object, field: str = "simfile_id") -> str:
    if not isinstance(value, str) or not value.isascii() or not value.isdigit():
        _fail(f"{field} is malformed")
    parsed = int(value)
    if parsed <= 0 or str(parsed) != value:
        _fail(f"{field} is malformed")
    return value


def _parse_int(value: object, field: str, *, positive: bool = False) -> int:
    try:
        return _csv_int(value, field, positive=positive)
    except ReportIntegrityError as error:
        _fail(str(error))
    raise AssertionError("unreachable")


def _parse_decimal(value: object, field: str, *, optional: bool = False) -> Decimal | None:
    try:
        return _parse_csv_decimal(value, field, optional=optional)
    except ReportIntegrityError as error:
        _fail(str(error))
    raise AssertionError("unreachable")


def _parse_metric(value: object, field: str, *, optional: bool = True) -> Decimal | None:
    try:
        if field in {"precision", "recall", "f1"}:
            return _bounded_csv_metric(value, field)
        parsed = _parse_csv_decimal(value, field, optional=optional)
        if (
            parsed is not None
            and field
            in {"prediction_to_reference_ratio", "median_abs_error_ms", "p95_abs_error_ms"}
            and parsed < 0
        ):
            _fail(f"{field} numeric field is out of range")
        return parsed
    except ReportIntegrityError as error:
        _fail(str(error))
    raise AssertionError("unreachable")


def _read_csv(path: Path, fields: tuple[str, ...]) -> list[dict[str, str]]:
    try:
        return _read_report_csv(path, fields)
    except ReportIntegrityError as error:
        _fail(str(error))
    raise AssertionError("unreachable")


def _validate_report_identity(row: Mapping[str, str], identity: _RunIdentity) -> None:
    expected = identity.report_values()
    for field in _REPORT_IDENTITY_FIELDS:
        if row.get(field) != expected[field]:
            _fail(f"report identity mismatch for {field}")


def _parse_items(path: Path, identity: _RunIdentity) -> dict[str, str]:
    try:
        rows = _parse_item_rows(path, _compat_report_identity(identity))
    except ReportIntegrityError as error:
        _fail(str(error))
    return {row.simfile_id: row.status for row in rows}


def _parse_song_rows(
    path: Path,
    identity: _RunIdentity,
    successful_ids: set[str],
) -> dict[tuple[str, int, str], _SongRow]:
    try:
        published = _parse_published_song_rows(
            path, _compat_report_identity(identity), successful_ids
        )
    except ReportIntegrityError as error:
        _fail(str(error))
    return {
        (row.simfile_id, row.tolerance_ms, row.mode): _SongRow(
            row.simfile_id, row.tolerance_ms, row.mode, row.precision, row.recall, row.f1
        )
        for row in published
    }


def _parse_class_rows(
    path: Path,
    identity: _RunIdentity,
    successful_ids: set[str],
) -> dict[tuple[str, int, str, str], _ClassRow]:
    try:
        published = _parse_published_class_rows(
            path, _compat_report_identity(identity), successful_ids
        )
    except ReportIntegrityError as error:
        _fail(str(error))
    return {
        (row.simfile_id, row.tolerance_ms, row.mode, row.common_class): _ClassRow(
            row.simfile_id,
            row.tolerance_ms,
            row.mode,
            row.common_class,
            row.reference_support,
            row.prediction_support,
            row.true_positives,
            row.false_positives,
            row.false_negatives,
            row.precision,
            row.recall,
            row.f1,
        )
        for row in published
    }


def _parse_run_identity(snapshot: Mapping[str, object]) -> _RunIdentity:
    cohort_id = _text(snapshot.get("run_id"), "run_id")
    descriptor = snapshot.get("backend_descriptor")
    descriptor_model = descriptor.get("model_id") if isinstance(descriptor, Mapping) else None
    descriptor_backend = descriptor.get("backend_id") if isinstance(descriptor, Mapping) else None
    model_id = _text(snapshot.get("model_id", descriptor_model), "model_id")
    backend_id = _text(descriptor_backend, "backend_descriptor.backend_id")
    inference_config = snapshot.get("inference_config")
    configured_map = (
        inference_config.get("prediction_map_version")
        if isinstance(inference_config, Mapping)
        else None
    )
    prediction_map = snapshot.get("prediction_map_version", configured_map)
    if configured_map is not None and prediction_map != configured_map:
        _fail("run snapshot prediction_map_version is internally inconsistent")
    configured_view = (
        inference_config.get("input_view_id") if isinstance(inference_config, Mapping) else None
    )
    input_view = snapshot.get("input_view_id", configured_view)
    if configured_view is not None and input_view != configured_view:
        _fail("run snapshot input_view_id is internally inconsistent")
    scoring_version = snapshot.get("scoring_version", SCORING_VERSION)
    if scoring_version != SCORING_VERSION:
        _fail("run snapshot scoring_version is invalid")
    reference_manifest_version = snapshot.get("reference_manifest_version", "")
    if not isinstance(reference_manifest_version, str):
        _fail("reference_manifest_version must be a string")
    config = inference_config if isinstance(inference_config, Mapping) else {}
    for field in (
        "model_lock_sha256",
        "backend_descriptor_sha256",
        "device",
        "dtype",
        "canonicalization_revision",
        "checkpoint_revision",
        "checkpoint_sha256",
    ):
        if field in config and field in snapshot and config[field] != snapshot[field]:
            _fail(f"run snapshot {field} is internally inconsistent")
    if descriptor_model is not None and descriptor_model != model_id:
        _fail("run snapshot model_id is internally inconsistent")
    runtime_sha = config.get("runtime_sha256")
    if backend_id == OAF_TF215_BACKEND_ID or runtime_sha is not None:
        runtime_sha = _hash(runtime_sha, "runtime_sha256")
    if (
        "runtime_identity" in snapshot
        and sha256_hex(canonical_json_bytes(snapshot["runtime_identity"])) != runtime_sha
    ):
        _fail("runtime_identity does not match runtime_sha256")
    return _RunIdentity(
        cohort_id,
        model_id,
        backend_id,
        _hash(snapshot.get("model_lock_sha256"), "model_lock_sha256"),
        _text(prediction_map, "prediction_map_version"),
        _text(input_view, "input_view_id"),
        _hash(snapshot.get("reference_manifest_sha256"), "reference_manifest_sha256"),
        reference_manifest_version,
        _hash(
            snapshot.get("reference_timing_manifest_sha256"),
            "reference_timing_manifest_sha256",
        ),
        _text(snapshot.get("reference_timing_version"), "reference_timing_version"),
        SCORING_VERSION,
        config,
        runtime_sha,
        _hash(snapshot["environment_sha256"], "environment_sha256")
        if "environment_sha256" in snapshot
        else None,
    )


def parse_run_snapshot(content: bytes) -> tuple[Mapping[str, object], _RunIdentity]:
    """Validate the canonical OaF or MuScriptor snapshot and its shared identity."""
    try:
        value = strict_json_loads(content, require_canonical=True)
        if not isinstance(value, dict):
            _fail("run snapshot must be an object")
        schema = value.get("schema")
        if schema == "crux.oaf-corpus-run/v1":
            from src.benchmark.oaf_corpus_run import parse_oaf_corpus_run

            snapshot = parse_oaf_corpus_run(content)
        elif schema == "crux.muscriptor-corpus-run/v1":
            from src.benchmark.muscriptor_corpus_run import parse_muscriptor_corpus_run

            snapshot = parse_muscriptor_corpus_run(content)
        else:
            raise ComparisonIntegrityError("run snapshot schema is unsupported")
        return snapshot, _parse_run_identity(snapshot)
    except ComparisonIntegrityError:
        raise
    except (OSError, StrictJsonError, TypeError, ValueError) as error:
        raise ComparisonIntegrityError(f"invalid run snapshot: {error}") from error


def _parse_run(path: Path) -> tuple[Mapping[str, object], _RunIdentity, dict[str, _RunItem]]:
    try:
        content = read_regular_file_no_follow(path)
    except (OSError, ValueError) as error:
        _fail(f"invalid run snapshot: {error}")
    snapshot, identity = parse_run_snapshot(content)
    raw_items = snapshot.get("items")
    if not isinstance(raw_items, list):
        _fail("run snapshot items must be an array")
    parsed_items: dict[str, _RunItem] = {}
    for raw in raw_items:
        if not isinstance(raw, Mapping):
            _fail("run snapshot item must be an object")
        raw_id = raw.get("simfile_id")
        if isinstance(raw_id, bool) or not isinstance(raw_id, int) or raw_id <= 0:
            _fail("run snapshot item simfile_id is malformed")
        simfile_id = str(raw_id)
        if simfile_id in parsed_items:
            _fail("run snapshot contains duplicate simfile_id")
        disposition = raw.get("execution_disposition")
        status = _STATUS_BY_DISPOSITION.get(disposition)
        if status is None:
            _fail("run snapshot item execution disposition is missing or invalid")
        source_hash = raw.get("source_audio_sha256")
        input_hash = raw.get("input_audio_sha256")
        if status == "success":
            source_hash = _hash(source_hash, "source_audio_sha256")
            input_hash = _hash(input_hash, "input_audio_sha256")
        elif source_hash is not None and not isinstance(source_hash, str):
            _fail("source_audio_sha256 is malformed")
        elif input_hash is not None and not isinstance(input_hash, str):
            _fail("input_audio_sha256 is malformed")
        parsed_items[simfile_id] = _RunItem(
            simfile_id, status, source_hash, input_hash, raw.get("source_duration_sec")
        )
    return snapshot, identity, parsed_items


def _report_identity_from_snapshot(snapshot: Mapping[str, object]) -> CohortIdentity:
    schema = snapshot.get("schema")
    try:
        if schema == "crux.oaf-corpus-run/v1":
            from src.benchmark.oaf_corpus_run import _cohort_identity_from_snapshot

            return _cohort_identity_from_snapshot(snapshot)
        elif schema == "crux.muscriptor-corpus-run/v1":
            from src.benchmark.muscriptor_corpus_run import _cohort_identity_from_snapshot

            return _cohort_identity_from_snapshot(snapshot)
        else:
            _fail("run snapshot schema is unsupported")
    except (TypeError, ValueError, StrictJsonError) as error:
        _fail(f"run snapshot cohort identity is invalid: {error}")
    raise AssertionError("unreachable")


def _load_evidence(
    run_path: Path,
    *,
    expected_backend_id: str | None = None,
    argument: str | None = None,
) -> _RunEvidence:
    snapshot, identity, run_items = _parse_run(run_path)
    if expected_backend_id is not None:
        _validate_backend_family(
            identity,
            expected_backend_id=expected_backend_id,
            argument=argument or "run",
        )
    reports_path = run_path.parent / "reports"
    try:
        published = read_cohort_reports(
            reports_path,
            expected_identity=_report_identity_from_snapshot(snapshot),
        )
    except ReportIntegrityError as error:
        _fail(str(error))
    items_report = {row.simfile_id: row.status for row in published.items}
    if set(items_report) != set(run_items):
        _fail("items report population does not match run snapshot")
    if any(items_report[item_id] != item.status for item_id, item in run_items.items()):
        _fail("items report status does not match run snapshot")
    return _RunEvidence(identity, run_items, published, snapshot)


def _validate_manifest_lineage(
    evidence: _RunEvidence,
    reference_manifest: object,
    timing_manifest: object,
) -> None:
    reference_sha = getattr(reference_manifest, "manifest_sha256", None)
    reference_version = getattr(reference_manifest, "corpus_version", None)
    timing_sha = getattr(timing_manifest, "manifest_sha256", None)
    timing_version = getattr(timing_manifest, "corpus_version", None)
    identity = evidence.identity
    if identity.reference_manifest_sha256 != reference_sha:
        _fail("run snapshot reference manifest identity does not match supplied manifest")
    if (
        identity.reference_manifest_version
        and identity.reference_manifest_version != reference_version
    ):
        _fail("run snapshot reference manifest identity does not match supplied manifest")
    if (
        identity.reference_timing_manifest_sha256,
        identity.reference_timing_version,
    ) != (timing_sha, timing_version):
        _fail("run snapshot reference timing identity does not match supplied manifest")


def _validate_backend_family(
    identity: _RunIdentity, *, expected_backend_id: str, argument: str
) -> None:
    allowed = {expected_backend_id}
    if expected_backend_id == OAF_BACKEND_ID:
        allowed.add(OAF_TF215_BACKEND_ID)
    if identity.backend_id not in allowed:
        family = "OaF" if expected_backend_id == OAF_BACKEND_ID else "MuScriptor"
        _fail(f"{argument} must contain {family} backend identity")


def _validate_pair_run_identity(
    left: _RunIdentity, right: _RunIdentity, mode: str = "same-input"
) -> None:
    fields = [
        "reference_manifest_sha256",
        "reference_timing_manifest_sha256",
        "reference_timing_version",
        "scoring_version",
    ]
    if left.reference_manifest_version and right.reference_manifest_version:
        fields.append("reference_manifest_version")
    if mode == "same-input":
        fields.append("input_view_id")
    else:
        fields.extend(
            [
                "backend_id",
                "model_id",
                "model_lock_sha256",
                "prediction_map_version",
                "runtime_sha256",
                "environment_sha256",
            ]
        )
        if not left.inference_config or not right.inference_config:
            _fail("same-model comparison requires recorded inference configurations")
    for field in fields:
        if getattr(left, field) != getattr(right, field):
            _fail(f"{mode} run identity mismatch for {field}")
    configs = [dict(run.inference_config or {}) for run in (left, right)]
    if mode == "same-input":
        if configs[0].get("separator_lock_sha256") != configs[1].get("separator_lock_sha256"):
            _fail("same-input run identity mismatch for separator_lock_sha256")
    else:
        for config in configs:
            config.pop("input_view_id", None)
            config.pop("separator_lock_sha256", None)
        if configs[0] != configs[1]:
            _fail("same-model run identity mismatch for inference_config")


def _subset_ids(
    subset_path: Path | None,
    reference_manifest: object,
    timing_manifest: object,
    evidence: Iterable[_RunEvidence],
) -> tuple[set[str] | None, object | None]:
    if subset_path is None:
        return None, None
    try:
        subset = load_reviewed_subset_manifest(subset_path)
    except (OSError, StrictJsonError, TypeError, ValueError) as error:
        _fail(f"invalid subset manifest: {error}")
    if (
        subset.source_reference_manifest_sha256
        != getattr(reference_manifest, "manifest_sha256", None)
        or subset.source_reference_manifest_version
        != getattr(reference_manifest, "corpus_version", None)
        or subset.source_timing_manifest_sha256 != getattr(timing_manifest, "manifest_sha256", None)
        or subset.source_timing_manifest_version != getattr(timing_manifest, "corpus_version", None)
    ):
        _fail("subset manifest lineage does not match supplied manifests")
    ids = {str(row.view.simfile_id) for row in subset.rows}
    for run in evidence:
        if not ids <= set(run.items):
            _fail("subset manifest member is absent from a run population")
    return ids, subset


def _pilot_ids(path: Path, left: _RunEvidence, right: _RunEvidence, mode: str) -> set[str]:
    ids = {str(value) for value in load_ranked_pilot_scope(path)}
    for run in (left, right):
        if ids != set(run.items):
            _fail("pilot run population differs from the exact ranked scope")
        if run.snapshot.get("overall_status") not in {"complete", "partial"}:
            _fail("pilot requires complete or terminal partial evidence")
        if run.snapshot.get("overall_status") == "complete" and not run.snapshot.get(
            "completed_at"
        ):
            _fail("complete pilot run lacks completed_at")
        if run.snapshot.get("overall_status") == "complete" and run.reports.population.failed_count:
            _fail("complete pilot run contains failed items")
        for field in ("success_count", "failed_count", "skipped_count", "quarantined_count"):
            if run.snapshot.get(field) != getattr(run.reports.population, field):
                _fail(f"pilot run count mismatch for {field}")
        if (
            run.identity.reference_manifest_sha256 != REFERENCE_MANIFEST_SHA256
            or run.identity.reference_timing_manifest_sha256 != TIMING_MANIFEST_SHA256
        ):
            _fail("pilot reference/timing digest differs from the fixed anchors")
        if run.identity.backend_id not in {OAF_TF215_BACKEND_ID, MUSCRIPTOR_BACKEND_ID}:
            _fail("pilot requires the TF2.15 OaF or locked MuScriptor backend")
        if run.identity.backend_id == MUSCRIPTOR_BACKEND_ID:
            _hash(run.identity.environment_sha256, "environment_sha256")
        if run.identity.input_view_id not in BENCHMARK_INPUT_VIEW_IDS:
            _fail("pilot input view is unsupported")
        _hash(run.snapshot.get("prepared_input_manifest_sha256"), "prepared_input_manifest_sha256")
        config_sha = (
            muscriptor_inference_config_sha256
            if run.identity.backend_id == MUSCRIPTOR_BACKEND_ID
            else oaf_inference_config_sha256
        )
        if config_sha(run.identity.inference_config) != run.snapshot.get("inference_config_sha256"):
            _fail("pilot inference config digest mismatch")
        # The report reader already checks raw and aligned coverage per tolerance.
        if {a.tolerance_ms for a in run.reports.aggregates} != set(PILOT_TOLERANCES_MS):
            _fail("pilot requires scores at 30, 50, and 100 ms")
    if mode == "same-model" and (
        left.identity.input_view_id != FULL_MIX_INPUT_VIEW_ID
        or right.identity.input_view_id == FULL_MIX_INPUT_VIEW_ID
    ):
        _fail("pilot same-model comparisons require full mix on the left and a stem on the right")
    if (
        mode == "same-input"
        and left.snapshot["prepared_input_manifest_sha256"]
        != right.snapshot["prepared_input_manifest_sha256"]
    ):
        _fail("same-input pilot prepared manifest digest mismatch")
    return ids


def _paired_durations(left: _RunEvidence, right: _RunEvidence, ids: set[str]) -> dict[str, Decimal]:
    durations = {}
    for simfile_id in sorted(ids, key=int):
        values = [run.items[simfile_id].source_duration_sec for run in (left, right)]
        if any(
            isinstance(value, bool) or not isinstance(value, (Decimal, int, float))
            for value in values
        ):
            _fail(f"missing or invalid source_duration_sec for {simfile_id}")
        a, b = (Decimal(str(value)) for value in values)
        if not a.is_finite() or not b.is_finite() or a <= 0 or a != b:
            _fail(f"invalid or unequal source_duration_sec for {simfile_id}")
        durations[simfile_id] = a
    return durations


def expansion_screen_outcome(
    count: int,
    wins: int,
    left_counts: Mapping[str, int] | None,
    right_counts: Mapping[str, int] | None,
) -> str:
    """Apply the fixed pilot screen to the defined songs and their pooled event counts."""
    if count < 24:
        return "inconclusive"

    def pooled_f1(counts: Mapping[str, int] | None) -> Fraction:
        if counts is None:
            raise ValueError("the defined-score set requires pooled event counts")
        tp, fp, fn = (counts.get(key) for key in ("tp", "fp", "fn"))
        if any(type(value) is not int or value < 0 for value in (tp, fp, fn)):
            raise ValueError("pooled event counts must be nonnegative integers")
        denominator = 2 * tp + fp + fn
        if denominator == 0:
            raise ValueError("pooled F1 is undefined on the defined-score set")
        return Fraction(2 * tp, denominator)

    improvement = pooled_f1(right_counts) - pooled_f1(left_counts)
    if improvement >= Fraction(1, 50) and wins * 100 >= count * 60:
        return "pass"
    return "does_not_pass"


def _add_pilot_results(summary, request, left, right, pairable_ids, exclusion_ids, song_rows):
    durations = _paired_durations(left, right, pairable_ids)

    def pooled(ids):
        return aggregate_paired_event_micro(
            left.reports,
            right.reports,
            ids,
            durations,
            left_label=request.left_label,
            right_label=request.right_label,
        )

    grid = pooled(pairable_ids)
    primary = next(r for r in grid if (r["mode"], r["tolerance_ms"]) == ("raw", 50))
    deltas = {
        r["simfile_id"]: Decimal(r["delta_f1"])
        for r in song_rows
        if r["mode"] == "raw" and r["tolerance_ms"] == "50" and r["delta_f1"]
    }
    defined = set(deltas)
    defined_primary = (
        primary
        if defined == pairable_ids
        else next(
            (r for r in pooled(defined) if (r["mode"], r["tolerance_ms"]) == ("raw", 50)), None
        )
    )
    wins = sum(v > 0 for v in deltas.values())
    undefined = sorted(pairable_ids - defined, key=int)
    outcome = None
    if request.mode == "same-model":
        outcome = expansion_screen_outcome(
            len(defined),
            wins,
            defined_primary[request.left_label] if defined_primary else None,
            defined_primary[request.right_label] if defined_primary else None,
        )
    summary["identity"].update(
        scope_sha256=SCOPE_SHA256,
        scope="pilot",
        reference_quality="fixed_candidates_not_listening_reviewed",
    )
    for label, run in [(request.left_label, left), (request.right_label, right)]:
        inferred = [
            row for row in run.snapshot["items"] if row["execution_disposition"] == "inferred"
        ]
        timings = [row["wall_time_sec"] for row in inferred if row.get("wall_time_sec") is not None]
        if any(isinstance(t, bool) or not isinstance(t, (Decimal, int)) or t < 0 for t in timings):
            _fail("invalid recorded cold inference wall time")
        summary["models"][label]["runtime"].update(
            inferred_count=len(inferred),
            resumed_count=sum(
                row["execution_disposition"] == "resumed" for row in run.snapshot["items"]
            ),
            cold_measured_count=len(timings),
            cold_inference_wall_time_sec=sum(timings) if timings else None,
        )
        summary["models"][label].update(
            snapshot_sha256=sha256_hex(canonical_json_bytes(run.snapshot)),
            overall_status=run.snapshot["overall_status"],
            backend_id=run.identity.backend_id,
            runtime_sha256=run.identity.runtime_sha256,
            environment_sha256=run.identity.environment_sha256,
            prepared_input_manifest_sha256=run.snapshot["prepared_input_manifest_sha256"],
            inference_config_sha256=run.snapshot["inference_config_sha256"],
            separator_lock_sha256=run.identity.inference_config.get("separator_lock_sha256"),
            failed_ids=sorted(
                (i for i, item in run.items.items() if item.status == "failed"), key=int
            ),
        )
    summary["pairing"].update(paired_ids=sorted(pairable_ids, key=int), exclusion_ids=exclusion_ids)
    summary.update(
        primary=primary,
        supporting_raw=[r for r in grid if r["mode"] == "raw" and r["tolerance_ms"] != 50],
        aligned_diagnostics=[r for r in grid if r["mode"] == "aligned"],
        decision={
            "defined_ids": sorted(defined, key=int),
            "undefined_ids": undefined,
            "wins": wins,
            "ties": sum(v == 0 for v in deltas.values()),
            "losses": sum(v < 0 for v in deltas.values()),
            "undefined": len(undefined),
            "defined_primary": defined_primary,
            "outcome": outcome,
        },
    )


def compare_oaf_muscriptor(request: ComparisonRequest) -> ComparisonOutcome:
    """Join two persisted HPA-325 report directories without scoring."""
    if not isinstance(request, ComparisonRequest):
        raise TypeError("request must be ComparisonRequest")
    try:
        reference_manifest = load_reference_set_manifest(request.reference_manifest_path)
        timing_manifest = load_reference_timing_manifest(request.timing_manifest_path)
        families = (
            (OAF_BACKEND_ID, MUSCRIPTOR_BACKEND_ID)
            if request.mode == "same-input"
            else (None, None)
        )
        left = _load_evidence(
            request.left_run_path, expected_backend_id=families[0], argument="--left-run"
        )
        right = _load_evidence(
            request.right_run_path, expected_backend_id=families[1], argument="--right-run"
        )
        for run in (left, right):
            _validate_manifest_lineage(run, reference_manifest, timing_manifest)
        _validate_pair_run_identity(left.identity, right.identity, request.mode)
        selected_ids, subset_manifest = _subset_ids(
            request.subset_manifest_path, reference_manifest, timing_manifest, (left, right)
        )
        pilot = request.scope_path is not None
        if pilot:
            selected_ids = _pilot_ids(request.scope_path, left, right, request.mode)
        labels = {"left_label": request.left_label, "right_label": request.right_label}
        exclusion_ids = {}
        pairable_ids, exclusions = pairable_success_ids(
            left,
            right,
            selected_ids,
            require_identical_input_hash=request.mode == "same-input",
            exclusion_ids=exclusion_ids if pilot else None,
            **labels,
        )
        if pilot and not pairable_ids:
            _fail("pilot has no pairable successful songs")
        song_rows = _paired_song_rows(
            *(
                {(r.simfile_id, r.tolerance_ms, r.mode): r for r in run.reports.songs}
                for run in (left, right)
            ),
            pairable_ids,
            include_event_counts=pilot,
            **labels,
        )
        class_rows, class_exclusions = _paired_class_rows(
            *(
                {
                    (r.simfile_id, r.tolerance_ms, r.mode, r.common_class): r
                    for r in run.reports.classes
                }
                for run in (left, right)
            ),
            pairable_ids,
            **labels,
        )
        identity = {
            "reference_manifest_sha256": reference_manifest.manifest_sha256,
            "reference_manifest_version": reference_manifest.corpus_version,
            "reference_timing_manifest_sha256": timing_manifest.manifest_sha256,
            "reference_timing_version": timing_manifest.corpus_version,
            "taxonomy_version": TAXONOMY_VERSION,
            "lane_map_version": DTX_LANE_MAP_VERSION,
        }
        if request.mode == "same-input":
            identity["input_view_id"] = left.identity.input_view_id
        identity["scoring_version"] = SCORING_VERSION
        legacy = (
            not pilot
            and request.mode == "same-input"
            and (request.left_label, request.right_label) == ("oaf", "muscriptor")
        )
        if not legacy:
            identity["mode"] = request.mode
        summary = _summary(
            left,
            right,
            pairable_ids,
            {**exclusions, **class_exclusions},
            song_rows,
            class_rows,
            reference_manifest,
            timing_manifest,
            request.subset_manifest_path,
            subset_manifest,
            schema=PILOT_COMPARISON_SCHEMA if pilot else COMPARISON_SCHEMA,
            identity=identity,
            **labels,
        )
        if pilot:
            _add_pilot_results(
                summary, request, left, right, pairable_ids, exclusion_ids, song_rows
            )
        title = (
            COMPARISON_TITLE
            if request.mode == "same-input"
            and labels == {"left_label": "oaf", "right_label": "muscriptor"}
            else f"{request.left_label} vs {request.right_label}"
        )
        write_comparison_artifacts(
            request.output_dir,
            song_rows,
            class_rows,
            summary,
            title=title,
            include_song_event_counts=pilot,
            **labels,
        )
    except ComparisonIntegrityError:
        raise
    except (OSError, StrictJsonError, TypeError, ValueError) as error:
        raise ComparisonIntegrityError(str(error)) from error
    return ComparisonOutcome(
        output_dir=request.output_dir,
        pairable_success_count=len(pairable_ids),
        paired_song_count=len(song_rows),
        paired_class_count=len(class_rows),
    )


__all__ = [
    "COMPARISON_SCHEMA",
    "ComparisonIntegrityError",
    "ComparisonOutcome",
    "ComparisonRequest",
    "compare_oaf_muscriptor",
    "expansion_screen_outcome",
    "_aggregate_rows",
    "_csv_decimal",
    "_markdown_metric",
    "_metric_delta",
    "_population",
    "_runtime",
]
