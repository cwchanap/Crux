"""Publish the fixed seven comparisons and shared preparation evidence as one run."""

from __future__ import annotations

import csv
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from pathlib import Path

from src.benchmark.artifact_io import PublishedArtifact, read_regular_file_no_follow
from src.benchmark.backend_identity import (
    MUSCRIPTOR_BACKEND_ID,
    OAF_TF215_BACKEND_ID,
    canonical_json_bytes,
    require_sha256,
    sha256_hex,
    strict_json_loads,
)
from src.benchmark.input_view import (
    FULL_MIX_INPUT_VIEW_ID,
    HTDEMUCS_INPUT_VIEW_ID,
    SPLEETER_INPUT_VIEW_ID,
)
from src.benchmark.mlflow_export import (
    PROJECTION_VERSION,
    SUMMARY_SEARCH_TAG_KEYS,
    MlflowProjection,
    MlflowProjectionError,
    finalize_projection,
)
from src.benchmark.muscriptor_comparison import (
    PILOT_COMPARISON_SCHEMA,
    PILOT_TOLERANCES_MS,
    expansion_screen_outcome,
)
from src.benchmark.published_comparison import SONG_EVENT_COUNT_FIELDS, csv_decimal, metric_delta
from src.benchmark.reports import _csv_int, song_f1_from_counts
from src.benchmark.separation_comparison import event_micro_metrics
from src.benchmark.stem_pilot_inputs import (
    RANKED_SIMFILE_IDS,
    REFERENCE_MANIFEST_SHA256,
    SCOPE_SHA256,
    TIMING_MANIFEST_SHA256,
    load_prepared_input_manifest,
)

VIEW_IDS = {
    "full_mix": FULL_MIX_INPUT_VIEW_ID,
    "spleeter": SPLEETER_INPUT_VIEW_ID,
    "htdemucs": HTDEMUCS_INPUT_VIEW_ID,
}
BACKENDS = {"oaf": OAF_TF215_BACKEND_ID, "muscriptor": MUSCRIPTOR_BACKEND_ID}
_RUNTIME_DIGEST_FIELDS = {"oaf": "runtime_sha256", "muscriptor": "environment_sha256"}
COHORT_LABELS = tuple(f"{model}_{view}" for model in BACKENDS for view in VIEW_IDS)
PAIRS = (
    *(
        (f"{model}_full_mix", f"{model}_{view}")
        for model in BACKENDS
        for view in ("spleeter", "htdemucs")
    ),
    *((f"oaf_{view}", f"muscriptor_{view}") for view in VIEW_IDS),
)
PAIR_FILES = ("summary.json", "summary.md", "paired_per_song.csv", "paired_per_class.csv")
PREPARATION_FILES = ("prepared-input-manifest.json", "preparation-metrics.json")
PIPELINE_METRICS = "pipeline-metrics.json"
SUMMARY_NAME = "stem-pilot-summary.json"
_PRIMARY_VIEW = ("raw", 50)
_SUPPORTING_VIEWS = {
    "supporting_raw": {("raw", 30), ("raw", 100)},
    "aligned_diagnostics": {("aligned", t) for t in PILOT_TOLERANCES_MS},
}
_SCORE_VIEWS = {_PRIMARY_VIEW}.union(*_SUPPORTING_VIEWS.values())


@contextmanager
def staged_summary_snapshot(comparison_root: Path, prepared_root: Path) -> Iterator[Path]:
    """Freeze only allowlisted inputs, after all seven comparisons have finished."""
    with tempfile.TemporaryDirectory(prefix="crux-stem-pilot-") as directory:
        stage = Path(directory)
        sources = [(comparison_root, f"{left}_vs_{right}", PAIR_FILES) for left, right in PAIRS]
        sources.extend((prepared_root, view, PREPARATION_FILES) for view in VIEW_IDS)
        for root, label, names in sources:
            for name in names:
                content = read_regular_file_no_follow(root / label / name)
                if not content:
                    raise MlflowProjectionError(f"empty evidence for {label}/{name}")
                with (stage / f"{label}__{name}").open("xb") as target:
                    target.write(content)
        try:
            timing = read_regular_file_no_follow(comparison_root / PIPELINE_METRICS)
        except FileNotFoundError:
            pass
        else:
            (stage / PIPELINE_METRICS).write_bytes(timing)
        yield stage


def stem_pilot_report_names(*, include_pipeline_metrics: bool) -> tuple[str, ...]:
    """Return the files in a flat stem-pilot report directory."""
    pairs = (f"{left}_vs_{right}__{name}" for left, right in PAIRS for name in PAIR_FILES)
    preparation = (f"{view}__{name}" for view in VIEW_IDS for name in PREPARATION_FILES)
    timing = (PIPELINE_METRICS,) if include_pipeline_metrics else ()
    return (*pairs, *preparation, *timing, SUMMARY_NAME)


def _require(condition, message):
    if not condition:
        raise MlflowProjectionError(message)


def _number(value):
    return isinstance(value, (int, Decimal)) and not isinstance(value, bool)


def _json(path):
    return strict_json_loads(read_regular_file_no_follow(path))


def _view_evidence(stage, view):
    manifest_path = stage / f"{view}__{PREPARATION_FILES[0]}"
    metrics_path = stage / f"{view}__{PREPARATION_FILES[1]}"
    manifest = load_prepared_input_manifest(manifest_path)
    envelope = _json(manifest_path)
    rows = envelope.pop("rows")
    progress = _json(metrics_path)
    _require(
        manifest.input_view_id == VIEW_IDS[view]
        and progress["prepared_manifest_sha256"] == manifest.sha256
        and len(rows) == len(RANKED_SIMFILE_IDS)
        and canonical_json_bytes(envelope) == canonical_json_bytes(progress["header"]),
        f"preparation lineage or membership mismatch for {view}",
    )
    cost = {"ready": 0, "failed": 0, "cache_hits": 0, "cold_measurements": 0}
    cold_seconds = Decimal(0)
    canonical_sizes = {}
    stem_sizes = {}
    for row, entry in zip(rows, progress["rows"], strict=True):
        ready = "input_manifest" in row
        status = "ready" if ready else "failed"
        _require(
            entry["disposition"] == status
            and canonical_json_bytes({key: entry[key] for key in row}) == canonical_json_bytes(row),
            f"preparation disposition or input mismatch for {view}",
        )
        cost[status] += 1
        canonical_bytes = entry["canonical_bytes"]
        if ready:
            _require(type(canonical_bytes) is int and canonical_bytes > 0, "invalid canonical size")
            key = row["input_manifest"]["input_audio_path"]
            _require(
                canonical_sizes.setdefault(key, canonical_bytes) == canonical_bytes,
                "conflicting canonical sizes",
            )
        else:
            _require(canonical_bytes is None, "failed preparation has canonical bytes")
        has_stem = entry["stem_sha256"] is not None
        if not has_stem:
            _require(view == "full_mix" or not ready, "missing stem evidence")
            _require(
                all(
                    entry[k] is None
                    for k in ("cold_separation_seconds", "stem_bytes", "cache_hit", "qc")
                ),
                "unexpected separation metrics",
            )
            continue
        _require(view != "full_mix", "unexpected full-mix stem")
        digest = require_sha256(entry["stem_sha256"], "stem")
        size = entry["stem_bytes"]
        _require(
            type(size) is int and size > 0 and isinstance(entry["qc"], dict),
            "invalid stem size or QC",
        )
        _require(stem_sizes.setdefault(digest, size) == size, "conflicting stem sizes")
        hit, seconds = entry["cache_hit"], entry["cold_separation_seconds"]
        _require(type(hit) is bool, "invalid separator cache disposition")
        if hit:
            _require(seconds is None, "cache reuse cannot supply cold timing")
            cost["cache_hits"] += 1
        else:
            _require(_number(seconds) and seconds >= 0, "invalid cold separation timing")
            cold_seconds += seconds
            cost["cold_measurements"] += 1
    cost["canonical_bytes"] = sum(canonical_sizes.values())
    cost["distinct_stem_content_bytes"] = sum(stem_sizes.values())
    if cost["cold_measurements"]:
        cost["observed_cold_separation_seconds"] = cold_seconds
    return manifest, sha256_hex(read_regular_file_no_follow(metrics_path)), cost


def _model_evidence(label, model, manifests):
    family, view = label.split("_", 1)
    manifest = manifests[view]
    _require(
        model["backend_id"] == BACKENDS[family]
        and model["input_view_id"] == manifest.input_view_id
        and model["prepared_input_manifest_sha256"] == manifest.sha256
        and model.get("separator_lock_sha256") == manifest.separator_lock_sha256,
        f"model or prepared-input identity mismatch for {label}",
    )
    _require(model["overall_status"] in ("complete", "partial"), f"nonterminal cohort {label}")
    _require(isinstance(model["cohort_id"], str) and model["cohort_id"], "missing cohort identity")
    for field in ("snapshot_sha256", "model_lock_sha256", "inference_config_sha256"):
        require_sha256(model[field], field)
    for field in _RUNTIME_DIGEST_FIELDS.values():
        value = model.get(field)
        if field == _RUNTIME_DIGEST_FIELDS[family] or value is not None:
            _require(isinstance(value, str), f"missing {field} for {label}")
            require_sha256(value, field)
    population = model["population"]
    counts = [population[f"{s}_count"] for s in ("success", "failed", "skipped", "quarantined")]
    _require(
        all(type(n) is int and n >= 0 for n in counts)
        and sum(counts) == population["total_count"] == len(RANKED_SIMFILE_IDS),
        f"unreconciled terminal population for {label}",
    )
    _require(
        model["overall_status"] != "complete" or population["failed_count"] == 0,
        f"complete cohort {label} contains failed items",
    )


def _metrics(metrics, prefix, values):
    """Flatten numeric measurements, retaining null/undefined fields in JSON only."""
    for name, value in values.items():
        key = f"{prefix}.{name}"
        if isinstance(value, dict):
            _metrics(metrics, key, value)
        elif _number(value):
            metrics[key] = value


def _validate_exclusion_ids(pairing, left, right, ids):
    categories = {
        f"{left}_only_success",
        f"{right}_only_success",
        "source_audio_mismatch",
        "both_failed",
        "other_neither_success",
    }
    excluded = pairing["exclusion_ids"]
    _require(
        isinstance(excluded, dict) and set(excluded) == categories, "wrong exclusion categories"
    )
    accounted = set(ids)
    for category, members in excluded.items():
        count = pairing["exclusions"][category]
        _require(
            isinstance(members, list)
            and type(count) is int
            and len(set(members)) == len(members) == count
            and accounted.isdisjoint(members),
            f"invalid exclusion IDs for {category}",
        )
        accounted.update(members)
    _require(accounted == {str(i) for i in RANKED_SIMFILE_IDS}, "incomplete exclusion partition")


def _validate_score_grid(summary, ids):
    primary = summary["primary"]
    _require((primary["mode"], primary["tolerance_ms"]) == _PRIMARY_VIEW, "invalid primary view")
    grid = {_PRIMARY_VIEW: primary}
    for section, expected in _SUPPORTING_VIEWS.items():
        rows = summary[section]
        section_grid = {(row["mode"], row["tolerance_ms"]): row for row in rows}
        _require(
            set(section_grid) == expected and len(rows) == len(expected), f"wrong {section} grid"
        )
        grid.update(section_grid)
    _require(
        all(row["pairable_song_count"] == len(ids) for row in grid.values()),
        "invalid score population",
    )
    return grid


def _validate_pair_csvs(stage, pair, left, right, pairing, grid, decision):
    ids = set(pairing["paired_ids"])
    labels = (left, right)
    song_rows = []
    for kind in ("song", "class"):
        path = stage / f"{pair}__paired_per_{kind}.csv"
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = {
                "simfile_id",
                "mode",
                "tolerance_ms",
                f"{left}_f1",
                f"{right}_f1",
                "delta_f1",
            }
            if kind == "song":
                columns.update(
                    f"{label}_{field}" for label in labels for field in SONG_EVENT_COUNT_FIELDS
                )
            _require(columns <= set(reader.fieldnames or ()), f"wrong pair labels in {path.name}")
            rows = list(reader)
        _require(len(rows) == pairing[f"paired_{kind}_row_count"], f"wrong {kind} row count")
        _require(all(row["simfile_id"] in ids for row in rows), f"invalid {kind} pair population")
        if kind == "song":
            song_rows = rows
    counts = {view: {} for view in _SCORE_VIEWS}
    deltas = {}
    for row in song_rows:
        view = (row["mode"], _csv_int(row["tolerance_ms"], "tolerance_ms"))
        simfile_id = row["simfile_id"]
        _require(
            view in counts and simfile_id not in counts[view], "invalid or duplicate song score key"
        )
        by_label = {
            label: {
                field: _csv_int(row[f"{label}_{field}"], field) for field in SONG_EVENT_COUNT_FIELDS
            }
            for label in labels
        }
        f1 = [song_f1_from_counts(**by_label[label]) for label in labels]
        delta = metric_delta(*f1)
        _require(
            all(
                row[f"{label}_f1"] == csv_decimal(value)
                for label, value in zip(labels, f1, strict=True)
            )
            and row["delta_f1"] == csv_decimal(delta),
            "paired song F1 or delta disagrees with event counts",
        )
        counts[view][simfile_id] = by_label
        if view == _PRIMARY_VIEW and delta is not None:
            deltas[simfile_id] = delta
    for view, song_counts in counts.items():
        _require(set(song_counts) == ids, f"incomplete paired song grid for {view}")
        _validate_pooled_metrics(grid[view], labels, song_counts.values())
    _require(
        set(deltas) == set(decision["defined_ids"])
        and ids - set(deltas) == set(decision["undefined_ids"])
        and sum(d > 0 for d in deltas.values()) == decision["wins"]
        and sum(d == 0 for d in deltas.values()) == decision["ties"]
        and sum(d < 0 for d in deltas.values()) == decision["losses"],
        "decision does not match paired song deltas",
    )
    return [counts[_PRIMARY_VIEW][simfile_id] for simfile_id in deltas]


def _validate_pooled_metrics(row, labels, song_counts):
    expected = {}
    for label in labels:
        counts = {
            field: sum(song[label][field] for song in song_counts)
            for field in SONG_EVENT_COUNT_FIELDS
        }
        for field, count in counts.items():
            value = row[label][field]
            _require(
                type(value) is int and value == count,
                "pooled event counts disagree with paired song evidence",
            )
        expected[label] = event_micro_metrics(**counts)
    left, right = labels
    measures = ("precision", "recall", "f1")
    expected["delta"] = {
        field: metric_delta(expected[left][field], expected[right][field]) for field in measures
    }
    for label, scores in expected.items():
        for field in measures:
            value = row[label][field]
            _require(
                (value is None or _number(value)) and value == scores[field],
                f"pooled {label} {field} disagrees with event counts",
            )


def _validate_expansion_decision(summary, left, right, defined_song_counts, same_model):
    decision = summary["decision"]
    count = len(defined_song_counts)
    row = decision["defined_primary"]
    left_counts = right_counts = None
    if count:
        _require(
            isinstance(row, dict)
            and (row["mode"], row["tolerance_ms"], row["pairable_song_count"])
            == ("raw", 50, count),
            "invalid defined primary population",
        )
        primary = summary["primary"]
        _validate_pooled_metrics(row, (left, right), defined_song_counts)
        if count == primary["pairable_song_count"]:
            _require(row == primary, "defined primary differs from the full success intersection")
        left_counts, right_counts = row[left], row[right]
    else:
        _require(row is None, "empty decision set has pooled primary evidence")
    expected = (
        expansion_screen_outcome(count, decision["wins"], left_counts, right_counts)
        if same_model
        else None
    )
    _require(
        decision["outcome"] == expected,
        "expansion decision does not match the defined event counts",
    )


def _pipeline_metrics(stage, cohorts, metrics):
    try:
        content = read_regular_file_no_follow(stage / PIPELINE_METRICS)
    except FileNotFoundError:
        return None
    timings = strict_json_loads(content)
    _require(set(timings) == set(COHORT_LABELS), "invalid pipeline timing population")
    for label, row in timings.items():
        _require(
            set(row) == {"final_run_wall_seconds", "scoring_wall_seconds", "snapshot_sha256"}
            and row["snapshot_sha256"] == cohorts[label]["snapshot_sha256"],
            "invalid pipeline timing lineage",
        )
        final, scoring = row["final_run_wall_seconds"], row["scoring_wall_seconds"]
        _require(
            _number(final)
            and final >= 0
            and (scoring is None or _number(scoring) and 0 <= scoring <= final),
            "invalid pipeline wall times",
        )
        _metrics(metrics, f"{label}.runtime", row)
    return sha256_hex(content)


def _build_summary(stage):
    manifests = {}
    evidence = {}
    costs = {}
    for view in VIEW_IDS:
        manifests[view], evidence[view], costs[view] = _view_evidence(stage, view)
    cohorts = {}
    metrics = {}
    decisions = {}
    for left, right in PAIRS:
        pair = f"{left}_vs_{right}"
        summary = _json(stage / f"{pair}__summary.json")
        identity = summary["identity"]
        same_model = left.split("_", 1)[0] == right.split("_", 1)[0]
        _require(
            summary["schema"] == PILOT_COMPARISON_SCHEMA
            and identity["scope_sha256"] == SCOPE_SHA256
            and identity["reference_manifest_sha256"] == REFERENCE_MANIFEST_SHA256
            and identity["reference_timing_manifest_sha256"] == TIMING_MANIFEST_SHA256
            and identity["mode"] == ("same-model" if same_model else "same-input")
            and set(summary["models"]) == {left, right},
            f"comparison identity mismatch for {pair}",
        )
        for label, model in summary["models"].items():
            _model_evidence(label, model, manifests)
            _require(
                cohorts.setdefault(label, model) == model,
                f"inconsistent cohort evidence for {label}",
            )
        pairing = summary["pairing"]
        ids = pairing["paired_ids"]
        _require(
            isinstance(ids, list)
            and len(set(ids)) == len(ids) == pairing["pairable_success_intersection"]
            and bool(ids)
            and set(ids) <= {str(i) for i in RANKED_SIMFILE_IDS}
            and len(ids) <= min(cohorts[s]["population"]["success_count"] for s in (left, right)),
            f"invalid or empty paired evidence for {pair}",
        )
        _validate_exclusion_ids(pairing, left, right, ids)
        for label in (left, right):
            _, view = label.split("_", 1)
            failed = {
                str(row.simfile_id) for row in manifests[view].rows if row.failure_code is not None
            }
            _require(not failed.intersection(ids), "paired ID failed preparation")
        grid = _validate_score_grid(summary, ids)
        primary = summary["primary"]
        decision = summary["decision"]
        defined, undefined = decision["defined_ids"], decision["undefined_ids"]
        _require(
            len(set(defined) | set(undefined)) == len(defined) + len(undefined) == len(ids)
            and set(defined) | set(undefined) == set(ids)
            and decision["undefined"] == len(undefined)
            and all(
                type(decision[k]) is int and decision[k] >= 0 for k in ("wins", "ties", "losses")
            )
            and sum(decision[k] for k in ("wins", "ties", "losses")) == len(defined),
            "invalid decision population",
        )
        defined_counts = _validate_pair_csvs(stage, pair, left, right, pairing, grid, decision)
        _validate_expansion_decision(summary, left, right, defined_counts, same_model)
        if same_model:
            decisions[pair] = decision["outcome"]
        _metrics(metrics, f"{pair}.pairing", pairing)
        _metrics(metrics, f"{pair}.primary", primary)
        _metrics(metrics, f"{pair}.decision", decision)
        for section in ("supporting_raw", "aligned_diagnostics"):
            for row in summary[section]:
                _metrics(metrics, f"{pair}.{section}.{row['tolerance_ms']}ms", row)
    _require(
        len({model["cohort_id"] for model in cohorts.values()}) == 6,
        "six distinct cohorts required",
    )
    for family, runtime_field in _RUNTIME_DIGEST_FIELDS.items():
        family_cohorts = [cohorts[f"{family}_{view}"] for view in VIEW_IDS]
        identities = {
            (cohort[runtime_field], cohort["model_lock_sha256"]) for cohort in family_cohorts
        }
        _require(len(identities) == 1, f"inconsistent {family} runtime or model lock across views")
    ordered = [
        {
            "label": label,
            "cohort_id": cohorts[label]["cohort_id"],
            "snapshot_sha256": cohorts[label]["snapshot_sha256"],
        }
        for label in COHORT_LABELS
    ]
    for view, cost in costs.items():
        _metrics(metrics, f"preparation.{view}", cost)
    for label, model in cohorts.items():
        _metrics(metrics, f"{label}.population", model["population"])
        runtime = model["runtime"]
        _metrics(metrics, f"{label}.runtime", runtime)
        _, view = label.split("_", 1)
        seconds = runtime.get("measured_wall_time_sec")
        separation = (
            0 if view == "full_mix" else costs[view].get("observed_cold_separation_seconds")
        )
        if _number(seconds) and separation is not None:
            metrics[f"{label}.observed_separator_plus_model_seconds"] = seconds + separation
    timing_sha = _pipeline_metrics(stage, cohorts, metrics)
    identity = {
        "comparison_version": PILOT_COMPARISON_SCHEMA,
        "scope_sha256": SCOPE_SHA256,
        "cohorts": ordered,
        "preparation_metrics_sha256": evidence,
        "pipeline_metrics_sha256": timing_sha,
    }
    comparison_id = sha256_hex(canonical_json_bytes(identity))
    return {
        **identity,
        "comparison_id": comparison_id,
        "candidate_reference_policy": "fixed_candidates_not_listening_reviewed",
        "pipeline_timing_available": timing_sha is not None,
        "models": cohorts,
        "preparation": costs,
        "decisions": decisions,
        "metrics": metrics,
    }


def validate_stem_pilot_evidence(stage: Path) -> dict:
    """Validate the seven comparisons and reconstruct their canonical summary."""
    try:
        return _build_summary(stage)
    except MlflowProjectionError:
        raise
    except (
        OSError,
        csv.Error,
        InvalidOperation,
        AttributeError,
        IndexError,
        KeyError,
        TypeError,
        ValueError,
    ) as error:
        raise MlflowProjectionError("invalid stem pilot publication evidence") from error


def build_stem_pilot_projection(stage: Path) -> MlflowProjection:
    """Validate the staged scientific evidence and project its metrics and artifacts."""
    result = validate_stem_pilot_evidence(stage)
    comparison_id = result["comparison_id"]
    cohorts = result["models"]
    tags = {
        "crux.projection_version": PROJECTION_VERSION,
        "crux.comparison_id": comparison_id,
        "crux.record_type": "paired_summary",
        "crux.scope": "pilot",
        "crux.pilot_scope_sha256": SCOPE_SHA256,
        **{f"crux.cohort.{label}": cohorts[label]["cohort_id"] for label in COHORT_LABELS},
    }
    try:
        (stage / SUMMARY_NAME).write_bytes(canonical_json_bytes(result, trailing_newline=True))
        artifacts = tuple(
            PublishedArtifact(stage / name, sha256_hex(read_regular_file_no_follow(stage / name)))
            for name in stem_pilot_report_names(
                include_pipeline_metrics=result["pipeline_timing_available"]
            )
        )
    except OSError as error:
        raise MlflowProjectionError("invalid stem pilot publication evidence") from error
    return finalize_projection(
        f"pilot-paired-summary-{comparison_id}",
        tags,
        result["metrics"],
        artifacts,
        SUMMARY_SEARCH_TAG_KEYS,
    )
