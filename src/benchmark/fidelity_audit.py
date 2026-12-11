"""Audit the immutable fixed30 population without writing to any benchmark inputs."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import soundfile as sf

from src.benchmark import stem_pilot_inputs as pilot
from src.benchmark.artifact_io import read_regular_file_no_follow
from src.benchmark.backend_identity import sha256_hex, strict_json_loads
from src.benchmark.chart_fidelity import inspect_source
from src.benchmark.corpus_cache import resolve_source_audio
from src.benchmark.input_view import (
    FULL_MIX_INPUT_VIEW_ID,
    materialize_full_mix_audio,
    read_input_view_artifact,
)
from src.benchmark.prediction_artifact import (
    prediction_artifact_matches_run_row,
    read_prediction_artifact,
)
from src.benchmark.reference_set_manifest import (
    load_reference_set_manifest,
    preflight_reference_mappings,
)
from src.benchmark.reference_timing_manifest import load_reference_timing_manifest
from src.benchmark.reviewed_subset import build_candidate_stream
from src.benchmark.scorer_input import prediction_to_benchmark_events, reference_to_benchmark_events


def _freeze(scope, reference_manifest, timing_manifest):
    ids = pilot.load_ranked_pilot_scope(scope)
    refs = load_reference_set_manifest(reference_manifest)
    timing = load_reference_timing_manifest(timing_manifest)
    if (refs.manifest_sha256, timing.manifest_sha256) != (
        pilot.REFERENCE_MANIFEST_SHA256,
        pilot.TIMING_MANIFEST_SHA256,
    ):
        raise ValueError("fixed30 reference or timing digest mismatch")
    selected = {r.view.simfile_id: r for r in refs.rows if r.view.simfile_id in ids}
    mappings = {}
    # Missing event bodies must not prevent inspection of the rest of the slate.
    for ref in selected.values():
        if ref.view.eligibility_status != "eligible":
            raise ValueError("fixed30 reference eligibility changed")
        try:
            mappings.update(
                preflight_reference_mappings(
                    replace(refs, rows=(ref,)),
                    timing,
                    timing_output_root=timing_manifest.parent.parent,
                )
            )
        except ValueError:
            continue
    bands = {}
    if len(mappings) == len(ids):
        candidates = build_candidate_stream(
            replace(refs, rows=tuple(selected.values())), timing, mappings=mappings
        )
        bands = {c.simfile_id: c.density_band for c in candidates}
    rows = []
    for rank, sid in enumerate(ids, 1):
        source = selected[sid].source_row
        rows.append(
            dict(
                rank=rank,
                simfile_id=sid,
                density_band=bands.get(sid, "unknown"),
                source_sha256=source["source_audio_content_hash"],
                chart_sha256=source["selected_chart_content_hash"],
                events_sha256=Path(source["reference_events_cache_path"]).stem,
                eligibility=selected[sid].view.eligibility_status,
                decision=None,
                disposition="missing_input",
                unavailable=[],
            )
        )
    return rows, selected, mappings


def _load_snapshot(path):
    body = read_regular_file_no_follow(path)
    snapshot = strict_json_loads(body)
    if (
        not isinstance(snapshot, dict)
        or snapshot.get("reference_manifest_sha256") != pilot.REFERENCE_MANIFEST_SHA256
        or snapshot.get("reference_timing_manifest_sha256") != pilot.TIMING_MANIFEST_SHA256
        or not isinstance(snapshot.get("items"), list)
    ):
        raise ValueError("prediction snapshot lineage mismatch")
    items = {}
    for item in snapshot["items"]:
        if (
            not isinstance(item, dict)
            or type(item.get("simfile_id")) is not int
            or item["simfile_id"] in items
        ):
            raise ValueError("invalid prediction membership")
        items[item["simfile_id"]] = dict(
            item,
            snapshot_descriptor=snapshot.get("backend_descriptor_sha256"),
            snapshot_view=snapshot.get("input_view_id"),
        )
    return sha256_hex(body), items


def _overlay(item, root, views):
    path = item.get("prediction_path")
    if not isinstance(path, str):
        raise ValueError("absent prediction")
    artifact = read_prediction_artifact(read_input_view_artifact(root.resolve(), path))
    audio = artifact.prediction.audio
    if (
        not prediction_artifact_matches_run_row(
            artifact, item, expected_input_view_id=item.get("snapshot_view")
        )
        or artifact.prediction.descriptor.sha256 != item.get("snapshot_descriptor")
        or item.get("execution_disposition") not in ("inferred", "resumed")
        or not any(replace(audio, path=view.path) == view for view in views)
    ):
        raise ValueError("prediction digest or audio identity mismatch")
    return dict(
        sha256=artifact.artifact_sha256,
        view=audio.input_view_id,
        model=artifact.prediction.descriptor.payload["model_id"],
        events=[
            [round(e.time_sec * 1000), e.canonical_class]
            for e in prediction_to_benchmark_events(artifact)
        ],
    )


def _inspect(row, source_row, mapping, cache_dir, private, stems, items, prediction_root):
    sid = row["simfile_id"]
    if mapping is None:
        row["unavailable"].append("reference_events")
    else:
        events = reference_to_benchmark_events(str(sid), mapping.common_events)
        row["classes"] = dict(Counter(e.canonical_class for e in events))
    try:
        source = resolve_source_audio(
            source_row, cache_dir, source_audio_content_hash=row["source_sha256"]
        )
    except (OSError, ValueError, RuntimeError):
        row["unavailable"].append("source_missing_or_unverified")
        return
    if mapping is None:
        row["duration_ms"] = round(source.duration_sec * 1000)
        return
    try:
        mix = materialize_full_mix_audio(
            source,
            private / f"{sid}.wav",
            input_root=private,
            input_view_id=FULL_MIX_INPUT_VIEW_ID,
            max_input_audio_frames=None,
        )
        samples, rate = sf.read(mix.path, dtype="float32")
    except (RuntimeError, ValueError):
        row["unavailable"].append("source_decode_failed")
        return
    row.update(inspect_source(samples, rate, events), mix_sha256=mix.input_audio_sha256)
    views = [mix]
    if stems:
        prepared = next((r for r in stems.rows if r.simfile_id == sid), None)
        try:
            if not prepared:
                raise ValueError("absent stem")
            stem = pilot.materialize_prepared_audio(
                stems,
                prepared,
                source,
                private / f"{sid}-stem.wav",
                cache_dir=cache_dir,
                max_input_audio_frames=None,
            )
            views.append(stem)
            row.update(stem_sha256=stem.input_audio_sha256, stem_view=stem.input_view_id)
        except (ValueError, OSError):
            row["unavailable"].append("stem_missing_or_unverified")
    if items is not None:
        try:
            row["prediction"] = _overlay(items.get(sid, {}), prediction_root, views)
        except (ValueError, OSError):
            row["unavailable"].append("prediction_missing_or_unverified")


def coverage(rows):
    """Allowlist aggregate fields. Class duration counts recordings containing each class."""
    groups = {
        k: {} for k in ("disposition", "density", "class", "timing", "unavailable", "proposal")
    }

    def tally(row, group, key, events=0):
        stats = groups[group].setdefault(
            key, dict(songs=0, duration_ms=0, unknown_duration=0, events=0)
        )
        stats["songs"] += 1
        stats["duration_ms"] += row.get("duration_ms", 0)
        stats["unknown_duration"] += int("duration_ms" not in row)
        stats["events"] += events

    for row in rows:
        tally(row, "disposition", row["disposition"])
        tally(row, "density", row["density_band"])
        tally(row, "timing", row.get("timing", {}).get("state", "unavailable"))
        for name, count in row.get("classes", {}).items():
            tally(row, "class", name, count)
        for code in row["unavailable"]:
            tally(row, "unavailable", code)
        for proposal in row.get("proposals", []):
            tally(row, "proposal", proposal["reason"])
    return dict(
        schema="crux.chart-fidelity/v1",
        scope_sha256=pilot.SCOPE_SHA256,
        reference_manifest_sha256=pilot.REFERENCE_MANIFEST_SHA256,
        timing_manifest_sha256=pilot.TIMING_MANIFEST_SHA256,
        candidates=len(rows),
        measured=sum("timing" in r for r in rows),
        listening_review="pending",
        coverage=groups,
    )


def run_audit(
    *,
    scope: Path,
    reference_manifest: Path,
    timing_manifest: Path,
    cache_dir: Path,
    output_root: Path,
    stem_manifest: Path | None = None,
    prediction_snapshot: Path | None = None,
    prediction_root: Path | None = None,
):
    rows, refs, mappings = _freeze(scope, reference_manifest, timing_manifest)
    if bool(prediction_snapshot) != bool(prediction_root):
        raise ValueError("supply both prediction snapshot and prediction root")
    stems = pilot.load_prepared_input_manifest(stem_manifest) if stem_manifest else None
    if stems and stems.input_view_id == FULL_MIX_INPUT_VIEW_ID:
        raise ValueError("expected a prepared drum stem")
    digest, items = _load_snapshot(prediction_snapshot) if prediction_snapshot else (None, None)
    output_root.mkdir(parents=True, exist_ok=False, mode=0o700)
    private = output_root / "private"
    private.mkdir(mode=0o700)
    for row in rows:
        sid = row["simfile_id"]
        _inspect(
            row,
            refs[sid].source_row,
            mappings.get(sid),
            cache_dir,
            private,
            stems,
            items,
            prediction_root,
        )
    summary = coverage(rows)
    audit = dict(
        summary,
        rows=rows,
        prediction_snapshot_sha256=digest,
        stem_manifest_sha256=stems.sha256 if stems else None,
    )
    for path, body in ((private / "audit.json", audit), (output_root / "summary.json", summary)):
        path.write_text(json.dumps(body, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    template = Path(__file__).with_name("fidelity_report.html").read_text(encoding="utf-8")
    data = json.dumps(audit, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    (private / "index.html").write_text(template.replace("__AUDIT__", data), encoding="utf-8")
    return summary
