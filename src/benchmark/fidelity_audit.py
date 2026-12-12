"""Audit the immutable fixed30 population without writing to any benchmark inputs."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import soundfile as sf

from src.benchmark import stem_pilot_inputs as pilot
from src.benchmark.artifact_io import read_regular_file_no_follow
from src.benchmark.backend_identity import canonical_json_bytes, sha256_hex
from src.benchmark.chart_fidelity import inspect_source
from src.benchmark.corpus_cache import resolve_source_audio
from src.benchmark.input_view import (
    FULL_MIX_INPUT_VIEW_ID,
    materialize_full_mix_audio,
    read_input_view_artifact,
)
from src.benchmark.muscriptor_comparison import parse_run_snapshot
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


def _load_snapshot(path, stems=None):
    body = read_regular_file_no_follow(path)
    snapshot, identity = parse_run_snapshot(body)
    descriptor = snapshot.get("backend_descriptor_sha256")
    if (
        identity.reference_manifest_sha256 != pilot.REFERENCE_MANIFEST_SHA256
        or identity.reference_timing_manifest_sha256 != pilot.TIMING_MANIFEST_SHA256
        or sha256_hex(canonical_json_bytes(snapshot["backend_descriptor"])) != descriptor
    ):
        raise ValueError("prediction snapshot lineage mismatch")
    if identity.input_view_id != FULL_MIX_INPUT_VIEW_ID and (
        stems is None
        or identity.input_view_id != stems.input_view_id
        or snapshot.get("prepared_input_manifest_sha256") != stems.sha256
        or identity.inference_config.get("separator_lock_sha256") != stems.separator_lock_sha256
    ):
        raise ValueError("prediction snapshot does not match prepared stem inputs")
    items = {
        item["simfile_id"]: dict(
            item,
            snapshot_descriptor=descriptor,
            snapshot_view=identity.input_view_id,
            snapshot_map=identity.prediction_map_version,
        )
        for item in snapshot["items"]
    }
    return sha256_hex(body), items


def _overlay(item, root, views):
    path = item.get("prediction_path")
    if not isinstance(path, str):
        raise ValueError("absent prediction")
    artifact = read_prediction_artifact(read_input_view_artifact(root, path))
    audio = artifact.prediction.audio
    if (
        not prediction_artifact_matches_run_row(
            artifact, item, expected_input_view_id=item.get("snapshot_view")
        )
        or artifact.prediction.descriptor.sha256 != item.get("snapshot_descriptor")
        or any(e.prediction_map_version != item["snapshot_map"] for e in artifact.prediction.events)
        or item.get("source_audio_content_hash") != audio.source_audio_sha256
        or item.get("source_audio_key") != audio.source_audio_id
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
    row["duration_ms"] = round(source.duration_sec * 1000)
    if mapping is None:
        return
    mix_path = private / f"{sid}.wav"

    def discard_mix(reason):
        row["unavailable"].append(reason)
        try:
            mix_path.unlink(missing_ok=True)
        except OSError:
            row["unavailable"].append("mix_cleanup_failed")

    try:
        mix = materialize_full_mix_audio(
            source,
            mix_path,
            input_root=private,
            input_view_id=FULL_MIX_INPUT_VIEW_ID,
            max_input_audio_frames=None,
        )
        samples, rate = sf.read(mix.path, dtype="float32")
    except (OSError, RuntimeError, ValueError, sf.SoundFileError):
        discard_mix("source_decode_failed")
        return
    try:
        findings = inspect_source(samples, rate, events)
    except ValueError:
        discard_mix("source_analysis_failed")
        return
    row.update(findings, mix_sha256=mix.input_audio_sha256)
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
        except (OSError, RuntimeError, ValueError):
            row["unavailable"].append("stem_missing_or_unverified")
    if items is not None:
        try:
            item = items.get(sid, {})
            if (
                item.get("selected_chart_content_hash") != row["chart_sha256"]
                or item.get("selected_chart_key") != source_row["selected_chart_key"]
            ):
                raise ValueError("prediction chart identity mismatch")
            row["prediction"] = _overlay(item, prediction_root, views)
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

    comparison = {
        name: dict(windows=0, duration_ms=0, attacks=0) for name in ("compared", "skipped")
    }
    for row in rows:
        for window in row.get("timing", {}).get("windows", []):
            counts = comparison["compared" if window["compare_hits"] else "skipped"]
            counts["windows"] += 1
            counts["duration_ms"] += window["end_ms"] - window["start_ms"]
            comparison["compared"]["attacks"] += window["compared_hits"]
            comparison["skipped"]["attacks"] += window["hits"] - window["compared_hits"]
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
        hit_comparison=comparison,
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
    # Optional evidence can fail independently of the source-only audit. Never use
    # partial overlays from an invalid envelope or a different prepared view.
    stems = None
    if stem_manifest:
        try:
            prepared = pilot.load_prepared_input_manifest(stem_manifest)
            if prepared.input_view_id != FULL_MIX_INPUT_VIEW_ID:
                stems = prepared
        except (OSError, ValueError):
            stems = None
        if stems is None:
            for row in rows:
                row["unavailable"].append("stem_missing_or_unverified")
    digest, items = None, None
    if prediction_snapshot:
        try:
            prediction_root = prediction_root.resolve(strict=True)
            if not prediction_root.is_dir():
                raise ValueError("expected prediction directory")
            digest, items = _load_snapshot(prediction_snapshot, stems)
        except (OSError, ValueError, RuntimeError):
            for row in rows:
                row["unavailable"].append("prediction_missing_or_unverified")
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
