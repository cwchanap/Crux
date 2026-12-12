"""Score frozen artifacts against independently derived, complete references."""

from collections import defaultdict
from dataclasses import replace

from src.benchmark.backend_identity import MUSCRIPTOR_BACKEND_ID, OAF_BACKEND_ID
from src.benchmark.clean_excerpts import CONTEXT_MS, spans
from src.benchmark.cohort_scoring import SongScore, class_scores, cohort_aggregates
from src.benchmark.input_view import FULL_MIX_INPUT_VIEW_ID
from src.benchmark.models import BenchmarkEvent, ScoreSummary
from src.benchmark.prediction_artifact import read_prediction_artifact
from src.benchmark.recording_groups import check_holdout, read_control
from src.benchmark.scorer_input import prediction_to_benchmark_events
from src.benchmark.scoring import ScoreResult, score_events
from src.benchmark.taxonomy import MUSCRIPTOR_PREDICTION_MAP_ID, OAF_PREDICTION_MAP_ID

MAPS = {OAF_BACKEND_ID: OAF_PREDICTION_MAP_ID, MUSCRIPTOR_BACKEND_ID: MUSCRIPTOR_PREDICTION_MAP_ID}


def _read_predictions(row, backend, content, view):
    artifact = read_prediction_artifact(content)
    prediction = artifact.prediction
    audio = prediction.audio
    if (
        prediction.descriptor.payload["backend_id"] != backend
        or audio.source_audio_id != row.source_id
        or audio.source_audio_sha256 != row.source_sha256
        or audio.input_view_id != view
        or not any(v.view == view and v.sha256 == audio.input_audio_sha256 for v in row.views)
        or any(e.prediction_map_version != MAPS[backend] for e in prediction.events)
    ):
        raise ValueError("prediction identity mismatch")
    return artifact, prediction_to_benchmark_events(artifact)


def _owned_outcomes(group, cores, labels, predictions, tolerance_ms):
    """Match once per context union. Only a reference can own a matched prediction."""
    counts = {
        c.example_id: dict(example_id=c.example_id, tp=0, fp=0, fn=0, prediction_ids=[])
        for c in cores
    }
    matches, missing, extra = [], [], []
    used = set()

    def owner(t):
        return next(
            (
                counts[c.example_id]
                for c in cores
                if c.core_start_ms / 1000 <= t < c.core_end_ms / 1000
            ),
            None,
        )

    def count_prediction(row, kind, event):
        index = event.metadata["index"]
        if index in used:
            raise ValueError("prediction counted twice")
        used.add(index)
        row[kind] += 1
        row["prediction_ids"].append(index)

    for start, end in spans(cores):
        refs = [
            BenchmarkEvent(group, e.ms / 1000, e.drum, "derived_reference")
            for e in labels
            if start <= e.ms < end
        ]
        preds = [
            replace(p, metadata={"index": i})
            for i, p in enumerate(predictions)
            if start / 1000 <= p.time_sec < end / 1000
        ]
        result = score_events(refs, preds, tolerance_ms / 1000)
        for pair in result.matches:
            if row := owner(pair.ground_truth.time_sec):
                count_prediction(row, "tp", pair.prediction)
                matches.append(pair)
        for e in result.unmatched_ground_truth:
            if row := owner(e.time_sec):
                row["fn"] += 1
                missing.append(e)
        for e in result.unmatched_predictions:
            if row := owner(e.time_sec):
                count_prediction(row, "fp", e)
                extra.append(e)
    summary = ScoreSummary(len(matches), len(extra), len(missing))
    scored = ScoreResult(summary, matches, missing, extra)
    song = SongScore(
        group,
        tolerance_ms,
        "raw",
        summary,
        (len(matches) + len(extra)) / (len(matches) + len(missing)),
        class_scores(scored),
        (),
    )
    return song, list(counts.values())


def _score(release, by_source, backend, inputs, view, tolerance_ms):
    songs, cores = [], []
    digests = {}
    descriptors = set()
    for recording in release.manifest.recordings:
        source = recording.source_sha256
        if source not in by_source:
            continue
        artifact, predictions = _read_predictions(recording, backend, inputs[source], view)
        descriptors.add(artifact.prediction.descriptor.sha256)
        digests[source] = artifact.artifact_sha256
        song, results = _owned_outcomes(
            recording.recording_group_id,
            by_source[source],
            release.events[source],
            predictions,
            tolerance_ms,
        )
        songs.append(song)
        cores.extend(results)
    if len(descriptors) != 1:
        raise ValueError("mixed model versions")
    raw = next(a for a in cohort_aggregates(tuple(songs), (tolerance_ms,)) if a.mode == "raw")
    s = raw.event_micro
    return dict(
        tp=s.true_positives,
        fp=s.false_positives,
        fn=s.false_negatives,
        micro_f1=s.f1,
        macro_f1=raw.song_macro_f1,
        recordings=len(songs),
        cores=cores,
        artifacts=digests,
        descriptor=descriptors.pop(),
    )


def compare(
    release,
    control_path,
    models,
    *,
    split="development",
    view=FULL_MIX_INPUT_VIEW_ID,
    tolerance_ms=100,
):
    """Score one common, raw configuration. No inference or held-out scoring here."""
    if (
        split not in ("development", "validation")
        or type(tolerance_ms) is not int
        or not 0 < tolerance_ms <= CONTEXT_MS
    ):
        raise ValueError("unsupported split or tolerance")
    frozen = release.manifest.control.pilot()
    check = check_holdout(control_path, frozen)
    current, revision = read_control(control_path)
    if revision != check["revision"]:
        raise ValueError("allocation changed during check")
    receipt = dict(
        release_id=release.release_id,
        holdout=check,
        split=split,
        view=view,
        tolerance_ms=tolerance_ms,
        historical_comparison="fixed30 authored chart agreement (separate)",
        inference_groups=[],
        scored_groups=[],
        models={},
        outcome="insufficient_clean_data",
    )
    by_source = defaultdict(list)
    for example in release.examples(split, "benchmark"):
        key = example.recording_group_id
        if (
            current.group(example.source_sha256) != key
            or key not in current.groups
            or current.groups[key].split != split
        ):
            return dict(receipt, outcome="allocation_conflict")
        by_source[example.source_sha256].append(example)
    if not by_source:
        return receipt
    groups = {rows[0].recording_group_id for rows in by_source.values()}
    if len(groups) != len(by_source):
        raise ValueError("select a single source encoding per recording")
    if models.keys() != MAPS.keys() or any(
        inputs.keys() != by_source.keys() for inputs in models.values()
    ):
        raise ValueError("both models must cover exactly the same recordings")
    results = {
        name: _score(release, by_source, name, inputs, view, tolerance_ms)
        for name, inputs in models.items()
    }
    return dict(receipt, outcome="scored", scored_groups=sorted(groups), models=results)
