"""Check old and corrected fixtures, then replay the frozen fixed30 comparator."""

import argparse
from pathlib import Path

from src.benchmark.artifact_io import read_regular_file_no_follow
from src.benchmark.backend_identity import canonical_json_bytes, sha256_hex, strict_json_loads
from src.benchmark.cohort_scoring import score_cohort
from src.benchmark.hub_dataset import DatasetPin, fetch
from src.benchmark.hub_reports import (
    HubReportReceipt,
    _stage_report_bundle,
    verify_report,
)
from src.benchmark.input_view import FULL_MIX_INPUT_VIEW_ID as MIX
from src.benchmark.input_view import HTDEMUCS_INPUT_VIEW_ID as STEM
from src.benchmark.muscriptor_comparison import parse_run_snapshot
from src.benchmark.muscriptor_corpus_run import build_muscriptor_cohort_from_snapshot
from src.benchmark.recording_groups import CONTROL, read_control
from src.benchmark.reference_set import map_reference_events
from src.benchmark.reference_timing import read_reference_events
from src.benchmark.reports import write_cohort_reports
from src.benchmark.stem_pilot_inputs import RANKED_SIMFILE_IDS

RUN = "muscriptor-9949dc6fe2638b62"
RUN_HASH = "1ad1f847323b30515ce4f972c275b8a8fe718461d95542fe72d90f1347cf3b44"


def replay(selection, model, reports, control_path=CONTROL):
    """Use untouched model outputs and only the restored development chart references."""
    use = selection.identity
    if (use.split, use.role, use.view) != ("development", "chart", STEM) or len(
        selection.recordings
    ) != 30:
        raise ValueError("expected the full fixed30 development chart view")
    control, revision = read_control(control_path)
    mappings = {}
    records = {}
    for row in selection.recordings:
        group = control.group(row.source_sha256)
        if group != row.recording_group_id or control.groups[group].split != "development":
            raise ValueError("current recording allocation disagrees with development")
        data = read_regular_file_no_follow(selection.release.root / "originals" / row.events_sha256)
        if sha256_hex(data) != row.events_sha256:
            raise ValueError("native timing changed after restore")
        events = read_reference_events(data)
        sid = events[0].simfile_id
        mappings[sid] = map_reference_events(events)
        records[sid] = row
    if set(records) != set(RANKED_SIMFILE_IDS):
        raise ValueError("fixed30 membership changed")
    snapshot = read_regular_file_no_follow(model / "runs" / RUN / "run.json")
    if sha256_hex(snapshot) != RUN_HASH:
        raise ValueError("unexpected model snapshot")
    run, _ = parse_run_snapshot(snapshot)
    for item in run["items"]:
        row = records[item["simfile_id"]]
        if (
            item["source_audio_content_hash"],
            item["selected_chart_content_hash"],
            item["input_audio_sha256"],
        ) != (row.source_sha256, row.chart_sha256, row.views[0].sha256):
            raise ValueError("frozen prediction and restored inputs disagree")
    identity, items = build_muscriptor_cohort_from_snapshot(
        run, mappings=mappings, output_dir=model
    )
    if len(items) != 30 or any(x.status != "success" for x in items):
        raise ValueError("incomplete fixed30 predictions")
    scored = score_cohort(identity, items)
    write_cohort_reports(scored, reports)
    summary = read(reports / "summary.json")
    raw = next(
        a["event_micro"]
        for a in summary["aggregates"]
        if a["mode"] == "raw" and a["tolerance_ms"] == 50
    )
    return dict(
        role="fixed30 authored chart agreement",
        population=summary["population"],
        raw_50ms_f1=raw["f1"],
        control_sha256=revision,
        inference_groups=0,
        test_groups=0,
    )


def read(path):
    return strict_json_loads(path.read_bytes())


def verify(inputs, out, model):
    out.mkdir(parents=True, exist_ok=True)
    fixtures = []
    for n, expected in [(1, "kick"), (2, "snare")]:
        pin = DatasetPin.model_validate(read(inputs / f"pin{n}.json"))
        train = fetch(pin, out / f"train{n}", split="train", view=MIX, role="training")
        (clip,) = train.examples
        dest = train.release.materialize(clip.example_id, out / f"clip{n}", view=MIX)
        (hit,) = read(dest / "labels.json")
        if hit["drum"] != expected or not (dest / "audio.wav").is_file():
            raise ValueError("the controlled label or training clip changed")
        chart = fetch(pin, out / f"development{n}", split="development", view=MIX, role="chart")
        receipt = HubReportReceipt(**read(inputs / f"report{n}.json"))
        restored = verify_report(receipt)
        if not chart.identity.fields().items() <= restored.identity.items():
            raise ValueError("fixture publication belongs to a different dataset")
        fixtures.append(
            dict(
                pin=pin.model_dump(),
                training=train.receipt(),
                label=expected,
                report=receipt.commit_sha,
                path=receipt.path,
                files_sha256=sha256_hex(canonical_json_bytes(receipt.files)),
            )
        )
    if (
        fixtures[0]["path"] == fixtures[1]["path"]
        or fixtures[0]["files_sha256"] != fixtures[1]["files_sha256"]
    ):
        raise ValueError("identical experiment payloads require separate publication identities")
    pin = DatasetPin.model_validate(read(inputs / "real-pin.json"))
    train = fetch(pin, out / "train", split="train", view=MIX, role="training")
    if train.examples:
        raise ValueError("expected the first unverified release to have an empty training split")
    chart = fetch(pin, out / "chart", split="development", view=STEM, role="chart")
    for row in chart.recordings:
        if (out / "chart" / "audio" / (row.views[0].sha256 + ".wav")).stat().st_size <= 44:
            raise ValueError("missing restored stem")
    if chart.release.examples("development", "benchmark"):
        raise ValueError("expected unverified data")
    result = replay(chart, model, out / "reports")
    # Only after checking every scored input, bind the replay to the staged bytes.
    bundle = _stage_report_bundle(
        out / "reports", kind="cohort", scope="pilot", dataset=chart.identity
    )
    (out / "dataset-use.json").write_bytes(chart.identity.content())
    evidence = dict(
        fixtures=fixtures,
        training=train.receipt(),
        development=chart.receipt(),
        scoring=result,
        report_fingerprint=bundle.fingerprint,
    )
    (out / "verified.json").write_bytes(canonical_json_bytes(evidence, trailing_newline=True))
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    print(verify(args.inputs, args.output, args.model)["scoring"])
