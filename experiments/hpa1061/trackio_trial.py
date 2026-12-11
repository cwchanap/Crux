# /// script
# requires-python = ">=3.12"
# dependencies = ["trackio==0.47.0"]
# ///
"""Exercise local Trackio with verified Crux reports and a tiny training curve."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

PROJECT = "crux-hpa1061"
REPEAT_PROJECT = f"{PROJECT}-repeat"
REPORT_KINDS = ("synthetic", "cohort", "paired-summary")
CURVE = (0.75, 0.5, 0.25)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def load_report(directory, kind):
    receipt = json.loads((directory / "receipt.json").read_bytes())
    require(receipt["kind"] == kind, f"Expected a {kind} receipt in {directory}")
    for name, digest in receipt["files"].items():
        require(
            bool(name) and name not in {".", ".."} and Path(name).name == name,
            f"Invalid artifact filename {name!r}",
        )
        path = directory / name
        require(
            path.stat().st_size == digest["size_bytes"] and sha256(path) == digest["sha256"],
            f"Receipt mismatch for {path}",
        )
    config = {
        key: receipt[key]
        for key in ("publication_version", "kind", "scope", "identity", "provenance", "fingerprint")
    }
    paired = kind == "paired-summary"
    filename = "stem-pilot-summary.json" if paired else "summary.json"
    require(filename in receipt["files"], f"{filename} missing from {kind} receipt")
    summary_path = directory / filename
    summary = json.loads(summary_path.read_bytes())
    if paired:
        counts = {
            name.removesuffix(".pairing.pairable_success_intersection"): value
            for name, value in summary["metrics"].items()
            if name.endswith(".pairing.pairable_success_intersection")
        }
        rows = [
            {
                "comparison": pair,
                "paired_count": count,
                "raw_50ms_delta_f1": summary["metrics"][f"{pair}.primary.delta.f1"],
            }
            for pair, count in sorted(counts.items())
        ]
        metrics = {f"{pair}.paired_count": count for pair, count in counts.items()}
        metrics.update(
            {f"{row['comparison']}.raw_50ms_delta_f1": row["raw_50ms_delta_f1"] for row in rows}
        )
    else:
        rows = [
            {
                "tolerance_ms": event["tolerance_ms"],
                "mode": event["mode"],
                "songs": event["successful_song_count"],
                "micro_f1": event["event_micro"]["f1"],
            }
            for event in summary["aggregates"]
        ]
        primary = next(
            (row for row in rows if row["tolerance_ms"] == 50 and row["mode"] == "raw"), None
        )
        metrics = {key: val for key, val in summary["population"].items() if key.endswith("_count")}
        if primary is not None and primary["micro_f1"] is not None:
            metrics["raw_50ms_micro_f1"] = primary["micro_f1"]
    require(bool(rows), f"{kind} table is empty")
    return config, metrics, rows, summary_path


def init_run(project, name, config=None, resume="never"):
    import trackio

    return trackio.init(
        project=project,
        name=name,
        config=config,
        resume=resume,
        embed=False,
        auto_log_cpu=False,
        auto_log_gpu=False,
        capture_console=False,
    )


def log_report(project, kind, report, *, resume="never"):
    import trackio

    config, metrics, rows, artifact_path = report
    run = init_run(project, kind, config, resume)
    try:
        run.log({**metrics, "report_table": trackio.Table(data=rows)}, step=0)
        artifact = run.log_artifact(artifact_path, name=kind, type="crux-report")
        return {"id": run.id, "artifact_version": artifact.version}
    finally:
        run.finish()


def write_trial(reports, output):
    results = {kind: log_report(PROJECT, kind, report) for kind, report in reports.items()}
    curve_path = output / "training-curve.csv"
    with curve_path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows([("step", "loss"), *enumerate(CURVE)])
    run = init_run(PROJECT, "training-curve", {"curve_sha256": sha256(curve_path)})
    try:
        for step, loss in enumerate(CURVE):
            run.log({"loss": loss}, step=step)
        artifact = run.log_artifact(curve_path, name="training-curve", type="fixture")
        results["training-curve"] = {"id": run.id, "artifact_version": artifact.version}
    finally:
        run.finish()

    cohort = reports["cohort"]
    repeat = {
        "first": log_report(REPEAT_PROJECT, "cohort", cohort),
        "same_name_same_bytes": log_report(REPEAT_PROJECT, "cohort", cohort, resume="allow"),
    }
    config, metrics, rows, summary_path = cohort
    changed_path = output / "resume-conflict" / summary_path.name
    changed_path.parent.mkdir()
    changed_path.write_bytes(summary_path.read_bytes() + b"\n")
    changed_report = ({**config, "fingerprint": "0" * 64}, metrics, rows, changed_path)
    repeat["same_name_changed_fingerprint"] = log_report(
        REPEAT_PROJECT, "cohort", changed_report, resume="allow"
    )
    repeat["same_name_without_resume"] = log_report(REPEAT_PROJECT, "cohort", cohort)
    (output / "written.json").write_text(
        json.dumps({"runs": results, "repeat": repeat}) + "\n", encoding="utf-8"
    )


def readback_trial(reports, output):
    import trackio
    from trackio.sqlite_storage import SQLiteStorage

    written = json.loads((output / "written.json").read_bytes())
    runs = {run.name: run for run in trackio.Api().runs(PROJECT)}
    require(set(runs) == set(written["runs"]), "Trackio run names differ after restart")
    expected = {}
    for kind, (config, metrics, rows, artifact_path) in reports.items():
        expected[kind] = (
            config,
            {key: [(0, value)] for key, value in metrics.items()}
            | {"report_table": [(0, {"_type": "trackio.table", "_value": rows})]},
            artifact_path,
        )
    curve = output / "training-curve.csv"
    expected["training-curve"] = (
        {"curve_sha256": sha256(curve)},
        {"loss": list(enumerate(CURVE))},
        curve,
    )

    reader = init_run(PROJECT, "artifact-readback")
    try:
        for kind, (config, metrics, path) in expected.items():
            record = written["runs"][kind]
            run = runs[kind]
            require(run.id == record["id"], f"Trackio run ID mismatch for {kind}")
            require(
                all(run.config.get(key) == value for key, value in config.items()),
                f"Trackio config mismatch for {kind}",
            )
            snapshot = SQLiteStorage.get_snapshot(PROJECT, run_id=run.id)
            points = {
                name: [(row["step"], row["value"]) for row in values]
                for name, values in snapshot.items()
            }
            require(points == metrics, f"Trackio metric or table mismatch for {kind}")
            artifact = reader.use_artifact(f"{kind}:{record['artifact_version']}")
            restored = Path(artifact.download(output / "restored" / kind)) / path.name
            require(sha256(restored) == sha256(path), f"Trackio artifact mismatch for {kind}")
            record.update(
                artifact_sha256=sha256(restored),
                config=config,
                scalar_series={
                    name: values for name, values in points.items() if name != "report_table"
                },
                table_rows=len(points["report_table"][0][1]["_value"])
                if "report_table" in points
                else 0,
            )
    finally:
        reader.finish()

    repeat = written["repeat"]
    repeated_id = repeat["first"]["id"]
    run = next(run for run in trackio.Api().runs(REPEAT_PROJECT) if run.id == repeated_id)
    snapshot = SQLiteStorage.get_snapshot(REPEAT_PROJECT, run_id=repeated_id)
    repeat.update(
        same_bytes_reused_run=repeat["same_name_same_bytes"]["id"] == repeated_id,
        same_bytes_reused_artifact_version=(
            repeat["same_name_same_bytes"]["artifact_version"]
            == repeat["first"]["artifact_version"]
        ),
        report_table_steps=[row["step"] for row in snapshot["report_table"]],
        changed_fingerprint_reused_run=repeat["same_name_changed_fingerprint"]["id"] == repeated_id,
        changed_bytes_created_artifact_version=(
            repeat["same_name_changed_fingerprint"]["artifact_version"]
            != repeat["first"]["artifact_version"]
        ),
        fingerprint_after_resume=run.config["fingerprint"],
        no_resume_created_distinct_run=repeat["same_name_without_resume"]["id"] != repeated_id,
    )
    written.update(
        trackio=trackio.__version__, python=platform.python_version(), fresh_readback=True
    )
    (output / "trackio-results.json").write_text(
        json.dumps(written, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundles", type=Path, required=True, help="Directories with Hub receipts")
    parser.add_argument("--output-dir", type=Path, required=True, help="New local output directory")
    parser.add_argument("--phase", choices=("write", "readback"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.phase is None:
        output.mkdir(mode=0o700, parents=True, exist_ok=False)
        env = dict(
            PATH=os.defpath,
            TRACKIO_DIR=str(output / "trackio"),
            HF_HOME=str(output / "hf-home"),
            HF_HUB_OFFLINE="1",
        )
        for phase in ("write", "readback"):
            subprocess.run(
                [sys.executable, __file__, *sys.argv[1:], "--phase", phase], env=env, check=True
            )
        print(output / "trackio-results.json")
        return
    require(
        os.environ.get("TRACKIO_DIR") == str(output / "trackio")
        and os.environ.get("HF_HUB_OFFLINE") == "1",
        "Run the trial without selecting an internal phase",
    )
    require(version("trackio") == "0.47.0", "Install Trackio 0.47.0 in a separate environment")
    reports = {kind: load_report(args.bundles / kind, kind) for kind in REPORT_KINDS}
    action = write_trial if args.phase == "write" else readback_trial
    action(reports, output)


if __name__ == "__main__":
    main()
