"""Run the bounded HPA-1061 report trial against a pre-created private Hub Dataset."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from html import escape
from pathlib import Path

from experiments.hpa1061.report_fixture import SYNTHETIC_COHORT_ID, write_synthetic_report
from src.benchmark.backend_identity import canonical_json_bytes, strict_json_loads
from src.benchmark.hub_reports import (
    REPORT_KINDS,
    HubReportConflict,
    HubReportReceipt,
    ReportBundle,
    build_report_bundle,
    publish_report,
    verify_report,
)
from src.benchmark.stem_pilot_mlflow import PAIRS


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _provenance(path: Path | None) -> dict[str, str] | None:
    return strict_json_loads(path.read_bytes()) if path is not None else None


def _cohort_row(bundle: ReportBundle) -> tuple[dict, str, str]:
    summary = strict_json_loads(bundle.files["summary.json"])
    raw = next(
        (
            row["event_micro"]["f1"]
            for row in summary["aggregates"]
            if (row["mode"], row["tolerance_ms"]) == ("raw", 50)
        ),
        None,
    )
    return (
        summary["population"],
        str(summary["identity"]["cohort_id"]),
        ("N/A" if raw is None else str(raw)),
    )


def _meter(value: object) -> str:
    if value is None:
        return "Undefined"
    score = escape(str(value))
    return f'<meter min="0" max="1" value="{score}" aria-label="F1 {score}"></meter> {score}'


def _review(bundles: dict[str, ReportBundle], *, source: str) -> str:
    cohort_rows = []
    for kind in ("synthetic", "cohort"):
        population, cohort_id, raw = _cohort_row(bundles[kind])
        values = [
            cohort_id,
            population["total_count"],
            population["success_count"],
            population["failed_count"],
            population["skipped_count"],
            population["quarantined_count"],
            raw,
        ]
        cohort_rows.append("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in values) + "</tr>")

    pair_rows = []
    paired_files = bundles["paired-summary"].files
    for left, right in PAIRS:
        pair = strict_json_loads(paired_files[f"{left}_vs_{right}__summary.json"])
        primary = pair["primary"]
        pair_rows.append(
            f"<tr><td>{escape(left)} vs {escape(right)}</td>"
            f"<td>{primary['pairable_song_count']}</td>"
            f"<td>{_meter(primary[left]['f1'])}</td><td>{_meter(primary[right]['f1'])}</td>"
            f"<td>{escape(str(primary['delta']['f1']))}</td></tr>"
        )

    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Crux report publication trial</title>
<style>
body {{ font: 16px/1.45 system-ui, sans-serif; color: #192333; margin: 2rem auto;
       max-width: 72rem; padding: 0 1rem; }}
h1, h2 {{ line-height: 1.2; }}
table {{ border-collapse: collapse; width: 100%; font-size: .93rem; margin-bottom: 2rem; }}
th, td {{ border-bottom: 1px solid #d4dce8; padding: .55rem .72rem; text-align: left; }}
th {{ background: #eef3fa; }}
meter {{ inline-size: 5rem; accent-color: #12655e; }}
</style>
<h1>Crux report publication trial</h1>
<p>{escape(source)}</p>
<h2>Cohort reports</h2>
<table><thead><tr><th>Cohort</th><th>Total</th><th>Succeeded</th><th>Failed</th>
<th>Skipped</th><th>Quarantined</th><th>Raw 50 ms F1</th></tr></thead>
<tbody>{"".join(cohort_rows)}</tbody></table>
<h2>Paired raw 50 ms event-micro F1</h2>
<p>Each comparison uses its own shared successful-song population. Delta is right minus left.</p>
<table><thead><tr><th>Comparison</th><th>Paired songs</th><th>Left F1</th>
<th>Right F1</th><th>Delta</th></tr></thead>
<tbody>{"".join(pair_rows)}</tbody></table>
</html>
"""


def _prepare(args: argparse.Namespace) -> tuple[dict[str, ReportBundle], ReportBundle]:
    root = args.evidence_dir
    root.mkdir(mode=0o700, parents=True)
    synthetic_dir = root / "source-fixture"
    write_synthetic_report(synthetic_dir)
    synthetic = build_report_bundle(synthetic_dir, kind="synthetic", scope="pilot")
    cohort = build_report_bundle(
        args.cohort, kind="cohort", scope="broad", provenance=_provenance(args.cohort_provenance)
    )
    paired = build_report_bundle(
        args.paired_summary,
        kind="paired-summary",
        scope="pilot",
        provenance=_provenance(args.paired_provenance),
    )

    different_scope = build_report_bundle(synthetic_dir, kind="synthetic", scope="reviewed")
    different_kind = build_report_bundle(synthetic_dir, kind="cohort", scope="pilot")
    variant_dir = root / "source-variant"
    write_synthetic_report(variant_dir, cohort_id=f"{SYNTHETIC_COHORT_ID}-alternate")
    different_identity = build_report_bundle(variant_dir, kind="synthetic", scope="pilot")
    _require(
        len(
            {item.path for item in (synthetic, different_scope, different_kind, different_identity)}
        )
        == 4,
        "different scope, report kind, or experiment identity shares the original path",
    )

    write_synthetic_report(variant_dir, prediction_time=0.85)
    conflict = build_report_bundle(variant_dir, kind="synthetic", scope="pilot")
    _require(conflict.path == synthetic.path, "changed evidence changed publication identity")
    _require(conflict.fingerprint != synthetic.fingerprint, "variant evidence did not change bytes")

    bundles = {"synthetic": synthetic, "cohort": cohort, "paired-summary": paired}
    for kind, bundle in bundles.items():
        destination = root / kind
        destination.mkdir()
        for name, contents in bundle.files.items():
            (destination / name).write_bytes(contents)
        (destination / "receipt.json").write_bytes(bundle.manifest_bytes)
    (root / "review.html").write_text(
        _review(bundles, source="Validated from local, canonical source reports."), encoding="utf-8"
    )
    return bundles, conflict


def _download(root: Path, receipts: dict[str, HubReportReceipt]) -> dict[str, ReportBundle]:
    downloaded = {}
    for kind, receipt in receipts.items():
        destination = root / "downloads" / kind
        destination.mkdir(parents=True)
        downloaded[kind] = verify_report(receipt, output_dir=destination)
    return downloaded


def _write_download_review(root: Path, bundles: dict[str, ReportBundle]) -> None:
    (root / "review.html").write_text(
        _review(bundles, source="Verified from fresh, revision-pinned Hub downloads."),
        encoding="utf-8",
    )


def _publish(
    repo_id: str, root: Path, bundles: dict[str, ReportBundle], conflict: ReportBundle
) -> None:
    receipts = {kind: publish_report(bundle, repo_id=repo_id) for kind, bundle in bundles.items()}
    _require(len({receipt.path for receipt in receipts.values()}) == 3, "report paths collide")
    for kind, bundle in bundles.items():
        _require(
            publish_report(bundle, repo_id=repo_id) == receipts[kind],
            f"exact {kind} republish changed its original receipt",
        )
    try:
        publish_report(conflict, repo_id=repo_id)
    except HubReportConflict:
        pass
    else:
        raise ValueError("changed bytes under the original identity were accepted")

    downloaded = _download(root, receipts)
    for kind, restored in downloaded.items():
        source = bundles[kind]
        _require(
            restored.files == source.files, f"{kind} files changed on revision-pinned readback"
        )
        _require(restored.manifest_bytes == source.manifest_bytes, f"{kind} manifest changed")
    (root / "hub-receipts.json").write_bytes(
        canonical_json_bytes({kind: asdict(receipt) for kind, receipt in receipts.items()})
    )
    _write_download_review(root, downloaded)


def _readback(root: Path, receipt_path: Path) -> None:
    values = strict_json_loads(receipt_path.read_bytes(), require_canonical=True)
    if not isinstance(values, dict) or set(values) != set(REPORT_KINDS):
        raise ValueError("expected the three combined report trial receipts")
    receipts = {kind: HubReportReceipt(**values[kind]) for kind in REPORT_KINDS}
    for kind, receipt in receipts.items():
        _require(receipt.kind == kind, f"{kind} receipt reports a different kind")
    _require(len({receipt.repo_id for receipt in receipts.values()}) == 1, "mixed report repos")
    root.mkdir(mode=0o700, parents=True)
    _write_download_review(root, _download(root, receipts))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    fixture = actions.add_parser("fixture", help="Generate the small synthetic cohort report")
    fixture.add_argument("--output-dir", type=Path, required=True)
    readback = actions.add_parser(
        "readback", help="Read the three report revisions in a fresh runtime"
    )
    readback.add_argument("--receipts", type=Path, required=True)
    readback.add_argument("--evidence-dir", type=Path, required=True)
    for action in ("prepare", "publish"):
        command = actions.add_parser(action)
        command.add_argument("--cohort", type=Path, required=True)
        command.add_argument("--paired-summary", type=Path, required=True)
        command.add_argument("--cohort-provenance", type=Path)
        command.add_argument("--paired-provenance", type=Path)
        command.add_argument("--evidence-dir", type=Path, required=True)
        if action == "publish":
            command.add_argument("--repo-id", required=True)
    args = parser.parse_args()

    if args.action == "fixture":
        write_synthetic_report(args.output_dir)
        return
    if args.action == "readback":
        _readback(args.evidence_dir, args.receipts)
    else:
        bundles, conflict = _prepare(args)
        if args.action == "publish":
            _publish(args.repo_id, args.evidence_dir, bundles, conflict)
    print(args.evidence_dir / "review.html")


if __name__ == "__main__":
    main()
