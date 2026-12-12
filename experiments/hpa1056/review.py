"""Render a small private, offline readback report from the verification receipts."""

import argparse
from html import escape
from pathlib import Path

from src.benchmark.backend_identity import strict_json_loads


def render(data, report, environment):
    dev = data["development"]
    pin = dev["identity"]
    scoring = data["scoring"]
    if report["fingerprint"] != data["report_fingerprint"] or any(
        report["identity"].get("dataset_" + k) != v for k, v in pin.items()
    ):
        raise ValueError("report does not match restored dataset")
    stats = [
        ("recordings", "Recordings", dev["recordings"]),
        ("success", "Scored", scoring["population"]["success_count"]),
        ("examples", "Chart excerpts", dev["examples"]),
        ("train", "Training clips", data["training"]["examples"]),
        ("test", "Test groups scored", scoring["test_groups"]),
        ("f1", "Raw F1 at 50 ms", scoring["raw_50ms_f1"]),
    ]
    numbers = "".join(
        f'<div><dt>{label}</dt><dd id="{key}">{escape(str(number))}</dd></div>'
        for key, label, number in stats
    )
    rows = "".join(
        f"<tr><td>{i}</td><td>{escape(f['label'])}</td><td><code>{escape(f['pin']['commit_sha'])}</code></td></tr>"
        for i, f in enumerate(data["fixtures"], 1)
    )
    hashes = "".join(
        f'<p>{label}<code id="{key}">{escape(value)}</code></p>'
        for key, label, value in [
            ("revision", "Dataset commit", pin["commit_sha"]),
            ("manifest", "Manifest SHA-256", pin["manifest_sha256"]),
            ("report", "Report commit", report["commit_sha"]),
            ("fingerprint", "Report fingerprint", report["fingerprint"]),
        ]
    )
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Crux dataset verification</title>
<style>
body{{font:16px/1.45 system-ui;color:#142d36;background:#f5f8f6;margin:0}}
main{{max-width:950px;margin:auto;padding:2em 5%}}h1{{font-size:2rem;margin:.35em 0}}
header,code{{color:#115d52}}header{{font-weight:700;letter-spacing:.06em}}
dl{{display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:1em}}
dd{{margin:0;font-weight:bold;font-size:1.65rem}}dt{{font-size:.875rem}}
h2{{margin-top:1.35em;font-size:1.15rem}}p{{margin:.6em 0}}
code{{display:block;overflow-wrap:anywhere;font-size:.88rem}}
aside{{background:#fbecd6;color:#6f4411;padding:1em;border-left:4px solid #bd7424}}
table{{width:100%;border-collapse:collapse}}th,td{{padding:.5em;text-align:left;border-bottom:1px solid #c2d5cf}}
</style>
<main><header>CRUX / PRIVATE RELEASE / {escape(environment)}</header>
<h1>Fixed30 chart agreement</h1>
<p>MuScriptor on HTDemucs drum stems · Frozen predictions · Development split</p>
<dl>{numbers}</dl>
<aside id="status">{escape(data["training"]["outcome"])} · Excerpts still need listening review.
Fine-tuning remains blocked.</aside>
<h2>Verified revisions</h2>{hashes}
<h2>Controlled training example</h2><table>
<thead><tr><th>Version</th><th>Local label</th><th>Dataset commit</th></tr></thead>
<tbody>{rows}</tbody></table></main></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verification", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--environment", required=True)
    args = parser.parse_args()
    args.output.write_text(
        render(
            strict_json_loads(args.verification.read_bytes()),
            strict_json_loads(args.receipt.read_bytes()),
            args.environment,
        ),
        encoding="utf-8",
    )
