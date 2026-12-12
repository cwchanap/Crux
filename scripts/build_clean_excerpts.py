"""Build the first private release from the fixed30 audit without opening model artifacts."""

import argparse
import json
from html import escape
from pathlib import Path

from src.benchmark.artifact_io import publish_immutable_file
from src.benchmark.backend_identity import canonical_json_bytes, sha256_hex
from src.benchmark.clean_excerpts import CONTEXT_MS, Decision, Label, Source, build, load
from src.benchmark.excerpt_scoring import compare
from src.benchmark.input_view import FULL_MIX_INPUT_VIEW_ID
from src.benchmark.recording_groups import CONTROL
from src.benchmark.stem_pilot_inputs import RANKED_SIMFILE_IDS

AUDIT_SHA256 = "ce0d1b488e63b27d4aaf1419278f3b96bf6ae6724f0b58a72b8a5ca08a597ff4"
CAP = 8
WINDOW_MS = 30000


def _verified(path, digest):
    raw = path.read_bytes()
    if sha256_hex(raw) != digest:
        raise ValueError("incorrect input digest")
    return raw


def _sources(root, prepared_path):
    audit = json.loads(_verified(root / "audit.json", AUDIT_SHA256))
    prepared = json.loads(_verified(prepared_path, audit["stem_manifest_sha256"]))
    inputs = {item["simfile_id"]: item["input_manifest"] for item in prepared["rows"]}
    if tuple(r["simfile_id"] for r in audit["rows"]) != RANKED_SIMFILE_IDS:
        raise ValueError("frozen ranks changed")
    remaining = CAP
    for r in audit["rows"]:
        sid = r["simfile_id"]
        source = inputs[sid]
        if (
            source["source_audio_sha256"] != r["source_sha256"]
            or source["input_audio_sha256"] != r["stem_sha256"]
        ):
            raise ValueError("unexpected source or stem")
        mix = root / f"{sid}.wav"
        stem = root / f"{sid}-stem.wav"
        _verified(mix, r["mix_sha256"])
        _verified(stem, r["stem_sha256"])
        decisions = []
        for w in r["timing"]["windows"]:
            if not remaining or w["state"] != "measured":
                continue
            size = min(WINDOW_MS, w["end_ms"] - w["start_ms"])
            start = (w["start_ms"] + w["end_ms"] - size) // 2
            decisions.append(
                Decision(
                    start_ms=start,
                    end_ms=start + size,
                    core_start_ms=start + CONTEXT_MS,
                    core_end_ms=start + size - CONTEXT_MS,
                    quality="unverified",
                    complete_classes=[],
                    evidence=f"Audit rank {r['rank']}, window starting at {w['start_ms']} ms, local lag {w['offset_ms']} ms. Listening pending.",
                )
            )
            remaining -= 1
        yield Source(
            source_sha256=r["source_sha256"],
            source_id=source["source_audio_id"],
            chart_sha256=r["chart_sha256"],
            events_sha256=r["events_sha256"],
            duration_ms=r["duration_ms"],
            labels=[Label(ms=t, drum=c) for t, c in r["chart"]],
            decisions=decisions,
            audit_flags=[
                r["timing"]["state"],
                *[p["reason"] for p in r["proposals"]],
                *r.get("known_limitations", []),
            ],
            views=[
                dict(view=FULL_MIX_INPUT_VIEW_ID, path=mix),
                dict(
                    view=r["stem_view"],
                    path=stem,
                    separator_sha256=prepared["separator_lock_sha256"],
                ),
            ],
        )


def report(release, summary):
    """A private, script-free inspection surface, built from the reloaded release."""
    splits = "".join(
        f"<tr><td>{name}</td><td>{s['groups']}</td><td>{s['examples']}</td>"
        f"<td>{s['benchmark']}</td><td>{s['training']}</td></tr>"
        for name, s in summary["splits"].items()
    )
    intervals = "".join(
        f"<tr><td>{e.example_id[:12]}</td><td>{e.split}</td><td>{e.quality}</td>"
        f"<td>[{e.start_ms}, {e.end_ms})</td><td>[{e.core_start_ms}, {e.core_end_ms})</td>"
        f"<td>{escape(', '.join(e.allowed_use))}</td></tr>"
        for e in release.rows
    )
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Crux excerpt release</title>
<style>
body{{background:#101b24;color:#eef5fc;font:16px/1.55 system-ui;max-width:1050px;margin:4vh auto;padding:0 16px}}
small,th{{color:#87dfcc}}strong{{color:#ffcd87}}table{{width:100%;border-collapse:collapse;white-space:nowrap}}
td,th{{padding:7px 12px;border-bottom:1px solid #354452;text-align:left}}
section{{overflow:auto}}code{{overflow-wrap:anywhere}}h1,h2{{margin:14px 0}}
</style>
<small>CRUX / PRIVATE DATASET REVIEW</small>
<h1>Drum reference excerpts</h1><code>{release.release_id}</code>
<p><strong id="status">{summary["outcome"]}</strong> · Audited recordings {summary["recordings"]} ·
{summary["selected_ms"] / 1000:.3f} s selected · {summary["annotated_ms"] / 1000:.3f} s annotated</p>
<h2>Split coverage</h2>
<section><table><thead><tr><th>Split</th><th>Groups with clips</th><th>Clips</th><th>Benchmark</th><th>Training</th></tr></thead>
<tbody id="splits">{splits}</tbody></table></section>
<h2>Source intervals in milliseconds</h2>
<p>End times are exclusive. Chart-only clips still need listening review.</p>
<section><table><thead><tr><th>Example</th><th>Split</th><th>Quality</th><th>With context</th><th>Scoring core</th><th>Use</th></tr></thead>
<tbody id="excerpts">{intervals}</tbody></table></section></html>"""


def run(root, prepared, control, output):
    sources = list(_sources(root, prepared))
    built = build(
        output, sources, control, lineage=AUDIT_SHA256, excerpt_cap=CAP, budget_ms=CAP * WINDOW_MS
    )
    release = load(built.root, expected_id=built.release_id)
    summary = release.summary()
    receipt = compare(release, control, {})
    for name, body in (("summary", summary), ("receipt", receipt)):
        publish_immutable_file(
            output / (name + ".json"), canonical_json_bytes(body, trailing_newline=True)
        )
    publish_immutable_file(output / "index.html", report(release, summary).encode())
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-private", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.audit_private, args.prepared, CONTROL, args.output)
