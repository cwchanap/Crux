# Clean drum excerpts

## First release findings

The managed Colab run returned **`insufficient_clean_data`**. All eight development excerpts need listening review. No corrections were applied. Every split has zero examples eligible for clean benchmarking or supervised training. The [evaluation receipt](../../artifacts/benchmark/hpa-1055/receipt.json) records no inference or scoring and keeps historical fixed30 chart agreement separate. The earlier OaF run exposed all 180 eligible recording groups, so a final evaluation needs new, unexposed recordings.

The [coverage summary](../../artifacts/benchmark/hpa-1055/summary.json) covers all 30 recordings (7,836.336 s). The eight excerpts span five recordings and 188.879 s including context. The excerpt cap was reached before the 240 s limit. The other 25 recordings remain in the inventory. Of the selected audio, 188.879 s are unverified, 0 s are annotated and 0 s are excluded. All eight cores contain chart events.

| Unverified chart events in scoring cores | Kick | Snare | Hi-hat | Crash | Ride | Tom |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Count | 611 | 205 | 118 | 128 | 35 | 42 |

Of 30 drum stems, 23 had extra trailing samples, up to 896 frames (20.3 ms). The exporter uses the original mix as its clock. Reloading the release and exporting each view twice produced byte-identical repeats. The mix and stem of each pair had equal frame counts and identical local labels. Chromium checks compared the report with all eight intervals and four split rows, checked quality counts and captured desktop and mobile views.

### Evidence and recovery

- [Private Drive archive](https://drive.google.com/file/d/19B6Zox1WXb89ccU57VXp6unv5HuT_Ty3/view) · `hpa-1055-excerpts-v1.tar`
- Archive SHA-256 `12ee7208c6d97c605c8a9c1a0ec30bae219e95d0258c340c4c011664561b7a53`
- Release ID (manifest SHA-256) `2036ebb1b128164de59295fad2804bc8beb4a94d06ee45cd4e0912c8e54ff2dd`
- [Execution commit](https://github.com/cwchanap/Crux/commit/9c9d65f74cd7435bf90fb8bc49afb16936c80a67) · Control file SHA-256 `8706d773e455ec9317981161cb2cf3945c77feadb2b706253aa91ce697f6a52a`

Verify the archive digest before extracting into an empty directory. From that directory run `sha256sum -c SHA256SUMS` to repeat the restore check on all 146 files. Open `index.html` for the interval list. Match each displayed ID prefix to `clips/<example_id>/`. In this archive, `0/` holds the full mix and `1/` holds the drum stem. Each contains `audio.wav`, `labels.json` and `example.json`. Keep the extracted files private.

## First-release plan

Freeze the following limits before annotation. Use at most **eight excerpts and four minutes** of newly annotated source audio, including context. Stop at either limit. Scan the HPA-1054 audit in frozen rank order and then window start order. Take the first eight measured windows. Center up to 30 seconds in each window, retaining 100 ms of context on each side inside the excerpt. This selection depends only on the original audio and chart. A local lag does not authorize a correction. Preserve the entire slate in the inventory, including recordings without a selected interval.

Use the September manifest and seed `crux/oaf-pilot/v1` to order recording groups. Reserve at most ten eligible, previously unseen and unreserved groups before evaluating any model. Exclude fixed30, all prior exposures and other experiments' reservations. The [broad OaF run](2026-08-24-drum-transcription-findings.md#coverage-and-scope) already published predictions for every eligible recording in this manifest. If there is no untouched group, keep test empty and block final evaluation. If there is no explicit completeness evidence, report insufficient clean data. Never fill a quota with weak labels.

## Allocation and exposure

The authoritative file is [recording-groups.json](recording-groups.json) on the current main branch. Keep a separate checkout of current main when replaying an older release. Pass its control path to `check_holdout` before reservation and again immediately before final evaluation. Record its SHA-256 revision in every receipt, including a refusal. Never substitute the manifest snapshot for this read. Record any new prediction or score exposure there with its evidence. A consumed or conflicting reservation blocks evaluation. A later control commit leaves earlier releases intact.

The initial allocation uses the 180 eligible rows in September reference manifest `4f5d5e859650cb78a9f78697e8f19ab1ac3e7ea3c86dbea0e1f00c876357c7a3`. OaF run `oaf-f2dc8381e50f447f` exposed them all. The 138 quarantined rows are ineligible. All 180 source hashes were distinct and no two eligible rows shared an artist/title pair after case folding and punctuation removal. Metadata alone cannot rule out re-encodings.

`recording_groups.allocate` bootstraps a population. Supply the source hashes, fixed and exposed hash sets, known alias-to-canonical source hashes and existing reservations by group ID. Resolve known re-encodings before selection. Alternate charts, views, clips and augmentations inherit the original group. The group ID is SHA-256 of `crux/recording/v1/` followed by the canonical source digest. The control file stores these opaque IDs. It currently has no aliases.

Order groups by SHA-256 of the seed, a slash and group ID. Keep fixed30 in development, preserve other reservations and take up to ten remaining unexposed groups for the pilot. Among remaining groups, zero-based positions divisible by five in the full ordering go to validation. The rest go to train. This allocates 30 development, 119 train, 31 validation and zero test groups. These counts describe allocation only. A release can contain fewer groups and empty clean splits. Keep future assignments stable by editing the control file in place through version control.

## Build and verify privately

Use a managed CPU runtime and a locked checkout. Verify the [audit archive](chart-fidelity.md#evidence) before extraction. The prepared manifest is the HTDemucs manifest in the [pilot archive](chart-fidelity.md#managed-colab-run). The builder checks both the pinned private audit digest and its prepared manifest digest. Run from the repository root.

```bash
uv run --locked python -m scripts.build_clean_excerpts \
  --audit-private "$EXTRACTED/audit/private" \
  --prepared "$PREPARED/prepared-input-manifest.json" \
  --output "$PRIVATE_OUTPUT"
```

The output contains a directory named by the SHA-256 of its canonical `manifest.json`, alongside a coverage summary, receipt and private HTML report. Copy the complete directory when moving the release. Each recording links to `audio/<sha256>.wav` and `events/<sha256>.jsonl`. The loader verifies every referenced file and checks the canonical PCM duration. The private manifest records the original chart, source and event hashes, group and split, key, view and separator identities, audit lineage, decisions and allocation snapshot. Keep all audio, events, recording details, clips and screenshots private.

## Use a release

```python
from pathlib import Path

from src.benchmark.clean_excerpts import load
from src.benchmark.input_view import FULL_MIX_INPUT_VIEW_ID
from src.benchmark.recording_groups import check_holdout

release = load(Path(output) / release_id, expected_id=release_id)
gate = check_holdout(current_control_path, release.manifest.control.pilot())
for clip in release.examples("development", "chart"):
    release.materialize(clip.example_id, Path(scratch) / clip.example_id, view=FULL_MIX_INPUT_VIEW_ID)
clean = release.examples("validation", "benchmark")
training = release.examples("train", "training", ["kick", "snare", "hihat"])
```

`chart` includes explicitly unverified and excluded rows for diagnosis. Filter through `examples` using the intended purpose before exporting. A benchmark core requires verified completeness for kick, snare, hi-hat, crash, ride and tom and at least one reference event. A training crop requires completeness throughout its context for the requested vocabulary. Verified rests remain eligible for training. Empty splits stay empty.

All times are integer milliseconds on the original recording. Use half-open intervals throughout. Audio boundaries are the first sample at or after each interval edge, with the exclusive stop capped at the original mix frame count. Reject shortened views and tails beyond the separator's duration tolerance. Without a full mix, require identical frame counts. Retain the original WAV files unchanged.

Subtract the excerpt start once to obtain local annotation times. A clip includes PCM audio, local labels and metadata with its local scoring core. The example ID binds the source, chart and core. The reference digest binds the derived event bytes. The release ID also binds decisions, context, split membership, views and the exposure snapshot.

To create a reviewed revision, call `clean_excerpts.build` with validated `Source` rows. Supply source-clock labels, original hashes, audio views and ordered `Decision` intervals. A complete decision requires explicit review evidence and its complete classes. For an accepted global correction, supply the original labels, signed `shift_ms` and correction evidence. For per-event corrections, supply the full corrected event sequence in source time, set `replaced=True` and attach correction evidence. These paths are mutually exclusive. Preserve available native labels and leave unavailable detail unset. Never alter the original DTX.

## Scoring

`excerpt_scoring.compare` consumes frozen OaF and MuScriptor artifact bytes keyed by backend ID and source hash. Supply the same full-recording view and source set to both. It verifies artifact, model, mapping and audio identity and rejects incomplete pairs. Only development and validation can be scored. The receipt records groups used, control revision and the explicit insufficient-data outcome when no clean core is available. No inference is performed.

Raw scores use a tolerance up to 100 ms. Merge overlapping context intervals and match each merged span once per model and tolerance. The reference onset owns a match or miss. Only unmatched predictions inside a core count as false positives. Context-only references can consume predictions. Pool counts by recording before computing macro F1. Historical authored-chart scores stay separate. The adjacent-core fixture covers the two-prediction boundary case in `tests/benchmark/test_clean_excerpts.py`.
