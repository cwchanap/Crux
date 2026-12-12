# Fixed30 chart fidelity audit

Use this screen to prioritize listening and mark candidate ranges for later annotation. All 30 candidates retain their historical rank and eligibility. The audit writes a new directory and leaves the charts, reviewed-subset ledger, references, predictions and scores untouched.

## Managed Colab findings

**All 30 recordings need listening review.** The audit measured 7,836.336 seconds of original audio. Every recording had ambiguous timing across the song. The screen could not establish a reliable shift or drift estimate for any candidate. All 360 windows and 56,962 distinct chart attacks were skipped for hit comparison. Missing and extra hits therefore remain unassessed.

Only eight windows yielded a local lag. Another 38 had insufficient evidence and 314 had ambiguous timing. Of those 314, 290 fell below the 45% support threshold. The other 24 failed to beat a competing lag by ten percentage points. Twenty-five songs had no measured windows, four had one each and one had four. None met the criteria for a stable lag.

Start with the eight ranges in `verification/listening-starts.md` in the private archive. Compare the original mix with the chart there and in distant sections of the same song. Check the recording revision if the alignment changes. All 30 songs carry the `check_audio_revision` flag. A reviewer still needs to determine whether the recording or chart differs. Instrument identity and completeness remain unverified. No chart, rank, eligibility decision or historical score changed.

### Coverage

All 30 original recordings matched their SHA-256 digests. Each had a verified HTDemucs stem and saved MuScriptor predictions. The charts contain 87,892 class events. Simultaneous lanes count as one attack for timing.

| Density | Songs | Seconds | Questionable |
| --- | ---: | ---: | ---: |
| Low | 10 | 2,455.660 | 10 |
| Medium | 10 | 2,627.316 | 10 |
| High | 10 | 2,753.360 | 10 |
| Total | 30 | 7,836.336 | 30 |

| Drum class | Songs | Seconds | Chart events |
| --- | ---: | ---: | ---: |
| Kick | 30 | 7,836.336 | 39,504 |
| Snare | 30 | 7,836.336 | 17,659 |
| Hi-hat | 30 | 7,836.336 | 14,776 |
| Tom | 30 | 7,836.336 | 5,426 |
| Ride | 27 | 7,218.771 | 5,361 |
| Crash | 30 | 7,836.336 | 5,166 |

Class durations overlap because each class counts the full duration of every recording containing it.

### Evidence

Two runs on a managed Colab CPU at [`51355c8`](https://github.com/cwchanap/Crux/commit/51355c800a1f13ff5faa645b45927f4bedad6a52) produced byte-identical output trees. Chromium checked the rendered report against the private JSON for all 30 candidates, 360 windows, 185,057 event lines and 12 coverage rows. The browser check also exercised mix and stem playback in one window and captured desktop and mobile screenshots.

- [Aggregate JSON](../../artifacts/benchmark/hpa-1054/summary.json) · SHA-256 `804ecef17dc8342493bba188278034e37579ec9297471e7863a37d543d4366b8`
- [Private evidence archive](https://drive.google.com/file/d/1Q-BD2NHqwn7vR_BspOEPbc3wzN71aSAh/view) · SHA-256 `f5721576b49d454d3a776d87ec5b863b3a57ecb81f97564609c66df733837af5`

Verify the archive digest, extract it and run `sha256sum -c SHA256SUMS` from the extracted directory. Open `audit/private/index.html` with the WAV files alongside it. The `verification` directory includes the screenshots, browser checks and window counts.

### Synthetic check

The two-record synthetic CLI fixture measured 94 ms for a 95 ms delayed audio signal after resampling. All four windows agreed. The report flagged the deliberately omitted attack at chart time 0.620 s and the additional audio attack near 1.495 s. Chromium checks compared the window labels, attack counts, coverage table and prediction timestamp with the private JSON and exercised playback.

## Managed Colab run

Use a managed CPU runtime with access to the [private pilot archive](https://drive.google.com/drive/folders/14HUnjZ2IlfkXoOyR9gM4lLutv0g0FHo_). Mount My Drive at `/content/drive`. Use the locked Crux environment in a clean checkout of the audit revision. Run the following Bash cell from that checkout. The copy stages only the prepared HTDemucs view, its saved MuScriptor predictions, the source cache and reference evidence. Keep all staging and output private.

```bash
set -eu
git rev-parse HEAD
rev=4644f3eb899d05fab0798ce0927cd9852590075a
archive=/content/drive/MyDrive/crux-stem-pilot/$rev
stage=$(mktemp -d /content/fidelity.XXXXXXXX)
lock=dcd22ef2430612dd225c5126edec977074401dee94b0e75284697b49123f3b5e
prepared=pilot/$rev/final/prepared/$lock/htdemucs
model=runs/muscriptor-final
run=$model/runs/muscriptor-9949dc6fe2638b62/run.json
for dir in evidence/reference-set evidence/reference-timing source-cache/sha256 "$prepared" "$model/predictions"; do
  mkdir -p "$stage/$dir"
  rsync -a "$archive/$dir/" "$stage/$dir/"
done
mkdir -p "$stage/$(dirname "$run")"
cp "$archive/$run" "$stage/$run"
cp "$archive/source-cache/index-v1.json" "$stage/source-cache/"
printf '%s  %s\n' \
  1ad1f847323b30515ce4f972c275b8a8fe718461d95542fe72d90f1347cf3b44 "$stage/$run" \
  11155d2e99ba75f9b23c5ecce91a19164c5fa8f6f8923cac6582807731591a88 "$stage/$prepared/prepared-input-manifest.json" | sha256sum -c -

ref=4f5d5e859650cb78a9f78697e8f19ab1ac3e7ea3c86dbea0e1f00c876357c7a3
timing=372979d42fff94438fe8d844fca2770d430a3c0898a306a4bc46bd8b2887e38f
echo "Private output in $stage/audit"
status=0
uv run --locked python -m src.cli.main benchmark audit-chart-fidelity \
  --scope artifacts/benchmark/hpa-319/september/oaf-fixed-candidate-metrics/scope.json \
  --reference-manifest "$stage/evidence/reference-set/manifests/$ref.jsonl" \
  --timing-manifest "$stage/evidence/reference-timing/manifests/$timing.jsonl" \
  --cache-dir "$stage/source-cache" --output-root "$stage/audit" \
  --stem-manifest "$stage/$prepared/prepared-input-manifest.json" \
  --prediction-root "$stage/$model" --prediction-snapshot "$stage/$run" || status=$?
if [ "$status" -ne 0 ]; then
  [ "$status" -eq 1 ] && [ -f "$stage/audit/summary.json" ] &&
    [ -f "$stage/audit/private/audit.json" ] || exit "$status"
  echo "Partial audit. Check the unavailable counts." >&2
fi
sha256sum "$stage/audit/summary.json" "$stage/audit/private/audit.json"
exit "$status"
```

The last two command options for predictions must travel together. Omit both and the stem option for a source-only run. The CLI rejects mismatched scope, reference or timing manifest digests. It reports missing events, unverifiable recordings and analysis failures per candidate, preserves known durations and returns 1 after writing partial coverage. Exit 0 means every candidate was analyzed, including recordings with insufficient evidence.

A missing or invalid optional input appears under `unavailable`. Check these counts before relying on the overlays. The audit validates the canonical OaF or MuScriptor snapshot and requires matching chart, audio, model, mapping and prediction identities. Stem predictions must also match the prepared manifest and separator lock. A rejected overlay leaves source timing and membership unchanged.

Keep the private directory intact for playback. Use a local browser with file access or a loopback-only static server supporting byte ranges. Check the selected candidate, window edges, chart attack counts and proposed findings against `private/audit.json`. Compare the original mix with the stem at the same timestamp. A sound lost in separation remains part of the original recording. Save the private bundle in restricted evidence storage before releasing Colab. Only `summary.json` is intended for public reporting. Record the execution commit, summary digest and access-controlled evidence link with the findings.

## Interpretation

- The original mix is decoded to the same mono PCM16 view as the pilot. Positive log spectral flux over 20 ms frames at approximately 5 ms hops yields onset candidates against a local median background. Non-drum attacks can contribute. Simultaneous chart lanes count once for timing and separately for class coverage.
- Up to twelve contiguous windows cover the recording. A window needs five distinct chart attacks and five nearby onsets. The lag search spans ±300 ms at 5 ms steps. Each attack contributes linearly decreasing support up to 35 ms from its nearest onset. A peak needs 45% mean support and a 10 percentage point lead over alternatives at least 45 ms away. Search boundaries are ambiguous. One-to-one matches must cover at least five attacks and 55% of the window.
- Positive lag means the audio follows the chart. Window residuals are relative to the median measured lag. At least three measured windows spanning half the recording are required. Spread above 45 ms flags suspected drift. A stable estimate needs agreement within 20 ms in at least 75% of chart-active windows. Only a stable shift above 20 ms in magnitude yields a proposed chart shift.
- The lag search spaces peaks nine hops apart. Hit comparison retains all distinct peaks above the threshold. Both matching steps maximize the number of one-to-one pairs and then minimize their total absolute timing error. A stable lag permits hit comparison within ±50 ms, including both boundaries. Matches may span windows. Only measured windows within 20 ms of the median lag contribute hit findings.
- For a stable lag, the plot uses chart time. It subtracts the lag from the waveform, onsets, prediction events and audio findings. The event list retains original timestamps. Clicking the plot or playing a window adds the lag back for playback. Recording bounds are checked before rounding chart times to milliseconds.
- Unmatched audio times suggest omissions, unmatched chart times suggest added notes, and combined disagreement above 25% of comparable attacks prompts arrangement review. These are listening cues. Ambiguous timing warrants checking the recording revision. Instrument identity and completeness remain unverified. No correction or acceptance is applied.
- `hit_comparison` separates compared and skipped windows, durations and distinct chart attacks. It covers analyzed recordings only. Window durations count the full intervals. Attacks shifted beyond the available audio count as skipped even in a compared window. The report lists notes outside the original recording separately.
- A recording remains questionable if any window with chart attacks has unverified timing or if any note falls outside the recording. Windows with one to four attacks therefore affect the recording’s disposition even though they do not contribute to lag consensus. Empty windows do not affect the disposition.
- The density bands are tertiles of the frozen slate using the reviewed-subset event-span calculation. Missing event bodies leave the bands unknown to avoid reranking the remaining songs. Class duration sums the full durations of recordings containing that class. Class and proposal groups overlap. Unknown durations are counted separately.

## Verification

Run `uv run --locked pytest tests/benchmark/test_fidelity_audit.py` for synthetic shifts, drift, periodic ambiguity, silence, missing and extra attacks, input identity, deterministic replay and privacy checks. The [existing pilot findings](colab-stem-pilot-findings.md) remain authored-chart comparisons. Listening review is pending.
