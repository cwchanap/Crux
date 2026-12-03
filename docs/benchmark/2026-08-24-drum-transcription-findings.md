# September drum transcription benchmark findings

The metrics-only full-mix comparison favors MuScriptor medium on the frozen September charts. At raw ±50 ms, event-micro F1 was 0.743833 for MuScriptor and 0.232068 for the frozen TensorFlow 1 OaF baseline on 169 identical inputs. The original 30-song candidate slate yielded 29 matched inputs and scores of 0.750548 and 0.193606, respectively.

## Coverage and scope

Both broad runs accounted for 318 reference rows. The frozen corpus classified 180 as eligible and 138 as quarantined. OaF published predictions for all 180 eligible inputs. MuScriptor published valid predictions for 169. Artifact publication rejected 11 with `duplicate_native_event`. An unchanged retry reproduced all 11 failures and reused the 169 valid predictions byte-for-byte. The broad comparison matched the source and canonical audio fingerprints for every paired input.

The fixed slate preserves the original 30 candidates chosen before model scoring. One MuScriptor publication failure from the broad run is in that slate. The fixed comparison uses the 29 shared predictions from the broad run. Accepted-reference listening, stem separation, and the IDM pilot are outside the approved scope of PR #39.

## Paired full-mix scores

Each cell pools event counts over the same matched songs for both models. Raw scoring uses the emitted timing. Aligned scoring estimates a single timing offset per song against its reference at each tolerance.

| Mode | Tolerance | Broad OaF | Broad MuScriptor | Fixed OaF | Fixed MuScriptor |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw | ±30 ms | 0.222770 | 0.584726 | 0.187426 | 0.590125 |
| Aligned | ±30 ms | 0.226179 | 0.741622 | 0.188834 | 0.755690 |
| Raw | ±50 ms | 0.232068 | 0.743833 | 0.193606 | 0.750548 |
| Aligned | ±50 ms | 0.232999 | 0.751750 | 0.194670 | 0.762047 |
| Raw | ±100 ms | 0.243288 | 0.756965 | 0.203339 | 0.768882 |
| Aligned | ±100 ms | 0.244383 | 0.758999 | 0.204857 | 0.770024 |

### Raw ±50 ms event counts

| Scope | Model | True positives | False positives | False negatives |
| --- | --- | ---: | ---: | ---: |
| Broad, 169 paired songs | OaF | 88,754 | 152,610 | 434,779 |
| Broad, 169 paired songs | MuScriptor | 370,002 | 101,317 | 153,531 |
| Fixed, 29 paired songs | OaF | 12,373 | 30,271 | 72,799 |
| Fixed, 29 paired songs | MuScriptor | 61,158 | 16,639 | 24,014 |

MuScriptor had more chart matches and fewer false positives and false negatives at raw ±50 ms in both populations. Its advantage also held across all tested tolerance and alignment settings. These scores measure event agreement conditional on successful publication, with publication coverage reported separately above.

## Runtime and model terms

RTF is measured inference seconds per second of source audio. The frozen OaF run measured 0.076054 over 49,478.607 seconds of source audio on its original execution host. Successful MuScriptor inference measured 0.305005 over 45,366.377 seconds of source audio on a Tesla T4 with CUDA float32. The first MuScriptor run took 16,031.676 seconds end to end and reached 2,456,909,824 bytes of peak PyTorch CUDA allocation. The retry took another 2,120.301 seconds, including 1,041.092 seconds of fresh inference. The RTF values describe their respective hosts and populations. MuScriptor code is MIT licensed and the pinned medium weights are CC BY-NC 4.0.

**Recommendation.** Use MuScriptor medium with v3 prediction artifacts as the next noncommercial research baseline for full-mix chart agreement.

## Duplicate-event follow-up

A targeted rerun on a Tesla T4 published v3 predictions for all 11 previously rejected recordings. Run `muscriptor-f5b40d8eae2043f0` executed at `66684107fa7e624750a1b1df84b23d318d532a38` with the locked model and the same source and canonical audio fingerprints. Its 38,516 native hits included 56 duplicate groups with 62 additional occurrences. All 11 recordings matched their earlier trace counts and duplicate groups. Version 3 stores each occurrence as a distinct indexed event. The scorer can count unmatched mapped copies as false positives. The 49 mapped groups contained 49 additional occurrences, and the seven unmapped groups contained 13. The unmapped occurrences count toward native coverage and are omitted from scoring.

Fresh execution took 1,227.992 seconds. Resume took 173.127 seconds, started zero inference backends, and reused all 11 prediction artifacts and six score reports byte-for-byte. The existing `compare-oaf-muscriptor` command paired all 11 recordings with OaF and reported zero input mismatches. The broad and fixed tables above report the original v2 comparison. The v3 checkout reproduced its summary and paired per-song CSV byte-for-byte using the first-pass v2 snapshot.

| Follow-up evidence | SHA-256 |
| --- | --- |
| Fresh run snapshot | `936a09e848046795a82f9e9ddcdd61ef422cade8c4fbdd0d3cef5b1212512f48` |
| Resumed run snapshot | `407e4431e71b64dbf02eb5184e0fd3c9af15df51461a51d99e00a7ac1bbccbaf` |
| Independent typed verification | `ce610bd922465a6a8a9d81fdc107f8045b3c4b356bfb366eb9939673b2edf1fa` |
| Paired comparison summary | `47bc6053608f4a8445ab3a9d0592f20394000bdf1d3aff0712d1f5ac50d07faa` |

## Reproducibility

Frozen OaF run `oaf-f2dc8381e50f447f` executed at `666f5e0240fff8983d49720e59c36e4535b46c34`. MuScriptor run `muscriptor-5131464daf472f56` executed at `915dd67c934807b3dd601d31bd43e691dcbca6c2`, available in the retained private source bundle. Both used the view `crux.oaf-full-mix-mono44k1-pcm16/v1` and `crux.single-cohort-scoring/v1`. The candidate membership is bound by the retained fixed scope digest.

| Evidence | SHA-256 |
| --- | --- |
| September reference manifest | `4f5d5e859650cb78a9f78697e8f19ab1ac3e7ea3c86dbea0e1f00c876357c7a3` |
| September timing manifest | `372979d42fff94438fe8d844fca2770d430a3c0898a306a4bc46bd8b2887e38f` |
| OaF model lock | `2a69fe456dd745969de5d37aebc99d387f918969cf0aeabb60e1db798e4ba66f` |
| MuScriptor model lock | `11c487bec8b344e0c970b6d2a2f8c998de84ce5a228d2b7099cd4b3577c3813f` |
| OaF `run.json` | `248959c735d7b20e470a7e90e5e36057c9fb252629a3fb18727e8b0dea56dce5` |
| MuScriptor first-pass `run.json` | `dd83a5ba156379b4b3d1949f457168a604f59f04ba40cc0bbba6911d2d1cea7a` |
| MuScriptor retry `run.json` | `1b098eb58041da16c2e00fc87c24e2af763a2df5ecbd62b1ba804a128ffdc978` |
| Fixed 30-candidate `scope.json` | `e215d8070d38b325b66a6dbaccbfbbe291c965eb683e6922b4692574ef06f666` |
| Broad paired `summary.json` | `bb366df63e5493cc2c5d47a4c09a455a419c33a0ed75ae3ed08b14121fbb833b` |
| Broad `paired_per_song.csv` | `acf5fffc75c623d47ff8cc8cb7f55cbab2bac7609588d5dc31910d9f7654ba31` |
| Broad typed `verification.json` | `9433075be13b9bcb259a5e0bbae44bffb8e13ae932ccf4aca386d95a691d68e7` |

Run the comparison from the PR #39 checkout with Crux installed. Public commit `ede4768b852bd7c9cf7a1ddc01ef45b991c74207` also has the historical comparator code. Point `EVIDENCE_DIR` at the retained September evidence or an authorized local copy, and keep each run's six-file `reports/` directory beside its `run.json`. The first-pass MuScriptor snapshot yields the published summary digest. The retry snapshot yields the same paired per-song CSV and F1 values, with a different summary digest because measured and projected wall time and peak process RSS changed. The retained `verification.json` records the independent typed audit.

```bash
EVIDENCE_DIR=/path/to/authorized/september-evidence
OAF_RUN="$EVIDENCE_DIR/oaf-broad/runs/oaf-f2dc8381e50f447f/run.json"
MUSCRIPTOR_RUN="$EVIDENCE_DIR/muscriptor-broad-attempt1/broad/runs/muscriptor-5131464daf472f56/run.json"
REFERENCE_MANIFEST="$EVIDENCE_DIR/reference/manifests/4f5d5e859650cb78a9f78697e8f19ab1ac3e7ea3c86dbea0e1f00c876357c7a3.jsonl"
TIMING_MANIFEST="$EVIDENCE_DIR/timing/manifests/372979d42fff94438fe8d844fca2770d430a3c0898a306a4bc46bd8b2887e38f.jsonl"
FIXED_SCOPE="$EVIDENCE_DIR/oaf-fixed-candidate-metrics/scope.json"
COMPARISON_DIR="$(mktemp -d)"

crux benchmark compare-oaf-muscriptor \
  --oaf-run "$OAF_RUN" \
  --muscriptor-run "$MUSCRIPTOR_RUN" \
  --manifest "$REFERENCE_MANIFEST" \
  --timing-manifest "$TIMING_MANIFEST" \
  --output-dir "$COMPARISON_DIR"

sha256sum "$COMPARISON_DIR/summary.json" "$COMPARISON_DIR/paired_per_song.csv"
```

Check the output digests against the table.

From the checkout with Crux installed, pool the typed per-song counts over the broad pair intersection and then over its intersection with the frozen candidate membership.

```bash
python - "$OAF_RUN" "$MUSCRIPTOR_RUN" "$FIXED_SCOPE" "$COMPARISON_DIR/paired_per_song.csv" <<'PY'
import csv
import json
import sys
from decimal import Decimal
from pathlib import Path

from src.benchmark.reports import load_published_cohort_reports

oaf, muscriptor, scope, pairs = map(Path, sys.argv[1:])
reports = [load_published_cohort_reports(run.parent / "reports") for run in (oaf, muscriptor)]
candidates = {str(value) for value in json.loads(scope.read_text())["ranked_simfile_ids"]}
assert len(candidates) == 30
with pairs.open(newline="") as stream:
    pair_rows = list(csv.DictReader(stream))

for tolerance in (30, 50, 100):
    for mode in ("raw", "aligned"):
        paired = {
            row["simfile_id"] for row in pair_rows
            if row["mode"] == mode and int(row["tolerance_ms"]) == tolerance
        }
        for label, members, expected in (("broad", paired, 169), ("fixed", paired & candidates, 29)):
            assert len(members) == expected
            for model, report in zip(("oaf", "muscriptor"), reports, strict=True):
                rows = [
                    row for row in report.songs if row.simfile_id in members
                    and row.mode == mode and row.tolerance_ms == tolerance
                ]
                assert len(rows) == expected and {row.simfile_id for row in rows} == members
                tp, fp, fn = (sum(getattr(row, field) for row in rows) for field in ("tp", "fp", "fn"))
                f1 = Decimal(2 * tp) / Decimal(2 * tp + fp + fn)
                print(label, mode, tolerance, model, tp, fp, fn, f"{f1:.6f}")
PY
```
