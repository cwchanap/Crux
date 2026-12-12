# Private Crux dataset releases

[HPA-1056](https://linear.app/cwchanap/issue/HPA-1056) uses one private Hugging Face Dataset repository, `cwchanap/crux-dataset-releases`. The [excerpt contract](clean-excerpts.md) defines clocks, labels, split membership and permitted uses. The [separate report repository](hub-experiment.md) retains canonical benchmark evidence. Keep audio, original charts, asset lists, per-recording references, model outputs and screenshots private.

## First release

The [pinned development release](https://huggingface.co/datasets/cwchanap/crux-dataset-releases/tree/36ccfd0304a73bf5b72f36f29ce10bc5523d81e9) contains all 30 fixed30 recordings. The rebuilt HPA-1055 manifest SHA-256 is `2036ebb1b128164de59295fad2804bc8beb4a94d06ee45cd4e0912c8e54ff2dd`. Its eight excerpts from five recordings still need listening review. The train request returns zero clips and `insufficient_clean_data`. HPA-1057 remains blocked.

The fresh Cloud restore selected 150 objects plus the manifest for the development chart view. It downloaded exactly one drum stem, compressed source, original DTX, native timing file and derived label file per recording. It skipped all 30 full-mix WAVs. Repeating the restore used the same Hub cache. No R2 or Drive access is needed to consume this release.

A fresh managed Colab CPU running Crux [7958137](https://github.com/cwchanap/Crux/commit/7958137aaa5f8d9f776c60bdfb687a05571a8504) restored both synthetic revisions and the same 150 development objects using only Hugging Face credentials. The aggregate receipt matched Cloud byte for byte (SHA-256 `56f70e837cf4ad138ee40dc3290204af03afe824864c0852c7191090bc55bec1`). All five regenerated report files matched the published sizes and hashes.

The [verified private report](https://huggingface.co/datasets/cwchanap/crux-experiment-reports-hpa1061/tree/a676527fbca02f7a580d38cdd1b79b1da9169b2e) reproduced **0.774061 raw event-micro F1 at 50 ms** for MuScriptor on HTDemucs stems. This measures agreement with authored charts. All 30 development recordings scored against the pinned predictions. No inference ran and no test group was used. The verifier checked the current recording allocation against the frozen groups, reloaded the published report, and compared its fingerprint to the recomputed report.

| Input | Private dataset revision | New files | New bytes | Result |
| --- | --- | ---: | ---: | --- |
| Synthetic v1 | [4a68ea7](https://huggingface.co/datasets/cwchanap/crux-dataset-releases/tree/4a68ea7ecf6bb90efe6d33bbb9b8787998f69cf2) | 10 | 40,114 | Training clip with kick |
| Synthetic v2 | [d4d9434](https://huggingface.co/datasets/cwchanap/crux-dataset-releases/tree/d4d94344ff75648655d44c322e8b2c5987707b18) | 2 | 3,055 | Corrected training label to snare |
| Fixed30 | [36ccfd0](https://huggingface.co/datasets/cwchanap/crux-dataset-releases/tree/36ccfd0304a73bf5b72f36f29ce10bc5523d81e9) | 181 | 1,553,069,498 | Development chart agreement |

Both synthetic training clips and their original labels restored from their own revisions. The correction retained the source chart. Both identical synthetic report payloads have distinct publication paths because the dataset commit and release digest changed. Replaying each publication reused its receipt.

The personal namespace reported a free plan, three private Datasets and no Buckets, Spaces or Models. Before the real upload, the higher of reported usage and visible file history per repository totaled 3,546,882 bytes. Planned growth brought the estimate to 1,556,616,380 bytes under the [100 GB allowance](https://huggingface.co/docs/hub/storage-limits). This estimate includes prior versions visible on the default branches. It cannot measure inaccessible repositories or reconcile billing overhead. The publisher checks the personal namespace and refuses uncertain bucket usage, mismatched ownership or a capacity shortfall.

## Restore with a read credential

Start in a Crux checkout with the locked dependencies. Supply `HF_TOKEN` to the process through a secret manager. Use a read token for the two private repositories. Never put a token in notebook source, a command line, a receipt or a report. Choose a fresh output directory each time. The normal Hugging Face cache persists across restores.

```bash
uv sync --locked --extra hub
pin=artifacts/benchmark/hpa-1056/real-pin.json
uv run --no-sync python -m src.cli.main benchmark fetch-hub-dataset \
  --receipt "$pin" --output-dir restored-chart --split development \
  --view crux.oaf-htdemucs-drums-mono44k1-pcm16/v1 --role chart
uv run --no-sync python -m src.cli.main benchmark fetch-hub-dataset \
  --receipt "$pin" --output-dir restored-train --split train \
  --view crux.oaf-full-mix-mono44k1-pcm16/v1 --role training
```

Repeat `--source-sha256` to select an exact cohort within a split. The reader validates the private repository, full commit, canonical manifest and every requested SHA-256. Missing, corrupt or out-of-split inputs abort consumption. A chart restore includes originals under `originals/<digest>`. Benchmark and training restores use the common six-class vocabulary and materialize eligible clips with local labels under `clips/<example_id>/`. Test selection is disabled. To reopen a partial restore in Python, pass the same source digests and view to `clean_excerpts.load` along with the pinned release ID. The frozen manifest retains all rows.

For a real cohort, use the verified replay below. Pass `--reports fresh/reports --kind cohort --scope pilot --dataset-use fresh/dataset-use.json --scoring-receipt fresh/verified.json` to `benchmark publish-hub-report` with the private report repository ID. Use a trusted replay receipt. It binds the development chart selection and scored population to the report fingerprint, including the hashes of all five files. A dataset receipt alone cannot establish which inputs were scored. Only the controlled synthetic fixture may use a dataset receipt without a scoring receipt. Paired summaries span multiple views and reject single-view dataset receipts.

The report receipt and path bind the repository, type, dataset commit, manifest hash, reference version, split, cohort digest, use, view and preprocessing digest. Existing reports without dataset pins retain their paths.

## Publish an existing release

Supply the hash-named HPA-1055 release directory, verified source and DTX caches (each with `sha256/<prefix>/<digest>`), and the selected timing events. The original sources and DTX came from the retained pilot and HPA-86 caches. Their hashes, prepared stem bytes and timing evidence must match the release. For this run the pilot replay also reproduced the exact [audit digest](chart-fidelity.md). Use a write credential for the existing private Dataset only during publication.

```bash
uv run --no-sync python -m src.cli.main benchmark publish-hub-dataset \
  --repo-id cwchanap/crux-dataset-releases --release "$release" \
  --source-cache "$sources" --chart-cache "$charts" --timing-events "$events" \
  --dry-run
```

Inspect the private file and capacity plan. Omit `--dry-run` to commit the missing files against the observed parent and verify all selected bytes from a fresh download. The pin goes to stdout only after verification. The plan goes to stderr. Reuse the original commit for an exact replay. Keep previous revisions and objects when issuing corrections. The Hub paths are `releases/<manifest-sha256>.json` and `objects/<sha256>.bin`. Normal Crux source decoding and the existing WAV materializer remain unchanged.

## Reproduce the experiment

The [private Colab verification archive](https://drive.google.com/file/d/1nzexdaixKCE0d8_o2lTX5e92jOFjgobv/view) has SHA-256 `4ed76b7c6dc5d9c15ba3fa3c5ccaa048df5c600553487e9a873409dcfc047bc1`. It includes the matching receipts, file counts, browser checks and screenshots at 1120 and 390 pixels. Verify the ZIP and its contents using the same steps as for the Cloud archive below.

The [private Cloud verification archive](https://drive.google.com/file/d/1XapqZ23YlwgFtKX6hyXy6W_v4XggjQ9w/view) has SHA-256 `ad2cce4579e351dbf2c005d92e5aab8ef61282c2d0ddad81cc7c070e69a8bad7`. Verify the ZIP before extraction and run `sha256sum -c SHA256SUMS` inside the extracted directory. It includes upload plans, pins, readback, the rendered review and desktop and mobile captures. The [aggregate verification](../../artifacts/benchmark/hpa-1056/verified.json) and [real report receipt](../../artifacts/benchmark/hpa-1056/report.json) are also available in Git.

The benchmark takes the existing MuScriptor prediction snapshot and 30 prediction files separately as model output. Use the [pilot archive](chart-fidelity.md#managed-colab-run) directory `runs/muscriptor-final` for that input. The expected run is `muscriptor-9949dc6fe2638b62` and its SHA-256 is `1ad1f847323b30515ce4f972c275b8a8fe718461d95542fe72d90f1347cf3b44`. Stage only the frozen outputs before a fresh run. No source cache or model weights are needed. Use the current main checkout for the exposure control.

```bash
receipts=artifacts/benchmark/hpa-1056
uv run --no-sync python -m experiments.hpa1056.verify "$receipts" fresh "$frozen_model_outputs"
cmp "$receipts/verified.json" fresh/verified.json
uv run --no-sync python -m src.cli.main benchmark verify-hub-report \
  --receipt "$receipts/report.json" --output-dir report-readback
uv run --no-sync python -m experiments.hpa1056.review \
  fresh/verified.json "$receipts/report.json" review.html --environment "Private readback"
```
