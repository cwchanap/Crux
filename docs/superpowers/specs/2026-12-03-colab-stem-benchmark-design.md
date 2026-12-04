# Colab drum-stem benchmark design

Date: 2026-12-03. Planning baseline: `5c4a62dc455847d0ef59da40567dd8df5b2b6beb`.

## Purpose and delivery

Measure whether separating drums improves OaF Drums and MuScriptor transcription on the same fixed song population. All environment setup, separation, transcription, scoring, benchmark verification, and MLflow publication for this experiment run on managed Google Colab. Publish the results to the existing DagsHub MLflow service at `https://dagshub.com/cwchanap/Crux.mlflow`, experiment `crux-benchmark`.

Deliver this as one task and one PR. The draft begins with this design and its [implementation plan](../plans/2026-12-03-colab-stem-benchmark.md); implementation, notebook, tests, and measured findings continue on that PR. This document is a plan, not execution evidence.

The initial deliverable is a fixed 30-song candidate pilot. Expansion to the eligible corpus is a separate evidence-based follow-up. Success means a reproducible comparison and verified publication; separation need not improve accuracy for the experiment to succeed.

## Current code and evidence

| Existing component | Reuse and required change |
| --- | --- |
| `oaf_corpus_run.py` and `oaf_tf215_runtime.py` | Docker-free `oaf-tf215` selection, per-song checkpoints, resume, prediction publication, and scoring exist. Add prepared input support. |
| `muscriptor_corpus_run.py`, `backends/muscriptor.py`, `runtime/muscriptor/model.json` | Frozen medium configuration and v3 repeated-hit preservation exist. The runner currently hardcodes full-mix input. |
| `separators.py` and `input_view.py` | Reuse separator execution/cache/QC, real environment freezing, and shared canonicalization. Current main has no production separator lock/environment pairs. |
| `separation_pilot.py` | Historical OaF-only workflow requires TF1 and an accepted reviewed subset. It is not the runner for this candidate pilot. |
| `published_comparison.py`, `reports.py`, `separation_comparison.py` | Reuse typed report validation, pairing, class asymmetry handling, and pooled paired event metrics. |
| `mlflow_export.py` | Cohort projection, serial idempotency, and artifact download-back verification exist. Add a small explicit pilot comparison projection. |
| `notebooks/mlflow_publish_colab.ipynb` | Publication-only notebook; add one end-to-end benchmark notebook. |

The merged [findings](../../benchmark/2026-08-24-drum-transcription-findings.md) distinguish the original 30 candidates from accepted listening-reviewed references. Historical TF1 results and previous workstation separator runs remain historical context. They cannot substitute for this experiment's Colab controls or execution evidence.

## Experiment contract

| Model | Full mix | Spleeter drums | HTDemucs drums |
| --- | --- | --- | --- |
| OaF Drums, `oaf-tf215` | 30 candidates | Same 30 | Same 30 |
| MuScriptor medium | Same 30 | Same 30 | Same 30 |

- OaF uses the existing Python 3.11 / TensorFlow CPU 2.15.1 worker, with its distinct TF2 backend/runtime identity. All three OaF views use the same weights, worker environment, mapping, thresholds, and decoding settings.
- MuScriptor uses the committed medium lock: revision `f32236969308476e01fd3aae67357de5feb05a2d`, package 0.3.0, CUDA float32, hard drums conditioning, 5-second chunks, batch/beam size 1, sampling disabled. Preserve v3 native hit multiplicity. Keep its CC BY-NC 4.0 weight-license limitation visible.
- Use Spleeter 2.4.2 `spleeter:4stems` and Demucs 4.1.0 `htdemucs`, as supported by existing separator policies. Pin and verify actual models and environments on Colab before scoring. No separator/checkpoint/threshold search.
- Select membership from the existing candidate `scope.json`, SHA-256 `e215d8070d38b325b66a6dbaccbfbbe291c965eb683e6922b4692574ef06f666`. Require 30 unique ranked IDs and verify its source evidence. Bind the September reference/timing anchor from the findings; validate actual manifests and referenced event bodies. Missing or ineligible members remain accounted for, with no score-driven replacement.
- The reference manifest SHA is `4f5d5e859650cb78a9f78697e8f19ab1ac3e7ea3c86dbea0e1f00c876357c7a3`; timing manifest SHA is `372979d42fff94438fe8d844fca2770d430a3c0898a306a4bc46bd8b2887e38f`. Missing scope, source audio, or reference evidence is an explicit preparation blocker; do not manufacture a reviewed manifest or silently select a different experiment.
- Label results `pilot` and `fixed_candidates_not_listening_reviewed`. No human review/sign-off is an acceptance requirement. Findings measure agreement with the frozen authored charts, with reference uncertainty disclosed.
- Generate each song/separator stem once and share it between models. Canonical external input is the existing mono 44.1 kHz PCM16 WAV format. Both models receive identical canonical bytes for a song/view; MuScriptor's locked internal 16 kHz conversion stays in its backend.
- Preserve the original audio timeline. Apply the same canonicalization recipe to every view; no view-specific normalization, trimming, timing correction, or reference-informed input edits. Use existing separator QC and explicitly record failures.

The final matrix contains at most 60 song/separator operations and 180 model/song transcriptions before valid cache reuse, excluding setup, smoke, and retries. First measure a fixed three-song smoke slice across all six model/view combinations, using the first three ranked candidate IDs before score inspection. It adds up to six separator operations and 18 transcriptions; compatible separator outputs can then serve the final matrix. Record stage wall times and projected remaining work; do not promise a fixed GPU type or uninterrupted Colab allocation.

## Approach

Extend both existing corpus runners with one optional prepared-input manifest. A small concrete preparation module generates the three shared input views; a small comparator consumes the six published cohorts. This retains existing inference, failure accounting, resume, and scoring behavior without a third inference loop.

Two alternatives were considered. Retrofitting the older OaF separation ledger would also require undoing its TF1/reviewed-subset assumptions and changing its model-specific handoff. A new general experiment runner would duplicate the established corpus infrastructure. Neither is needed for this fixed matrix.

### Shared preparation and runner seam

Add `src/benchmark/stem_pilot_inputs.py` and `prepare-stem-pilot-inputs`. It loads the fixed scope and authoritative references, resolves original audio, runs the two existing separator functions, and materializes all three canonical views. Keep preparation resumable with a local per-song ledger and the existing separator cache. Publish one immutable prepared manifest per view only when every candidate has a successful input or a terminal preparation/exclusion record; pending work is not a completed manifest.

Each `crux.prepared-input-view/v1` manifest records the selected IDs/ranks, original 30-member scope digest, `scope_kind` (`smoke` or `pilot`), reference/timing identities, source hashes, view ID, canonicalization revision, separator lock/config identity where applicable, and a relative canonical path/hash or explicit failure for every selected member. Costs and QC evidence are retained separately from semantic input identity.

`prepare-stem-pilot-inputs --smoke` emits separately labeled three-member manifests for exactly the first three ranked IDs, tied to the original scope digest. Normal preparation emits the complete 30-member pilot. The final comparator rejects smoke manifests/cohorts. Because membership is part of input identity, smoke predictions do not share the final pilot's prediction namespace; reuse separator caches only when their per-source/config identities match.

Use the existing three view IDs from the full-mix/separation modules. They name external audio recipes, and may be shared by both models despite their historical `oaf` prefix. The actual separator lock/config and canonical bytes are additionally bound; a view label alone is insufficient.

Add `prepared_input_manifest_path: Path | None = None` to both corpus request dataclasses and `--prepared-input-manifest PATH` to both CLIs. Prepared mode derives membership and view from the manifest and rejects simultaneous include/exclude overrides. Its snapshot/scoring population contains exactly those selected members (30 for pilot, three for smoke), while retaining the authoritative broad reference-manifest identity. Verify manifest lineage before backend startup. Copy verified canonical bytes into the runner's ordinary temporary input location; do not re-encode or delete the shared prepared artifact. A preparation failure becomes a visible failure/exclusion for that member without invoking the model.

Propagate selected view/identity through inference configuration, run ID/header, prediction lookup/publication, resume validation, and cohort reconstruction. Use the existing model mapping and scoring paths unchanged. All new MuScriptor results use the current v3 artifact path; do not combine the historical v2 aggregate with a v3 retry and call it a fresh cohort.

### Identity and resume

Compute a stable `prepared_input_identity_sha256` from fixed membership and source/reference bindings, selected view, canonicalization revision, and separator model/config/environment lock. Exclude paths, timestamps, measured cost, and preparation status. Include this digest in the inference configuration used by the existing prediction cache key. Record the complete immutable manifest SHA in the run identity/provenance. Each cache hit must still match the exact per-song canonical input SHA.

A changed separator/config or runtime cannot reuse another identity's predictions. Correcting a failed preparation produces a new immutable manifest/run; unchanged successful items may reuse predictions only when semantic identity and actual input hashes match. Never overwrite an incompatible prediction under the same key.

Use VM-local `/content` for environments, temporary canonicalization, and filesystem-sensitive working outputs. Add a narrow optional `--checkpoint-mirror PATH` to preparation and both corpus commands, represented by `checkpoint_mirror_dir: Path | None` in requests and excluded from scientific identity. At each existing per-song commit boundary, copy newly completed artifacts to the stable Drive root before copying the snapshot that references them; verify copied bytes. Also mirror final reports and finally/error checkpoints. A mirror failure is reported with retained local progress. Retain the path layout required by existing snapshots. On reconnection, restore that layout and revalidate identities before resume. Avoid relying on Drive FUSE to provide the runner's atomic publication semantics; no generic storage adapter is required.

Same-VM interruption/resume is required. A replacement Colab VM can change the OaF CPU/kernel/interpreter fingerprint: create a distinct cohort when identities differ. In that case regenerate all three OaF views under one new identity for a valid within-model comparison. Keep already compatible sources/stems and any independently compatible model cohort; do not weaken identity checks to promise universal cross-VM reuse.

### Seven paired comparisons

Add `src/benchmark/stem_pilot_comparison.py` and `compare-stem-pilot`. Its explicit six-run input is the two models by three views, plus the frozen scope/reference/timing bindings. Reuse the existing parsers and typed report validators through a small shared evidence-loading seam; do not reimplement scoring or require the older all-model/IDM publication command.

| Comparison | Required identity match |
| --- | --- |
| OaF full mix → Spleeter, full mix → HTDemucs | Same OaF weights/runtime/map/decoding and source/reference/scoring identities; only declared input fields differ. |
| MuScriptor full mix → Spleeter, full mix → HTDemucs | Same MuScriptor weights/runtime/map/decoding and source/reference/scoring identities; only declared input fields differ. |
| OaF → MuScriptor for each of the three views | Same source/reference/scoring and exact canonical input hash for each paired song; model identities differ explicitly. |

Report full selected/success/failure/excluded populations before each pair intersection. Preserve prediction-only class handling from HPA-305. Compute event-micro metrics by pooling TP/FP/FN over the exact paired songs, not averaging song F1. An optional six-way common-success summary may aid comparison but cannot replace individual populations.

Primary outcome is raw ±50 ms event-micro precision/recall/F1. Also publish raw ±30/100 ms, song-macro/class-macro and per-class metrics, paired song/class deltas, and supported timing diagnostics. Keep diagnostically aligned results separate. Report separation, inference, scoring, publication time, real-time factor, available memory observations, storage bytes, and measured/projected cost; count shared separator generation once while also showing per-pipeline separator-plus-model cost.

## Colab workflow

Add `notebooks/stem_benchmark_colab.ipynb`, with setup and calls to named commands only. Scoring, prediction conversion, and comparison logic live in the package.

1. Pin the implementation commit; mount the stable Drive evidence root; read authorized R2/source, Hugging Face, and DagsHub credentials from Colab Secrets. Check source/reference availability, CUDA, checkpoint access, and DagsHub read/write/artifact access before long inference.
2. Provision a Python 3.12 host from the project lock with MuScriptor/MLflow extras, the existing isolated OaF Python 3.11 worker, and isolated separator environments. Produce reproducible separator dependency locks on Colab and use `freeze-separator-runtime` to record real model/environment pairs in the retained evidence. No fixture lock is production evidence.
3. Verify official checkpoints and run the three-song setup/smoke path. OaF stays on CPU; MuScriptor and compatible separator stages use the allocated GPU. Execute stages serially and release model processes between them. A missing GPU/access prerequisite is a blocker, not a reason to silently change the frozen configuration.
4. Prepare the full fixed slate, then run the six cohorts with existing corpus commands and the new prepared-input option. Keep all three OaF cohorts under the same verified runtime identity.
5. Build the seven comparisons and derive the pilot ID from the frozen scope, six final run snapshots, and preparation evidence hashes. Publish six absolute cohorts, write the scientific findings, and freeze the compact summary bundle before publishing it. Verify readback and preserve all run links and evidence hashes in the publication receipt.

Smoke output stays outside the six final cohort publications and cannot alter the fixed membership. Reuse compatible smoke separator artifacts; keep its model predictions in the distinct three-member scope. All scientific execution and acceptance evidence must come from Colab. Repository authoring and review do not substitute for these executions.

## DagsHub publication

Use `publish-mlflow-cohort --scope pilot --experiment crux-benchmark` for all six absolute reports. Add a narrow pilot grouping tag, covered by the projection fingerprint and publication lookup, so this matrix can be selected together without editing already-published runs.

Add one explicit pilot-summary projection/publication for the comparison bundle. It includes the seven pair identities/deltas, exact populations/exclusions, pre-publication execution/cost records, scope and input provenance, the six cohort identities, and the scientific findings. Use the existing `MlflowProjection` and publication transport with a distinct summary search identity; never pretend a paired summary is a cohort. All uploaded artifact bytes and metrics belong to the fingerprint. Reuse serial idempotency and artifact download-back verification. Add only the search-identity flexibility needed for cohort and pilot-summary projections.

Freeze the scientific bundle before summary publication. Its pilot ID binds the final source snapshot/preparation evidence hashes, including recorded execution measurements, and excludes remote run IDs, upload status/timing, and receipts. The findings may link the six already-published cohorts. Store the summary's own URL, final publication elapsed time, readback checks, and screenshot references in a separate retained receipt after upload. Publication retry consumes the exact frozen bytes; it does not regenerate the bundle from mutable resumed snapshots.

Retain the existing five canonical report artifacts per cohort. Upload compact paired CSV/JSON, runtime/storage records, input/scope provenance, and a Markdown findings report for the pilot summary. Source audio, stems, checkpoints, and bulky native predictions remain in the retained Drive/source evidence; MLflow records their identities and authorized evidence references. Do not put them in Git or upload whole audio/weight directories to MLflow.

Read back every expected run, its identity tags, headline and paired metrics, and artifact bytes through the MLflow client from Colab. A second serial publication must resolve to the same completed run IDs. Network failure leaves local scientific results intact and an explicit publication failure; uploading later requires no inference rerun. The task is incomplete until the required DagsHub uploads and readback succeed.

## End-to-end acceptance

- [ ] An agent executes the notebook through MCP on a real managed Colab Linux x86-64 runtime. Setup, model/separator inference, scoring, comparisons, and upload are observed; fixtures and historic workstation results cannot satisfy this criterion.
- [ ] Frozen membership and reference/source identities are verified before new scores. Six cohorts account for all 30 candidates with success or explicit failure/exclusion; no member disappears because separation or inference failed.
- [ ] Both models consume identical canonical bytes for each song/view. OaF's three views use the same TF2 runtime identity; MuScriptor's three views use the same locked configuration and preserve repeated hits.
- [ ] All seven comparisons pass identity checks and report exact intersections/exclusions. Real pilot comparisons have nonempty paired populations; zero-success or unexecuted stages are blocked/failed, not successful evidence. The primary raw ±50 ms result and supporting views reconcile to typed reports.
- [ ] A controlled Colab interruption/resume retains completed input/prediction bytes and skips compatible completed work. Changed input/config/runtime tests reject stale reuse. Drive restore of retained artifacts is verified; a changed runtime is explicitly a new cohort.
- [ ] Six absolute cohort runs and one distinct pilot-summary run are present in DagsHub MLflow with pilot grouping, metrics, provenance, and compact report artifacts. Fresh readback matches local reports; repeat publication creates no duplicate completed runs.
- [ ] MCP captures the completed Colab workflow and a DagsHub screenshot showing the six model/input labels and their comparison results. No product UI mockup or native-platform matrix is needed; no human sign-off is required.
- [ ] A concise measured findings report links the retained evidence and DagsHub runs, names classes/songs helped or harmed, includes runtime/storage and reference limitations, and recommends whether a larger stem experiment is justified.

## Boundaries and references

This task has no model/separator training, tuning, IDM work, production backend replacement, full-corpus separator sweep, new dashboard, scheduler, distributed workers, or general experiment framework. It does not migrate historical artifacts or claim TF1/TF2 equivalence. Existing MLflow transport restrictions are reused without an additional hardening project.

Primary references: the source files above; [OaF Colab setup](../../../experiments/oaf_tf215/README.md); [existing MLflow workflow](../../benchmark/mlflow.md); [DagsHub MLflow configuration](https://dagshub.com/docs/integration_guide/mlflow_tracking/); [Colab resource and persistence constraints](https://research.google.com/colaboratory/faq.html).
