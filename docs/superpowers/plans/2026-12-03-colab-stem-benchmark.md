# Colab Drum-Stem Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking. Continue implementation and evidence on the same task PR.

**Goal:** Run the fixed OaF/MuScriptor × full-mix/Spleeter/HTDemucs pilot entirely on Colab and verify its results in DagsHub MLflow.

**Architecture:** Prepare shared canonical input-view manifests and feed them to the existing corpus runners. Reuse the scorer and paired-report helpers; publish six normal cohorts and one explicit comparison summary through the existing MLflow transport.

**Tech Stack:** Python 3.12 host, isolated Python 3.11 / TensorFlow CPU 2.15.1 OaF worker, locked CUDA/float32 MuScriptor medium, Spleeter 2.4.2, Demucs 4.1.0, Google Colab, Drive evidence retention, DagsHub MLflow.

**Spec:** [2026-12-03-colab-stem-benchmark-design.md](../specs/2026-12-03-colab-stem-benchmark-design.md).

## Global constraints

- One task and one PR, including this plan, implementation, notebook, and measured findings. Initial scope is the fixed 30-song candidate pilot and six model/input cohorts.
- All environment setup, separation, transcription, scoring, benchmark verification, and MLflow publication for this experiment run on managed Google Colab.
- DagsHub destination: `https://dagshub.com/cwchanap/Crux.mlflow`; experiment: `crux-benchmark`.
- No tuning, checkpoint substitution, fabricated reviewed-reference metadata, historical TF1 control substitution, new scorer, or third inference loop.
- Use the existing canonical audio recipe, model locks/mappings, and 30/50/100 ms scoring. Raw ±50 ms event-micro F1 is primary; aligned scores are diagnostic.
- No human acceptance. Actual backend E2E runs through MCP on Colab; MCP also verifies the DagsHub display and remote contents.

## Review focus

1. A separator/config change under the same view label must change prediction identity; altered canonical bytes must reject cache reuse. Covered by Tasks 1–2.
2. A failed stem must not remove its song from full-mix or stem populations, or cause silent replacement. Covered by Tasks 1–3.
3. TF2 runtime identity may change on a new Colab VM; no mixed-runtime within-model comparison or unconditional resume claim. Covered by Tasks 2 and 5.
4. Different success populations must not inflate paired micro-F1 or hide prediction-only class rows/repeated MuScriptor hits. Covered by Tasks 2–3.
5. An upload can fail after inference succeeds, or a finalize response can be lost; publication retry must preserve scientific outputs and avoid duplicate completed runs. Covered by Tasks 4–5.

## File responsibilities

| Files | Responsibility |
| --- | --- |
| New `src/benchmark/stem_pilot_inputs.py` | Fixed-slate preparation, small prepared-view manifest contract, shared canonical input loading. |
| `src/benchmark/oaf_corpus_run.py`, `muscriptor_corpus_run.py`, `durability.py`, `src/cli/benchmark.py` | Optional prepared-input seam, end-to-end identity propagation, and per-song checkpoint mirroring in existing runners/CLIs. |
| `src/benchmark/published_comparison.py`, `muscriptor_comparison.py`; new `stem_pilot_comparison.py` | Share existing evidence loading; implement the seven explicitly named comparisons. |
| `src/benchmark/mlflow_export.py`; new `stem_pilot_mlflow.py`; CLI | Pilot grouping and one comparison projection using the established publisher. |
| New `notebooks/stem_benchmark_colab.ipynb`, `docs/benchmark/stem-pilot-colab.md`, separator dependency locks | Reproducible Colab setup and command orchestration. Actual host/model lock companions live in retained execution evidence. |
| Focused tests under `tests/benchmark/` and `tests/cli/` | Prepared identities, runner behavior, comparison populations, publication recovery, notebook command wiring. |

Exact helper extraction boundaries may follow nearby project style. Do not restructure entire existing runner/comparison files. New public functions below are proposed interfaces, not claims about existing commands.

## Task 1 — Prepare the fixed shared inputs

**Files:** Create `src/benchmark/stem_pilot_inputs.py` and `tests/benchmark/test_stem_pilot_inputs.py`; modify `src/benchmark/durability.py` and `src/cli/benchmark.py`; add Colab-built separator dependency locks under `runtime/separators/{spleeter,htdemucs}/` with the notebook setup in Task 5.

**Interfaces:**

```python
prepare_stem_pilot_inputs(request: StemPilotInputsRequest) -> StemPilotInputsOutcome
load_prepared_input_view(path: Path) -> PreparedInputView
materialize_prepared_input(
    view: PreparedInputView, *, simfile_id: int,
    source_audio: ResolvedSourceAudio, output_path: Path,
    input_root: Path, max_input_audio_frames: int | None,
) -> CanonicalAudio
```

`StemPilotInputsRequest` contains the fixed scope path, reference/timing manifest paths, source cache/output roots, the two explicit separator lock/interpreter/model-root inputs, `smoke: bool = False`, and `checkpoint_mirror_dir: Path | None = None`. `PreparedInputView` contains the stable semantic identity, immutable manifest SHA, view ID, scope kind, fixed membership/lineage, and per-song ready/failure rows. `StemPilotInputsOutcome` returns the three manifest paths plus preparation counts/cost evidence. Use schema `crux.prepared-input-view/v1` and the existing frozen dataclass/request conventions; no plugin registry.

- [ ] Write focused fixtures for 30-member scope binding, exact first-three smoke membership, mismatched scope/reference hashes, deterministic view identity, changed separator lock identity, one preparation failure, interrupted preparation, and exact canonical-byte preservation.
- [ ] Implement the spec's bounded scope/reference recovery and validation. Reuse `load_reference_set_manifest`, `load_reference_timing_manifest`, `preflight_reference_mappings`, and `resolve_source_audio`. Do not claim missing source evidence has been recovered in this planning commit.
- [ ] Reuse `attest_separator_runtime`, `run_spleeter_drums`, `run_htdemucs_drums`, `materialize_full_mix_audio`, and `materialize_derived_audio`; keep timing/QC and failures. Finalize immutable manifests after all selected rows are terminal. Record relative paths; keep writable checkpoints separate.
- [ ] Implement semantic identity independently of preparation timestamps/status/cost/path, and bind the complete finalized manifest SHA to provenance. `materialize_prepared_input` verifies and copies canonical bytes into the existing runner temp root, then calls `load_materialized_audio`.
- [ ] Add `mirror_checkpoint_files(paths: tuple[Path, ...], *, output_root: Path, mirror_root: Path, snapshot_path: Path) -> None` in `durability.py`. Copy newly completed relative artifacts before their referring snapshot and verify copied bytes. Use it after preparation commits; test ordering, verified restore, and surfaced copy failure. The mirror path is operational metadata, never scientific identity.
- [ ] Expose `crux benchmark prepare-stem-pilot-inputs` with explicit inputs, `--smoke`, and `--checkpoint-mirror`. Smoke produces separately labeled three-member manifests bound to the original scope; normal preparation produces 30 members. Add a CLI test proving failed preparation never becomes a silently shorter population. Verify on Colab with `uv run pytest tests/benchmark/test_stem_pilot_inputs.py -q`, then commit this unit of work on the task branch.

## Task 2 — Feed both existing corpus runners

**Files:** Modify `src/benchmark/oaf_corpus_run.py`, `src/benchmark/muscriptor_corpus_run.py`, `src/benchmark/durability.py`, `src/cli/benchmark.py`, and their existing focused tests. Add `tests/benchmark/test_prepared_input_runs.py` if joint fixtures avoid duplication.

**Interfaces:** Add `prepared_input_manifest_path: Path | None = None` and `checkpoint_mirror_dir: Path | None = None` to `OafCorpusRunRequest` and `MuscriptorCorpusRunRequest`; both existing CLIs accept `--prepared-input-manifest PATH` and `--checkpoint-mirror PATH`. Membership and selected view come from `PreparedInputView`. Reuse Task 1's `mirror_checkpoint_files`; exclude the mirror path from scientific identity. Existing full-mix calls remain the ordinary no-manifest path.

- [ ] Add behavioral tests for each model with full-mix and both stem manifests; reject simultaneous include/exclude overrides or mismatched source/reference/timing before backend startup. In prepared mode, snapshot/scoring rows are exactly the selected 30 pilot or three smoke members, retaining the authoritative broad-manifest identity.
- [ ] Load and validate prepared identity once in preflight. Thread selected view and `prepared_input_identity_sha256` through inference configuration, its validation/hash, run key/header, per-song publication, resume comparisons, and cohort reconstruction. Put the complete manifest SHA in the run identity. Do not only change the materialization branch.
- [ ] Route prepared input through Task 1's copy/validate seam and retain existing inference, mapping, checkpointing, failure policy, and report generation. Keep per-row preparation failures visible without model calls for those rows.
- [ ] Wire Task 1's checkpoint mirror helper to existing corpus per-song commit boundaries, final reports, and error/finally snapshots. Test that a resumed runner sees complete mirrored predictions and that mirror failures preserve local completed work; no new storage framework.
- [ ] Exercise OaF through `backend="oaf-tf215"` and its current runtime preparation; retain the actual runtime fingerprint in all three OaF configurations. Preserve MuScriptor v3 repeated native hits through scoring; no MIDI-only conversion or deduplication.
- [ ] Add resume tests: unchanged prediction bytes/call counts, changed separator identity gets another cache namespace, corrupted input hash fails reuse, completed shared inputs survive temp cleanup, changed OaF runtime cannot reuse stale predictions, one corrected failed row does not erase compatible other caches.
- [ ] Run focused runner/artifact tests in the Colab host environment and check CLI help lists the new option on both commands. Commit the runner seam; do not add an inference framework or rewrite the historical separation runner.

## Task 3 — Compare the six cohorts

**Files:** Create `src/benchmark/stem_pilot_comparison.py` and `tests/benchmark/test_stem_pilot_comparison.py`; modify `published_comparison.py`, `muscriptor_comparison.py`, and CLI only for shared loading and the new command.

**Interfaces:** Extract `load_corpus_run_evidence(run_path: Path) -> PublishedCorpusEvidence` from the existing validated corpus/report loading path. Its result retains parsed snapshot identity/items and typed `PublishedCohortReports`, including TP/FP/FN. Add `compare_stem_pilot(request: StemPilotComparisonRequest) -> StemPilotComparisonOutcome`; the request names all six run paths, fixed scope/reference/timing, and output directory. The outcome returns the comparison bundle and exact pair counts.

- [ ] Add fixtures covering all seven pairs, rejection of smoke/partial-slate cohorts as final pilot input, unequal success populations, zero pair intersection, canonical hash mismatch, wrong runtime/reference/scoring identity, and the HPA-305 prediction-only class asymmetry.
- [ ] Extract only the evidence loader needed by current/new callers, preserving existing validation. The new comparator accepts explicit TF2 OaF and locked MuScriptor; it does not require the historical TF1/IDM omnibus.
- [ ] Reuse `pairable_success_ids`, `paired_song_rows`, `paired_class_rows`, `comparison_summary`, and `write_comparison_artifacts`. Same-input cross-model pairs require identical canonical hashes. Within-model pairs permit only declared view/prepared-input identity fields to vary; compare the remainder of the inference/runtime/model configuration exactly.
- [ ] Reuse `aggregate_paired_event_micro` to pool counts on each exact intersection. Pin a fixture where pooled F1 differs from the mean song F1. Publish counts before deltas and retain failure/exclusion IDs, not only totals.
- [ ] Write one deterministic bundle with seven comparisons, six cohort identities, fixed scope/input provenance, runtime/storage records, and a Markdown summary. Define its `pilot_id` from the fixed scope, final six run-snapshot hashes, and frozen preparation evidence hashes, including execution measurements. Exclude remote run IDs, upload receipts/status, and publication timing to avoid a circular identity. Task 5 adds scientific findings and freezes the final bundle before upload.
- [ ] Expose `compare-stem-pilot`, run the focused comparison tests in Colab, and commit. The comparison reads persisted reports and never invokes model inference.

## Task 4 — Publish the complete experiment to DagsHub

**Files:** Create `src/benchmark/stem_pilot_mlflow.py`, `tests/benchmark/test_stem_pilot_mlflow.py`; modify `mlflow_export.py`, `tests/benchmark/test_mlflow_export.py`, and CLI; update `docs/benchmark/mlflow.md`.

**Interfaces:** Add optional `pilot_id` to cohort projection/CLI and include it in the projection fingerprint and search identity when provided. Add `build_stem_pilot_mlflow_projection(bundle_dir: Path) -> MlflowProjection` and `publish-mlflow-stem-pilot --bundle PATH --experiment NAME`. Extend `MlflowProjection` with the concrete search-tag keys needed by these two publication shapes; reuse `publish_mlflow_projection` and the existing artifact transport.

- [ ] Specify the cohort search identity as existing cohort/version/scope plus `crux.pilot_id` when supplied. Summary lookup uses pilot ID/projection version/scope and `crux.record_type=paired_summary`, without a fictitious cohort ID. Preserve ordinary cohort publishing.
- [ ] Add the narrow pilot grouping tag to each of the six cohort projections before fingerprinting. Build a separate summary projection with paired aggregate metrics, populations/exclusions, per-model/view runtime/storage measurements, scope/reference/input/model identities, and compact CSV/JSON/Markdown artifacts. Record six MLflow cohort run IDs in the publication receipt after successful cohort publication.
- [ ] Cover all summary artifact bytes and metrics in its fingerprint. Use distinct flat artifact basenames or one deterministic compact comparison bundle, keeping `PublishedArtifact`/transport semantics. Do not append untracked artifacts to a completed cohort run or upload audio/model directories.
- [ ] Test six cohort publications plus one summary, repeat invocation with the same run IDs, changed bundle fingerprint conflict, interrupted/failing publication, and metric/artifact readback. Keep existing uncertain-finalize recovery semantics.
- [ ] Expose the two CLI additions and run focused MLflow tests in Colab. Commit the publication work. Real remote verification is Task 5; mocked client success does not satisfy it.

## Task 5 — Colab workflow and real end-to-end evidence

**Files:** Create `notebooks/stem_benchmark_colab.ipynb`, `docs/benchmark/stem-pilot-colab.md`, focused notebook command-wiring tests, and `docs/benchmark/colab-stem-pilot-findings.md` after measured results exist. Complete real separator dependency locks with Task 1. Add only a small notebook-specific checkpoint copy helper if needed for per-song persistence.

- [ ] Build the notebook around a pinned source commit, stable Drive evidence directory, VM-local work root, and Colab Secrets. Use existing project extras/lock for the 3.12 host and `experiments/oaf_tf215/requirements.lock`/builder for the 3.11 CPU worker. Provision isolated separator environments from Colab-verified dependency locks and freeze actual runtime/model lock pairs into retained evidence before scoring.
- [ ] Preflight R2 or authorized retained source cache, exact scope/reference/event bodies, gated MuScriptor checkpoint access, CUDA, disk space, and authenticated DagsHub tracking/artifact operations. Invoke preparation with `--smoke`, then all six model/view combinations on its first-three manifests; record setup compatibility, separation/model time and memory, and projected total work. Smoke outputs stay outside final pilot publications; reuse compatible separated audio, not differently scoped model predictions. A missing prerequisite is clearly blocked; do not substitute another model/device or source slate.
- [ ] Add named stages: prepare shared inputs; OaF full mix/Spleeter/HTDemucs with `--backend oaf-tf215`; MuScriptor full mix/Spleeter/HTDemucs; compare; publish six cohorts with `--scope pilot --pilot-id`; publish summary; verify remote results. Every inference stage uses `--prepared-input-manifest`; notebook cells contain calls/configuration only.
- [ ] Run stages serially, releasing model workers between stages. Set `--checkpoint-mirror` for preparation and all inference stages to copy committed progress to Drive after each song, preserving the working-path layout. Do not depend on a notebook `finally` block alone for VM loss. Restore locally and verify copied hashes before resume.
- [ ] Through MCP, execute a controlled interruption during actual pilot work, restore the retained state in Colab, and resume with matching identities. Verify completed prediction bytes and unchanged backend/separator call counts for completed work. Inspect the behavior on identity mismatch with a focused test; a new-VM identity change starts a distinct cohort and requires internally consistent three-view OaF results.
- [ ] Complete all six fixed cohorts and seven comparisons on Colab. Account for all 30 candidates; require nonempty real paired populations. Record exact implementation/runtime/model/manifest identities, pipeline stage times, failures, exclusions, canonical hashes, and durable evidence locations.
- [ ] Derive the pilot ID from frozen scientific evidence; publish the six absolute cohorts. Write the measured findings and compact summary bundle, optionally linking those six known run URLs. Freeze that bundle, including its findings Markdown, before summary publication. Do not include the summary's own URL or final publication duration in its fingerprinted contents.
- [ ] Publish the frozen summary to DagsHub from Colab. Use `MlflowClient` to fetch all seven resulting runs, compare grouping/identity tags and exact counts, compare floating-point metric values to canonical values at the publisher's numeric precision, and download/hash every expected compact artifact. Repeat publication from the exact frozen bytes; assert the same seven completed run IDs. Write a separate retained receipt for the seven remote IDs/URLs, publication elapsed time, readback status, and later screenshot references.
- [ ] Use MCP to capture the completed notebook and the DagsHub experiment table/comparison showing the six model/view labels. This is the requested screenshot visual check for the user-facing results surface; no native-platform or human-acceptance step.
- [ ] Commit the already-published scientific findings with raw ±50 ms results first, supporting tolerances/classes, paired exclusions, runtime/storage tradeoffs, reference-quality limits, and reproducibility hashes. Put a short link to the separately retained publication receipt in the PR evidence section, leaving the frozen uploaded findings bytes unchanged. Recommend whether a larger experiment is justified without initiating a full-corpus sweep. Keep bulky artifacts and credentials out of Git; retain them in the authorized evidence root.
- [ ] Run the touched test suites, `uv run ruff check .`, `uv run ruff format --check src tests`, and `uv run pylint --errors-only src` in the Colab host environment. Verify every design acceptance checkbox against actual MCP evidence before marking the task complete. Continue on this PR; do not close the ticket merely because runner code merged.

## Operator command shape

These illustrate the proposed interface; implement and verify their actual CLI help in the tasks above. The manifests and runtime variables refer to validated Colab outputs, not placeholders to be committed as evidence.

```bash
crux benchmark run-oaf-corpus \
  --backend oaf-tf215 --python311 "$OAF_PYTHON" \
  --runtime-root "$OAF_RUNTIME" --checkpoint-cache "$CHECKPOINT_CACHE" \
  --manifest "$REFERENCE_MANIFEST" --timing-manifest "$TIMING_MANIFEST" \
  --cache-dir "$SOURCE_CACHE" --output-dir "$OAF_VIEW_OUTPUT" \
  --prepared-input-manifest "$VIEW_MANIFEST" \
  --checkpoint-mirror "$OAF_DRIVE_MIRROR" --resume

crux benchmark run-muscriptor-corpus \
  --manifest "$REFERENCE_MANIFEST" --timing-manifest "$TIMING_MANIFEST" \
  --cache-dir "$SOURCE_CACHE" --output-dir "$MUSCRIPTOR_VIEW_OUTPUT" \
  --prepared-input-manifest "$VIEW_MANIFEST" \
  --checkpoint-mirror "$MUSCRIPTOR_DRIVE_MIRROR" --resume

crux benchmark publish-mlflow-cohort \
  --reports "$COHORT_REPORTS" --scope pilot \
  --pilot-id "$PILOT_ID" --experiment crux-benchmark

crux benchmark publish-mlflow-stem-pilot \
  --bundle "$COMPARISON_BUNDLE" --experiment crux-benchmark
```

Keep `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, and `MLFLOW_TRACKING_PASSWORD` in the notebook process environment populated from Colab Secrets; do not print credentials or rely on a separate `!export` shell to configure later cells.

## Planning verification and completion record

Planning verification consists of checking this design against current main, validating file/interface references, independent review, and `git diff --check`. No scientific run, Colab provisioning, remote MLflow upload, measured stem accuracy, or implementation test result is claimed by the planning commit. Execution records belong in the final findings and durable evidence receipt as Task 5 completes.
