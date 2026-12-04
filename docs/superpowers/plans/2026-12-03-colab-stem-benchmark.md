# Colab Drum-Stem Benchmark Implementation Plan

> **For agentic workers:** Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Continue implementation and evidence on the same task PR.

**Goal:** Benchmark OaF/MuScriptor × full mix/Spleeter/HTDemucs on the fixed 30 candidates, entirely on managed Colab, with verified DagsHub MLflow results.

**Architecture:** One prepared-input envelope over existing input manifests feeds both existing corpus runners. Extend the existing comparator for seven pair calls. Reuse the MLflow transport for six cohort projections and one machine-generated summary.

**Spec:** [2026-12-03-colab-stem-benchmark-design.md](../specs/2026-12-03-colab-stem-benchmark-design.md). Revised after the [2026-12-04 review](https://github.com/cwchanap/Crux/pull/40#pullrequestreview-6184797347) and [re-review](https://github.com/cwchanap/Crux/pull/40#pullrequestreview-6192902748).

## Delivery constraints

- One task/PR includes design, implementation, notebook, tests, and measured findings. All scientific execution, setup, implementation tests, E2E verification, and publication take place on Colab.
- Use the exact scope/reference/timing anchors and locked models in the spec. Label the candidate references honestly. No tuning, automatic full-corpus sweep, TF1 historical control substitution, third inference loop, or new scorer.
- OaF's three views run back-to-back on one CPU runtime. Separation and MuScriptor use a GPU runtime. Sessions share retained evidence through Drive and need not run concurrently.
- Working files stay VM-local; a notebook sync loop and successful stage-end syncs persist them. No package mirror API.
- DagsHub: `https://dagshub.com/cwchanap/Crux.mlflow`, experiment `crux-benchmark`. MCP verifies real execution and remote results; there is no human acceptance gate.
- The spec's expansion screen is fixed before scores: at least 24 defined song pairs, at least +0.02 pooled raw ±50 ms F1 on that same set, and at least 60% song wins. Report all four stem comparisons and costs; no automatic expansion.

## File responsibilities

| Files | Changes |
| --- | --- |
| New `notebooks/stem_benchmark_colab.ipynb`, `docs/benchmark/stem-pilot-colab.md`, separator dependency locks | Start with the feasibility spike; grow into CPU/GPU workflow, notebook-owned sync, and verification. |
| New `src/benchmark/stem_pilot_inputs.py`; existing `input_view.py` for shared view constants | Envelope preparation/loading and one per-view metrics/progress sidecar; consolidate existing view IDs, reuse `InputViewManifest` validation, canonicalization, and separator caches. |
| `oaf_corpus_run.py`, `muscriptor_corpus_run.py`, `src/cli/benchmark.py` | Prepared-input option, actual view propagation, separator-lock inference identity, prepared-manifest run identity. |
| `muscriptor_comparison.py`, narrow changes to `published_comparison.py` | Two explicit comparison modes, retain typed counts, pooled metrics, win/tie/loss, and deterministic outputs. |
| `mlflow_export.py`; new `stem_pilot_mlflow.py`; CLI | Upfront scope grouping and a distinct summary projection through existing transport. |
| Existing `tests/benchmark/` suites and `tests/test_cli_benchmark.py` | Focused behavioral and command-wiring checks. |
| `docs/benchmark/colab-stem-pilot-findings.md` | Written findings, seven remote run links, and acceptance evidence after execution. |

No new comparator module, shared evidence-loader extraction, storage adapter, smoke schema, composite prediction digest, or separate publication receipt.

## Task 0 — Prove Colab feasibility before package changes

**Files:** Begin the notebook and runbook; create Colab-verified dependency locks under `runtime/separators/{spleeter,htdemucs}/`. Use existing package code throughout this spike.

- [ ] Pin the source commit. Read authorized source/R2, Hugging Face, and DagsHub credentials from Colab Secrets without logging them. Recover and hash the original ranked scope and complete reference/timing/event evidence required by current broad-manifest preflight. Resolve the first three ranked source files.
- [ ] On a CPU session provision the Python 3.12 project host and existing isolated Python 3.11 TF CPU 2.15.1 worker using `experiments/oaf_tf215/requirements.lock` and builder. Verify official OaF weights. On a GPU session provision the locked MuScriptor medium configuration and isolated Spleeter 2.4.2 / Demucs 4.1.0 environments; confirm CUDA and checkpoint access.
- [ ] Commit hash-pinned Linux x86-64 `requirements.lock` files in `runtime/separators/{spleeter,htdemucs}/`; record exact Python patch versions and fixed `/content` venv/interpreter paths, provision using `uv python install` and locked installs. Populate the verified model roots, then run the standalone `freeze-separator-runtime` command for each separator. Retain the immutable `model.json` plus required sibling `environment.json` together in each evidence directory. These are runtime attestation pairs, not dependency locks. Recreate each venv from scratch at the same path and require successful `attest_separator_runtime` against the original pair (and a real separator call as below); diagnose any failure before new package code. No fixture locks or relaxed attestation.
- [ ] Run existing `crux benchmark run-oaf-corpus --backend oaf-tf215` and `run-muscriptor-corpus` on the first three IDs using three repeated `--include-simfile-id ID` flags. Keep one output/cache root per model for later reuse. Call `run_spleeter_drums` and `run_htdemucs_drums` once each on the first-ranked source; record QC, stage times, memory observations, and projected final work.
- [ ] Exercise the existing MLflow client against DagsHub with a small clearly labeled setup run/artifact; verify readback. Keep setup runs outside final pilot grouping. Verify a VM-local-to-Drive `rsync -a` copy and restore on the actual mount.
- [ ] Record feasibility results and concrete blockers in the runbook/evidence. This spike proves environments and data access, not six-cell stem inference. Resolve an installation/evidence blocker before proceeding; do not silently change frozen models or the slate. Commit setup on this PR.

## Task 1 — Prepare shared input manifests

**Files:** New `src/benchmark/stem_pilot_inputs.py`, `tests/benchmark/test_stem_pilot_inputs.py`; existing CLI and input-view helpers.

**Interface:** `prepare-stem-pilot-inputs` takes scope, reference/timing manifests, source cache, output root, and the explicit separator locks/interpreters/model roots verified in Task 0. Optional `--limit N` selects the first N ranked IDs; omission selects all 30.

- [ ] Consolidate the existing full-mix/Spleeter/HTDemucs view-ID literals in `input_view.py` and use the closed set in both runners and existing separation callers. Define the envelope from the spec: scope digest, explicit selected membership, view, separator-lock digest when applicable, reference/timing digests, and ready/failure rows. A ready row embeds the existing `InputViewManifest` payload. Parse it with `parse_input_view_manifest`; verify header/row lineage without a new audio validator.
- [ ] Reuse reference/timing loaders, `preflight_reference_mappings`, `resolve_source_audio`, separator runtime attestation/execution/cache, and existing canonicalizers. Keep one per-view preparation metrics/progress JSON updated per song with `atomic_replace_bytes`: dispositions, cold separation time if measured, storage/QC and cache hits. Publish final manifests only when every selected row is ready or failed, retaining original ranks and failure IDs; freeze the sidecar evidence used for reporting separately from input identity.
- [ ] Implement the thin prepared-audio materializer: copy canonical bytes to the runner temp path and call `load_derived_audio_bytes` with the parsed row and resolved source bytes. Store `source_path` relative to the verified corpus cache root (`sha256/<first-two-hex>/<sha256>`, using `validate_relative_cache_path`) and `input_audio_path` relative to the prepared root. Check source bytes/identity against the authoritative resolver and row view against the envelope; preserve shared inputs during cleanup. Use the single sidecar above for timing/storage/QC, not a second file.
- [ ] Cover exact 30-member selection, `--limit 3`, bad scope/reference lineage, changed separator lock, failure retention, interrupted preparation/cache reuse, and byte-preserving materialization, portable cache-relative source paths after root relocation, and preserved cold metrics/cache-hit status. Add CLI coverage in `tests/test_cli_benchmark.py`.
- [ ] Run focused tests on Colab, then commit this unit. No `--smoke`, `scope_kind`, or checkpoint-mirror flags.

## Task 2 — Extend both existing runners

**Files:** `oaf_corpus_run.py`, `muscriptor_corpus_run.py`, existing runner/artifact tests, CLI tests.

**Interface:** Add `prepared_input_manifest_path: Path | None = None` to both requests and `--prepared-input-manifest PATH` to both CLIs.

- [ ] Derive default include IDs from prepared membership and reuse existing include/exclude selection. Reject explicit IDs outside that membership. Snapshot/scoring rows are exactly the effective selection; retain the authoritative broad reference identity. A failed preparation row remains visible without invoking the model. Register `prepared_input_failed` → `inference_failed` in both `RUNNER_FAILURE_TO_COHORT_REASON` tables; retain the detailed cause on the row. Test that published `items.csv` and summaries do not misclassify preparation failures as backend unavailable.
- [ ] Add only `separator_lock_sha256` to derived-view inference configurations and their closed-key validators. Both `inference_config_sha256` functions must accept only the closed three-view set, require a valid SHA-256 for derived views, and forbid the field on full mix. Test missing/extra/invalid lock and unknown view rejection; full-mix configs retain their current keys. Reuse the separator lock's existing model/command/environment binding and the prediction path's existing per-song source/model/config keys.
- [ ] Add the prepared-manifest SHA to run ID/header and resume validation; propagate actual view through config, run/header, publication, cohort reconstruction, materialization, and artifact checks. Relax MuScriptor's full-mix-only checks only for validated supported views. Do not put membership, references, or timing manifests into prediction identity.
- [ ] Reuse inference, mapping, scoring, failure handling, and snapshots. Keep OaF's actual TF2 runtime hash and MuScriptor v3 native multiplicity. Test one failed preparation in an otherwise successful matrix: terminal partial (`exit_code=1`, `overall_status=partial`, no completed timestamp) must still yield full requested membership and valid reports. The notebook treats exit 0/1 as candidate evidence only after checking snapshot status, exact membership, terminal dispositions and report reconciliation; exit 2, failed/pending or invalid evidence is blocked. This applies to both three-ID checks and final 30-ID cohorts; summary publication still requires all seven nonempty pairs.
- [ ] Test cross-membership/reference reuse under one per-model cache root, changed separator-lock namespaces, canonical-byte mismatch rejection, preserved shared inputs, failed-row recovery, and OaF runtime mismatch. Distinguish cached rows with unavailable historic timing from measured cold inference.
- [ ] Run focused suites on Colab. Then prepare `--limit 3` inputs and execute all six model/view combinations through the new seam, using existing include selection as needed. Record this real integration evidence separately from the final pilot. Reuse compatible cached work; do not claim Task 0 already proved stem inference. Commit.

## Task 3 — Extend the existing paired comparator

**Files:** `muscriptor_comparison.py`, `published_comparison.py` only where shared rendering needs changes, their existing tests, and CLI.

- [ ] Extend the existing comparison request/function/CLI with explicit `same-input` and `same-model` modes and neutral left/right paths/labels. Update callers/tests together; do not add another comparator or extract the loader.
- [ ] Accept `OAF_TF215_BACKEND_ID` in the same-input mode. Require equal view/source/reference/timing/scoring identities and identical paired input bytes. Same-model mode requires equal backend/model/lock/map/config and runtime where recorded (OaF TF2 runtime SHA is mandatory); only view and separator-lock fields differ. MuScriptor retains the same locked configuration and recorded Colab environment. Add runtime/config fields to `_RunIdentity`.
- [ ] Add `scope_path: Path | None = None` to `ComparisonRequest` and `--scope PATH` to `compare-oaf-muscriptor`. Pilot calls supply it, validate the original scope SHA from the spec, read `ranked_simfile_ids`, and require both run populations equal the exact 30 unique IDs. Reject combination with `--subset-manifest`, three-ID or different 30-ID populations. Admit terminal `partial` as well as `complete` with reconciled reports and reject failed/pending evidence for this scope; do not demand `completed_at` on partial.
- [ ] Keep `_load_evidence` in place and retain typed `PublishedCohortReports` in `_RunEvidence`. Retain each snapshot item's `source_duration_sec` in `_RunItem` and require equal positive finite recorded durations per paired song. Reuse `aggregate_paired_event_micro` with this validated duration mapping and exact paired IDs; the current reduced song rows do not retain counts. Test a fixture where pooled F1 differs from mean song F1.
- [ ] Use existing pairing and label-aware output helpers, disabling identical-input-hash matching only in same-model mode. Collect sorted failure/exclusion IDs alongside `pairable_success_ids`' count map (including both-side failures, one-sided success, and source mismatch); fail before writing a successful pilot comparison on empty intersection. Preserve prediction-only class exclusions and their counts. Replace the comparator's duplicated writer with `write_comparison_artifacts` for neutral CSV headers. Add primary raw ±50 ms, supporting tolerances, and separate aligned diagnostics. Per-class comparisons are `paired_per_class.csv` plus delta aggregates, not a new per-class pooled scorer; absolute per-class scores are in the cohort reports.
- [ ] Derive primary win/tie/loss and undefined counts from existing six-decimal song deltas. Apply the spec's 24/+0.02/60% screen on the same defined-score set; report any difference from the full success intersection. Test boundary values, undefined scores, and insufficient coverage.
- [ ] Drive the seven exact pairs from a fixed list in the notebook. Record labeled cohort IDs/snapshot hashes, scope/input identities, and run-derived model runtime values. Preparation/storage cost aggregation belongs only in Task 4, which sees all three view sidecars and can deduplicate shared separation cost. Outputs contain stable digests/IDs and recorded measurements, not current timestamps, publication URLs, or absolute workspace paths.
- [ ] Test identity/duration mismatches, exact scope SHA and populations, terminal partial vs failed/pending runs, sorted failure/exclusion IDs, zero-intersection rejection, label-aware output, both modes, and byte-identical regeneration from identical evidence into different output directories. Run focused tests on Colab and commit.

## Task 4 — Publish six cohorts and one summary

**Files:** `mlflow_export.py`, new `stem_pilot_mlflow.py`, focused MLflow tests, CLI, and `docs/benchmark/mlflow.md`.

- [ ] Add optional `--pilot-scope-sha256` to cohort publication. Use `crux.pilot_scope_sha256` for upfront grouping in tags and fingerprint when supplied, NOT in search keys. Keep the existing cohort/version/scope 3-tuple for both tagged and untagged cohorts. Test publication in both tag-change orderings against a finished run: `run_conflict`, not duplicate creation. Each cohort can still publish independently.
- [ ] Implement the explicit stem-pilot summary projection and CLI over the seven deterministic comparison outputs and final per-view metrics/progress sidecars. Validate their six-cohort mapping, scope, manifest/lock identities, terminal complete/partial run status and reconciled reports; reject failed/pending or empty pair evidence. Aggregate preparation/storage costs once here (shared separation charged once, per-pipeline costs separately). Derive `comparison_id` from comparison version, scope, ordered six labeled cohort IDs/final snapshot hashes, and the hashes of the finalized preparation metrics evidence actually used; scope grouping alone is not unique.
- [ ] Extend `MlflowProjection` only with the concrete search-tag keys needed for cohorts and this summary. Summary lookup uses comparison ID, version/scope, and `crux.record_type=paired_summary`, without a fictitious cohort ID.
- [ ] Publish existing five artifacts per valid cohort, including terminal partials. Summary metrics/artifacts cover comparisons, populations, decision counts, provenance, separation/model/runtime/storage measurements. Add `staged_summary_snapshot` in `stem_pilot_mlflow.py` following `staged_report_snapshot`: copy each pair's four files to `<pair_label>__<filename>` in the temporary directory before building the projection, include other uniquely named summary artifacts, and keep the context open through upload. Validate and fingerprint those staged bytes, serially after report generation. Add a duplicate-basename guard in `_stage_verified_artifacts` before copying into the flat staging directory; fail rather than overwrite. Keep hand-written findings and remote run links out of projection content.
- [ ] Reuse existing publication/fingerprint/artifact-download verification and uncertain-finalize recovery. Test different summaries sharing one scope, repeat identical bytes, changed evidence conflicts, interrupted upload, and duplicate-basename rejection; verify all 28 pair artifacts survive staging and download-back with distinct names and exact bytes. Regeneration must use unchanged completed source evidence.
- [ ] Run focused tests on Colab and commit. Mocked success is not final remote acceptance; Task 5 performs fresh readback.

## Task 5 — Complete the real pilot and evidence

**Files:** Complete the notebook/runbook; create `docs/benchmark/colab-stem-pilot-findings.md` only after measurement.

- [ ] Pin the implementation commit and revalidate Task 0 prerequisites/locks. Recreate fixed-path environments and re-attest both separator lock/companion pairs before GPU preparation. If a replacement VM changes the attested runtime despite unchanged declared dependencies, weights, and config, freeze/attest a new pair in a fresh directory once for that phase; regenerate the entire affected 30-song view under that single digest, without cross-lock reuse. Unexpected dependency/weight/config drift or inability to attest is a blocker. Use notebook cells for configuration and calls to package functions/commands; no notebook scorer or duplicate inference loop.
- [ ] Run full preparation and the three MuScriptor views on GPU. Successfully sync prepared canonical inputs and evidence to Drive. Restore them to a CPU session, verify identities, then run all three OaF views back-to-back under one runtime identity. Release model processes between stages.
- [ ] In both phases run notebook-owned periodic `rsync -a` approximately every two minutes and a checked sync after each stage. Surface errors and stop the background process at phase completion. Keep source/prepared/prediction paths consistent on restore. Do not add `--delete` or depend on Drive atomic publication.
- [ ] Through MCP, interrupt actual work, perform a successful sync, restore it into a clean VM-local work root on a compatible runtime, and resume. Verify retained prediction bytes and that compatible completed items skip inference. Unsynced work may rerun; invalid present artifacts fail explicitly. Changed OaF identity requires a new consistent three-view cohort set.
- [ ] Complete all six fixed cohorts, publish each validated terminal complete/partial cohort with scope grouping, and run the seven paired comparisons with the original `--scope` path. Explicitly handle exit 0/1 with terminal rows and reconciled reports, reject exit 2/failed/pending, and never publish a successful pilot summary for a zero intersection. Account for every candidate and retain exact failures, input/model/runtime hashes, cold vs reused execution measurements, and storage evidence.
- [ ] Publish the summary using deterministic machine outputs only, with the finalized preparation sidecars and all 28 pair files staged under unique basenames. From Colab, fetch all seven runs with `MlflowClient`; compare tags, counts, and metrics at the publisher's precision, then download/hash all expected artifacts. Regenerate from the same completed evidence, repeat publication, and assert the same seven completed run IDs.
- [ ] Capture MCP screenshots of completed Colab phases and DagsHub's six model/input labels plus comparison results. Write the single findings file with the seven remote IDs/URLs, retained evidence/screenshot links, readback outcome, publication duration, primary/supporting scores, limitations, and the predeclared expansion decisions. Do not create a second receipt or upload hand-written findings as a fingerprinted artifact.
- [ ] Run touched suites, `uv run ruff check .`, `uv run ruff format --check src tests`, and `uv run pylint --errors-only src` on Colab. Reconcile every design acceptance checkbox to actual MCP evidence before completion. Commit findings and final notebook changes on this PR.

## Command details to preserve

Existing spike commands use repeated singular `--include-simfile-id`, not `--include-simfile-ids`. The runtime freezer is the standalone `freeze-separator-runtime` command.

After Task 2, both corpus commands accept `--prepared-input-manifest "$VIEW_MANIFEST"` and ordinary `--resume`; their per-model output roots contain all compatible view/selection caches. No notebook-specific persistence option enters the package.

Cohort publication adds `--pilot-scope-sha256 "$SCOPE_SHA"` to the existing `publish-mlflow-cohort --scope pilot --experiment crux-benchmark`. Final summary CLI details must be reflected in its help and the runbook.

Populate `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, and `MLFLOW_TRACKING_PASSWORD` in the notebook process from Colab Secrets. Do not print credentials or rely on a separate `!export` shell to configure later cells.

## Planning validation

This review revision is documentation-only. Validate its source references, local document links, consistency with all review findings, and `git diff --check`. No Colab provisioning, model/separator execution, implementation test result, scientific measurement, or DagsHub upload is claimed here. Tasks 0–5 remain execution work.
