# Colab drum-stem benchmark design

Date: 2026-12-03. Revised: 2026-12-04 after [first review](https://github.com/cwchanap/Crux/pull/40#pullrequestreview-6184797347) and [re-review](https://github.com/cwchanap/Crux/pull/40#pullrequestreview-6192902748). Code baseline: `5c4a62dc455847d0ef59da40567dd8df5b2b6beb`.

## Goal and delivery

Measure whether separated drums improve OaF Drums and MuScriptor transcription on the same fixed 30-song candidate slate. All environment setup, separation, transcription, scoring, implementation tests, benchmark verification, and MLflow publication run on managed Google Colab. Publish to `https://dagshub.com/cwchanap/Crux.mlflow`, experiment `crux-benchmark`.

One task and one PR contain this design, the [implementation plan](../plans/2026-12-03-colab-stem-benchmark.md), implementation, notebook, tests, and measured findings. This document is planning, not execution evidence. Success is a reproducible comparison with verified uploads, even if separation hurts accuracy. Any full-corpus expansion is a separate follow-up.

## Experiment contract

| Model | Full mix control | Spleeter drums | HTDemucs drums |
| --- | --- | --- | --- |
| OaF Drums, `oaf-tf215` | Fixed 30 candidates | Same 30 | Same 30 |
| MuScriptor medium | Same 30 | Same 30 | Same 30 |

- OaF uses the existing Python 3.11 / TensorFlow CPU 2.15.1 worker. Run its three final views back-to-back on one Colab CPU runtime with the same weights, environment, mapping, and decoding configuration.
- MuScriptor uses the committed medium lock: checkpoint revision `f32236969308476e01fd3aae67357de5feb05a2d`, package 0.3.0, CUDA float32, drums conditioning, 5-second chunks, batch/beam size 1, sampling disabled. Preserve v3 repeated native hits and disclose the weights' CC BY-NC 4.0 license.
- Use Spleeter 2.4.2 `spleeter:4stems` and Demucs 4.1.0 `htdemucs`. Verify installation, models, and real environment locks on Colab before adding package code. No model, threshold, or separator search.
- Consolidate the existing three literal input-view IDs in `input_view.py` as a closed benchmark view set; reuse them in both runners and separation callers. Full mix must omit `separator_lock_sha256`; each derived view must include its own valid lowercase SHA-256 lock digest. Enforce this in both inference-config validators, not just CLI parsing.
- Generate each song/separator stem once and share it between models. Use the existing mono 44.1 kHz PCM16 canonicalization and input-view IDs. Both models receive identical canonical bytes per song/view; MuScriptor's internal 16 kHz conversion remains in its backend.
- Preserve the audio timeline. Do not trim, normalize differently by view, or use reference-informed input corrections. Record existing separator QC and failures.

Use the existing ranked candidate scope and September reference/timing anchors:

| Evidence | Required SHA-256 |
| --- | --- |
| Candidate `scope.json` | `e215d8070d38b325b66a6dbaccbfbbe291c965eb683e6922b4692574ef06f666` |
| Reference manifest | `4f5d5e859650cb78a9f78697e8f19ab1ac3e7ea3c86dbea0e1f00c876357c7a3` |
| Timing manifest | `372979d42fff94438fe8d844fca2770d430a3c0898a306a4bc46bd8b2887e38f` |

Validate exact membership, source audio, and referenced event bodies before scoring. The existing runners preflight the broad reference/timing manifests even when include IDs select three songs, so recover their complete required evidence. Missing evidence blocks execution; do not substitute another slate. Failures remain accounted for without replacement.

Label final results `pilot` and `fixed_candidates_not_listening_reviewed`. The [merged findings](../../benchmark/2026-08-24-drum-transcription-findings.md) distinguish candidates from accepted listening-reviewed references. This experiment measures agreement with frozen authored charts. Historical TF1/workstation results do not replace fresh Colab controls.

The final matrix has at most 60 song/separator operations and 180 model/song transcriptions before valid cache reuse, excluding setup and retries. Use the first three ranked IDs for compatibility and integration checks before the final matrix; do not select them by score.

## Reuse and implementation shape

Keep both existing corpus inference loops and the scorer. Add one small preparation module, extend the existing comparison module, and add the explicit MLflow summary projection. The older `separation_pilot.py` and `separation_handoff.py` remain unsuitable because they bind TF1, reviewed-subset, and OaF-prediction assumptions.

### Prepared inputs

`stem_pilot_inputs.py` / `prepare-stem-pilot-inputs` orchestrates existing `run_spleeter_drums`, `run_htdemucs_drums`, `materialize_full_mix_audio`, and `materialize_derived_audio`. Reuse separator caching and retain one per-view preparation metrics/progress JSON, updated atomically per song, containing dispositions, cold separator time when measured, storage/QC, and cache-hit status. Do not fabricate cold timing on cache hits. Finalize each view manifest only after every selected member has a ready input or explicit failure.

The `crux.prepared-input-view/v1` envelope contains scope SHA, selected IDs/ranks, view ID, separator-lock SHA for derived views, and reference/timing SHAs. Each row contains either an existing `InputViewManifest` payload or a preparation failure. Reuse `parse_input_view_manifest` and `load_derived_audio_bytes`; the envelope adds only population/lineage checks. `InputViewManifest.source_path` is the existing cache-relative content key (`sha256/<first-two-hex>/<sha256>`, validated with the cache helper), while `input_audio_path` is relative to the prepared-input root. Resolve source bytes through the authoritative cache resolver; verify the row's source path/identity and header view against that resolution. No VM-local absolute paths are persisted in the envelope. Keep the single mutable metrics/progress sidecar outside input identity; retain its finalized bytes for publication.

Preparation accepts optional `--limit 3` for the first three ranked IDs. There is no special smoke schema or mode. Both runners gain `--prepared-input-manifest PATH`, derive their default include IDs from its members, and reuse existing include/exclude selection. Explicit selection must stay within prepared membership. Final comparison requires the exact original 30 IDs, not just a count of 30.

The thin materializer copies ready canonical bytes into the runner's existing temporary input location and uses `load_derived_audio_bytes` with resolved source bytes. Preserve shared originals during temporary-file cleanup. A preparation failure becomes a visible failed row without a model call. Register `prepared_input_failed` → `inference_failed` in both runners' `RUNNER_FAILURE_TO_COHORT_REASON` tables; keep the specific preparation cause in run evidence rather than falling through to `backend_unavailable`. A fully enumerated terminal run with item failures is legitimate partial evidence: accept exit 0/1 with matching `complete`/`partial` status, exact requested membership, terminal item dispositions and validated reports/counts. Do not require `completed_at` on partial runs. Reject exit 2, failed/pending or missing/inconsistent reports; a zero-success cohort cannot support a paired result.

### Prediction and run identities

Keep prediction identity per song. Source SHA, backend descriptor, input-view ID, canonicalization, model settings, and OaF runtime already participate in cache validation. Add only `separator_lock_sha256` to derived-view inference configurations; the existing separator lock covers model, command, interpreter, and environment identity. Require it exactly for the two derived view IDs, validate its hash, and forbid it for full mix; full-mix configuration leaves this field absent, allowing valid existing full-mix predictions to be reused.

Membership, reference/timing digests, and the complete prepared-manifest SHA belong in the run ID/header, not the prediction key. Propagate the actual view through both runners' existing config validation, run/header construction, artifact reconstruction, and resume checks, removing their full-mix-only assumptions where prepared inputs are selected.

Reuse still validates actual canonical bytes. A changed separator lock gets a new prediction namespace; altered bytes under the same identity fail explicitly rather than overwriting an incompatible artifact. Reference or membership changes require new scoring/run evidence but do not themselves require new inference.

Use `--resume` with one output/cache root per model within each stage. Measured MuScriptor runs partition prepared predictions by the runtime digest under that root. Integration and final can share cache entries when the canonical bytes and runner identities match. When new derived inputs differ under a retained key, keep the earlier artifacts and use a separate final root. Record the differing hashes and retain only verified compatible cache entries for reuse. Cross-run reuse may lack the original row's timing fields, so retain cold execution measurements separately and never report cache-hit time as inference speed.

### Colab stages and persistence

Start with a short Colab feasibility spike using existing package code: provision environments, recover evidence, freeze both separator runtimes, run both full-mix corpus commands on three IDs, and call each separator once. This resolves dependency and data-access risk before implementation. It cannot validate stem inference through the runners until their prepared-input seam exists; run a three-song, six-combination integration check immediately after that seam lands.

Commit hashed Linux x86-64 dependency `requirements.lock` files under `runtime/separators/{spleeter,htdemucs}/`, plus exact Python patch versions and fixed `/content` interpreter/venv paths in the notebook/runbook (use `uv python install` and locked installs). These dependency locks are not the v2 runtime attestation: retain the actual `model.json` and mandatory sibling `environment.json` together in the evidence directory. Task 0 must recreate each venv at the same path from its lock and verify `attest_separator_runtime` against the original pair. Exact interpreter bytes and installed distribution files, including path-bearing console scripts, are attested; a failed recreation is a feasibility blocker, not permission to bypass validation.

On a replacement GPU VM, re-attest each retained separator pair before final preparation. If the runtime fingerprint drifts despite the same declared dependency lock, separator weights/config and policy, freeze a new pair in a fresh evidence directory once for that GPU phase; attest it and generate all 30 candidates for that separator under that single new lock. No cross-lock stem/prediction reuse or mixed locks within a view. Do not overwrite earlier lock companions or substitute weights/config; unexpected dependency/model drift or failure to attest blocks that phase. If a VM is lost again mid-phase, use the same rule before continuing.

Use one notebook with named CPU and GPU phases. Separation and MuScriptor run on a GPU session; OaF's three views run on a CPU session. Transfer the same prepared inputs through Drive. Sessions need not run simultaneously. Missing checkpoint/GPU/evidence access is reported rather than silently changing the configuration.

Keep working roots under VM-local `/content` because existing atomic file publication uses directory fsync. The notebook owns a simple periodic `rsync -a` to Drive, approximately every two minutes and explicitly after each stage. Verify the flags work with the actual mount during the spike, surface sync failures, and require a successful final sync. No package mirror helper or runner mirror options are needed.

Restore from the last successful sync and use existing `--resume`. Later unsynced work may rerun. Missing predictions can rerun; present but invalid artifacts or malformed snapshots may fail and require a valid recopy. Do not promise automatic recovery from every partial copy. Verify one controlled interruption, successful sync, restore, and resume. A replacement VM may change OaF's runtime fingerprint; if it does, all three final OaF views must be regenerated under one new identity.

### Comparisons and decision rule

Extend `muscriptor_comparison.py` and its existing request/CLI with two explicit modes and meaningful left/right labels. Add `scope_path: Path | None = None` / `--scope PATH` for the pilot: hash the supplied original `scope.json` against the spec anchor and read its 30 unique ranked IDs, then require exact equality with each run's population. Do not combine it with `--subset-manifest`; the existing reviewed-subset path is separate. Seven calls driven by a fixed list are sufficient; no new comparator module or shared-loader refactor is needed.

| Mode | Comparisons | Validation |
| --- | --- | --- |
| Same model | Full mix vs Spleeter and full mix vs HTDemucs, for each model | Match backend, model/lock, map, runtime, canonicalization, decoding, reference/timing, and scoring. Only `input_view_id` and `separator_lock_sha256` may differ in inference config. |
| Same input | OaF vs MuScriptor on each of three views | Accept TF2.15 OaF, require matching view/source/reference/scoring and identical canonical input hashes per paired song. |

Keep the existing `_load_evidence` path and retain its typed `PublishedCohortReports` instead of discarding per-song TP/FP/FN. Retain `source_duration_sec` in `_RunItem` from each snapshot; require positive finite, equal canonical recorded durations for paired songs. Reuse `pairable_success_ids` (collect sorted explicit excluded IDs alongside its counts, leaving unrelated callers unchanged), label-aware report helpers, and switch the comparator's private writer to `write_comparison_artifacts`. Reuse `aggregate_paired_event_micro` with the validated durations. The current MuScriptor comparator provides mean/median deltas, not pooled event-micro metrics. Reject empty pilot intersections before writing successful comparison artifacts.

Primary output is raw ±50 ms pooled event-micro precision/recall/F1. Also report raw ±30/100 ms, song/class metrics, per-song/class deltas, and separate aligned diagnostics. Per-class comparison means `paired_per_class.csv` plus existing per-class delta aggregates, not pooled per-class micro-F1; absolute per-class metrics remain in cohort reports. Show full populations and sorted failure/exclusion IDs (including both-side failures and source mismatches) before intersections, retain prediction-only class handling, and require nonempty real paired populations. For pilot comparisons, admit complete or terminal partial snapshots only with validated matching reports; never infer success from a present `run.json` alone.

Declare this practical expansion screen before execution, for each of the four stem-vs-full comparisons:

1. At least 24 of the 30 candidates have defined paired raw ±50 ms song F1.
2. Pooled event-micro F1 on that same set improves by at least 0.02 absolute. Compare the exact values from the pooled event counts before rounding the displayed scores.
3. At least 60% of those songs improve.

Count wins/ties/losses from the sign of the existing six-decimal song F1 delta. Report undefined scores and their IDs separately. If that decision set differs from the full success intersection, show both populations and their pooled metrics explicitly. Insufficient coverage is inconclusive; otherwise a pair that misses the thresholds does not pass the screen. Report all four outcomes, failures, and measured extra separator cost. This is a project spending decision, not a confidence interval or significance/generalization claim. Passing recommends a separately scoped larger experiment; it does not launch one.

Pairwise comparison outputs contain run-derived measurements only. The summary projection in Task 4 reads the final per-view preparation metrics/progress sidecars once and combines separation, inference, scoring, wall time/RTF, available memory observations, and storage. Count shared separator generation once and also show per-pipeline separator-plus-model cost. Distinguish cold work, cache reuse, and actual final-run time; verify sidecar provenance against the selected preparation manifests/locks before aggregating.

## DagsHub publication and findings

Use the fixed scope SHA as `crux.pilot_scope_sha256`, known before any run finishes. Add optional `--pilot-scope-sha256` to `publish-mlflow-cohort --scope pilot --experiment crux-benchmark`. Each of the six completed cohorts can publish independently. Keep cohort search identity fixed at (`crux.cohort_id`, `crux.projection_version`, `crux.scope`); the optional grouping tag is in tags and the fingerprint only, never the search key. Changing grouping on an existing finished cohort is a `run_conflict` in either publication order, not a second completed run.

Add one explicit summary projection using the existing `MlflowProjection` transport and narrowly configurable search-tag keys. Derive `comparison_id` from comparison version, scope SHA, the ordered six labeled cohort IDs and final snapshot hashes, the finalized preparation metrics digests, and the pipeline timing digest. Record a null digest when pipeline timings are absent. Summary lookup uses that ID, projection version/scope, and `crux.record_type=paired_summary`. Record the six Crux cohort IDs in the summary and use the remote MLflow run IDs to locate the published evidence.

Upload the existing five standard artifacts per cohort, including valid terminal partial cohorts. The summary uploads only deterministic machine-generated comparison outputs, including stored preparation/runtime/storage evidence and provenance. In `stem_pilot_mlflow.py`, use a `staged_summary_snapshot` context manager (like `staged_report_snapshot`) to copy the seven pair directories' files to `<pair_label>__<filename>` before building the projection; keep the staged snapshot alive through publication and run the stages serially. Reject duplicate basenames in `_stage_verified_artifacts` before any flat transport copies, including collisions with summary-level files; never silently overwrite. Exclude fresh timestamps, local absolute paths, remote URLs, and hand-written findings from generated scientific outputs. Regeneration from identical completed source evidence must produce identical bytes in different output directories. Changed snapshots are new evidence, not an identical publication retry.

Keep hand-written analysis in one file, `docs/benchmark/colab-stem-pilot-findings.md`. Its table links the seven remote runs and retained acceptance evidence. No separate frozen findings bundle or publication-receipt protocol is needed. Large audio, stems, weights, and predictions remain in retained Drive/source storage with identities recorded in compact reports.

Read back all seven runs from Colab, verify tags/counts/metrics and downloaded artifact hashes, then repeat publication and confirm the same completed run IDs. The publisher's completed-run fast path alone is not fresh readback. Upload failure must not require new inference; the task remains incomplete until verified DagsHub publication succeeds.

## End-to-end acceptance

- [x] MCP observes the initial real Colab feasibility spike before package implementation, including fresh-venv separator re-attestation, then the six-combination integration check and final 30-song experiment. Replacement GPU runtime drift is handled by a newly attested single-lock view, never mixed or bypassed.
- [x] All six final cohorts contain exactly the fixed 30 terminal IDs with explicit failures/exclusions and matching source/reference lineage. Valid partial cohorts (exit 1) remain publishable, preparation failures are classified correctly, and failed/pending or empty-pair evidence cannot count as success. Both models consume identical bytes per song/view; each model's three views retain one verified configuration.
- [x] All seven comparisons validate identities, preserve typed event counts, report exact populations/exclusion IDs, and reconcile pooled primary/supporting results. The declared expansion screen and win/tie/loss counts are reported for all four stem comparisons.
- [x] A real Colab interruption, successful Drive sync/restore, and resume preserve compatible retained predictions. Missing/corrupt evidence and changed input/config/runtime tests cannot produce stale reuse; the documented sync-loss limit remains explicit.
- [x] DagsHub contains six cohort runs and one distinct summary with scope grouping, metrics, provenance, and all uniquely named comparison artifacts. Fresh readback matches local evidence; repeated publication returns the same seven IDs. Tests verify that adding/removing the grouping tag cannot create duplicate completed cohort runs.
- [x] MCP captures the completed Colab stages and DagsHub's six model/input labels and comparison results. This is the screenshot visual check; no product mockup, native-platform matrix, or human acceptance is required.
- [x] The findings file links all seven runs and evidence, explains accuracy/runtime/reference limits, and applies the predeclared expansion rule without initiating a full-corpus run.

The findings link the original scope, retained phase and readback evidence, seven DagsHub runs and three screenshots. [Measured findings](../../benchmark/colab-stem-pilot-findings.md)

## Boundaries and references

No training/tuning, IDM, production backend replacement, historical-artifact migration, dashboard, scheduler, distributed workers, new scorer, generic experiment framework, or package storage adapter. Reuse existing transport and validation rather than adding a separate hardening project.

References: [OaF Colab setup](../../../experiments/oaf_tf215/README.md), [existing MLflow workflow](../../benchmark/mlflow.md), [DagsHub MLflow configuration](https://dagshub.com/docs/integration_guide/mlflow_tracking/), [Colab resource/persistence constraints](https://research.google.com/colaboratory/faq.html).
