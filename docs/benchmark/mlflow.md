# Publishing Benchmark Reports to MLflow

`crux benchmark publish-mlflow-cohort` publishes one canonical HPA-325 cohort
report directory as an idempotent MLflow run so benchmark results can be
visualized, filtered, and compared in an MLflow tracking UI.

## Canonical and disposable data

Crux reports are canonical. The published cohort report directory is the
source of truth; MLflow holds only a disposable projection. Any MLflow run can
be deleted and rebuilt by republishing from the canonical reports — nothing in
the repository or in the reports depends on MLflow state.

## Installation

The publisher is an optional extra; the base environment never imports mlflow.

```bash
uv sync --extra mlflow
```

## Environment setup

The command reads its configuration from the environment:

| Variable | Purpose |
|---|---|
| `MLFLOW_TRACKING_URI` | Required. Tracking server URL (see constraints below). |
| `MLFLOW_TRACKING_USERNAME` | Optional. Username for the tracking server. |
| `MLFLOW_TRACKING_PASSWORD` | Optional. Password for the tracking server. |
| `MLFLOW_TRACKING_TOKEN` | Optional. Bearer token for the tracking server. |
| `MLFLOW_TRACKING_AWS_SIGV4` | Optional. `true`/`1` signs requests with AWS SigV4. |
| `MLFLOW_TRACKING_AUTH` | Optional. Custom request-auth hook honored by MLflow. |
| `MLFLOW_TRACKING_INSECURE_TLS` | Rejected. `true`/`1` disables TLS verification, which this command never allows. |

`MLFLOW_TRACKING_URI` must be an explicit `https://` server URL
with a hostname. The command rejects local file/sqlite fallbacks, plain
`http://` URLs, URLs with embedded credentials, and URLs with a query or
fragment. Keep credentials in the separate auth variables, never in the URI.
Path-bearing https URLs (as used by some hosted providers) are accepted.

HTTPS is required even when no credential variables are set: Python's HTTP
stack can attach credentials this command cannot enumerate — a `~/.netrc`
entry matching the tracking host is applied automatically — so plain `http://`
and disabled certificate verification are refused unconditionally. Redirects
are disabled for the publish (`MLFLOW_ALLOW_HTTP_REDIRECTS=false`) because a
redirect target is re-checked against `~/.netrc` and could carry credentials
to another origin or onto plaintext HTTP; a server that answers 3xx fails the
publish instead of being followed. A local `mlflow server` listens on plain
HTTP — front it with a TLS-terminating proxy or use a hosted tracking server.
For self-signed servers prefer `MLFLOW_TRACKING_SERVER_CERT_PATH` over
disabling verification.

The run's artifact destination, which the tracking server assigns, is checked
with the same policy before any report bytes are uploaded: verified `https`
artifact URIs and hostless `mlflow-artifacts:` paths (which proxy through the
verified tracking endpoint) are accepted, as are local file destinations;
plain `http`, `mlflow-artifacts://other-host` URIs that would repoint uploads
at a different origin, and other remote schemes fail with
`unsafe_artifact_uri`. A `file:` URI carrying an authority
(`file://host/share`) or a `//host`/`\\host` path form is also rejected —
those are network shares (MLflow maps them to Windows UNC paths), not local
destinations.

That check gates the URI the server reports when the run is created or found;
it is **not** bound to the requests MLflow makes afterward. MLflow resolves
the upload and listing destination separately — it can re-read the run's
`artifact_uri` per call and caches artifact repositories per run — so a
server that changed a run's artifact destination mid-publish could route
artifacts or credentials somewhere the check never saw. The TLS-verified
tracking server is trusted to return a stable artifact destination for the
duration of a publish; for this DagsHub-first workflow that trust is an
accepted boundary, not an enforced guarantee.

Presigned multipart uploads are disabled for the publish
(`MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD=false`) so no file part can be sent to
a server-issued URL that skips these checks. After upload, each report is
downloaded back and compared byte-for-byte with the fingerprinted snapshot:
MLflow's artifact PUTs treat an unfollowed 3xx response as a successful
upload, and name/size listing alone cannot tell a swallowed upload apart
from a same-named leftover — only the served bytes distinguish them. A
missing or mismatched artifact fails the publish with
`artifact_upload_failed`.

## Usage

```bash
crux benchmark publish-mlflow-cohort --reports PATH --scope broad
```

- `--reports PATH` (required): one published cohort report directory
  (the directory containing `summary.json` and its sibling report artifacts).
- `--scope broad|reviewed|pilot` (required, no default): the display scope
  published with this run.
- `--experiment NAME` (optional): target MLflow experiment name;
  defaults to `crux-benchmark`.

On success the command prints one canonical JSON object with `created`,
`experiment_id`, `experiment_name`, `projection_sha256`, `run_id`, and
`status` (`published` or `already_published`). Failures exit `2` with a
bounded error code on stdout and a sanitized message on stderr; vendor detail
stays out of the CLI output.

## Running from Google Colab

[`notebooks/mlflow_publish_colab.ipynb`](../../notebooks/mlflow_publish_colab.ipynb)
([open in Colab](https://colab.research.google.com/github/cwchanap/Crux/blob/main/notebooks/mlflow_publish_colab.ipynb))
publishes report directories from a `crux-mlflow-reports.zip` in Google Drive, reading the tracking
URI and credentials from Colab Secrets. It then republishes the first report
to confirm the run is reused, and prints a non-secret evidence table. No GPU
or full Crux install is needed.

## What is uploaded

Exactly five small report artifacts are attached under the `crux-reports/`
artifact directory:

```text
summary.json
summary.md
items.csv
per_song.csv
per_class.csv
```

All five are required. A missing, unreadable, or empty artifact fails the
command with `report_invalid`; an artifact whose bytes change between
validation and upload fails with `artifact_upload_failed`. The command first
copies the five artifacts into a private snapshot, so the validated report,
the fingerprint digests, and the uploaded bytes all come from the same read —
report regeneration after the snapshot cannot mix metrics from one
generation with artifacts from another. The snapshot copy is not atomic
against a concurrent report write, though: a regeneration that lands
mid-copy can still produce a mixed-generation snapshot, so report
generation and publication must run serially. Publish only from a report
directory that is not being regenerated. Nothing else is uploaded.
Diagnostics, audio, stems, predictions, and checkpoints are explicitly never
uploaded to MLflow; they remain in the canonical report/corpus locations.

## Metrics, tags, and UI filters

Each benchmark view is flattened into MLflow metrics:

- `event_micro.precision|recall|f1.<tolerance>ms.<mode>` — micro event metrics
- `song_macro.f1.<tolerance>ms.<mode>` and `class_macro.f1.<tolerance>ms.<mode>`
- `song_f1.<stat>.<tolerance>ms.<mode>` — per-song F1 distribution
  (`minimum`, `p10`, `p25`, `median`, `p75`, `p90`, `maximum`)
- `class.<class>.precision|recall|f1.<tolerance>ms.<mode>` — per-class metrics
- `class.<class>.reference_support.<tolerance>ms.<mode>` and
  `class.<class>.prediction_support.<tolerance>ms.<mode>`
- `population.total|success|failed|skipped|quarantined` and
  `population.reason.<reason>` — population counts

`<tolerance>` is 30, 50, or 100 ms and `<mode>` is `raw` or `aligned`; the
baseline 30/50/100 raw/aligned views are always required.

Runs carry the projection identity as `crux.*` tags, including
`crux.scope`, `crux.cohort_id`, `crux.backend_id`, `crux.model_id`,
`crux.input_view_id`, and the content fingerprint `crux.projection_sha256`.
Run names follow `<scope>-<model_id>-<input_view_id>-<cohort_id>`.

Useful tracking-UI filters:

```text
tags."crux.scope" = 'broad'
tags."crux.scope" = 'reviewed'
tags."crux.scope" = 'pilot'
tags."crux.backend_id" = '<backend-id>'
```

Filtering by `crux.scope` shows the broad/reviewed/pilot views; runs from
full-mix, Spleeter, and HTDemucs backends share the same tag schema, so they
can be compared side by side in one experiment.

## Scope is part of run identity

`--scope` participates in both the projection fingerprint and the idempotency
search key. Publishing the same reports under a different scope creates a
distinct run; it never conflicts with the original. Correcting a mistyped
scope is therefore just a republish with the right `--scope`.

## Idempotency and retry semantics

Publication is idempotent per search identity
(`crux.cohort_id` + `crux.projection_version` + `crux.scope`) when publish
invocations run serially:

- Re-publishing an identical projection with a `FINISHED` match returns that
  run ID with `created=false` and `status=already_published`. No duplicate run
  is created.
- A matching run in `FAILED` or `KILLED` state is ignored as retriable: a new
  run is created and published.
- A single matching `RUNNING` or `SCHEDULED` run with the same fingerprint is
  reused and finalized, so an interrupted publish can complete. Its result has
  `created=false` and `status=published`.
- Any other conflicting state (more than one `FINISHED` match, more than one
  live match when no `FINISHED` match exists, or a fingerprint mismatch among
  non-retriable matches) fails with the `run_conflict` error code.
- The target experiment must be active. An experiment in the deleted
  lifecycle stage fails with `experiment_access_failed`; restore it (or
  permanently delete it and choose a new name) before publishing.

Concurrent publishers sharing one search identity are not supported: two
invocations can both observe no matching run and each create one. A later
invocation then reports `run_conflict`; see "Recovering from duplicate runs"
below.

## Recovering from a true same-scope conflict

A true conflict means two different projections claim the same scope and
cohort identity. Because Crux reports are canonical and MLflow is disposable,
recovery is:

1. Open the MLflow tracking UI and identify the incorrect run for that scope
   and cohort (check `crux.projection_sha256`).
2. Delete the incorrect MLflow run in the tracking UI.
3. Republish from the canonical Crux reports with the correct `--reports`
   and `--scope`.

## Recovering from duplicate runs

Concurrent publishers can also produce `run_conflict` by leaving more than
one `FINISHED` run with the *same* `crux.projection_sha256` for a scope and
cohort. The publisher never mutates or deletes a prior `FINISHED` run, so
recovery is manual:

1. Stop all publishers for that search identity so no further duplicates are
   created.
2. In the MLflow tracking UI, keep one of the matching runs and delete the
   extra duplicate runs.
3. Republish serially from the canonical Crux reports; the remaining run is
   reused (`status=already_published`).

## Changing MLflow provider

Switching providers (self-hosted MLflow, DagsHub, or any HTTP tracking
server) requires environment changes only: point `MLFLOW_TRACKING_URI`,
`MLFLOW_TRACKING_USERNAME`, and `MLFLOW_TRACKING_PASSWORD` at the new server
and rerun the publish commands. No code or report changes are involved, and
the old server's runs can simply be abandoned or rebuilt from canonical
reports.

## Fixed-candidate stem pilot

Publish each terminal cohort independently after the comparator has reconciled
its reports with its final snapshot. Both complete and terminal partial cohorts
retain their full populations, including failed items.

```bash
crux benchmark publish-mlflow-cohort --reports "$REPORTS" --scope pilot \
  --pilot-scope-sha256 e215d8070d38b325b66a6dbaccbfbbe291c965eb683e6922b4692574ef06f666 \
  --experiment crux-benchmark

crux benchmark publish-stem-pilot-summary --comparison-root "$COMPARISONS" \
  --prepared-root "$PREPARED" --experiment crux-benchmark
```

Set `MLFLOW_TRACKING_URI=https://dagshub.com/cwchanap/Crux.mlflow` for this
pilot. Filter by `crux.pilot_scope_sha256` to see the grouped runs. Supply
the grouping hash on the first cohort publication. Adding, changing or removing
it later conflicts with the finished run because it changes the fingerprint
under the same cohort search key.

The comparison root holds seven directories named `<left>_vs_<right>`. The
six labels combine `oaf` or `muscriptor` with `_full_mix`, `_spleeter` or
`_htdemucs`. Within each model, full mix is on the left of each separator
comparison. Within each view, OaF is on the left of MuScriptor. The prepared
root contains the three finalized per-view manifests and progress sidecars.

The summary uploads 28 comparison files under distinct pair-prefixed names,
the three prepared manifests, their three finalized metrics sidecars and
`stem-pilot-summary.json`. It records the six cohort IDs, snapshot hashes,
paired populations, decision counts, pooled metrics and measured costs.
Shared separation costs are measured once per view. Each pipeline also
reports its model timing with the observed separator cost for its view.
Cold timing coverage and cache-hit counts accompany those totals. All
measurements describe agreement with frozen authored charts for
`fixed_candidates_not_listening_reviewed`.

Summary lookup uses `crux.comparison_id`, projection version, scope and
`crux.record_type=paired_summary`. The comparison identity includes the six
final snapshot digests, the preparation metrics digests and the pipeline
timing digest. The version 2 pilot comparison format includes per-song event
counts in the paired CSV and has a distinct publication identity. Regenerate
the seven comparisons from the retained cohort reports before publishing in
this format. A missing pipeline timing file has an explicit null digest.
Other changes to uploaded bytes under an existing finished identity yield
`run_conflict`. Keep the source evidence frozen while regenerating and
publishing. For remote signoff, download the artifacts and compare digests
for all seven runs, then repeat publication and check that all seven
completed run IDs match.

The notebook can retain a `pipeline-metrics.json` file in the comparison
root. When present it is the 36th summary artifact. It binds the original
end-to-end wall time for each of the six pipelines to that pipeline's final
snapshot digest and includes separate scoring wall time where measured.
Regenerate comparisons from the retained timings to reproduce the projection.
For the published December pilot, use the scientific revision recorded in the
receipt to reproduce its original comparison identity and artifact hashes.
[Publication receipt](../../artifacts/benchmark/hpa-319/september/colab-final/publication.json)
