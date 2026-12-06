# Managed Colab stem benchmark

Run the first-three integration and final 30-candidate pilot from the same immutable implementation checkout. All transcription, separation, scoring and publication commands execute on managed Colab. The pilot measures agreement with the fixed authored charts pending listening review. Label results `pilot` and `fixed_candidates_not_listening_reviewed`. The historical feasibility measurements appear below. [Colab notebook](../../notebooks/stem_benchmark_colab.ipynb) · [Experiment design](../superpowers/specs/2026-12-03-colab-stem-benchmark-design.md)

## Launch and data handoff

Keep a single active writer for the revision's Drive directory. Set `CRUX_PILOT_REVISION` to the full 40-character implementation commit tested by the job. The notebook checks out that SHA, verifies it and rejects tracked worktree changes. Set `CRUX_PILOT_PHASE` and `CRUX_PILOT_STAGE` for each job below. Mount an authorized My Drive at `/content/drive` before starting the shared setup. A missing mount blocks the pilot. The setup checks an actual filesystem mount before writing to it.

| Order | Stage | Phase | Cells to run after shared setup |
| --- | --- | --- | --- |
| 1 | `integration` | `gpu` | Verify the locked CUDA MuScriptor checkpoint and separator environments. Prepare the first three ranks, establish the handoff, run the controlled interruption and restore, execute the three MuScriptor views, then close the phase. Set `CRUX_RECOVERY_DRILL=1` on this job. |
| 2 | `integration` | `cpu` | Restore the dataset and GPU records, build and verify the OaF worker, validate the transferred views, execute the three OaF cohorts, validate all six three-ID snapshots and reports, then close the phase. |
| 3 | `final` | `gpu` | Restore the six-cohort integration gate, preflight all 30 sources and both attestation pairs, prepare full mix and both stems, execute the three MuScriptor cohorts, then close the phase. |
| 4 | `final` | `cpu` | Restore the final GPU handoff. Execute all three OaF cohorts back-to-back. Reconcile the six cohorts, compute seven comparisons, publish and read back all seven MLflow runs twice, run the repository checks and close the phase. |

The CPU and GPU sections guard against running on the wrong accelerator. The integration phase calls `prepare-stem-pilot-inputs --limit 3`. The final phase uses the full ranked scope. The preparation CLI writes separate work roots for integration and final at `pilot/<revision>/<stage>/prepared/<lock-set-digest>/`. Both models use the same prepared manifests and canonical bytes. Within each stage, the three views share one prediction root per model. Integration uses `runs/{oaf,muscriptor}/` and final evaluation uses `runs/{oaf,muscriptor}-final/`. This preserves integration predictions when freshly generated stems differ under the same lock. During final setup, the notebook checks the full-mix integration predictions against the final prepared inputs and the active runtime before transferring compatible artifacts. Each CLI closes its model process before the next starts. The CUDA worker uses the committed MuScriptor medium lock, float32 and its CC BY-NC 4.0 checkpoint. The CPU worker runs CPython 3.11.17 with TensorFlow 2.15.1.

On replacement GPU VMs the notebook rebuilds the two separator environments at the same paths. It checks the retained pair first. If the interpreter or environment fingerprint differs, it freezes a candidate pair in a fresh directory, compares the dependencies, model files, policy and command against the original pair, and requires a successful attestation. Fresh preparation runs under the new lock set, including the entire 30-song view in the final stage. Failed attestation, a missing companion, or a change to weights, config, platform or declared dependencies blocks execution.

Rerun the affected model phase after replacing a VM. The notebook measures the active runtime and reuses a completed cohort only when its prepared manifest, inference config, runtime, snapshot and reports validate. On a changed MuScriptor environment, the runner uses a new run ID and prediction namespace under the same output root. A changed OaF runtime also generates new run and prediction identities. The phase verifies that all three selected cohorts use the same measured model runtime and retains earlier snapshots and measurements.

## Sync, interruption and recovery

Work files live on the VM under `/content/crux-stem-pilot`. The checked background thread copies `evidence`, `source-cache`, `runs`, and `pilot` with `rsync -a` approximately every two minutes to `MyDrive/crux-stem-pilot/<revision>/`. If a source vanishes while rsync is reading it (exit 24), the sync retries that root up to twice and still requires a successful copy. Model weights and environments stay in VM-local storage. Each cohort receipt points to a frozen copy of the snapshot and its five reports. The foreground checkpoint verifies the copied digests on Drive before committing the receipt. Restore validates the receipt against the retained files before making it available locally. A resumed phase keeps the original process and scoring times for a receipt that still validates.

The close cell stops and joins the background worker and requires one final successful copy. Run it before releasing the session, including after an interrupted stage. Resolve sync errors before continuing. Restore to the same relative paths on the new VM. A file written after a sync may be recomputed. Recopy a malformed snapshot or corrupt prediction from verified evidence before reuse.

The integration GPU drill stops a live HTDemucs-input MuScriptor process after an inferred song and before all requests have completed. It hashes the retained predictions, checks the Drive sync, moves VM-local data directories aside, restores to fresh data directories, and verifies the hashes again. The normal three-view runner then requires the retained songs to report `resumed` with the same artifact hashes. The receipt in `pilot/<revision>/integration/interrupt-restore.json` binds the proof to the prepared HTDemucs manifest and measured MuScriptor environment. If either changes, the notebook archives the old proof and runs a new drill in a fresh output directory.

## Terminal evidence and publication

For each corpus command, the notebook accepts only exit 0 with `complete` or exit 1 with terminal `partial`. It requires exactly the selected IDs, a disposition for every row, the prepared and reference/timing digests, and report population/status/count reconciliation. A partial run has no completed timestamp. A preparation failure remains a failed row. The CLI process timer covers materialization, inference or reuse, scoring and report writes. Historical cold inference measurements come from `inferred` rows. A cross-run cache hit may lack the original timing. The corpus runners also measure the elapsed time for scoring and report publication. The execution directories archive each invocation and its snapshot before a later resume can change the working copy.

Seven `compare-oaf-muscriptor` calls receive the original `--scope`. Four compare each model's full mix with each stem. Three compare both models on the same view. A zero intersection blocks summary publication. The paired CSV retains each model's event counts for every song in all six tolerance and alignment combinations. Publication checks that those counts reconcile with the paired scores and the expansion population. The frozen decision requires at least 24 candidates with defined raw ±50 ms F1, at least +0.02 absolute pooled F1 on that set and wins on at least 60% of those songs. Report all four decisions and costs. Any expansion needs a separate study.

The notebook publishes six grouped cohorts and one summary to the Crux DagsHub experiment. Its summary projection stages all 28 comparison artifacts under unique basenames, the six preparation manifests and sidecars, pipeline timings and the machine-generated summary. For each pass the notebook independently calls `MlflowClient.get_run`, verifies finished state, experiment, tags, counts and projected metrics, and downloads every expected artifact for a SHA-256 match. It rebuilds all seven comparisons, repeats publication and requires the same seven run IDs. To retry only publication after an upload failure, restore the healthy evidence, run the shared setup and envelope-validation cell, then run the comparison and publication cells. The code reads the six saved records directly. Keep the publication cell's elapsed time and the returned IDs in the measured findings. [DagsHub experiment](https://dagshub.com/cwchanap/Crux.mlflow)

Capture the completed CPU and GPU stages and the DagsHub six model/input labels and comparison summary through MCP. The final pilot records those captures, the seven run URLs, the two-pass readback, scores, measured costs and all four expansion decisions. [Measured findings](colab-stem-pilot-findings.md)

## Evidence and access

| Input | Where to find it |
| --- | --- |
| Ranked `scope.json` | Recovered byte-for-byte from the PR #39 generation command and the archived candidate CSV. Upload it to `/content/crux-stem-pilot/evidence/scope.json` with the Colab CLI, or point `RETAINED_SCOPE` to a copy in Drive. The notebook checks the original SHA-256. [Retained scope](../../artifacts/benchmark/hpa-319/september/oaf-fixed-candidate-metrics/scope.json) |
| Reference and timing manifests | Drive `MyDrive/crux-hpa86/artifacts`, under `reference-set/manifests` and `reference-timing/manifests`. Their SHA-256 values match the frozen anchors. Drive lists the 180 corresponding event bodies under `reference-timing/events`. |
| Source recordings | Stage the source cache from the retained evidence, or let the notebook recover the exact R2 keys from the verified timing rows. The integration uses the first three ranks. The final stage verifies all 30 sources. |

The first three ranked simfile IDs are 135, 276, and 85. Both its cohort ID and its SHA-256 match the original. The SHA-256 is `e215d8070d38b325b66a6dbaccbfbbe291c965eb683e6922b4692574ef06f666`. The [September findings](2026-08-24-drum-transcription-findings.md#reproducibility) record its expected path and digest.

Use managed Colab CPU and CUDA runtimes with access to the retained Drive evidence. Grant this notebook access to `CRUX_R2_ENDPOINT_URL`, `AWS_ACCESS_KEY_ID`, and `AWS_SECRET_ACCESS_KEY` in Colab Secrets. Add `HF_TOKEN` for the GPU phase and `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` for the DagsHub check. For temporary R2 credentials, grant access to `AWS_SESSION_TOKEN` and set `USE_AWS_SESSION_TOKEN = True`. Use the staged-cache option when all selected objects and their cache index already exist. Publication uses the project DagsHub tracking endpoint and the `crux-benchmark` experiment.

## Recover the fixed scope

The retained copy is `artifacts/benchmark/hpa-319/september/oaf-fixed-candidate-metrics/scope.json` in the worktree. The original generator bound the archived candidate rank order and September provenance into the canonical JSON below. Run this from the pinned Crux checkout if the retained copy is unavailable. It verifies the archived input, derived cohort ID, and final scope file before writing it. [Archived candidate CSV](https://github.com/cwchanap/Crux/blob/277b939a226c800c5def47247dcafc4ae40bf846/evidence/review/review-candidates.csv)

```python
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
from urllib.request import urlopen

from src.benchmark.backend_identity import canonical_json_bytes

commit = "277b939a226c800c5def47247dcafc4ae40bf846"
archive = "evidence/review/review-candidates.csv"
with urlopen(f"https://raw.githubusercontent.com/cwchanap/Crux/{commit}/{archive}", timeout=30) as stream:
    original = stream.read()
archive_sha = sha256(original).hexdigest()
assert archive_sha == "b8aa0c0c675524bd7b7e21b15c31f6a11be78e3d71aecf2ac3aee790b1cfc0ac"
rows = list(csv.DictReader(StringIO(original.decode())))
assert [int(row["candidate_rank"]) for row in rows] == list(range(1, 31))
ids = [int(row["simfile_id"]) for row in rows]
assert len(set(ids)) == 30
scope = {
    "scope": "fixed_candidate_slate_metrics",
    "candidate_archive_commit": commit,
    "candidate_archive_path": archive,
    "candidate_archive_sha256": archive_sha,
    "technical_evidence_sha256": "cc272b2ec24d229306ccc053410797f02d35f760b1b369b7c8504d986853fe4b",
    "ranked_simfile_ids": ids,
    "parent_run_id": "oaf-f2dc8381e50f447f",
    "parent_run_snapshot_sha256": "248959c735d7b20e470a7e90e5e36057c9fb252629a3fb18727e8b0dea56dce5",
    "parent_report_summary_sha256": "d2b943eea845791b8c5f416a4ea958bdf6aa73d4823df45c4c1863d80450e59d",
    "reference_manifest_sha256": "4f5d5e859650cb78a9f78697e8f19ab1ac3e7ea3c86dbea0e1f00c876357c7a3",
    "reference_timing_manifest_sha256": "372979d42fff94438fe8d844fca2770d430a3c0898a306a4bc46bd8b2887e38f",
}
scope["cohort_id"] = sha256(canonical_json_bytes(scope)).hexdigest()
assert scope["cohort_id"] == "2d0107e5d08ad059413aacdfca5126688e9e9e78a8daddb72426ff016db3328e"
scope["audible_review_status"] = "pending"
output = canonical_json_bytes(scope, trailing_newline=True)
assert sha256(output).hexdigest() == "e215d8070d38b325b66a6dbaccbfbbe291c965eb683e6922b4692574ef06f666"
path = Path("artifacts/benchmark/hpa-319/september/oaf-fixed-candidate-metrics/scope.json")
path.parent.mkdir(parents=True, exist_ok=True)
if path.exists():
    assert path.read_bytes() == output
else:
    with path.open("xb") as stream:
        stream.write(output)
```

## Preparing the historical separator inputs

Extract each Task 0 `model.json` and `environment.json` from `lineage/htdemucs/` and `lineage/spleeter/` in the final evidence ZIP. Stage each pair in `/content/crux-stem-pilot/evidence/separators/{htdemucs,spleeter}/` and stage the matching weights under `/content/crux-stem-pilot/model-cache/{htdemucs,spleeter}/`. The dependency locks are tracked in the implementation checkout. The notebook verifies both historical lock digests, re-attests each pair and checks CUDA visibility on both interpreters before preparing a view. [Final evidence ZIP](../../artifacts/benchmark/hpa-319/september/colab-final/final-evidence.zip)

## Separator environment checks

Both separator environments were installed from hash-pinned wheels on a managed Tesla T4 using Linux x86-64, CPython 3.11.17, and uv 0.13.4. Each runtime was frozen, rebuilt by removing and recreating only its isolated venv at the same path, and re-attested against the original pair.

| Separator | Venv | Dependency lock SHA-256 | Runtime lock SHA-256 |
| --- | --- | --- | --- |
| HTDemucs 4.1.0 | `/content/crux-stem-pilot/venvs/htdemucs` | `f77581b9999a1a2df3a0b76b237d047bd7f4fb38a3bf8fffdccb2b2387a5e6b6` | `756c26f2c2db5743db9899ba370fc9b3a2c7a5c260d9060a0a8bd3049207ec1a` |
| Spleeter 2.4.2 | `/content/crux-stem-pilot/venvs/spleeter` | `56d9b66cb69f84b72f0acfa2af4d820247eb0f2aec2fcb2f7d08d5b30a2317ec` | `686e34c799ec99c1c497c197ea478b285d0b4cf51c88a5ffd65c709aafb1eff6` |

The historical spike used source revision `6ee3cdb`. Use the notebook's pinned implementation checkout for the experiment. From that checkout, run the following for each family. Copying the interpreter keeps the executable inside the venv when the freezer resolves its path.

```bash
uv python install 3.11.17
worker_base=$(uv python find --managed-python 3.11.17)
separator=htdemucs  # Repeat with spleeter.
venv=/content/crux-stem-pilot/venvs/$separator
"$worker_base" -m venv --copies --without-pip "$venv"
uv pip sync --python "$venv/bin/python" --require-hashes --link-mode copy \
  --only-binary :all: "runtime/separators/$separator/requirements.lock"
uv pip check --python "$venv/bin/python"
```

HTDemucs used Torch 2.2.2 with CUDA 12.1. Spleeter's TensorFlow 2.12.1 requires the CUDA 11 wheels in its lock. Prepend the `lib` directories under its venv's `lib/python3.11/site-packages/nvidia/*/` to `LD_LIBRARY_PATH` for the Spleeter process and its attestation. This made the T4 visible to TensorFlow. The Spleeter checkpoint consists of the four locked checkpoint files plus `.probe` containing `OK` without a newline. Extract the named checkpoint files under `model-cache/spleeter/4stems`, and verify each file against the historical model payload in the preceding section. Place the verified HTDemucs `.th` and YAML files directly under `model-cache/htdemucs`. [Spleeter checkpoint archive](https://github.com/deezer/spleeter/releases/download/v1.4.0/4stems.tar.gz) · [HTDemucs weights](https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th) · [HTDemucs YAML](https://raw.githubusercontent.com/adefossez/demucs/6a604bb002d12c4fbabb303ba64db40b5c5743f0/demucs/remote/htdemucs.yaml)

Run the freezer from the same project checkout after placing verified weights under the chosen model root. Keep the output directory and both attestation files together through venv recreation and source execution.

```bash
work=/content/crux-stem-pilot
separator=htdemucs
separator_id=htdemucs-drums-v1
upstream_revision=6a604bb002d12c4fbabb303ba64db40b5c5743f0
python_path="$work/venvs/$separator/bin/python"
model_root="$work/model-cache/$separator"
lock_path="$work/evidence/separators/$separator/model.json"
mkdir -p "$(dirname "$lock_path")"
uv run --no-sync freeze-separator-runtime --separator-id "$separator_id" \
  --interpreter "$python_path" --model-root "$model_root" \
  --revision "$upstream_revision" --output "$lock_path"
```

For Spleeter, set `separator=spleeter`, `separator_id=spleeter4-drums-v1`, and `upstream_revision=64daa5a9172aa33ba155f051184528c4e969ad8e`, and apply its CUDA library path. Recreate the venv at the same path with the install command above, keeping the attestation files. Verify the original pair with `attest_separator_runtime(Path(lock_path), Path(python_path), Path(model_root))` before calling its existing separator function.

## Colab CLI

The Colab CLI can provision managed runtimes, execute Python cells in sequence, and collect run artifacts. Use the same auth strategy and session configuration for every command. For the Cloud workspace used by this spike, the one-time authorization command was `/workspace/.crux-colab/bin/authorize-colab`.

```bash
export CLOUDSDK_CONFIG=/workspace/.crux-colab/gcloud
colab() {
  /workspace/.crux-colab/bin/colab --auth=adc --config /workspace/.crux-colab/state/sessions.json "$@"
}
colab sessions
```

Run the phase's cells with `colab exec -s SESSION -f SCRIPT`. Where the Drive mount is authorized, use `colab drivemount -s SESSION` and retain its `/content/drive` mount path. Release each CPU and GPU session after retaining its evidence.

The CLI can also upload the hash-verified scope, reference evidence, and source cache to VM-local storage. The notebook validates uploaded evidence and supports a cache restored at `SOURCE_CACHE` with `USE_STAGED_SOURCE_CACHE = True`.

The credentialed cells try the runtime's existing process environment before using Colab Secrets. Bind credentials securely in the remote process for CLI-only runs. The fallback uses the Colab notebook UI. Keep secret values out of CLI arguments and logs. [Colab Secrets API](https://github.com/googlecolab/colabtools/blob/main/google/colab/userdata.py)

## Three-song CLI integration

Managed Colab executed both models with all three prepared input views at implementation commit `6f119d943bf107a9640cd658390e343c7add53f2`. The shared preparation selected ranks 1–3, simfile IDs `135`, `276`, and `85`. The CLI transferred the prepared archive from GPU to CPU and verified SHA-256 `e6783e5775794feaccecc20af4cdf0c87c99a6b2d34f192506852bd6d8bee376` before extraction. Both models consumed identical source and canonical input hashes for each matching view and song. All six snapshots, reports, and retained prediction artifacts reconciled. Each model used one runtime identity across its three views.

| Input view | OaF TF2.15.1 CPU run | MuScriptor Tesla T4 run |
| --- | --- | --- |
| Full mix | `oaf-bdf963a4ef092b82` | `muscriptor-935b49e52db294a8` |
| Spleeter drums | `oaf-9a3f7b0688bd2534` | `muscriptor-c006aa1ab3c1f9bc` |
| HTDemucs drums | `oaf-2132db1a582ba842` | `muscriptor-d7b30e0e7a45c4d4` |

Each run inferred all three songs successfully. The worktree retains the logs and archives under `artifacts/benchmark/hpa-319/september/colab-integration/`. The OaF archive has SHA-256 `df58d876791a7be3d075053b51878a93f428f53e60c47c49a92feab2fb62fe41`. The MuScriptor archive has SHA-256 `dd76086c712e00e03b793e2266b97c28b1d6bcdf84b6ad58dc00a2e80161171e`.

On the operator-authorized T4 at revision `4644f3eb899d05fab0798ce0927cd9852590075a`, the notebook interrupted MuScriptor's HTDemucs-input run after simfile 85 completed. A Drive sync and clean restore preserved that prediction. On resume, the runner reused the prediction for simfile 85, inferred the two remaining songs, and reconciled all three successes in `muscriptor-6f8e5bbfac5f962d`. An independent readback matched the restored prediction and receipt in Drive and VM-local storage. The retained `interrupt-restore.json` has SHA-256 `61b6f2bd39fbd90c2b0dc552dff5afc5ba2d7836413eab916fe3418b2e225a37`.

The operator-authorized CPU runtime restored the same scope and prepared inputs from Drive. All three OaF views completed with three successes per view. The CPU acceptance step reconciled the six retained cohort snapshots and reports, checked the retained MuScriptor recovery, and synced the result to Drive. Both phase markers were read back along with the accepted ranks and the unchanged cache index for all 30 source recordings. The retained `drive-integration-accepted.json` has SHA-256 `23f1e2f6459f917676f36a444ceee564b418ac99f00f2e9b6887f83f393ea838`.

## Measured Task 0 feasibility evidence

The retained manifest checksums and the 180 timing event paths were verified through the Drive connector. The original scope was recovered from the PR #39 chat and verified byte-for-byte. The Cloud environment reports unrestricted outbound access.

A managed Colab CPU run at `6ee3cdb` installed the locked project with Python 3.12.3 and uv 0.13.12, built the isolated CPython 3.11.17 / TensorFlow CPU 2.15.1 worker, and verified the official OaF checkpoint. The Colab kernel used Python 3.13.18, independent of the project and worker interpreters. The setup reached checkpoint verification in 68.093 seconds. The CLI released the session after verification.

The OaF full-mix run `oaf-4756ec6cb5dd4289` completed all three source IDs with zero failures. Corpus wall time was 360.141 seconds and aggregate inference RTF was 0.198550. The run snapshot and reports reconciled to the exact three IDs on Colab. The CLI archive retained in `artifacts/benchmark/hpa-319/september/colab-controls` has SHA-256 `7c1ce7d5b05bb2d90141729f8118a124352b5fd25f507d87fc3548f273f29613`.

Both separators ran on the same 450.840-second source, simfile 135. The retained `model.json`, `environment.json`, and `real-source-proof.json` for each family are in `artifacts/benchmark/hpa-319/september/separators/<family>/`.

| Separator | Wall time | RTF | Native drum WAV | QC |
| --- | ---: | ---: | ---: | --- |
| HTDemucs | 41.411 s | 0.091854 | 79,529,260 bytes | No warnings |
| Spleeter | 55.508 s | 0.123121 | 79,528,270 bytes | `stem_clipping` |

MuScriptor run `muscriptor-89a5ef69dce5ff11` completed all three source IDs with zero failures on the T4. Corpus wall time was 415.087 seconds, aggregate inference RTF was 0.278417, and peak process RSS was 3,446,652,928 bytes. Device peak memory was unavailable in the runner. The pinned checkpoint SHA-256 and all reports were verified on Colab. The retained CLI archive has SHA-256 `0bd5946fa2e2769534c03a90b0fdc55f742194be640a2e8ad87324c757c36c72`. The CLI wrapper extracted the structured outcome from stdout after MuScriptor added backend progress lines, and retained the original stdout alongside the result.

The Drive and R2 inputs and the Hugging Face checkpoint were staged through scoped workspace connections, verified against their expected bytes, and uploaded to the authorized Colab sessions over the CLI. Both control runtimes were released after their evidence was retained.

The operator authorized a temporary My Drive mount from SSH for the CPU restore test. `rsync -a` copied a 94-byte marker from VM-local storage to Drive and restored it into a clean VM-local directory. All three SHA-256 values were `65b96c2a64382a6c37b8e948e4cc792557eb8da726fda60202428bcee8ee38e8`. Drive's stored checksum matched after Colab released the runtime. The verified receipt is `artifacts/benchmark/hpa-319/september/drive-restore/dc66112c3834497bb52e12c038d7fe29.json`.

A managed Colab CPU runtime created DagsHub setup run `3efd101f50234c0a92eee8c8f6378df8` in `crux-benchmark` with `crux.record_type=colab_feasibility_setup`. It uploaded a 154-byte `probe.json`, verified the downloaded bytes at SHA-256 `aed7baee30209056244dfcfec223a0cd315cf9d3500b5019433b8b5ebd3b6019`, and read back `FINISHED` and the expected tags. The receipt is `artifacts/benchmark/hpa-319/september/dagshub-setup/7c1a33c60314440c82b4cdea251024ea.json`. The Cloud credential bindings reached the temporary Colab process through a masked kernel input request. The check sent authenticated MLflow requests only to the Crux DagsHub endpoint.
