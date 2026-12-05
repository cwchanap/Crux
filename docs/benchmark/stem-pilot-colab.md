# Colab stem benchmark feasibility

[PR #40](https://github.com/cwchanap/Crux/pull/40) starts with three fresh full-mix controls per model and one real run per separator. The [Colab notebook](../../notebooks/stem_benchmark_colab.ipynb) pins the source revision, stages and verifies reference evidence, retrieves the selected audio, runs the existing controls, and provides Drive and DagsHub probes. See the [implementation plan](../superpowers/plans/2026-12-03-colab-stem-benchmark.md#task-0--prove-colab-feasibility-before-package-changes) for the full spike.

## Evidence and access

| Input | Where to find it |
| --- | --- |
| Ranked `scope.json` | Recovered byte-for-byte from the PR #39 generation command and the archived candidate CSV. Upload it to `/content/crux-stem-pilot/evidence/scope.json` with the Colab CLI, or point `RETAINED_SCOPE` to a copy in Drive. The notebook checks the original SHA-256. |
| Reference and timing manifests | Drive `MyDrive/crux-hpa86/artifacts`, under `reference-set/manifests` and `reference-timing/manifests`. Their SHA-256 values match the frozen anchors. Drive lists the 180 corresponding event bodies under `reference-timing/events`. |
| Three source recordings | The retained Drive cache lacks these source bodies. The notebook uses the verified timing rows to request their exact R2 keys and verify their canonical source digests in the VM-local cache. |

The recovered scope contains ranks 135, 276, and 85 in that order. Both its cohort ID and its SHA-256 match the original. The SHA-256 is `e215d8070d38b325b66a6dbaccbfbbe291c965eb683e6922b4692574ef06f666`. The [September findings](2026-08-24-drum-transcription-findings.md#reproducibility) record its expected path and digest.

Use managed Colab CPU and CUDA runtimes with access to the retained Drive evidence. Grant this notebook access to `CRUX_R2_ENDPOINT_URL`, `AWS_ACCESS_KEY_ID`, and `AWS_SECRET_ACCESS_KEY` in Colab Secrets. Add `HF_TOKEN` for the GPU phase and `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` for the DagsHub check. For temporary R2 credentials, grant access to `AWS_SESSION_TOKEN` and set `USE_AWS_SESSION_TOKEN = True`. The probes write a small marker in a fresh Drive directory and one labeled setup run in the existing `crux-benchmark` experiment.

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

## Run the spike

1. Run the shared cells with `PHASE = "cpu"` on managed CPU Colab and run the OaF cell. The notebook validates the CLI outcome, run snapshot, and reports. It copies them to `crux-stem-pilot/feasibility/oaf` when Drive is mounted.
2. Run the shared cells with `PHASE = "gpu"` on managed CUDA Colab and run the MuScriptor cell. The validated MuScriptor run snapshot includes memory observations. With Drive mounted, the notebook copies the results to `crux-stem-pilot/feasibility/muscriptor`.
3. In the GPU phase, provision isolated Spleeter 2.4.2 and Demucs 4.1.0 environments and verify their model roots. Record the exact Python patch versions and interpreter paths. Freeze each working runtime with `freeze-separator-runtime`, retain `model.json` beside `environment.json`, and recreate the venv at the same path from its hash-pinned lock. Use `attest_separator_runtime` with the original pair, then run that separator on the first-ranked source. Record lock identity, QC, wall time, and disk use.
4. Run the Drive round-trip cell and the DagsHub setup cell once. Save the probe ID and setup run ID with the spike evidence.

Retain a partial control only when the runner has at least one success and the validated snapshot and reports account for all three IDs. The notebook preserves CLI stdout and process status under the VM-local model output root if validation fails.

The historical lock files document expected separator weights and upstream revisions. Use these for weight verification when provisioning the new Colab environments. Freeze fresh attestation pairs on Colab. [Spleeter model payload](https://github.com/cwchanap/Crux/blob/00a887b/runtime/separators/spleeter/model.json) · [HTDemucs model payload](https://github.com/cwchanap/Crux/blob/00a887b/runtime/separators/htdemucs/model.json)

## Separator environment checks

Both separator environments were installed from hash-pinned wheels on a managed Tesla T4 using Linux x86-64, CPython 3.11.17, and uv 0.13.4. Each runtime was frozen, rebuilt by removing and recreating only its isolated venv at the same path, and re-attested against the original pair.

| Separator | Venv | Dependency lock SHA-256 | Runtime lock SHA-256 |
| --- | --- | --- | --- |
| HTDemucs 4.1.0 | `/content/crux-stem-pilot/venvs/htdemucs` | `f77581b9999a1a2df3a0b76b237d047bd7f4fb38a3bf8fffdccb2b2387a5e6b6` | `756c26f2c2db5743db9899ba370fc9b3a2c7a5c260d9060a0a8bd3049207ec1a` |
| Spleeter 2.4.2 | `/content/crux-stem-pilot/venvs/spleeter` | `56d9b66cb69f84b72f0acfa2af4d820247eb0f2aec2fcb2f7d08d5b30a2317ec` | `686e34c799ec99c1c497c197ea478b285d0b4cf51c88a5ffd65c709aafb1eff6` |

The spike pins the benchmark package at `6ee3cdb`. To reproduce its environments, create the two `runtime/separators/<family>` directories in the Colab checkout and upload the [HTDemucs lock](../../runtime/separators/htdemucs/requirements.lock) and [Spleeter lock](../../runtime/separators/spleeter/requirements.lock) into the matching paths. `colab upload -s SESSION LOCAL_FILE REMOTE_FILE` can stage both files in the checkout under `/content/crux-stem-pilot/Crux`. From that checkout, run the following for each family. Copying the interpreter keeps the executable inside the venv when the freezer resolves its path.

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

`google.colab.userdata.get` requires the Colab notebook UI. Verify access to the required Colab Secrets on the runtime before running the credentialed cells. Keep secret values out of CLI arguments and logs. [Colab Secrets API](https://github.com/googlecolab/colabtools/blob/main/google/colab/userdata.py)

## Current status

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

To repeat the setup probe in the notebook, grant it access to `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` in Colab Secrets. The password is a DagsHub access token. Run **Configure the pinned checkout and evidence locations**, **Check out the spike revision and install the locked project**, and **Write a labeled DagsHub setup run and verify remote readback**. The probe uses a temporary VM-local marker and prints the finished run ID and artifact SHA-256. [DagsHub authentication guide](https://dagshub.com/docs/integration_guide/mlflow_tracking/#manual-configuration)
