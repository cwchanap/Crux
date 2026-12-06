"""Persisted, sequential MuScriptor corpus benchmark execution."""

# This concrete runner intentionally keeps its identity, persistence, and
# lifecycle contracts together; it is not a reusable runner framework.
# pylint: disable=too-many-lines,too-many-arguments,too-many-positional-arguments
# pylint: disable=too-many-locals,too-many-branches,too-many-statements
# pylint: disable=too-many-return-statements,too-many-instance-attributes
# pylint: disable=redefined-outer-name

from __future__ import annotations

import errno
import math
import platform
import re
import resource
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Literal, TypeAlias

from src.benchmark.artifact_io import (
    PublishedArtifact,
    publish_immutable_file,
    read_regular_file_no_follow,
)
from src.benchmark.backend_identity import (
    BackendDescriptor,
    JsonValue,
    StrictJsonError,
    canonical_json_bytes,
    normalize_known_backend_descriptor,
    quantize_six,
    require_sha256,
    sha256_hex,
    strict_json_loads,
)
from src.benchmark.backends.base import CanonicalAudio, NativePrediction
from src.benchmark.backends.muscriptor import (
    MuscriptorBackend,
    MuscriptorBackendError,
    create_backend,
    descriptor_for_lock,
)
from src.benchmark.cohort_scoring import (
    COHORT_FAILURE_REASONS,
    CohortIdentity,
    CohortItem,
    cohort_item_from_validated_prediction_artifact,
    cohort_item_without_prediction,
    score_cohort,
)
from src.benchmark.corpus_cache import CacheIndexStore, ResolvedSourceAudio, resolve_source_audio
from src.benchmark.durability import atomic_replace_bytes
from src.benchmark.input_view import (
    BENCHMARK_INPUT_VIEW_IDS,
    FULL_MIX_INPUT_VIEW_ID,
    materialize_full_mix_audio,
)
from src.benchmark.mapping import map_muscriptor_prediction
from src.benchmark.muscriptor_model import (
    MuscriptorModelLock,
    load_muscriptor_model_lock,
    verify_muscriptor_checkpoint,
)
from src.benchmark.muscriptor_model import (
    resolve_muscriptor_checkpoint_dir as _checkpoint_dir,
)
from src.benchmark.muscriptor_model import (
    resolve_muscriptor_model_lock_path as _model_lock_path,
)
from src.benchmark.prediction_artifact import (
    MappedPrediction,
    PredictionArtifactError,
    prediction_artifact_matches_audio,
    prediction_artifact_matches_run_row,
    prediction_path,
    publish_prediction_artifact,
    read_prediction_artifact,
    render_prediction_artifact,
)
from src.benchmark.reference_set import ReferenceMappingResult
from src.benchmark.reference_set_manifest import (
    LoadedReferenceSetManifest,
    LoadedReferenceSetRow,
    load_reference_set_manifest,
    preflight_reference_mappings,
)
from src.benchmark.reference_timing_manifest import (
    LoadedReferenceTimingManifest,
    load_reference_timing_manifest,
)
from src.benchmark.reports import write_cohort_reports
from src.benchmark.stem_pilot_inputs import (
    PreparedInputStagingError,
    load_prepared_input_manifest,
    materialize_prepared_audio,
)
from src.benchmark.taxonomy import (
    DTX_LANE_MAP_VERSION,
    MUSCRIPTOR_PREDICTION_MAP_ID,
    TAXONOMY_VERSION,
)

MUSCRIPTOR_CORPUS_RUN_SCHEMA = "crux.muscriptor-corpus-run/v1"
MUSCRIPTOR_INFERENCE_CONFIG_SCHEMA = "crux.muscriptor-inference-config/v1"
MUSCRIPTOR_FULL_MIX_INPUT_VIEW_ID = FULL_MIX_INPUT_VIEW_ID
MUSCRIPTOR_CANONICALIZATION_REVISION = "librosa-soxr-hq-mono44k1-soundfile-pcm16/v1"
MUSCRIPTOR_ADAPTER_REVISION = "crux.muscriptor-adapter/v1"


MuscriptorRunStatus: TypeAlias = Literal["complete", "partial", "failed"]
MuscriptorRunExitCode: TypeAlias = Literal[0, 1, 2]


@dataclass(frozen=True)
class MuscriptorCorpusRunRequest:
    """Immutable local inputs and scope for one MuScriptor corpus run."""

    reference_manifest_path: Path
    timing_manifest_path: Path
    cache_dir: Path
    output_dir: Path
    include_simfile_ids: tuple[int, ...] = ()
    exclude_simfile_ids: tuple[int, ...] = ()
    resume: bool = False
    crux_commit: str | None = None
    prepared_input_manifest_path: Path | None = None

    def __post_init__(self) -> None:
        for field in (
            "reference_manifest_path",
            "timing_manifest_path",
            "cache_dir",
            "output_dir",
        ):
            if not isinstance(getattr(self, field), Path):
                raise TypeError(f"{field} must be a Path")
        if self.prepared_input_manifest_path is not None and not isinstance(
            self.prepared_input_manifest_path, Path
        ):
            raise TypeError("prepared_input_manifest_path must be a Path")
        include_ids, exclude_ids = _normalize_scope(
            self.include_simfile_ids, self.exclude_simfile_ids
        )
        object.__setattr__(self, "include_simfile_ids", include_ids)
        object.__setattr__(self, "exclude_simfile_ids", exclude_ids)
        if not isinstance(self.resume, bool):
            raise TypeError("resume must be a bool")
        if self.crux_commit is not None:
            _require_commit(self.crux_commit)


@dataclass(frozen=True)
class MuscriptorCorpusRunOutcome:
    """Stable summary returned by the execution/reporting layer."""

    overall_status: MuscriptorRunStatus
    exit_code: MuscriptorRunExitCode
    run_id: str | None
    run_path: Path | None
    reports_path: Path | None
    success_count: int
    failed_count: int
    skipped_count: int
    quarantined_count: int
    aggregate_rtf: float | None
    projected_full_wall_time_sec: float | None
    peak_process_rss_bytes: int | None = None
    device_peak_memory_bytes: int | None = None
    fatal_reason: str | None = None
    scoring_wall_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.overall_status not in {"complete", "partial", "failed"}:
            raise ValueError("overall_status is invalid")
        if self.exit_code not in {0, 1, 2} or isinstance(self.exit_code, bool):
            raise ValueError("exit_code is invalid")
        if self.run_id is not None and (not isinstance(self.run_id, str) or not self.run_id):
            raise ValueError("run_id must be a nonempty string or None")
        for field in ("run_path", "reports_path"):
            value = getattr(self, field)
            if value is not None and not isinstance(value, Path):
                raise TypeError(f"{field} must be a Path or None")
        for field in ("success_count", "failed_count", "skipped_count", "quarantined_count"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field} must be a nonnegative integer")
        for field in ("aggregate_rtf", "projected_full_wall_time_sec", "scoring_wall_seconds"):
            value = getattr(self, field)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (float, int))
            ):
                raise TypeError(f"{field} must be a float or None")
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(f"{field} must be finite")
        if self.scoring_wall_seconds is not None and self.scoring_wall_seconds < 0:
            raise ValueError("scoring_wall_seconds must be nonnegative")
        for field in ("peak_process_rss_bytes", "device_peak_memory_bytes"):
            value = getattr(self, field)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{field} must be a nonnegative integer or None")
        if self.fatal_reason is not None and (
            not isinstance(self.fatal_reason, str) or not self.fatal_reason
        ):
            raise ValueError("fatal_reason must be a nonempty string or None")


MUSCRIPTOR_BACKEND_ERROR_POLICY: dict[str, tuple[str | None, str]] = {
    "inference_failed": ("inference_failed", "item_local"),
    "native_event_invalid": ("inference_failed", "item_local"),
    "invalid_request": ("inference_failed", "item_local"),
    "backend_closed": ("worker_protocol_failed", "poison"),
    "worker_error": ("worker_protocol_failed", "poison"),
    "worker_start_failed": (None, "fatal_preflight"),
    "backend_unavailable": ("backend_unavailable", "poison"),
    "worker_response_invalid": ("worker_protocol_failed", "poison"),
    "descriptor_invalid": (None, "fatal_preflight"),
    "backend_identity_invalid": (None, "fatal_preflight"),
    "worker_close_failed": (None, "finalization"),
}

RUNNER_FAILURE_TO_COHORT_REASON: dict[str, str] = {
    "source_audio_unavailable": "inference_failed",
    "source_audio_decode_failed": "inference_failed",
    "canonical_input_failed": "inference_failed",
    "prepared_input_failed": "inference_failed",
    "backend_unavailable": "backend_unavailable",
    "worker_protocol_failed": "backend_unavailable",
    "inference_failed": "inference_failed",
    "prediction_artifact_invalid": "prediction_artifact_invalid",
    "prediction_output_conflict": "prediction_artifact_invalid",
    "prediction_publish_failed": "prediction_artifact_invalid",
    "prediction_missing": "prediction_missing",
    "explicitly_skipped": "explicitly_skipped",
}

if not set(RUNNER_FAILURE_TO_COHORT_REASON.values()) <= COHORT_FAILURE_REASONS:
    raise RuntimeError("runner failure mapping contains an unknown cohort reason")

_SHA256_FIELDS = frozenset(
    {
        "backend_descriptor_sha256",
        "model_lock_sha256",
        "checkpoint_sha256",
        "inference_config_sha256",
    }
)
_INFERENCE_CONFIG_FIELDS = frozenset(
    {
        "schema",
        "backend_descriptor_sha256",
        "model_lock_sha256",
        "checkpoint_revision",
        "checkpoint_sha256",
        "adapter_revision",
        "prediction_map_version",
        "input_view_id",
        "canonicalization_revision",
        "device",
        "dtype",
        "input_sample_rate_hz",
        "chunk_duration_sec",
        "use_sampling",
        "temperature",
        "cfg_coef",
        "instruments",
        "batch_size",
        "no_eos_is_ok",
        "beam_size",
        "prelude_forcing",
    }
)
_COMMIT_RE = re.compile(r"[0-9a-f]{40}\Z")
_HEX_RE = re.compile(r"[0-9a-f]+\Z")
_SNAPSHOT_DISPOSITIONS = frozenset({"inferred", "resumed", "skipped", "quarantined", "failed"})
_SNAPSHOT_COUNTS = ("success_count", "failed_count", "skipped_count", "quarantined_count")
_RESUME_EVIDENCE_FIELDS = (
    "source_audio_id",
    "source_audio_sha256",
    "source_duration_sec",
    "input_audio_sha256",
    "prediction_path",
    "prediction_artifact_sha256",
    "wall_time_sec",
    "rtf",
)


def _require_commit(value: str) -> str:
    if not isinstance(value, str) or _COMMIT_RE.fullmatch(value) is None:
        raise StrictJsonError("crux_commit must be a lowercase 40-character commit")
    return value


def _require_hash(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise StrictJsonError(f"{field} must be lowercase SHA-256")
    return require_sha256(value, field)


def _require_revision(value: object, field: str = "checkpoint_revision") -> str:
    if not isinstance(value, str) or len(value) != 40 or _HEX_RE.fullmatch(value) is None:
        raise StrictJsonError(f"{field} must be lowercase 40-character hex")
    return value


def compute_model_lock_sha256(path: Path) -> str:
    """Return the exact SHA-256 of one checked-in model-lock file."""
    if not isinstance(path, Path):
        raise TypeError("model lock path must be a Path")
    return sha256_hex(read_regular_file_no_follow(path))


def build_inference_config(
    lock: MuscriptorModelLock,
    descriptor: BackendDescriptor,
    model_lock_sha256: str,
    *,
    input_view_id: str = MUSCRIPTOR_FULL_MIX_INPUT_VIEW_ID,
    separator_lock_sha256: str | None = None,
) -> dict[str, object]:
    """Build the closed inference-semantic identity payload from the lock."""
    if not isinstance(lock, MuscriptorModelLock):
        raise TypeError("lock must be MuscriptorModelLock")
    if not isinstance(descriptor, BackendDescriptor):
        raise TypeError("descriptor must be BackendDescriptor")
    descriptor_sha256 = _require_hash(descriptor.sha256, "backend_descriptor_sha256")
    model_lock = _require_hash(model_lock_sha256, "model_lock_sha256")
    return {
        "schema": MUSCRIPTOR_INFERENCE_CONFIG_SCHEMA,
        "backend_descriptor_sha256": descriptor_sha256,
        "model_lock_sha256": model_lock,
        "checkpoint_revision": lock.checkpoint_revision,
        "checkpoint_sha256": lock.checkpoint_sha256,
        "adapter_revision": MUSCRIPTOR_ADAPTER_REVISION,
        "prediction_map_version": MUSCRIPTOR_PREDICTION_MAP_ID,
        "input_view_id": input_view_id,
        **(
            {"separator_lock_sha256": separator_lock_sha256}
            if separator_lock_sha256 is not None
            else {}
        ),
        "canonicalization_revision": MUSCRIPTOR_CANONICALIZATION_REVISION,
        "device": lock.device,
        "dtype": lock.dtype,
        "input_sample_rate_hz": lock.input_sample_rate_hz,
        "chunk_duration_sec": Decimal(str(lock.chunk_duration_sec)),
        "use_sampling": lock.use_sampling,
        "temperature": Decimal(str(lock.temperature)),
        "cfg_coef": Decimal(str(lock.cfg_coef)),
        "instruments": list(lock.instruments),
        "batch_size": lock.batch_size,
        "no_eos_is_ok": lock.no_eos_is_ok,
        "beam_size": lock.beam_size,
        "prelude_forcing": lock.prelude_forcing,
    }


def inference_config_sha256(payload: Mapping[str, object]) -> str:
    """Hash exactly one canonical MuScriptor inference configuration."""
    if not isinstance(payload, Mapping) or "input_view_id" not in payload:
        raise StrictJsonError("inference config must contain the exact key set")
    view = payload["input_view_id"]
    if not isinstance(view, str) or view not in BENCHMARK_INPUT_VIEW_IDS:
        raise StrictJsonError("inference config input_view_id is invalid")
    expected_fields = _INFERENCE_CONFIG_FIELDS
    if view != FULL_MIX_INPUT_VIEW_ID:
        expected_fields = expected_fields | {"separator_lock_sha256"}
        _require_hash(payload.get("separator_lock_sha256"), "separator_lock_sha256")
    if set(payload) != expected_fields:
        raise StrictJsonError("inference config must contain the exact key set")
    if payload.get("schema") != MUSCRIPTOR_INFERENCE_CONFIG_SCHEMA:
        raise StrictJsonError(
            f"inference config schema must be {MUSCRIPTOR_INFERENCE_CONFIG_SCHEMA}"
        )
    for field in _SHA256_FIELDS & _INFERENCE_CONFIG_FIELDS:
        _require_hash(payload[field], field)
    _require_revision(payload["checkpoint_revision"])
    for field in (
        "adapter_revision",
        "prediction_map_version",
        "input_view_id",
        "canonicalization_revision",
        "device",
        "dtype",
    ):
        if not isinstance(payload[field], str) or not payload[field]:
            raise StrictJsonError(f"inference config {field} must be a nonempty string")
    if payload["adapter_revision"] != MUSCRIPTOR_ADAPTER_REVISION:
        raise StrictJsonError("inference config adapter_revision is invalid")
    if payload["prediction_map_version"] != MUSCRIPTOR_PREDICTION_MAP_ID:
        raise StrictJsonError("inference config prediction_map_version is invalid")
    if payload["canonicalization_revision"] != MUSCRIPTOR_CANONICALIZATION_REVISION:
        raise StrictJsonError("inference config canonicalization_revision is invalid")
    if not isinstance(payload["instruments"], list) or payload["instruments"] != ["drums"]:
        raise StrictJsonError("inference config instruments must be ['drums']")
    if not isinstance(payload["device"], str) or not payload["device"]:
        raise StrictJsonError("inference config device must be a nonempty string")
    if not isinstance(payload["dtype"], str) or not payload["dtype"]:
        raise StrictJsonError("inference config dtype must be a nonempty string")
    if isinstance(payload["input_sample_rate_hz"], bool) or not isinstance(
        payload["input_sample_rate_hz"], int
    ):
        raise StrictJsonError("inference config input_sample_rate_hz must be an integer")
    numeric_fields = ("chunk_duration_sec", "temperature", "cfg_coef")
    for field in numeric_fields:
        value = payload[field]
        if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
            raise StrictJsonError(f"inference config {field} must be numeric")
        if not math.isfinite(float(value)):
            raise StrictJsonError(f"inference config {field} must be finite")
    for field in ("use_sampling", "no_eos_is_ok", "prelude_forcing"):
        if not isinstance(payload[field], bool):
            raise StrictJsonError(f"inference config {field} must be boolean")
    for field in ("batch_size", "beam_size"):
        if isinstance(payload[field], bool) or not isinstance(payload[field], int):
            raise StrictJsonError(f"inference config {field} must be an integer")
    return sha256_hex(canonical_json_bytes(dict(payload)))


def _normalize_scope(
    include_simfile_ids: Iterable[int], exclude_simfile_ids: Iterable[int]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    def normalize(values: Iterable[int], field: str) -> tuple[int, ...]:
        if isinstance(values, (str, bytes)):
            raise ValueError(f"{field} must contain integer simfile IDs")
        try:
            values_tuple = tuple(values)
        except TypeError as error:
            raise ValueError(f"{field} must contain integer simfile IDs") from error
        for value in values_tuple:
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field} must contain positive integer simfile IDs")
        return tuple(sorted(set(values_tuple)))

    include = normalize(include_simfile_ids, "include_simfile_ids")
    exclude = normalize(exclude_simfile_ids, "exclude_simfile_ids")
    overlap = sorted(set(include) & set(exclude))
    if overlap:
        raise ValueError(f"include/exclude scope overlap: {overlap}")
    return include, exclude


def _validate_scope(
    include_simfile_ids: Iterable[int],
    exclude_simfile_ids: Iterable[int],
    loaded_manifest_ids: Iterable[int],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Normalize and validate scope membership before any backend work."""
    include, exclude = _normalize_scope(include_simfile_ids, exclude_simfile_ids)
    try:
        loaded = set(loaded_manifest_ids)
    except TypeError as error:
        raise ValueError("loaded manifest IDs must be iterable") from error
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in loaded):
        raise ValueError("loaded manifest IDs must be positive integers")
    unknown_include = sorted(set(include) - loaded)
    unknown_exclude = sorted(set(exclude) - loaded)
    if unknown_include:
        raise ValueError(f"unknown include simfile IDs: {unknown_include}")
    if unknown_exclude:
        raise ValueError(f"unknown exclude simfile IDs: {unknown_exclude}")
    return include, exclude


# The optional arguments keep this helper convenient for direct contract tests while the
# runner always supplies every identity value explicitly.
def build_run_id(
    reference_manifest_sha256: str,
    reference_timing_manifest_sha256: str,
    backend_descriptor_sha256: str,
    model_lock_sha256: str,
    checkpoint_revision: str,
    checkpoint_sha256: str,
    inference_config_sha256: str,
    include_simfile_ids: Iterable[int] = (),
    exclude_simfile_ids: Iterable[int] = (),
    *,
    reference_manifest_version: str = "",
    reference_timing_version: str = "",
    crux_commit: str | None = None,
    prediction_map_version: str = MUSCRIPTOR_PREDICTION_MAP_ID,
    input_view_id: str = MUSCRIPTOR_FULL_MIX_INPUT_VIEW_ID,
    adapter_revision: str = MUSCRIPTOR_ADAPTER_REVISION,
    prepared_input_manifest_sha256: str | None = None,
    environment_sha256: str | None = None,
) -> str:
    """Derive a deterministic run identity from every frozen execution input."""
    include, exclude = _normalize_scope(include_simfile_ids, exclude_simfile_ids)
    values: dict[str, JsonValue] = {
        "reference_manifest_sha256": _require_hash(
            reference_manifest_sha256, "reference_manifest_sha256"
        ),
        "reference_manifest_version": reference_manifest_version,
        "reference_timing_manifest_sha256": _require_hash(
            reference_timing_manifest_sha256, "reference_timing_manifest_sha256"
        ),
        "reference_timing_version": reference_timing_version,
        "model_lock_sha256": _require_hash(model_lock_sha256, "model_lock_sha256"),
        "checkpoint_revision": _require_revision(checkpoint_revision),
        "checkpoint_sha256": _require_hash(checkpoint_sha256, "checkpoint_sha256"),
        "backend_descriptor_sha256": _require_hash(
            backend_descriptor_sha256, "backend_descriptor_sha256"
        ),
        "inference_config_sha256": _require_hash(
            inference_config_sha256, "inference_config_sha256"
        ),
        "prediction_map_version": prediction_map_version,
        "input_view_id": input_view_id,
        "adapter_revision": adapter_revision,
        "crux_commit": crux_commit,
        "include_simfile_ids": list(include),
        "exclude_simfile_ids": list(exclude),
    }
    for field in (
        "prediction_map_version",
        "input_view_id",
        "adapter_revision",
    ):
        if not isinstance(values[field], str) or not values[field]:
            raise StrictJsonError(f"{field} must be a nonempty string")
    if prepared_input_manifest_sha256 is not None:
        values["prepared_input_manifest_sha256"] = _require_hash(
            prepared_input_manifest_sha256, "prepared_input_manifest_sha256"
        )
    if environment_sha256 is not None:
        values["environment_sha256"] = _require_hash(environment_sha256, "environment_sha256")
    if crux_commit is not None:
        values["crux_commit"] = _require_commit(crux_commit)
    return "muscriptor-" + sha256_hex(canonical_json_bytes(values))[:16]


def _normalize_snapshot_value(value: object) -> JsonValue:
    if value is None or isinstance(value, (bool, int, str, Decimal)):
        return value  # type: ignore[return-value]
    if isinstance(value, float):
        return quantize_six(value)
    if isinstance(value, Mapping):
        normalized: dict[str, JsonValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise StrictJsonError("run snapshot object keys must be strings")
            normalized[key] = _normalize_snapshot_value(item)
        return normalized
    if isinstance(value, (list, tuple)):
        return [_normalize_snapshot_value(item) for item in value]
    raise StrictJsonError(f"unsupported run snapshot value: {type(value).__name__}")


def _measure_runtime_environment(device: str) -> dict[str, JsonValue]:
    """Read the hardware and libraries used by the production in-process adapter."""
    import torch

    device_name = platform.machine()
    capability = driver = None
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"locked MuScriptor device {device} is unavailable")
        device_name = torch.cuda.get_device_name(device)
        capability = list(torch.cuda.get_device_capability(device))
        try:
            drivers = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
                check=True,
                capture_output=True,
                timeout=5,
            ).stdout.splitlines()
        except (OSError, subprocess.SubprocessError):
            drivers = []
        versions = sorted({line.strip() for line in drivers if line.strip()})
        driver = ", ".join(versions) or None
    elif device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("locked MuScriptor device mps is unavailable")
    return {
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "device": device,
        "device_name": device_name,
        "compute_capability": capability,
        "nvidia_driver_version": driver,
    }


def _validate_runtime_environment(snapshot: dict[str, JsonValue]) -> None:
    if "runtime_environment" not in snapshot and "environment_sha256" not in snapshot:
        return
    environment = snapshot.get("runtime_environment")
    expected_digest = _require_hash(snapshot.get("environment_sha256"), "environment_sha256")
    if not isinstance(environment, dict) or (
        sha256_hex(canonical_json_bytes(environment)) != expected_digest
        or environment.get("device") != snapshot.get("device")
        or "prepared_input_manifest_sha256" not in snapshot
    ):
        raise StrictJsonError("runtime_environment does not match its prepared run")
    required = ("device", "device_name", "python_version", "torch_version")
    optional = ("cuda_version", "cudnn_version", "nvidia_driver_version", "compute_capability")
    if set(environment) != {*required, *optional} or any(
        not isinstance(environment[k], str) or not environment[k] for k in required
    ):
        raise StrictJsonError("invalid MuScriptor runtime environment")
    if any(
        environment[k] is not None and not isinstance(environment[k], str)
        for k in ("cuda_version", "nvidia_driver_version")
    ) or (
        environment["cudnn_version"] is not None and type(environment["cudnn_version"]) is not int
    ):
        raise StrictJsonError("invalid MuScriptor runtime versions")
    capability = environment["compute_capability"]
    if environment["device"].startswith("cuda"):
        if (
            not environment["cuda_version"]
            or not isinstance(capability, list)
            or (len(capability) != 2 or any(type(n) is not int or n < 0 for n in capability))
        ):
            raise StrictJsonError("missing MuScriptor CUDA runtime evidence")
    elif capability is not None or environment["nvidia_driver_version"] is not None:
        raise StrictJsonError("unexpected MuScriptor GPU hardware evidence")


def _validate_snapshot(snapshot: dict[str, JsonValue]) -> dict[str, JsonValue]:
    if snapshot.get("schema") != MUSCRIPTOR_CORPUS_RUN_SCHEMA:
        raise StrictJsonError(f"run snapshot schema must be {MUSCRIPTOR_CORPUS_RUN_SCHEMA}")
    run_id = snapshot.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise StrictJsonError("run snapshot run_id must be a nonempty string")

    include = snapshot.get("include_simfile_ids", [])
    exclude = snapshot.get("exclude_simfile_ids", [])
    if not isinstance(include, list) or not isinstance(exclude, list):
        raise StrictJsonError("run snapshot scope must be arrays")
    normalized_include, normalized_exclude = _normalize_scope(include, exclude)
    snapshot["include_simfile_ids"] = list(normalized_include)
    snapshot["exclude_simfile_ids"] = list(normalized_exclude)

    items = snapshot.get("items", [])
    if not isinstance(items, list):
        raise StrictJsonError("run snapshot items must be an array")
    item_rows: list[dict[str, JsonValue]] = []
    item_ids: set[int] = set()
    for raw_item in items:
        if not isinstance(raw_item, dict):
            raise StrictJsonError("run snapshot item must be an object")
        simfile_id = raw_item.get("simfile_id")
        if isinstance(simfile_id, bool) or not isinstance(simfile_id, int) or simfile_id <= 0:
            raise StrictJsonError("run snapshot item simfile_id is invalid")
        if simfile_id in item_ids:
            raise StrictJsonError("run snapshot items must have unique simfile IDs")
        item_ids.add(simfile_id)
        disposition = raw_item.get("execution_disposition")
        if disposition is not None:
            if not isinstance(disposition, str) or disposition not in _SNAPSHOT_DISPOSITIONS:
                raise StrictJsonError("run snapshot execution disposition is invalid")
            if disposition == "skipped" and simfile_id not in set(normalized_exclude):
                raise StrictJsonError("skipped item requires explicit filter exclusion")
        item_rows.append(raw_item)
    if "prepared_input_manifest_sha256" in snapshot:
        _require_hash(snapshot["prepared_input_manifest_sha256"], "prepared_input_manifest_sha256")
        if item_ids != set(normalized_include):
            raise StrictJsonError("prepared run items must match the selected membership")
    _validate_runtime_environment(snapshot)
    item_rows.sort(key=lambda item: int(item["simfile_id"]))
    snapshot["items"] = item_rows

    overall_status = snapshot.get("overall_status")
    if overall_status is not None and overall_status not in {"complete", "partial", "failed"}:
        raise StrictJsonError("run snapshot overall_status is invalid")
    if overall_status == "complete":
        missing_counts = [field for field in _SNAPSHOT_COUNTS if field not in snapshot]
        if missing_counts:
            raise StrictJsonError("complete run snapshot requires all counts")
        missing_dispositions = [
            item["simfile_id"]
            for item in item_rows
            if item.get("execution_disposition") not in _SNAPSHOT_DISPOSITIONS
        ]
        if missing_dispositions:
            raise StrictJsonError("complete run snapshot requires item dispositions")

    if all(field in snapshot for field in _SNAPSHOT_COUNTS):
        expected = {field: snapshot[field] for field in _SNAPSHOT_COUNTS}
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in expected.values()
        ):
            raise StrictJsonError("run snapshot counts must be nonnegative integers")
        actual = {field: 0 for field in _SNAPSHOT_COUNTS}
        for item in item_rows:
            disposition = item.get("execution_disposition")
            if disposition in {"inferred", "resumed"}:
                actual["success_count"] += 1
            elif disposition == "failed":
                actual["failed_count"] += 1
            elif disposition == "skipped":
                actual["skipped_count"] += 1
            elif disposition == "quarantined":
                actual["quarantined_count"] += 1
        if (
            overall_status == "complete"
            or all("execution_disposition" in item for item in item_rows)
        ) and expected != actual:
            raise StrictJsonError("run snapshot counts do not reconcile with items")

    completed_at = snapshot.get("completed_at")
    if completed_at is not None and overall_status != "complete":
        raise StrictJsonError("completed timestamp is only valid for a completed run")
    return snapshot


def render_muscriptor_corpus_run(snapshot: Mapping[str, object]) -> bytes:
    """Normalize runtime values and render one canonical run document."""
    if not isinstance(snapshot, Mapping):
        raise TypeError("run snapshot must be a mapping")
    normalized = _normalize_snapshot_value(snapshot)
    if not isinstance(normalized, dict):  # pragma: no cover
        raise StrictJsonError("run snapshot must be an object")
    return canonical_json_bytes(_validate_snapshot(normalized))


def parse_muscriptor_corpus_run(
    content: bytes, *, expected_run_id: str | None = None
) -> dict[str, JsonValue]:
    """Parse and validate canonical run bytes, preserving Decimal numbers."""
    value = strict_json_loads(content, require_canonical=True)
    if not isinstance(value, dict):
        raise StrictJsonError("run snapshot must be an object")
    validated = _validate_snapshot(value)
    if canonical_json_bytes(validated) != content:
        raise StrictJsonError("run snapshot is not semantically canonical")
    if expected_run_id is not None and validated.get("run_id") != expected_run_id:
        raise StrictJsonError("run snapshot run_id does not match expected identity")
    return validated


def write_muscriptor_corpus_run(run_path: Path, snapshot: Mapping[str, object]) -> None:
    """Publish a run snapshot through the durable replacement helper."""
    if not isinstance(run_path, Path):
        raise TypeError("run_path must be a Path")
    atomic_replace_bytes(run_path, render_muscriptor_corpus_run(snapshot))


_write_muscriptor_corpus_run = write_muscriptor_corpus_run


@dataclass
class _MuscriptorExecutionState:
    loaded: LoadedReferenceSetRow
    mapping: ReferenceMappingResult | None
    snapshot: dict[str, object]
    source: ResolvedSourceAudio | None = None
    source_audio_kwargs: dict[str, str | None] | None = None


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _expected_muscriptor_descriptor(lock: MuscriptorModelLock) -> BackendDescriptor:
    """Use the adapter's lock-derived descriptor construction, not a fork."""
    descriptor = descriptor_for_lock(lock)
    if not isinstance(descriptor, BackendDescriptor):
        raise StrictJsonError("MuScriptor descriptor is invalid")
    try:
        normalized = normalize_known_backend_descriptor(descriptor.payload)
    except (StrictJsonError, TypeError, ValueError) as error:
        raise StrictJsonError("MuScriptor descriptor is invalid") from error
    if dict(descriptor.payload) != normalized:
        raise StrictJsonError("MuScriptor descriptor is invalid")
    if descriptor.payload.get("model_id") != lock.model_id:
        raise StrictJsonError("MuScriptor descriptor model_id does not match model lock")
    return descriptor


def _timestamp(value: datetime) -> str:
    if not isinstance(value, datetime):
        raise TypeError("clock must return a datetime")
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def _bounded_error(error: BaseException, *, limit: int = 512) -> str:
    detail = str(error).replace("\x00", " ").strip()
    if not detail:
        detail = type(error).__name__
    return detail[:limit]


def _bounded_close_error(error: MuscriptorBackendError | BaseException) -> dict[str, str]:
    code = getattr(error, "code", "worker_close_failed")
    if not isinstance(code, str) or not code:
        code = "worker_close_failed"
    return {"code": code[:128], "message": _bounded_error(error)}


def _snapshot_item(loaded: LoadedReferenceSetRow) -> dict[str, object]:
    source = loaded.source_row
    row: dict[str, object] = {
        "simfile_id": loaded.view.simfile_id,
        "eligibility_status": loaded.view.eligibility_status,
        "eligibility_reason_codes": list(loaded.view.eligibility_reason_codes),
        "eligibility_warnings": list(loaded.view.eligibility_warnings),
    }
    for field in (
        "selected_chart_key",
        "selected_chart_content_hash",
        "source_audio_key",
        "source_audio_content_hash",
    ):
        value = source.get(field)
        if value is not None:
            row[field] = value
    return row


def _snapshot_counts(items: Iterable[Mapping[str, object]]) -> dict[str, int]:
    counts = {field: 0 for field in _SNAPSHOT_COUNTS}
    for item in items:
        disposition = item.get("execution_disposition")
        if disposition in {"inferred", "resumed"}:
            counts["success_count"] += 1
        elif disposition == "failed":
            counts["failed_count"] += 1
        elif disposition == "skipped":
            counts["skipped_count"] += 1
        elif disposition == "quarantined":
            counts["quarantined_count"] += 1
    return counts


def _finite_positive(value: object, *, allow_zero: bool = False) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        return None
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0 or (numeric == 0 and not allow_zero):
        return None
    return numeric


def _project_runtime(
    items: Iterable[Mapping[str, object]],
    *,
    eligible_audio_durations: Iterable[float | None],
) -> dict[str, object]:
    """Calculate measured and projected wall time from successful rows."""
    rows = tuple(items)
    durations = tuple(eligible_audio_durations)
    available_durations = tuple(
        duration
        for duration in (_finite_positive(value) for value in durations)
        if duration is not None
    )
    duration_count = len(durations)
    duration_coverage_count = len(available_durations)
    full_duration = (
        sum(available_durations)
        if duration_count > 0 and duration_coverage_count == duration_count
        else None
    )

    measured_wall = 0.0
    measured_duration = 0.0
    measured_rows = 0
    for row in rows:
        if row.get("execution_disposition") not in {"inferred", "resumed"}:
            continue
        wall_time = _finite_positive(row.get("wall_time_sec"), allow_zero=True)
        audio_duration = _finite_positive(row.get("source_duration_sec"))
        if wall_time is None or audio_duration is None:
            continue
        measured_wall += wall_time
        measured_duration += audio_duration
        measured_rows += 1

    aggregate_rtf = (
        measured_wall / measured_duration if measured_rows and measured_duration else None
    )
    projected = (
        aggregate_rtf * full_duration if aggregate_rtf is not None and full_duration else None
    )
    return {
        "measured_wall_time_sec": measured_wall if measured_rows else None,
        "measured_audio_duration_sec": measured_duration if measured_rows else None,
        "aggregate_rtf": aggregate_rtf,
        "eligible_audio_duration_sec": full_duration,
        "eligible_audio_duration_coverage_count": duration_coverage_count,
        "eligible_audio_duration_total_count": duration_count,
        "projected_full_wall_time_sec": projected,
    }


def _process_peak_rss_bytes() -> int | None:
    try:
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (AttributeError, OSError, RuntimeError, ValueError):
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        return None
    # macOS reports bytes; Linux and most BSDs report KiB.
    return int(value if sys.platform == "darwin" else value * 1024)


def _device_peak_memory_bytes(backend: object | None) -> int | None:
    if backend is None:
        return None
    for name in ("device_peak_memory_bytes", "peak_memory_bytes"):
        value = getattr(backend, name, None)
        if callable(value):
            try:
                value = value()
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
                return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            continue
        return value
    return None


def _write_snapshot_checkpoint(
    run_path: Path,
    header: Mapping[str, object],
    items: Iterable[Mapping[str, object]],
    *,
    overall_status: MuscriptorRunStatus | None = None,
    completed_at: str | None = None,
    close_error: Mapping[str, object] | None = None,
    runtime: Mapping[str, object] | None = None,
    peak_process_rss_bytes: int | None = None,
    device_peak_memory_bytes: int | None = None,
    fatal_reason: str | None = None,
) -> None:
    snapshot: dict[str, object] = dict(header)
    snapshot["items"] = [
        dict(item) for item in sorted(items, key=lambda row: int(row["simfile_id"]))
    ]
    snapshot.update(_snapshot_counts(snapshot["items"]))  # type: ignore[arg-type]
    if overall_status is not None:
        snapshot["overall_status"] = overall_status
    if completed_at is not None:
        snapshot["completed_at"] = completed_at
    if close_error is not None:
        snapshot["close_error"] = dict(close_error)
    if runtime:
        snapshot.update(runtime)
    if fatal_reason is not None:
        snapshot["fatal_reason"] = fatal_reason
    if overall_status is not None:
        snapshot["peak_process_rss_bytes"] = peak_process_rss_bytes
        snapshot["device_peak_memory_bytes"] = device_peak_memory_bytes
    _write_muscriptor_corpus_run(run_path, snapshot)


def _source_failure_code(error: BaseException) -> str:
    detail = _bounded_error(error).lower()
    if isinstance(error, (OSError, RuntimeError)) or any(
        marker in detail for marker in ("decode", "unreadable", "invalid wav", "header")
    ):
        return "source_audio_decode_failed"
    return "source_audio_unavailable"


def _set_failed(item: dict[str, object], code: str, error: BaseException | str) -> None:
    item["execution_disposition"] = "failed"
    item["runner_failure_code"] = code
    item["failure_detail"] = (
        _bounded_error(error)
        if isinstance(error, BaseException)
        else _bounded_error(ValueError(error))
    )


def _set_resume_rejection_failed(
    item: dict[str, object],
    prior_row: Mapping[str, object],
    code: str,
    error: BaseException | str,
) -> None:
    if prior_row:
        for field in _RESUME_EVIDENCE_FIELDS:
            if field in prior_row:
                item[field] = prior_row[field]
            else:
                item.pop(field, None)
    _set_failed(item, code, error)


def _set_skipped(item: dict[str, object]) -> None:
    item["execution_disposition"] = "skipped"
    item["runner_failure_code"] = "explicitly_skipped"


def _set_quarantined(item: dict[str, object]) -> None:
    item["execution_disposition"] = "quarantined"
    item["runner_failure_code"] = "reference_quarantined"


def _remove_temporary_input(path: Path, input_root: Path) -> None:
    try:
        path.resolve().relative_to(input_root.resolve())
    except (OSError, RuntimeError, ValueError):
        return
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _read_existing_prediction(path: Path) -> tuple[bool, bytes | None]:
    try:
        return True, read_regular_file_no_follow(path)
    except FileNotFoundError:
        return False, None
    except OSError:
        return True, None


_PUBLISH_ENVIRONMENT_ERRNOS = frozenset(
    value
    for value in (
        errno.ENOSPC,
        errno.EROFS,
        errno.EACCES,
        errno.EPERM,
        getattr(errno, "EDQUOT", None),
    )
    if value is not None
)


def _publish_environment_error(error: BaseException) -> OSError | None:
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, OSError) and current.errno in _PUBLISH_ENVIRONMENT_ERRNOS:
            return current
        current = current.__cause__ or current.__context__
    return None


def _linked_prediction_artifact_sha256(path: Path, prediction: MappedPrediction) -> str | None:
    try:
        content = read_regular_file_no_follow(path)
        if content != render_prediction_artifact(prediction):
            return None
    except (OSError, PredictionArtifactError):
        return None
    return sha256_hex(content)


def _cohort_item_from_run_row(
    identity: CohortIdentity,
    row: Mapping[str, object],
    mapping: ReferenceMappingResult | None,
    *,
    output_dir: Path,
) -> CohortItem:
    """Adapt one persisted execution row to the HPA-325 item contract."""
    if not isinstance(identity, CohortIdentity):
        raise TypeError("identity must be CohortIdentity")
    if not isinstance(row, Mapping):
        raise TypeError("run row must be a mapping")
    if not isinstance(output_dir, Path):
        raise TypeError("output_dir must be a Path")
    raw_simfile_id = row.get("simfile_id")
    if isinstance(raw_simfile_id, bool) or not isinstance(raw_simfile_id, (int, str)):
        raise ValueError("run row simfile_id is invalid")
    simfile_id = str(raw_simfile_id)
    if not simfile_id:
        raise ValueError("run row simfile_id is invalid")
    warnings_value = row.get("eligibility_warnings", ())
    if isinstance(warnings_value, (list, tuple)) and all(
        isinstance(value, str) for value in warnings_value
    ):
        warnings = tuple(warnings_value)
    else:
        warnings = ()

    disposition = row.get("execution_disposition")
    if disposition in {"inferred", "resumed"}:
        prediction_path_value = row.get("prediction_path")
        if not isinstance(prediction_path_value, str) or not prediction_path_value:
            return cohort_item_without_prediction(
                identity,
                simfile_id,
                mapping,
                status="failed",
                failure_reason="prediction_missing",
                warnings=warnings,
            )
        artifact_path = Path(prediction_path_value)
        if not artifact_path.is_absolute():
            artifact_path = output_dir / artifact_path
        try:
            content = read_regular_file_no_follow(artifact_path)
        except FileNotFoundError:
            return cohort_item_without_prediction(
                identity,
                simfile_id,
                mapping,
                status="failed",
                failure_reason="prediction_missing",
                warnings=warnings,
            )
        except OSError:
            return cohort_item_without_prediction(
                identity,
                simfile_id,
                mapping,
                status="failed",
                failure_reason="prediction_artifact_invalid",
                warnings=warnings,
            )
        if mapping is None:
            return cohort_item_without_prediction(
                identity,
                simfile_id,
                mapping,
                status="failed",
                failure_reason="prediction_artifact_invalid",
                warnings=warnings,
            )
        try:
            artifact = read_prediction_artifact(content)
            if not prediction_artifact_matches_run_row(
                artifact,
                row,
                expected_input_view_id=identity.input_view_id,
            ):
                return cohort_item_without_prediction(
                    identity,
                    simfile_id,
                    mapping,
                    status="failed",
                    failure_reason="prediction_artifact_invalid",
                    warnings=warnings,
                )
            return cohort_item_from_validated_prediction_artifact(
                identity,
                simfile_id,
                mapping,
                artifact,
                warnings=warnings,
            )
        except (PredictionArtifactError, StrictJsonError, TypeError, ValueError):
            return cohort_item_without_prediction(
                identity,
                simfile_id,
                mapping,
                status="failed",
                failure_reason="prediction_artifact_invalid",
                warnings=warnings,
            )

    if disposition == "quarantined":
        return cohort_item_without_prediction(
            identity,
            simfile_id,
            mapping,
            status="quarantined",
            failure_reason="reference_quarantined",
            warnings=warnings,
        )
    if disposition == "skipped":
        runner_code = row.get("runner_failure_code", "explicitly_skipped")
        failure_reason = RUNNER_FAILURE_TO_COHORT_REASON.get(
            runner_code if isinstance(runner_code, str) else "explicitly_skipped",
            "explicitly_skipped",
        )
        return cohort_item_without_prediction(
            identity,
            simfile_id,
            mapping,
            status="skipped",
            failure_reason=failure_reason,
            warnings=warnings,
        )

    runner_code = row.get("runner_failure_code")
    if not isinstance(runner_code, str) or not runner_code:
        runner_code = "backend_unavailable"
    failure_reason = RUNNER_FAILURE_TO_COHORT_REASON.get(runner_code, "backend_unavailable")
    return cohort_item_without_prediction(
        identity,
        simfile_id,
        mapping,
        status="failed",
        failure_reason=failure_reason,
        warnings=warnings,
    )


def build_muscriptor_cohort_from_snapshot(
    snapshot: Mapping[str, object],
    *,
    mappings: Mapping[int, ReferenceMappingResult | None],
    output_dir: Path,
) -> tuple[CohortIdentity, tuple[CohortItem, ...]]:
    """Reconstruct the HPA-325 cohort from one persisted run snapshot."""
    if not isinstance(snapshot, Mapping):
        raise TypeError("snapshot must be a mapping")
    if not isinstance(output_dir, Path):
        raise TypeError("output_dir must be a Path")
    items = snapshot.get("items", [])
    if not isinstance(items, list):
        raise ValueError("run snapshot items must be a list")
    identity = _cohort_identity_from_snapshot(snapshot)
    cohort_items = tuple(
        _cohort_item_from_run_row(
            identity,
            row,
            mappings.get(int(row["simfile_id"])),
            output_dir=output_dir,
        )
        for row in items
        if isinstance(row, Mapping)
    )
    return identity, cohort_items


def _prediction_relative_path(path: Path, output_dir: Path) -> str:
    try:
        return path.resolve().relative_to(output_dir.resolve()).as_posix()
    except (OSError, RuntimeError, ValueError):
        return path.as_posix()


def seed_prepared_prediction(
    source_run_path: Path,
    simfile_id: int,
    output_dir: Path,
    *,
    environment_sha256: str,
) -> Path:
    """Copy one verified prediction into the same measured environment's cache."""
    environment = _require_hash(environment_sha256, "environment_sha256")
    snapshot = parse_muscriptor_corpus_run(
        read_regular_file_no_follow(source_run_path), expected_run_id=source_run_path.parent.name
    )
    if snapshot.get("environment_sha256") != environment:
        raise ValueError("prediction producer environment differs from the requested environment")
    identity = _cohort_identity_from_snapshot(snapshot)
    rows = {row["simfile_id"]: row for row in snapshot["items"]}
    row = rows.get(simfile_id)
    if row is None or row.get("execution_disposition") not in {"inferred", "resumed"}:
        raise ValueError("source run has no successful prediction for the requested song")

    source_root = source_run_path.parents[2]
    relative = prediction_path(
        Path(),
        simfile_id=simfile_id,
        source_audio_sha256=row.get("source_audio_sha256"),
        backend_descriptor_sha256=identity.backend_descriptor_sha256,
        inference_config_sha256=snapshot["inference_config_sha256"],
    )
    scoped = Path("environments") / environment / relative
    if row.get("prediction_path") == scoped.as_posix():
        source = source_root / scoped
    elif (
        row.get("prediction_path") == relative.as_posix()
        and row["execution_disposition"] == "inferred"
    ):
        # An older flat cache has no environment namespace. Only the run that
        # actually inferred these particular bytes can establish their origin.
        source = source_root / relative
    else:
        raise ValueError("prediction path or producer provenance does not match the source run")
    content = read_regular_file_no_follow(source)
    artifact = read_prediction_artifact(content)
    if (
        snapshot["inference_config"]["backend_descriptor_sha256"]
        != identity.backend_descriptor_sha256
        or artifact.prediction.descriptor.sha256 != identity.backend_descriptor_sha256
        or dict(artifact.prediction.descriptor.payload) != snapshot["backend_descriptor"]
        or any(
            event.prediction_map_version != identity.prediction_map_version
            for event in artifact.prediction.events
        )
        or not prediction_artifact_matches_run_row(
            artifact, row, expected_input_view_id=identity.input_view_id
        )
    ):
        raise ValueError("source prediction does not match the producing run")
    target = output_dir / scoped
    publish_immutable_file(target, content)
    return target


def _build_run_header(
    *,
    request: MuscriptorCorpusRunRequest,
    reference_manifest: LoadedReferenceSetManifest,
    timing_manifest: LoadedReferenceTimingManifest,
    descriptor: BackendDescriptor,
    lock: MuscriptorModelLock,
    model_lock_sha256: str,
    inference_config: Mapping[str, object],
    inference_config_sha: str,
    run_id: str,
    started_at: str,
) -> dict[str, object]:
    return {
        "schema": MUSCRIPTOR_CORPUS_RUN_SCHEMA,
        "run_id": run_id,
        "reference_manifest_sha256": reference_manifest.manifest_sha256,
        "reference_manifest_version": reference_manifest.corpus_version,
        "reference_timing_manifest_sha256": timing_manifest.manifest_sha256,
        "reference_timing_version": timing_manifest.corpus_version,
        "backend_descriptor_sha256": descriptor.sha256,
        "backend_descriptor": dict(descriptor.payload),
        "model_id": lock.model_id,
        "model_lock_sha256": model_lock_sha256,
        "checkpoint_revision": lock.checkpoint_revision,
        "checkpoint_sha256": lock.checkpoint_sha256,
        "checkpoint_byte_length": lock.checkpoint_byte_length,
        "checkpoint_config_sha256": lock.checkpoint_config_sha256,
        "checkpoint_config_byte_length": lock.checkpoint_config_byte_length,
        "adapter_revision": MUSCRIPTOR_ADAPTER_REVISION,
        "inference_config": dict(inference_config),
        "inference_config_sha256": inference_config_sha,
        "prediction_map_version": MUSCRIPTOR_PREDICTION_MAP_ID,
        "input_view_id": inference_config["input_view_id"],
        "canonicalization_revision": MUSCRIPTOR_CANONICALIZATION_REVISION,
        "device": lock.device,
        "dtype": lock.dtype,
        "crux_commit": request.crux_commit,
        "include_simfile_ids": list(request.include_simfile_ids),
        "exclude_simfile_ids": list(request.exclude_simfile_ids),
        "started_at": started_at,
    }


def _fatal_outcome(
    *,
    fatal_reason: str | None = None,
    run_id: str | None = None,
    run_path: Path | None = None,
) -> MuscriptorCorpusRunOutcome:
    return MuscriptorCorpusRunOutcome(
        overall_status="failed",
        exit_code=2,
        run_id=run_id,
        run_path=run_path,
        reports_path=None,
        success_count=0,
        failed_count=0,
        skipped_count=0,
        quarantined_count=0,
        aggregate_rtf=None,
        projected_full_wall_time_sec=None,
        fatal_reason=fatal_reason,
    )


def _cohort_identity_from_snapshot(snapshot: Mapping[str, object]) -> CohortIdentity:
    descriptor = snapshot.get("backend_descriptor")
    if not isinstance(descriptor, Mapping):
        raise ValueError("run snapshot backend descriptor is missing")
    backend_id = descriptor.get("backend_id")
    descriptor_model_id = descriptor.get("model_id")
    model_id = snapshot.get("model_id", descriptor_model_id)
    inference_config = snapshot.get("inference_config")
    prediction_map_version = snapshot.get("prediction_map_version", MUSCRIPTOR_PREDICTION_MAP_ID)
    if isinstance(inference_config, Mapping):
        configured_map = inference_config.get("prediction_map_version")
        if isinstance(configured_map, str) and configured_map:
            prediction_map_version = configured_map
    values = {
        "cohort_id": snapshot.get("run_id"),
        "reference_manifest_sha256": snapshot.get("reference_manifest_sha256"),
        "reference_timing_version": snapshot.get("reference_timing_version"),
        "taxonomy_version": TAXONOMY_VERSION,
        "lane_map_version": DTX_LANE_MAP_VERSION,
        "backend_id": backend_id,
        "model_id": model_id,
        "model_lock_sha256": snapshot.get("model_lock_sha256"),
        "backend_descriptor_sha256": snapshot.get("backend_descriptor_sha256"),
        "prediction_map_version": prediction_map_version,
        "input_view_id": snapshot.get("input_view_id"),
    }
    if any(not isinstance(value, str) or not value for value in values.values()):
        raise ValueError("run snapshot does not contain a complete cohort identity")
    view = values["input_view_id"]
    if view not in BENCHMARK_INPUT_VIEW_IDS:
        raise ValueError("run snapshot input view is unsupported")
    if view != FULL_MIX_INPUT_VIEW_ID or "prepared_input_manifest_sha256" in snapshot:
        _require_hash(
            snapshot.get("prepared_input_manifest_sha256"), "prepared_input_manifest_sha256"
        )
        if not (
            isinstance(inference_config, Mapping)
            and inference_config.get("input_view_id") == view
            and inference_config_sha256(inference_config) == snapshot.get("inference_config_sha256")
        ):
            raise ValueError("run snapshot inference configuration disagrees with input identity")
    return CohortIdentity(**values)  # type: ignore[arg-type]


def _finalize_scoring_and_outcome(
    snapshot: Mapping[str, object],
    *,
    run_id: str,
    run_path: Path,
    reports_path: Path,
    aggregate_rtf: float | None,
    projected_full_wall_time_sec: float | None,
    peak_process_rss_bytes: int | None = None,
    device_peak_memory_bytes: int | None = None,
    mappings: Mapping[int, ReferenceMappingResult | None] | None = None,
    output_dir: Path | None = None,
    fatal_reason: str | None = None,
    scoring_clock: Callable[[], float] | None = None,
) -> MuscriptorCorpusRunOutcome:
    """Assemble HPA-325 items, score them, and publish canonical reports."""
    reports_path.mkdir(parents=True, exist_ok=True)
    items = snapshot.get("items", [])
    if not isinstance(items, list):
        return _fatal_outcome()
    resolved_output_dir = output_dir or run_path.parents[2]
    identity, cohort_items = build_muscriptor_cohort_from_snapshot(
        snapshot,
        mappings=mappings or {},
        output_dir=resolved_output_dir,
    )
    started = scoring_clock() if scoring_clock is not None else None
    score_result = score_cohort(identity, cohort_items, diagnostics_for=())
    write_cohort_reports(score_result, reports_path)
    scoring_wall_seconds = (
        scoring_clock() - started if scoring_clock is not None and started is not None else None
    )
    population = score_result.population
    counts = {
        "success_count": population.success_count,
        "failed_count": population.failed_count,
        "skipped_count": population.skipped_count,
        "quarantined_count": population.quarantined_count,
    }
    status = snapshot.get("overall_status")
    if status not in {"complete", "partial", "failed"}:
        status = "partial"
    if status == "complete" and counts["failed_count"]:
        status = "partial"
    return MuscriptorCorpusRunOutcome(
        overall_status=status,  # type: ignore[arg-type]
        exit_code=0 if status == "complete" else 2 if status == "failed" else 1,
        run_id=run_id,
        run_path=run_path,
        reports_path=reports_path,
        success_count=counts["success_count"],
        failed_count=counts["failed_count"],
        skipped_count=counts["skipped_count"],
        quarantined_count=counts["quarantined_count"],
        aggregate_rtf=aggregate_rtf,
        projected_full_wall_time_sec=projected_full_wall_time_sec,
        peak_process_rss_bytes=peak_process_rss_bytes,
        device_peak_memory_bytes=device_peak_memory_bytes,
        fatal_reason=fatal_reason,
        scoring_wall_seconds=scoring_wall_seconds,
    )


def classify_muscriptor_backend_error(code: str) -> tuple[str | None, str]:
    """Map an adapter code to runner failure family and disposition."""
    if not isinstance(code, str):
        return "worker_protocol_failed", "poison"
    return MUSCRIPTOR_BACKEND_ERROR_POLICY.get(code, ("worker_protocol_failed", "poison"))


_RUN_IDENTITY_FIELDS = (
    "schema",
    "run_id",
    "prepared_input_manifest_sha256",
    "environment_sha256",
    "runtime_environment",
    "reference_manifest_sha256",
    "reference_manifest_version",
    "reference_timing_manifest_sha256",
    "reference_timing_version",
    "model_lock_sha256",
    "checkpoint_revision",
    "checkpoint_sha256",
    "backend_descriptor_sha256",
    "backend_descriptor",
    "inference_config",
    "inference_config_sha256",
    "prediction_map_version",
    "input_view_id",
    "adapter_revision",
    "canonicalization_revision",
    "device",
    "dtype",
    "crux_commit",
    "include_simfile_ids",
    "exclude_simfile_ids",
)


def _resume_snapshot_matches_header(
    prior_snapshot: Mapping[str, object],
    header: Mapping[str, object],
) -> bool:
    return all(prior_snapshot.get(field) == header.get(field) for field in _RUN_IDENTITY_FIELDS)


def _prior_source_matches(
    prior_row: Mapping[str, object],
    source: ResolvedSourceAudio,
) -> bool:
    for field, current in (
        ("source_audio_id", source.source_audio_id),
        ("source_audio_sha256", source.source_audio_sha256),
    ):
        previous = prior_row.get(field)
        if previous is not None and previous != current:
            return False
    previous_duration = prior_row.get("source_duration_sec")
    if previous_duration is not None:
        previous_numeric = _finite_positive(previous_duration)
        current_numeric = _finite_positive(source.duration_sec)
        if previous_numeric is None or current_numeric is None:
            return False
        # The snapshot stores float durations rounded to six decimal places.
        return previous_numeric == float(quantize_six(current_numeric))
    return True


# pylint: disable=too-many-arguments,too-many-return-statements,too-many-locals
# pylint: disable=too-many-branches,too-many-statements
def run_muscriptor_corpus(
    request: MuscriptorCorpusRunRequest,
    *,
    backend_factory: Callable[..., MuscriptorBackend] = create_backend,
    perf_counter: Callable[[], float] = time.perf_counter,
    clock: Callable[[], datetime] = _utc_now,
) -> MuscriptorCorpusRunOutcome:
    """Run one MuScriptor corpus sequentially through one lazy backend."""
    if not isinstance(request, MuscriptorCorpusRunRequest):
        raise TypeError("request must be MuscriptorCorpusRunRequest")

    # Everything that can reject immutable lineage, scope, model identity, or
    # checkpoint bytes is deliberately above the injected backend factory.
    try:
        reference_manifest = load_reference_set_manifest(request.reference_manifest_path)
        timing_manifest = load_reference_timing_manifest(request.timing_manifest_path)
        loaded_ids = {row.view.simfile_id for row in reference_manifest.rows}
        prepared = (
            load_prepared_input_manifest(request.prepared_input_manifest_path)
            if request.prepared_input_manifest_path is not None
            else None
        )
        prepared_rows = {row.simfile_id: row for row in prepared.rows} if prepared else {}
        if prepared is not None:
            if (
                prepared.reference_manifest_sha256 != reference_manifest.manifest_sha256
                or prepared.timing_manifest_sha256 != timing_manifest.manifest_sha256
                or not prepared_rows
                or not prepared_rows.keys() <= loaded_ids
            ):
                raise ValueError("prepared input membership or reference lineage mismatch")
            loaded_ids = set(prepared_rows)
        include_ids, exclude_ids = _validate_scope(
            request.include_simfile_ids,
            request.exclude_simfile_ids,
            loaded_ids,
        )
        scoring_manifest = reference_manifest
        if prepared is not None:
            if not include_ids:
                include_ids = tuple(sorted(loaded_ids - set(exclude_ids)))
            selected_ids = set(include_ids)
            scoring_manifest = replace(
                reference_manifest,
                rows=tuple(
                    row for row in reference_manifest.rows if row.view.simfile_id in selected_ids
                ),
            )
        mappings = preflight_reference_mappings(
            scoring_manifest,
            timing_manifest,
            timing_output_root=request.timing_manifest_path.parent.parent,
        )
        lock_path = _model_lock_path()
        checkpoint_dir = _checkpoint_dir()
        lock = load_muscriptor_model_lock(lock_path)
        model_lock_sha = compute_model_lock_sha256(lock_path)
        verify_muscriptor_checkpoint(lock, checkpoint_dir)
        descriptor = _expected_muscriptor_descriptor(lock)
        view = prepared.input_view_id if prepared else FULL_MIX_INPUT_VIEW_ID
        inference_payload = build_inference_config(
            lock,
            descriptor,
            model_lock_sha,
            input_view_id=view,
            separator_lock_sha256=prepared.separator_lock_sha256 if prepared else None,
        )
        config_sha = inference_config_sha256(inference_payload)
        environment = None
        environment_sha = None
        if prepared is not None and backend_factory is create_backend:
            try:
                environment = _measure_runtime_environment(lock.device)
            except (ImportError, OSError, RuntimeError, ValueError, AssertionError) as error:
                return _fatal_outcome(
                    fatal_reason=f"runtime_environment_failed: {_bounded_error(error)}"
                )
            environment_sha = sha256_hex(canonical_json_bytes(environment))
        run_identity = dict(
            reference_manifest_sha256=reference_manifest.manifest_sha256,
            reference_timing_manifest_sha256=timing_manifest.manifest_sha256,
            backend_descriptor_sha256=descriptor.sha256,
            model_lock_sha256=model_lock_sha,
            checkpoint_revision=lock.checkpoint_revision,
            checkpoint_sha256=lock.checkpoint_sha256,
            inference_config_sha256=config_sha,
            include_simfile_ids=include_ids,
            exclude_simfile_ids=exclude_ids,
            reference_manifest_version=reference_manifest.corpus_version,
            reference_timing_version=timing_manifest.corpus_version,
            crux_commit=request.crux_commit,
            input_view_id=view,
            prepared_input_manifest_sha256=prepared.sha256 if prepared else None,
        )
        run_id = build_run_id(**run_identity, environment_sha256=environment_sha)
        if (
            environment_sha is not None
            and request.resume
            and not (request.output_dir / "runs" / run_id / "run.json").exists()
        ):
            legacy_id = build_run_id(**run_identity)
            legacy_path = request.output_dir / "runs" / legacy_id / "run.json"
            try:
                prior = parse_muscriptor_corpus_run(
                    read_regular_file_no_follow(legacy_path), expected_run_id=legacy_id
                )
            except (OSError, TypeError, ValueError):
                # The environment-specific run has its own checkpoint identity.
                pass
            else:
                if prior.get("environment_sha256") == environment_sha:
                    run_id = legacy_id
    except (
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        StrictJsonError,
    ):
        return _fatal_outcome()

    run_dir = request.output_dir / "runs" / run_id
    run_path = run_dir / "run.json"
    reports_path = run_dir / "reports"
    input_root = run_dir / "inputs"
    try:
        if prepared is not None:
            temporary_root = input_root.resolve()
            for shared_root in (prepared.path.parent.resolve(), request.cache_dir.resolve()):
                if temporary_root.is_relative_to(shared_root) or shared_root.is_relative_to(
                    temporary_root
                ):
                    raise ValueError("run inputs overlap the shared input directory")
        started_at = _timestamp(clock())
    except (OSError, TypeError, ValueError, RuntimeError):
        return _fatal_outcome()
    header = _build_run_header(
        request=request,
        reference_manifest=reference_manifest,
        timing_manifest=timing_manifest,
        descriptor=descriptor,
        lock=lock,
        model_lock_sha256=model_lock_sha,
        inference_config=inference_payload,
        inference_config_sha=config_sha,
        run_id=run_id,
        started_at=started_at,
    )

    prediction_root = request.output_dir
    if prepared is not None:
        # Custom adapters without measured provenance can score fresh outputs,
        # but must never contribute a cache hit to a measured production run.
        prediction_root = run_dir / "unmeasured"
        header["prepared_input_manifest_sha256"] = prepared.sha256
        header["include_simfile_ids"] = list(include_ids)
        if environment_sha is not None:
            header["runtime_environment"] = environment
            header["environment_sha256"] = environment_sha
            prediction_root = request.output_dir / "environments" / environment_sha

    resume_rows: dict[int, Mapping[str, object]] = {}
    if request.resume and run_path.exists():
        try:
            prior_snapshot = parse_muscriptor_corpus_run(
                read_regular_file_no_follow(run_path), expected_run_id=run_id
            )
            if not _resume_snapshot_matches_header(prior_snapshot, header):
                if prior_snapshot.get("environment_sha256") != header.get("environment_sha256"):
                    return _fatal_outcome(
                        fatal_reason="runtime_environment_mismatch",
                        run_id=run_id,
                        run_path=run_path,
                    )
                return _fatal_outcome()
            prior_items = prior_snapshot.get("items", [])
            if isinstance(prior_items, list):
                resume_rows = {
                    int(row["simfile_id"]): row
                    for row in prior_items
                    if isinstance(row, Mapping) and isinstance(row.get("simfile_id"), int)
                }
            if environment_sha is not None:
                # Save attributable legacy predictions before checkpointing the
                # run again. Flat resumed rows cannot establish producer identity.
                for sid, row in resume_rows.copy().items():
                    recorded_path = row.get("prediction_path")
                    if not isinstance(recorded_path, str) or not recorded_path.startswith(
                        "predictions/"
                    ):
                        continue
                    if row.get("execution_disposition") == "inferred":
                        try:
                            seed_prepared_prediction(
                                run_path,
                                sid,
                                request.output_dir,
                                environment_sha256=environment_sha,
                            )
                        except FileNotFoundError:
                            # Missing artifacts are recomputed in the current namespace.
                            pass
                        # Keep the attributable digest under the scoped path if the
                        # next checkpoint is interrupted before this song is visited.
                        resume_rows[sid] = {
                            **row,
                            "prediction_path": (
                                Path("environments") / environment_sha / recorded_path
                            ).as_posix(),
                        }
                    else:
                        del resume_rows[sid]
        except (OSError, StrictJsonError, ValueError):
            return _fatal_outcome()

    if run_path.exists() and not request.resume:
        return _fatal_outcome()
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        input_root.mkdir(parents=True, exist_ok=True)
        states: list[_MuscriptorExecutionState] = []
        include_set = set(include_ids)
        exclude_set = set(exclude_ids)
        for loaded in sorted(scoring_manifest.rows, key=lambda row: row.view.simfile_id):
            simfile_id = loaded.view.simfile_id
            if include_set and simfile_id not in include_set:
                continue
            row = _snapshot_item(loaded)
            prior_row = resume_rows.get(simfile_id)
            if request.resume and prior_row is not None:
                for field in _RESUME_EVIDENCE_FIELDS:
                    if field in prior_row:
                        row[field] = prior_row[field]
            state = _MuscriptorExecutionState(loaded, mappings.get(simfile_id), row)
            states.append(state)
            if simfile_id in exclude_set:
                _set_skipped(row)
            elif prepared is not None and (cause := prepared_rows[simfile_id].failure_code):
                _set_failed(row, "prepared_input_failed", cause)
            elif loaded.view.eligibility_status != "eligible":
                _set_quarantined(row)
        _write_snapshot_checkpoint(run_path, header, (state.snapshot for state in states))
    except (OSError, RuntimeError, TypeError, ValueError, StrictJsonError):
        return _fatal_outcome()

    try:
        cache_index = CacheIndexStore.load(request.cache_dir)
    except (OSError, RuntimeError, TypeError, ValueError):
        return _fatal_outcome()

    eligible_states = [
        state
        for state in states
        if state.loaded.view.eligibility_status == "eligible"
        and state.snapshot.get("execution_disposition") is None
    ]
    # First pass: verify every source identity and duration without retaining bodies.
    for state in eligible_states:
        source_row = state.loaded.source_row
        source_audio_key = source_row.get("source_audio_key")
        source_audio_content_hash = source_row.get("source_audio_content_hash")
        source_endpoint_sha256 = source_row.get("source_endpoint_sha256")
        source_bucket = source_row.get("source_bucket")
        source_audio_kwargs = {
            "source_audio_key": source_audio_key if isinstance(source_audio_key, str) else None,
            "source_audio_content_hash": (
                source_audio_content_hash if isinstance(source_audio_content_hash, str) else None
            ),
            "source_endpoint_sha256": (
                source_endpoint_sha256 if isinstance(source_endpoint_sha256, str) else None
            ),
            "source_bucket": source_bucket if isinstance(source_bucket, str) else None,
        }
        try:
            source = resolve_source_audio(
                source_row,
                request.cache_dir,
                cache_index,
                **source_audio_kwargs,
                load_body=False,
            )
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            _set_failed(state.snapshot, _source_failure_code(error), error)
            continue
        state.source = source
        state.source_audio_kwargs = source_audio_kwargs
        prior_row = resume_rows.get(state.loaded.view.simfile_id)
        if (
            request.resume
            and prior_row is not None
            and not _prior_source_matches(prior_row, source)
        ):
            _set_resume_rejection_failed(
                state.snapshot,
                prior_row,
                "prediction_artifact_invalid",
                "source evidence does not match persisted run evidence",
            )
            continue
        state.snapshot["source_audio_id"] = source.source_audio_id
        state.snapshot["source_audio_sha256"] = source.source_audio_sha256
        state.snapshot["source_duration_sec"] = source.duration_sec

    try:
        _write_snapshot_checkpoint(run_path, header, (state.snapshot for state in states))
    except (OSError, RuntimeError, TypeError, ValueError, StrictJsonError):
        return _fatal_outcome()

    backend: MuscriptorBackend | None = None
    backend_descriptor = descriptor
    stop_after_poison = False
    fatal_backend_error = False
    fatal_reason: str | None = None
    fatal_run_error = False
    staging_error: PreparedInputStagingError | None = None
    interrupted_error: BaseException | None = None
    close_error: dict[str, str] | None = None
    device_peak_memory: int | None = None

    try:
        for state in eligible_states:
            if stop_after_poison:
                break
            item = state.snapshot
            if item.get("execution_disposition") == "failed" or state.source is None:
                continue
            assert state.source is not None
            assert state.source_audio_kwargs is not None
            simfile_id = state.loaded.view.simfile_id
            canonical_path = (
                input_root
                / str(simfile_id)
                / ("full-mix.wav" if view == FULL_MIX_INPUT_VIEW_ID else "drums.wav")
            )
            prediction_target = prediction_path(
                prediction_root,
                simfile_id=simfile_id,
                source_audio_sha256=state.source.source_audio_sha256,
                backend_descriptor_sha256=backend_descriptor.sha256,
                inference_config_sha256=config_sha,
            )

            # Re-pin immediately before librosa reads the source body.
            try:
                previous_source = state.source
                pinned_source = resolve_source_audio(
                    state.loaded.source_row,
                    request.cache_dir,
                    cache_index,
                    **state.source_audio_kwargs,
                    load_body=True,
                )
                if (
                    previous_source is None
                    or pinned_source.source_audio_id != previous_source.source_audio_id
                    or pinned_source.source_audio_sha256 != previous_source.source_audio_sha256
                ):
                    raise ValueError("source audio identity changed after first pass")
                state.source = pinned_source
                item["source_audio_id"] = state.source.source_audio_id
                item["source_audio_sha256"] = state.source.source_audio_sha256
                item["source_duration_sec"] = state.source.duration_sec
            except (OSError, RuntimeError, TypeError, ValueError) as error:
                _set_failed(item, _source_failure_code(error), error)
                _remove_temporary_input(canonical_path, input_root)
                try:
                    _write_snapshot_checkpoint(run_path, header, (s.snapshot for s in states))
                except (
                    OSError,
                    RuntimeError,
                    TypeError,
                    ValueError,
                    StrictJsonError,
                ) as checkpoint_error:
                    fatal_run_error = True
                    if fatal_reason is None:
                        fatal_reason = (
                            f"checkpoint_write_failed: {_bounded_error(checkpoint_error)}"
                        )
                    stop_after_poison = True
                    break
                continue

            try:
                if prepared is None:
                    audio = materialize_full_mix_audio(
                        state.source,
                        canonical_path,
                        input_root=input_root,
                        input_view_id=view,
                        max_input_audio_frames=None,
                    )
                else:
                    audio = materialize_prepared_audio(
                        prepared,
                        prepared_rows[simfile_id],
                        state.source,
                        canonical_path,
                        cache_dir=request.cache_dir,
                        max_input_audio_frames=None,
                    )
                if not isinstance(audio, CanonicalAudio):
                    raise ValueError("canonical materializer returned invalid audio")
                if (
                    audio.source_audio_id != state.source.source_audio_id
                    or audio.source_audio_sha256 != state.source.source_audio_sha256
                    or audio.input_view_id != view
                    or audio.path.resolve() != canonical_path.resolve()
                ):
                    raise ValueError("canonical materializer returned mismatched audio identity")
            except PreparedInputStagingError as error:
                _remove_temporary_input(canonical_path, input_root)
                staging_error = error
                break
            except (OSError, RuntimeError, TypeError, ValueError) as error:
                _set_failed(item, "canonical_input_failed", error)
                _remove_temporary_input(canonical_path, input_root)
                try:
                    _write_snapshot_checkpoint(run_path, header, (s.snapshot for s in states))
                except (
                    OSError,
                    RuntimeError,
                    TypeError,
                    ValueError,
                    StrictJsonError,
                ) as checkpoint_error:
                    fatal_run_error = True
                    if fatal_reason is None:
                        fatal_reason = (
                            f"checkpoint_write_failed: {_bounded_error(checkpoint_error)}"
                        )
                    stop_after_poison = True
                    break
                continue

            state.source = replace(state.source, content=None)
            item["input_audio_sha256"] = audio.input_audio_sha256
            try:
                exists, content = _read_existing_prediction(prediction_target)
                if exists and not request.resume:
                    _set_failed(
                        item,
                        "prediction_output_conflict",
                        "prediction artifact already exists",
                    )
                    continue
                if exists and request.resume:
                    prior_row = resume_rows.get(simfile_id) or {}
                    if prepared is not None and "environment_sha256" not in header:
                        _set_resume_rejection_failed(
                            item,
                            prior_row,
                            "prediction_artifact_invalid",
                            "prepared cache reuse requires a measured producer environment",
                        )
                        continue
                    if not _prior_source_matches(prior_row, state.source):
                        _set_resume_rejection_failed(
                            item,
                            prior_row,
                            "prediction_artifact_invalid",
                            "source evidence does not match persisted run evidence",
                        )
                        continue
                    if (
                        prior_row.get("input_audio_sha256", audio.input_audio_sha256)
                        != audio.input_audio_sha256
                    ):
                        _set_resume_rejection_failed(
                            item,
                            prior_row,
                            "prediction_artifact_invalid",
                            "canonical input does not match persisted run evidence",
                        )
                        continue
                    publication_failed = prior_row.get("runner_failure_code") == (
                        "prediction_publish_failed"
                    )
                    if content is None:
                        # Preserve prior publication evidence, but fail closed when the bytes
                        # cannot be verified.
                        _set_resume_rejection_failed(
                            item,
                            prior_row,
                            "prediction_publish_failed"
                            if publication_failed
                            else "prediction_artifact_invalid",
                            "prediction artifact is unreadable",
                        )
                        continue
                    try:
                        artifact = read_prediction_artifact(content)
                    except (PredictionArtifactError, StrictJsonError, TypeError, ValueError):
                        _set_resume_rejection_failed(
                            item,
                            prior_row,
                            "prediction_artifact_invalid",
                            "prediction artifact is invalid",
                        )
                        continue
                    # Only a recorded digest binds the row to particular artifact bytes.
                    requires_persisted_artifact_evidence = "prediction_artifact_sha256" in prior_row
                    if (
                        requires_persisted_artifact_evidence
                        and not prediction_artifact_matches_run_row(
                            artifact,
                            prior_row,
                            expected_input_view_id=view,
                        )
                    ):
                        _set_resume_rejection_failed(
                            item,
                            prior_row,
                            "prediction_artifact_invalid",
                            "prediction artifact does not match persisted run evidence",
                        )
                        continue
                    if not prediction_artifact_matches_audio(
                        artifact,
                        source_audio_id=state.source.source_audio_id,
                        source_audio_sha256=state.source.source_audio_sha256,
                        audio=audio,
                        descriptor=backend_descriptor,
                        prediction_map_version=MUSCRIPTOR_PREDICTION_MAP_ID,
                    ):
                        _set_resume_rejection_failed(
                            item,
                            prior_row,
                            "prediction_artifact_invalid",
                            "prediction artifact identity mismatch",
                        )
                        continue
                    exact_prior_artifact = (
                        prior_row.get("prediction_artifact_sha256") == artifact.artifact_sha256
                    )
                    for timing_field in ("wall_time_sec", "rtf"):
                        timing_value = prior_row.get(timing_field) if exact_prior_artifact else None
                        item[timing_field] = (
                            timing_value
                            if (
                                isinstance(timing_value, (int, float, Decimal))
                                and not isinstance(timing_value, bool)
                                and math.isfinite(float(timing_value))
                                and timing_value >= 0
                            )
                            else None
                        )
                    item["execution_disposition"] = "resumed"
                    item["prediction_path"] = _prediction_relative_path(
                        prediction_target, request.output_dir
                    )
                    item["prediction_artifact_sha256"] = artifact.artifact_sha256
                    continue

                if backend is None:
                    try:
                        backend = backend_factory(
                            checkpoint_dir=checkpoint_dir,
                            model_lock_path=lock_path,
                            device=lock.device,
                            dtype=lock.dtype,
                            descriptor=descriptor,
                        )
                        backend_descriptor = backend.descriptor()
                        if not isinstance(backend_descriptor, BackendDescriptor):
                            raise MuscriptorBackendError(
                                "backend descriptor is invalid", code="descriptor_invalid"
                            )
                        if backend_descriptor.sha256 != descriptor.sha256 or dict(
                            backend_descriptor.payload
                        ) != dict(descriptor.payload):
                            raise MuscriptorBackendError(
                                "backend descriptor identity changed", code="descriptor_invalid"
                            )
                    except MuscriptorBackendError:
                        raise
                    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
                        raise MuscriptorBackendError(
                            f"backend construction failed: {_bounded_error(error)}",
                            code="worker_start_failed",
                        ) from error

                started = perf_counter()
                try:
                    native = backend.transcribe(audio)
                finally:
                    elapsed = max(0.0, perf_counter() - started)
                if not isinstance(native, NativePrediction):
                    raise MuscriptorBackendError(
                        "native prediction is invalid", code="worker_response_invalid"
                    )
                if native.audio != audio or native.descriptor != backend_descriptor:
                    raise MuscriptorBackendError(
                        "native prediction identity changed", code="worker_response_invalid"
                    )
                item["wall_time_sec"] = elapsed
                duration = _finite_positive(state.source.duration_sec)
                item["rtf"] = elapsed / duration if duration else None
                try:
                    mapped, _ = map_muscriptor_prediction(native)
                except Exception as error:  # pylint: disable=broad-exception-caught
                    raise MuscriptorBackendError(
                        "MuScriptor prediction mapping failed", code="worker_response_invalid"
                    ) from error
                try:
                    published: PublishedArtifact = publish_prediction_artifact(
                        prediction_target, mapped
                    )
                except (OSError, PredictionArtifactError) as error:
                    linked_sha256 = _linked_prediction_artifact_sha256(prediction_target, mapped)
                    if linked_sha256 is not None:
                        item["prediction_artifact_sha256"] = linked_sha256
                    _set_failed(item, "prediction_publish_failed", error)
                    environment_error = _publish_environment_error(error)
                    if environment_error is not None:
                        fatal_run_error = True
                        fatal_reason = (
                            f"prediction_publish_failed: {_bounded_error(environment_error)}"
                        )
                        stop_after_poison = True
                else:
                    item["execution_disposition"] = "inferred"
                    item["prediction_path"] = _prediction_relative_path(
                        prediction_target, request.output_dir
                    )
                    item["prediction_artifact_sha256"] = published.sha256
                    current_device_peak_memory = _device_peak_memory_bytes(backend)
                    if current_device_peak_memory is not None:
                        device_peak_memory = current_device_peak_memory
            except MuscriptorBackendError as error:
                runner_code, disposition = classify_muscriptor_backend_error(error.code)
                if disposition == "fatal_preflight":
                    fatal_backend_error = True
                    fatal_reason = f"{error.code}: {_bounded_error(error)}"
                    stop_after_poison = True
                    _set_failed(item, "backend_unavailable", error)
                else:
                    _set_failed(item, runner_code or "worker_protocol_failed", error)
                    stop_after_poison = disposition == "poison"
            except (OSError, RuntimeError, TypeError, ValueError) as error:
                _set_failed(item, "prediction_artifact_invalid", error)
            except Exception as error:  # pylint: disable=broad-exception-caught
                fatal_run_error = True
                if fatal_reason is None:
                    fatal_reason = f"unexpected_error: {_bounded_error(error)}"
                stop_after_poison = True
            finally:
                _remove_temporary_input(canonical_path, input_root)
                try:
                    _write_snapshot_checkpoint(run_path, header, (s.snapshot for s in states))
                except (
                    OSError,
                    RuntimeError,
                    TypeError,
                    ValueError,
                    StrictJsonError,
                ) as checkpoint_error:
                    fatal_run_error = True
                    if fatal_reason is None:
                        fatal_reason = (
                            f"checkpoint_write_failed: {_bounded_error(checkpoint_error)}"
                        )
                    stop_after_poison = True

            if stop_after_poison:
                break
    except BaseException as error:  # pylint: disable=broad-exception-caught
        interrupted_error = error
        fatal_run_error = True
    finally:
        if backend is not None:
            try:
                current_device_peak_memory = _device_peak_memory_bytes(backend)
                if current_device_peak_memory is not None:
                    device_peak_memory = current_device_peak_memory
                backend.close()
            except (MuscriptorBackendError, OSError, RuntimeError, TypeError, ValueError) as error:
                close_error = _bounded_close_error(error)
            except BaseException as error:  # pylint: disable=broad-exception-caught
                close_error = _bounded_close_error(error)
                if interrupted_error is None:
                    interrupted_error = error

    if staging_error is not None:
        if interrupted_error is not None:
            raise interrupted_error
        return _fatal_outcome(
            fatal_reason=f"prepared_input_staging_failed: {_bounded_error(staging_error)}",
            run_id=run_id,
            run_path=run_path,
        )

    if stop_after_poison:
        for state in eligible_states:
            if state.snapshot.get("execution_disposition") is None:
                _set_failed(
                    state.snapshot,
                    "worker_protocol_failed",
                    "inference was not attempted after a poison failure",
                )

    counts = _snapshot_counts(state.snapshot for state in states)
    has_pending = any("execution_disposition" not in state.snapshot for state in states)
    has_item_problem = counts["failed_count"] > 0
    has_close_problem = close_error is not None
    if fatal_backend_error or fatal_run_error:
        overall_status: MuscriptorRunStatus = "failed"
    elif not has_pending and not has_item_problem and not has_close_problem:
        overall_status = "complete"
    else:
        overall_status = "partial"
    completed_at: str | None = None
    if overall_status == "complete":
        try:
            completed_at = _timestamp(clock())
        except (OSError, TypeError, ValueError, RuntimeError):
            overall_status = "failed"

    runtime = _project_runtime(
        (state.snapshot for state in states),
        eligible_audio_durations=tuple(
            state.source.duration_sec if state.source is not None else None
            for state in states
            if state.loaded.view.eligibility_status == "eligible"
            and state.snapshot.get("execution_disposition") != "skipped"
        ),
    )
    peak_process_rss = _process_peak_rss_bytes()
    try:
        _write_snapshot_checkpoint(
            run_path,
            header,
            (state.snapshot for state in states),
            overall_status=overall_status,
            completed_at=completed_at,
            close_error=close_error,
            runtime=runtime,
            peak_process_rss_bytes=peak_process_rss,
            device_peak_memory_bytes=device_peak_memory,
            fatal_reason=fatal_reason,
        )
    except (OSError, RuntimeError, TypeError, ValueError, StrictJsonError) as checkpoint_error:
        if fatal_reason is None:
            fatal_reason = f"checkpoint_write_failed: {_bounded_error(checkpoint_error)}"
        if interrupted_error is not None:
            raise interrupted_error from checkpoint_error
        return _fatal_outcome(
            fatal_reason=fatal_reason,
            run_id=run_id,
            run_path=run_path,
        )

    if fatal_backend_error:
        if interrupted_error is not None:
            raise interrupted_error
        return _fatal_outcome(
            fatal_reason=fatal_reason,
            run_id=run_id,
            run_path=run_path,
        )

    try:
        final_snapshot = parse_muscriptor_corpus_run(
            read_regular_file_no_follow(run_path), expected_run_id=run_id
        )
    except (OSError, StrictJsonError, ValueError) as reload_error:
        if fatal_reason is None:
            fatal_reason = f"checkpoint_reload_failed: {_bounded_error(reload_error)}"
        if interrupted_error is not None:
            raise interrupted_error from reload_error
        return _fatal_outcome(
            fatal_reason=fatal_reason,
            run_id=run_id,
            run_path=run_path,
        )
    try:
        outcome = _finalize_scoring_and_outcome(
            final_snapshot,
            scoring_clock=perf_counter if prepared is not None else None,
            run_id=run_id,
            run_path=run_path,
            reports_path=reports_path,
            aggregate_rtf=(
                runtime["aggregate_rtf"]
                if isinstance(runtime["aggregate_rtf"], (float, int))
                else None
            ),
            projected_full_wall_time_sec=(
                runtime["projected_full_wall_time_sec"]
                if isinstance(runtime["projected_full_wall_time_sec"], (float, int))
                else None
            ),
            peak_process_rss_bytes=peak_process_rss,
            device_peak_memory_bytes=device_peak_memory,
            mappings=mappings,
            output_dir=request.output_dir,
            fatal_reason=fatal_reason,
        )
    except Exception as error:  # pylint: disable=broad-exception-caught
        if fatal_reason is None:
            fatal_reason = f"scoring_failed: {_bounded_error(error)}"
        if interrupted_error is not None:
            raise interrupted_error from error
        return _fatal_outcome(
            fatal_reason=fatal_reason,
            run_id=run_id,
            run_path=run_path,
        )
    if interrupted_error is not None:
        raise interrupted_error
    return outcome


# pylint: enable=too-many-arguments,too-many-return-statements,too-many-locals
# pylint: enable=too-many-branches,too-many-statements


__all__ = [
    "MUSCRIPTOR_ADAPTER_REVISION",
    "MUSCRIPTOR_BACKEND_ERROR_POLICY",
    "MUSCRIPTOR_CANONICALIZATION_REVISION",
    "MUSCRIPTOR_CORPUS_RUN_SCHEMA",
    "MUSCRIPTOR_FULL_MIX_INPUT_VIEW_ID",
    "MUSCRIPTOR_INFERENCE_CONFIG_SCHEMA",
    "MUSCRIPTOR_PREDICTION_MAP_ID",
    "RUNNER_FAILURE_TO_COHORT_REASON",
    "MuscriptorCorpusRunOutcome",
    "MuscriptorCorpusRunRequest",
    "build_inference_config",
    "build_muscriptor_cohort_from_snapshot",
    "build_run_id",
    "classify_muscriptor_backend_error",
    "compute_model_lock_sha256",
    "inference_config_sha256",
    "parse_muscriptor_corpus_run",
    "render_muscriptor_corpus_run",
    "run_muscriptor_corpus",
    "seed_prepared_prediction",
    "write_muscriptor_corpus_run",
]
