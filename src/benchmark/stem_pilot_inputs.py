"""Prepare the three shared, portable inputs for the frozen Colab candidate pilot."""

from __future__ import annotations

import fcntl
import json
import os
import re
import tempfile
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath

from src.benchmark.artifact_io import publish_immutable_file, read_regular_file_no_follow
from src.benchmark.backend_identity import (
    canonical_json_bytes,
    require_sha256,
    sha256_hex,
    strict_json_loads,
)
from src.benchmark.backends import CanonicalAudio
from src.benchmark.corpus_cache import (
    CacheBodyReadError,
    CacheIndexStore,
    ResolvedSourceAudio,
    resolve_source_audio,
    validate_relative_cache_path,
)
from src.benchmark.durability import atomic_replace_bytes, ensure_durable_directory
from src.benchmark.input_view import (
    BENCHMARK_INPUT_VIEW_IDS,
    FULL_MIX_INPUT_VIEW_ID,
    HTDEMUCS_INPUT_VIEW_ID,
    SPLEETER_INPUT_VIEW_ID,
    InputViewManifest,
    load_derived_audio_bytes,
    materialize_derived_audio,
    materialize_full_mix_audio,
    parse_input_view_manifest,
    read_input_view_artifact,
)
from src.benchmark.reference_set_manifest import (
    load_reference_set_manifest,
    preflight_reference_mappings,
)
from src.benchmark.reference_timing_manifest import load_reference_timing_manifest
from src.benchmark.separators import (
    HTDEMUCS_SEPARATOR_ID,
    SPLEETER_SEPARATOR_ID,
    AttestedSeparatorRuntime,
    SeparatorExecutionError,
    attest_separator_runtime,
    revalidate_separator_model_root,
    run_htdemucs_drums,
    run_spleeter_drums,
)

SCOPE_SHA256 = "e215d8070d38b325b66a6dbaccbfbbe291c965eb683e6922b4692574ef06f666"
REFERENCE_MANIFEST_SHA256 = "4f5d5e859650cb78a9f78697e8f19ab1ac3e7ea3c86dbea0e1f00c876357c7a3"
TIMING_MANIFEST_SHA256 = "372979d42fff94438fe8d844fca2770d430a3c0898a306a4bc46bd8b2887e38f"
# The original scope is required at preparation. Its ranked IDs also let consumers
# validate a transferred envelope without copying a second population manifest.
RANKED_SIMFILE_IDS = (
    135,
    276,
    85,
    138,
    44,
    263,
    300,
    239,
    157,
    206,
    175,
    191,
    327,
    379,
    72,
    305,
    38,
    181,
    112,
    323,
    133,
    237,
    63,
    376,
    391,
    107,
    190,
    176,
    187,
    216,
)
PREPARED_INPUT_SCHEMA = "crux.prepared-input-view/v1"


@dataclass(frozen=True)
class PreparedInputRow:
    rank: int
    simfile_id: int
    input_manifest: InputViewManifest | None
    failure_code: str | None


@dataclass(frozen=True)
class PreparedInputManifest:
    path: Path
    sha256: str
    scope_sha256: str
    reference_manifest_sha256: str
    timing_manifest_sha256: str
    input_view_id: str
    separator_lock_sha256: str | None
    rows: tuple[PreparedInputRow, ...]


class PreparedInputStagingError(OSError):
    """The runner could not write its private copy of a verified prepared WAV."""


def _members(count):
    return [
        {"rank": rank, "simfile_id": simfile_id}
        for rank, simfile_id in enumerate(RANKED_SIMFILE_IDS[:count], 1)
    ]


def _header(view, lock_sha, members):
    header = {
        "schema": PREPARED_INPUT_SCHEMA,
        "scope_sha256": SCOPE_SHA256,
        "reference_manifest_sha256": REFERENCE_MANIFEST_SHA256,
        "timing_manifest_sha256": TIMING_MANIFEST_SHA256,
        "input_view_id": view,
        "members": members,
    }
    if view != FULL_MIX_INPUT_VIEW_ID:
        if not isinstance(lock_sha, str):
            raise ValueError("derived view must identify its separator lock")
        header["separator_lock_sha256"] = require_sha256(lock_sha, "separator_lock_sha256")
    return header


def _parse_row(raw, member, view):
    # Canonical JSON equality distinguishes boolean true from integer one.
    identity = (
        {"rank": raw.get("rank"), "simfile_id": raw.get("simfile_id")}
        if isinstance(raw, dict)
        else {}
    )
    if canonical_json_bytes(identity) != canonical_json_bytes(member):
        raise ValueError("prepared row rank or simfile_id differs from selected membership")
    if set(raw) == {*member, "failure_code"}:
        code = raw["failure_code"]
        if not isinstance(code, str) or not re.fullmatch(r"[a-z0-9_]+", code):
            raise ValueError("invalid preparation failure_code")
        return PreparedInputRow(**member, input_manifest=None, failure_code=code)
    if set(raw) != {*member, "input_manifest"}:
        raise ValueError("prepared row must have one ready input or a preparation failure")
    manifest = parse_input_view_manifest(canonical_json_bytes(raw["input_manifest"]))
    if manifest.input_view_id != view:
        raise ValueError("prepared row view differs from envelope")
    validate_relative_cache_path(manifest.source_path, manifest.source_audio_sha256)
    path = manifest.input_audio_path
    if (
        any(part in {"", ".", ".."} for part in path.split("/"))
        or "\\" in path
        or "\x00" in path
        or PureWindowsPath(path).drive
    ):
        raise ValueError("input_audio_path must be a portable relative path")
    return PreparedInputRow(**member, input_manifest=manifest, failure_code=None)


def load_prepared_input_manifest(path: Path) -> PreparedInputManifest:
    content = read_regular_file_no_follow(path)
    raw = strict_json_loads(content)
    if not isinstance(raw, dict) or not isinstance(raw.get("members"), list):
        raise ValueError("invalid prepared envelope membership")
    members = raw["members"]
    view = raw.get("input_view_id")
    if not isinstance(view, str) or view not in BENCHMARK_INPUT_VIEW_IDS:
        raise ValueError("unknown prepared input view")
    if not 1 <= len(members) <= len(RANKED_SIMFILE_IDS):
        raise ValueError("invalid prepared input population size")
    lock_sha = raw.get("separator_lock_sha256")
    header = _header(view, lock_sha, _members(len(members)))
    rows = raw.pop("rows", None)
    if canonical_json_bytes(raw) != canonical_json_bytes(header):
        raise ValueError("prepared manifest lineage or ranked membership mismatch")
    if not isinstance(rows, list) or len(rows) != len(members):
        raise ValueError("prepared rows must enumerate the selected membership")
    return PreparedInputManifest(
        path,
        sha256_hex(content),
        SCOPE_SHA256,
        REFERENCE_MANIFEST_SHA256,
        TIMING_MANIFEST_SHA256,
        view,
        lock_sha,
        tuple(_parse_row(row, member, view) for row, member in zip(rows, members, strict=True)),
    )


def _source_key(source, cache_dir):
    key = source.path.resolve(strict=True).relative_to(cache_dir.resolve(strict=True)).as_posix()
    validate_relative_cache_path(key, source.source_audio_sha256)
    return key


def _verified_audio(root, manifest, source, cache_dir, output_path, max_input_audio_frames):
    if (
        manifest.source_audio_id != source.source_audio_id
        or manifest.source_audio_sha256 != source.source_audio_sha256
        or manifest.source_path != _source_key(source, cache_dir)
    ):
        raise ValueError("prepared source identity differs from verified cache resolution")
    content = read_input_view_artifact(root, manifest.input_audio_path)
    source_body = (
        source.content if source.content is not None else read_regular_file_no_follow(source.path)
    )
    audio = load_derived_audio_bytes(
        output_path,
        manifest,
        source_content=source_body,
        input_content=content,
        max_input_audio_frames=max_input_audio_frames,
    )
    return audio, content


def materialize_prepared_audio(
    prepared: PreparedInputManifest,
    row: PreparedInputRow,
    source_audio: ResolvedSourceAudio,
    output_path: Path,
    *,
    cache_dir: Path,
    max_input_audio_frames: int | None,
) -> CanonicalAudio:
    manifest = row.input_manifest
    if (
        row not in prepared.rows
        or manifest is None
        or manifest.input_view_id != prepared.input_view_id
    ):
        raise ValueError("expected a ready row belonging to this prepared input view")
    root = prepared.path.parent
    destination = output_path.resolve()
    # Non-strict realpath keeps broken links in the overwrite check without
    # raising on another member's link loop. The anchored reader rejects links.
    shared_inputs = (
        Path(os.path.realpath(root / ready.input_manifest.input_audio_path))
        for ready in prepared.rows
        if ready.input_manifest is not None
    )
    if (
        destination in shared_inputs
        or destination in (prepared.path.resolve(), (root / "preparation-metrics.json").resolve())
        or destination.is_relative_to(cache_dir.resolve() / "sha256")
    ):
        raise ValueError("temporary audio would overwrite shared evidence")
    audio, content = _verified_audio(
        root, manifest, source_audio, cache_dir, output_path, max_input_audio_frames
    )
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_replace_bytes(output_path, content)
    except OSError as error:
        raise PreparedInputStagingError("could not stage the prepared input WAV") from error
    return audio


def load_ranked_pilot_scope(path: Path) -> tuple[int, ...]:
    """Verify the original scope bytes and return the fixed candidate rank order."""
    content = read_regular_file_no_follow(path)
    if sha256_hex(content) != SCOPE_SHA256:
        raise ValueError("scope digest mismatch")
    raw = strict_json_loads(content)
    if not isinstance(raw, dict) or (
        raw.get("ranked_simfile_ids") != list(RANKED_SIMFILE_IDS)
        or raw.get("reference_manifest_sha256") != REFERENCE_MANIFEST_SHA256
        or raw.get("reference_timing_manifest_sha256") != TIMING_MANIFEST_SHA256
    ):
        raise ValueError("scope membership or reference/timing lineage mismatch")
    return tuple(raw["ranked_simfile_ids"])


def _selected_members(scope: Path, limit: int | None):
    load_ranked_pilot_scope(scope)
    if limit is None:
        limit = len(RANKED_SIMFILE_IDS)
    if type(limit) is not int or not 1 <= limit <= len(RANKED_SIMFILE_IDS):
        raise ValueError("limit must select between one and thirty ranked candidates")
    return _members(limit)


def _write_progress(path, progress):
    content = json.dumps(progress, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    atomic_replace_bytes(path, content + b"\n")


def _row_payload(record):
    key = "input_manifest" if record["disposition"] == "ready" else "failure_code"
    return {name: record[name] for name in ("rank", "simfile_id", key)}


def _new_record(member):
    return {
        **member,
        "disposition": "pending",
        "cold_separation_seconds": None,
        "cache_hit": None,
        "stem_bytes": None,
        "stem_sha256": None,
        "qc": None,
        "canonical_bytes": None,
    }


def _separate(source, runtime, cache_dir):
    run = (
        run_spleeter_drums
        if runtime.lock.separator_id == SPLEETER_SEPARATOR_ID
        else run_htdemucs_drums
    )
    start = time.monotonic()
    stem = run(
        source.path,
        source_audio_sha256=source.source_audio_sha256,
        source_duration_sec=source.duration_sec,
        runtime=runtime,
        cache_root=cache_dir,
    )
    return stem, time.monotonic() - start


def _prepare_row(record, source_row, cache_dir, index, root, view, runtime, checkpoint):
    member = {"rank": record["rank"], "simfile_id": record["simfile_id"]}
    if record["disposition"] == "failed":
        _parse_row(_row_payload(record), member, view)
        return
    try:
        source = resolve_source_audio(
            source_row,
            cache_dir,
            index,
            source_audio_content_hash=source_row["source_audio_content_hash"],
        )
        source_key = _source_key(source, cache_dir)
    except (CacheBodyReadError, OSError):
        raise
    except (RuntimeError, ValueError) as error:
        if record["disposition"] == "ready":
            raise ValueError("completed prepared input lost its verified source") from error
        record.update(disposition="failed", failure_code="source_audio_unavailable")
        return
    if record["disposition"] == "ready":
        row = _parse_row(_row_payload(record), member, view)
        retained = root / row.input_manifest.input_audio_path
        if not os.path.lexists(retained):
            # A checkpoint sync can reach another VM before the retained WAV.
            # Rebuild against the frozen row without modifying its measured cost.
            recovered = dict(record, disposition="separated" if runtime else "pending")
            _render_input(recovered, source, source_key, root, cache_dir, view, runtime, checkpoint)
            if (
                recovered["disposition"] != "ready"
                or recovered["input_manifest"] != record["input_manifest"]
            ):
                raise ValueError("recovered canonical input differs from frozen manifest")
        _verified_audio(root, row.input_manifest, source, cache_dir, retained, None)
        return

    _render_input(record, source, source_key, root, cache_dir, view, runtime, checkpoint)


def _render_input(record, source, source_key, root, cache_dir, view, runtime, checkpoint):
    stem_content = None
    if runtime is not None:
        try:
            stem, elapsed = _separate(source, runtime, cache_dir)
        except SeparatorExecutionError as error:
            if error.code in {
                "separator_model_root_invalid",
                "separator_runtime_unattested",
                "separator_staging_failed",
                "separator_start_failed",
                "source_audio_digest_mismatch",
                "source_audio_read_failed",
                "stem_cache_unavailable",
                "stem_publish_conflict",
                "stem_publish_failed",
            }:
                raise
            record.update(disposition="failed", failure_code=error.detail_code)
            return
        stem_content = read_regular_file_no_follow(stem.path)
        if sha256_hex(stem_content) != stem.sha256:
            raise ValueError("retained native stem differs from verified separation")
        if record["disposition"] == "separated" and record["stem_sha256"] != stem.sha256:
            raise ValueError("resumed native stem differs from recorded separation")
        if record["disposition"] == "pending":
            record.update(
                disposition="separated",
                cold_separation_seconds=None if stem.cache_hit else elapsed,
                cache_hit=stem.cache_hit,
                stem_bytes=len(stem_content),
                stem_sha256=stem.sha256,
                qc=asdict(stem.qc),
            )
            checkpoint()

    with tempfile.TemporaryDirectory(dir=root) as staging:
        path = Path(staging) / "canonical.wav"
        kwargs = {
            "input_root": Path(staging),
            "input_view_id": view,
            "max_input_audio_frames": None,
        }
        try:
            audio = (
                materialize_full_mix_audio(source, path, **kwargs)
                if stem_content is None
                else materialize_derived_audio(source, stem_content, path, **kwargs)
            )
        except (ValueError, OSError, RuntimeError) as error:
            # ENOSPC and other storage failures are recoverable stage failures.
            if isinstance(error, OSError) and error.errno is not None:
                raise
            record.update(disposition="failed", failure_code="canonicalization_failed")
            return
        relative = f"audio/{audio.input_audio_sha256}.wav"
        content = read_regular_file_no_follow(path)
        published = publish_immutable_file(root / relative, content)
        if published.sha256 != audio.input_audio_sha256:
            raise ValueError("canonicalized input changed during publication")
    manifest = InputViewManifest(
        "crux.input-view-manifest/v1",
        source.source_audio_id,
        source.source_audio_sha256,
        source_key,
        view,
        audio.input_audio_sha256,
        relative,
    )
    record.update(
        disposition="ready", canonical_bytes=len(content), input_manifest=asdict(manifest)
    )


def _prepare_view(root, header, sources, cache_dir, index, runtime):
    progress_path = root / "preparation-metrics.json"
    manifest_path = root / "prepared-input-manifest.json"
    members = header["members"]
    view = header["input_view_id"]
    ensure_durable_directory(root)
    # A directory lock serializes writers without a second progress artifact.
    fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if progress_path.exists():
            progress = json.loads(read_regular_file_no_follow(progress_path))
            if not isinstance(progress, dict) or progress.get("header") != header:
                raise ValueError("preparation progress lineage or separator lock mismatch")
            records = progress.get("rows")
            if not isinstance(records, list) or len(records) != len(members):
                raise ValueError("preparation progress membership mismatch")
        else:
            if manifest_path.exists():
                raise ValueError("finalized preparation metrics missing")
            progress = {"header": header, "rows": [_new_record(member) for member in members]}
            _write_progress(progress_path, progress)

        def checkpoint():
            _write_progress(progress_path, progress)

        for record, member in zip(progress["rows"], members, strict=True):
            if (
                not isinstance(record, dict)
                or any(record.get(k) != v for k, v in member.items())
                or record.get("disposition") not in {"pending", "separated", "ready", "failed"}
            ):
                raise ValueError("invalid preparation progress row")
            disposition = record["disposition"]
            _prepare_row(
                record,
                sources[member["simfile_id"]],
                cache_dir,
                index,
                root,
                view,
                runtime,
                checkpoint,
            )
            if disposition != record["disposition"]:
                checkpoint()
        rows = [_row_payload(record) for record in progress["rows"]]
        for row, member in zip(rows, members, strict=True):
            _parse_row(row, member, view)
        manifest_content = canonical_json_bytes({**header, "rows": rows}, trailing_newline=True)
        digest = sha256_hex(manifest_content)
        if runtime is not None:
            # Each cold row was already verified before its native stem was cached.
            # This final check also covers resumptions using only retained rows.
            revalidate_separator_model_root(runtime)
        if "prepared_manifest_sha256" in progress:
            if progress["prepared_manifest_sha256"] != digest:
                raise ValueError("finalized preparation metrics differ from prepared inputs")
        else:
            progress["prepared_manifest_sha256"] = digest
            checkpoint()
        publish_immutable_file(manifest_path, manifest_content)
    finally:
        os.close(fd)
    return manifest_path


def prepare_stem_pilot_inputs(
    *,
    scope: Path,
    reference_manifest: Path,
    timing_manifest: Path,
    cache_dir: Path,
    output_root: Path,
    spleeter_lock: Path,
    spleeter_interpreter: Path,
    spleeter_model_root: Path,
    htdemucs_lock: Path,
    htdemucs_interpreter: Path,
    htdemucs_model_root: Path,
    limit: int | None = None,
) -> dict[str, Path]:
    members = _selected_members(scope, limit)
    references = load_reference_set_manifest(reference_manifest)
    timing = load_reference_timing_manifest(timing_manifest)
    if (references.manifest_sha256, timing.manifest_sha256) != (
        REFERENCE_MANIFEST_SHA256,
        TIMING_MANIFEST_SHA256,
    ):
        raise ValueError("pilot reference or timing manifest digest mismatch")
    mappings = preflight_reference_mappings(
        references, timing, timing_output_root=timing_manifest.parent.parent
    )
    sources = {
        row.view.simfile_id: row.source_row
        for row in references.rows
        if row.view.eligibility_status == "eligible"
    }
    if any(
        member["simfile_id"] not in sources or mappings.get(member["simfile_id"]) is None
        for member in members
    ):
        raise ValueError("selected candidate lacks eligible reference/timing evidence")
    index = CacheIndexStore.load(cache_dir)
    with ExitStack() as stack:
        views: list[tuple[str, str, AttestedSeparatorRuntime | None]] = [
            ("full_mix", FULL_MIX_INPUT_VIEW_ID, None)
        ]
        for name, view, separator, lock, interpreter, model_root in (
            (
                "spleeter",
                SPLEETER_INPUT_VIEW_ID,
                SPLEETER_SEPARATOR_ID,
                spleeter_lock,
                spleeter_interpreter,
                spleeter_model_root,
            ),
            (
                "htdemucs",
                HTDEMUCS_INPUT_VIEW_ID,
                HTDEMUCS_SEPARATOR_ID,
                htdemucs_lock,
                htdemucs_interpreter,
                htdemucs_model_root,
            ),
        ):
            runtime = attest_separator_runtime(lock, interpreter, model_root)
            stack.callback(runtime.close)
            if runtime.lock.separator_id != separator:
                raise ValueError(f"{name} separator lock identifies a different separator")
            views.append((name, view, runtime))
        result = {}
        for name, view, runtime in views:
            header = _header(view, runtime.lock.sha256 if runtime else None, members)
            result[name] = _prepare_view(
                output_root / name, header, sources, cache_dir, index, runtime
            )
        return result
