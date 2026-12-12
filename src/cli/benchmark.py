from __future__ import annotations

# Commands keep optional and heavy implementation modules behind their Click boundary.
# pylint: disable=import-outside-toplevel
import contextlib
import io
import json
import os
import re
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import click

from runtime.oaf_tf1.model import load_model_config

if TYPE_CHECKING:
    from src.benchmark.idm_pilot_run import IdmFullMixSmokeOutcome, IdmPilotRunOutcome
    from src.benchmark.mlflow_export import MlflowProjection
    from src.benchmark.oaf_corpus_run import OafCorpusBackend

from src.benchmark.artifact_io import read_regular_file_no_follow
from src.benchmark.backend_identity import canonical_json_bytes, quantize_six
from src.benchmark.backend_registry import default_backend_registry
from src.benchmark.backends.oaf import RESTORED_TENSOR_COUNT
from src.benchmark.input_view import load_direct_audio
from src.benchmark.mapping import map_oaf_prediction
from src.benchmark.oaf_smoke_oracle import (
    assert_smoke_oracle_matches,
    read_smoke_oracle,
)
from src.benchmark.prediction_artifact import (
    publish_prediction_artifact,
    read_prediction_artifact,
)
from src.benchmark.r2_corpus_models import MAX_SIMFILE_ID, SyncOutcome, SyncRequest
from src.benchmark.r2_corpus_sync import ProgressEvent, sync_r2_corpus
from src.cli.options import (
    charts_dir_option,
    output_dir_option,
    predictions_dir_option,
    raw_dir_option,
    resolve_benchmark_output_dir,
    run_name_option,
    song_dir_option,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_COMMIT_RE = re.compile(r"[0-9a-f]{40}\Z")
_DEFAULT_OAF_CACHE_ROOT = Path("artifacts/benchmark/model-cache")


def _current_crux_commit() -> str:
    """Return the canonical commit checked out by this Crux worktree."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=_REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError("current Crux commit is unavailable") from error
    commit = result.stdout.strip()
    if _COMMIT_RE.fullmatch(commit) is None:
        raise ValueError("current Crux commit is not canonical")
    return commit


@click.group()
def benchmark() -> None:
    """Benchmark drum transcription against DTX ground truth."""


@benchmark.command("prepare-backend")
@click.option("--backend", type=str, default="oaf", show_default=True)
@click.option("--download", is_flag=True)
@click.option(
    "--archive",
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
)
@click.option(
    "--cache-root",
    type=click.Path(readable=False),
    help=f"OaF cache root (default {_DEFAULT_OAF_CACHE_ROOT}) or MuScriptor checkpoint directory.",
)
@click.pass_context
def prepare_backend_command(
    ctx: click.Context,
    backend: str,
    download: bool,
    archive: Path | None,
    cache_root: str | None,
) -> None:
    """Acquire or verify an immutable OaF or MuScriptor checkpoint."""
    cache_root_path = Path(cache_root) if cache_root else None
    if backend == "oaf" and cache_root_path is None:
        cache_root_path = _DEFAULT_OAF_CACHE_ROOT
    if backend != "muscriptor" and cache_root_path is not None:
        # Keep the directory check here so MuScriptor can load its lock first.
        option = next(
            parameter for parameter in ctx.command.params if parameter.name == "cache_root"
        )
        cache_root_path = click.Path(path_type=Path, file_okay=False).convert(
            cache_root_path, option, ctx
        )
    if download and archive is not None:
        raise click.UsageError("--download and --archive are mutually exclusive.")
    if backend == "muscriptor" and archive is not None:
        raise click.UsageError("--archive is unavailable for the muscriptor backend.")

    if backend not in {"oaf", "muscriptor"}:
        click.echo("backend_selection_invalid", err=True)
        _emit_prepare_backend_summary(
            backend=backend, checkpoint_path=None, status="integrity_failed"
        )
        ctx.exit(2)

    from runtime.oaf_tf1.model import OafModelConfigError, load_model_config
    from src.benchmark.checkpoint_acquisition import (
        CheckpointAcquisitionError,
        prepare_muscriptor_checkpoint,
        prepare_oaf_checkpoint,
    )
    from src.benchmark.muscriptor_model import (
        MuscriptorModelLockError,
        load_muscriptor_model_lock,
        resolve_muscriptor_checkpoint_dir,
        resolve_muscriptor_model_lock_path,
    )

    lock_path = resolve_muscriptor_model_lock_path() if backend == "muscriptor" else None
    try:
        if lock_path is not None:
            lock = load_muscriptor_model_lock(lock_path)
            checkpoint_path = prepare_muscriptor_checkpoint(
                lock, resolve_muscriptor_checkpoint_dir(cache_root_path), download=download
            )
        else:
            checkpoint_path = prepare_oaf_checkpoint(
                load_model_config(),
                cache_root_path,
                download=download,
                archive_path=archive,
            )
    except (OafModelConfigError, MuscriptorModelLockError):
        if lock_path is not None:
            click.echo(f"Could not load MuScriptor model lock at {str(lock_path)!r}.", err=True)
        _emit_prepare_backend_summary(
            backend=backend,
            checkpoint_path=None,
            status="integrity_failed",
        )
        ctx.exit(2)
    except CheckpointAcquisitionError as error:
        if backend == "muscriptor":
            click.echo(str(error), err=True)
        _emit_prepare_backend_summary(
            backend=backend,
            checkpoint_path=None,
            status="acquisition_failed",
        )
        ctx.exit(1)

    _emit_prepare_backend_summary(
        backend=backend,
        checkpoint_path=checkpoint_path,
        status="ready",
    )


def _emit_prepare_backend_summary(
    *,
    backend: str,
    checkpoint_path: Path | None,
    status: str,
) -> None:
    payload = {
        "backend": backend,
        "checkpoint_path": None if checkpoint_path is None else str(checkpoint_path),
        "status": status,
    }
    standard_output = click.get_binary_stream("stdout")
    standard_output.write(canonical_json_bytes(payload, trailing_newline=True))
    standard_output.flush()


def _validate_verification_backend_id(
    _ctx: click.Context,
    _parameter: click.Parameter,
    value: str,
) -> str:
    supported = {
        "oaf",
    }
    if value not in supported:
        raise click.BadParameter("must select a supported verification backend")
    return value


@benchmark.command("verify-backend")
@click.option(
    "--backend",
    type=str,
    default="oaf",
    show_default=True,
    callback=_validate_verification_backend_id,
)
@click.option(
    "--reports-root",
    type=click.Path(path_type=Path, file_okay=False),
    default=Path("artifacts/benchmark/backends"),
    show_default=True,
)
@click.option("--allow-emulated-diagnostics", is_flag=True)
@click.pass_context
def verify_backend_command(
    ctx: click.Context,
    backend: str,
    reports_root: Path,
    allow_emulated_diagnostics: bool,
) -> None:
    del ctx, backend, reports_root, allow_emulated_diagnostics
    raise click.ClickException("verify-backend was removed; use the Task E smoke command")


# Click owns this fixed external signature, and backend imports must remain lazy.
# pylint: disable=too-many-arguments,too-many-positional-arguments
# pylint: disable=too-many-locals
@benchmark.command("transcribe-one")
@click.option("--backend", type=str, default=None)
@click.option(
    "--audio",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
)
@click.option("--source-audio-id", type=str, default=None)
@click.option("--input-view-id", type=str, default=None)
@click.option(
    "--input-view-manifest",
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
)
@click.option(
    "--output",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
)
@click.option(
    "--midi-output",
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
)
@click.option(
    "--reports-root",
    type=click.Path(path_type=Path, file_okay=False),
    default=Path("artifacts/benchmark/backends"),
    show_default=True,
)
@click.pass_context
def transcribe_one(
    ctx: click.Context,
    backend: str | None,
    audio: Path,
    source_audio_id: str | None,
    input_view_id: str | None,
    input_view_manifest: Path | None,
    output: Path,
    midi_output: Path | None,
    reports_root: Path,
) -> None:
    del (
        ctx,
        backend,
        audio,
        source_audio_id,
        input_view_id,
        input_view_manifest,
        output,
        midi_output,
        reports_root,
    )
    raise click.ClickException("transcribe-one was removed; use the Task E smoke command")


# pylint: enable=too-many-arguments,too-many-positional-arguments
# pylint: enable=too-many-locals


@benchmark.command("smoke-backend")
@click.option(
    "--backend",
    type=str,
    default="oaf",
    show_default=True,
    callback=_validate_verification_backend_id,
)
@click.option(
    "--oracle",
    type=click.Path(exists=True, path_type=Path, dir_okay=False),
    default=None,
    help="Optional exact native-event oracle JSON path.",
)
def smoke_backend(backend: str, oracle: Path | None) -> None:
    """Run one OaF inference against the checked-in canonical smoke fixture."""
    fixture_path = Path("tests/fixtures/oaf_tf1_smoke/canonical.wav").resolve()
    prediction_path = Path("artifacts/benchmark/oaf-smoke/prediction.jsonl")
    config = load_model_config()
    checkpoint_dir = (
        Path("artifacts/benchmark/model-cache").resolve()
        / "sha256"
        / config.checkpoint.archive_sha256
    )
    try:
        audio = load_direct_audio(
            fixture_path,
            source_audio_id="oaf-smoke-canonical-v1",
            input_view_id="oaf-smoke-canonical-v1",
            max_input_audio_frames=config.max_input_audio_frames,
        )
        backend_instance = default_backend_registry().create(
            backend,
            checkpoint_dir=checkpoint_dir,
            input_root=fixture_path.parent,
            image="crux-oaf-tf1:local",
        )
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise click.ClickException(str(error)) from error

    try:
        started = time.perf_counter()
        native_prediction = backend_instance.transcribe(audio)
        inference_elapsed_seconds = time.perf_counter() - started

        mapped_prediction, diagnostics = map_oaf_prediction(native_prediction)
        mapped_event_count = sum(
            event.mapping_status == "mapped" for event in mapped_prediction.events
        )
        unmapped_event_count = sum(diagnostics.unmapped.values())
        if mapped_event_count == 0:
            raise click.ClickException("smoke inference produced no mapped events")
        published = publish_prediction_artifact(prediction_path, mapped_prediction)

        oracle_status = "not_checked"
        if oracle is not None:
            try:
                oracle_content = read_regular_file_no_follow(oracle)
                canonical_prediction = read_prediction_artifact(
                    read_regular_file_no_follow(prediction_path)
                ).prediction
                assert_smoke_oracle_matches(
                    canonical_prediction,
                    read_smoke_oracle(oracle_content),
                )
            except (AssertionError, OSError, TypeError, ValueError) as error:
                raise click.ClickException(str(error)) from error
            oracle_status = "matched"

        duration_seconds = audio.audio_frame_count / audio.sample_rate
        summary = {
            "backend_id": native_prediction.descriptor.payload["backend_id"],
            "checkpoint_archive_sha256": config.checkpoint.archive_sha256,
            "fixture_sha256": audio.input_audio_sha256,
            "inference_elapsed_seconds": quantize_six(inference_elapsed_seconds),
            "mapped_event_count": mapped_event_count,
            "oracle_status": oracle_status,
            "prediction_path": str(prediction_path),
            "prediction_sha256": published.sha256,
            "real_time_factor": quantize_six(inference_elapsed_seconds / duration_seconds),
            "restored_tensor_count": RESTORED_TENSOR_COUNT,
            "status": "ok",
            "unmapped_event_count": unmapped_event_count,
            "upstream_source_commit": native_prediction.descriptor.payload[
                "upstream_source_commit"
            ],
        }
        standard_output = click.get_binary_stream("stdout")
        standard_output.write(canonical_json_bytes(summary, trailing_newline=True))
        standard_output.flush()
    finally:
        backend_instance.close()


def _emit_progress(event: ProgressEvent) -> None:
    click.echo(event.message, err=True)


class _ProgressEmitter:
    def __init__(self) -> None:
        self.emitted_failed_final = False

    def __call__(self, event: ProgressEvent) -> None:
        if (
            event.phase == "failed"
            and event.completed == 1
            and event.total == 1
            and event.message == "failed synchronization outcome."
        ):
            self.emitted_failed_final = True
        _emit_progress(event)


def _emit_sync_summary(outcome: SyncOutcome) -> None:
    click.echo(
        json.dumps(
            {
                "corpus_version": (
                    outcome.manifest.corpus_version if outcome.manifest is not None else None
                ),
                "counts": asdict(outcome.counters),
                "exit_code": outcome.exit_code,
                "manifest_published": outcome.manifest is not None,
                "report_path": (
                    str(outcome.report_path) if outcome.report_path is not None else None
                ),
                "status": outcome.overall_status,
            },
            sort_keys=True,
        )
    )


def _emit_reference_chart_selection_summary(
    *,
    status: str,
    exit_code: int,
    manifest_path: Path | None,
    manifest_sha256: str | None,
    corpus_version: str | None,
    selected_count: int,
    quarantined_count: int,
) -> None:
    """Write the sole machine-readable result after reference-chart selection."""
    payload = {
        "corpus_version": corpus_version,
        "exit_code": exit_code,
        "manifest_path": None if manifest_path is None else str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "quarantined_count": quarantined_count,
        "selected_count": selected_count,
        "status": status,
    }
    standard_output = click.get_binary_stream("stdout")
    standard_output.write(canonical_json_bytes(payload, trailing_newline=True))
    standard_output.flush()


def _emit_reference_timing_summary(
    *,
    status: str,
    exit_code: int,
    manifest_path: Path | None,
    manifest_sha256: str | None,
    corpus_version: str | None,
    ready_count: int,
    quarantined_count: int,
    upstream_quarantined_count: int,
    events_published: int,
) -> None:
    """Write the sole machine-readable result after a reference-timing build.

    Surfaces ``upstream_quarantined_count`` so an operator can distinguish
    timing-stage quarantines from HPA-322 upstream gaps even though both share
    the exit-``1`` partial outcome.
    """
    payload = {
        "corpus_version": corpus_version,
        "events_published": events_published,
        "exit_code": exit_code,
        "manifest_path": None if manifest_path is None else str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "quarantined_count": quarantined_count,
        "ready_count": ready_count,
        "status": status,
        "upstream_quarantined_count": upstream_quarantined_count,
    }
    standard_output = click.get_binary_stream("stdout")
    standard_output.write(canonical_json_bytes(payload, trailing_newline=True))
    standard_output.flush()


def _emit_reference_set_summary(
    *,
    status: str,
    exit_code: int,
    manifest_path: Path | None,
    manifest_sha256: str | None,
    corpus_version: str | None,
    eligible_count: int,
    quarantined_count: int,
) -> None:
    """Write the sole machine-readable result after reference-set publication."""
    payload = {
        "corpus_version": corpus_version,
        "eligible_count": eligible_count,
        "exit_code": exit_code,
        "manifest_path": None if manifest_path is None else str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "quarantined_count": quarantined_count,
        "status": status,
    }
    standard_output = click.get_binary_stream("stdout")
    standard_output.write(canonical_json_bytes(payload, trailing_newline=True))
    standard_output.flush()


@benchmark.command("select-reference-charts")
@click.option(
    "--manifest",
    "manifest_path",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="Required path to an immutable local HPA-321 source manifest (JSONL).",
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=None,
    help="Local HPA-321 cache root (default: <manifest parent>/../cache/).",
)
@click.option(
    "--overrides-file",
    type=click.Path(path_type=Path, dir_okay=False),
    default=Path("config/benchmark-reference-chart-overrides.json"),
    show_default=True,
    help="Reference-chart override document mapping simfile IDs to authoritative charts.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=Path("artifacts/benchmark/reference-charts"),
    show_default=True,
    help="Directory where the published reference-chart manifest and artifacts are written.",
)
@click.pass_context
def select_reference_charts_command(
    ctx: click.Context,
    manifest_path: Path,
    cache_dir: Path | None,
    overrides_file: Path,
    output_dir: Path,
) -> None:
    """Select authoritative charts from an immutable local HPA-321 manifest."""
    from src.benchmark.reference_chart_manifest import SelectionRequest, select_reference_manifest

    resolved_manifest_path = manifest_path.absolute()
    outcome = select_reference_manifest(
        SelectionRequest(
            manifest_path=resolved_manifest_path,
            cache_dir=(
                resolved_manifest_path.parent.parent / "cache" if cache_dir is None else cache_dir
            ),
            overrides_file=overrides_file,
            output_dir=output_dir,
            default_overrides_missing_ok=(
                ctx.get_parameter_source("overrides_file") is click.core.ParameterSource.DEFAULT
            ),
        )
    )
    published = outcome.manifest
    _emit_reference_chart_selection_summary(
        status=outcome.status,
        exit_code=outcome.exit_code,
        manifest_path=None if published is None else published.path,
        manifest_sha256=None if published is None else published.manifest_sha256,
        corpus_version=None if published is None else published.corpus_version,
        selected_count=outcome.selected_count,
        quarantined_count=outcome.quarantined_count,
    )
    if outcome.exit_code:
        ctx.exit(outcome.exit_code)


@benchmark.command("build-reference-timing")
@click.option(
    "--manifest",
    "manifest_path",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="Required path to an immutable local HPA-322 reference-chart manifest (JSONL).",
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path, file_okay=False),
    required=True,
    help="Required local cache root holding the verified chart and audio bodies.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=Path("artifacts/benchmark/reference-timing"),
    show_default=True,
    help="Directory where the published reference-timing manifest and events are written.",
)
@click.pass_context
def build_reference_timing_command(
    ctx: click.Context,
    manifest_path: Path,
    cache_dir: Path,
    output_dir: Path,
) -> None:
    """Build and publish the reference-timing manifest and bounded events."""
    from src.benchmark.reference_timing_manifest import (
        ReferenceTimingRequest,
        run_reference_timing,
    )

    outcome = run_reference_timing(
        ReferenceTimingRequest(
            manifest_path=manifest_path.absolute(),
            cache_dir=cache_dir,
            output_dir=output_dir,
        )
    )
    published = outcome.manifest
    _emit_reference_timing_summary(
        status=outcome.status,
        exit_code=outcome.exit_code,
        manifest_path=None if published is None else published.path,
        manifest_sha256=None if published is None else published.manifest_sha256,
        corpus_version=None if published is None else published.corpus_version,
        ready_count=outcome.ready_count,
        quarantined_count=outcome.quarantined_count,
        upstream_quarantined_count=outcome.upstream_quarantined_count,
        events_published=outcome.events_published,
    )
    if outcome.exit_code:
        ctx.exit(outcome.exit_code)


@benchmark.command("build-reference-set")
@click.option(
    "--manifest",
    "manifest_path",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="Required path to an immutable HPA-323 reference-timing manifest (JSONL).",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=Path("artifacts/benchmark/reference-set"),
    show_default=True,
    help="Publication directory.",
)
@click.pass_context
def build_reference_set_command(
    ctx: click.Context,
    manifest_path: Path,
    output_dir: Path,
) -> None:
    """Build and publish model-independent reference eligibility."""
    from src.benchmark.reference_set_manifest import ReferenceSetRequest, run_reference_set

    outcome = run_reference_set(
        ReferenceSetRequest(
            manifest_path=manifest_path,
            output_dir=output_dir,
        )
    )
    published = outcome.manifest
    _emit_reference_set_summary(
        status=outcome.status,
        exit_code=outcome.exit_code,
        manifest_path=None if published is None else published.path,
        manifest_sha256=None if published is None else published.manifest_sha256,
        corpus_version=None if published is None else published.corpus_version,
        eligible_count=outcome.eligible_count,
        quarantined_count=outcome.quarantined_count,
    )
    if outcome.exit_code:
        ctx.exit(outcome.exit_code)


@benchmark.command("audit-chart-fidelity")
@click.option("--scope", type=click.Path(path_type=Path, dir_okay=False), required=True)
@click.option(
    "--reference-manifest", type=click.Path(path_type=Path, dir_okay=False), required=True
)
@click.option("--timing-manifest", type=click.Path(path_type=Path, dir_okay=False), required=True)
@click.option("--cache-dir", type=click.Path(path_type=Path, file_okay=False), required=True)
@click.option("--output-root", type=click.Path(path_type=Path, file_okay=False), required=True)
@click.option("--stem-manifest", type=Path)
@click.option("--prediction-snapshot", type=Path)
@click.option("--prediction-root", type=Path)
def audit_chart_fidelity_command(**options):
    """Screen the frozen 30 songs and write a private inspection bundle."""
    from src.benchmark.fidelity_audit import run_audit

    try:
        summary = run_audit(**options)
    except (ValueError, OSError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(json.dumps(summary, sort_keys=True))
    if summary["measured"] != summary["candidates"]:
        raise click.exceptions.Exit(1)


@benchmark.command("prepare-stem-pilot-inputs")
@click.option("--scope", type=click.Path(path_type=Path, dir_okay=False), required=True)
@click.option(
    "--reference-manifest", type=click.Path(path_type=Path, dir_okay=False), required=True
)
@click.option("--timing-manifest", type=click.Path(path_type=Path, dir_okay=False), required=True)
@click.option("--cache-dir", type=click.Path(path_type=Path, file_okay=False), required=True)
@click.option("--output-root", type=click.Path(path_type=Path, file_okay=False), required=True)
@click.option("--spleeter-lock", type=click.Path(path_type=Path, dir_okay=False), required=True)
@click.option(
    "--spleeter-interpreter", type=click.Path(path_type=Path, dir_okay=False), required=True
)
@click.option(
    "--spleeter-model-root", type=click.Path(path_type=Path, file_okay=False), required=True
)
@click.option("--htdemucs-lock", type=click.Path(path_type=Path, dir_okay=False), required=True)
@click.option(
    "--htdemucs-interpreter", type=click.Path(path_type=Path, dir_okay=False), required=True
)
@click.option(
    "--htdemucs-model-root", type=click.Path(path_type=Path, file_okay=False), required=True
)
@click.option("--limit", type=click.IntRange(min=1, max=30), help="Select the first N ranked IDs.")
def prepare_stem_pilot_inputs_command(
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
    limit: int | None,
) -> None:
    """Prepare all three input views for the frozen September stem pilot."""
    from src.benchmark.stem_pilot_inputs import prepare_stem_pilot_inputs

    try:
        manifests = prepare_stem_pilot_inputs(
            scope=scope,
            reference_manifest=reference_manifest,
            timing_manifest=timing_manifest,
            cache_dir=cache_dir,
            output_root=output_root,
            spleeter_lock=spleeter_lock,
            spleeter_interpreter=spleeter_interpreter,
            spleeter_model_root=spleeter_model_root,
            htdemucs_lock=htdemucs_lock,
            htdemucs_interpreter=htdemucs_interpreter,
            htdemucs_model_root=htdemucs_model_root,
            limit=limit,
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    standard_output = click.get_binary_stream("stdout")
    standard_output.write(
        canonical_json_bytes(
            {view: str(path) for view, path in manifests.items()}, trailing_newline=True
        )
    )
    standard_output.flush()


@benchmark.command("run-oaf-corpus")
@click.option(
    "--backend",
    type=click.Choice(("oaf", "oaf-tf215")),
    default="oaf",
    show_default=True,
    help="Use the frozen Docker worker or opt into the native TF2.15 worker.",
)
@click.option(
    "--python311",
    type=click.Path(path_type=Path, dir_okay=False),
    help="Path to the Python 3.11 venv interpreter for oaf-tf215.",
)
@click.option(
    "--runtime-root",
    type=click.Path(path_type=Path, file_okay=False),
    help="Built TF2.15 scratch runtime directory containing worker.py.",
)
@click.option(
    "--checkpoint-cache",
    type=click.Path(path_type=Path, file_okay=False),
    help="Verified checkpoint cache for oaf-tf215. Defaults to artifacts/benchmark/model-cache.",
)
@click.option(
    "--manifest",
    "reference_manifest_path",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="Required path to an immutable local HPA-324 reference-set manifest (JSONL).",
)
@click.option(
    "--timing-manifest",
    "timing_manifest_path",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="Required path to the source HPA-323 reference-timing manifest (JSONL).",
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path, file_okay=False),
    required=True,
    help="Required local HPA-321 corpus/audio cache root.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    required=True,
    help="Directory where the OaF corpus run and reports are written.",
)
@click.option(
    "--include-simfile-id",
    "include_simfile_ids",
    type=click.IntRange(0, MAX_SIMFILE_ID),
    multiple=True,
)
@click.option(
    "--exclude-simfile-id",
    "exclude_simfile_ids",
    type=click.IntRange(0, MAX_SIMFILE_ID),
    multiple=True,
)
@click.option("--resume", is_flag=True)
@click.option(
    "--prepared-input-manifest",
    "prepared_input_manifest_path",
    type=click.Path(path_type=Path, dir_okay=False),
    help="Use the input view and default membership from this stem-pilot manifest.",
)
@click.pass_context
def run_oaf_corpus_command(
    ctx: click.Context,
    reference_manifest_path: Path,
    timing_manifest_path: Path,
    cache_dir: Path,
    output_dir: Path,
    include_simfile_ids: tuple[int, ...],
    exclude_simfile_ids: tuple[int, ...],
    resume: bool,
    backend: OafCorpusBackend,
    python311: Path | None,
    runtime_root: Path | None,
    checkpoint_cache: Path | None,
    prepared_input_manifest_path: Path | None,
) -> None:
    """Run the validated OaF backend over an HPA-324 corpus scope."""
    from src.benchmark.oaf_corpus_run import (
        OafCorpusBackendOptionsError,
        OafCorpusRunRequest,
        _fatal_outcome,
        run_oaf_corpus,
    )

    try:
        request = OafCorpusRunRequest(
            reference_manifest_path=reference_manifest_path,
            timing_manifest_path=timing_manifest_path,
            cache_dir=cache_dir,
            output_dir=output_dir,
            include_simfile_ids=include_simfile_ids,
            exclude_simfile_ids=exclude_simfile_ids,
            resume=resume,
            backend=backend,
            python311=python311,
            runtime_root=runtime_root,
            checkpoint_cache=checkpoint_cache,
            crux_commit=_current_crux_commit() if prepared_input_manifest_path else None,
            prepared_input_manifest_path=prepared_input_manifest_path,
        )
    except OafCorpusBackendOptionsError as error:
        raise click.UsageError(str(error)) from error
    except (TypeError, ValueError) as error:
        outcome = _fatal_outcome(failure_code="request_invalid", failure_detail=error)
    else:
        outcome = run_oaf_corpus(request)
    payload = {
        "aggregate_rtf": (
            None if outcome.aggregate_rtf is None else quantize_six(outcome.aggregate_rtf)
        ),
        "exit_code": outcome.exit_code,
        "failed_count": outcome.failed_count,
        "projected_full_wall_time_sec": (
            None
            if outcome.projected_full_wall_time_sec is None
            else quantize_six(outcome.projected_full_wall_time_sec)
        ),
        "quarantined_count": outcome.quarantined_count,
        "reports_path": None if outcome.reports_path is None else str(outcome.reports_path),
        "run_id": outcome.run_id,
        "run_path": None if outcome.run_path is None else str(outcome.run_path),
        "skipped_count": outcome.skipped_count,
        "status": outcome.overall_status,
        "success_count": outcome.success_count,
    }
    if outcome.failure_code is not None:
        payload["failure_code"] = outcome.failure_code
    if outcome.failure_detail is not None:
        payload["failure_detail"] = outcome.failure_detail
    if outcome.scoring_wall_seconds is not None:
        payload["scoring_wall_seconds"] = quantize_six(outcome.scoring_wall_seconds)
    standard_output = click.get_binary_stream("stdout")
    standard_output.write(canonical_json_bytes(payload, trailing_newline=True))
    standard_output.flush()
    if outcome.exit_code:
        ctx.exit(outcome.exit_code)


@benchmark.command("run-muscriptor-corpus")
@click.option(
    "--manifest",
    "reference_manifest_path",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="Required path to an immutable local HPA-324 reference-set manifest (JSONL).",
)
@click.option(
    "--timing-manifest",
    "timing_manifest_path",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="Required path to the source HPA-323 reference-timing manifest (JSONL).",
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path, file_okay=False),
    required=True,
    help="Required local HPA-321 corpus/audio cache root.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    required=True,
    help="Directory where the MuScriptor corpus run and reports are written.",
)
@click.option(
    "--include-simfile-id",
    "include_simfile_ids",
    type=click.IntRange(0, MAX_SIMFILE_ID),
    multiple=True,
)
@click.option(
    "--exclude-simfile-id",
    "exclude_simfile_ids",
    type=click.IntRange(0, MAX_SIMFILE_ID),
    multiple=True,
)
@click.option(
    "--resume",
    is_flag=True,
    help=(
        "Reuse compatible prediction artifacts; infer rows without them, "
        "including after a schema change."
    ),
)
@click.option(
    "--prepared-input-manifest",
    "prepared_input_manifest_path",
    type=click.Path(path_type=Path, dir_okay=False),
    help="Use the input view and default membership from this stem-pilot manifest.",
)
@click.pass_context
def run_muscriptor_corpus_command(
    ctx: click.Context,
    reference_manifest_path: Path,
    timing_manifest_path: Path,
    cache_dir: Path,
    output_dir: Path,
    include_simfile_ids: tuple[int, ...],
    exclude_simfile_ids: tuple[int, ...],
    resume: bool,
    prepared_input_manifest_path: Path | None,
) -> None:
    """Run the frozen MuScriptor backend over an HPA-324 corpus scope."""
    from src.benchmark.muscriptor_corpus_run import (
        MuscriptorCorpusRunOutcome,
        MuscriptorCorpusRunRequest,
        run_muscriptor_corpus,
    )

    try:
        request = MuscriptorCorpusRunRequest(
            reference_manifest_path=reference_manifest_path,
            timing_manifest_path=timing_manifest_path,
            cache_dir=cache_dir,
            output_dir=output_dir,
            include_simfile_ids=include_simfile_ids,
            exclude_simfile_ids=exclude_simfile_ids,
            resume=resume,
            crux_commit=_current_crux_commit() if prepared_input_manifest_path else None,
            prepared_input_manifest_path=prepared_input_manifest_path,
        )
    except (TypeError, ValueError) as error:
        outcome = MuscriptorCorpusRunOutcome(
            overall_status="failed",
            exit_code=2,
            run_id=None,
            run_path=None,
            reports_path=None,
            success_count=0,
            failed_count=0,
            skipped_count=0,
            quarantined_count=0,
            aggregate_rtf=None,
            projected_full_wall_time_sec=None,
            fatal_reason=str(error) or type(error).__name__,
        )
    else:
        outcome = run_muscriptor_corpus(request)
    payload = {
        "aggregate_rtf": (
            None if outcome.aggregate_rtf is None else quantize_six(outcome.aggregate_rtf)
        ),
        "device_peak_memory_bytes": outcome.device_peak_memory_bytes,
        "exit_code": outcome.exit_code,
        "failed_count": outcome.failed_count,
        "fatal_reason": outcome.fatal_reason,
        "peak_process_rss_bytes": outcome.peak_process_rss_bytes,
        "projected_full_wall_time_sec": (
            None
            if outcome.projected_full_wall_time_sec is None
            else quantize_six(outcome.projected_full_wall_time_sec)
        ),
        "quarantined_count": outcome.quarantined_count,
        "reports_path": None if outcome.reports_path is None else str(outcome.reports_path),
        "run_id": outcome.run_id,
        "run_path": None if outcome.run_path is None else str(outcome.run_path),
        "skipped_count": outcome.skipped_count,
        "status": outcome.overall_status,
        "success_count": outcome.success_count,
    }
    if outcome.scoring_wall_seconds is not None:
        payload["scoring_wall_seconds"] = quantize_six(outcome.scoring_wall_seconds)
    standard_output = click.get_binary_stream("stdout")
    standard_output.write(canonical_json_bytes(payload, trailing_newline=True))
    standard_output.flush()
    if outcome.exit_code:
        if outcome.fatal_reason:
            click.echo(outcome.fatal_reason, err=True)
        ctx.exit(outcome.exit_code)


def _run_idm_comparison(run_path: Path, output_dir: Path) -> Path:
    """Join the persisted IDM/OaF reports without importing IDM at CLI load."""
    from src.benchmark.idm_comparison import IdmComparisonRequest, compare_oaf_idm

    return compare_oaf_idm(IdmComparisonRequest(run_path=run_path, output_dir=output_dir))


def _build_idm_outcome_payload(outcome: IdmPilotRunOutcome) -> dict[str, object]:
    """Render one IDM runner outcome as JSON-safe values."""
    return {
        "aggregate_rtf": (
            None if outcome.aggregate_rtf is None else quantize_six(outcome.aggregate_rtf)
        ),
        "failed_count": outcome.failed_count,
        "native_failure_counts": dict(outcome.native_failure_counts or ()),
        "projected_full_wall_time_sec": (
            None
            if outcome.projected_full_wall_time_sec is None
            else quantize_six(outcome.projected_full_wall_time_sec)
        ),
        "quarantined_count": outcome.quarantined_count,
        "reports_path": (None if outcome.reports_path is None else str(outcome.reports_path)),
        "run_id": outcome.run_id,
        "run_path": None if outcome.run_path is None else str(outcome.run_path),
        "skipped_count": outcome.skipped_count,
        "status": outcome.overall_status,
        "success_count": outcome.success_count,
    }


def _build_idm_smoke_payload(outcome: IdmFullMixSmokeOutcome) -> dict[str, object]:
    return {
        "exit_code": outcome.exit_code,
        "failed_count": outcome.failed_count,
        "quarantined_count": outcome.quarantined_count,
        "reports_path": None if outcome.reports_path is None else str(outcome.reports_path),
        "run_id": outcome.run_id,
        "run_path": None if outcome.run_path is None else str(outcome.run_path),
        "skipped_count": outcome.skipped_count,
        "status": outcome.overall_status,
        "success_count": outcome.success_count,
    }


def _emit_idm_pilot_summary(
    outcome: IdmPilotRunOutcome,
    *,
    comparison_path: Path | None,
    smoke_outcome: IdmFullMixSmokeOutcome | None,
    comparison_error: str | None,
    status: str,
    exit_code: int,
) -> None:
    payload = _build_idm_outcome_payload(outcome)
    payload.update(
        {
            "comparison_error": comparison_error,
            "comparison_path": None if comparison_path is None else str(comparison_path),
            "exit_code": exit_code,
            "smoke": (None if smoke_outcome is None else _build_idm_smoke_payload(smoke_outcome)),
            "status": status,
        }
    )
    standard_output = click.get_binary_stream("stdout")
    standard_output.write(canonical_json_bytes(payload, trailing_newline=True))
    standard_output.flush()


def _build_idm_fatal_outcome() -> IdmPilotRunOutcome:
    from src.benchmark.idm_pilot_run import IdmPilotRunOutcome

    return IdmPilotRunOutcome(
        overall_status="failed",
        exit_code=2,
        run_id=None,
        run_path=None,
        reports_path=None,
        success_count=0,
        failed_count=0,
        skipped_count=0,
        quarantined_count=0,
    )


def _build_idm_fatal_smoke_outcome() -> IdmFullMixSmokeOutcome:
    from src.benchmark.idm_pilot_run import IdmFullMixSmokeOutcome

    return IdmFullMixSmokeOutcome(
        overall_status="failed",
        exit_code=2,
        run_id=None,
        run_path=None,
        reports_path=None,
        success_count=0,
        failed_count=0,
        skipped_count=0,
        quarantined_count=0,
    )


def _execute_idm_pilot(
    *,
    separation_handoff_path: Path,
    reference_manifest_path: Path,
    timing_manifest_path: Path,
    separation_artifact_root: Path,
    stem_cache_root: Path,
    output_dir: Path,
    runtime_python: Path,
    model_lock_path: Path,
    model_root: Path,
    resume: bool,
    smoke_manifest: Path | None,
    source_cache_dir: Path | None,
) -> tuple[IdmPilotRunOutcome, Path | None, IdmFullMixSmokeOutcome | None, str | None, str, int]:
    """Construct the fixed requests and run the primary/derived IDM paths."""
    from src.benchmark.idm_pilot_run import (
        IdmFullMixSmokeRequest,
        IdmPilotRunRequest,
        run_idm_full_mix_smoke,
        run_idm_pilot,
    )

    if (smoke_manifest is None) != (source_cache_dir is None):
        raise click.UsageError("--smoke-manifest and --source-cache-dir must be supplied together")

    try:
        crux_commit = _current_crux_commit()
        request = IdmPilotRunRequest(
            separation_handoff_path=separation_handoff_path,
            reference_manifest_path=reference_manifest_path,
            timing_manifest_path=timing_manifest_path,
            separation_artifact_root=separation_artifact_root,
            stem_cache_root=stem_cache_root,
            output_dir=output_dir,
            model_lock_path=model_lock_path,
            model_root=model_root,
            runtime_python=runtime_python,
            resume=resume,
            crux_commit=crux_commit,
        )
    except (OSError, RuntimeError, TypeError, ValueError, subprocess.SubprocessError):
        return _build_idm_fatal_outcome(), None, None, None, "failed", 2

    try:
        outcome = run_idm_pilot(request)
    except (OSError, RuntimeError, TypeError, ValueError, subprocess.SubprocessError):
        outcome = _build_idm_fatal_outcome()

    comparison_path: Path | None = None
    comparison_error: str | None = None
    if outcome.run_path is not None and outcome.exit_code != 2:
        try:
            comparison_path = _run_idm_comparison(outcome.run_path, output_dir / "comparison")
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            comparison_error = f"{type(error).__name__}: {error}"

    smoke_outcome: IdmFullMixSmokeOutcome | None = None
    if (
        smoke_manifest is not None
        and source_cache_dir is not None
        and outcome.exit_code != 2
        and comparison_error is None
    ):
        try:
            smoke_outcome = run_idm_full_mix_smoke(
                IdmFullMixSmokeRequest(
                    separation_handoff_path=separation_handoff_path,
                    reference_manifest_path=reference_manifest_path,
                    timing_manifest_path=timing_manifest_path,
                    smoke_manifest_path=smoke_manifest,
                    source_cache_dir=source_cache_dir,
                    output_dir=output_dir,
                    model_lock_path=model_lock_path,
                    model_root=model_root,
                    runtime_python=runtime_python,
                    crux_commit=crux_commit,
                )
            )
        except (OSError, RuntimeError, TypeError, ValueError, subprocess.SubprocessError):
            smoke_outcome = _build_idm_fatal_smoke_outcome()

    final_exit_code = outcome.exit_code
    final_status = outcome.overall_status
    if comparison_error is not None or (smoke_outcome is not None and smoke_outcome.exit_code == 2):
        final_exit_code = 2
        final_status = "failed"
    elif smoke_outcome is not None and smoke_outcome.exit_code == 1:
        final_exit_code = 1
        final_status = "partial"
    return (
        outcome,
        comparison_path,
        smoke_outcome,
        comparison_error,
        final_status,
        final_exit_code,
    )


@benchmark.command("run-idm-pilot")
@click.option(
    "--handoff",
    "separation_handoff_path",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="Required immutable HPA-328 separation handoff manifest.",
)
@click.option(
    "--manifest",
    "reference_manifest_path",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="Required immutable HPA-324 reference-set manifest.",
)
@click.option(
    "--timing-manifest",
    "timing_manifest_path",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="Required immutable HPA-323 reference-timing manifest.",
)
@click.option(
    "--separation-artifact-root",
    type=click.Path(path_type=Path, file_okay=False),
    required=True,
    help="Required retained HPA-328 handoff artifact root.",
)
@click.option(
    "--stem-cache-root",
    type=click.Path(path_type=Path, file_okay=False),
    required=True,
    help="Required retained HTDemucs stem cache root.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    required=True,
    help="Directory where the IDM pilot and comparison outputs are written.",
)
@click.option(
    "--runtime-python",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="Required isolated Python 3.11 IDM runtime interpreter.",
)
@click.option(
    "--model-lock",
    "model_lock_path",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="Required frozen IDM model lock JSON.",
)
@click.option(
    "--model-root",
    type=click.Path(path_type=Path, file_okay=False),
    required=True,
    help="Required verified IDM model root.",
)
@click.option("--resume", is_flag=True)
@click.option(
    "--smoke-manifest",
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
    help="Optional fixed five-song full-mix smoke manifest.",
)
@click.option(
    "--source-cache-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=None,
    help="Optional HPA-321 source cache for the separate full-mix smoke.",
)
@click.pass_context
def run_idm_pilot_command(
    ctx: click.Context,
    separation_handoff_path: Path,
    reference_manifest_path: Path,
    timing_manifest_path: Path,
    separation_artifact_root: Path,
    stem_cache_root: Path,
    output_dir: Path,
    runtime_python: Path,
    model_lock_path: Path,
    model_root: Path,
    resume: bool,
    smoke_manifest: Path | None,
    source_cache_dir: Path | None,
) -> None:
    """Run the fixed HPA-328 IDM stem pilot and publish its paired reports."""
    (
        outcome,
        comparison_path,
        smoke_outcome,
        comparison_error,
        final_status,
        final_exit_code,
    ) = _execute_idm_pilot(
        separation_handoff_path=separation_handoff_path,
        reference_manifest_path=reference_manifest_path,
        timing_manifest_path=timing_manifest_path,
        separation_artifact_root=separation_artifact_root,
        stem_cache_root=stem_cache_root,
        output_dir=output_dir,
        runtime_python=runtime_python,
        model_lock_path=model_lock_path,
        model_root=model_root,
        resume=resume,
        smoke_manifest=smoke_manifest,
        source_cache_dir=source_cache_dir,
    )

    _emit_idm_pilot_summary(
        outcome,
        comparison_path=comparison_path,
        smoke_outcome=smoke_outcome,
        comparison_error=comparison_error,
        status=final_status,
        exit_code=final_exit_code,
    )
    if final_exit_code:
        ctx.exit(final_exit_code)


@benchmark.command("sync-r2-corpus")
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=None,
    help="Local cache root (default: <output-dir>/cache/).",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=Path("artifacts/benchmark/r2-corpus"),
    show_default=True,
)
@click.option(
    "--include-simfile-id",
    "include_simfile_ids",
    type=click.IntRange(0, MAX_SIMFILE_ID),
    multiple=True,
)
@click.option(
    "--exclude-simfile-id",
    "exclude_simfile_ids",
    type=click.IntRange(0, MAX_SIMFILE_ID),
    multiple=True,
)
@click.option(
    "--provenance-file",
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
)
@click.option("--dry-run", is_flag=True)
@click.pass_context
def sync_r2_corpus_command(
    ctx: click.Context,
    cache_dir: Path | None,
    output_dir: Path,
    include_simfile_ids: tuple[int, ...],
    exclude_simfile_ids: tuple[int, ...],
    provenance_file: Path | None,
    dry_run: bool,
) -> None:
    """Inventory selected R2 corpus metadata and cache chart definition files."""
    request = SyncRequest(
        cache_dir=output_dir / "cache" if cache_dir is None else cache_dir,
        output_dir=output_dir,
        include_simfile_ids=frozenset(include_simfile_ids),
        exclude_simfile_ids=frozenset(exclude_simfile_ids),
        provenance_file=provenance_file,
        dry_run=dry_run,
    )
    progress = _ProgressEmitter()
    outcome = sync_r2_corpus(request, progress=progress)
    if (
        outcome.overall_status == "failed"
        and outcome.report_path is None
        and not progress.emitted_failed_final
    ):
        click.echo("R2 synchronization failed before a report could be written.", err=True)
    _emit_sync_summary(outcome)
    if outcome.exit_code:
        ctx.exit(outcome.exit_code)


@benchmark.command("prepare-reviewed-subset")
@click.option(
    "--manifest",
    "reference_manifest_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Required path to an immutable local HPA-324 reference-set manifest (JSONL).",
)
@click.option(
    "--timing-manifest",
    "timing_manifest_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Required path to the source HPA-323 reference-timing manifest (JSONL).",
)
@click.option(
    "--output-file",
    type=click.Path(path_type=Path),
    required=True,
    help="Path where the deterministic review CSV is written.",
)
@click.option(
    "--prior-ledger",
    "prior_ledger_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    default=None,
    help="Optional prior review ledger CSV for continuation carries.",
)
def prepare_reviewed_subset_command(
    reference_manifest_path: Path,
    timing_manifest_path: Path,
    output_file: Path,
    prior_ledger_path: Path | None,
) -> None:
    """Prepare the deterministic HPA-327 review CSV (no model inputs)."""
    from src.benchmark.reviewed_subset import (
        PrepareReviewedSubsetRequest,
        prepare_reviewed_subset,
    )

    outcome = prepare_reviewed_subset(
        PrepareReviewedSubsetRequest(
            reference_manifest_path=reference_manifest_path,
            timing_manifest_path=timing_manifest_path,
            output_file=output_file,
            prior_ledger_path=prior_ledger_path,
        )
    )
    payload = {
        "candidate_count": outcome.candidate_count,
        "carried_include_count": outcome.carried_include_count,
        "exit_code": outcome.exit_code,
        "output_file": None if outcome.output_file is None else str(outcome.output_file),
        "replacement_count": outcome.replacement_count,
    }
    click.echo(canonical_json_bytes(payload).decode("utf-8"))
    if outcome.exit_code:
        raise click.exceptions.Exit(outcome.exit_code)


@benchmark.command("finalize-reviewed-subset")
@click.option(
    "--manifest",
    "reference_manifest_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Required path to an immutable local HPA-324 reference-set manifest (JSONL).",
)
@click.option(
    "--timing-manifest",
    "timing_manifest_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Required path to the source HPA-323 reference-timing manifest (JSONL).",
)
@click.option(
    "--review-file",
    "review_file",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Required path to the completed review CSV.",
)
@click.option(
    "--output-dir",
    "output_dir",
    type=click.Path(path_type=Path),
    required=True,
    help="Directory where the canonical ledger and accepted manifest are published.",
)
@click.option(
    "--prior-ledger",
    "prior_ledger_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    default=None,
    help="Optional prior review ledger CSV used for the continuation pass.",
)
def finalize_reviewed_subset_command(
    reference_manifest_path: Path,
    timing_manifest_path: Path,
    review_file: Path,
    output_dir: Path,
    prior_ledger_path: Path | None,
) -> None:
    """Validate the completed review CSV and publish the canonical subset."""
    from src.benchmark.reviewed_subset import (
        FinalizeReviewedSubsetRequest,
        finalize_reviewed_subset,
    )

    outcome = finalize_reviewed_subset(
        FinalizeReviewedSubsetRequest(
            reference_manifest_path=reference_manifest_path,
            timing_manifest_path=timing_manifest_path,
            review_file=review_file,
            output_dir=output_dir,
            prior_ledger_path=prior_ledger_path,
        )
    )
    payload = {
        "excluded_count": outcome.excluded_count,
        "exit_code": outcome.exit_code,
        "included_count": outcome.included_count,
        "manifest_path": None if outcome.manifest is None else str(outcome.manifest.path),
        "review_ledger_path": (
            None if outcome.review_ledger_path is None else str(outcome.review_ledger_path)
        ),
    }
    click.echo(canonical_json_bytes(payload).decode("utf-8"))
    if outcome.exit_code:
        raise click.exceptions.Exit(outcome.exit_code)


@benchmark.command("score-oaf-reviewed-subset")
@click.option(
    "--run",
    "run_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Required path to a persisted crux.oaf-corpus-run/v1 run.json snapshot.",
)
@click.option(
    "--manifest",
    "reference_manifest_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Required path to an immutable local HPA-324 reference-set manifest (JSONL).",
)
@click.option(
    "--timing-manifest",
    "timing_manifest_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Required path to the source HPA-323 reference-timing manifest (JSONL).",
)
@click.option(
    "--subset-manifest",
    "subset_manifest_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Required path to the accepted crux.reviewed-reference-subset/v1 manifest (JSONL).",
)
@click.option(
    "--output-dir",
    "output_dir",
    type=click.Path(path_type=Path),
    required=True,
    help="Directory where the subset cohort reports are written.",
)
def score_oaf_reviewed_subset_command(
    run_path: Path,
    reference_manifest_path: Path,
    timing_manifest_path: Path,
    subset_manifest_path: Path,
    output_dir: Path,
) -> None:
    """Rescore one persisted OaF run on the exact reviewed subset membership."""
    from src.benchmark.reviewed_subset import (
        ScoreReviewedSubsetRequest,
        score_oaf_reviewed_subset,
    )

    outcome = score_oaf_reviewed_subset(
        ScoreReviewedSubsetRequest(
            run_path=run_path,
            reference_manifest_path=reference_manifest_path,
            timing_manifest_path=timing_manifest_path,
            subset_manifest_path=subset_manifest_path,
            output_dir=output_dir,
        )
    )
    payload = {
        "cohort_id": outcome.cohort_id,
        "exit_code": outcome.exit_code,
        "failed_count": outcome.failed_count,
        "quarantined_count": outcome.quarantined_count,
        "reports_path": None if outcome.reports_path is None else str(outcome.reports_path),
        "skipped_count": outcome.skipped_count,
        "success_count": outcome.success_count,
    }
    click.echo(canonical_json_bytes(payload).decode("utf-8"))
    if outcome.exit_code:
        raise click.exceptions.Exit(outcome.exit_code)


@benchmark.command("score-muscriptor-reviewed-subset")
@click.option(
    "--run",
    "run_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Required path to a persisted crux.muscriptor-corpus-run/v1 run.json snapshot.",
)
@click.option(
    "--manifest",
    "reference_manifest_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Required path to an immutable local HPA-324 reference-set manifest (JSONL).",
)
@click.option(
    "--timing-manifest",
    "timing_manifest_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Required path to the source HPA-323 reference-timing manifest (JSONL).",
)
@click.option(
    "--subset-manifest",
    "subset_manifest_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Required path to the accepted crux.reviewed-reference-subset/v1 manifest (JSONL).",
)
@click.option(
    "--output-dir",
    "output_dir",
    type=click.Path(path_type=Path),
    required=True,
    help="Directory where the subset cohort reports are written.",
)
def score_muscriptor_reviewed_subset_command(
    run_path: Path,
    reference_manifest_path: Path,
    timing_manifest_path: Path,
    subset_manifest_path: Path,
    output_dir: Path,
) -> None:
    """Rescore one persisted MuScriptor run on the exact reviewed subset membership."""
    from src.benchmark.reviewed_subset import (
        ScoreReviewedSubsetRequest,
        score_muscriptor_reviewed_subset,
    )

    outcome = score_muscriptor_reviewed_subset(
        ScoreReviewedSubsetRequest(
            run_path=run_path,
            reference_manifest_path=reference_manifest_path,
            timing_manifest_path=timing_manifest_path,
            subset_manifest_path=subset_manifest_path,
            output_dir=output_dir,
        )
    )
    payload = {
        "cohort_id": outcome.cohort_id,
        "exit_code": outcome.exit_code,
        "failed_count": outcome.failed_count,
        "quarantined_count": outcome.quarantined_count,
        "reports_path": None if outcome.reports_path is None else str(outcome.reports_path),
        "skipped_count": outcome.skipped_count,
        "success_count": outcome.success_count,
    }
    if outcome.exit_code == 2:
        click.echo("score-muscriptor-reviewed-subset: fatal scoring error", err=True)
    click.echo(canonical_json_bytes(payload).decode("utf-8"))
    if outcome.exit_code:
        raise click.exceptions.Exit(outcome.exit_code)


@benchmark.command("compare-oaf-muscriptor")
@click.option(
    "--left-run",
    "--oaf-run",
    "left_run_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Persisted run.json for the left model or view.",
)
@click.option(
    "--right-run",
    "--muscriptor-run",
    "right_run_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Persisted run.json for the right model or view.",
)
@click.option(
    "--left-label", help="Required in same-model mode. Defaults to oaf in same-input mode."
)
@click.option(
    "--right-label", help="Required in same-model mode. Defaults to muscriptor in same-input mode."
)
@click.option(
    "--mode",
    type=click.Choice(("same-input", "same-model")),
    default="same-input",
    show_default=True,
)
@click.option(
    "--manifest",
    "reference_manifest_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Required HPA-324 reference-set manifest used by both runs.",
)
@click.option(
    "--timing-manifest",
    "timing_manifest_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Required HPA-323 reference-timing manifest used by both runs.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    required=True,
    help="Directory where the paired comparison reports are written.",
)
@click.option(
    "--subset-manifest",
    "subset_manifest_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    default=None,
    help="Optional accepted HPA-327 subset manifest.",
)
@click.option(
    "--scope",
    "scope_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Frozen September pilot scope for comparing the exact 30 candidates.",
)
def compare_oaf_muscriptor_command(
    left_run_path: Path,
    right_run_path: Path,
    left_label: str | None,
    right_label: str | None,
    mode: str,
    reference_manifest_path: Path,
    timing_manifest_path: Path,
    output_dir: Path,
    subset_manifest_path: Path | None,
    scope_path: Path | None,
) -> None:
    """Compare two published model or input-view cohorts."""
    from src.benchmark.muscriptor_comparison import (
        ComparisonIntegrityError,
        ComparisonRequest,
        compare_oaf_muscriptor,
    )

    try:
        outcome = compare_oaf_muscriptor(
            ComparisonRequest(
                left_run_path=left_run_path,
                right_run_path=right_run_path,
                left_label=left_label,
                right_label=right_label,
                mode=mode,
                reference_manifest_path=reference_manifest_path,
                timing_manifest_path=timing_manifest_path,
                output_dir=output_dir,
                subset_manifest_path=subset_manifest_path,
                scope_path=scope_path,
            )
        )
    except (ComparisonIntegrityError, OSError, TypeError, ValueError) as error:
        payload = {
            "error": type(error).__name__,
            "exit_code": 2,
            "output_dir": None,
            "paired_class_count": 0,
            "paired_song_count": 0,
            "pairable_success_count": 0,
        }
        click.echo(str(error), err=True)
        click.echo(canonical_json_bytes(payload).decode("utf-8"))
        raise click.exceptions.Exit(2)

    payload = {
        "exit_code": outcome.exit_code,
        "output_dir": str(outcome.output_dir),
        "paired_class_count": outcome.paired_class_count,
        "paired_song_count": outcome.paired_song_count,
        "pairable_success_count": outcome.pairable_success_count,
    }
    click.echo(canonical_json_bytes(payload).decode("utf-8"))


@benchmark.command("publish-paired-comparisons")
@click.option(
    "--oaf-run",
    "oaf_run_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Required persisted full-mix OaF run snapshot.",
)
@click.option(
    "--muscriptor-run",
    "muscriptor_run_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Required persisted MuScriptor run snapshot.",
)
@click.option(
    "--separation-run",
    "separation_run_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Required persisted OaF separation pilot run snapshot.",
)
@click.option(
    "--idm-run",
    "idm_run_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Required persisted IDM pilot run snapshot.",
)
@click.option(
    "--manifest",
    "reference_manifest_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Required HPA-324 reference-set manifest.",
)
@click.option(
    "--timing-manifest",
    "timing_manifest_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Required HPA-323 reference-timing manifest.",
)
@click.option(
    "--subset-manifest",
    "subset_manifest_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Required HPA-327 reviewed-subset manifest.",
)
@click.option(
    "--separation-cache-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=None,
    help="Optional HPA-328 separation cache root.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    required=True,
    help="Directory where the complete paired comparison bundle is written.",
)
def publish_paired_comparisons_command(
    oaf_run_path: Path,
    muscriptor_run_path: Path,
    separation_run_path: Path,
    idm_run_path: Path,
    reference_manifest_path: Path,
    timing_manifest_path: Path,
    subset_manifest_path: Path,
    separation_cache_dir: Path | None,
    output_dir: Path,
) -> None:
    """Publish the complete HPA-562 paired comparison bundle."""
    from src.benchmark.cross_comparison import (
        ComparisonIntegrityError,
        CrossComparisonRequest,
        publish_cross_comparisons,
    )

    try:
        outcome = publish_cross_comparisons(
            CrossComparisonRequest(
                oaf_run_path=oaf_run_path,
                muscriptor_run_path=muscriptor_run_path,
                separation_run_path=separation_run_path,
                idm_run_path=idm_run_path,
                reference_manifest_path=reference_manifest_path,
                timing_manifest_path=timing_manifest_path,
                subset_manifest_path=subset_manifest_path,
                separation_cache_dir=separation_cache_dir,
                output_dir=output_dir,
            )
        )
    except (ComparisonIntegrityError, OSError, TypeError, ValueError) as error:
        payload = {
            "comparison_paths": {},
            "error": type(error).__name__,
            "exit_code": 2,
            "headline_matrix_path": None,
            "output_dir": None,
            "pairable_success_counts": {},
        }
        click.echo(str(error), err=True)
        click.echo(canonical_json_bytes(payload).decode("utf-8"))
        raise click.exceptions.Exit(2)

    payload = {
        "comparison_paths": {
            comparison_id: str(path) for comparison_id, path in outcome.comparison_paths.items()
        },
        "exit_code": 0,
        "headline_matrix_path": str(outcome.headline_matrix_path),
        "output_dir": str(outcome.output_dir),
        "pairable_success_counts": outcome.pairable_success_counts,
    }
    click.echo(canonical_json_bytes(payload).decode("utf-8"))


_MLFLOW_SCOPE_CHOICES = ("broad", "reviewed", "pilot")
_DEFAULT_MLFLOW_EXPERIMENT = "crux-benchmark"
_MLFLOW_REPORT_FAILURE_MESSAGE = "published cohort report is malformed or incomplete"
_MLFLOW_PROJECTION_FAILURE_MESSAGE = "cohort report cannot be projected for MLflow publication"


def _emit_mlflow_publication_failure(error_code: str, safe_message: str) -> None:
    """Emit the fixed stderr message and canonical stdout failure JSON."""
    click.echo(safe_message, err=True)
    payload = {"error_code": error_code, "exit_code": 2, "status": "failed"}
    click.echo(canonical_json_bytes(payload).decode("utf-8"))


def _build_mlflow_client(tracking_uri: str) -> object:
    """Import mlflow lazily and construct one tracking client (CLI-owned seam)."""
    from src.benchmark.mlflow_export import MlflowPublicationError

    try:
        from mlflow.tracking import MlflowClient
    except ImportError as error:
        raise MlflowPublicationError("missing_optional_dependency") from error
    try:
        return MlflowClient(tracking_uri=tracking_uri)
    except Exception as error:
        raise MlflowPublicationError("invalid_config") from error


def _publish_mlflow(projection: MlflowProjection, experiment_name: str) -> None:
    from src.benchmark.mlflow_export import (
        MlflowPublicationError,
        mlflow_insecure_tls_configured,
        mlflow_redirects_disabled,
        publish_mlflow_projection,
        validate_tracking_uri,
    )

    try:
        tracking_uri = validate_tracking_uri(
            os.environ.get("MLFLOW_TRACKING_URI", ""),
            insecure_tls=mlflow_insecure_tls_configured(),
        )
        with contextlib.redirect_stdout(io.StringIO()), mlflow_redirects_disabled():
            client = _build_mlflow_client(tracking_uri)
            publication = publish_mlflow_projection(
                projection,
                client=client,
                experiment_name=experiment_name,
            )
    except MlflowPublicationError as error:
        _emit_mlflow_publication_failure(error.code, error.message)
        raise click.exceptions.Exit(2)
    click.echo(canonical_json_bytes(asdict(publication)).decode("utf-8"))


@benchmark.command("publish-mlflow-cohort")
@click.option(
    "--reports",
    "reports_path",
    type=click.Path(path_type=Path),
    required=True,
    help="Required path to one published HPA-325 cohort report directory.",
)
@click.option(
    "--scope",
    type=click.Choice(_MLFLOW_SCOPE_CHOICES),
    required=True,
    help="Required benchmark display scope for the published run.",
)
@click.option(
    "--pilot-scope-sha256", help="Group this cohort by the frozen September pilot scope digest."
)
@click.option(
    "--experiment",
    "experiment_name",
    type=str,
    default=_DEFAULT_MLFLOW_EXPERIMENT,
    show_default=True,
    help="Target MLflow experiment name.",
)
def publish_mlflow_cohort_command(
    reports_path: Path,
    scope: str,
    pilot_scope_sha256: str | None,
    experiment_name: str,
) -> None:
    """Publish one canonical cohort report as an idempotent MLflow run."""
    from src.benchmark.mlflow_export import (
        MlflowProjectionError,
        build_mlflow_projection,
        staged_report_snapshot,
    )
    from src.benchmark.reports import ReportIntegrityError, load_published_cohort_reports

    with contextlib.ExitStack() as stack:
        try:
            snapshot_dir = stack.enter_context(staged_report_snapshot(reports_path))
            reports = load_published_cohort_reports(snapshot_dir)
        except (OSError, ReportIntegrityError):
            _emit_mlflow_publication_failure("report_invalid", _MLFLOW_REPORT_FAILURE_MESSAGE)
            raise click.exceptions.Exit(2)

        try:
            projection = build_mlflow_projection(
                reports, snapshot_dir, scope=scope, pilot_scope_sha256=pilot_scope_sha256
            )
        except MlflowProjectionError:
            _emit_mlflow_publication_failure(
                "projection_failed", _MLFLOW_PROJECTION_FAILURE_MESSAGE
            )
            raise click.exceptions.Exit(2)

        _publish_mlflow(projection, experiment_name)


@benchmark.command("publish-hub-dataset")
@click.option("--repo-id", required=True)
@click.option("--release", type=click.Path(path_type=Path, file_okay=False), required=True)
@click.option("--source-cache", type=click.Path(path_type=Path, file_okay=False), required=True)
@click.option("--chart-cache", type=click.Path(path_type=Path, file_okay=False), required=True)
@click.option("--timing-events", type=click.Path(path_type=Path, file_okay=False), required=True)
@click.option("--dry-run", is_flag=True)
def publish_hub_dataset_command(
    repo_id, release, source_cache, chart_cache, timing_events, dry_run
):
    """Check capacity and publish one existing private excerpt release."""
    from httpx import HTTPError

    from src.benchmark import hub_reports
    from src.benchmark.hub_dataset import Inputs, measure_storage, publish

    def preflight(plan):
        click.echo(canonical_json_bytes(plan).decode(), err=not dry_run)

    try:
        hub_reports._check_repo_id(repo_id)
        result = publish(
            Inputs(release, source_cache, chart_cache, timing_events),
            repo_id=repo_id,
            usage=measure_storage(repo_id.split("/")[0]),
            report=preflight,
            dry_run=dry_run,
        )
        if not dry_run:
            click.echo(result.content().decode(), nl=False)
    except HTTPError as exc:
        raise click.ClickException("Hub request failed. Check private dataset access.") from exc
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


@benchmark.command("fetch-hub-dataset")
@click.option("--receipt", type=click.Path(path_type=Path, dir_okay=False), required=True)
@click.option("--output-dir", type=click.Path(path_type=Path, file_okay=False), required=True)
@click.option("--split", type=click.Choice(("train", "development", "validation")), required=True)
@click.option("--view", required=True)
@click.option("--role", type=click.Choice(("chart", "training", "benchmark")), required=True)
@click.option("--source-sha256", multiple=True, help="Repeat for an exact cohort in this split.")
def fetch_hub_dataset_command(receipt, output_dir, split, view, role, source_sha256):
    """Restore verified inputs and materialize eligible training or benchmark clips."""
    from httpx import HTTPError

    from src.benchmark.artifact_io import publish_immutable_file
    from src.benchmark.backend_identity import strict_json_loads
    from src.benchmark.hub_dataset import DatasetPin, fetch

    try:
        pin = DatasetPin.model_validate(strict_json_loads(receipt.read_bytes()))
        selected = fetch(
            pin, output_dir, split=split, role=role, view=view, sources=source_sha256 or None
        )
        if role != "chart":
            for clip in selected.examples:
                selected.release.materialize(
                    clip.example_id, output_dir / "clips" / clip.example_id, view=view
                )
        publish_immutable_file(output_dir / "dataset-use.json", selected.identity.content())
        click.echo(canonical_json_bytes(selected.receipt()).decode())
    except HTTPError as exc:
        raise click.ClickException("Hub request failed. Check private dataset access.") from exc
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


@benchmark.command("publish-hub-report")
@click.option(
    "--repo-id", required=True, help="Existing private Hub Dataset repository (owner/repo)."
)
@click.option("--reports", type=click.Path(path_type=Path, file_okay=False), required=True)
@click.option("--kind", type=click.Choice(("synthetic", "cohort", "paired-summary")), required=True)
@click.option("--scope", type=click.Choice(_MLFLOW_SCOPE_CHOICES), required=True)
@click.option("--provenance", type=click.Path(path_type=Path, dir_okay=False))
@click.option("--dataset-use", type=click.Path(path_type=Path, dir_okay=False))
@click.option(
    "--scoring-receipt",
    type=click.Path(path_type=Path, dir_okay=False),
    help="Verified replay JSON for a dataset-backed cohort.",
)
def publish_hub_report_command(
    repo_id: str,
    reports: Path,
    kind: str,
    scope: str,
    provenance: Path | None,
    dataset_use: Path | None,
    scoring_receipt: Path | None,
) -> None:
    """Publish canonical report evidence and print its exact Hub receipt."""
    from src.benchmark.backend_identity import strict_json_loads
    from src.benchmark.dataset_identity import DatasetUse
    from src.benchmark.hub_reports import build_report_bundle, publish_report

    try:
        source = strict_json_loads(provenance.read_bytes()) if provenance else None
        dataset = (
            DatasetUse.model_validate(strict_json_loads(dataset_use.read_bytes()))
            if dataset_use
            else None
        )
        bundle = build_report_bundle(
            reports,
            kind=kind,
            scope=scope,
            provenance=source,
            dataset=dataset,
            scoring_receipt=scoring_receipt,
        )
        receipt = publish_report(bundle, repo_id=repo_id)
    except (OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(canonical_json_bytes(asdict(receipt)).decode("utf-8"))


@benchmark.command("verify-hub-report")
@click.option("--receipt", type=click.Path(path_type=Path, dir_okay=False), required=True)
@click.option("--output-dir", type=click.Path(path_type=Path, file_okay=False))
def verify_hub_report_command(receipt: Path, output_dir: Path | None) -> None:
    """Verify a publication receipt against a fresh commit-pinned download."""
    from src.benchmark.backend_identity import strict_json_loads
    from src.benchmark.hub_reports import HubReportReceipt, verify_report

    try:
        publication = HubReportReceipt(**strict_json_loads(receipt.read_bytes()))
        verify_report(publication, output_dir=output_dir)
    except (OSError, TypeError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(canonical_json_bytes(asdict(publication)).decode("utf-8"))


@benchmark.command("publish-stem-pilot-summary")
@click.option("--comparison-root", type=click.Path(path_type=Path, file_okay=False), required=True)
@click.option("--prepared-root", type=click.Path(path_type=Path, file_okay=False), required=True)
@click.option(
    "--experiment",
    "experiment_name",
    default=_DEFAULT_MLFLOW_EXPERIMENT,
    show_default=True,
    help="Target MLflow experiment name.",
)
def publish_stem_pilot_summary_command(
    comparison_root: Path, prepared_root: Path, experiment_name: str
) -> None:
    """Publish the seven paired comparisons and shared preparation evidence to MLflow."""
    from src.benchmark.mlflow_export import MlflowProjectionError
    from src.benchmark.stem_pilot_mlflow import build_stem_pilot_projection, staged_summary_snapshot

    try:
        with staged_summary_snapshot(comparison_root, prepared_root) as snapshot:
            projection = build_stem_pilot_projection(snapshot)
            _publish_mlflow(projection, experiment_name)
    except (MlflowProjectionError, OSError):
        _emit_mlflow_publication_failure("projection_failed", "stem pilot evidence is invalid")
        raise click.exceptions.Exit(2)


@benchmark.command("run-oaf-separation-pilot")
@click.option(
    "--manifest",
    "reference_manifest_path",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="Required HPA-324 reference-set manifest for the fixed reviewed subset.",
)
@click.option(
    "--timing-manifest",
    "timing_manifest_path",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="Required HPA-323 reference-timing manifest for the fixed reviewed subset.",
)
@click.option(
    "--subset-manifest",
    "subset_manifest_path",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="Required immutable HPA-327 reviewed-subset manifest.",
)
@click.option(
    "--oaf-run",
    "oaf_run_path",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="Required persisted full-mix OaF run snapshot.",
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path, file_okay=False),
    required=True,
    help="Required local corpus/audio cache root.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    required=True,
    help="Directory where the mutable separation pilot run is written.",
)
@click.option(
    "--spleeter-python",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="Required isolated Spleeter interpreter.",
)
@click.option(
    "--demucs-python",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="Required isolated Demucs interpreter.",
)
@click.option(
    "--spleeter-model-root",
    type=click.Path(path_type=Path, file_okay=False),
    required=True,
    help="Required policy-owned Spleeter model root.",
)
@click.option(
    "--demucs-model-root",
    type=click.Path(path_type=Path, file_okay=False),
    required=True,
    help="Required policy-owned HTDemucs model root.",
)
@click.option("--resume", is_flag=True)
@click.pass_context
def run_oaf_separation_pilot_command(
    ctx: click.Context,
    reference_manifest_path: Path,
    timing_manifest_path: Path,
    subset_manifest_path: Path,
    oaf_run_path: Path,
    cache_dir: Path,
    output_dir: Path,
    spleeter_python: Path,
    demucs_python: Path,
    spleeter_model_root: Path,
    demucs_model_root: Path,
    resume: bool,
) -> None:
    """Run the fixed HPA-328 OaF separation pilot."""
    from src.benchmark.separation_pilot import (
        OafSeparationPilotOutcome,
        OafSeparationPilotRequest,
        run_oaf_separation_pilot,
    )

    try:
        crux_commit = _current_crux_commit()
        request = OafSeparationPilotRequest(
            reference_manifest_path=reference_manifest_path,
            timing_manifest_path=timing_manifest_path,
            subset_manifest_path=subset_manifest_path,
            oaf_run_path=oaf_run_path,
            cache_dir=cache_dir,
            output_dir=output_dir,
            spleeter_python=spleeter_python,
            demucs_python=demucs_python,
            spleeter_model_root=spleeter_model_root,
            demucs_model_root=demucs_model_root,
            resume=resume,
            crux_commit=crux_commit,
        )
    except (OSError, TypeError, ValueError, subprocess.SubprocessError):
        outcome = OafSeparationPilotOutcome(
            overall_status="failed",
            exit_code=2,
            run_id=None,
            run_path=None,
            reports_path=None,
            full_mix_reports_path=None,
            success_count=0,
            failed_count=0,
            skipped_count=0,
            quarantined_count=0,
            failure_code=None,
        )
    else:
        outcome = run_oaf_separation_pilot(request)

    payload = {
        "exit_code": outcome.exit_code,
        "failed_count": outcome.failed_count,
        "failure_code": outcome.failure_code,
        "full_mix_reports_path": (
            None if outcome.full_mix_reports_path is None else str(outcome.full_mix_reports_path)
        ),
        "quarantined_count": outcome.quarantined_count,
        "reports_path": None if outcome.reports_path is None else str(outcome.reports_path),
        "run_id": outcome.run_id,
        "run_path": None if outcome.run_path is None else str(outcome.run_path),
        "skipped_count": outcome.skipped_count,
        "status": outcome.overall_status,
        "success_count": outcome.success_count,
    }
    click.echo(canonical_json_bytes(payload).decode("utf-8"))
    if outcome.exit_code:
        ctx.exit(outcome.exit_code)


@benchmark.command("finalize-oaf-separation-pilot")
@click.option(
    "--run",
    "run_path",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="Required closed HPA-328 separation pilot run snapshot.",
)
@click.option(
    "--subset-manifest",
    "subset_manifest_path",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="Required immutable HPA-327 reviewed-subset manifest.",
)
@click.option(
    "--output-manifest",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="Requested path for the immutable HPA-396 handoff manifest.",
)
@click.option("--decision", required=True, type=str)
@click.option("--rationale", required=True, type=str)
@click.pass_context
def finalize_oaf_separation_pilot_command(
    ctx: click.Context,
    run_path: Path,
    subset_manifest_path: Path,
    output_manifest: Path,
    decision: str,
    rationale: str,
) -> None:
    """Publish one immutable HPA-396 handoff for a closed HPA-328 run."""
    from src.benchmark.separation_handoff import (
        FinalizeSeparationPilotOutcome,
        FinalizeSeparationPilotRequest,
        finalize_separation_pilot,
    )

    try:
        request = FinalizeSeparationPilotRequest(
            run_path=run_path,
            subset_manifest_path=subset_manifest_path,
            output_manifest=output_manifest,
            decision=decision,
            rationale=rationale,
        )
    except (TypeError, ValueError) as error:
        outcome = FinalizeSeparationPilotOutcome(
            exit_code=2, manifest=None, failure_reason=str(error)
        )
    else:
        outcome = finalize_separation_pilot(request)

    manifest = outcome.manifest
    exit_code = outcome.exit_code
    if exit_code == 0 and manifest is None:
        exit_code = 2
    payload = {
        "exit_code": exit_code,
        "manifest_path": None if manifest is None else str(manifest.path),
        "manifest_sha256": None if manifest is None else manifest.manifest_sha256,
        "failure_reason": outcome.failure_reason,
    }
    click.echo(canonical_json_bytes(payload).decode("utf-8"))
    if exit_code:
        ctx.exit(exit_code)


@benchmark.command("prepare-corpus")
@raw_dir_option
@run_name_option
@output_dir_option
def prepare_benchmark_corpus(raw_dir: Path, run_name: str | None, output_dir: Path | None) -> None:
    """Convert raw song folders into the parsed benchmark corpus format."""
    from src.benchmark.prepare import prepare_corpus

    result = prepare_corpus(raw_dir, resolve_benchmark_output_dir(output_dir, run_name, raw_dir))
    click.echo(
        f"Prepared {len(result.valid_items)} benchmark item(s); "
        f"skipped {len(result.invalid_items)} invalid folder(s)"
    )


@benchmark.command("validate-corpus")
@charts_dir_option
@predictions_dir_option
def validate_corpus(charts_dir: Path, predictions_dir: Path) -> None:
    """Check DTX charts and prediction MIDIs for missing files, stray files, and duplicate stems."""
    from src.benchmark.corpus import validate_score_midi_corpus

    result = validate_score_midi_corpus(charts_dir, predictions_dir)
    for error in result.errors:
        click.echo(error, err=True)
    if result.errors:
        raise click.ClickException(f"{len(result.errors)} validation error(s)")
    click.echo(f"Valid corpus: {len(result.valid_items)} chart(s)")


@benchmark.command("inspect-dtx")
@click.argument("dtx_path", type=click.Path(exists=True, path_type=Path))
def inspect_dtx(dtx_path: Path) -> None:
    """Print parsed DTX chart metadata: event count, BPM, measure changes, and lane list."""
    from crux_client.dtx_parser import parse_dtx_file

    chart = parse_dtx_file(dtx_path, chart_id=dtx_path.stem)
    lanes = sorted({event.lane_id for event in chart.events})
    click.echo(f"chart_id: {chart.chart_id}")
    click.echo(f"title: {chart.title}")
    click.echo(f"base_bpm: {chart.base_bpm}")
    click.echo(f"events: {len(chart.events)}")
    click.echo(f"bpm_events: {len(chart.bpm_events)}")
    click.echo(f"measure_length_changes: {len(chart.measure_lengths)}")
    click.echo(f"lanes: {','.join(lanes)}")


@benchmark.command("render-audio")
@song_dir_option
@click.option("--raw-dir", type=click.Path(path_type=Path), required=False)
@run_name_option
@output_dir_option
def render_audio(
    song_dir: Path | None,
    raw_dir: Path | None,
    run_name: str | None,
    output_dir: Path | None,
) -> None:
    """Render drum-only audio from a song folder or raw corpus."""
    from src.benchmark.render_audio import render_audio_corpus, render_audio_song

    if (song_dir is None) == (raw_dir is None):
        raise click.UsageError("Provide exactly one of --song-dir or --raw-dir")

    source_dir = song_dir or raw_dir
    assert source_dir is not None
    resolved_output_dir = resolve_benchmark_output_dir(output_dir, run_name, source_dir)

    if song_dir is not None:
        result = render_audio_song(song_dir, resolved_output_dir)
        if result.invalid_items and not result.valid_items:
            invalid = result.invalid_items[0]
            raise click.ClickException(
                f"{invalid.reason}: {invalid.details} (see {result.invalid_report_path})"
            )
        click.echo(f"Rendered {len(result.valid_items)} song(s) to {resolved_output_dir / 'audio'}")
        return

    result = render_audio_corpus(raw_dir, resolved_output_dir)
    if result.invalid_items:
        click.echo(f"Skipped {len(result.invalid_items)} invalid song folder(s)", err=True)
    click.echo(f"Rendered {len(result.valid_items)} song(s) to {resolved_output_dir / 'audio'}")
