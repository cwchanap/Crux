"""Verify model caches and the selected device for the batch worker."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from src.audio_io import SAMPLE_RATE
from src.benchmark.checkpoint_acquisition import (
    CheckpointAcquisitionError,
    prepare_muscriptor_checkpoint,
)
from src.benchmark.muscriptor_model import (
    DEFAULT_MODEL_LOCK_PATH,
    MuscriptorModelLock,
    load_muscriptor_model_lock,
)
from src.benchmark.separators import (
    SPLEETER_SEPARATOR_ID,
    SeparatorExecutionError,
    SeparatorModelFile,
    inventory_separator_model_root,
)
from src.processes import (
    build_spleeter_environment,
    isolated_python_environment,
    run_logged_process,
)

_ROOT = Path(__file__).resolve().parents[2]
_SPLEETER_MANIFEST = _ROOT / "runtime/separators/spleeter/checkpoint.json"
_SPLEETER_SCRIPT = Path(__file__).with_name("spleeter_worker.py")
_DEVICE_TIMEOUT = 120.0
_TORCH_PROBE = """
import sys

import torch

device = sys.argv[1]
if device == 'cuda' and not torch.cuda.is_available():
    raise SystemExit('MuScriptor PyTorch cannot see an NVIDIA GPU.')
x = torch.ones((2, 2), device=device, dtype=torch.float32)
output = x @ x
if output.device.type != device or output[0, 0].item() != 2.0:
    raise SystemExit(f'MuScriptor PyTorch {device.upper()} computation failed.')
if device == 'cuda':
    label = f'CUDA {torch.version.cuda} verified on {torch.cuda.get_device_name()}'
else:
    label = 'CPU verified'
print(f'MuScriptor PyTorch {torch.__version__} {label}')
"""


class RuntimePreflightError(RuntimeError):
    """A runtime prerequisite or isolated separator command failed."""


@dataclass(frozen=True)
class PreparedRuntime:
    """Verified models and the isolated Spleeter subprocess launch settings."""

    checkpoint_path: Path
    muscriptor_lock: MuscriptorModelLock
    muscriptor_model: dict[str, object]
    spleeter_model: dict[str, object]
    spleeter_python: Path
    spleeter_environment: dict[str, str] = field(repr=False)
    log: Callable[[str], None] | None = field(repr=False)

    def separate(self, decoded_mix: Path, stem_dir: Path, duration_seconds: float) -> Path:
        """Run four-stem inference across the entire decoded 44.1 kHz mix."""
        # Spleeter's FFmpeg adapter serializes duration to microseconds. Give it
        # one extra sample of time so rounding cannot cut off the final frame.
        duration_limit = duration_seconds + 1.0 / SAMPLE_RATE
        _run_checked(
            [
                str(self.spleeter_python),
                "-I",
                "-u",
                str(_SPLEETER_SCRIPT),
                "separate",
                str(self.spleeter_model["model_id"]),
                str(decoded_mix),
                str(stem_dir),
                str(duration_limit),
            ],
            env=self.spleeter_environment,
            log=self.log,
            action="Spleeter four-stem separation",
        )
        return stem_dir / "drums.wav"


def prepare_runtime(
    *,
    model_cache: Path,
    spleeter_python: Path,
    device: str = "cuda",
    log: Callable[[str], None] | None = None,
) -> PreparedRuntime:
    """Fail early on missing credentials, verify caches, then probe the selected device."""
    if device not in ("cuda", "cpu"):
        raise ValueError("Transcription device must be cuda or cpu")
    model_cache = model_cache.absolute()
    # Preserve the path through the venv instead of resolving its Python symlink.
    spleeter_python = spleeter_python.absolute()
    lock = load_muscriptor_model_lock(_ROOT / DEFAULT_MODEL_LOCK_PATH)
    if lock.device != device:
        # Preserve the pinned checkpoint and settings while selecting the job's device.
        lock = replace(lock, device=device)
    manifest_bytes = _SPLEETER_MANIFEST.read_bytes()
    manifest = json.loads(manifest_bytes)
    expected_spleeter = tuple(SeparatorModelFile(**item) for item in manifest["model_files"])
    spleeter_root = model_cache / "spleeter"
    checkpoint_path = model_cache / "muscriptor"

    model_cache.mkdir(parents=True, exist_ok=True)
    # Spleeter's provider leaves a partial directory on a failed download.
    # Serialize preflight across workers sharing one cache and publish only
    # after inventory verification. The OS drops the lock on cancellation.
    with (model_cache / ".preflight.lock").open("a", encoding="utf-8") as cache_lock:
        fcntl.flock(cache_lock, fcntl.LOCK_EX)
        missing_spleeter = not _spleeter_cache_exists(spleeter_root)
        if not missing_spleeter:
            _verify_spleeter_cache(spleeter_root, expected_spleeter)
        missing_muscriptor = not all(
            (checkpoint_path / filename).exists()
            for filename in (lock.checkpoint_filename, lock.checkpoint_config_filename)
        )
        if (missing_muscriptor or missing_spleeter) and not os.environ.get("HF_TOKEN", "").strip():
            missing = [
                name
                for name, absent in (
                    ("MuScriptor", missing_muscriptor),
                    ("Spleeter", missing_spleeter),
                )
                if absent
            ]
            raise RuntimePreflightError(
                f"Missing {' and '.join(missing)} checkpoint cache components. Set HF_TOKEN "
                f"with access to https://huggingface.co/{lock.checkpoint_repo_id}, "
                "or supply verified caches for both models."
            )

        if not missing_muscriptor:
            _prepare_muscriptor(lock, checkpoint_path, download=False)

        environment = _make_spleeter_environment(spleeter_python, spleeter_root, manifest, device)
        _verify_device(spleeter_python, environment, device, log=log)
        if missing_muscriptor:
            _prepare_muscriptor(lock, checkpoint_path, download=True)
        if missing_spleeter:
            with tempfile.TemporaryDirectory(prefix=".spleeter-", dir=model_cache) as staging:
                staged_root = Path(staging)
                _get_spleeter_checkpoint(
                    spleeter_python, {**environment, "MODEL_PATH": str(staged_root)}, log=log
                )
                # The official release includes this macOS metadata sidecar. Remove it
                # only from a fresh extraction and verify every remaining entry as usual.
                sidecar = staged_root / "4stems" / "._checkpoint"
                if (
                    not sidecar.parent.is_symlink()
                    and not sidecar.is_symlink()
                    and sidecar.is_file()
                ):
                    sidecar.unlink()
                _verify_spleeter_cache(staged_root, expected_spleeter, repair_path=spleeter_root)
                os.replace(staged_root, spleeter_root)
        else:
            _get_spleeter_checkpoint(spleeter_python, environment, log=log)

    return PreparedRuntime(
        checkpoint_path=checkpoint_path,
        muscriptor_lock=lock,
        muscriptor_model={
            "model_id": lock.model_id,
            "variant": lock.checkpoint_variant,
            "package_version": lock.package_version,
            "upstream_source_commit": lock.upstream_source_commit,
            "checkpoint_repo_id": lock.checkpoint_repo_id,
            "checkpoint_revision": lock.checkpoint_revision,
            "checkpoint_sha256": lock.checkpoint_sha256,
            "checkpoint_config_sha256": lock.checkpoint_config_sha256,
            "device": lock.device,
            "dtype": lock.dtype,
        },
        spleeter_model={
            **manifest,
            "checkpoint_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "device": device,
        },
        spleeter_python=spleeter_python,
        spleeter_environment=environment,
        log=log,
    )


def _spleeter_cache_exists(root: Path) -> bool:
    # A precreated empty cache root still allows acquisition. An existing
    # 4stems directory, even if empty, is an inventory mismatch.
    return root.is_symlink() or (root.exists() and (not root.is_dir() or any(root.iterdir())))


def _verify_spleeter_cache(
    root: Path, expected: tuple[SeparatorModelFile, ...], *, repair_path: Path | None = None
) -> None:
    try:
        if inventory_separator_model_root(SPLEETER_SEPARATOR_ID, root) == expected:
            return
    except SeparatorExecutionError:
        pass
    raise RuntimePreflightError(
        f"Spleeter checkpoint inventory is incomplete or mismatched. Move the {repair_path or root} "
        "cache directory aside before retrying with HF_TOKEN to acquire both verified models."
    )


def _prepare_muscriptor(
    lock: MuscriptorModelLock, checkpoint_path: Path, *, download: bool
) -> None:
    try:
        prepare_muscriptor_checkpoint(lock, checkpoint_path, download=download)
    except CheckpointAcquisitionError as error:
        raise RuntimePreflightError(
            f"{error}. Verify the checkpoint cache at {checkpoint_path} and your Hugging Face access."
        ) from None


def _make_spleeter_environment(
    python: Path, model_root: Path, manifest: dict[str, object], device: str
) -> dict[str, str]:
    if device == "cpu":
        environment = isolated_python_environment()
        environment.pop("HF_TOKEN", None)
        environment.update(MODEL_PATH=str(model_root), CUDA_VISIBLE_DEVICES="-1")
    else:
        environment = build_spleeter_environment(python, model_root)
    environment.update(
        GITHUB_HOST="https://github.com",
        GITHUB_REPOSITORY="deezer/spleeter",
        GITHUB_RELEASE=str(manifest["model_release"]),
        SPLEETER_PACKAGE_VERSION=str(manifest["package_version"]),
        SPLEETER_DEVICE=device,
    )
    return environment


def _verify_device(
    spleeter_python: Path,
    spleeter_environment: dict[str, str],
    device: str,
    *,
    log: Callable[[str], None] | None,
) -> None:
    torch_environment = isolated_python_environment()
    torch_environment.pop("HF_TOKEN", None)
    if device == "cpu":
        torch_environment["CUDA_VISIBLE_DEVICES"] = "-1"
    try:
        _run_checked(
            [sys.executable, "-I", "-u", "-c", _TORCH_PROBE, device],
            env=torch_environment,
            log=log,
            action=f"MuScriptor PyTorch {device.upper()} preflight",
            timeout=_DEVICE_TIMEOUT,
        )
        _run_checked(
            [str(spleeter_python), "-I", "-u", str(_SPLEETER_SCRIPT), "probe"],
            env=spleeter_environment,
            log=log,
            action=f"Spleeter TensorFlow {device.upper()} preflight",
            timeout=_DEVICE_TIMEOUT,
        )
    except RuntimePreflightError as error:
        if device == "cuda":
            raise RuntimePreflightError(
                f"{error} Check the NVIDIA driver, Container Toolkit and GPU passthrough."
            ) from None
        raise


def _get_spleeter_checkpoint(
    spleeter_python: Path, environment: dict[str, str], *, log: Callable[[str], None] | None
) -> None:
    _run_checked(
        [str(spleeter_python), "-I", "-u", str(_SPLEETER_SCRIPT), "checkpoint"],
        env=environment,
        log=log,
        action="Spleeter checkpoint preparation",
    )


def _run_checked(
    argv: list[str],
    *,
    env: dict[str, str],
    log: Callable[[str], None] | None,
    action: str,
    timeout: float | None = None,
) -> None:
    try:
        run_logged_process(argv, env=env, log=log, timeout=timeout)
    except subprocess.CalledProcessError as error:
        raise RuntimePreflightError(
            f"{action} failed with exit status {error.returncode}."
        ) from None
    except subprocess.TimeoutExpired:
        raise RuntimePreflightError(f"{action} timed out.") from None
    except OSError:
        raise RuntimePreflightError(f"{action} could not start.") from None
