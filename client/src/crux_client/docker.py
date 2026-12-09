"""Run one transcription in the local Docker daemon."""

from __future__ import annotations

import csv
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from crux_client.contract import RUN_ARTIFACTS, JobSpec, is_sha256, source_suffix
from crux_client.validation import validate_package

_DOCKER = ("docker",)
_OWNER_LABEL = "org.crux.transcribe.job"
_STOP_SECONDS = 8


class DockerProcessError(RuntimeError):
    def __init__(self, stage: str, returncode: int) -> None:
        super().__init__(f"Docker {stage} exited with status {returncode}")
        self.returncode = returncode


def run_docker(job: JobSpec, source: Path, output: Path) -> None:
    staging = _reserve_output(output)
    try:
        try:
            docker = (*_DOCKER, "--host", _require_local_docker())
            cache = _cache_directory()
            cache.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="crux-job-") as temporary:
                spec = Path(temporary) / "spec.json"
                job.write(spec)
                _run_container(job, source, staging, cache, spec, docker=docker)
            validate_package(staging, job=job)
            _publish(staging, output, RUN_ARTIFACTS)
        except (OSError, RuntimeError, ValueError, KeyboardInterrupt) as error:
            _publish_failure_evidence(staging, output, error)
            raise
    finally:
        shutil.rmtree(staging)


def _reserve_output(output: Path) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"output directory must be empty: {output}")
    staging = output / ".crux-work"
    try:
        staging.mkdir()
    except FileExistsError as error:
        raise ValueError(f"output directory is already in use: {output}") from error
    return staging


def _publish(staging: Path, output: Path, names: tuple[str, ...]) -> None:
    if set(output.iterdir()) != {staging}:
        raise ValueError(f"output directory changed during transcription: {output}")
    candidates: dict[str, os.stat_result] = {}
    try:
        for name in names:
            source = staging / name
            # Ctrl-C can arrive after the system call returns but before Python
            # resumes. Record the identity before the destination can appear.
            candidates[name] = source.lstat()
            try:
                _publish_file(source, output / name)
            except FileExistsError:
                del candidates[name]
                raise
    except (OSError, KeyboardInterrupt):
        if candidates:
            try:
                _rollback_publication(staging, output, candidates)
            except OSError as error:
                print(f"crux: could not complete publication rollback: {error}", file=sys.stderr)
        raise


def _rollback_publication(
    staging: Path, output: Path, candidates: dict[str, os.stat_result]
) -> None:
    recovered = Path(tempfile.mkdtemp(prefix="crux-rollback-", dir=output))
    for name, identity in reversed(candidates.items()):
        destination = output / name
        captured = recovered / name
        try:
            if not os.path.samestat(identity, destination.lstat()):
                continue
            # Check the entry actually moved before disposing of it. A later
            # writer can replace the public path even after the first check.
            destination.rename(captured)
        except FileNotFoundError:
            continue
        except OSError as error:
            print(f"crux: could not roll back {destination}: {error}", file=sys.stderr)
            continue
        try:
            if not os.path.samestat(identity, captured.lstat()):
                _publish_file(captured, destination)
                captured.unlink(missing_ok=True)
            elif os.name == "nt":
                captured.rename(staging / name)
            else:
                captured.unlink()
        except OSError as error:
            print(f"crux: preserved {destination.name} at {captured}: {error}", file=sys.stderr)
    if not any(recovered.iterdir()):
        recovered.rmdir()


def _publish_file(source: Path, destination: Path) -> None:
    if os.name == "nt":
        # Windows rename fails atomically if the destination exists.
        source.rename(destination)
    else:
        # POSIX rename replaces existing files. Exclusive linking publishes the
        # complete file and keeps the staged original available for rollback.
        os.link(source, destination, follow_symlinks=False)


def _publish_failure_evidence(staging: Path, output: Path, error: BaseException) -> None:
    evidence = []
    report_path = staging / "run.json"
    if report_path.is_file() and not report_path.is_symlink():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(report, dict):
                if report.get("status") not in ("failed", "cancelled"):
                    cancelled = isinstance(error, KeyboardInterrupt)
                    report["client"] = {
                        "worker_status": report.get("status"),
                        "error": "transcription cancelled" if cancelled else str(error),
                    }
                    report["status"] = "cancelled" if cancelled else "failed"
                    report_path.write_text(
                        json.dumps(report, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
                    )
                evidence.append(report_path.name)
        except (OSError, ValueError) as report_error:
            print(f"crux: could not preserve run report: {report_error}", file=sys.stderr)
    log_path = staging / "pipeline.log"
    if log_path.is_file() and not log_path.is_symlink():
        evidence.append(log_path.name)
    if evidence:
        try:
            _publish(staging, output, tuple(evidence))
        except (OSError, ValueError):
            diagnostics = None
            try:
                diagnostics = Path(tempfile.mkdtemp(prefix="crux-diagnostics-", dir=output))
                for name in evidence:
                    with (
                        (staging / name).open("rb") as source,
                        (diagnostics / name).open("xb") as target,
                    ):
                        shutil.copyfileobj(source, target)
            except OSError as publish_error:
                details = f" in {diagnostics}" if diagnostics is not None else ""
                print(
                    f"crux: could not preserve all run diagnostics{details}: {publish_error}",
                    file=sys.stderr,
                )
            else:
                print(f"crux: run diagnostics written to {diagnostics}", file=sys.stderr)


def _cache_directory() -> Path:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
    else:
        base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return (Path(base) / "crux").resolve()


def _require_local_docker() -> str:
    endpoint = None if os.environ.get("DOCKER_CONTEXT") else os.environ.get("DOCKER_HOST")
    if not endpoint:
        endpoint = _capture_docker(
            "context", "inspect", "--format", '{{(index .Endpoints "docker").Host}}'
        )
    if not endpoint.startswith(("unix://", "npipe://")):
        raise ValueError(
            "transcription requires a local Docker daemon over a Unix socket or named pipe"
        )
    return endpoint


def _capture_docker(*args: str, docker: tuple[str, ...] = _DOCKER) -> str:
    result = subprocess.run(
        [*docker, *args], check=False, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True
    )
    if result.returncode:
        raise DockerProcessError(args[0], result.returncode)
    return result.stdout.strip()


def _bind(source: Path, target: str, *, read_only: bool = False) -> str:
    fields = ["type=bind", f"source={source.resolve()}", f"target={target}"]
    if read_only:
        fields.append("readonly")
    stream = io.StringIO(newline="")
    csv.writer(stream).writerow(fields)
    return stream.getvalue().removesuffix("\r\n")


def _create_args(
    job: JobSpec, source: Path, staging: Path, cache: Path, spec: Path, owner: str
) -> list[str]:
    input_path = "/job/input" + source_suffix(job.source_name)
    args = [
        "create",
        "--name",
        f"crux-transcribe-{owner}",
        "--label",
        f"{_OWNER_LABEL}={owner}",
        "--platform",
        "linux/amd64",
        "--init",
        "--env",
        "HOME=/tmp/crux-home",
        "--env",
        "NUMBA_CACHE_DIR=/cache/numba",
        "--env",
        "HF_HOME=/tmp/crux-home/huggingface",
        "--mount",
        _bind(source, input_path, read_only=True),
        "--mount",
        _bind(spec, "/job/spec.json", read_only=True),
        "--mount",
        _bind(staging, "/output"),
        "--mount",
        _bind(cache, "/cache"),
    ]
    if job.device == "cuda":
        args.extend(("--gpus", "all"))
    if sys.platform.startswith("linux"):
        args.extend(("--user", f"{os.getuid()}:{os.getgid()}"))
    if "HF_TOKEN" in os.environ:
        args.extend(("--env", "HF_TOKEN"))
    return [
        *args,
        job.image,
        "--job",
        "/job/spec.json",
        "--input",
        input_path,
        "--output",
        "/output",
        "--model-cache",
        "/cache/models",
    ]


def _run_container(
    job: JobSpec, source: Path, staging: Path, cache: Path, spec: Path, *, docker: tuple[str, ...]
) -> None:
    owner = uuid.uuid4().hex
    container_id = None
    removed = False
    try:
        container_id = _capture_docker(
            *_create_args(job, source, staging, cache, spec, owner), docker=docker
        )
        if not is_sha256(container_id):
            container_id = None
            raise ValueError("Docker did not return a valid container ID")
        _attach(container_id, docker=docker)
    except KeyboardInterrupt:
        if container_id is None:
            container_id = _find_owned_container(owner, docker=docker)
        raise
    except (DockerProcessError, ValueError):
        if container_id is None:
            container_id = _find_owned_container(owner, docker=docker)
        raise
    finally:
        if container_id is not None:
            removed = _cleanup_docker("rm", "--force", container_id, docker=docker)
    if not removed:
        raise RuntimeError("Docker could not remove the transcription container")


def _attach(container_id: str, *, docker: tuple[str, ...]) -> None:
    with subprocess.Popen(
        [*docker, "start", "--attach", container_id],
        stdin=subprocess.DEVNULL,
        start_new_session=os.name == "posix",
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    ) as process:
        try:
            returncode = process.wait()
        except KeyboardInterrupt:
            _cleanup_docker("stop", "--time", str(_STOP_SECONDS), container_id, docker=docker)
            if process.poll() is None:
                process.terminate()
            raise
    if returncode:
        raise DockerProcessError("worker", returncode)


def _find_owned_container(owner: str, *, docker: tuple[str, ...]) -> str | None:
    name = f"crux-transcribe-{owner}"
    template = '{{.Id}} {{index .Config.Labels "' + _OWNER_LABEL + '"}}'
    result = _run_cleanup(
        "inspect", "--type", "container", "--format", template, name, docker=docker
    )
    if result is not None and result.returncode == 0:
        container_id, _, actual_owner = result.stdout.strip().partition(" ")
        if actual_owner == owner and is_sha256(container_id):
            return container_id
    return None


def _cleanup_docker(*args: str, docker: tuple[str, ...]) -> bool:
    result = _run_cleanup(*args, docker=docker)
    if result is not None and result.returncode == 0:
        return True
    print(f"crux: Docker {args[0]} failed for container {args[-1]}", file=sys.stderr)
    return False


def _run_cleanup(*args: str, docker: tuple[str, ...]) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            [*docker, *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=_STOP_SECONDS + 5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
