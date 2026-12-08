"""Subprocess logging, cancellation, and Python launch environment helpers."""

from __future__ import annotations

import os
import selectors
import signal
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

TERMINATE_GRACE_SECONDS = 5.0

_PYTHON_IMPORT_VARIABLES = (
    "PYTHONCASEOK",
    "PYTHONHOME",
    "PYTHONNOUSERSITE",
    "PYTHONPATH",
    "PYTHONPLATLIBDIR",
    "PYTHONSAFEPATH",
    "PYTHONUSERBASE",
)


def isolated_python_environment() -> dict[str, str]:
    """Keep parent Python settings from altering child import discovery."""
    return {key: value for key, value in os.environ.items() if key not in _PYTHON_IMPORT_VARIABLES}


def set_spleeter_model_environment(
    environment: dict[str, str], model_root: Path, cuda_library_dirs: Sequence[Path]
) -> None:
    """Set the model root and scope the CUDA library paths to this child environment."""
    environment["MODEL_PATH"] = os.fspath(model_root)
    if cuda_library_dirs:
        library_paths = [os.fspath(path) for path in cuda_library_dirs]
        if environment.get("LD_LIBRARY_PATH"):
            library_paths.append(environment["LD_LIBRARY_PATH"])
        environment["LD_LIBRARY_PATH"] = os.pathsep.join(library_paths)


def build_spleeter_environment(interpreter: Path, model_root: Path) -> dict[str, str]:
    """Discover NVIDIA libraries in the isolated Spleeter venv, without importing TF."""
    # Keep the lexical venv path because the interpreter may link to a base installation.
    venv = interpreter.absolute().parent.parent
    cuda_dirs = sorted(
        {library.parent for library in venv.glob("lib/python*/site-packages/nvidia/*/lib/*.so*")}
    )
    environment = isolated_python_environment()
    environment.pop("HF_TOKEN", None)
    set_spleeter_model_environment(environment, model_root, cuda_dirs)
    return environment


def run_logged_process(
    argv: Sequence[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Capture both streams and optionally log lines while a POSIX child runs."""
    process = subprocess.Popen(
        argv,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        if log is None:
            stdout, stderr = process.communicate(timeout=timeout)
        else:
            stdout, stderr = _stream_output(process, log=log, timeout=timeout)
    except BaseException:
        stop_process_group(process)
        raise
    finally:
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                stream.close()
    result = subprocess.CompletedProcess(
        argv,
        process.returncode,
        stdout.decode("utf-8", "replace"),
        stderr.decode("utf-8", "replace"),
    )
    result.check_returncode()
    return result


def _stream_output(
    process: subprocess.Popen[bytes],
    *,
    log: Callable[[str], None],
    timeout: float | None,
) -> tuple[bytes, bytes]:
    deadline = time.monotonic() + timeout if timeout is not None else None
    stdout, stderr = process.stdout, process.stderr
    assert stdout is not None and stderr is not None  # Both were opened with PIPE.
    streams = {stdout: bytearray(), stderr: bytearray()}
    with selectors.DefaultSelector() as reader:
        for stream in streams:
            reader.register(stream, selectors.EVENT_READ, bytearray())
        while reader.get_map():
            remaining = max(0.0, deadline - time.monotonic()) if deadline is not None else None
            ready = reader.select(remaining)
            if not ready:
                raise subprocess.TimeoutExpired(process.args, timeout)
            for key, _ in ready:
                chunk = os.read(key.fd, 65536)
                streams[key.fileobj].extend(chunk)
                partial = key.data
                partial.extend(chunk)
                lines = partial.split(b"\n")
                partial[:] = lines.pop()
                if not chunk:
                    reader.unregister(key.fileobj)
                    if partial:
                        lines.append(partial)
                for line in lines:
                    log(line.rstrip(b"\r").decode("utf-8", "replace"))
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(process.args, timeout)
    remaining = max(0.0, deadline - time.monotonic()) if deadline is not None else None
    process.wait(timeout=remaining)
    return bytes(streams[stdout]), bytes(streams[stderr])


def stop_process_group(process: subprocess.Popen[bytes]) -> None:
    """Terminate and reap the leader, then clean up remaining group members."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except OSError:
        pass
    leader_reaped = True
    try:
        process.wait(timeout=TERMINATE_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        leader_reaped = False
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except OSError:
        pass
    if not leader_reaped:
        try:
            process.wait()
        except (OSError, subprocess.TimeoutExpired):
            pass
