import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.processes import build_spleeter_environment, run_logged_process


def test_streams_and_retains_both_outputs_on_nonzero_exit(tmp_path: Path) -> None:
    marker = tmp_path / "ack"
    code = """\
import sys
import time
from pathlib import Path

print('waiting', flush=True)
while not Path(sys.argv[1]).exists():
    time.sleep(0.01)
print('failure detail', file=sys.stderr, end='', flush=True)
raise SystemExit(7)
"""
    log = []

    def record_line(line: str) -> None:
        log.append(line)
        if line == "waiting":
            marker.touch()

    with pytest.raises(subprocess.CalledProcessError) as failure:
        run_logged_process([sys.executable, "-c", code, str(marker)], log=record_line, timeout=5)
    assert failure.value.returncode == 7
    assert failure.value.stdout == "waiting\n"
    assert failure.value.stderr == "failure detail"
    assert log == ["waiting", "failure detail"]


def test_keyboard_interrupt_reaps_the_owned_process_group() -> None:
    code = """\
import os
import signal
import subprocess
import sys
import time

child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])

def stop(signum, frame):
    child.wait()
    raise SystemExit(1)

signal.signal(signal.SIGTERM, stop)
print(f'{os.getpid()} {child.pid}', flush=True)
time.sleep(60)
"""
    pids = []

    def interrupt(line: str) -> None:
        pids.extend(map(int, line.split()))
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_logged_process([sys.executable, "-c", code], log=interrupt, timeout=5)
    assert len(pids) == 2
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_spleeter_env_uses_venv_cuda_without_mutating_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    venv = tmp_path / "spleeter"
    interpreter = venv / "bin/python"
    cuda = venv / "lib/python3.11/site-packages/nvidia/cuda_runtime/lib"
    cuda.mkdir(parents=True)
    (cuda / "libcudart.so.11.0").touch()
    monkeypatch.setenv("LD_LIBRARY_PATH", "/driver/lib")
    monkeypatch.setenv("PYTHONPATH", "/ambient/python")
    monkeypatch.setenv("HF_TOKEN", "test-marker")
    model_root = tmp_path / "models"

    environment = build_spleeter_environment(interpreter, model_root)

    assert environment["MODEL_PATH"] == str(model_root)
    assert environment["LD_LIBRARY_PATH"] == os.pathsep.join((str(cuda), "/driver/lib"))
    assert "PYTHONPATH" not in environment
    assert "HF_TOKEN" not in environment
    assert os.environ["LD_LIBRARY_PATH"] == "/driver/lib"
