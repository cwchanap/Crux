#!/bin/sh
set -eu

cd "$(dirname "$0")/../.."
runtime_root=${CRUX_RUNTIME_ROOT:-/opt/crux}
device=${1:-cuda}
export UV_PROJECT_ENVIRONMENT="$runtime_root/worker"
export UV_PYTHON_INSTALL_DIR="$runtime_root/python"
export UV_LINK_MODE=copy

case "$device" in
    cuda|cpu) ;;
    *) printf 'Transcription device must be cuda or cpu\n' >&2; exit 2 ;;
esac

requirements=$(mktemp -d)
trap 'rm -rf -- "$requirements"' EXIT
if [ "$device" = cpu ]; then
    uv export --locked --only-group transcribe --no-emit-local --no-header --no-annotate \
        > "$requirements/worker-cuda.txt"
    python3 runtime/transcribe/cpu_requirements.py worker "$requirements/worker-cuda.txt" \
        > "$requirements/worker-cpu.txt"
    uv venv --allow-existing --python 3.12.12 "$runtime_root/worker"
    uv pip sync --python "$runtime_root/worker/bin/python" --require-hashes \
        "$requirements/worker-cpu.txt"
    uv pip install --python "$runtime_root/worker/bin/python" --no-deps ./client
else
    uv sync --locked --only-group transcribe --no-editable --python 3.12.12
fi
uv pip check --python "$runtime_root/worker/bin/python"

uv python install 3.11.17 --no-bin
spleeter_python=$(uv python find --managed-python 3.11.17)
if [ ! -x "$runtime_root/spleeter/bin/python" ]; then
    "$spleeter_python" -m venv --copies --without-pip "$runtime_root/spleeter"
fi
spleeter_python="$runtime_root/spleeter/bin/python"
spleeter_lock=runtime/separators/spleeter/requirements.lock
if [ "$device" = cpu ]; then
    python3 runtime/transcribe/cpu_requirements.py spleeter "$spleeter_lock" \
        > "$requirements/spleeter-cpu.txt"
    spleeter_lock="$requirements/spleeter-cpu.txt"
fi
uv pip sync --python "$spleeter_python" --require-hashes --only-binary :all: "$spleeter_lock"
if [ "$device" = cpu ]; then
    # The Spleeter wheel names the tensorflow distribution. The pinned
    # tensorflow-cpu wheel provides the same import and version.
    check_status=0
    check_report=$(uv --no-config --color never pip check --python "$spleeter_python" 2>&1) || check_status=$?
    printf '%s\n' "$check_report"
    expected=$(cat <<'EOF'
Found 1 incompatibility
The package `spleeter` requires `tensorflow==2.12.1`, but it's not installed
EOF
    )
    test "$check_status" = 1
    test "$(printf '%s\n' "$check_report" | tail -n 2)" = "$expected"
    "$spleeter_python" -c 'from importlib.metadata import version; import tensorflow as tf; assert tf.__version__ == version("tensorflow-cpu") == "2.12.1"'
else
    uv pip check --python "$spleeter_python"
fi
