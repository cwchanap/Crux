#!/bin/sh
set -eu

cd "$(dirname "$0")/../.."
runtime_root=${CRUX_RUNTIME_ROOT:-/opt/crux}
export UV_PROJECT_ENVIRONMENT="$runtime_root/worker"
export UV_PYTHON_INSTALL_DIR="$runtime_root/python"
export UV_LINK_MODE=copy

# The batch worker and Spleeter need different Python and CUDA environments.
uv sync --locked --only-group transcribe --no-editable --python 3.12.12
uv pip check --python "$runtime_root/worker/bin/python"

uv python install 3.11.17 --no-bin
spleeter_python=$(uv python find --managed-python 3.11.17)
if [ ! -x "$runtime_root/spleeter/bin/python" ]; then
    "$spleeter_python" -m venv --copies --without-pip "$runtime_root/spleeter"
fi
uv pip sync --python "$runtime_root/spleeter/bin/python" --require-hashes --only-binary :all: \
    runtime/separators/spleeter/requirements.lock
uv pip check --python "$runtime_root/spleeter/bin/python"
