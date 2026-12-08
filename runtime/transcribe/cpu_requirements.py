"""Derive Linux amd64 CPU requirements using the committed runtime pins."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_PACKAGE_START = re.compile(r"(?m)^(?=[a-zA-Z0-9][a-zA-Z0-9._-]*==)")
_PYTORCH_WHEELS = "https://download-r2.pytorch.org/whl/cpu"
_REPLACEMENTS = {
    "spleeter": {
        "tensorflow": (
            "2.12.1",
            "tensorflow-cpu==2.12.1",
            # PyPI CPython 3.11 manylinux x86-64 wheel.
            "7ffb595707a8fb376deaddc768784c7a0242b16cbc6e06393b1733b2ce19f855",
        ),
    },
    "worker": {
        "torch": (
            "2.2.2",
            f"torch @ {_PYTORCH_WHEELS}/torch-2.2.2%2Bcpu-cp312-cp312-linux_x86_64.whl",
            "431a747b5a880cf8e1fb6d58db6bfafa6768cbec76517d046854537c03323edf",
        ),
        "torchaudio": (
            "2.2.2",
            f"torchaudio @ {_PYTORCH_WHEELS}/torchaudio-2.2.2%2Bcpu-cp312-cp312-linux_x86_64.whl",
            "6adffc55d7a42e5dab86c23f1a2287529a073160e5cc241269e467561a7513ee",
        ),
    },
}


def render_cpu_requirements(cuda_requirements: str, runtime: str) -> str:
    """Preserve shared pins and substitute the framework wheels for CPU."""
    replacements = _REPLACEMENTS[runtime].copy()
    preamble, *entries = _PACKAGE_START.split(cuda_requirements)
    selected = [preamble]
    for entry in entries:
        name, specifier = entry.split("==", 1)
        if name.startswith("nvidia-") or name == "triton":
            continue
        if name in _REPLACEMENTS[runtime]:
            replacement = replacements.pop(name, None)
            if replacement is None or specifier.split()[0].rstrip(";") != replacement[0]:
                raise ValueError(f"Update the pinned CPU wheel to match the {name} lock")
            _, requirement, sha256 = replacement
            entry = f"{requirement} --hash=sha256:{sha256}\n"
        selected.append(entry)
    if replacements:
        raise ValueError(f"Missing framework locks for {', '.join(replacements)}")
    return "".join(selected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", choices=_REPLACEMENTS)
    parser.add_argument("lock", type=Path)
    args = parser.parse_args()
    try:
        sys.stdout.write(
            render_cpu_requirements(args.lock.read_text(encoding="utf-8"), args.runtime)
        )
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
