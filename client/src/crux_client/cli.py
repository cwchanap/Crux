"""The single `crux` console entry point for lightweight and full installations."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path

from crux_client.contract import (
    DEFAULT_CPU_IMAGE,
    DEFAULT_DEVICE,
    DEFAULT_IMAGE,
    DEFAULT_RUNTIME,
    DEVICES,
    JobSpec,
    hash_file,
    normalize_title,
    source_suffix,
    validate_bpm,
)
from crux_client.docker import DockerProcessError, run_docker

_LEGACY_COMMANDS = frozenset({"benchmark", "convert"})


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] in _LEGACY_COMMANDS:
        if not _has_full_project():
            print(f"crux: {arguments[0]} requires the full Crux project", file=sys.stderr)
            return 2
        from src.cli.main import main as full_cli

        return full_cli.main(args=arguments, prog_name="crux") or 0

    parser = _argument_parser()
    if not arguments:
        parser.print_help(sys.stderr)
        return 2
    options = parser.parse_args(arguments)
    if options.command == "colab":
        return _run_colab_check(options)

    try:
        input_path = options.input
        source_suffix(input_path.name)
        if not input_path.is_file():
            raise ValueError(f"input audio file does not exist: {input_path}")
        source = input_path.resolve(strict=True)
        image = options.image
        if image is None:
            image = DEFAULT_CPU_IMAGE if options.device == "cpu" else DEFAULT_IMAGE
        job = JobSpec(
            source_sha256=hash_file(source),
            source_name=input_path.name,
            title=normalize_title(input_path.stem),
            bpm=options.bpm,
            image=image,
            device=options.device,
        )
        output = options.output.resolve()
        run_docker(job, source, output)
    except KeyboardInterrupt:
        print("crux: transcription cancelled", file=sys.stderr)
        return 130
    except DockerProcessError as error:
        print(f"crux: {error}", file=sys.stderr)
        return error.returncode if 1 <= error.returncode <= 255 else 1
    except (OSError, RuntimeError, ValueError) as error:
        print(f"crux: {error}", file=sys.stderr)
        return 1
    print(f"DTX package written to {output / 'package.zip'}")
    return 0


def _run_colab_check(options: argparse.Namespace) -> int:
    from crux_client.colab_check import run_checkpoint

    try:
        run_checkpoint(options.oauth_client, options.credentials)
    except KeyboardInterrupt:
        print("crux: Colab runtime check cancelled", file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError) as error:
        print(f"crux: {error}", file=sys.stderr)
        return 1
    return 0


def _has_full_project() -> bool:
    try:
        metadata.distribution("drum-transcription-api")
    except metadata.PackageNotFoundError:
        return False
    return True


def _bpm_argument(value: str) -> float:
    try:
        return validate_bpm(float(value))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a positive BPM representable in MIDI") from error


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="crux",
        description="Crux command-line tools.",
        epilog="Full project commands: benchmark, convert." if _has_full_project() else None,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    colab = commands.add_parser("colab", help="Check access to a disposable Colab runtime.")
    colab_commands = colab.add_subparsers(required=True)
    check = colab_commands.add_parser(
        "check", help="Run and release a disposable Colab T4 runtime."
    )
    check.add_argument(
        "--oauth-client", type=Path, required=True, help="Google Desktop OAuth client JSON"
    )
    check.add_argument(
        "--credentials", type=Path, help="override the local Google credential cache"
    )

    transcribe = commands.add_parser(
        "transcribe", help="Generate a playable DTX package from MP3 or M4A audio."
    )
    transcribe.add_argument("input", type=Path, help="MP3 or M4A input file")
    transcribe.add_argument(
        "--output", type=Path, required=True, help="new or empty output directory"
    )
    transcribe.add_argument(
        "--bpm", type=_bpm_argument, help="fixed chart tempo (default: estimate)"
    )
    transcribe.add_argument("--runtime", choices=(DEFAULT_RUNTIME,), default=DEFAULT_RUNTIME)
    transcribe.add_argument(
        "--device",
        choices=DEVICES,
        default=DEFAULT_DEVICE,
        help="model execution device (default: cuda)",
    )
    transcribe.add_argument(
        "--image",
        help=f"Docker image (defaults: {DEFAULT_IMAGE} for CUDA, {DEFAULT_CPU_IMAGE} for CPU)",
    )
    return parser


if __name__ == "__main__":
    sys.exit(main())
