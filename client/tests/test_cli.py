from __future__ import annotations

import csv
import importlib
import json
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

import pytest
from crux_client import cli, docker
from crux_client.contract import (
    DEFAULT_CPU_IMAGE,
    DEFAULT_IMAGE,
    RUN_ARTIFACTS,
    JobSpec,
    hash_file,
    normalize_title,
)


def test_cli_help_in_an_isolated_interpreter() -> None:
    code = (
        "import sys; from crux_client.cli import main; "
        "assert not {'src', 'click', 'torch', 'tensorflow'} & set(sys.modules); "
        "main(['transcribe', '--help'])"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], check=True, capture_output=True, text=True
    )
    assert "--output" in result.stdout
    assert "--runtime {docker}" in result.stdout


def test_transcribe_passes_the_job_with_original_source_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / " My Song (live); piano.M4A"
    source.write_bytes(b"audio")
    output = tmp_path / "new output"
    jobs = []

    def record(job: JobSpec, actual_source: Path, actual_output: Path) -> None:
        assert actual_source == source.resolve()
        assert actual_output == output.resolve()
        jobs.append(job)

    monkeypatch.setattr(cli, "run_docker", record)
    assert cli.main(["transcribe", str(source), "--output", str(output), "--bpm", "42"]) == 0
    assert jobs == [
        JobSpec(hash_file(source), source.name, "My Song (live); piano", 42, DEFAULT_IMAGE)
    ]
    spec = tmp_path / "spec.json"
    jobs[0].write(spec)
    assert b"\r\n" not in spec.read_bytes()
    assert JobSpec.read(spec) == jobs[0]
    legacy_spec = jobs[0].to_dict()
    del legacy_spec["device"]
    assert JobSpec.from_dict(legacy_spec) == jobs[0]


def test_cpu_transcription_uses_cpu_image_without_gpu_request(tmp_path, monkeypatch) -> None:
    source = tmp_path / "song.mp3"
    source.write_bytes(b"audio")
    jobs = []
    monkeypatch.setattr(cli, "run_docker", lambda job, *_: jobs.append(job))
    assert (
        cli.main(["transcribe", str(source), "--output", str(tmp_path / "out"), "--device", "cpu"])
        == 0
    )
    job = jobs[0]
    assert (job.device, job.image) == ("cpu", DEFAULT_CPU_IMAGE)
    args = docker._create_args(job, source, tmp_path, tmp_path, tmp_path / "spec", "a" * 32)
    assert "--gpus" not in args


def test_nonempty_output_and_unsupported_source_are_rejected_before_docker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unexpected_docker() -> None:
        pytest.fail("Docker must not be consulted")

    monkeypatch.setattr(docker, "_require_local_docker", unexpected_docker)
    output = tmp_path / "output"
    output.mkdir()
    (output / "keep.txt").touch()
    source = tmp_path / "song.wav"
    source.touch()
    assert cli.main(["transcribe", str(source), "--output", str(output)]) == 1
    assert "expected .mp3 or .m4a" in capsys.readouterr().err
    source = source.rename(source.with_suffix(".mp3"))
    assert cli.main(["transcribe", str(source), "--output", str(output)]) == 1
    assert "must be empty" in capsys.readouterr().err
    assert sorted(path.name for path in output.iterdir()) == ["keep.txt"]


@pytest.mark.parametrize("bpm", ["nan", "inf", "-1", "0", "1", "60000001"])
def test_cli_rejects_invalid_midi_tempo(bpm: str) -> None:
    with pytest.raises(SystemExit) as caught:
        cli.main(["transcribe", "audio.mp3", "--output", "out", "--bpm", bpm])
    assert caught.value.code == 2


@pytest.mark.parametrize(
    ("given", "expected"),
    [("\r\n\x1f\x85", "Untitled"), ("  A:\u2028B\tC; '🎵'  ", "A: B C; '🎵'")],
)
def test_normalize_title(given: str, expected: str) -> None:
    assert normalize_title(given) == expected


def test_bind_arguments_and_token_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "audio, name.mp3"
    job = JobSpec("a" * 64, source.name, source.stem, None, DEFAULT_IMAGE)
    monkeypatch.setenv("HF_TOKEN", "secret-value")
    args = docker._create_args(job, source, tmp_path, tmp_path, tmp_path / "spec", "a" * 32)
    assert args[args.index("--gpus") + 1] == "all"
    mount = args[args.index("--mount") + 1]
    assert next(csv.reader([mount])) == [
        "type=bind",
        f"source={source.resolve()}",
        "target=/job/input.mp3",
        "readonly",
    ]
    assert args[args.index("HF_TOKEN") - 1] == "--env"
    assert "secret-value" not in " ".join(args)
    if sys.platform.startswith("linux"):
        assert "--user" in args
    monkeypatch.delenv("HF_TOKEN")
    assert "HF_TOKEN" not in docker._create_args(
        job, source, tmp_path, tmp_path, tmp_path / "spec", "a" * 32
    )


@pytest.fixture
def docker_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[JobSpec, Path, Path]:
    source = tmp_path / "song.mp3"
    output = tmp_path / "out"
    job = JobSpec("a" * 64, source.name, source.stem, None, DEFAULT_CPU_IMAGE, device="cpu")

    def worker(_job, _source, staging, _cache, _spec, *, docker):
        assert docker == ("docker", "--host", "unix:///test-docker.sock")
        for name in RUN_ARTIFACTS:
            contents = '{"status":"success"}' if name == "run.json" else f"worker {name}"
            (staging / name).write_text(contents, encoding="utf-8")

    monkeypatch.setattr(docker, "_require_local_docker", lambda: "unix:///test-docker.sock")
    monkeypatch.setattr(docker, "_cache_directory", lambda: tmp_path / "cache")
    monkeypatch.setattr(docker, "_run_container", worker)
    monkeypatch.setattr(docker, "validate_package", lambda *_args, **_kwargs: None)
    return job, source, output


def test_docker_publish_preserves_racing_writers_and_keeps_diagnostics(
    docker_publication: tuple[JobSpec, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    job, source, output = docker_publication
    publish = docker._publish_file

    def publish_with_competing_writer(staged: Path, destination: Path) -> None:
        if destination.name == "run.json":
            chart = destination.with_name("chart.dtx")
            (output.parent / "other-chart").write_text("external replacement", encoding="utf-8")
            (output.parent / "other-chart").replace(chart)
            destination.write_text("external report", encoding="utf-8")
        publish(staged, destination)

    monkeypatch.setattr(docker, "_publish_file", publish_with_competing_writer)
    with pytest.raises(FileExistsError):
        docker.run_docker(job, source, output)

    assert (output / "run.json").read_text(encoding="utf-8") == "external report"
    assert (output / "chart.dtx").read_text(encoding="utf-8") == "external replacement"
    (diagnostics,) = output.glob("crux-diagnostics-*")
    assert {path.name for path in output.iterdir()} == {"run.json", "chart.dtx", diagnostics.name}
    assert json.loads((diagnostics / "run.json").read_bytes())["status"] == "failed"
    assert (diagnostics / "pipeline.log").read_text(encoding="utf-8") == "worker pipeline.log"


def test_docker_publish_rolls_back_an_interrupt_after_creating_a_destination(
    docker_publication: tuple[JobSpec, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    job, source, output = docker_publication
    publish = docker._publish_file

    def publish_with_interrupt(staged: Path, destination: Path) -> None:
        publish(staged, destination)
        if destination.name == "drums.mid":
            raise KeyboardInterrupt

    monkeypatch.setattr(docker, "_publish_file", publish_with_interrupt)
    with pytest.raises(KeyboardInterrupt):
        docker.run_docker(job, source, output)

    assert {path.name for path in output.iterdir()} == {"run.json", "pipeline.log"}
    assert json.loads((output / "run.json").read_bytes())["status"] == "cancelled"
    assert (output / "pipeline.log").read_text(encoding="utf-8") == "worker pipeline.log"


def test_docker_rollback_preserves_replacement_after_identity_check(
    docker_publication: tuple[JobSpec, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    job, source, output = docker_publication
    publish = docker._publish_file
    rename = Path.rename
    replacement = output.parent / "replacement"
    replacement.write_text("external chart", encoding="utf-8")

    def publish_with_interrupt(staged, destination):
        publish(staged, destination)
        if destination.name == "drums.mid":
            raise KeyboardInterrupt

    def replace_during_rollback(path, target):
        if path == output / "chart.dtx" and target.parent.name.startswith("crux-rollback-"):
            replacement.replace(path)
        return rename(path, target)

    monkeypatch.setattr(docker, "_publish_file", publish_with_interrupt)
    monkeypatch.setattr(Path, "rename", replace_during_rollback)
    with pytest.raises(KeyboardInterrupt):
        docker.run_docker(job, source, output)

    assert (output / "chart.dtx").read_text(encoding="utf-8") == "external chart"
    (diagnostics,) = output.glob("crux-diagnostics-*")
    assert json.loads((diagnostics / "run.json").read_bytes())["status"] == "cancelled"
    assert {path.name for path in output.iterdir()} == {"chart.dtx", diagnostics.name}


def test_docker_host_takes_precedence_over_context(monkeypatch):
    monkeypatch.setenv("DOCKER_CONTEXT", "alternate")
    monkeypatch.setenv("DOCKER_HOST", "unix:///configured.sock")

    def unexpected_context(*args, **kwargs):
        pytest.fail("An explicit DOCKER_HOST does not require context inspection")

    monkeypatch.setattr(docker, "_capture_docker", unexpected_context)
    assert docker._require_local_docker() == "unix:///configured.sock"


@pytest.mark.parametrize(
    "outcome", ["success", "interrupt", "worker-error", "invalid-create", "unowned", "remove-error"]
)
def test_docker_pins_endpoint_through_creation_and_cleanup(tmp_path, monkeypatch, outcome):
    source = tmp_path / "song.mp3"
    output = tmp_path / "out"
    job = JobSpec("a" * 64, source.name, source.stem, None, DEFAULT_CPU_IMAGE, device="cpu")
    staging = output / ".crux-work"
    monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    calls = []
    endpoint = "unix:///first.sock"
    owner = None

    def run(args, **kwargs):
        nonlocal owner
        calls.append(args)
        if args[1] == "context":
            result = endpoint
        elif args[3] == "create":
            monkeypatch.setenv("DOCKER_CONTEXT", "different")
            owner = args[args.index("--label") + 1].split("=")[-1]
            result = "invalid id" if outcome in ("invalid-create", "unowned") else "a" * 64
        elif args[3] == "inspect":
            result = f"{'a' * 64} {owner if outcome == 'invalid-create' else 'unowned'}"
        else:
            result = ""
        status = int(args[1] != "context" and args[3] == "rm" and outcome == "remove-error")
        return subprocess.CompletedProcess(args, status, result)

    class Process:
        def __init__(self, args, **kwargs):
            calls.append(args)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def wait(self):
            if outcome == "interrupt":
                raise KeyboardInterrupt
            return 17 if outcome == "worker-error" else 0

        def poll(self):
            return 0

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "Popen", Process)
    pinned = docker._require_local_docker()
    outcomes = {
        "success": (None, ["create", "start", "rm"]),
        "interrupt": (KeyboardInterrupt, ["create", "start", "stop", "rm"]),
        "worker-error": (docker.DockerProcessError, ["create", "start", "rm"]),
        "invalid-create": (ValueError, ["create", "inspect", "rm"]),
        "unowned": (ValueError, ["create", "inspect"]),
        "remove-error": (RuntimeError, ["create", "start", "rm"]),
    }
    error, ops = outcomes[outcome]
    context = pytest.raises(error) if error is not None else nullcontext()
    with context:
        docker._run_container(
            job,
            source,
            staging,
            output / "cache",
            staging / "spec.json",
            docker=("docker", "--host", pinned),
        )

    assert calls[0][:3] == ["docker", "context", "inspect"]
    assert [args[3] for args in calls[1:]] == ops
    assert all(args[:3] == ["docker", "--host", endpoint] for args in calls[1:])


def test_client_delegates_only_requested_legacy_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_has_full_project", lambda: False)
    assert cli.main(["benchmark", "--help"]) == 2
    assert cli.main(["convert", "--help"]) == 2
    assert importlib.import_module("crux_client.cli") is cli
