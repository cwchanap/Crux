from __future__ import annotations

import json
import shutil
import warnings
import wave
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
from crux_client import docker
from crux_client.contract import (
    DEFAULT_IMAGE,
    DTXWEB_REVISION,
    PACKAGE_MEMBERS,
    RUN_ARTIFACTS,
    RUN_SCHEMA,
    JobSpec,
    final_measure_for_audio,
)
from crux_client.validation import validate_package

# One collision between adjacent closed hi-hat hits and one unmapped pitch.
_MIDI_FIXTURE = bytes.fromhex(
    "4d546864 00000006 0000 0001 01e0 "  # Format 0, one track, 480 PPQ.
    "4d54726b 0000002c "
    "00ff510306aec4 00ff580404021808 "  # 137 BPM and 4/4.
    "8360992a64 00997f64 01892a00 00992a64 18892a00 00897f00 00ff2f00"
)


def _write_wav(path: Path, channels: int, frames: int) -> None:
    with wave.open(str(path), "wb") as output:
        output.setparams((channels, 2, 44100, 0, "NONE", "not compressed"))
        output.writeframes(b"\x00" * channels * 2 * frames)


def _write_archive(output: Path) -> None:
    with ZipFile(output / "package.zip", "w") as archive:
        for name in PACKAGE_MEMBERS:
            archive.write(output / name, name)


@pytest.fixture
def package(tmp_path: Path) -> tuple[Path, JobSpec]:
    title = '"Title: 🎵 (live); tail"'
    job = JobSpec("a" * 64, f"{title}.mp3", title, 137, DEFAULT_IMAGE)
    report = {
        "schema": RUN_SCHEMA,
        "status": "success",
        "job": job.to_dict(),
        "source": {"sha256": job.source_sha256, "sample_rate": 44100, "decoded_frames": 22050},
        "models": {
            "spleeter": {"checkpoint_manifest_sha256": "b" * 64},
            "muscriptor": {"checkpoint_sha256": "c" * 64},
        },
        "tempo": {"resolved_bpm": 137, "effective_bpm": 137, "method": "provided"},
        "midi": {"resolution": 480, "initial_tempo_bpm": 137, "written_note_count": 3},
        "converter": {
            "revision": DTXWEB_REVISION,
            "sha256": "d" * 64,
            "bpm": 137,
            "final_measure": 0,
            "collision_count": 1,
            "unmapped_count": 1,
        },
        "warnings": [],
        "defaults": {"runtime": "docker"},
        "stages": {"package": "success"},
    }
    (tmp_path / "run.json").write_bytes(json.dumps(report).encode())
    (tmp_path / "pipeline.log").write_bytes(b"Pipeline complete\n")
    (tmp_path / "set.def").write_text(
        f"#TITLE: {title}\n#L1LABEL: Drums\n#L1FILE: chart.dtx\n", encoding="utf-8", newline="\n"
    )
    (tmp_path / "chart.dtx").write_text(
        f"#TITLE: {title}\n#BPM: 137\n#WAV01: silence.wav\n#WAV02: bgm.wav\n"
        "#00001: 02000000\n#00002: 1\n#00011: 00010000\n",
        encoding="utf-8",
        newline="\n",
    )
    (tmp_path / "drums.mid").write_bytes(_MIDI_FIXTURE)
    _write_wav(tmp_path / "bgm.wav", channels=2, frames=22050)
    _write_wav(tmp_path / "silence.wav", channels=1, frames=4410)
    _write_archive(tmp_path)
    return tmp_path, job


def test_validate_package_accepts_fixed_members_and_report(package: tuple[Path, JobSpec]) -> None:
    output, job = package
    assert validate_package(output, job=job)["job"] == job.to_dict()


def test_validate_package_checks_job_identity(package: tuple[Path, JobSpec]) -> None:
    output, job = package
    other = JobSpec("e" * 64, job.source_name, job.title, job.bpm, job.image)
    with pytest.raises(ValueError, match="does not match the requested transcription"):
        validate_package(output, job=other)


@pytest.mark.parametrize(
    ("name", "old", "new", "expected"),
    [
        ("chart.dtx", b"#00001: 02000000", b"#00001: 00020000", "at the start of measure zero"),
        ("chart.dtx", b"#00001: 02000000", b"*00001: 02000000", "directives must start with #"),
        ("chart.dtx", b"#00002: 1", b"#00102: 1", "final measure-length marker"),
        ("chart.dtx", b"#00011: 00010000", b"#00011: 00020000", "drum notes must reference"),
        ("chart.dtx", b"#00011: 00010000", b"#00011: 0001000000", "outside the 1/192 grid"),
        ("chart.dtx", b"#00011: 00010000", b"#000FF: 00010000", "unsupported drum lane"),
        ("chart.dtx", b"#00011: 00010000", b"", "chart hit count"),
        ("chart.dtx", b"#BPM: 137", b"#bpm: 137", "exactly one base #BPM header"),
        (
            "chart.dtx",
            b"#BPM: 137",
            b"#BPM: 250\n#BPM: 137",
            "exactly one base #BPM header",
        ),
        ("set.def", b"chart.dtx", b"../chart.dtx", "Drums chart reference"),
    ],
)
def test_validate_package_rejects_bad_chart_references(
    package: tuple[Path, JobSpec], name: str, old: bytes, new: bytes, expected: str
) -> None:
    output, job = package
    path = output / name
    path.write_bytes(path.read_bytes().replace(old, new))
    _write_archive(output)
    with pytest.raises(ValueError, match=expected):
        validate_package(output, job=job)


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (b"nonempty text in place of a MIDI file", "invalid MIDI header"),
        (_MIDI_FIXTURE.replace(b"\x01\xe0MTrk", b"\x00\x60MTrk"), "480 ticks per beat"),
        (_MIDI_FIXTURE[:-2], "invalid or truncated MIDI track"),
        (_MIDI_FIXTURE[:-1] + b"\x01", "missing its end-of-track marker"),
        (_MIDI_FIXTURE[:23] + b"\x31" + _MIDI_FIXTURE[24:], "without MIDI running status"),
    ],
)
def test_validate_package_rejects_invalid_midi_in_matching_zip(
    package: tuple[Path, JobSpec], content: bytes, expected: str
) -> None:
    output, job = package
    (output / "drums.mid").write_bytes(content)
    _write_archive(output)
    with pytest.raises(ValueError, match=expected):
        validate_package(output, job=job)


@pytest.mark.parametrize(
    ("section", "field", "value", "expected"),
    [
        ("midi", "written_note_count", True, "invalid report MIDI or converter note counts"),
        ("converter", "collision_count", -1, "invalid report MIDI or converter note counts"),
        ("converter", "unmapped_count", 3, "converter losses exceed"),
    ],
)
def test_validate_package_rejects_invalid_note_counts(
    package: tuple[Path, JobSpec], section: str, field: str, value: int, expected: str
) -> None:
    output, job = package
    report = json.loads((output / "run.json").read_bytes())
    report[section][field] = value
    with pytest.raises(ValueError, match=expected):
        validate_package(output, job=job, report=report)


def test_validate_package_accepts_a_chart_with_no_predicted_hits(
    package: tuple[Path, JobSpec],
) -> None:
    output, job = package
    report = json.loads((output / "run.json").read_bytes())
    report["midi"]["written_note_count"] = 0
    report["converter"].update(collision_count=0, unmapped_count=0)
    (output / "run.json").write_bytes(json.dumps(report).encode())
    chart = output / "chart.dtx"
    chart.write_bytes(chart.read_bytes().replace(b"#00011: 00010000\n", b""))
    (output / "drums.mid").write_bytes(
        bytes.fromhex(
            "4d546864 00000006 0000 0001 01e0 4d54726b 00000013 "
            "00ff510306aec4 00ff580404021808 00ff2f00"
        )
    )
    _write_archive(output)

    assert validate_package(output, job=job) == report


def test_validate_package_streams_wav_contents(package: tuple[Path, JobSpec]) -> None:
    output, job = package
    mix = output / "bgm.wav"
    mix.write_bytes(mix.read_bytes()[:-4])
    with pytest.raises(ValueError, match="truncated PCM16 WAV data"):
        validate_package(output, job=job)


def test_validate_package_checks_silence_samples(package: tuple[Path, JobSpec]) -> None:
    output, job = package
    silence = output / "silence.wav"
    silence.write_bytes(silence.read_bytes()[:-1] + b"\x01")
    with pytest.raises(ValueError, match="nonzero samples"):
        validate_package(output, job=job)


def test_validate_package_rejects_duplicate_zip_member(package: tuple[Path, JobSpec]) -> None:
    output, job = package
    with ZipFile(output / "package.zip", "a") as archive, warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        archive.write(output / "set.def", "set.def")
    with pytest.raises(ValueError, match="exactly the five package files"):
        validate_package(output, job=job)


def test_validate_package_checks_that_zip_matches_output(package: tuple[Path, JobSpec]) -> None:
    output, job = package
    midi = output / "drums.mid"
    midi.write_bytes(_MIDI_FIXTURE.replace(b"\x99\x2a\x64", b"\x99\x2a\x63", 1))
    with pytest.raises(ValueError, match="ZIP member differs from output file: drums.mid"):
        validate_package(output, job=job)


def test_validate_package_reports_corrupt_deflate_data(package: tuple[Path, JobSpec]) -> None:
    output, job = package
    path = output / "package.zip"
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for name in PACKAGE_MEMBERS:
            archive.write(output / name, name)
    data = bytearray(path.read_bytes())
    name_size = int.from_bytes(data[26:28], "little")
    extra_size = int.from_bytes(data[28:30], "little")
    data[30 + name_size + extra_size] |= 0b110  # Invalid deflate block type.
    path.write_bytes(data)
    with pytest.raises(ValueError, match="invalid package ZIP"):
        validate_package(output, job=job)


def test_docker_client_publishes_only_validated_output(
    package: tuple[Path, JobSpec], monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared, job = package
    output = prepared / "output"
    cache = prepared / "cache"

    def controlled_worker(
        actual_job: JobSpec, source: Path, staging: Path, cache: Path, spec: Path, *, docker
    ) -> None:
        assert actual_job == JobSpec.read(spec) == job
        for name in RUN_ARTIFACTS:
            shutil.copyfile(prepared / name, staging / name)

    monkeypatch.setattr(docker, "_require_local_docker", lambda: "unix:///test.sock")
    monkeypatch.setattr(docker, "_cache_directory", lambda: cache)
    monkeypatch.setattr(docker, "_run_container", controlled_worker)
    docker.run_docker(job, prepared / "test.mp3", output)
    assert {file.name for file in output.iterdir()} == set(RUN_ARTIFACTS)

    (prepared / "drums.mid").write_bytes(b"bad midi")
    _write_archive(prepared)
    failed_output = prepared / "failed-output"
    with pytest.raises(ValueError, match="MIDI header"):
        docker.run_docker(job, prepared / "test.mp3", failed_output)
    assert {file.name for file in failed_output.iterdir()} == {"run.json", "pipeline.log"}
    failed_report = json.loads((failed_output / "run.json").read_bytes())
    assert failed_report["status"] == "failed"
    assert failed_report["client"]["worker_status"] == "success"


def test_audio_measure_uses_unrounded_mix_length_with_barline_snap() -> None:
    assert final_measure_for_audio(3_276_000, 42) == 12
    assert final_measure_for_audio(3_276_001, 42) == 13
    assert final_measure_for_audio(44_100 * 2 * 1000, 120) == 999
