import hashlib
import shutil
import struct
import subprocess
from pathlib import Path

import librosa
import numpy as np
import pytest
import soundfile

from src.transcribe.audio import (
    SAMPLE_RATE,
    decode_mix,
    inspect_wav,
    prepare_drum_audio,
    resolve_bpm,
)


def require_encoder(name: str) -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and FFprobe are required")
    encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True)
    if not any(line.split()[1:2] == [name] for line in encoders.splitlines()):
        pytest.skip(f"FFmpeg encoder {name} is required to build this fixture")


@pytest.mark.parametrize(
    ("suffix", "encoder"), [("mp3", "libmp3lame"), ("m4a", "aac"), ("m4a", "alac")]
)
def test_decode_mix_supports_mp3_and_m4a(tmp_path: Path, suffix: str, encoder: str) -> None:
    require_encoder(encoder)
    source = tmp_path / f"test.{suffix}"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=200:sample_rate=48000:duration=1",
            "-c:a",
            encoder,
            str(source),
        ],
        check=True,
    )
    decoded = decode_mix(source, tmp_path / "mix.wav")

    assert decoded.sample_rate == SAMPLE_RATE
    assert decoded.channel_count == 2
    assert decoded.subtype == "PCM_16"
    # AAC may emit decoder padding. The decoded frame count defines the time base.
    assert 0.95 < decoded.duration_seconds < 1.05
    assert not decoded.warnings


def test_decode_mix_rejects_mpeg_layer_2_with_mp3_extension(tmp_path: Path) -> None:
    require_encoder("mp2")
    source = tmp_path / "test.mp3"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=200:sample_rate=48000:duration=1",
            "-f",
            "mp2",
            str(source),
        ],
        check=True,
    )
    with pytest.raises(ValueError, match="audio stream in the MP3 format"):
        decode_mix(source, tmp_path / "mix.wav")


def test_stem_qc_rejects_600_seconds_for_a_601_second_mix(tmp_path: Path) -> None:
    stem_path = tmp_path / "drums.wav"
    data_bytes = 600 * SAMPLE_RATE * 2
    with stem_path.open("wb") as stream:
        stream.write(
            struct.pack(
                "<4sI4s4sIHHIIHH4sI",
                b"RIFF",
                36 + data_bytes,
                b"WAVE",
                b"fmt ",
                16,
                1,
                1,
                SAMPLE_RATE,
                2 * SAMPLE_RATE,
                2,
                16,
                b"data",
                data_bytes,
            )
        )
        stream.seek(data_bytes - 2, 1)
        stream.write(struct.pack("<h", 32767))

    with pytest.raises(ValueError, match="has 26460000 frames but the source mix has 26504100"):
        inspect_wav(stem_path, expected_frames=601 * SAMPLE_RATE)


def test_wav_qc_reads_late_samples_and_rejects_physical_truncation(tmp_path: Path) -> None:
    path = tmp_path / "drums.wav"
    samples = np.zeros(SAMPLE_RATE * 2, dtype="float32")
    samples[-1] = 1.0
    soundfile.write(path, samples, SAMPLE_RATE, subtype="FLOAT")
    assert inspect_wav(path).peak_abs == 1
    assert len(inspect_wav(path).warnings) == 1

    samples[-1] = np.nan
    soundfile.write(path, samples, SAMPLE_RATE, subtype="FLOAT")
    with pytest.raises(ValueError, match="nonfinite"):
        inspect_wav(path)

    with path.open("r+b") as stream:
        stream.truncate(path.stat().st_size - 4)
    with pytest.raises(ValueError, match="truncated"):
        inspect_wav(path)


def test_prepare_drums_preserves_original_and_prepared_identities(tmp_path: Path) -> None:
    stem_path = tmp_path / "drums.wav"
    prepared_path = tmp_path / "prepared.wav"
    soundfile.write(stem_path, np.zeros((8000, 2)), 8000)
    source_sha256 = hashlib.sha256(b"original compressed audio").hexdigest()

    prepared = prepare_drum_audio(stem_path, prepared_path, source_sha256=source_sha256)

    assert prepared.source_audio_sha256 == source_sha256
    assert prepared.input_audio_sha256 == hashlib.sha256(prepared_path.read_bytes()).hexdigest()
    assert prepared.audio_frame_count == SAMPLE_RATE
    assert prepared.channel_count == 1
    assert prepared.sample_width_bytes == 2


def test_bpm_override_estimate_and_quiet_mix_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mix = tmp_path / "mix.wav"
    assert resolve_bpm(mix, 146) == (146, None)
    soundfile.write(mix, np.zeros(SAMPLE_RATE), SAMPLE_RATE)
    bpm, warning = resolve_bpm(mix, None)
    assert bpm == 120
    assert warning and "Using 120 BPM" in warning
    monkeypatch.setattr(
        librosa.beat, "beat_track", lambda **kwargs: (np.array([146.5]), np.array([0]))
    )
    assert resolve_bpm(mix, None) == (146.5, None)


@pytest.mark.parametrize("estimate", [1.0, 60_000_001.0])
def test_unencodable_estimated_bpm_falls_back(monkeypatch, estimate):
    monkeypatch.setattr(librosa, "load", lambda *args, **kwargs: (np.zeros(1), SAMPLE_RATE))
    monkeypatch.setattr(librosa.beat, "beat_track", lambda **kwargs: (np.array([estimate]), []))

    bpm, warning = resolve_bpm(Path("mix.wav"), None)

    assert bpm == 120
    assert warning and "Using 120 BPM" in warning
