"""Decode and verify the worker's time-zero audio, and prepare the drum input."""

from __future__ import annotations

import json
import math
import struct
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile
from crux_client.contract import DEFAULT_BPM, source_suffix

from src.audio_io import SAMPLE_RATE, write_mono_pcm16
from src.benchmark.backends import CanonicalAudio
from src.benchmark.input_view import load_materialized_audio
from src.processes import run_logged_process

DRUM_INPUT_VIEW = "crux.transcribe-spleeter4-drums-mono44k1-pcm16/v1"

_BLOCK_FRAMES = 65536
_NEAR_SILENT_DBFS = -80.0
_CLIP_PEAK = 0.9999


@dataclass(frozen=True)
class WavInfo:
    frame_count: int
    sample_rate: int
    channel_count: int
    subtype: str
    rms_dbfs: float | None
    peak_abs: float
    warnings: tuple[str, ...]

    @property
    def duration_seconds(self) -> float:
        return self.frame_count / self.sample_rate


def decode_mix(
    source: Path, destination: Path, *, log: Callable[[str], None] | None = None
) -> WavInfo:
    """Decode one MP3/M4A stream to the exact stereo PCM16 WAV used for playback."""
    expected_format = source_suffix(source.name)[1:]
    demuxer = "mp3" if expected_format == "mp3" else "mov"
    try:
        result = run_logged_process(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=codec_name:format=format_name",
                "-of",
                "json",
                "-format_whitelist",
                demuxer,
                str(source.resolve()),
            ]
        )
    except subprocess.CalledProcessError as error:
        if log and error.stderr:
            log(error.stderr.rstrip())
        raise ValueError("FFprobe could not inspect the source audio") from error
    metadata = json.loads(result.stdout)
    formats = metadata.get("format", {}).get("format_name", "").split(",")
    streams = metadata.get("streams", [])
    if (
        not streams
        or expected_format not in formats
        or (expected_format == "mp3" and streams[0].get("codec_name") != "mp3")
    ):
        raise ValueError(
            f"Input must contain an audio stream in the {expected_format.upper()} format"
        )

    try:
        run_logged_process(
            [
                "ffmpeg",
                "-hide_banner",
                "-nostdin",
                "-nostats",
                "-n",
                "-loglevel",
                "warning",
                "-xerror",
                "-err_detect",
                "explode",
                "-format_whitelist",
                demuxer,
                "-i",
                str(source.resolve()),
                "-map",
                "0:a:0",
                "-map_metadata",
                "-1",
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                "-f",
                "wav",
                str(destination.resolve()),
            ],
            log=log,
        )
    except subprocess.CalledProcessError as error:
        raise ValueError("FFmpeg could not decode the complete source audio") from error
    mix = inspect_wav(destination)
    if mix.channel_count != 2 or mix.subtype != "PCM_16":
        raise ValueError("Decoded mix must be stereo PCM16")
    return mix


def inspect_wav(path: Path, *, expected_frames: int | None = None) -> WavInfo:
    """Stream a 44.1 kHz WAV and verify its complete, finite PCM or float samples."""
    declared_frames = _riff_frame_count(path)
    frame_count = 0
    peak = 0.0
    square_sum = 0.0
    with soundfile.SoundFile(path) as audio:
        if audio.samplerate != SAMPLE_RATE or audio.channels not in (1, 2):
            raise ValueError(f"{path.name} must have 44.1 kHz mono or stereo audio")
        if audio.subtype not in ("PCM_U8", "PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"):
            raise ValueError(f"{path.name} must contain uncompressed PCM or floating-point audio")
        for block in audio.blocks(blocksize=_BLOCK_FRAMES, dtype="float64", always_2d=True):
            if not np.isfinite(block).all():
                raise ValueError(f"{path.name} contains nonfinite audio samples")
            magnitude = np.abs(block)
            frame_count += block.shape[0]
            peak = max(peak, float(magnitude.max()))
            # Treat out-of-range floats as full-scale for the quietness diagnostic.
            square_sum += float(np.square(np.minimum(magnitude, 1.0)).sum())

        if not frame_count or frame_count != declared_frames:
            raise ValueError(f"{path.name} is empty or truncated")
        # Spleeter passes the explicit duration through FFmpeg at microsecond precision.
        # Only one sample of rounding is possible at the common 44.1 kHz rate.
        if expected_frames is not None and abs(frame_count - expected_frames) > 1:
            raise ValueError(
                f"{path.name} has {frame_count} frames but the source mix has {expected_frames}"
            )
        rms = math.sqrt(square_sum / (frame_count * audio.channels))
        rms_dbfs = 20 * math.log10(rms) if rms else None
        warnings = []
        if rms_dbfs is None or rms_dbfs <= _NEAR_SILENT_DBFS:
            warnings.append(f"{path.name} is near-silent")
        if peak >= _CLIP_PEAK:
            warnings.append(f"{path.name} contains samples at or above the clipping threshold")
        return WavInfo(
            frame_count,
            audio.samplerate,
            audio.channels,
            audio.subtype,
            rms_dbfs,
            peak,
            tuple(warnings),
        )


def _riff_frame_count(path: Path) -> int:
    # libsndfile can report a shorter, readable length for a truncated RIFF chunk.
    # Check the declaration independently, then compare the streamed frame count.
    with path.open("rb") as wav:
        header = wav.read(12)
        if len(header) != 12:
            raise ValueError(f"{path.name} has a truncated WAV header")
        container, length, form = struct.unpack("<4sI4s", header)
        end = length + 8
        if container != b"RIFF" or form != b"WAVE" or wav.seek(0, 2) != end:
            raise ValueError(f"{path.name} has an invalid or truncated RIFF/WAVE container")
        wav.seek(12)
        alignment = 0
        while wav.tell() + 8 <= end:
            kind, size = struct.unpack("<4sI", wav.read(8))
            next_chunk = wav.tell() + size + size % 2
            if next_chunk > end:
                raise ValueError(f"{path.name} has a truncated WAV chunk")
            if kind == b"fmt " and size >= 16:
                alignment = struct.unpack_from("<H", wav.read(16), 12)[0]
            if kind == b"data" and alignment and size % alignment == 0:
                return size // alignment
            wav.seek(next_chunk)
    raise ValueError(f"{path.name} is missing complete WAV sample data")


def prepare_drum_audio(stem_path: Path, output_path: Path, *, source_sha256: str) -> CanonicalAudio:
    """Normalize a verified drum WAV and preserve the original compressed input's hash."""
    write_mono_pcm16(stem_path, output_path)
    return load_materialized_audio(
        output_path,
        source_audio_id=f"sha256:{source_sha256}",
        source_audio_sha256=source_sha256,
        input_view_id=DRUM_INPUT_VIEW,
        max_input_audio_frames=None,
    )


def resolve_bpm(mix_path: Path, override: float | None) -> tuple[float, str | None]:
    """Use a supplied BPM or make one librosa estimate from the decoded mix."""
    if override is not None:
        return override, None
    try:
        samples, sample_rate = librosa.load(mix_path, mono=True)
        tempo, _ = librosa.beat.beat_track(y=samples, sr=sample_rate)
        estimate = float(np.asarray(tempo).item())
        if math.isfinite(estimate) and estimate > 0:
            return estimate, None
    except Exception:  # pylint: disable=broad-exception-caught
        # A failed estimate takes the same fallback as an undetectable tempo.
        pass
    return DEFAULT_BPM, f"Could not estimate BPM from the mix. Using {DEFAULT_BPM:g} BPM."
