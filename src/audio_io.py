"""Shared preparation for inference inputs."""

from io import BytesIO
from pathlib import Path

import librosa
import soundfile

SAMPLE_RATE = 44100


def write_mono_pcm16(source: BytesIO | Path, destination: Path) -> None:
    """Normalize a source to canonical 44.1 kHz mono PCM16 using soxr_hq."""
    samples, _ = librosa.load(source, sr=SAMPLE_RATE, mono=True, res_type="soxr_hq")
    encoded = BytesIO()
    soundfile.write(encoded, samples, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    destination.write_bytes(encoded.getbuffer())
