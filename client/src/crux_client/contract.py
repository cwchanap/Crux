"""The portable transcription job and artifact contract."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

JOB_SCHEMA = "crux.transcribe-job/v1"
RUN_SCHEMA = "crux.transcribe-run/v1"
PACKAGE_MEMBERS = ("chart.dtx", "drums.mid", "bgm.wav", "silence.wav", "set.def")
RUN_ARTIFACTS = (*PACKAGE_MEMBERS, "run.json", "pipeline.log", "package.zip")
SAMPLE_RATE = 44_100
MIDI_RESOLUTION = 480
DEFAULT_BPM = 120.0
DEFAULT_RUNTIME = "docker"
DEFAULT_DEVICE = "cuda"
DEVICES = (DEFAULT_DEVICE, "cpu")
DEFAULT_IMAGE = "crux-transcribe:local"
DEFAULT_CPU_IMAGE = "crux-transcribe:cpu"
DTXWEB_REVISION = "2e5c132890c0196eec9ab45ce17d0f24baeb3f5e"
MAX_MEASURE = 999
_AUDIO_SUFFIXES = frozenset({".mp3", ".m4a"})


def normalize_title(title: str) -> str:
    return (
        "".join(
            " " if unicodedata.category(char) in {"Cc", "Cs", "Zl", "Zp"} else char
            for char in title
        ).strip()
        or "Untitled"
    )


def validate_bpm(bpm: float) -> float:
    if isinstance(bpm, bool) or not isinstance(bpm, (int, float)):
        raise ValueError("BPM must be a positive number representable as a MIDI tempo")
    # PrettyMIDI truncates microseconds per beat to a three-byte MIDI tempo.
    if not 60_000_000 / 0x1000000 < bpm <= 60_000_000:
        raise ValueError("BPM must be a positive number representable as a MIDI tempo")
    return float(bpm)


def final_measure_for_audio(frames: int, bpm: float) -> int:
    bars = (frames / SAMPLE_RATE) * bpm / 240
    nearest_bar = round(bars)
    if abs(bars - nearest_bar) <= 1e-9:
        bars = nearest_bar
    return max(0, math.ceil(bars) - 1)


def hash_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def is_sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def source_suffix(filename: str) -> str:
    suffix = PurePosixPath(filename).suffix.lower()
    if suffix not in _AUDIO_SUFFIXES:
        raise ValueError("unsupported audio extension, expected .mp3 or .m4a")
    return suffix


@dataclass(frozen=True)
class JobSpec:
    source_sha256: str
    source_name: str
    title: str
    bpm: float | None
    image: str
    device: str = DEFAULT_DEVICE

    def __post_init__(self) -> None:
        if not is_sha256(self.source_sha256):
            raise ValueError("invalid source SHA-256")
        if not isinstance(self.source_name, str) or "/" in self.source_name:
            raise ValueError("source name must be a filename")
        source_suffix(self.source_name)
        if self.title != normalize_title(PurePosixPath(self.source_name).stem):
            raise ValueError("job title does not match the normalized input name")
        if self.bpm is not None:
            object.__setattr__(self, "bpm", validate_bpm(self.bpm))
        if self.device not in DEVICES:
            raise ValueError("device must be cuda or cpu")
        if not isinstance(self.image, str) or not re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9._:/@-]*", self.image
        ):
            raise ValueError("invalid Docker image reference")

    def to_dict(self) -> dict[str, str | float | None]:
        return {"schema": JOB_SCHEMA, **asdict(self)}

    @classmethod
    def from_dict(cls, value: object) -> JobSpec:
        if not isinstance(value, dict) or value.get("schema") != JOB_SCHEMA:
            raise ValueError("unsupported transcription job schema")
        fields = {key: field for key, field in value.items() if key != "schema"}
        try:
            return cls(**fields)
        except TypeError as error:
            raise ValueError("invalid transcription job fields") from error

    @classmethod
    def read(cls, path: Path) -> JobSpec:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def write(self, path: Path) -> None:
        path.write_text(
            json.dumps(self.to_dict(), allow_nan=False) + "\n", encoding="utf-8", newline="\n"
        )
