"""Write a playable DTX package from a decoded mix and native drum onsets."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import wave
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict
from zipfile import ZIP_DEFLATED, ZipFile

import pretty_midi
from crux_client.contract import (
    DTXWEB_REVISION,
    MAX_MEASURE,
    MIDI_RESOLUTION,
    PACKAGE_MEMBERS,
    SAMPLE_RATE,
    final_measure_for_audio,
    hash_file,
    normalize_title,
    validate_bpm,
)
from crux_client.validation import validate_midi

from src.benchmark.backends.base import NativeEvent

MIDI_NOTE_SECONDS = 0.05
_BUNDLE = Path(__file__).resolve().parents[2] / "runtime" / "dtx_converter" / "convert.mjs"


@dataclass(frozen=True)
class PackageResult:
    midi: dict[str, int | float]
    converter: dict[str, int | float | str]
    warnings: tuple[str, ...]


class _ConversionResult(TypedDict):
    dtx_text: str
    bpm: float
    collision_count: int
    unmapped_count: int
    final_measure: int
    warnings: list[str]


def write_package(
    events: Iterable[NativeEvent],
    decoded_mix_path: Path,
    decoded_frames: int,
    bpm: float,
    title: str,
    output_dir: Path,
) -> PackageResult:
    """Stage the five playable files and publish their archive last."""
    bpm = validate_bpm(bpm)
    title = normalize_title(title)
    _check_mix_header(decoded_mix_path, decoded_frames)
    if final_measure_for_audio(decoded_frames, bpm) > MAX_MEASURE:
        raise ValueError("Decoded audio exceeds the 1000-measure DTX range")
    output_dir.mkdir(parents=True, exist_ok=True)
    filenames = (*PACKAGE_MEMBERS, "package.zip")
    if any((output_dir / name).exists() or (output_dir / name).is_symlink() for name in filenames):
        raise ValueError("output directory already contains package files")
    bundle_hash = hash_file(_BUNDLE)

    with tempfile.TemporaryDirectory(prefix=".package-", dir=output_dir) as directory:
        staging = Path(directory)
        midi_path = staging / "drums.mid"
        midi, midi_warnings = _write_midi(events, decoded_frames, bpm, midi_path)
        converted = _convert_midi(midi_path, title, bpm, decoded_frames)
        # DTXWeb's folder importer uses the BOM to choose UTF-8. Keeping it on
        # a line by itself also lets older readers find the first directive.
        (staging / "chart.dtx").write_text(
            "\n" + converted["dtx_text"], encoding="utf-8-sig", newline="\n"
        )
        (staging / "set.def").write_text(
            f"#TITLE: {title}\n#L1LABEL: Drums\n#L1FILE: chart.dtx\n",
            encoding="utf-8",
            newline="\n",
        )
        shutil.copyfile(decoded_mix_path, staging / "bgm.wav")
        with wave.Wave_write(str(staging / "silence.wav")) as silence:
            silence.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            silence.writeframes(bytes(4_410 * 2))
        with ZipFile(staging / "package.zip", "w", compression=ZIP_DEFLATED) as archive:
            for name in PACKAGE_MEMBERS:
                archive.write(staging / name, name)
        for name in filenames:
            (staging / name).replace(output_dir / name)

    converter = {
        "revision": DTXWEB_REVISION,
        "sha256": bundle_hash,
        "bpm": converted["bpm"],
        "collision_count": converted["collision_count"],
        "unmapped_count": converted["unmapped_count"],
        "final_measure": converted["final_measure"],
    }
    return PackageResult(
        midi=midi,
        converter=converter,
        warnings=(*midi_warnings, *converted["warnings"]),
    )


def _check_mix_header(path: Path, decoded_frames: int) -> None:
    if decoded_frames <= 0:
        raise ValueError("decoded mix must contain audio frames")
    with wave.open(str(path), "rb") as mix:
        if (mix.getnchannels(), mix.getsampwidth(), mix.getframerate(), mix.getnframes()) != (
            2,
            2,
            SAMPLE_RATE,
            decoded_frames,
        ):
            raise ValueError(
                "decoded mix must be stereo 44.1 kHz PCM16 with the supplied frame count"
            )


def _write_midi(
    events: Iterable[NativeEvent], decoded_frames: int, bpm: float, path: Path
) -> tuple[dict[str, int | float], tuple[str, ...]]:
    midi = pretty_midi.PrettyMIDI(resolution=MIDI_RESOLUTION, initial_tempo=bpm)
    midi.time_signature_changes.append(pretty_midi.TimeSignature(4, 4, 0))
    drums = pretty_midi.Instrument(program=0, is_drum=True)
    midi.instruments.append(drums)
    tick_seconds = 60 / (bpm * MIDI_RESOLUTION)
    duration = decoded_frames / SAMPLE_RATE
    valid: list[tuple[float, int]] = []
    outside_source = invalid_pitch = same_pitch_tick = 0
    for event in events:
        pitch = event.native_midi_note
        if not 0 <= event.time_sec < duration:
            outside_source += 1
        elif type(pitch) is not int or not 0 <= pitch <= 127:
            invalid_pitch += 1
        else:
            valid.append((event.time_sec, pitch))

    last_by_pitch: dict[int, tuple[int, pretty_midi.Note]] = {}
    for onset, pitch in sorted(valid):
        tick = midi.time_to_tick(onset)
        if pitch in last_by_pitch:
            previous_tick, previous_note = last_by_pitch[pitch]
            if previous_tick == tick:
                # One channel cannot carry two positive-length, non-overlapping
                # notes of the same pitch when their MIDI onset ticks coincide.
                same_pitch_tick += 1
                continue
            previous_note.end = min(previous_note.end, tick * tick_seconds)
        end_tick = max(tick + 1, midi.time_to_tick(onset + MIDI_NOTE_SECONDS))
        note = pretty_midi.Note(velocity=100, pitch=pitch, start=onset, end=end_tick * tick_seconds)
        drums.notes.append(note)
        last_by_pitch[pitch] = tick, note
    midi.write(str(path))

    warnings = tuple(
        f"Excluded {count} native onset(s) {reason}"
        for count, reason in (
            (outside_source, "outside the decoded source duration"),
            (invalid_pitch, "without a valid native MIDI pitch"),
            (same_pitch_tick, "sharing the same MIDI tick and pitch as an earlier onset"),
        )
        if count
    )
    return {
        "resolution": MIDI_RESOLUTION,
        "initial_tempo_bpm": validate_midi(path),
        "native_event_count": len(valid) + outside_source + invalid_pitch,
        "written_note_count": len(drums.notes),
        "outside_source_count": outside_source,
        "invalid_pitch_count": invalid_pitch,
        "same_pitch_tick_count": same_pitch_tick,
    }, warnings


def _convert_midi(
    midi_path: Path, title: str, bpm: float, decoded_frames: int
) -> _ConversionResult:
    request = {
        "midi_path": str(midi_path.resolve()),
        "title": title,
        "bpm": bpm,
        "decoded_frames": decoded_frames,
        "sample_rate": SAMPLE_RATE,
    }
    try:
        process = subprocess.run(
            ["node", str(_BUNDLE)],
            input=json.dumps(request),
            encoding="utf-8",
            capture_output=True,
            check=True,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            error.stderr.strip() or "DTX converter exited with no diagnostic"
        ) from error
    return json.loads(process.stdout)
