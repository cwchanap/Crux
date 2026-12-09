"""Verify the portable package without loading any audio or MIDI dependencies."""

from __future__ import annotations

import hashlib
import json
import math
import stat
import struct
import wave
import zipfile
import zlib
from io import BufferedReader
from pathlib import Path
from typing import Any

from crux_client.contract import (
    DEFAULT_BPM,
    DEFAULT_DEVICE,
    DTXWEB_REVISION,
    MAX_MEASURE,
    MIDI_RESOLUTION,
    PACKAGE_MEMBERS,
    RUN_ARTIFACTS,
    RUN_SCHEMA,
    SAMPLE_RATE,
    JobSpec,
    final_measure_for_audio,
    hash_file,
    is_sha256,
    validate_bpm,
)
from crux_client.dtx_parser import HEADER_RE, parse_dtx_text
from crux_client.set_def_parser import SetDefSlot, parse_set_def_text

# DTXWeb's playable drum channels run from 11 through 1C.
_DRUM_LANES = frozenset(f"{channel:02X}" for channel in range(0x11, 0x1D))


def validate_package(
    output_dir: Path, *, job: JobSpec | None = None, report: dict[str, Any] | None = None
) -> dict[str, Any]:
    for name in RUN_ARTIFACTS:
        path = output_dir / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing regular package file: {name}")

    if report is None:
        report = json.loads(_read_utf8_lf(output_dir / "run.json"))
    reported_job, frames, bpm, final_measure, hit_count = _validate_report(report, job)
    encoded_bpm = validate_midi(output_dir / "drums.mid")
    # Early v1 packages reported the requested chart BPM in this field.
    if (
        report["midi"].get("initial_tempo_bpm") not in (encoded_bpm, bpm)
        or abs(60_000_000 / encoded_bpm - 60_000_000 / bpm) > 1.00000001
    ):
        raise ValueError("invalid report MIDI tempo")
    _validate_wav(output_dir / "bgm.wav", channels=2, frames=frames)
    _validate_wav(output_dir / "silence.wav", channels=1, frames=4410, silent=True)
    _validate_chart(output_dir, reported_job.title, frames, bpm, final_measure, hit_count)
    _validate_zip(output_dir)
    return report


def _read_utf8_lf(path: Path, *, allow_bom: bool = False) -> str:
    text = path.read_bytes().decode("utf-8-sig" if allow_bom else "utf-8")
    if "\r" in text or text.startswith("\ufeff"):
        raise ValueError(f"{path.name} must use UTF-8 and LF line endings")
    return text


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"invalid report object: {label}")
    return value


def _validate_report(report: Any, job: JobSpec | None) -> tuple[JobSpec, int, float, int, int]:
    record = _object(report, "run")
    if record.get("schema") != RUN_SCHEMA or record.get("status") != "success":
        raise ValueError("run.json does not describe a successful transcription")
    reported_job = JobSpec.from_dict(record.get("job"))
    if job is not None and job != reported_job:
        raise ValueError("report job does not match the requested transcription")

    source = _object(record.get("source"), "source")
    frames = source.get("decoded_frames")
    if (
        source.get("sha256") != reported_job.source_sha256
        or source.get("sample_rate") != SAMPLE_RATE
        or type(frames) is not int
        or frames <= 0
    ):
        raise ValueError("invalid report source identity or decoded mix dimensions")

    models = _object(record.get("models"), "models")
    spleeter = _object(models.get("spleeter"), "models.spleeter")
    muscriptor = _object(models.get("muscriptor"), "models.muscriptor")
    if not is_sha256(spleeter.get("checkpoint_manifest_sha256")) or not is_sha256(
        muscriptor.get("checkpoint_sha256")
    ):
        raise ValueError("invalid report model identities")
    if any(
        model.get("device", DEFAULT_DEVICE) != reported_job.device
        for model in (spleeter, muscriptor)
    ):
        raise ValueError("reported model device differs from the job")

    tempo = _object(record.get("tempo"), "tempo")
    resolved_bpm = validate_bpm(tempo.get("resolved_bpm"))
    effective_bpm = validate_bpm(tempo.get("effective_bpm"))
    method = tempo.get("method")
    if (
        effective_bpm != resolved_bpm
        or (
            reported_job.bpm is not None
            and (method != "provided" or reported_job.bpm != resolved_bpm)
        )
        or (reported_job.bpm is None and method not in ("estimated", "fallback"))
        or (method == "fallback" and resolved_bpm != DEFAULT_BPM)
    ):
        raise ValueError("report BPM does not match the job and resolved tempo")

    midi = _object(record.get("midi"), "midi")
    if midi.get("resolution") != MIDI_RESOLUTION:
        raise ValueError("invalid report MIDI resolution")

    converter = _object(record.get("converter"), "converter")
    measure = converter.get("final_measure")
    if (
        converter.get("revision") != DTXWEB_REVISION
        or not is_sha256(converter.get("sha256"))
        or converter.get("bpm") != effective_bpm
        or type(measure) is not int
        or not 0 <= measure <= MAX_MEASURE
    ):
        raise ValueError("invalid report converter identity or chart timing")

    written_notes = midi.get("written_note_count")
    collisions = converter.get("collision_count")
    unmapped = converter.get("unmapped_count")
    if any(type(count) is not int or count < 0 for count in (written_notes, collisions, unmapped)):
        raise ValueError("invalid report MIDI or converter note counts")
    hit_count = written_notes - collisions - unmapped
    if hit_count < 0:
        raise ValueError("converter losses exceed the reported MIDI note count")

    warnings = record.get("warnings")
    if not isinstance(warnings, list) or not all(isinstance(warning, str) for warning in warnings):
        raise ValueError("invalid report warnings")
    if not _object(record.get("defaults"), "defaults") or not _object(
        record.get("stages"), "stages"
    ):
        raise ValueError("missing report defaults or stage outcomes")
    return reported_job, frames, effective_bpm, measure, hit_count


def validate_midi(path: Path) -> float:
    """Verify the SMF event stream and return the encoded initial tempo."""
    initial_tempo = 500_000  # Standard MIDI default when no tempo event is present.
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(0)
        header = stream.read(14)
        if len(header) != 14:
            raise ValueError("drums.mid has an incomplete MIDI header")
        magic, header_size, file_format, tracks, division = struct.unpack(">4sIHHH", header)
        if (
            magic != b"MThd"
            or not 6 <= header_size <= size - 8
            or file_format not in (0, 1)
            or tracks == 0
            or (file_format == 0 and tracks != 1)
        ):
            raise ValueError("drums.mid has an invalid MIDI header")
        if division != MIDI_RESOLUTION:
            raise ValueError(f"drums.mid must use {MIDI_RESOLUTION} ticks per beat")
        stream.seek(8 + header_size)
        for _ in range(tracks):
            chunk = stream.read(8)
            if len(chunk) != 8:
                raise ValueError("drums.mid is missing a MIDI track header")
            kind, length = struct.unpack(">4sI", chunk)
            end = stream.tell() + length
            if kind != b"MTrk" or length < 4 or end > size:
                raise ValueError("drums.mid has an invalid or truncated MIDI track")
            tempo = _read_midi_track(stream, end)
            if tempo is not None:
                initial_tempo = tempo
        if stream.tell() != size:
            raise ValueError("drums.mid has trailing data after the declared MIDI tracks")
    return 60_000_000 / initial_tempo


def _midi_byte(stream: BufferedReader, end: int) -> int:
    if stream.tell() < end and (byte := stream.read(1)):
        return byte[0]
    raise ValueError("drums.mid has a truncated MIDI event")


def _midi_vlq(stream: BufferedReader, end: int) -> int:
    value = 0
    for _ in range(4):
        byte = _midi_byte(stream, end)
        value = (value << 7) | (byte & 0x7F)
        if byte < 0x80:
            return value
    raise ValueError("drums.mid has an invalid MIDI variable-length quantity")


def _read_midi_track(stream: BufferedReader, end: int) -> int | None:
    running_status = tick = 0
    initial_tempo = None
    while stream.tell() < end:
        tick += _midi_vlq(stream, end)
        status = _midi_byte(stream, end)
        if status < 0x80:
            if not running_status:
                raise ValueError("drums.mid has a data byte without MIDI running status")
            stream.seek(-1, 1)
            status = running_status
        if status < 0xF0:
            running_status = status
            data_length = 1 if status >> 4 in (0xC, 0xD) else 2
            for _ in range(data_length):
                if _midi_byte(stream, end) >= 0x80:
                    raise ValueError("drums.mid has a status byte in MIDI channel data")
            continue

        running_status = 0
        if status not in (0xF0, 0xF7, 0xFF):
            raise ValueError("drums.mid has an unsupported MIDI event status")
        subtype = _midi_byte(stream, end) if status == 0xFF else None
        length = _midi_vlq(stream, end)
        next_event = stream.tell() + length
        if subtype == 0x2F and length == 0 and next_event == end:
            return initial_tempo
        if subtype == 0x2F:
            break
        if next_event > end:
            raise ValueError("drums.mid has an event extending past the MIDI track")
        if subtype == 0x51:
            if length != 3 or not (tempo := int.from_bytes(stream.read(3), "big")):
                raise ValueError("drums.mid has an invalid MIDI tempo event")
            if tick == 0:
                initial_tempo = tempo
        if subtype == 0x58 and length != 4:
            raise ValueError("drums.mid has an invalid MIDI time signature")
        stream.seek(next_event)
    raise ValueError("drums.mid track is missing its end-of-track marker")


def _validate_wav(path: Path, *, channels: int, frames: int, silent: bool = False) -> None:
    frame_width = 2 * channels
    try:
        with wave.open(str(path), "rb") as audio:
            if (
                audio.getnchannels() != channels
                or audio.getsampwidth() != 2
                or audio.getframerate() != SAMPLE_RATE
                or audio.getnframes() != frames
            ):
                raise ValueError(f"unexpected PCM16 WAV format or frame count: {path.name}")
            actual_frames = 0
            while block := audio.readframes(65_536):
                if len(block) % frame_width:
                    raise ValueError(f"incomplete PCM16 frame: {path.name}")
                if silent and any(block):
                    raise ValueError(f"WAV contains nonzero samples: {path.name}")
                actual_frames += len(block) // frame_width
            if actual_frames != frames:
                raise ValueError(f"truncated PCM16 WAV data: {path.name}")
    except (wave.Error, EOFError) as error:
        raise ValueError(f"invalid WAV: {path.name}") from error


def _validate_chart(
    output_dir: Path, title: str, frames: int, bpm: float, measure: int, hit_count: int
) -> None:
    set_def = parse_set_def_text(_read_utf8_lf(output_dir / "set.def"))
    referenced_slots = tuple(slot for slot in set_def.slots if slot.file or slot.label)
    if (
        set_def.title != title
        or set_def.warnings
        or referenced_slots != (SetDefSlot(1, "Drums", "chart.dtx"),)
    ):
        raise ValueError("set.def does not contain the expected title and Drums chart reference")

    chart_text = _read_utf8_lf(output_dir / "chart.dtx", allow_bom=True)
    if any(
        (header := HEADER_RE.match(line.strip()))
        and line.lstrip().startswith("*")
        and len(header["key"]) == 5
        and header["key"][:3].isdigit()
        for line in chart_text.splitlines()
    ):
        raise ValueError("chart pattern directives must start with #")
    bpm_headers = [
        line
        for line in chart_text.splitlines()
        if (header := HEADER_RE.match(line.strip())) and header["key"].upper() == "BPM"
    ]
    if len(bpm_headers) != 1 or bpm_headers[0].partition(":")[0].strip() != "#BPM":
        raise ValueError("chart must declare exactly one base #BPM header")
    chart = parse_dtx_text(chart_text, chart_id="chart")
    if chart.title_text != title or chart.base_bpm != bpm or chart.bpm_events or chart.warnings:
        raise ValueError("chart title or constant BPM does not match the report")
    if chart.wav_table != {"01": "silence.wav", "02": "bgm.wav"}:
        raise ValueError("chart must reference silence.wav as WAV01 and bgm.wav as WAV02")
    if len(chart.bgm_events) != 1:
        raise ValueError("chart must contain exactly one channel 01 BGM event")
    bgm = chart.bgm_events[0]
    if (bgm.measure, bgm.position, bgm.note_id) != (0, 0.0, "02"):
        raise ValueError("chart BGM must trigger WAV02 at the start of measure zero")
    if any(event.lane_id not in _DRUM_LANES for event in chart.events):
        raise ValueError("chart contains a hit on an unsupported drum lane")
    if len(chart.events) != hit_count:
        raise ValueError(
            "chart hit count must match the report's MIDI notes minus converter losses"
        )
    if len({(event.measure, event.position, event.lane_id) for event in chart.events}) != hit_count:
        raise ValueError("chart contains duplicate drum hits in the same lane and cell")
    if any(event.note_id != "01" for event in chart.events):
        raise ValueError("drum notes must reference WAV01")
    if any(
        not math.isclose(event.position * 192, round(event.position * 192), abs_tol=1e-9)
        for event in chart.events
    ):
        raise ValueError("chart contains a note outside the 1/192 grid")
    audio_measure = final_measure_for_audio(frames, bpm)
    last_event_measure = max((event.measure for event in chart.events), default=0)
    if measure != max(audio_measure, last_event_measure) or chart.measure_lengths != {measure: 1.0}:
        raise ValueError("chart does not contain a final measure-length marker covering the mix")


def _validate_zip(output_dir: Path) -> None:
    try:
        with zipfile.ZipFile(output_dir / "package.zip") as archive:
            if sorted(archive.namelist()) != sorted(PACKAGE_MEMBERS):
                raise ValueError(
                    "package ZIP must contain exactly the five package files at its root"
                )
            for item in archive.infolist():
                path = output_dir / item.filename
                file_type = stat.S_IFMT(item.external_attr >> 16) if item.create_system == 3 else 0
                if file_type not in (0, stat.S_IFREG) or item.file_size != path.stat().st_size:
                    raise ValueError(f"invalid package ZIP member: {item.filename}")
                with archive.open(item) as member:
                    if hashlib.file_digest(member, "sha256").hexdigest() != hash_file(path):
                        raise ValueError(
                            f"package ZIP member differs from output file: {item.filename}"
                        )
    except (zipfile.BadZipFile, RuntimeError, zlib.error) as error:
        raise ValueError("invalid package ZIP") from error
