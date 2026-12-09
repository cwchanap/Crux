import wave
from pathlib import Path
from zipfile import ZipFile

import mido
import pytest
from crux_client.contract import MIDI_RESOLUTION, PACKAGE_MEMBERS, SAMPLE_RATE
from crux_client.dtx_parser import parse_dtx_file
from crux_client.set_def_parser import parse_set_def_bytes
from crux_client.validation import _validate_chart

from src.benchmark.backends.base import NativeEvent
from src.transcribe.package import _convert_midi, write_package


def _native_event(onset: float, pitch: int | None) -> NativeEvent:
    return NativeEvent(
        time_sec=onset,
        native_class_id="irrelevant-to-packaging",
        model_output_bin=None,
        native_midi_note=pitch,
        native_metadata={},
        confidence=None,
        velocity_midi=25,
    )


def _write_mix(path: Path, frames: int) -> None:
    with wave.open(str(path), "wb") as mix:
        mix.setparams((2, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        mix.writeframes(bytes((frames - 1) * 4) + bytes((1, 0, 255, 255)))


def test_package_preserves_native_midi_and_converter_diagnostics(tmp_path: Path):
    bpm = 150
    frames = 6 * SAMPLE_RATE
    tick_seconds = 60 / bpm / MIDI_RESOLUTION
    decoded = tmp_path / "decoded.wav"
    _write_mix(decoded, frames)
    output = tmp_path / "output"
    events = [
        _native_event(1.4, 37),
        _native_event(604.51 * tick_seconds, 44),
        _native_event(604.49 * tick_seconds, 44),
        _native_event(605.20 * tick_seconds, 44),
        _native_event(606.0 * tick_seconds, 44),
        _native_event(0.9, 53),
        _native_event(1.2, 127),
        _native_event(3.0, None),
        _native_event(-0.01, 45),
        _native_event(6.0, 36),
        _native_event(6.9, 38),
        _native_event(float("nan"), 49),
    ]
    title = ': "Pulse; 波 Take 2!"'
    result = write_package(events, decoded, frames, bpm, '\x01 : "Pulse; 波\nTake 2!"\x7f', output)

    midi = mido.MidiFile(output / "drums.mid")
    assert midi.ticks_per_beat == 480
    assert [msg for msg in midi.tracks[0] if msg.type == "set_tempo"] == [
        mido.MetaMessage("set_tempo", time=0, tempo=400_000)
    ]
    assert [msg for msg in midi.tracks[0] if msg.type == "time_signature"] == [
        mido.MetaMessage("time_signature", time=0, numerator=4, denominator=4)
    ]
    note_ons = []
    active = {}
    tick = 0
    for msg in midi.tracks[1]:
        tick += msg.time
        if msg.type != "note_on":
            continue
        assert msg.channel == 9
        if msg.velocity:
            assert msg.velocity == 100
            assert msg.note not in active
            active[msg.note] = tick
            note_ons.append((tick, msg.note))
        else:
            assert tick > active.pop(msg.note)
    assert not active
    assert note_ons == [(604, 44), (605, 44), (606, 44), (1080, 53), (1440, 127), (1680, 37)]
    assert result.midi == {
        "resolution": 480,
        "initial_tempo_bpm": 150,
        "native_event_count": 12,
        "written_note_count": 6,
        "outside_source_count": 4,
        "invalid_pitch_count": 1,
        "same_pitch_tick_count": 1,
    }
    assert result.converter["bpm"] == 150
    assert result.converter["collision_count"] == 1
    assert result.converter["unmapped_count"] == 1
    assert result.converter["final_measure"] == 3
    assert len(result.warnings) >= 3
    assert any("outside the decoded source" in warning for warning in result.warnings)

    chart = parse_dtx_file(output / "chart.dtx")
    assert chart.title_text == title
    assert chart.base_bpm == 150
    assert chart.bpm_events == []
    assert chart.wav_table == {"01": "silence.wav", "02": "bgm.wav"}
    assert chart.measure_lengths == {3: 1}
    assert [(event.measure, event.position, event.note_id) for event in chart.bgm_events] == [
        (0, 0, "02")
    ]
    assert [
        (event.measure, event.position, event.lane_id, event.note_id) for event in chart.events
    ] == [
        (0, 60 / 192, "1B", "01"),
        (0, 61 / 192, "1B", "01"),
        (0, 108 / 192, "19", "01"),
        (0, 168 / 192, "12", "01"),
    ]
    set_definition = parse_set_def_bytes((output / "set.def").read_bytes(), source_name="set.def")
    assert set_definition.title == title
    assert set_definition.slots[0].file == "chart.dtx"
    assert set_definition.slots[0].label == "Drums"
    chart_bytes = (output / "chart.dtx").read_bytes()
    assert chart_bytes.startswith(b"\xef\xbb\xbf\n#TITLE:")
    assert b"\r" not in chart_bytes
    assert b"\r" not in (output / "set.def").read_bytes()
    assert (output / "bgm.wav").read_bytes() == decoded.read_bytes()
    with wave.open(str(output / "silence.wav"), "rb") as silence:
        assert (silence.getnchannels(), silence.getsampwidth(), silence.getframerate()) == (
            1,
            2,
            44_100,
        )
        assert silence.getnframes() == 4_410
        assert silence.readframes(4_411) == bytes(8_820)
    assert {path.name for path in output.iterdir()} == {*PACKAGE_MEMBERS, "package.zip"}
    with ZipFile(output / "package.zip") as archive:
        assert archive.namelist() == list(PACKAGE_MEMBERS)
        assert all(archive.read(name) == (output / name).read_bytes() for name in PACKAGE_MEMBERS)


@pytest.mark.parametrize(
    ("frames", "bpm", "onset", "expected_final"),
    [
        (44_100, 3.5762787, None, 0),
        (3_276_000, 42, None, 12),
        (3_276_001, 42, None, 13),
        (3_263_400, 120, None, 36),
        (3_263_400, 120.00000000324324, None, 36),
        (70_560, 150, 1919.4 / 1200, 1),
        (441_000, 24_000, 9.99, 999),
        (441_001, 24_000, None, None),
    ],
)
def test_package_outro_coverage_at_bar_and_measure_limits(
    tmp_path: Path, frames: int, bpm: float, onset: float | None, expected_final: int | None
):
    decoded = tmp_path / "decoded.wav"
    _write_mix(decoded, frames)
    output = tmp_path / "output"
    events = [] if onset is None else [_native_event(onset, 36)]
    if expected_final is None:
        with pytest.raises(ValueError, match="1000-measure DTX range"):
            write_package(events, decoded, frames, bpm, "", output)
        assert not output.exists()
        return

    result = write_package(events, decoded, frames, bpm, " \n\x01 ", output)
    chart = parse_dtx_file(output / "chart.dtx")
    midi = mido.MidiFile(output / "drums.mid")
    tempo = next(event.tempo for event in midi.tracks[0] if event.type == "set_tempo")
    assert result.midi["initial_tempo_bpm"] == mido.tempo2bpm(tempo)
    if bpm == 42:
        assert result.midi["initial_tempo_bpm"] != bpm
    assert chart.title == "Untitled"
    assert result.converter["final_measure"] == expected_final
    assert chart.measure_lengths == {expected_final: 1}
    _validate_chart(output, chart.title, frames, bpm, expected_final, len(chart.events))
    assert [(event.measure, event.position) for event in chart.events] == (
        [] if onset is None else [(expected_final, 0)]
    )
    assert [(event.measure, event.position, event.note_id) for event in chart.bgm_events] == [
        (0, 0, "02")
    ]


@pytest.mark.parametrize("duration", [1.5, 8])
def test_bridge_rejects_midi_outside_worker_timing_profile(tmp_path: Path, duration: float):
    midi_path = tmp_path / "drums.mid"
    midi = mido.MidiFile(ticks_per_beat=MIDI_RESOLUTION)
    track = midi.add_track()
    track.append(mido.MetaMessage("time_signature", numerator=3, denominator=4))
    track.append(mido.Message("note_on", channel=9, note=36, velocity=100, time=720))
    midi.save(midi_path)
    with pytest.raises(RuntimeError, match="constant-tempo MIDI in 4/4"):
        _convert_midi(midi_path, "Three quarters", 120, int(duration * SAMPLE_RATE))


def test_package_rejects_a_midi_onset_quantized_past_measure_999(tmp_path: Path):
    decoded = tmp_path / "decoded.wav"
    _write_mix(decoded, 441_000)
    with pytest.raises(RuntimeError, match="1000-measure DTX range"):
        write_package(
            [_native_event(9.99999, 36)], decoded, 441_000, 24_000, "Test", tmp_path / "out"
        )


def test_package_preserves_preexisting_files(tmp_path: Path):
    decoded = tmp_path / "decoded.wav"
    _write_mix(decoded, 1)
    output = tmp_path / "output"
    output.mkdir()
    existing = output / "chart.dtx"
    existing.write_bytes(b"keep existing chart")

    with pytest.raises(ValueError, match="already contains package files"):
        write_package([], decoded, 1, 120, "Song", output)

    assert list(output.iterdir()) == [existing]
    assert existing.read_bytes() == b"keep existing chart"
