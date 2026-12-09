import { readFileSync } from 'node:fs';
import { DTXFile, SoundChip } from './upstream/chart/dtx';
import { LaneMeasureNote } from './upstream/chart/note';
import { midiToDtx } from './upstream/midi/convert';
import { parseMidi } from './upstream/midi/parser';

interface ConversionRequest {
    midi_path: string;
    title: string;
    bpm: number;
    decoded_frames: number;
    sample_rate: number;
}

function convert(request: ConversionRequest) {
    if (!Number.isFinite(request.bpm) || request.bpm <= 0) {
        throw new Error('BPM must be a finite positive number');
    }
    if (!Number.isSafeInteger(request.decoded_frames) || request.decoded_frames <= 0 ||
        request.sample_rate !== 44_100) {
        throw new Error('Expected a positive decoded frame count at 44,100 Hz');
    }

    const parsed = parseMidi(readFileSync(request.midi_path));
    // The worker's chart clock starts at zero and uses a fixed BPM and 4/4 meter.
    if (parsed.tempoEvents.some((event) => event.tick !== 0) ||
        parsed.meterEvents.some((event) => event.tick !== 0 ||
            event.numerator !== 4 || event.denominator !== 4 ||
            event.notated32ndsPerQuarter !== 8)) {
        throw new Error('Expected constant-tempo MIDI in 4/4');
    }
    const result = midiToDtx(parsed, { bpm: request.bpm });
    const dtx = new DTXFile();
    dtx.title = request.title;
    dtx.bpm = result.bpm;
    dtx.soundChips = [
        new SoundChip('', 1, 100, 0, 'silence.wav'),
        new SoundChip('', 2, 100, 0, 'bgm.wav'),
    ];
    result.notes['01'] = [new LaneMeasureNote(0, '01', [{ noteID: '02', position: 0 }])];

    let bars = (request.decoded_frames / request.sample_rate) * result.bpm / 240;
    const nearestBar = Math.round(bars);
    if (Math.abs(bars - nearestBar) <= 1e-9) bars = nearestBar;

    // Keep the audio outro and any later measure reached by the converter's MIDI grid.
    const measureLengths = result.controls.measureLengths ?? new Map<number, number>();
    let finalMeasure = Math.max(0, Math.ceil(bars) - 1, ...measureLengths.keys());
    for (const lane of Object.values(result.notes)) {
        for (const group of lane) finalMeasure = Math.max(finalMeasure, group.measure);
    }
    if (!Number.isInteger(finalMeasure) || finalMeasure > 999) {
        throw new Error('Decoded audio and MIDI exceed the 1000-measure DTX range');
    }
    measureLengths.set(finalMeasure, 1);

    const warnings = [...result.warnings];
    const text = dtx.toDtxText(result.notes, {
        ...result.controls,
        measureLengths,
        onWarning: (warning) => warnings.push(warning),
    });
    return {
        dtx_text: text.replaceAll('\r\n', '\n') + '\n',
        bpm: result.bpm,
        collision_count: result.collisions,
        unmapped_count: result.unmappedNotes,
        warnings,
        final_measure: finalMeasure,
    };
}

try {
    const request = JSON.parse(readFileSync(0, 'utf8')) as ConversionRequest;
    process.stdout.write(JSON.stringify(convert(request)) + '\n');
} catch (error) {
    process.stderr.write(`DTX conversion failed: ${error instanceof Error ? error.message : error}\n`);
    process.exitCode = 1;
}
