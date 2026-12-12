"""Two tiny recording groups with a correction confined to the training split."""

from experiments.hpa1061.dataset_fixture import AUDIO, CHART, fixture_files
from src.benchmark import clean_excerpts as ce
from src.benchmark import recording_groups as groups
from src.benchmark.artifact_io import publish_immutable_file
from src.benchmark.backend_identity import sha256_hex
from src.benchmark.hub_dataset import Inputs
from src.benchmark.input_view import FULL_MIX_INPUT_VIEW_ID, HTDEMUCS_INPUT_VIEW_ID
from src.benchmark.reference_timing import NativeReferenceEvent, render_reference_events


def fixture(root, version):
    if version not in (1, 2):
        raise ValueError("unknown fixture version")
    data = fixture_files(1)
    control = groups.Control(aliases={}, groups={})
    sources = []
    cache = root / "cache"
    for sid, split in enumerate(("train", "development"), 1):
        audio = data[AUDIO][:-2] + bytes([sid, 0])
        chart = data[CHART].replace(b"00011", b"00013")
        source, original = sha256_hex(audio), sha256_hex(chart)
        for digest, body in [(source, audio), (original, chart)]:
            publish_immutable_file(cache / "sha256" / digest[:2] / digest, body)
        control.groups[groups.group_id(source)] = groups.Allocation(
            split=split, exposed=True, evidence="Generated test signal"
        )
        key = f"{sid}/audio/click.wav"
        native = NativeReferenceEvent(
            sid,
            f"{sid}/annotations/click.dtx",
            original,
            key,
            source,
            0,
            0,
            0.0,
            "13",
            "01",
            0.0,
            0.0,
        )
        timing = render_reference_events([native])
        publish_immutable_file(root / "events" / (sha256_hex(timing) + ".jsonl"), timing)
        corrected = split == "train" and version == 2
        wav = root / f"{sid}.wav"
        stem = root / f"{sid}-stem.wav"
        publish_immutable_file(wav, audio)
        publish_immutable_file(stem, audio[:-2] + bytes([sid + 2, 0]))
        sources.append(
            ce.Source(
                source_sha256=source,
                source_id=key,
                chart_sha256=original,
                events_sha256=sha256_hex(timing),
                duration_ms=100,
                labels=[dict(ms=0, drum="snare" if corrected else "kick")],
                replaced=corrected,
                correction_evidence="Synthetic correction case" if corrected else None,
                decisions=[
                    dict(
                        start_ms=0,
                        end_ms=100,
                        core_start_ms=0,
                        core_end_ms=100,
                        quality="complete",
                        complete_classes=list(ce.CLASSES),
                        evidence="Controlled synthetic one-hit fixture",
                    )
                ],
                views=[
                    dict(view=FULL_MIX_INPUT_VIEW_ID, path=wav),
                    dict(
                        view=HTDEMUCS_INPUT_VIEW_ID,
                        path=stem,
                        separator_sha256=sha256_hex(b"synthetic stem stand-in, no inference"),
                    ),
                ],
            )
        )
    path = root / "control.json"
    publish_immutable_file(path, control.content())
    release = ce.build(
        root / "dataset", sources, path, lineage=sha256_hex(b"crux-transport-fixture")
    )
    return Inputs(release.root, cache, cache, root / "events")
