"""Immutable, model-neutral references on the source clock. No annotation by inference."""

import wave
from collections import Counter
from io import BytesIO
from pathlib import Path
from typing import Literal, get_args

from pydantic import Field, model_validator

from src.benchmark.artifact_io import publish_immutable_file, read_regular_file_no_follow
from src.benchmark.backend_identity import canonical_json_bytes, sha256_hex, strict_json_loads
from src.benchmark.input_view import FULL_MIX_INPUT_VIEW_ID, parse_canonical_wav
from src.benchmark.recording_groups import Control, Digest, Record, Split, Text, read_control
from src.benchmark.separators import STEM_MAX_DURATION_DELTA_RATIO, STEM_MAX_DURATION_DELTA_SECONDS
from src.benchmark.taxonomy import CommonDrumClass

CLASSES = get_args(CommonDrumClass)
CONTEXT_MS = 100
PCM_RATE = 44100  # Enforced by parse_canonical_wav for every stored view.
SPLITS = get_args(Split)


class Label(Record):
    ms: int
    drum: CommonDrumClass
    native: Text | None = None


class Decision(Record):
    """The entire context interval must be reviewed for every declared class."""

    start_ms: int = Field(ge=0)
    end_ms: int
    core_start_ms: int
    core_end_ms: int
    quality: Literal["complete", "unverified", "excluded"]
    complete_classes: list[CommonDrumClass]
    evidence: Text

    @model_validator(mode="after")
    def validate_interval(self):
        if not self.start_ms <= self.core_start_ms < self.core_end_ms <= self.end_ms:
            raise ValueError("invalid half-open interval")
        if bool(self.complete_classes) != (self.quality == "complete"):
            raise ValueError("completeness requires evidence and a declared vocabulary")
        return self

    def contains(self, ms):
        return self.core_start_ms <= ms < self.core_end_ms


class AudioView(Record):
    view: Text
    separator_sha256: Digest | None = None

    @model_validator(mode="after")
    def require_identity(self):
        if self.view != FULL_MIX_INPUT_VIEW_ID and not self.separator_sha256:
            raise ValueError("derived audio requires preprocessing identity")
        return self


class InputView(AudioView):
    path: Path


class StoredView(AudioView):
    sha256: Digest
    frame_count: int = Field(gt=0)


class Provenance(Record):
    source_sha256: Digest
    source_id: Text
    chart_sha256: Digest
    events_sha256: Digest
    duration_ms: int = Field(gt=0)
    decisions: list[Decision]
    audit_flags: list[Text] = Field(default_factory=list)
    shift_ms: int = 0
    correction_evidence: Text | None = None
    replaced: bool = False

    @model_validator(mode="after")
    def validate_ranges(self):
        if self.shift_ms and self.replaced:
            raise ValueError("replacement labels are already on the source clock")
        if (self.shift_ms or self.replaced) and (
            not self.correction_evidence or not any(d.quality == "complete" for d in self.decisions)
        ):
            raise ValueError("corrections require accepted evidence")
        last = 0
        for d in self.decisions:
            if d.core_start_ms < last or d.end_ms > self.duration_ms:
                raise ValueError("ordered disjoint cores within recording required")
            if d.start_ms > max(0, d.core_start_ms - CONTEXT_MS) or d.end_ms < min(
                self.duration_ms, d.core_end_ms + CONTEXT_MS
            ):
                raise ValueError("insufficient context")
            last = d.core_end_ms
        return self


class Source(Provenance):
    views: list[InputView] = Field(min_length=1)
    labels: list[Label]


class Recording(Provenance):
    views: list[StoredView] = Field(min_length=1)
    reference_sha256: Digest
    recording_group_id: Digest
    split: Split

    @property
    def source_frames(self):
        return next(
            (v.frame_count for v in self.views if v.view == FULL_MIX_INPUT_VIEW_ID),
            self.views[0].frame_count,
        )

    @model_validator(mode="after")
    def validate_view_lengths(self):
        frames = self.source_frames
        if round(frames / PCM_RATE * 1000) != self.duration_ms:
            raise ValueError("source duration mismatch")
        # Verified separators can leave trailing samples. Never invent missing audio.
        tail_limit = 0
        if any(v.view == FULL_MIX_INPUT_VIEW_ID for v in self.views):
            tail_limit = max(
                PCM_RATE * STEM_MAX_DURATION_DELTA_SECONDS, frames * STEM_MAX_DURATION_DELTA_RATIO
            )
        if any(not 0 <= v.frame_count - frames <= tail_limit for v in self.views):
            raise ValueError("derived view duration mismatch")
        return self


class Example(Decision):
    example_id: Digest
    source_id: Text
    chart_sha256: Digest
    events_sha256: Digest
    source_sha256: Digest
    reference_sha256: Digest
    recording_group_id: Digest
    split: Split
    views: list[StoredView]
    allowed_use: list[Literal["chart", "benchmark", "training"]]


class Manifest(Record):
    version: Literal["crux.excerpts/v1"] = "crux.excerpts/v1"
    lineage: Digest
    control: Control
    control_revision: Digest
    recordings: list[Recording]
    excerpt_cap: int = Field(ge=0)
    budget_ms: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_membership(self):
        seen = set()
        for r in self.recordings:
            key = self.control.group(r.source_sha256)
            if (
                r.recording_group_id != key
                or key not in self.control.groups
                or self.control.groups[key].split != r.split
            ):
                raise ValueError("inconsistent split membership")
            if r.source_sha256 in seen or len({v.view for v in r.views}) != len(r.views):
                raise ValueError("duplicate recording or view")
            seen.add(r.source_sha256)
        if (
            sum(len(r.decisions) for r in self.recordings) > self.excerpt_cap
            or sum(duration(r.decisions) for r in self.recordings) > self.budget_ms
        ):
            raise ValueError("review budget exceeded")
        return self


def spans(decisions):
    """Union of context intervals. Cores are separately owned."""
    result = []
    for start, end in sorted((d.start_ms, d.end_ms) for d in decisions):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


def duration(decisions):
    return sum(b - a for a, b in spans(decisions))


def allowed_uses(row, decision, events):
    uses = ["chart"]
    if decision.quality == "complete":
        if row.split == "train":
            uses.append("training")
        if set(decision.complete_classes) == set(CLASSES) and any(
            decision.contains(e.ms) for e in events
        ):
            uses.append("benchmark")
    return uses


def _read(path, digest):
    data = read_regular_file_no_follow(path)
    if sha256_hex(data) != digest:
        raise ValueError("file digest mismatch")
    return data


def _wav(root, view):
    data = _read(root / "audio" / (view.sha256 + ".wav"), view.sha256)
    wav = parse_canonical_wav(data, None)
    if wav.audio_frame_count != view.frame_count:
        raise ValueError("WAV frame count mismatch")
    return data


class Release:
    def __init__(self, root, manifest, events, *, recordings=None):
        self.root = root
        self.manifest = manifest
        self.release_id = sha256_hex(manifest.content())
        self.events = events
        self.rows = []
        self.recordings = manifest.recordings if recordings is None else recordings
        for r in self.recordings:
            for d in r.decisions:
                identity = [r.source_sha256, r.chart_sha256, d.core_start_ms, d.core_end_ms]
                self.rows.append(
                    Example(
                        **d.model_dump(),
                        example_id=sha256_hex(canonical_json_bytes(identity)),
                        source_sha256=r.source_sha256,
                        source_id=r.source_id,
                        chart_sha256=r.chart_sha256,
                        events_sha256=r.events_sha256,
                        reference_sha256=r.reference_sha256,
                        recording_group_id=r.recording_group_id,
                        split=r.split,
                        views=r.views,
                        allowed_use=allowed_uses(r, d, events[r.source_sha256]),
                    )
                )

    def examples(self, split, use, vocabulary=CLASSES):
        required = set(vocabulary)
        if (
            split not in SPLITS
            or use not in {"chart", "training", "benchmark"}
            or not required
            or not required <= set(CLASSES)
        ):
            raise ValueError("invalid split, use or vocabulary")
        return [
            e
            for e in self.rows
            if e.split == split
            and use in e.allowed_use
            and (use == "chart" or required <= set(e.complete_classes))
        ]

    def materialize(self, example_id, destination, *, view):
        example = next(e for e in self.rows if e.example_id == example_id)
        recording = next(
            r for r in self.manifest.recordings if r.source_sha256 == example.source_sha256
        )
        selected = next(v for v in example.views if v.view == view)
        data = _wav(self.root, selected)
        audio = BytesIO()
        with wave.open(BytesIO(data), "rb") as src, wave.Wave_write(audio) as dst:
            rate = src.getframerate()
            first = (example.start_ms * rate + 999) // 1000
            stop = min(recording.source_frames, (example.end_ms * rate + 999) // 1000)
            src.setpos(first)
            dst.setparams(src.getparams())
            dst.writeframes(src.readframes(stop - first))
        labels = [
            dict(e.model_dump(), ms=e.ms - example.start_ms)
            for e in self.events[example.source_sha256]
            if example.start_ms <= e.ms < example.end_ms
        ]
        destination.mkdir(parents=True, exist_ok=False)
        publish_immutable_file(destination / "audio.wav", audio.getvalue())
        publish_immutable_file(
            destination / "labels.json", canonical_json_bytes(labels, trailing_newline=True)
        )
        publish_immutable_file(
            destination / "example.json",
            canonical_json_bytes(
                dict(
                    release_id=self.release_id,
                    example=example.model_dump(),
                    view=view,
                    first_frame=first,
                    local_core_ms=[
                        example.core_start_ms - example.start_ms,
                        example.core_end_ms - example.start_ms,
                    ],
                ),
                trailing_newline=True,
            ),
        )
        return destination

    def summary(self):
        recordings = self.recordings
        splits = {}
        for split in SPLITS:
            rows = self.examples(split, "chart")
            splits[split] = dict(
                examples=len(rows),
                groups=len({x.recording_group_id for x in rows}),
                benchmark=len(self.examples(split, "benchmark")),
                training=len(self.examples(split, "training")),
            )
        clean = any(s["benchmark"] for s in splits.values())
        by_quality = {
            q: sum(duration(d for d in r.decisions if d.quality == q) for r in recordings)
            for q in ("complete", "unverified", "excluded")
        }
        empty = [
            e for e in self.rows if not any(e.contains(t.ms) for t in self.events[e.source_sha256])
        ]
        audited = sum(r.duration_ms for r in recordings)
        selected = sum(duration(r.decisions) for r in recordings)
        return dict(
            release_id=self.release_id,
            recordings=len(recordings),
            groups=len({r.recording_group_id for r in recordings}),
            splits=splits,
            quality={q: sum(e.quality == q for e in self.rows) for q in by_quality},
            audited_ms=audited,
            unselected_ms=audited - selected,
            recordings_without_excerpts=sum(not r.decisions for r in recordings),
            annotated_ms=by_quality["complete"],
            unverified_ms=by_quality["unverified"],
            excluded_ms=by_quality["excluded"],
            selected_ms=selected,
            excerpt_cap=self.manifest.excerpt_cap,
            budget_ms=self.manifest.budget_ms,
            core_classes=Counter(
                event.drum
                for e in self.rows
                for event in self.events[e.source_sha256]
                if e.contains(event.ms)
            ),
            empty_cores=len(empty),
            benchmark_excluded_empty=sum(
                e.quality == "complete" and set(e.complete_classes) == set(CLASSES) for e in empty
            ),
            outcome="available" if clean else "insufficient_clean_data",
        )


def read_manifest(raw, *, expected_id=None):
    """Check the frozen manifest before choosing which referenced objects to read."""
    manifest = Manifest.model_validate(strict_json_loads(raw))
    if raw != manifest.content() or (expected_id is not None and expected_id != sha256_hex(raw)):
        raise ValueError("unrecognized or changed release")
    return manifest


def parse_labels(data):
    return [Label.model_validate(strict_json_loads(line)) for line in data.splitlines()]


def load(root, *, expected_id=None, sources=None, view=None):
    raw = read_regular_file_no_follow(root / "manifest.json")
    manifest = read_manifest(raw, expected_id=expected_id)
    events = {}
    selected = []
    for row in manifest.recordings:
        if sources is not None and row.source_sha256 not in sources:
            continue
        if view is not None:
            views = [v for v in row.views if v.view == view]
            if not views:
                raise ValueError("requested view is absent")
            # Keep the original mix clock for stem-only materialization.
            row = row.model_copy(update={"views": views})
        selected.append(row)
        for stored in row.views:
            _wav(root, stored)
        data = _read(root / "events" / (row.reference_sha256 + ".jsonl"), row.reference_sha256)
        events[row.source_sha256] = parse_labels(data)
    if sources is not None and set(events) != set(sources):
        raise ValueError("requested source is absent")
    return Release(root, manifest, events, recordings=selected)


def build(parent, sources, control_path, *, lineage, excerpt_cap=8, budget_ms=240000):
    """Ingest originals once. A replacement supplies all events in source time."""
    control, revision = read_control(control_path)
    recordings = []
    files = {}
    for source in sources:
        key = control.group(source.source_sha256)
        views = []
        for v in source.views:
            content = read_regular_file_no_follow(v.path)
            digest = sha256_hex(content)
            wav = parse_canonical_wav(content, None)
            files["audio/" + digest + ".wav"] = v.path
            views.append(
                StoredView(
                    view=v.view,
                    sha256=digest,
                    separator_sha256=v.separator_sha256,
                    frame_count=wav.audio_frame_count,
                )
            )
        events = b"".join(
            canonical_json_bytes(
                dict(e.model_dump(), ms=e.ms + source.shift_ms), trailing_newline=True
            )
            for e in sorted(source.labels, key=lambda e: (e.ms, e.drum))
        )
        reference = sha256_hex(events)
        files["events/" + reference + ".jsonl"] = events
        recordings.append(
            Recording(
                **source.model_dump(exclude={"labels", "views"}),
                views=views,
                recording_group_id=key,
                split=control.groups[key].split,
                reference_sha256=reference,
            )
        )
    manifest = Manifest(
        lineage=lineage,
        control_revision=revision,
        control=control,
        recordings=recordings,
        excerpt_cap=excerpt_cap,
        budget_ms=budget_ms,
    )
    root = parent / sha256_hex(manifest.content())
    for name, value in files.items():
        data = read_regular_file_no_follow(value) if isinstance(value, Path) else value
        publish_immutable_file(root / name, data)
    publish_immutable_file(root / "manifest.json", manifest.content())
    return load(root, expected_id=root.name)
