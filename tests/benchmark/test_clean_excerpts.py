import json
from hashlib import sha256

import pytest

from src.benchmark import recording_groups as groups


def digest(s):
    return sha256(s.encode()).hexdigest()


def test_allocation_groups_and_current_control(tmp_path):
    path = tmp_path / "control.json"
    sources = [digest(str(i)) for i in range(20)]
    ids = [groups.group_id(s) for s in sources]
    control = groups.allocate(
        sources + sources[:1],
        fixed={sources[0]},
        exposed={sources[1]},
        aliases={sources[2]: sources[1]},
        reserved={ids[3]: "separator"},
        evidence="fixture",
    )
    assert control == groups.allocate(
        reversed(sources),
        fixed={sources[0]},
        exposed={sources[1]},
        aliases={sources[2]: sources[1]},
        reserved={ids[3]: "separator"},
        evidence="fixture",
    )
    assert control.group(sources[1]) == control.group(sources[2])
    assert len(control.groups) == 19
    assert control.groups[ids[0]].split == "development"
    assert control.groups[ids[1]].exposed
    frozen = control.pilot()
    assert len(frozen) == 10 and set(frozen).isdisjoint(ids[:4])
    path.write_bytes(control.content())
    check = groups.check_holdout(path, frozen)
    assert check["allowed"] and check["groups"] == frozen
    control.groups[frozen[0]].exposed = True
    path.write_bytes(control.content())
    blocked = groups.check_holdout(path, frozen)
    assert not blocked["allowed"] and blocked["reason"] == "exposed"
    assert blocked["revision"] == sha256(path.read_bytes()).hexdigest() != check["revision"]
    assert blocked["groups"] == frozen
    control.groups[frozen[0]].exposed = False
    control.groups[frozen[0]].purpose = "other"
    path.write_bytes(control.content())
    assert groups.check_holdout(path, frozen)["reason"] == "reservation_conflict"
    assert not groups.check_holdout(path, [])["allowed"]


def test_no_untouched_groups():
    a, b = digest("a"), digest("b")
    c = groups.allocate(
        [a, b], fixed={a}, exposed={a, b}, aliases={}, reserved={}, evidence="history"
    )
    assert not c.pilot()
    with pytest.raises(ValueError):
        groups.allocate(
            [a, b], fixed=set(), exposed=set(), aliases={a: b, b: a}, reserved={}, evidence="x"
        )


def make_release(
    tmp_path,
    *,
    split="development",
    label="kick",
    quality="complete",
    vocabulary=None,
    mix_frames=88200,
    stem_delta=0,
):
    import wave

    from src.benchmark import clean_excerpts as ce
    from src.benchmark.input_view import FULL_MIX_INPUT_VIEW_ID, HTDEMUCS_INPUT_VIEW_ID

    path = tmp_path / "control.json"
    wav = tmp_path / "source.wav"
    stem = tmp_path / "stem.wav"
    for dest, frames in [(wav, mix_frames), (stem, mix_frames + stem_delta)]:
        with wave.open(str(dest), "wb") as file:
            file.setparams((1, 2, 44100, 0, "NONE", ""))
            file.writeframes(b"\x01\0" * frames)
    source = digest("original")
    key = groups.group_id(source)
    control = groups.Control(
        aliases={}, groups={key: groups.Allocation(split=split, exposed=True, evidence="history")}
    )
    path.write_bytes(control.content())
    rows = [
        dict(
            start_ms=a,
            end_ms=b,
            core_start_ms=c,
            core_end_ms=d,
            quality=quality,
            evidence="listening log" if quality == "complete" else "pending",
            complete_classes=(vocabulary or list(ce.CLASSES)) if quality == "complete" else [],
        )
        for a, b, c, d in [(0, 1100, 0, 1000), (900, 2000, 1000, 2000)]
    ]
    rec = ce.Source(
        source_sha256=source,
        source_id="song",
        chart_sha256=digest("chart"),
        events_sha256=digest("events"),
        duration_ms=2000,
        labels=[dict(ms=t, drum=label, native="lane") for t in (800, 890, 980)],
        shift_ms=50 if quality == "complete" else 0,
        correction_evidence="verified shift",
        decisions=rows,
        views=[
            dict(view=FULL_MIX_INPUT_VIEW_ID, path=wav),
            dict(view=HTDEMUCS_INPUT_VIEW_ID, path=stem, separator_sha256=digest("separator")),
        ],
    )
    return ce.build(tmp_path / "dataset", [rec], path, lineage=digest("fixture"))


@pytest.mark.parametrize("delta", [1, 896])
def test_stem_tail_stops_at_exact_mix_frame(tmp_path, delta):
    from src.benchmark.clean_excerpts import load

    # The last source frame falls just before the rounded 2000 ms endpoint.
    r = make_release(tmp_path, mix_frames=88199, stem_delta=delta)
    loaded = load(r.root, expected_id=r.release_id)
    clip = loaded.rows[-1]
    paths = [
        loaded.materialize(clip.example_id, tmp_path / str(i), view=v.view)
        for i, v in enumerate(clip.views)
    ]
    assert (paths[0] / "audio.wav").read_bytes() == (paths[1] / "audio.wav").read_bytes()
    assert (paths[0] / "labels.json").read_bytes() == (paths[1] / "labels.json").read_bytes()
    assert (paths[0] / "audio.wav").stat().st_size == 44 + 2 * (88199 - 39690)
    assert [v.frame_count for v in clip.views] == [88199, 88199 + delta]


@pytest.mark.parametrize("delta", [-1, 22051])
def test_reject_short_or_excessive_stem(tmp_path, delta):
    with pytest.raises(ValueError, match="duration"):
        make_release(tmp_path, stem_delta=delta)


def test_different_view_lengths_need_a_mix_clock(tmp_path):
    from src.benchmark.clean_excerpts import Recording

    r = make_release(tmp_path, stem_delta=896)
    data = r.manifest.recordings[0].model_dump()
    data["views"][0].update(view="second stem", separator_sha256=digest("another"))
    with pytest.raises(ValueError, match="duration"):
        Recording(**data)


def test_reload_checks_stored_frame_count(tmp_path):
    from src.benchmark.clean_excerpts import load

    r = make_release(tmp_path)
    r.manifest.recordings[0].views[1].frame_count += 1
    (r.root / "manifest.json").write_bytes(r.manifest.content())
    with pytest.raises(ValueError, match="frame count"):
        load(r.root)


def test_ingest_materialize_and_identity(tmp_path):
    import wave

    from src.benchmark import clean_excerpts as ce
    from src.benchmark.input_view import FULL_MIX_INPUT_VIEW_ID

    r = make_release(tmp_path)
    restored = ce.load(r.root, expected_id=r.release_id)
    assert restored.release_id == r.release_id
    examples = restored.examples("development", "benchmark")
    assert len(examples) == 2 and len({e.example_id for e in examples}) == 2
    assert len({e.recording_group_id for e in examples}) == 1
    assert all(len(e.views) == 2 for e in examples)
    assert not restored.examples("train", "training")
    material = restored.materialize(
        examples[1].example_id, tmp_path / "clip", view=FULL_MIX_INPUT_VIEW_ID
    )
    with wave.open(str(material / "audio.wav")) as f:
        assert f.getnframes() == 48510
    labels = json.loads((material / "labels.json").read_text())
    assert [e["ms"] for e in labels] == [40, 130]
    assert labels[0]["native"] == "lane"
    assert restored.summary()["annotated_ms"] == 2000
    changed = make_release(tmp_path, label="snare")
    assert changed.release_id != r.release_id
    assert (
        changed.examples("development", "benchmark")[0].reference_sha256
        != examples[0].reference_sha256
    )
    with pytest.raises(ValueError, match="release"):
        ce.load(r.root, expected_id=changed.release_id)
    next((r.root / "events").glob("*")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="digest"):
        ce.load(r.root)


def test_unknown_and_incomplete_labels(tmp_path):
    from src.benchmark import clean_excerpts as ce

    r = make_release(tmp_path, quality="unverified")
    assert r.summary()["outcome"] == "insufficient_clean_data"
    assert r.summary()["unverified_ms"] == 2000
    assert not r.examples("development", "benchmark")
    assert len(r.examples("development", "chart")) == 2
    train = make_release(tmp_path, split="train", vocabulary=["kick"])
    assert len(train.examples("train", "training", ["kick"])) == 2
    assert not train.examples("train", "training", ["snare"])
    assert not train.examples("train", "benchmark")
    with pytest.raises(ValueError):
        ce.Decision(
            start_ms=10,
            end_ms=10,
            core_start_ms=10,
            core_end_ms=10,
            quality="complete",
            complete_classes=["kick"],
            evidence="",
        )


def comparators(release):
    from dataclasses import replace

    from src.benchmark.prediction_artifact import render_prediction_artifact
    from src.benchmark.taxonomy import OAF_PREDICTION_MAP_ID
    from tests.benchmark.test_prediction_artifact import _muscriptor_prediction
    from tests.benchmark.test_prediction_artifact_coverage import _oaf_prediction

    r = release.manifest.recordings[0]
    result = {}
    for template in [_oaf_prediction(), _muscriptor_prediction()]:
        event = template.events[0]
        if event.common_class != "snare":
            event = replace(
                event,
                prediction_map_version=OAF_PREDICTION_MAP_ID,
                canonical_class="snare",
                common_class="snare",
                native=replace(
                    event.native,
                    native_class_id="midi_38",
                    model_output_bin=17,
                    native_midi_note=38,
                    native_metadata={"upstream_8hit_group_id": "snare"},
                ),
            )
        pred = replace(
            template,
            audio=replace(
                template.audio,
                source_audio_sha256=r.source_sha256,
                input_view_id=r.views[0].view,
                input_audio_sha256=r.views[0].sha256,
                audio_frame_count=88200,
                byte_length=176444,
            ),
            events=tuple(
                replace(event, native=replace(event.native, time_sec=t)) for t in [0.93, 1.02]
            ),
        )
        result[pred.descriptor.payload["backend_id"]] = {
            r.source_sha256: render_prediction_artifact(pred)
        }
    return result


def test_shared_span_both_comparators(tmp_path):
    from src.benchmark.excerpt_scoring import compare

    r = make_release(tmp_path, label="snare")
    models = comparators(r)
    path = tmp_path / "control.json"
    receipt = compare(r, path, models)
    assert receipt["outcome"] == "scored" and len(receipt["models"]) == 2
    for score in receipt["models"].values():
        assert score["tp"] == 2 and score["fp"] == 0 and score["fn"] == 1
        assert score["recordings"] == 1 and score["macro_f1"] == pytest.approx(0.8)
        cores = score["cores"]
        assert [c["tp"] for c in cores] == [2, 0]
        assert [c["fn"] for c in cores] == [0, 1]
        assert len({i for c in cores for i in c["prediction_ids"]}) == 2
    with pytest.raises(ValueError, match="both"):
        compare(r, path, {})
    with pytest.raises(ValueError, match="tolerance"):
        compare(r, path, models, tolerance_ms=101)
    with pytest.raises(ValueError, match="identity"):
        compare(r, path, dict(zip(models, reversed(list(models.values())))))
    no_data = make_release(tmp_path, quality="unverified")
    receipt = compare(no_data, path, {})
    assert receipt["outcome"] == "insufficient_clean_data" and not receipt["scored_groups"]
    assert (
        receipt["inference_groups"] == [] and receipt["holdout"]["reason"] == "no_untouched_groups"
    )


def test_first_release_report_and_private_replay(tmp_path, monkeypatch):
    from scripts import build_clean_excerpts as script
    from src.benchmark import clean_excerpts as ce

    fixture = make_release(tmp_path, quality="unverified")
    rec = fixture.manifest.recordings[0]
    root = tmp_path / "audit"
    root.mkdir()
    for suffix in ["", "-stem"]:
        (root / f"7{suffix}.wav").write_bytes((tmp_path / "source.wav").read_bytes())
    window = dict(state="measured", start_ms=0, end_ms=2000, offset_ms=21)
    row = dict(
        simfile_id=7,
        rank=1,
        source_sha256=rec.source_sha256,
        events_sha256=rec.events_sha256,
        chart_sha256=rec.chart_sha256,
        chart=[[500, "kick"]],
        duration_ms=2000,
        stem_sha256=rec.views[1].sha256,
        mix_sha256=rec.views[0].sha256,
        stem_view=rec.views[1].view,
        prediction={"events": [[222, "kick"]]},
        timing=dict(state="ambiguous", windows=[window]),
        proposals=[dict(reason="check_audio_revision")],
    )
    prepared = tmp_path / "prepared.json"
    prepared.write_text(
        json.dumps(
            dict(
                separator_lock_sha256=digest("sep"),
                rows=[
                    dict(
                        simfile_id=7,
                        input_manifest=dict(
                            source_audio_id="song",
                            source_audio_sha256=rec.source_sha256,
                            input_audio_sha256=rec.views[1].sha256,
                        ),
                    )
                ],
            )
        )
    )
    monkeypatch.setattr(script, "RANKED_SIMFILE_IDS", (7,))
    data = dict(rows=[row], stem_manifest_sha256=sha256(prepared.read_bytes()).hexdigest())
    path = root / "audit.json"
    path.write_text(json.dumps(data))
    monkeypatch.setattr(script, "AUDIT_SHA256", sha256(path.read_bytes()).hexdigest())
    output = tmp_path / "output"
    script.run(root, prepared, tmp_path / "control.json", output)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["outcome"] == "insufficient_clean_data" and summary["selected_ms"] == 2000
    receipt = json.loads((output / "receipt.json").read_text())
    assert receipt["models"] == {} and not receipt["holdout"]["allowed"]
    restored = ce.load(output / summary["release_id"])
    assert restored.events[rec.source_sha256][0].ms == 500
    assert restored.manifest.recordings[0].audit_flags == ["ambiguous", "check_audio_revision"]
    assert summary["unselected_ms"] == 0 and summary["recordings_without_excerpts"] == 0
    assert restored.rows[0].core_start_ms == 100
    assert restored.rows[0].quality == "unverified"
    assert "unverified" in (output / "index.html").read_text()
    assert "prediction" not in (restored.root / "manifest.json").read_text()
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="digest"):
        script.run(root, prepared, tmp_path / "control.json", output)


def test_pinned_holdout_and_authoritative_exposure(tmp_path):
    from src.benchmark import clean_excerpts as ce
    from src.benchmark.excerpt_scoring import compare

    path = tmp_path / "control.json"
    held = groups.group_id(digest("untouched"))
    r = make_release(tmp_path, quality="unverified")
    control, _ = groups.read_control(path)
    control.groups[held] = groups.Allocation(
        split="test", purpose=groups.PILOT, exposed=False, evidence="reservation"
    )
    path.write_bytes(control.content())
    frozen = ce.build(tmp_path / "pinned", [], path, lineage=digest("audit"))
    assert compare(frozen, path, {})["holdout"]["allowed"]
    control.groups[held].exposed = True
    path.write_bytes(control.content())
    check = compare(ce.load(frozen.root, expected_id=frozen.release_id), path, {})["holdout"]
    assert (
        check["reason"] == "exposed" and check["revision"] == sha256(path.read_bytes()).hexdigest()
    )
    assert not frozen.manifest.control.groups[held].exposed
    assert check["revision"] != frozen.manifest.control_revision
    assert frozen.summary()["quality"] == {"complete": 0, "excluded": 0, "unverified": 0}
    assert r.summary()["quality"]["excluded"] == 0


def test_context_matches_and_fp_ownership(tmp_path):
    from src.benchmark.clean_excerpts import Label
    from src.benchmark.excerpt_scoring import _owned_outcomes
    from src.benchmark.models import BenchmarkEvent

    release = make_release(tmp_path)
    core = release.rows[1]
    labels = [Label(ms=t, drum="kick") for t in (950, 1150)]
    preds = [BenchmarkEvent("a", t, "kick", "prediction") for t in (0.94, 1.02, 1.14, 1.3)]
    _, rows = _owned_outcomes("a", [core], labels, preds, 100)
    assert rows[0]["tp"] == 1 and rows[0]["fp"] == 2
    assert sorted(rows[0]["prediction_ids"]) == [1, 2, 3]
    _, rows = _owned_outcomes("a", [core], labels, preds[1:], 100)
    assert rows[0]["tp"] == 1 and rows[0]["fp"] == 1
    assert 0 not in rows[0]["prediction_ids"]


def test_reject_invalid_ingestion_and_keep_rests(tmp_path):
    from src.benchmark import clean_excerpts as ce

    release = make_release(tmp_path, split="train")
    rec = release.manifest.recordings[0]
    data = rec.model_dump(exclude={"views", "recording_group_id", "split", "reference_sha256"})
    data.update(
        views=[dict(view=rec.views[0].view, path=tmp_path / "source.wav")],
        labels=[],
        shift_ms=0,
        replaced=True,
    )
    path = tmp_path / "control.json"

    def build(**changes):
        return ce.build(
            tmp_path / "new", [ce.Source(**{**data, **changes})], path, lineage=digest("test")
        )

    rest = build()
    assert rest.summary()["empty_cores"] == 2 and rest.summary()["benchmark_excluded_empty"] == 2
    assert len(rest.examples("train", "training")) == 2 and not rest.examples("train", "benchmark")
    with pytest.raises(ValueError, match="vocabulary"):
        rest.examples("train", "training", [])
    with pytest.raises(ValueError, match="budget"):
        ce.build(
            tmp_path / "new", [ce.Source(**data)], path, lineage=digest("test"), budget_ms=1999
        )
    with pytest.raises(ValueError, match="replacement"):
        build(shift_ms=10)
    with pytest.raises(ValueError, match="evidence"):
        build(correction_evidence=None)
    with pytest.raises(ValueError, match="disjoint"):
        build(decisions=data["decisions"] * 2)
    with pytest.raises(ValueError, match="context"):
        build(decisions=[dict(data["decisions"][0], end_ms=1099)])
    with pytest.raises(ValueError, match="completeness"):
        build(decisions=[dict(data["decisions"][0], quality="excluded")])
    with pytest.raises(ValueError, match="identity"):
        build(views=[dict(view="stem", path=tmp_path / "source.wav")])
    with pytest.raises(ValueError, match="duration"):
        build(duration_ms=3000, decisions=data["decisions"][:1])
    with pytest.raises(ValueError, match="duplicate"):
        build(views=data["views"] * 2)
    with pytest.raises(ValueError, match="interval"):
        build(decisions=[dict(data["decisions"][0], core_end_ms=0)])


def test_rejected_rows_cannot_enter_clean_or_duplicate_recording_split(tmp_path):
    from src.benchmark import clean_excerpts as ce

    r = make_release(tmp_path, quality="excluded")
    assert r.summary()["excluded_ms"] == 2000 and r.summary()["annotated_ms"] == 0
    assert not r.examples("development", "benchmark")
    assert not r.examples("train", "training")
    assert r.rows[0].chart_sha256 == digest("chart")
    assert r.rows[0].events_sha256 == digest("events")
    assert r.rows[0].source_id == "song"
    manifest = r.manifest.model_dump()
    manifest["recordings"][0]["split"] = "train"
    with pytest.raises(ValueError, match="membership"):
        ce.Manifest(**manifest)


def test_latest_control_cannot_move_early_scoring_to_holdout(tmp_path):
    from src.benchmark.excerpt_scoring import compare

    r = make_release(tmp_path)
    path = tmp_path / "control.json"
    current, _ = groups.read_control(path)
    group = r.rows[0].recording_group_id
    current.groups[group] = groups.Allocation(
        split="test", exposed=False, purpose="other", evidence="reservation"
    )
    path.write_bytes(current.content())
    receipt = compare(r, path, {})
    assert receipt["outcome"] == "allocation_conflict" and not receipt["scored_groups"]
    with pytest.raises(ValueError):
        compare(r, path, {}, split="test")
    with pytest.raises(ValueError, match="conflicting"):
        groups.allocate(
            [digest("original")],
            fixed=set(),
            exposed={digest("original")},
            aliases={},
            reserved={group: "other"},
            evidence="conflict",
        )


def test_control_constraints_and_untouched_exclusion():
    key = groups.group_id(digest("song"))
    test = groups.Allocation(split="test", exposed=False, evidence="review", purpose=groups.PILOT)
    with pytest.raises(ValueError, match="aliases"):
        groups.Control(groups={key: test}, aliases={key: key})
    with pytest.raises(ValueError, match="purpose"):
        groups.Control(
            groups={key: groups.Allocation(split="test", exposed=False, evidence="review")},
            aliases={},
        )
    with pytest.raises(ValueError, match="too many"):
        groups.Control(groups={digest(str(i)): test for i in range(11)}, aliases={})
