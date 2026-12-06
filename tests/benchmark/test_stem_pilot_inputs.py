import json
import shutil
import wave
from dataclasses import replace
from errno import ENOSPC
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.benchmark import stem_pilot_inputs as pilot
from src.benchmark.corpus_cache import CacheBodyReadError, ResolvedSourceAudio
from src.benchmark.input_view import load_materialized_audio, materialize_derived_audio
from src.benchmark.separators import SeparatedStem, StemQc


def _wav(sample=1):
    body = BytesIO()
    with wave.open(body, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(44100)
        wav.writeframes(sample.to_bytes(2, "little") * 64)
    return body.getvalue()


@pytest.fixture
def pilot_fixture(tmp_path, monkeypatch):
    scope = tmp_path / "scope.json"
    scope.write_text(
        json.dumps(
            {
                "ranked_simfile_ids": list(pilot.RANKED_SIMFILE_IDS),
                "reference_manifest_sha256": pilot.REFERENCE_MANIFEST_SHA256,
                "reference_timing_manifest_sha256": pilot.TIMING_MANIFEST_SHA256,
            }
        )
    )
    monkeypatch.setattr(pilot, "SCOPE_SHA256", pilot.sha256_hex(scope.read_bytes()))
    cache = tmp_path / "cache"
    sources = {}
    reference_rows = []
    for simfile_id in pilot.RANKED_SIMFILE_IDS:
        key = f"{simfile_id}/song.ogg"
        content = f"source for {simfile_id}".encode()
        digest = pilot.sha256_hex(content)
        path = cache / "sha256" / digest[:2] / digest
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        sources[key] = ResolvedSourceAudio(path, key, digest, 64 / 44100, content)
        reference_rows.append(
            SimpleNamespace(
                view=SimpleNamespace(simfile_id=simfile_id, eligibility_status="eligible"),
                source_row={"source_audio_key": key, "source_audio_content_hash": digest},
            )
        )
    references = SimpleNamespace(
        rows=reference_rows, manifest_sha256=pilot.REFERENCE_MANIFEST_SHA256
    )
    timing = SimpleNamespace(manifest_sha256=pilot.TIMING_MANIFEST_SHA256)
    monkeypatch.setattr(pilot, "load_reference_set_manifest", lambda _: references)
    monkeypatch.setattr(pilot, "load_reference_timing_manifest", lambda _: timing)
    monkeypatch.setattr(
        pilot,
        "preflight_reference_mappings",
        lambda *_args, **_kwargs: dict.fromkeys(pilot.RANKED_SIMFILE_IDS, 1),
    )
    monkeypatch.setattr(pilot.CacheIndexStore, "load", lambda _: object())
    monkeypatch.setattr(
        pilot,
        "resolve_source_audio",
        lambda row, *_args, **_kwargs: sources[row["source_audio_key"]],
    )

    def attest(lock, _python, _models):
        ident = (
            pilot.SPLEETER_SEPARATOR_ID
            if lock.name.startswith("spleeter")
            else pilot.HTDEMUCS_SEPARATOR_ID
        )
        return SimpleNamespace(
            lock=SimpleNamespace(separator_id=ident, sha256=pilot.sha256_hex(lock.name.encode())),
            close=lambda: None,
        )

    monkeypatch.setattr(pilot, "attest_separator_runtime", attest)
    monkeypatch.setattr(pilot, "revalidate_separator_model_root", lambda runtime: None)
    calls = []
    failures = set()
    qc = StemQc(44100, 64, 1, 64 / 44100, -12.0, 0.4, False)
    wav_by_view = {"full_mix": _wav(1), "spleeter": _wav(2), "htdemucs": _wav(3)}

    def separate(path, *, source_audio_sha256, source_duration_sec, runtime, cache_root):
        name = runtime.lock.separator_id
        calls.append((name, source_audio_sha256))
        if (name, source_audio_sha256) in failures:
            raise pilot.SeparatorExecutionError("stem_duration_mismatch")
        native = cache_root / "native" / name / source_audio_sha256 / runtime.lock.sha256
        hit = native.exists()
        native.parent.mkdir(parents=True, exist_ok=True)
        wav = wav_by_view["spleeter" if name == pilot.SPLEETER_SEPARATOR_ID else "htdemucs"]
        if not hit:
            native.write_bytes(wav)
        return SeparatedStem(
            name, source_audio_sha256, runtime.lock.sha256, native, pilot.sha256_hex(wav), qc, hit
        )

    def canonical(source, path, *, input_root, input_view_id, max_input_audio_frames, content=None):
        path.write_bytes(wav_by_view["full_mix"] if content is None else content)
        return load_materialized_audio(
            path,
            source_audio_id=source.source_audio_id,
            source_audio_sha256=source.source_audio_sha256,
            input_view_id=input_view_id,
            max_input_audio_frames=max_input_audio_frames,
        )

    monkeypatch.setattr(pilot, "run_spleeter_drums", separate)
    monkeypatch.setattr(pilot, "run_htdemucs_drums", separate)
    monkeypatch.setattr(pilot, "materialize_full_mix_audio", canonical)
    monkeypatch.setattr(
        pilot,
        "materialize_derived_audio",
        lambda source, stem, path, **kw: canonical(source, path, content=stem, **kw),
    )
    kwargs = dict(
        scope=scope,
        reference_manifest=tmp_path / "reference",
        timing_manifest=tmp_path / "timing" / "manifest",
        cache_dir=cache,
        output_root=tmp_path / "prepared",
        spleeter_lock=tmp_path / "spleeter-lock",
        spleeter_interpreter=tmp_path / "sp",
        spleeter_model_root=tmp_path / "sp-models",
        htdemucs_lock=tmp_path / "htdemucs-lock",
        htdemucs_interpreter=tmp_path / "ht",
        htdemucs_model_root=tmp_path / "ht-models",
    )
    return SimpleNamespace(
        kwargs=kwargs,
        sources=sources,
        calls=calls,
        failures=failures,
        references=references,
        wav_by_view=wav_by_view,
    )


def _metrics(manifest):
    return json.loads(manifest.with_name("preparation-metrics.json").read_bytes())


@pytest.mark.parametrize("limit", [None, 3])
def test_prep_selects_frozen_rank_prefix_in_all_views(pilot_fixture, limit):
    f = pilot_fixture
    paths = pilot.prepare_stem_pilot_inputs(**f.kwargs, limit=limit)
    expected = pilot.RANKED_SIMFILE_IDS[:limit]
    assert set(paths) == {"full_mix", "spleeter", "htdemucs"}
    assert len(f.calls) == len(expected) * 2
    for name, path in paths.items():
        prepared = pilot.load_prepared_input_manifest(path)
        assert tuple(row.simfile_id for row in prepared.rows) == expected
        assert [row.rank for row in prepared.rows] == list(range(1, len(expected) + 1))
        assert (prepared.separator_lock_sha256 is None) == (name == "full_mix")
        assert all(row.input_manifest is not None for row in prepared.rows)
        metrics = _metrics(path)
        assert metrics["prepared_manifest_sha256"] == prepared.sha256
        for record in metrics["rows"]:
            assert record["disposition"] == "ready"
            assert record["canonical_bytes"] == len(f.wav_by_view[name])
            manifest = record["input_manifest"]
            assert manifest["input_audio_sha256"] == pilot.sha256_hex(f.wav_by_view[name])
            assert (path.parent / manifest["input_audio_path"]).read_bytes() == f.wav_by_view[name]
            if name != "full_mix":
                assert record["cache_hit"] is False
                assert record["cold_separation_seconds"] >= 0
                assert record["qc"]["sample_rate"] == 44100


@pytest.mark.parametrize("field", ["scope", "reference", "limit"])
def test_prep_rejects_bad_lineage_and_limits_before_separation(pilot_fixture, field):
    f = pilot_fixture
    limit = 3
    if field == "scope":
        f.kwargs["scope"].write_bytes(b"{}")
    elif field == "reference":
        f.references.manifest_sha256 = "0" * 64
    else:
        limit = 31
    with pytest.raises(ValueError, match="scope digest|reference or timing|limit"):
        pilot.prepare_stem_pilot_inputs(**f.kwargs, limit=limit)
    assert not f.calls


def test_progress_checkpoint_preserves_cold_cost_and_native_cache(pilot_fixture, monkeypatch):
    f = pilot_fixture
    original = pilot.materialize_derived_audio

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(pilot, "materialize_derived_audio", interrupted)
    with pytest.raises(KeyboardInterrupt):
        pilot.prepare_stem_pilot_inputs(**f.kwargs, limit=3)
    root = f.kwargs["output_root"] / "spleeter"
    manifest = root / "prepared-input-manifest.json"
    assert not manifest.exists()
    partial = _metrics(manifest)["rows"][0]
    assert partial["disposition"] == "separated"
    assert partial["cache_hit"] is False
    assert partial["cold_separation_seconds"] >= 0
    monkeypatch.setattr(pilot, "materialize_derived_audio", original)
    paths = pilot.prepare_stem_pilot_inputs(**f.kwargs, limit=3)
    final = _metrics(paths["spleeter"])["rows"][0]
    assert final["disposition"] == "ready"
    assert final["cold_separation_seconds"] == partial["cold_separation_seconds"]
    assert final["cache_hit"] is False
    assert final["stem_sha256"] == partial["stem_sha256"]
    prior_metrics = manifest.with_name("preparation-metrics.json").read_bytes()
    calls = list(f.calls)
    pilot.prepare_stem_pilot_inputs(**f.kwargs, limit=3)
    assert calls == f.calls
    assert manifest.with_name("preparation-metrics.json").read_bytes() == prior_metrics

    # The row checkpoint can arrive in a restored VM before its retained WAV.
    row = pilot.load_prepared_input_manifest(manifest).rows[0]
    canonical_file = root / row.input_manifest.input_audio_path
    canonical_file.unlink()
    pilot.prepare_stem_pilot_inputs(**f.kwargs, limit=3)
    assert canonical_file.read_bytes() == f.wav_by_view["spleeter"]
    assert manifest.with_name("preparation-metrics.json").read_bytes() == prior_metrics

    # An independent population shares native stems but did not measure their cold cost.
    f.kwargs["output_root"] = root.parent / "second-population"
    other = pilot.prepare_stem_pilot_inputs(**f.kwargs, limit=1)
    cached = _metrics(other["spleeter"])["rows"][0]
    assert cached["cache_hit"] is True and cached["cold_separation_seconds"] is None


def test_failure_membership_and_changed_lock(pilot_fixture):
    f = pilot_fixture
    simfile_id = pilot.RANKED_SIMFILE_IDS[1]
    f.failures.add(
        (pilot.SPLEETER_SEPARATOR_ID, f.sources[f"{simfile_id}/song.ogg"].source_audio_sha256)
    )
    paths = pilot.prepare_stem_pilot_inputs(**f.kwargs, limit=3)
    prepared = pilot.load_prepared_input_manifest(paths["spleeter"])
    failed = prepared.rows[1]
    assert (failed.rank, failed.simfile_id, failed.failure_code, failed.input_manifest) == (
        2,
        simfile_id,
        "stem_duration_mismatch",
        None,
    )
    assert len(prepared.rows) == 3
    progress = paths["spleeter"].with_name("preparation-metrics.json")
    frozen = progress.read_bytes()
    f.kwargs["spleeter_lock"] = Path("spleeter-new-lock")
    with pytest.raises(ValueError, match="separator lock mismatch"):
        pilot.prepare_stem_pilot_inputs(**f.kwargs, limit=3)
    assert progress.read_bytes() == frozen


def test_separator_storage_failure_leaves_preparation_resumable(pilot_fixture, monkeypatch):
    f = pilot_fixture
    separate = pilot.run_spleeter_drums

    def unavailable(*_args, **_kwargs):
        raise pilot.SeparatorExecutionError("stem_publish_failed")

    monkeypatch.setattr(pilot, "run_spleeter_drums", unavailable)
    with pytest.raises(pilot.SeparatorExecutionError):
        pilot.prepare_stem_pilot_inputs(**f.kwargs, limit=3)
    target = f.kwargs["output_root"] / "spleeter" / "prepared-input-manifest.json"
    assert not target.exists()
    assert all(row["disposition"] == "pending" for row in _metrics(target)["rows"])

    monkeypatch.setattr(pilot, "run_spleeter_drums", separate)
    pilot.prepare_stem_pilot_inputs(**f.kwargs, limit=3)
    assert all(
        row.input_manifest is not None for row in pilot.load_prepared_input_manifest(target).rows
    )


def test_transient_cache_read_leaves_row_retryable(pilot_fixture, monkeypatch):
    f = pilot_fixture
    original = pilot.resolve_source_audio

    def unreadable(*args, **kwargs):
        raise CacheBodyReadError("temporary cache read failure")

    monkeypatch.setattr(pilot, "resolve_source_audio", unreadable)
    with pytest.raises(CacheBodyReadError):
        pilot.prepare_stem_pilot_inputs(**f.kwargs, limit=1)
    manifest = f.kwargs["output_root"] / "full_mix" / "prepared-input-manifest.json"
    assert not manifest.exists()
    assert _metrics(manifest)["rows"][0]["disposition"] == "pending"
    monkeypatch.setattr(pilot, "resolve_source_audio", original)
    assert pilot.prepare_stem_pilot_inputs(**f.kwargs, limit=1)["full_mix"] == manifest
    assert _metrics(manifest)["rows"][0]["disposition"] == "ready"


def test_canonical_output_disk_full_preserves_separation_checkpoint(pilot_fixture, monkeypatch):
    f = pilot_fixture
    write = Path.write_bytes

    def write_with_disk_full(path, content):
        if path.name == "canonical.wav" and path.parent.parent.name == "spleeter":
            raise OSError(ENOSPC, "no space for the staged WAV")
        return write(path, content)

    with monkeypatch.context() as m:
        m.setattr(Path, "write_bytes", write_with_disk_full)
        m.setattr(pilot, "materialize_derived_audio", materialize_derived_audio)
        with pytest.raises(OSError, match="no space for the staged WAV"):
            pilot.prepare_stem_pilot_inputs(**f.kwargs, limit=1)
    manifest = f.kwargs["output_root"] / "spleeter" / "prepared-input-manifest.json"
    assert not manifest.exists()
    assert _metrics(manifest)["rows"][0]["disposition"] == "separated"
    pilot.prepare_stem_pilot_inputs(**f.kwargs, limit=1)
    assert _metrics(manifest)["rows"][0]["disposition"] == "ready"


def test_native_stem_digest_mismatch_does_not_replace_checkpoint(pilot_fixture, monkeypatch):
    f = pilot_fixture
    original = pilot.run_spleeter_drums

    def replaced(*args, **kwargs):
        stem = original(*args, **kwargs)
        stem.path.write_bytes(f.wav_by_view["htdemucs"])
        return stem

    monkeypatch.setattr(pilot, "run_spleeter_drums", replaced)
    with pytest.raises(ValueError, match="native stem differs from verified separation"):
        pilot.prepare_stem_pilot_inputs(**f.kwargs, limit=1)
    manifest = f.kwargs["output_root"] / "spleeter" / "prepared-input-manifest.json"
    assert not manifest.exists()
    assert _metrics(manifest)["rows"][0]["disposition"] == "pending"


def test_attestation_failure_never_freezes_a_failed_song(pilot_fixture, monkeypatch):
    f = pilot_fixture
    separator = pilot.run_spleeter_drums

    def drifted(*args, **kwargs):
        raise pilot.SeparatorExecutionError("separator_model_root_invalid")

    monkeypatch.setattr(pilot, "run_spleeter_drums", drifted)
    with pytest.raises(pilot.SeparatorExecutionError, match="separator_model_root_invalid"):
        pilot.prepare_stem_pilot_inputs(**f.kwargs, limit=1)
    target = f.kwargs["output_root"] / "spleeter" / "prepared-input-manifest.json"
    assert not target.exists()
    assert _metrics(target)["rows"][0]["disposition"] == "pending"

    monkeypatch.setattr(pilot, "run_spleeter_drums", separator)
    monkeypatch.setattr(pilot, "revalidate_separator_model_root", drifted)
    with pytest.raises(pilot.SeparatorExecutionError, match="separator_model_root_invalid"):
        pilot.prepare_stem_pilot_inputs(**f.kwargs, limit=1)
    assert not target.exists()
    assert "prepared_manifest_sha256" not in _metrics(target)

    monkeypatch.setattr(pilot, "revalidate_separator_model_root", lambda runtime: None)
    pilot.prepare_stem_pilot_inputs(**f.kwargs, limit=1)
    assert pilot.load_prepared_input_manifest(target).rows[0].input_manifest is not None


def test_materialization_after_relocation_and_shared_cleanup(pilot_fixture, tmp_path):
    f = pilot_fixture
    paths = pilot.prepare_stem_pilot_inputs(**f.kwargs, limit=1)
    cache = f.kwargs["cache_dir"]
    moved = tmp_path / "relocated"
    moved.mkdir()
    new_cache = moved / "cache"
    new_root = moved / "prepared-view"
    shutil.move(cache, new_cache)
    shutil.move(paths["spleeter"].parent, new_root)
    prepared = pilot.load_prepared_input_manifest(new_root / paths["spleeter"].name)
    row = prepared.rows[0]
    manifest = row.input_manifest
    source = f.sources[manifest.source_audio_id]
    source = replace(source, path=new_cache / manifest.source_path, content=None)
    assert (
        manifest.source_path
        == f"sha256/{source.source_audio_sha256[:2]}/{source.source_audio_sha256}"
    )
    shared = new_root / manifest.input_audio_path
    destination = moved / "runner" / "input.wav"
    kwargs = {"cache_dir": new_cache, "max_input_audio_frames": 64}
    audio = pilot.materialize_prepared_audio(prepared, row, source, destination, **kwargs)
    assert destination.read_bytes() == shared.read_bytes() == f.wav_by_view["spleeter"]
    assert audio.input_audio_sha256 == manifest.input_audio_sha256
    destination.unlink()
    assert shared.is_file()
    with pytest.raises(ValueError, match="overwrite shared evidence"):
        pilot.materialize_prepared_audio(prepared, row, source, shared, **kwargs)
    with pytest.raises(ValueError, match="source identity"):
        pilot.materialize_prepared_audio(
            prepared, row, replace(source, source_audio_id="another"), destination, **kwargs
        )
    with pytest.raises(ValueError, match="source_audio_sha256"):
        pilot.materialize_prepared_audio(
            prepared, row, replace(source, content=b"different"), destination, **kwargs
        )
    shared.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="input_audio_sha256"):
        pilot.materialize_prepared_audio(prepared, row, source, destination, **kwargs)
    assert not destination.exists()


@pytest.mark.parametrize(
    "mutation",
    [
        "scope",
        "timing",
        "member",
        "row_rank",
        "view",
        "source_path",
        "traversal",
        "windows",
        "missing_lock",
        "extra_lock",
    ],
)
def test_envelope_rejects_changed_members_and_nonportable_paths(pilot_fixture, mutation):
    paths = pilot.prepare_stem_pilot_inputs(**pilot_fixture.kwargs, limit=1)
    path = paths["full_mix" if mutation == "extra_lock" else "spleeter"]
    payload = json.loads(path.read_bytes())
    row = payload["rows"][0]
    if mutation == "scope":
        payload["scope_sha256"] = "0" * 64
    if mutation == "timing":
        payload["timing_manifest_sha256"] = "0" * 64
    if mutation == "member":
        payload["members"][0]["simfile_id"] = 42
    if mutation == "row_rank":
        row["rank"] = True
    if mutation == "view":
        row["input_manifest"]["input_view_id"] = pilot.HTDEMUCS_INPUT_VIEW_ID
    if mutation == "source_path":
        row["input_manifest"]["source_path"] = "/content/source"
    if mutation == "traversal":
        row["input_manifest"]["input_audio_path"] = "../canonical.wav"
    if mutation == "windows":
        row["input_manifest"]["input_audio_path"] = r"C:\cache\input.wav"
    if mutation == "missing_lock":
        payload.pop("separator_lock_sha256")
    if mutation == "extra_lock":
        payload["separator_lock_sha256"] = "0" * 64
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        pilot.load_prepared_input_manifest(path)
