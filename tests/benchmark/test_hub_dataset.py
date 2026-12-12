"""A private, append-only Hub with independent history and a normal download cache."""

import shutil
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.hpa1056.fixture import fixture
from experiments.hpa1061.report_fixture import write_synthetic_report
from src.benchmark import hub_dataset as ds
from src.benchmark import hub_reports
from src.benchmark.input_view import FULL_MIX_INPUT_VIEW_ID as MIX
from src.benchmark.input_view import HTDEMUCS_INPUT_VIEW_ID as STEM
from tests.benchmark.test_hub_reports import _REPO, _Hub


class Hub(_Hub):
    def repo_info(self, repo_id, **kwargs):
        return SimpleNamespace(
            id=repo_id,
            private=self.private,
            sha=self.head if kwargs.get("revision", "main") == "main" else kwargs["revision"],
            used_storage=20,
        )

    def list_repo_tree(
        self, repo_id, path=None, *, repo_type, revision, recursive=True, expand=False
    ):
        if path:
            return super().list_repo_tree(
                repo_id,
                path,
                repo_type=repo_type,
                revision=revision,
                recursive=recursive,
                expand=expand,
            )
        return [
            SimpleNamespace(path=p, size=len(data), last_commit=SimpleNamespace(oid=rev))
            for p, (data, rev) in self.revisions[revision].items()
        ]

    def create_commit(self, repo_id, operations, **kwargs):
        for op in operations:
            if isinstance(op.path_or_fileobj, Path):
                op.path_or_fileobj = op.path_or_fileobj.read_bytes()
        return super().create_commit(repo_id, operations, **kwargs)

    def hf_hub_download(self, repo_id, filename, *, revision, repo_type, cache_dir=None, **kwargs):
        if "local_dir" in kwargs:
            return super().hf_hub_download(
                repo_id, filename, revision=revision, repo_type=repo_type, **kwargs
            )
        path = Path(cache_dir or self.cache) / revision / filename
        if not path.exists():
            self.downloads.append((revision, filename))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.revisions[revision][filename][0])
        return str(path)


@pytest.fixture
def hub(monkeypatch, tmp_path):
    api = Hub()
    api.cache = tmp_path / "default-cache"
    monkeypatch.setattr(hub_reports, "_hub", lambda: (api, SimpleNamespace))
    return api


def upload(inputs, **kw):
    return ds.publish(
        inputs,
        repo_id=_REPO,
        usage=ds.Storage(owner="owner", used_bytes=20, limit_bytes=10**7),
        **kw,
    )


def test_two_revisions_replay_and_targeted_restore(tmp_path, hub):
    first = fixture(tmp_path / "v1", 1)
    second = fixture(tmp_path / "v2", 2)
    plans = []
    a = upload(first, report=plans.append)
    b = upload(second, report=plans.append)
    assert plans[0]["new_bytes"] > plans[1]["new_bytes"] > 0
    assert a.commit_sha != b.commit_sha and a.manifest_sha256 != b.manifest_sha256
    assert upload(first) == a and upload(second) == b and len(hub.added) == 2
    assert not hub.added[0].keys() & hub.added[1].keys()
    for pin, label in [(a, "kick"), (b, "snare")]:
        hub.downloads.clear()

        def read(root):
            return ds.fetch(
                pin, root, split="train", view=MIX, role="training", cache_dir=tmp_path / "cache"
            )

        result = read(tmp_path / pin.commit_sha)
        assert result.release.release_id == pin.manifest_sha256
        assert len(result.examples) == 1
        clip = result.examples[0]
        assert clip.split == "train" and [v.view for v in clip.views] == [MIX]
        dest = result.release.materialize(clip.example_id, tmp_path / label, view=MIX)
        assert label in (dest / "labels.json").read_text()
        assert len(hub.downloads) == 3 and hub.downloads[0][1].endswith(".json")
        assert all(rev == pin.commit_sha for rev, _ in hub.downloads)
        hub.downloads.clear()
        assert read(tmp_path / (label + "-cached")).identity == result.identity
        assert hub.downloads == []
        assert len(result.release.summary()["splits"]) == 4


def test_targeted_chart_empty_and_corrupt(tmp_path, hub):
    bundle = fixture(tmp_path / "fixture", 1)
    pin = upload(bundle)

    def get(split="development", role="chart", view=STEM, **kw):
        return ds.fetch(
            pin,
            tmp_path / "dst",
            split=split,
            role=role,
            view=view,
            cache_dir=tmp_path / "cache",
            **kw,
        )

    assert get("validation", "benchmark").outcome == "insufficient_clean_data"
    with pytest.raises(ValueError, match="view"):
        get("validation", "benchmark", view="typo")
    assert len(get().recordings) == 1
    with pytest.raises(ValueError):
        get(sources=["d" * 64])
    with pytest.raises(ValueError):
        get(view="missing")
    with pytest.raises(ValueError):
        get("test", "benchmark")
    with pytest.raises(ValueError):
        get("development", "training")
    with pytest.raises(ValueError):
        ds.DatasetPin.model_validate({**pin.model_dump(), "commit_sha": "main"})
    cached = tmp_path / "cache" / pin.commit_sha
    blob = next((cached / "objects").iterdir())
    blob.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        get()
    blob.unlink()
    del hub.revisions[pin.commit_sha][blob.relative_to(cached).as_posix()]
    with pytest.raises(KeyError):
        get()


def test_preflight_and_fresh_readback_fail_closed(tmp_path, hub):
    inputs = fixture(tmp_path / "fixture", 1)
    with pytest.raises(ValueError, match="capacity"):
        ds.publish(
            inputs, repo_id=_REPO, usage=ds.Storage(owner="owner", used_bytes=10, limit_bytes=11)
        )
    hub.private = False
    with pytest.raises(ValueError, match="private"):
        upload(inputs)
    assert not hub.added
    hub.private = True
    hub.on_commit = lambda changes: changes.update({next(iter(changes)): b"invalid"})
    with pytest.raises(ValueError):
        upload(inputs)


def test_dataset_revision_scopes_reports(tmp_path, hub):
    pin = upload(fixture(tmp_path / "fixture", 1))
    use = ds.fetch(
        pin,
        tmp_path / "dst",
        split="development",
        role="chart",
        view=MIX,
        cache_dir=tmp_path / "cache",
    ).identity
    write_synthetic_report(tmp_path / "report")

    def publish(dataset):
        bundle = hub_reports.build_report_bundle(
            tmp_path / "report", kind="synthetic", scope="pilot", dataset=dataset
        )
        return hub_reports.publish_report(bundle, repo_id=_REPO)

    import json

    from click.testing import CliRunner

    from src.cli.benchmark import benchmark

    path = tmp_path / "dataset-use.json"
    path.write_bytes(use.content())
    result = CliRunner().invoke(
        benchmark,
        [
            "publish-hub-report",
            "--repo-id",
            _REPO,
            "--reports",
            str(tmp_path / "report"),
            "--kind",
            "synthetic",
            "--scope",
            "pilot",
            "--dataset-use",
            str(path),
        ],
    )
    assert result.exit_code == 0, result.output
    a = publish(use)
    assert json.loads(result.stdout)["fingerprint"] == a.fingerprint
    b = publish(use.model_copy(update={"commit_sha": "f" * 40}))
    assert a.path != b.path and a.fingerprint != b.fingerprint
    assert a == publish(use)
    assert hub_reports.verify_report(a).identity["dataset_commit_sha"] == pin.commit_sha
    assert hub_reports.verify_report(b).identity["dataset_commit_sha"] == "f" * 40


def test_cli_preflight_and_train(tmp_path, hub, monkeypatch):
    import json

    from click.testing import CliRunner

    from src.cli.benchmark import benchmark

    bundle = fixture(tmp_path / "fixture", 1)
    monkeypatch.setattr(
        ds,
        "measure_storage",
        lambda owner: ds.Storage(owner=owner, used_bytes=1, limit_bytes=10**6),
    )
    runner = CliRunner()
    args = [
        "publish-hub-dataset",
        "--repo-id",
        _REPO,
        "--release",
        str(bundle.release),
        "--source-cache",
        str(bundle.source_cache),
        "--chart-cache",
        str(bundle.chart_cache),
        "--timing-events",
        str(bundle.timing_events),
    ]
    with monkeypatch.context() as patch:
        patch.setattr(ds, "measure_storage", lambda _: pytest.fail("unexpected storage scan"))
        invalid = runner.invoke(benchmark, [*args[:2], "owner/a/b", *args[3:]])
        assert invalid.exit_code == 1 and "owner/repo" in invalid.output
    plan = runner.invoke(benchmark, args + ["--dry-run"])
    assert plan.exit_code == 0, plan.output
    assert json.loads(plan.stdout)["new_bytes"] > 0 and not hub.added
    res = runner.invoke(benchmark, args)
    assert res.exit_code == 0, res.output
    receipt = tmp_path / "pin.json"
    receipt.write_text(res.stdout)
    out = tmp_path / "out"
    res = runner.invoke(
        benchmark,
        [
            "fetch-hub-dataset",
            "--receipt",
            str(receipt),
            "--output-dir",
            str(out),
            "--split",
            "train",
            "--view",
            MIX,
            "--role",
            "training",
        ],
    )
    assert res.exit_code == 0, res.output
    assert json.loads(res.stdout)["examples"] == 1
    assert len(list((out / "clips").glob("*/labels.json"))) == 1


def test_capacity_history_and_identity(tmp_path, monkeypatch, hub):
    hub.whoami = lambda: dict(name="owner", isPro=False)
    hub.list_buckets = lambda **_: []
    hub.list_datasets = lambda **_: [SimpleNamespace(id=_REPO, private=True)]
    hub.list_models = hub.list_spaces = lambda **_: []
    hub.list_repo_commits = lambda *a, **k: [SimpleNamespace(commit_id=i) for i in (1, 2)]
    hub.list_repo_tree = lambda *a, revision, **k: [
        SimpleNamespace(path="x", size=50, blob_id=revision),
        SimpleNamespace(path="y", size=10, blob_id="same"),
    ]
    usage = ds.measure_storage("owner")
    assert usage.used_bytes == 110 and usage.limit_bytes == 100_000_000_000
    with pytest.raises(ValueError):
        ds.measure_storage("org")
    with pytest.raises(ValueError):
        ds.publish(fixture(tmp_path, 1), repo_id="org/crux", usage=usage)
    hub.list_buckets = lambda **_: [True]
    with pytest.raises(ValueError):
        ds.measure_storage("owner")


def test_fixed30_replay_checks_population_before_scoring(tmp_path, hub):
    from experiments.hpa1056.verify import replay

    pin = upload(fixture(tmp_path / "fixture", 1))
    selection = ds.fetch(
        pin,
        tmp_path / "view",
        split="development",
        role="chart",
        view=STEM,
        cache_dir=tmp_path / "cache",
    )
    with pytest.raises(ValueError, match="fixed30"):
        replay(selection, tmp_path / "predictions", tmp_path / "report")


def test_skip_unverified_clean_assets_and_reject_incomplete_identity(tmp_path, hub):
    from src.benchmark import clean_excerpts as ce
    from src.benchmark.dataset_identity import DatasetUse

    inputs = fixture(tmp_path / "fixture", 1)
    loaded = ce.load(inputs.release)
    decision = loaded.manifest.recordings[0].decisions[0]
    unverified = decision.model_copy(update={"quality": "unverified", "complete_classes": []})
    loaded.manifest.recordings[0].decisions = [unverified]
    data = loaded.manifest.content()

    new = inputs.release.parent / sha256(data).hexdigest()

    shutil.copytree(inputs.release, new)
    (new / "manifest.json").write_bytes(data)
    pin = upload(replace(inputs, release=new))
    hub.downloads.clear()
    restored = ds.fetch(pin, tmp_path / "empty", split="train", role="training", view=MIX)
    assert not restored.examples and restored.outcome == "insufficient_clean_data"
    assert len(hub.downloads) == 1
    with pytest.raises(ValueError, match="incomplete"):
        DatasetUse.from_identity({"dataset_repo_id": _REPO})


def test_reject_missing_sources_bad_card_and_wrong_revision(tmp_path, hub, monkeypatch):
    data = fixture(tmp_path / "fixture", 1)
    chart = next((data.chart_cache / "sha256").glob("*/*"))
    original = chart.read_bytes()
    chart.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="digest"):
        upload(data)
    chart.write_bytes(original)
    assert not hub.added
    hub.record_commit({"README.md": b"Other project"})
    with pytest.raises(ValueError, match="card"):
        upload(data)
    monkeypatch.setattr(
        hub, "repo_info", lambda *a, **kw: SimpleNamespace(id=_REPO, private=True, sha="e" * 40)
    )
    with pytest.raises(ValueError, match="revision"):
        ds.fetch(
            ds.DatasetPin(repo_id=_REPO, commit_sha="f" * 40, manifest_sha256="0" * 64),
            tmp_path,
            split="train",
            role="training",
            view=MIX,
        )


def test_hub_dataset_without_sdk_or_token(tmp_path, monkeypatch):
    import sys

    data = fixture(tmp_path / "fixture", 1)
    assert ds._files(data)[0] == data.release.name
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(ValueError, match="hub extra"):
        upload(data)


def test_report_requires_matching_view_and_reserved_data_never_loads(tmp_path, hub):
    from src.benchmark import clean_excerpts as ce

    inputs = fixture(tmp_path / "fixture", 1)
    pin = upload(inputs)
    selection = ds.fetch(pin, tmp_path / "chart", split="development", role="chart", view=STEM)
    assert selection.receipt()["outcome"] == "chart_agreement"
    write_synthetic_report(tmp_path / "summary")
    with pytest.raises(ValueError, match="views differ"):
        hub_reports.build_report_bundle(
            tmp_path / "summary", kind="synthetic", scope="pilot", dataset=selection.identity
        )
    with pytest.raises(ValueError, match="benchmark"):
        ds.fetch(pin, tmp_path / "bad", split="train", role="benchmark", view=MIX)
    with pytest.raises(ValueError, match="view"):
        ce.load(inputs.release, view="missing")
    with pytest.raises(ValueError, match="source"):
        ce.load(inputs.release, sources={"f" * 64})


def test_forbidden_request_never_contacts_hub(tmp_path, hub, monkeypatch):
    pin = upload(fixture(tmp_path / "fixture", 1))
    monkeypatch.setattr(hub_reports, "_hub", lambda: pytest.fail("unexpected Hub access"))
    for split, role in [("test", "chart"), ("development", "training"), ("train", "benchmark")]:
        with pytest.raises(ValueError, match="reserved|benchmark"):
            ds.fetch(pin, tmp_path / "bad", split=split, role=role, view="missing", sources=[])


def test_replay_requires_manifest_commit(tmp_path, hub, monkeypatch):
    inputs = fixture(tmp_path / "fixture", 1)
    upload(inputs)
    tree = hub.list_repo_tree(_REPO, repo_type="dataset", revision=hub.head)
    for item in tree:
        item.last_commit = None
    monkeypatch.setattr(hub, "list_repo_tree", lambda *args, **kwargs: tree)
    with pytest.raises(ValueError, match="commit"):
        upload(inputs)


def test_benchmark_restores_labels_before_audio(tmp_path, hub):
    inputs = fixture(tmp_path / "fixture", 1)
    pin = upload(inputs)
    hub.downloads.clear()
    result = ds.fetch(pin, tmp_path / "scored", split="development", role="benchmark", view=MIX)
    (row,) = result.recordings
    assert len(result.examples) == 1
    assert [name for _, name in hub.downloads] == [
        ds._manifest(pin.manifest_sha256),
        ds._object(row.reference_sha256),
        ds._object(row.views[0].sha256),
    ]


def test_quiet_core_skips_benchmark_audio(tmp_path, hub):
    inputs = fixture(tmp_path / "fixture", 1)
    manifest = ds.ce.load(inputs.release).manifest
    row = next(r for r in manifest.recordings if r.split == "development")
    row.decisions[0].core_start_ms = 1  # The only hit is at zero, in the context.
    data = manifest.content()
    new = inputs.release.parent / sha256(data).hexdigest()
    shutil.copytree(inputs.release, new)
    (new / "manifest.json").write_bytes(data)
    pin = upload(replace(inputs, release=new))
    hub.downloads.clear()
    args = dict(split="development", role="benchmark", view=MIX)
    restored = ds.fetch(pin, tmp_path / "quiet", **args)
    assert restored.receipt()["recordings"] == 0 and not restored.examples
    assert (
        restored.identity.cohort_sha256
        == restored.identity.preprocessing_sha256
        == sha256(b"[]").hexdigest()
    )
    assert len(hub.downloads) == 2
    assert not (tmp_path / "quiet" / "audio").exists()
    with pytest.raises(ValueError, match="cohort"):
        ds.fetch(pin, tmp_path / "explicit", sources=[row.source_sha256], **args)


def test_dataset_cli_errors(tmp_path, hub, monkeypatch):
    from click.testing import CliRunner
    from httpx import HTTPError

    from src.cli.benchmark import benchmark

    receipt = tmp_path / "pin.json"
    receipt.write_bytes(upload(fixture(tmp_path / "fixture", 1)).content())
    fetch = [
        "fetch-hub-dataset",
        "--receipt",
        str(receipt),
        "--output-dir",
        str(tmp_path / "out"),
        "--split",
        "development",
        "--role",
        "chart",
        "--view",
        MIX,
    ]
    publish = [
        "publish-hub-dataset",
        "--repo-id",
        _REPO,
        "--release",
        ".",
        "--source-cache",
        ".",
        "--chart-cache",
        ".",
        "--timing-events",
        ".",
    ]
    runner = CliRunner()
    bad = runner.invoke(benchmark, [*fetch[:-1], "missing"])
    assert bad.exit_code == 1 and "requested view is absent" in bad.output

    def fail():
        raise HTTPError("private details")

    monkeypatch.setattr(hub_reports, "_hub", fail)
    for args in (fetch, publish):
        result = runner.invoke(benchmark, args)
        assert result.exit_code == 1 and "Hub request failed" in result.output
        assert "private details" not in result.output


def test_cohort_needs_scored_selection_even_for_matching_view(tmp_path, hub):
    pin = upload(fixture(tmp_path / "fixture", 1))
    use = ds.fetch(pin, tmp_path / "chart", split="development", role="chart", view=MIX).identity
    reports = tmp_path / "report"
    write_synthetic_report(reports, cohort_id="example-cohort")

    def build(dataset, **kw):
        return hub_reports.build_report_bundle(
            reports, kind="cohort", scope="pilot", dataset=dataset, **kw
        )

    empty = sha256(b"[]").hexdigest()
    for change in [
        dict(split="train", role="training", cohort_sha256=empty, preprocessing_sha256=empty),
        dict(cohort_sha256=empty),
        dict(split="train"),
    ]:
        with pytest.raises(ValueError, match="nonempty development"):
            build(use.model_copy(update=change))
    with pytest.raises(ValueError, match="scoring receipt"):
        build(use)
    with pytest.raises(ValueError, match="synthetic"):
        hub_reports.build_report_bundle(reports, kind="synthetic", scope="pilot", dataset=use)

    scored = hub_reports._stage_report_bundle(reports, kind="cohort", scope="pilot", dataset=use)
    population = hub_reports.strict_json_loads(scored.files["summary.json"])["population"]
    receipt = tmp_path / "verified.json"
    receipt.write_bytes(
        ds.canonical_json_bytes(
            dict(
                development=dict(identity=use.model_dump(), recordings=population["total_count"]),
                scoring=dict(population=population),
                report_fingerprint=scored.fingerprint,
            )
        )
    )
    with pytest.raises(ValueError, match="scoring receipt"):
        hub_reports.publish_report(scored, repo_id=_REPO)
    valid = build(use, scoring_receipt=receipt)
    other = use.model_copy(update={"cohort_sha256": "a" * 64})
    with pytest.raises(ValueError, match="scoring receipt"):
        build(other, scoring_receipt=receipt)
    with pytest.raises(ValueError, match="scoring receipt"):
        hub_reports.publish_report(
            replace(valid, identity={**valid.identity, **other.fields()}), repo_id=_REPO
        )
    write_synthetic_report(reports, cohort_id="example-cohort", prediction_time=0.8)
    with pytest.raises(ValueError, match="scoring receipt"):
        build(use, scoring_receipt=receipt)
    assert (
        hub_reports.verify_report(hub_reports.publish_report(valid, repo_id=_REPO)).fingerprint
        == scored.fingerprint
    )
