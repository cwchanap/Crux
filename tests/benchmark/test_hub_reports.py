"""Publication checks without requiring Hub credentials or the optional SDK."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from click.testing import CliRunner

from experiments.hpa1061.report_fixture import write_synthetic_report
from experiments.hpa1061.report_trial import _cohort_row, _provenance
from experiments.hpa1061.trackio_trial import load_report as load_trackio_report
from src.benchmark import hub_reports
from src.benchmark.backend_identity import canonical_json_bytes, sha256_hex, strict_json_loads
from src.benchmark.hub_reports import (
    MANIFEST_NAME,
    HubReportConflict,
    HubReportError,
    build_report_bundle,
    publish_report,
    verify_report,
)
from src.benchmark.stem_pilot_mlflow import (
    PAIRS,
    SUMMARY_NAME,
    build_stem_pilot_projection,
    staged_summary_snapshot,
)
from src.cli.benchmark import benchmark
from tests.benchmark.test_stem_pilot_mlflow import evidence as stem_pilot_evidence

_REPO = "owner/private-crux-results"
evidence = stem_pilot_evidence


class _Hub:
    def __init__(self):
        self.private = True
        self.head = "0" * 40
        self.revisions = {self.head: {}}
        self.added = []
        self.downloads = []
        self.on_commit = None

    def repo_info(self, repo_id, *, repo_type, revision):
        assert repo_id == _REPO
        assert repo_type == "dataset"
        return SimpleNamespace(
            sha=self.head if revision == "main" else revision, private=self.private
        )

    def get_paths_info(self, repo_id, path, *, repo_type, revision):
        return self.list_repo_tree(repo_id, path, repo_type=repo_type, revision=revision)

    def list_repo_tree(self, repo_id, path, *, repo_type, revision, recursive=True, expand=False):
        assert repo_id == _REPO
        assert repo_type == "dataset"
        assert recursive
        return [
            SimpleNamespace(
                path=name,
                size=len(content),
                last_commit=SimpleNamespace(oid=oid) if expand else None,
            )
            for name, (content, oid) in self.revisions[revision].items()
            if name.startswith(f"{path}/")
        ]

    def record_commit(self, changes):
        oid = f"{len(self.revisions):040x}"
        self.revisions[oid] = {
            **self.revisions[self.head],
            **{name: (content, oid) for name, content in changes.items()},
        }
        self.added.append(changes)
        self.head = oid
        return SimpleNamespace(oid=oid)

    def create_commit(
        self, repo_id, operations, *, repo_type, revision, parent_commit, commit_message
    ):
        assert repo_id == _REPO
        assert repo_type == "dataset"
        assert revision == "main"
        assert commit_message.startswith("Publish Crux")
        changes = {operation.path_in_repo: operation.path_or_fileobj for operation in operations}
        if self.on_commit:
            self.on_commit(changes)
            self.on_commit = None
        if self.head != parent_commit:
            response = httpx.Response(412, request=httpx.Request("POST", "https://huggingface.co/"))
            raise httpx.HTTPStatusError("stale parent", request=response.request, response=response)
        return self.record_commit(changes)

    def hf_hub_download(self, repo_id, filename, *, repo_type, revision, force_download, local_dir):
        assert repo_id == _REPO
        assert repo_type == "dataset"
        assert force_download
        self.downloads.append((revision, filename))
        path = Path(local_dir) / Path(filename).name
        path.write_bytes(self.revisions[revision][filename][0])
        return str(path)


@pytest.fixture
def hub(monkeypatch):
    fake = _Hub()
    monkeypatch.setattr(hub_reports, "_hub", lambda: (fake, SimpleNamespace))
    return fake


@pytest.fixture
def report(tmp_path):
    path = tmp_path / "report"
    write_synthetic_report(path)
    return path


def test_publish_repeat_and_fresh_restore(hub, report, tmp_path):
    (report / "extra.wav").write_bytes(b"unrelated secret audio")
    bundle = build_report_bundle(
        report, kind="cohort", scope="broad", provenance={"provider": "dagshub", "run_id": "prior"}
    )
    first = publish_report(bundle, repo_id=_REPO)
    hub.record_commit({"README.md": b"Unrelated revision"})
    repeated = publish_report(bundle, repo_id=_REPO)
    assert repeated == first
    assert len(hub.added) == 2
    assert set(hub.added[0]) == {f"{bundle.path}/{name}" for name in (*bundle.files, MANIFEST_NAME)}
    restored = verify_report(first, output_dir=tmp_path / "restored")
    assert restored == bundle
    assert {revision for revision, _ in hub.downloads} == {first.commit_sha}
    assert strict_json_loads((tmp_path / "restored" / MANIFEST_NAME).read_bytes())[
        "provenance"
    ] == {"provider": "dagshub", "run_id": "prior"}


def test_same_identity_conflicts_and_distinct_experiments_publish(hub, report, tmp_path):
    original = build_report_bundle(report, kind="cohort", scope="broad")
    original_receipt = publish_report(original, repo_id=_REPO)
    changed = tmp_path / "changed"
    write_synthetic_report(changed, prediction_time=0.58)
    conflict = build_report_bundle(changed, kind="cohort", scope="broad")
    assert conflict.path == original.path and conflict.fingerprint != original.fingerprint
    with pytest.raises(HubReportConflict):
        publish_report(conflict, repo_id=_REPO)
    changed_provenance = build_report_bundle(
        report, kind="cohort", scope="broad", provenance={"run_id": "unrelated"}
    )
    with pytest.raises(HubReportConflict):
        publish_report(changed_provenance, repo_id=_REPO)

    distinct_scope = build_report_bundle(report, kind="cohort", scope="reviewed")
    distinct_kind = build_report_bundle(report, kind="synthetic", scope="broad")
    write_synthetic_report(changed, cohort_id="second-experiment")
    distinct_identity = build_report_bundle(changed, kind="cohort", scope="broad")
    receipts = [
        publish_report(bundle, repo_id=_REPO)
        for bundle in (distinct_scope, distinct_kind, distinct_identity)
    ]
    assert len({receipt.path for receipt in [original_receipt, *receipts]}) == 4
    assert len(hub.added) == 4


def test_competing_write_reuses_winner_and_preserves_unrelated_revision(hub, report):
    bundle = build_report_bundle(report, kind="synthetic", scope="pilot")
    hub.on_commit = hub.record_commit
    receipt = publish_report(bundle, repo_id=_REPO)
    assert receipt.commit_sha == hub.head
    assert len(hub.added) == 1

    unrelated = build_report_bundle(report, kind="synthetic", scope="reviewed")
    hub.on_commit = lambda _: hub.record_commit({"README.md": b"Another writer"})
    second = publish_report(unrelated, repo_id=_REPO)
    assert second.commit_sha == hub.head
    assert len(hub.added) == 3
    assert hub.revisions[hub.head]["README.md"][0] == b"Another writer"


def test_public_repo_is_rejected_before_remote_write(hub, report):
    bundle = build_report_bundle(report, kind="synthetic", scope="pilot")
    hub.private = False
    with pytest.raises(HubReportError, match="must be private"):
        publish_report(bundle, repo_id=_REPO)
    assert hub.added == []


def test_partial_and_corrupt_remote_evidence_fail_closed(hub, report):
    bundle = build_report_bundle(report, kind="synthetic", scope="pilot")
    receipt = publish_report(bundle, repo_id=_REPO)
    path = f"{receipt.path}/summary.md"
    original, commit = hub.revisions[receipt.commit_sha][path]
    hub.revisions[receipt.commit_sha][path] = (b"a" * len(original), commit)
    with pytest.raises(HubReportError, match="hash disagrees"):
        verify_report(receipt)
    del hub.revisions[receipt.commit_sha][path]
    with pytest.raises(HubReportConflict, match="different file set"):
        publish_report(bundle, repo_id=_REPO)
    assert len(hub.added) == 1
    with pytest.raises(HubReportError, match="full lowercase Git commit"):
        verify_report(replace(receipt, commit_sha="main"))


def test_allowlist_rejects_symlink_and_wrong_kind(report, tmp_path):
    path = report / "summary.md"
    target = tmp_path / "external.md"
    path.rename(target)
    path.symlink_to(target)
    with pytest.raises(HubReportError, match="could not read allowed report file summary.md"):
        build_report_bundle(report, kind="cohort", scope="broad")
    with pytest.raises(HubReportError, match="require pilot scope"):
        build_report_bundle(report, kind="paired-summary", scope="broad")


@pytest.mark.parametrize(
    ("kind", "provenance", "error"),
    [
        ("media", None, "unknown report kind or scope"),
        ("cohort", {"arbitrary": "field"}, "unknown report provenance fields"),
        ("cohort", {"run_id": ""}, "nonempty strings"),
        ("cohort", {"source_git_revision": "main"}, "full lowercase Git commit"),
        ("cohort", {"archive_sha256": "wrong"}, "lowercase SHA-256"),
    ],
)
def test_unrecognized_report_kind_and_invalid_provenance_fail(report, kind, provenance, error):
    with pytest.raises(HubReportError, match=error):
        build_report_bundle(report, kind=kind, scope="broad", provenance=provenance)


def test_invalid_report_bytes_fail_validation(report):
    summary = report / "summary.json"
    summary.write_bytes(b"")
    with pytest.raises(HubReportError, match="invalid report file size for summary.json"):
        build_report_bundle(report, kind="cohort", scope="broad")
    summary.write_bytes(b"{}")
    with pytest.raises(HubReportError, match="invalid canonical report evidence"):
        build_report_bundle(report, kind="cohort", scope="broad")


def test_publish_revalidates_bundle_files_and_enforces_size_limits(hub, report, monkeypatch):
    bundle = build_report_bundle(report, kind="cohort", scope="broad")
    with pytest.raises(HubReportError, match="file set disagrees with the allowlist"):
        publish_report(
            replace(bundle, files={**bundle.files, "audio.wav": b"audio"}), repo_id=_REPO
        )
    with pytest.raises(HubReportError, match="invalid report file size"):
        publish_report(replace(bundle, files={**bundle.files, "summary.json": b""}), repo_id=_REPO)

    monkeypatch.setattr(hub_reports, "_MAX_BUNDLE_BYTES", sum(map(len, bundle.files.values())) - 1)
    with pytest.raises(HubReportError, match="bundle exceeds the size limit"):
        build_report_bundle(report, kind="cohort", scope="broad")
    with pytest.raises(HubReportError, match="bundle exceeds the size limit"):
        publish_report(bundle, repo_id=_REPO)
    assert hub.added == []


def test_tampered_receipts_are_rejected_before_remote_reads(hub, report, monkeypatch):
    bundle = build_report_bundle(report, kind="cohort", scope="broad")
    receipt = publish_report(bundle, repo_id=_REPO)

    def reject_remote_setup():
        pytest.fail("invalid receipt initialized the Hub client")

    monkeypatch.setattr(hub_reports, "_hub", reject_remote_setup)
    wrong_size = {
        **receipt.files,
        "summary.json": {**receipt.files["summary.json"], "size_bytes": True},
    }
    for changed, error in (
        (replace(receipt, identity={}), "missing canonical report identity"),
        (replace(receipt, repo_type="model"), "invalid receipt repository"),
        (replace(receipt, files=wrong_size), "invalid receipt file hash or size"),
        (replace(receipt, fingerprint="f" * 64), "receipt fingerprint or manifest hash"),
    ):
        with pytest.raises(HubReportError, match=error):
            verify_report(changed)
    monkeypatch.setattr(hub_reports, "_MAX_BUNDLE_BYTES", 1)
    with pytest.raises(HubReportError, match="receipt bundle exceeds the size limit"):
        verify_report(receipt)


def test_cohort_publication_rejects_markdown_from_another_cohort(report, tmp_path):
    other = tmp_path / "other"
    write_synthetic_report(other, cohort_id="other-cohort")
    (report / "summary.md").write_bytes((other / "summary.md").read_bytes())

    with pytest.raises(HubReportError, match=r"summary.md does not match"):
        build_report_bundle(report, kind="cohort", scope="broad")


def test_manifest_size_limit_applies_before_publication_and_remote_read(report, hub, monkeypatch):
    bundle = build_report_bundle(report, kind="cohort", scope="broad")
    receipt = publish_report(bundle, repo_id=_REPO)
    large_identity = {**bundle.identity, "reference_timing_version": "x" * 100_000}
    monkeypatch.setattr(hub_reports, "_report_identity", lambda *_: large_identity)
    monkeypatch.setattr(hub_reports, "_MAX_FILE_BYTES", max(map(len, bundle.files.values())))

    with pytest.raises(HubReportError, match="manifest exceeds"):
        publish_report(bundle, repo_id=_REPO)
    with pytest.raises(HubReportError, match="manifest exceeds"):
        verify_report(replace(receipt, identity=large_identity))
    assert len(hub.added) == 1


def test_report_trial_rejects_ambiguous_provenance_and_handles_missing_tolerance(report, tmp_path):
    provenance = tmp_path / "provenance.json"
    provenance.write_text('{"run_id":"first","run_id":"second"}')
    with pytest.raises(ValueError, match="duplicate"):
        _provenance(provenance)

    bundle = build_report_bundle(report, kind="cohort", scope="broad")
    summary = strict_json_loads(bundle.files["summary.json"])
    summary["aggregates"] = [row for row in summary["aggregates"] if row["tolerance_ms"] != 50]
    report_without_raw_50 = replace(
        bundle, files={**bundle.files, "summary.json": canonical_json_bytes(summary)}
    )
    assert _cohort_row(report_without_raw_50)[2] == "N/A"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires named pipes")
def test_immutable_publication_rejects_existing_fifo_without_waiting(tmp_path):
    fifo = tmp_path / "summary.md"
    os.mkfifo(fifo)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; "
            "from src.benchmark.artifact_io import publish_immutable_file; "
            "publish_immutable_file(Path(sys.argv[1]), b'expected')",
            str(fifo),
        ],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert result.returncode != 0 and "ArtifactPublicationError" in result.stderr


def test_readback_checks_pinned_metadata_manifest_and_identity(hub, report, monkeypatch):
    bundle = build_report_bundle(report, kind="cohort", scope="broad")
    receipt = publish_report(bundle, repo_id=_REPO)
    with monkeypatch.context() as patch:
        patch.setattr(
            hub, "repo_info", lambda *_args, **_kwargs: SimpleNamespace(sha="e" * 40, private=True)
        )
        with pytest.raises(HubReportError, match="wrong pinned revision"):
            verify_report(receipt)

    files = hub.revisions[receipt.commit_sha]
    manifest_path = f"{receipt.path}/{MANIFEST_NAME}"
    files[manifest_path] = (b"x" * len(bundle.manifest_bytes), receipt.commit_sha)
    with pytest.raises(HubReportError, match="pinned report manifest disagrees"):
        verify_report(receipt)

    # Even a self-consistent altered receipt and manifest must match identity from canonical files.
    manifest = strict_json_loads(bundle.manifest_bytes)
    manifest.pop("fingerprint")
    manifest["identity"]["model_id"] = "different-model"
    fingerprint = sha256_hex(canonical_json_bytes(manifest))
    changed = canonical_json_bytes({**manifest, "fingerprint": fingerprint}, trailing_newline=True)
    files[manifest_path] = (changed, receipt.commit_sha)
    with pytest.raises(HubReportError, match="pinned report identity disagrees"):
        verify_report(
            replace(
                receipt,
                identity=manifest["identity"],
                fingerprint=fingerprint,
                manifest_sha256=sha256_hex(changed),
            )
        )


def test_split_publication_is_not_reused(hub, report):
    bundle = build_report_bundle(report, kind="cohort", scope="broad")
    publish_report(bundle, repo_id=_REPO)
    hub.record_commit({f"{bundle.path}/summary.md": bundle.files["summary.md"] + b"\n"})
    with pytest.raises(HubReportConflict, match="one atomic publication"):
        publish_report(bundle, repo_id=_REPO)
    assert len(hub.added) == 2


def _hub_status_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://huggingface.co/")
    response = httpx.Response(status, request=request)
    return httpx.HTTPStatusError("provider detail", request=request, response=response)


def test_remote_errors_are_sanitized_and_parent_races_are_bounded(hub, report, monkeypatch):
    bundle = build_report_bundle(report, kind="cohort", scope="broad")
    receipt = publish_report(bundle, repo_id=_REPO)
    distinct = build_report_bundle(report, kind="cohort", scope="reviewed")
    attempts = []

    def reject_commit(*_args, **kwargs):
        attempts.append(kwargs["parent_commit"])
        raise _hub_status_error(403 if len(attempts) == 1 else 412)

    monkeypatch.setattr(hub, "create_commit", reject_commit)
    with pytest.raises(HubReportError, match=r"^Hugging Face report request failed \(HTTP 403\)$"):
        publish_report(distinct, repo_id=_REPO)
    with pytest.raises(HubReportError, match="main kept changing"):
        publish_report(distinct, repo_id=_REPO)
    assert len(attempts) == 1 + hub_reports._MAX_ATTEMPTS
    assert len(hub.added) == 1

    def unavailable(*_args, **_kwargs):
        raise httpx.ConnectTimeout("provider detail")

    monkeypatch.setattr(hub, "hf_hub_download", unavailable)
    with pytest.raises(HubReportError, match=r"^Hugging Face report request failed$"):
        verify_report(receipt)


def test_recovery_after_failed_readback_and_local_restore_conflict(
    hub, report, monkeypatch, tmp_path
):
    bundle = build_report_bundle(report, kind="cohort", scope="broad")

    def missing_download(*_args, **_kwargs):
        return str(tmp_path / "missing-download")

    with monkeypatch.context() as patch:
        patch.setattr(hub, "hf_hub_download", missing_download)
        with pytest.raises(HubReportError, match="could not download the published report"):
            publish_report(bundle, repo_id=_REPO)
        with pytest.raises(HubReportError, match="could not download the existing report"):
            publish_report(bundle, repo_id=_REPO)

    receipt = publish_report(bundle, repo_id=_REPO)
    assert len(hub.added) == 1
    output = tmp_path / "restore"
    output.mkdir()
    conflicting_receipt = output / MANIFEST_NAME
    conflicting_receipt.write_bytes(b"existing evidence")
    with pytest.raises(HubReportError, match="already exists with different bytes"):
        verify_report(receipt, output_dir=output)
    assert list(output.iterdir()) == [conflicting_receipt]
    assert conflicting_receipt.read_bytes() == b"existing evidence"


def test_publish_reports_precommit_os_errors_as_publication_failures(hub, report, monkeypatch):
    bundle = build_report_bundle(report, kind="cohort", scope="broad")

    def unavailable(*_args, **_kwargs):
        raise OSError("provider detail")

    for owner, method in ((hub, "repo_info"), (hub_reports, "_hub")):
        with monkeypatch.context() as patch:
            patch.setattr(owner, method, unavailable)
            with pytest.raises(
                HubReportError, match="^could not complete Hugging Face report publication$"
            ):
                publish_report(bundle, repo_id=_REPO)
    assert not hub.added


def test_trackio_handles_missing_raw_50ms_and_rejects_parent_paths(hub, report, tmp_path):
    bundle = build_report_bundle(report, kind="cohort", scope="broad")
    output = tmp_path / "restore"
    verify_report(publish_report(bundle, repo_id=_REPO), output_dir=output)
    summary_path = output / "summary.json"
    summary = strict_json_loads(summary_path.read_bytes())
    summary["aggregates"] = [row for row in summary["aggregates"] if row["tolerance_ms"] != 50]
    summary_bytes = canonical_json_bytes(summary)
    summary_path.write_bytes(summary_bytes)
    manifest_path = output / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_bytes())
    manifest["files"]["summary.json"] = {
        "size_bytes": len(summary_bytes),
        "sha256": sha256_hex(summary_bytes),
    }
    manifest_path.write_text(json.dumps(manifest))

    _, metrics, rows, _ = load_trackio_report(output, "cohort")
    assert rows and all(row["tolerance_ms"] != 50 for row in rows)
    assert "raw_50ms_micro_f1" not in metrics

    manifest["files"][".."] = {}
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Invalid artifact filename"):
        load_trackio_report(output, "cohort")


def test_paired_summary_preserves_populations_and_uses_the_canonical_validator(hub, evidence):
    with staged_summary_snapshot(*evidence) as stage:
        projection = build_stem_pilot_projection(stage)
        bundle = build_report_bundle(stage, kind="paired-summary", scope="pilot")
        from src.benchmark.dataset_identity import DatasetUse

        verified = Path("artifacts/benchmark/hpa-1056/verified.json")
        use = DatasetUse.model_validate(
            strict_json_loads(verified.read_bytes())["development"]["identity"]
        )
        with pytest.raises(HubReportError, match="paired-summary"):
            build_report_bundle(stage, kind="paired-summary", scope="pilot", dataset=use)
        assert bundle.identity["comparison_id"] == projection.tags["crux.comparison_id"]
        restored = verify_report(publish_report(bundle, repo_id=_REPO))
        assert restored.files == bundle.files
        for left, right in PAIRS:
            pair = f"{left}_vs_{right}__summary.json"
            assert strict_json_loads(restored.files[pair])["pairing"]["paired_ids"]
        original = stage / SUMMARY_NAME
        original.write_bytes(
            original.read_bytes().replace(b"fixed_candidates", b"wrong_candidates")
        )
        with pytest.raises(HubReportError, match="canonical paired evidence"):
            build_report_bundle(stage, kind="paired-summary", scope="pilot")


def test_cli_receipt_and_restore(hub, report, tmp_path):
    runner = CliRunner()
    provenance = tmp_path / "source.json"
    provenance.write_text(json.dumps({"source_git_revision": "a" * 40, "archive_sha256": "b" * 64}))
    args = [
        "--reports",
        str(report),
        "--kind",
        "synthetic",
        "--scope",
        "pilot",
        "--provenance",
        str(provenance),
    ]
    result = runner.invoke(
        benchmark,
        ["publish-hub-report", "--repo-id", _REPO, *args],
    )
    assert result.exit_code == 0, result.output
    wrong_repo = runner.invoke(
        benchmark, ["publish-hub-report", "--repo-id", "https://example.com", *args]
    )
    assert wrong_repo.exit_code == 1 and "repo ID in the form owner/repo" in wrong_repo.output
    receipt = tmp_path / "publication.json"
    receipt.write_text(result.output, encoding="utf-8")
    output = tmp_path / "restored"
    verified = runner.invoke(
        benchmark, ["verify-hub-report", "--receipt", str(receipt), "--output-dir", str(output)]
    )
    assert verified.exit_code == 0, verified.output
    assert strict_json_loads(verified.output.encode()) == strict_json_loads(result.output.encode())
    assert (output / "summary.json").read_bytes() == (report / "summary.json").read_bytes()
    receipt.write_text("{}", encoding="utf-8")
    invalid = runner.invoke(benchmark, ["verify-hub-report", "--receipt", str(receipt)])
    assert invalid.exit_code == 1 and invalid.output.startswith("Error:")


def test_publish_without_the_optional_sdk_gives_actionable_error(report, monkeypatch):
    bundle = build_report_bundle(report, kind="synthetic", scope="pilot")
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(HubReportError, match="install the hub extra"):
        publish_report(bundle, repo_id=_REPO)


def test_offline_bundle_never_imports_optional_sdk(report):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from pathlib import Path
sys.modules['huggingface_hub'] = None
from src.benchmark.hub_reports import HubReportError, build_report_bundle, publish_report
bundle = build_report_bundle(Path(sys.argv[1]), kind='synthetic', scope='pilot')
try:
    publish_report(bundle, repo_id='owner/private-crux-results')
except HubReportError as exc:
    assert 'install the hub extra' in str(exc)
else:
    raise AssertionError('publishing needs the optional SDK')
""",
            str(report),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_pinned_sdk_http_publication_and_reuse(report, monkeypatch):
    sdk = pytest.importorskip("huggingface_hub")
    from huggingface_hub.utils._http import default_client_factory

    assert sdk.__version__ == "1.27.0"
    with monkeypatch.context() as patch:
        patch.setattr(sdk, "get_token", lambda: None)
        with pytest.raises(HubReportError, match="configure a Hugging Face credential"):
            hub_reports._hub()
    monkeypatch.setenv("HF_TOKEN", "hf_test_only")
    monkeypatch.setenv("HF_ENDPOINT", "https://wrong.invalid")
    bundle = build_report_bundle(report, kind="synthetic", scope="pilot")
    root = f"/api/datasets/{_REPO}"
    initial, published, later = "a" * 40, "b" * 40, "c" * 40
    head = initial
    files = {}
    downloads = []
    parents = []

    def route(request):
        nonlocal head
        assert request.url.host == "huggingface.co"
        assert request.headers["authorization"] == "Bearer hf_test_only"
        path = request.url.path
        if path.startswith(f"{root}/revision/"):
            revision = path.rsplit("/", 1)[1]
            return httpx.Response(
                200,
                json={
                    "id": _REPO,
                    "private": True,
                    "sha": head if revision == "main" else revision,
                },
            )
        if path.startswith(f"{root}/paths-info/"):
            directory = {"path": bundle.path, "oid": "d" * 40, "type": "directory"}
            return httpx.Response(200, json=[directory] if files else [])
        if path == f"{root}/preupload/main":
            rows = json.loads(request.content)["files"]
            return httpx.Response(
                200,
                json={
                    "files": [
                        {"path": row["path"], "uploadMode": "regular", "shouldIgnore": False}
                        for row in rows
                    ]
                },
            )
        if path == f"{root}/commit/main":
            header, *adds = map(json.loads, request.content.splitlines())
            parents.append(header["value"]["parentCommit"])
            for entry in adds:
                assert entry["key"] == "file"
                payload = entry["value"]
                files[payload["path"]] = base64.b64decode(payload["content"])
            head = published
            return httpx.Response(
                200,
                json={
                    "commitOid": published,
                    "commitUrl": f"https://huggingface.co/datasets/{_REPO}/commit/{published}",
                },
            )
        if path.startswith(f"{root}/tree/"):
            return httpx.Response(
                200,
                json=[
                    {
                        "type": "file",
                        "path": name,
                        "oid": "d" * 40,
                        "size": len(content),
                        "lastCommit": {
                            "id": published,
                            "title": "Publish Crux report",
                            "date": "2026-12-10T12:00:00Z",
                        },
                    }
                    for name, content in files.items()
                ],
            )
        prefix = f"/datasets/{_REPO}/resolve/{published}/"
        if path.startswith(prefix):
            content = files[path.removeprefix(prefix)]
            if request.method != "HEAD":
                downloads.append(path)
            return httpx.Response(
                200,
                headers={
                    "x-repo-commit": published,
                    "etag": '"abc"',
                    "content-length": str(len(content)),
                },
                content=b"" if request.method == "HEAD" else content,
            )
        raise AssertionError(f"unexpected SDK request {request.method} {path}")

    sdk.set_client_factory(lambda: httpx.Client(transport=httpx.MockTransport(route)))
    try:
        first = publish_report(bundle, repo_id=_REPO)
        head = later
        second = publish_report(bundle, repo_id=_REPO)
        assert asdict(first) == asdict(second)
        assert first.commit_sha == published
        assert parents == [initial]
        assert len(downloads) == 2 * len(files)
    finally:
        sdk.set_client_factory(default_client_factory)
