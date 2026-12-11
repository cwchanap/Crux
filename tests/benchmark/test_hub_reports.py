"""Publication checks without requiring Hub credentials or the optional SDK."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from click.testing import CliRunner

from experiments.hpa1061.report_fixture import write_synthetic_report
from src.benchmark import hub_reports
from src.benchmark.backend_identity import strict_json_loads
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


def test_paired_summary_preserves_populations_and_uses_the_canonical_validator(hub, evidence):
    with staged_summary_snapshot(*evidence) as stage:
        projection = build_stem_pilot_projection(stage)
        bundle = build_report_bundle(stage, kind="paired-summary", scope="pilot")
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
    result = runner.invoke(
        benchmark,
        [
            "publish-hub-report",
            "--repo-id",
            _REPO,
            "--reports",
            str(report),
            "--kind",
            "synthetic",
            "--scope",
            "pilot",
        ],
    )
    assert result.exit_code == 0, result.output
    receipt = tmp_path / "publication.json"
    receipt.write_text(result.output, encoding="utf-8")
    output = tmp_path / "restored"
    verified = runner.invoke(
        benchmark, ["verify-hub-report", "--receipt", str(receipt), "--output-dir", str(output)]
    )
    assert verified.exit_code == 0, verified.output
    assert strict_json_loads(verified.output.encode()) == strict_json_loads(result.output.encode())
    assert (output / "summary.json").read_bytes() == (report / "summary.json").read_bytes()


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
