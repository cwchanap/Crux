import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.hpa1061 import dataset_fixture as fixture

REPO_ID = "owner/private-fixture"


class FixtureHub:
    private = True

    def __init__(self):
        self.revisions = [{".gitattributes": b""}]
        self.titles = ["initial commit"]

    @property
    def head(self):
        return f"{len(self.revisions):040x}"

    def create_repo(self, repo_id, *, repo_type, private, exist_ok, token):
        assert (repo_id, repo_type, private, exist_ok, token) == (
            REPO_ID,
            "dataset",
            True,
            True,
            True,
        )

    def repo_info(self, repo_id, *, repo_type, revision, token):
        assert (repo_id, repo_type, token) == (REPO_ID, "dataset", True)
        return SimpleNamespace(
            id=repo_id, private=self.private, sha=self.head if revision == "main" else revision
        )

    def list_repo_commits(self, repo_id, *, repo_type, revision, token):
        assert (repo_id, repo_type, revision, token) == (REPO_ID, "dataset", self.head, True)
        return [
            SimpleNamespace(title=title, commit_id=f"{index:040x}")
            for index, title in reversed(list(enumerate(self.titles, start=1)))
        ]

    def list_repo_files(self, repo_id, *, repo_type, revision, token):
        assert (repo_id, repo_type, revision, token) == (REPO_ID, "dataset", self.head, True)
        return self.revisions[-1].keys()

    def create_commit(
        self, repo_id, *, repo_type, revision, parent_commit, operations, commit_message, token
    ):
        assert (repo_id, repo_type, revision, parent_commit, token) == (
            REPO_ID,
            "dataset",
            "main",
            self.head,
            True,
        )
        changed = dict(operations)
        assert set(changed) == (
            {fixture.MANIFEST, fixture.CHART, fixture.AUDIO}
            if len(self.titles) == 1
            else {fixture.MANIFEST, fixture.CHART}
        )
        self.revisions.append(self.revisions[-1] | changed)
        self.titles.append(commit_message)
        return SimpleNamespace(oid=self.head)

    def download(self, repo_id, name, *, repo_type, revision, local_dir, force_download, token):
        assert (repo_id, repo_type, force_download, token) == (REPO_ID, "dataset", True, True)
        path = Path(local_dir) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.revisions[int(revision, 16) - 1][name])


@pytest.fixture
def hub(monkeypatch):
    api = FixtureHub()
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(
            HfApi=lambda: api,
            CommitOperationAdd=lambda name, content: (name, content),
            hf_hub_download=api.download,
        ),
    )
    return api


def test_fixture_publishes_and_independently_restores_both_revisions(hub):
    result = fixture.publish_fixture(REPO_ID)
    first, corrected = result["revisions"]
    assert first["revision"] != corrected["revision"]
    assert first["lane"] == "11" and corrected["lane"] == "12"
    assert first["sha256"][fixture.AUDIO] == corrected["sha256"][fixture.AUDIO]
    assert first["sha256"][fixture.CHART] != corrected["sha256"][fixture.CHART]
    assert fixture.publish_fixture(REPO_ID) == result
    assert len(hub.revisions) == 3

    hub.revisions[1][fixture.CHART] = hub.revisions[2][fixture.CHART]
    with pytest.raises(ValueError, match="SHA-256 verification"):
        fixture.verify_fixture(REPO_ID, first["revision"], corrected["revision"])


def test_fixture_rejects_public_destination_before_committing(hub):
    hub.private = False
    with pytest.raises(ValueError, match="private dataset"):
        fixture.publish_fixture(REPO_ID)
    assert len(hub.revisions) == 1
