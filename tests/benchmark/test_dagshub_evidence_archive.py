import json
import os
import stat
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from scripts import archive_dagshub_evidence as archive


def test_download_artifact_reads_to_eof_or_one_byte_past_limit(monkeypatch):
    monkeypatch.setattr(archive, "REPORT_LIMIT", 6)

    def download(chunks):
        def request(url, *, stream):
            assert stream
            return nullcontext(SimpleNamespace(iter_content=lambda *, chunk_size: chunks))

        monkeypatch.setattr(archive, "request_dagshub", request)
        return archive.download_artifact("/0/run/artifacts", "report.json")

    assert download(iter([b"ab", b"", b"cd", b"ef"])) == b"abcdef"

    def oversized():
        yield b"ab"
        yield b"cdefghi"
        pytest.fail("oversized artifact continued downloading")

    assert download(oversized()) == b"abcdefg"


def test_checkpoint_repairs_only_an_incomplete_tail(tmp_path):
    checkpoint = tmp_path / "history.jsonl"
    complete = b'{"key":"f1"}\n'
    checkpoint.write_bytes(complete + b'{"key":')
    if os.name == "posix":
        checkpoint.chmod(0o644)
    with checkpoint.open("rb") as source:
        assert list(archive.read_history_records(source)) == [{"key": "f1"}]
    with archive.open_history_checkpoint(checkpoint) as target:
        assert list(archive.read_history_records(target, repair_tail=True)) == [{"key": "f1"}]
        target.write(complete)
    assert checkpoint.read_bytes() == complete * 2
    if os.name == "posix":
        assert stat.S_IMODE(checkpoint.stat().st_mode) == 0o600

    checkpoint.write_bytes(complete + b'{"key":\n' + complete)
    with (
        archive.open_history_checkpoint(checkpoint) as target,
        pytest.raises(json.JSONDecodeError),
    ):
        list(archive.read_history_records(target, repair_tail=True))
    assert checkpoint.read_bytes() == complete + b'{"key":\n' + complete


def test_bucket_inventory_follows_next_token(monkeypatch):
    first = {"entries": [{"path": "one"}], "next_token": "page-two"}
    second = {"entries": [{"path": "two"}]}
    pages = iter([first, second])
    requests = []

    def request_page(url, *, params):
        requests.append(params)
        return SimpleNamespace(json=lambda: next(pages))

    monkeypatch.setattr(archive, "request_dagshub", request_page)
    assert archive.read_bucket_inventory() == {"entries": [{"path": "one"}, {"path": "two"}]}
    assert requests == [{"paging": "true"}, {"paging": "true", "from_token": "page-two"}]


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX symlink and mode checks")
def test_pack_failure_leaves_no_zip_and_success_never_overwrites(tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    archive.write_json(staging / "inventory.json", {"run_ids": []})
    checkpoint = tmp_path / "metrics.jsonl"
    checkpoint.touch()
    broken = staging / "zzz"
    broken.symlink_to(staging / "inventory.json")
    destination = tmp_path / "evidence.zip"

    with pytest.raises(ValueError, match="Unexpected symbolic link"):
        archive.pack_snapshot(staging, destination, checkpoint)
    assert set(tmp_path.iterdir()) == {staging, checkpoint}

    broken.unlink()
    archive.pack_snapshot(staging, destination, checkpoint)
    assert stat.S_IMODE(destination.stat().st_mode) == 0o600
    original = destination.read_bytes()
    with pytest.raises(FileExistsError):
        archive.pack_snapshot(staging, destination, checkpoint)
    assert destination.read_bytes() == original


def test_pack_rejects_existing_archive_manifest(tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    archive.write_json(staging / "inventory.json", {"run_ids": []})
    archive.write_json(staging / "manifest.json", {})
    checkpoint = tmp_path / "metrics.jsonl"
    checkpoint.touch()
    destination = tmp_path / "evidence.zip"

    with pytest.raises(ValueError, match="reserved archive manifest name"):
        archive.pack_snapshot(staging, destination, checkpoint)
    assert set(tmp_path.iterdir()) == {staging, checkpoint}


@pytest.mark.parametrize("timing_available", [False, True])
def test_paired_archive_uses_summary_to_detect_optional_timing(
    tmp_path, monkeypatch, timing_available
):
    source_id = "1" * 32
    run = SimpleNamespace(
        info=SimpleNamespace(
            run_id=source_id, artifact_uri=f"mlflow-artifacts:/0/{source_id}/artifacts"
        ),
        data=SimpleNamespace(tags={"crux.record_type": "paired_summary"}),
    )
    client = SimpleNamespace(list_artifacts=lambda *_args: [])
    downloads = []

    def download_artifact(source_root, path):
        downloads.append(path)
        if path.endswith("/stem-pilot-summary.json"):
            return json.dumps({"pipeline_timing_available": timing_available}).encode()
        return b"report"

    monkeypatch.setattr(archive, "download_artifact", download_artifact)
    records = archive.inventory_artifacts(client, run, tmp_path)
    timing = next(row for row in records if row["path"].endswith("/pipeline-metrics.json"))
    assert timing["status"] == ("archived" if timing_available else "not_expected")
    assert (timing["path"] in downloads) is timing_available
