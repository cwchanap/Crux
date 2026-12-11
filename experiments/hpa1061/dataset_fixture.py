"""Publish and restore two revisions of a tiny private Crux dataset fixture."""

import argparse
import re
import struct
import wave
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from src.benchmark.backend_identity import canonical_json_bytes, sha256_hex
from src.benchmark.dtx_parser import parse_dtx_file
from src.benchmark.input_view import load_direct_audio

MANIFEST = "fixture/manifest.json"
AUDIO = "fixture/audio/click.wav"
CHART = "fixture/annotations/click.dtx"
FRAME_COUNT = 4410
COMMIT_TITLES = ("Publish Crux transport fixture v1", "Publish Crux transport fixture v2")


def fixture_files(version: int) -> dict[str, bytes]:
    if version not in (1, 2):
        raise ValueError("fixture version must be 1 or 2")
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 44100, FRAME_COUNT, "NONE", "not compressed"))
        wav.writeframes(struct.pack("<hhh", 0, 16000, -12000) + bytes((FRAME_COUNT - 3) * 2))
    lane = "11" if version == 1 else "12"
    files = {
        AUDIO: buffer.getvalue(),
        CHART: f"#TITLE Crux synthetic click\n#BPM 120\n#WAV01 ../audio/click.wav\n#000{lane}: 01\n".encode(),
    }
    files[MANIFEST] = canonical_json_bytes(
        {
            "fixture": "crux-synthetic-click",
            "version": version,
            "files": {name: sha256_hex(content) for name, content in files.items()},
        },
        trailing_newline=True,
    )
    return files


def verify_files(root: Path, version: int) -> dict:
    hashes = {}
    for name, expected in fixture_files(version).items():
        actual_hash = sha256_hex((root / name).read_bytes())
        if actual_hash != sha256_hex(expected):
            raise ValueError(f"fixture version {version} failed SHA-256 verification: {name}")
        hashes[name] = actual_hash

    audio = load_direct_audio(
        root / AUDIO,
        source_audio_id="crux-synthetic-click",
        input_view_id="full_mix",
        max_input_audio_frames=FRAME_COUNT,
    )
    chart = parse_dtx_file(root / CHART)
    lane = "11" if version == 1 else "12"
    events = [
        (event.measure, event.position, event.lane_id, event.note_id) for event in chart.events
    ]
    if audio.audio_frame_count != FRAME_COUNT or events != [(0, 0.0, lane, "01")]:
        raise ValueError("decoded audio or reference differs from the expected fixture")
    if (root / CHART).parent.joinpath(chart.wav_table["01"]).resolve() != (root / AUDIO).resolve():
        raise ValueError("decoded reference points to a different audio file")
    return {"version": version, "sha256": hashes, "frames": audio.audio_frame_count, "lane": lane}


def local_check() -> dict:
    with TemporaryDirectory(prefix="crux-fixture-") as directory:
        revisions = []
        for version in (1, 2):
            root = Path(directory) / str(version)
            for name, content in fixture_files(version).items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            revisions.append(verify_files(root, version))
    return {"revisions": revisions}


def _private_revision(api, repo_id: str, revision: str) -> str:
    info = api.repo_info(repo_id, repo_type="dataset", revision=revision, token=True)
    if info.private is not True or info.id != repo_id:
        raise ValueError(f"expected a private dataset at {repo_id}")
    if not isinstance(info.sha, str) or not re.fullmatch(r"[0-9a-f]{40}", info.sha):
        raise ValueError("Hub did not return a full commit SHA")
    return info.sha


def publish_fixture(repo_id: str) -> dict:
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True, token=True)
    head = _private_revision(api, repo_id, "main")
    history = api.list_repo_commits(repo_id, repo_type="dataset", revision=head, token=True)
    existing = [commit for commit in reversed(history) if commit.title in COMMIT_TITLES]
    if tuple(commit.title for commit in existing) != COMMIT_TITLES[: len(existing)]:
        raise ValueError("the fixture commits are duplicated or out of sequence")
    revisions = [commit.commit_id for commit in existing]
    if revisions:
        _restore(api, repo_id, head, len(revisions))
    for version in range(len(revisions) + 1, 3):
        files = fixture_files(version)
        if version == 2:
            del files[AUDIO]
        else:
            paths = set(
                api.list_repo_files(repo_id, repo_type="dataset", revision=head, token=True)
            )
            if paths.intersection(files):
                raise ValueError("fixture files already exist without a verified manifest history")
        commit = api.create_commit(
            repo_id,
            repo_type="dataset",
            revision="main",
            parent_commit=head,
            operations=[CommitOperationAdd(name, content) for name, content in files.items()],
            commit_message=COMMIT_TITLES[version - 1],
            token=True,
        )
        head = _private_revision(api, repo_id, commit.oid)
        revisions.append(head)
        _restore(api, repo_id, head, version)
    return verify_fixture(repo_id, *revisions)


def _restore(api, repo_id: str, revision: str, version: int) -> dict:
    from huggingface_hub import hf_hub_download

    if (
        not re.fullmatch(r"[0-9a-f]{40}", revision)
        or _private_revision(api, repo_id, revision) != revision
    ):
        raise ValueError("restore requires an exact full commit SHA")
    with TemporaryDirectory(prefix="crux-fixture-restore-") as directory:
        for name in (MANIFEST, AUDIO, CHART):
            hf_hub_download(
                repo_id,
                name,
                repo_type="dataset",
                revision=revision,
                local_dir=directory,
                force_download=True,
                token=True,
            )
        return {"revision": revision, **verify_files(Path(directory), version)}


def verify_fixture(repo_id: str, first: str, corrected: str) -> dict:
    from huggingface_hub import HfApi

    if first == corrected:
        raise ValueError("fixture revisions must be distinct")
    api = HfApi()
    return {
        "repo_id": repo_id,
        "repo_type": "dataset",
        "revisions": [_restore(api, repo_id, first, 1), _restore(api, repo_id, corrected, 2)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("local-check")
    publish = commands.add_parser("publish")
    publish.add_argument("repo_id")
    restore = commands.add_parser("restore")
    restore.add_argument("repo_id")
    restore.add_argument("first")
    restore.add_argument("corrected")
    options = parser.parse_args()

    if options.command == "local-check":
        result = local_check()
    elif options.command == "publish":
        result = publish_fixture(options.repo_id)
    else:
        result = verify_fixture(options.repo_id, options.first, options.corrected)
    print(canonical_json_bytes(result).decode())


if __name__ == "__main__":
    main()
