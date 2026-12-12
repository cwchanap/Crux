"""Private, append-only transport for the existing Crux excerpt manifest."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import Field

from src.benchmark import clean_excerpts as ce
from src.benchmark import hub_reports
from src.benchmark.artifact_io import publish_immutable_file, read_regular_file_no_follow
from src.benchmark.backend_identity import canonical_json_bytes, sha256_hex
from src.benchmark.dataset_identity import DatasetPin, DatasetRequest, DatasetUse
from src.benchmark.recording_groups import Record, Text
from src.benchmark.reference_timing import read_reference_events

CARD = b"""---
license: other
---
# Private Crux drum references

Use the Crux client with a full Dataset commit and a manifest SHA-256. Each
`releases/<sha256>.json` is a canonical crux.excerpts/v1 manifest. Digests
resolve to `objects/<sha256>.bin`. Retain old commits and objects.

Times are half-open milliseconds on the source recording. Local labels subtract
the clip start once. The common vocabulary is kick, snare, hihat, crash, ride
and tom. Only verified complete cores with events qualify for clean scoring.
Train only on complete training clips for the requested classes. Unverified
charts are for chart agreement only. Respect recording groups, reservations
and the latest exposure ledger. Keep all audio, references and previews private.
"""


class Storage(Record):
    owner: Text
    used_bytes: int = Field(ge=0)
    limit_bytes: int = Field(gt=0)


@dataclass(frozen=True)
class Inputs:
    release: Path
    source_cache: Path
    chart_cache: Path
    timing_events: Path


@dataclass(frozen=True)
class Selection:
    release: ce.Release
    identity: DatasetUse

    @property
    def recordings(self):
        return self.release.recordings

    @property
    def examples(self):
        return self.release.examples(self.identity.split, self.identity.role)

    @property
    def outcome(self):
        if self.identity.role == "chart":
            return "chart_agreement" if self.recordings else "empty"
        return "available" if self.examples else "insufficient_clean_data"

    def receipt(self):
        return dict(
            identity=self.identity.model_dump(),
            recordings=len(self.recordings),
            examples=len(self.examples),
            outcome=self.outcome,
        )


def _cache(root, digest):
    return root / "sha256" / digest[:2] / digest


def _assets(row):
    yield row.reference_sha256, "events/" + row.reference_sha256 + ".jsonl"
    for view in row.views:
        yield view.sha256, "audio/" + view.sha256 + ".wav"


def _native(data, row):
    events = read_reference_events(data)
    if not events or any(
        (e.source_audio_content_hash, e.selected_chart_content_hash, e.source_audio_key)
        != (row.source_sha256, row.chart_sha256, row.source_id)
        for e in events
    ):
        raise ValueError("native timing evidence disagrees with the recording")
    return events


def _object(digest):
    return f"objects/{digest}.bin"


def _manifest(digest):
    return f"releases/{digest}.json"


def _files(inputs):
    loaded = ce.load(inputs.release, expected_id=inputs.release.name)
    paths = {}
    for r in loaded.recordings:
        paths.update({digest: inputs.release / name for digest, name in _assets(r)})
        paths[r.chart_sha256] = _cache(inputs.chart_cache, r.chart_sha256)
        paths[r.source_sha256] = _cache(inputs.source_cache, r.source_sha256)
        paths[r.events_sha256] = inputs.timing_events / (r.events_sha256 + ".jsonl")
        _native(read_regular_file_no_follow(paths[r.events_sha256]), r)
    files = {_manifest(loaded.release_id): loaded.manifest.content(), "README.md": CARD}
    for digest, path in paths.items():
        if sha256_hex(read_regular_file_no_follow(path)) != digest:
            raise ValueError("input digest mismatch")
        files[_object(digest)] = path
    return loaded.release_id, files


def _private(api, repo_id, revision):
    info = api.repo_info(repo_id, repo_type="dataset", revision=revision)
    if info.id != repo_id or info.private is not True:
        raise ValueError("expected the requested private dataset")
    if revision != "main" and info.sha != revision:
        raise ValueError("wrong pinned dataset revision")
    return hub_reports._check_commit_sha(info.sha)


def _download(api, pin, name, cache_dir):
    return Path(
        api.hf_hub_download(
            pin.repo_id, name, revision=pin.commit_sha, repo_type="dataset", cache_dir=cache_dir
        )
    ).read_bytes()


def _checked(api, pin, name, digest, cache_dir):
    data = _download(api, pin, name, cache_dir)
    if sha256_hex(data) != digest:
        raise ValueError("downloaded object digest mismatch")
    return data


def _verify(api, pin, files):
    _private(api, pin.repo_id, pin.commit_sha)
    with TemporaryDirectory(prefix="crux-dataset-check-") as cache:

        def check(name):
            if name == "README.md":
                expected = sha256_hex(CARD)
            elif name == _manifest(pin.manifest_sha256):
                expected = pin.manifest_sha256
            else:
                expected = Path(name).stem
            _checked(api, pin, name, expected, cache)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(check, files))


def publish(
    inputs: Inputs, *, repo_id: str, usage: Storage, report: Callable | None = None, dry_run=False
):
    """Report growth before upload, check the parent and read every object back."""
    hub_reports._check_repo_id(repo_id)
    if repo_id.split("/")[0] != usage.owner:
        raise ValueError("quota evidence is for another namespace")
    api, add = hub_reports._hub()
    head = _private(api, repo_id, "main")
    digest, files = _files(inputs)
    tree = {
        x.path: x
        for x in api.list_repo_tree(
            repo_id, repo_type="dataset", revision=head, recursive=True, expand=True
        )
        if hasattr(x, "size")
    }
    sizes = {
        name: (len(value) if isinstance(value, bytes) else value.stat().st_size)
        for name, value in files.items()
    }
    missing = sorted(files.keys() - tree.keys())
    needed = sum(sizes[k] for k in missing)
    plan = dict(
        **usage.model_dump(),
        repo_id=repo_id,
        parent_commit=head,
        manifest_sha256=digest,
        selected_files=sizes,
        selected_bytes=sum(sizes.values()),
        new_files=missing,
        new_bytes=needed,
        projected_bytes=usage.used_bytes + needed,
    )
    if report:
        report(plan)
    if plan["projected_bytes"] > usage.limit_bytes:
        raise ValueError("insufficient private storage capacity")
    if dry_run:
        return plan
    path = _manifest(digest)
    if path in tree:
        last_commit = tree[path].last_commit
        if not last_commit or not last_commit.oid:
            raise ValueError("missing manifest commit metadata")
        revision = last_commit.oid
    else:
        if "README.md" in tree:
            existing = Path(
                api.hf_hub_download(repo_id, "README.md", repo_type="dataset", revision=head)
            )
            if existing.read_bytes() != CARD:
                raise ValueError("unrecognized dataset card")
        operations = [add(path_in_repo=name, path_or_fileobj=files[name]) for name in missing]
        revision = api.create_commit(
            repo_id,
            operations,
            repo_type="dataset",
            revision="main",
            parent_commit=head,
            commit_message=f"Publish Crux excerpts {digest}",
        ).oid
    pin = DatasetPin(repo_id=repo_id, commit_sha=revision, manifest_sha256=digest)
    _verify(api, pin, files)
    return pin


def fetch(pin: DatasetPin, root: Path, *, split, view, role, sources=None, cache_dir=None):
    """Fetch a single selection. An explicit cohort must match in full."""
    request = DatasetRequest(split=split, role=role, view=view)
    pin = DatasetPin.model_validate(pin.model_dump())
    api, _ = hub_reports._hub()
    _private(api, pin.repo_id, pin.commit_sha)
    raw = _checked(api, pin, _manifest(pin.manifest_sha256), pin.manifest_sha256, cache_dir)
    manifest = ce.read_manifest(raw, expected_id=pin.manifest_sha256)
    if manifest.recordings and not any(
        v.view == view for r in manifest.recordings for v in r.views
    ):
        raise ValueError("requested view is absent")
    rows = [
        r
        for r in manifest.recordings
        if r.split == split
        and (sources is None or r.source_sha256 in sources)
        and (
            role == "chart"
            or any(
                d.quality == "complete" and set(d.complete_classes) == set(ce.CLASSES)
                for d in r.decisions
            )
        )
    ]
    if sources is not None and (
        not rows or sorted(r.source_sha256 for r in rows) != sorted(sources)
    ):
        raise ValueError("requested cohort is missing or crosses splits")
    # A complete core can contain only silence. Check labels before selecting audio.
    references = {}
    if role == "benchmark":
        eligible = []
        for row in rows:
            digest = row.reference_sha256
            if digest not in references:
                references[digest] = _checked(api, pin, _object(digest), digest, cache_dir)
            events = ce.parse_labels(references[digest])
            if any("benchmark" in ce.allowed_uses(row, d, events) for d in row.decisions):
                eligible.append(row)
        if sources is not None and len(eligible) != len(rows):
            raise ValueError("requested cohort includes ineligible benchmark recordings")
        rows = eligible
    keys = [r.source_sha256 for r in rows]
    views = [v for row in rows for v in row.views if v.view == view]
    if len(views) != len(rows):
        raise ValueError("requested view is absent")
    identity = DatasetUse(
        **pin.model_dump(),
        **request.model_dump(),
        cohort_sha256=sha256_hex(canonical_json_bytes(keys)),
        preprocessing_sha256=sha256_hex(canonical_json_bytes([v.model_dump() for v in views])),
    )
    objects = {}

    def include(digest, path):
        objects.setdefault(digest, set()).add(path)

    for row, selected in zip(rows, views, strict=True):
        include(row.reference_sha256, root / "events" / (row.reference_sha256 + ".jsonl"))
        include(selected.sha256, root / "audio" / (selected.sha256 + ".wav"))
        if role == "chart":
            for digest in [row.events_sha256, row.chart_sha256, row.source_sha256]:
                include(digest, root / "originals" / digest)

    def restore(item):
        digest, paths = item
        data = references.get(digest)
        if data is None:
            data = _checked(api, pin, _object(digest), digest, cache_dir)
        for path in paths:
            publish_immutable_file(path, data)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(restore, objects.items()))
    publish_immutable_file(root / "manifest.json", raw)
    release = ce.load(root, expected_id=pin.manifest_sha256, sources=keys, view=view)
    if role == "chart":
        for r in rows:
            _native(read_regular_file_no_follow(root / "originals" / r.events_sha256), r)
    return Selection(release, identity)


def measure_storage(owner):
    """Bound private namespace history using repository metadata and all visible revisions."""
    api, _ = hub_reports._hub()
    account = api.whoami()
    if account["name"] != owner or type(account.get("isPro")) is not bool:
        raise ValueError("cannot confirm the personal namespace allowance")
    if any(api.list_buckets(namespace=owner)):
        raise ValueError("verify bucket usage before publishing to this namespace")
    used = 0
    for kind in ("model", "dataset", "space"):
        for repo in getattr(api, "list_" + kind + "s")(author=owner):
            if not repo.private:
                continue
            info = api.repo_info(repo.id, repo_type=kind, expand=["usedStorage", "private"])
            if (
                info.private is not True
                or type(info.used_storage) is not int
                or info.used_storage < 0
            ):
                raise ValueError("private storage usage unavailable")
            # Hub storage can lag and can omit small Git files. Include historical
            # versions even when their paths no longer occur at the branch tip.
            versions = {}
            for rev in api.list_repo_commits(repo.id, repo_type=kind):
                for entry in api.list_repo_tree(
                    repo.id, repo_type=kind, revision=rev.commit_id, recursive=True
                ):
                    if hasattr(entry, "size"):
                        versions[entry.path, entry.blob_id] = entry.size
            used += max(info.used_storage, sum(versions.values()))
    return Storage(owner=owner, used_bytes=used, limit_bytes=10**12 if account["isPro"] else 10**11)
