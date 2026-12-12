"""Publish and restore small canonical benchmark bundles in a private Hub Dataset."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType

from httpx import HTTPError

from src.benchmark.artifact_io import open_regular_file_no_follow, publish_immutable_file
from src.benchmark.backend_identity import (
    JsonValue,
    canonical_json_bytes,
    require_sha256,
    sha256_hex,
    strict_json_loads,
)
from src.benchmark.dataset_identity import DatasetUse
from src.benchmark.mlflow_export import REPORT_ARTIFACT_NAMES
from src.benchmark.reports import load_published_cohort_reports
from src.benchmark.stem_pilot_mlflow import (
    PIPELINE_METRICS,
    SUMMARY_NAME,
    stem_pilot_report_names,
    validate_stem_pilot_evidence,
)

PUBLICATION_VERSION = "crux.hub-report/v1"
REPORT_KINDS = ("synthetic", "cohort", "paired-summary")
REPORT_SCOPES = ("broad", "reviewed", "pilot")
MANIFEST_NAME = "receipt.json"
_REPO_TYPE = "dataset"
_REVISION = "main"
_PROVENANCE_KEYS = {"provider", "experiment_id", "run_id", "source_git_revision", "archive_sha256"}
_REPO_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*")
_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
_MAX_FILE_BYTES = 8 * 1024**2
_MAX_BUNDLE_BYTES = 32 * 1024**2
_MAX_ATTEMPTS = 4


class HubReportError(ValueError):
    """A report or its Hub metadata could not be validated or published."""


class HubReportConflict(HubReportError):
    """Canonical report identity already exists with different evidence."""


@dataclass(frozen=True)
class ReportBundle:
    kind: str
    scope: str
    identity: Mapping[str, str]
    provenance: Mapping[str, str]
    path: str
    files: Mapping[str, bytes]
    fingerprint: str
    manifest_bytes: bytes
    scored_fingerprint: str | None = None


@dataclass(frozen=True)
class HubReportReceipt:
    repo_id: str
    repo_type: str
    commit_sha: str
    path: str
    manifest_sha256: str
    fingerprint: str
    identity: dict[str, str]
    scope: str
    kind: str
    files: dict[str, dict[str, str | int]]
    provenance: dict[str, str]
    publication_version: str


def _check_kind_scope(kind: str, scope: str) -> None:
    if kind not in REPORT_KINDS or scope not in REPORT_SCOPES:
        raise HubReportError("unknown report kind or scope")
    if kind == "paired-summary" and scope != "pilot":
        raise HubReportError("paired stem-pilot summaries require pilot scope")


def _report_names(kind: str, *, include_pipeline_metrics: bool) -> tuple[str, ...]:
    if kind == "paired-summary":
        return stem_pilot_report_names(include_pipeline_metrics=include_pipeline_metrics)
    return REPORT_ARTIFACT_NAMES


def _read_report_file(path: Path) -> bytes:
    with open_regular_file_no_follow(path) as stream:
        content = stream.read(_MAX_FILE_BYTES + 1)
    if not content or len(content) > _MAX_FILE_BYTES:
        raise HubReportError(f"invalid report file size for {path.name}")
    return content


def _read_provenance(provenance: Mapping[str, str] | None) -> dict[str, str]:
    if provenance is None:
        return {}
    if not isinstance(provenance, Mapping) or not set(provenance) <= _PROVENANCE_KEYS:
        raise HubReportError("unknown report provenance fields")
    if any(
        not isinstance(value, str) or not value or len(value) > 200 for value in provenance.values()
    ):
        raise HubReportError("provenance fields must be nonempty strings of at most 200 characters")
    if "source_git_revision" in provenance:
        _check_commit_sha(provenance["source_git_revision"])
    if "archive_sha256" in provenance:
        require_sha256(provenance["archive_sha256"], "archive_sha256")
    return dict(provenance)


def _check_commit_sha(value: str) -> str:
    if not isinstance(value, str) or _COMMIT_SHA.fullmatch(value) is None:
        raise HubReportError("expected a full lowercase Git commit SHA")
    return value


def _check_repo_id(repo_id: str) -> None:
    if not isinstance(repo_id, str) or _REPO_ID.fullmatch(repo_id) is None:
        raise HubReportError("expected a Hub Dataset repo ID in the form owner/repo")


def _report_path(kind: str, scope: str, identity: Mapping[str, str]) -> str:
    key = "comparison_id" if kind == "paired-summary" else "cohort_id"
    canonical_id = identity.get(key)
    if not isinstance(canonical_id, str) or not canonical_id:
        raise HubReportError(f"missing canonical report identity field {key}")
    # Keep pre-dataset publication paths byte-for-byte stable.
    dataset = DatasetUse.from_identity(identity)
    if dataset is not None:
        canonical_id = dataset.content().decode("utf-8") + canonical_id
    version = PUBLICATION_VERSION.rsplit("/", 1)[-1]
    return f"reports/{version}/{kind}/{scope}/{sha256_hex(canonical_id.encode('utf-8'))}"


def _report_identity(files: Mapping[str, bytes], kind: str) -> dict[str, str]:
    with TemporaryDirectory(prefix="crux-hub-report-") as directory:
        stage = Path(directory)
        for name, content in files.items():
            (stage / name).write_bytes(content)
        if kind != "paired-summary":
            return asdict(load_published_cohort_reports(stage, verify_markdown=True).identity)
        summary = validate_stem_pilot_evidence(stage)
        if canonical_json_bytes(summary, trailing_newline=True) != files[SUMMARY_NAME]:
            raise HubReportError("stem-pilot summary disagrees with its canonical paired evidence")
        return {
            key: summary[key] for key in ("comparison_id", "comparison_version", "scope_sha256")
        }


def _manifest_payload(
    kind: str,
    scope: str,
    identity: Mapping[str, str],
    provenance: Mapping[str, str],
    files: dict[str, dict[str, str | int]],
) -> dict[str, JsonValue]:
    return {
        "publication_version": PUBLICATION_VERSION,
        "kind": kind,
        "scope": scope,
        "identity": dict(identity),
        "provenance": dict(provenance),
        "files": files,
    }


def _file_digests(files: Mapping[str, bytes]) -> dict[str, dict[str, str | int]]:
    return {
        name: {"sha256": sha256_hex(content), "size_bytes": len(content)}
        for name, content in files.items()
    }


def _manifest_bytes(payload: dict[str, JsonValue], fingerprint: str) -> bytes:
    manifest = canonical_json_bytes({**payload, "fingerprint": fingerprint}, trailing_newline=True)
    if len(manifest) > _MAX_FILE_BYTES:
        raise HubReportError("report manifest exceeds the file size limit")
    return manifest


def _build_bundle(
    kind: str,
    scope: str,
    provenance: Mapping[str, str] | None,
    files: Mapping[str, bytes],
    dataset: DatasetUse | None = None,
) -> ReportBundle:
    _check_kind_scope(kind, scope)
    if set(files) != set(_report_names(kind, include_pipeline_metrics=PIPELINE_METRICS in files)):
        raise HubReportError("report file set disagrees with the allowlist")
    if any(
        not isinstance(content, bytes) or not 0 < len(content) <= _MAX_FILE_BYTES
        for content in files.values()
    ):
        raise HubReportError("invalid report file size or content")
    if sum(map(len, files.values())) > _MAX_BUNDLE_BYTES:
        raise HubReportError("report bundle exceeds the size limit")
    try:
        provenance = _read_provenance(provenance)
        identity = _report_identity(files, kind)
        if dataset is not None:
            if kind == "paired-summary":
                raise HubReportError("paired-summary cannot use a single-view dataset receipt")
            if identity["input_view_id"] != dataset.view:
                raise HubReportError("report and dataset views differ")
            if kind == "cohort" and (
                dataset.split != "development"
                or dataset.role != "chart"
                or sha256_hex(b"[]") in (dataset.cohort_sha256, dataset.preprocessing_sha256)
            ):
                raise HubReportError(
                    "verified replay requires a nonempty development chart selection"
                )
            if kind == "synthetic" and (
                identity["cohort_id"] != "hpa1061-synthetic-cohort-v1"
                or identity["reference_manifest_sha256"]
                != sha256_hex(b"HPA-1061 synthetic reference manifest")
            ):
                raise HubReportError(
                    "dataset-backed synthetic reports require the controlled fixture"
                )
            identity.update(dataset.fields())
        payload = _manifest_payload(kind, scope, identity, provenance, _file_digests(files))
        fingerprint = sha256_hex(canonical_json_bytes(payload))
        return ReportBundle(
            kind=kind,
            scope=scope,
            identity=MappingProxyType(identity),
            provenance=MappingProxyType(provenance),
            path=_report_path(kind, scope, identity),
            files=MappingProxyType(dict(files)),
            fingerprint=fingerprint,
            manifest_bytes=_manifest_bytes(payload, fingerprint),
        )
    except HubReportError:
        raise
    except (OSError, ValueError) as error:
        raise HubReportError(f"invalid canonical report evidence: {error}") from error


def _stage_report_bundle(
    report_dir: Path,
    *,
    kind: str,
    scope: str,
    provenance: Mapping[str, str] | None = None,
    dataset: DatasetUse | None = None,
) -> ReportBundle:
    """Stage the immutable bytes that the report validator and upload will both use."""
    _check_kind_scope(kind, scope)
    timing = report_dir / PIPELINE_METRICS
    names = _report_names(kind, include_pipeline_metrics=timing.exists() or timing.is_symlink())
    files: dict[str, bytes] = {}
    size = 0
    for name in names:
        try:
            files[name] = _read_report_file(report_dir / name)
        except OSError as error:
            raise HubReportError(f"could not read allowed report file {name}") from error
        size += len(files[name])
        if size > _MAX_BUNDLE_BYTES:
            raise HubReportError("report bundle exceeds the size limit")
    return _build_bundle(kind, scope, provenance, files, dataset)


def build_report_bundle(
    report_dir: Path,
    *,
    kind: str,
    scope: str,
    provenance: Mapping[str, str] | None = None,
    dataset: DatasetUse | None = None,
    scoring_receipt: Path | None = None,
) -> ReportBundle:
    """Bind real dataset-backed publications to the trusted scoring replay."""
    bundle = _stage_report_bundle(
        report_dir, kind=kind, scope=scope, provenance=provenance, dataset=dataset
    )
    if dataset is None or kind != "cohort":
        if scoring_receipt is not None:
            raise HubReportError("scoring receipt requires a dataset-backed cohort")
        return bundle

    # Only the scoring replay can attest to the inputs. Its fingerprint covers
    # the complete selection, report identity, scope, provenance and file hashes.
    if scoring_receipt is None:
        raise HubReportError("dataset-backed cohorts require a scoring receipt (--scoring-receipt)")
    evidence = strict_json_loads(_read_report_file(scoring_receipt))
    selection = evidence.get("development") if isinstance(evidence, dict) else None
    scoring = evidence.get("scoring") if isinstance(evidence, dict) else None
    population = strict_json_loads(bundle.files["summary.json"])["population"]
    if (
        not isinstance(selection, dict)
        or not isinstance(scoring, dict)
        or scoring.get("population") != population
        or selection.get("recordings") != population["total_count"]
        or selection.get("identity") != dataset.model_dump()
        or type(selection.get("recordings")) is not int
        or selection["recordings"] <= 0
        or evidence.get("report_fingerprint") != bundle.fingerprint
    ):
        raise HubReportError("scoring receipt disagrees with the dataset or report")
    return replace(bundle, scored_fingerprint=bundle.fingerprint)


def _hub():
    try:
        from huggingface_hub import CommitOperationAdd, HfApi, get_token
    except ImportError as error:
        raise HubReportError("install the hub extra to use Hugging Face publication") from error
    token = get_token()
    if not token:
        raise HubReportError("configure a Hugging Face credential with HF_TOKEN or hf auth login")
    return HfApi(endpoint="https://huggingface.co", token=token), CommitOperationAdd


def _private_revision(api, repo_id: str, revision: str) -> str:
    info = api.repo_info(repo_id, repo_type=_REPO_TYPE, revision=revision)
    if info.private is not True:
        raise HubReportError("report repository must be private")
    sha = _check_commit_sha(info.sha)
    if revision != _REVISION and revision != sha:
        raise HubReportError("Hub returned the wrong pinned revision")
    return sha


def _receipt(repo_id: str, commit_sha: str, bundle: ReportBundle) -> HubReportReceipt:
    return HubReportReceipt(
        repo_id=repo_id,
        repo_type=_REPO_TYPE,
        commit_sha=commit_sha,
        path=bundle.path,
        manifest_sha256=sha256_hex(bundle.manifest_bytes),
        fingerprint=bundle.fingerprint,
        identity=dict(bundle.identity),
        scope=bundle.scope,
        kind=bundle.kind,
        files=_file_digests(bundle.files),
        provenance=dict(bundle.provenance),
        publication_version=PUBLICATION_VERSION,
    )


def _receipt_manifest(receipt: HubReportReceipt) -> bytes:
    _check_repo_id(receipt.repo_id)
    _check_commit_sha(receipt.commit_sha)
    _check_kind_scope(receipt.kind, receipt.scope)
    if (
        receipt.repo_type != _REPO_TYPE
        or receipt.publication_version != PUBLICATION_VERSION
        or not isinstance(receipt.identity, dict)
        or receipt.path != _report_path(receipt.kind, receipt.scope, receipt.identity)
        or not isinstance(receipt.files, dict)
        or set(receipt.files)
        != set(
            _report_names(receipt.kind, include_pipeline_metrics=PIPELINE_METRICS in receipt.files)
        )
    ):
        raise HubReportError("invalid receipt repository, path or file allowlist")
    size = 0
    for row in receipt.files.values():
        if (
            not isinstance(row, dict)
            or set(row) != {"size_bytes", "sha256"}
            or type(row["size_bytes"]) is not int
            or not 0 < row["size_bytes"] <= _MAX_FILE_BYTES
            or not isinstance(row["sha256"], str)
        ):
            raise HubReportError("invalid receipt file hash or size")
        require_sha256(row["sha256"], "file sha256")
        size += row["size_bytes"]
    if size > _MAX_BUNDLE_BYTES:
        raise HubReportError("receipt bundle exceeds the size limit")
    provenance = _read_provenance(receipt.provenance)
    payload = _manifest_payload(
        receipt.kind, receipt.scope, receipt.identity, provenance, receipt.files
    )
    fingerprint = sha256_hex(canonical_json_bytes(payload))
    manifest = _manifest_bytes(payload, fingerprint)
    if receipt.fingerprint != fingerprint or receipt.manifest_sha256 != sha256_hex(manifest):
        raise HubReportError("receipt fingerprint or manifest hash disagrees with its contents")
    return manifest


def _repo_tree(api, repo_id: str, path: str, revision: str, *, expand: bool = False) -> list:
    return list(
        api.list_repo_tree(
            repo_id, path, revision=revision, repo_type=_REPO_TYPE, recursive=True, expand=expand
        )
    )


def _verify_report(api, receipt: HubReportReceipt, manifest: bytes) -> ReportBundle:
    _private_revision(api, receipt.repo_id, receipt.commit_sha)
    expected_sizes = {
        **{name: row["size_bytes"] for name, row in receipt.files.items()},
        MANIFEST_NAME: len(manifest),
    }
    actual = {
        entry.path: getattr(entry, "size", None)
        for entry in _repo_tree(api, receipt.repo_id, receipt.path, receipt.commit_sha)
    }
    if actual != {f"{receipt.path}/{name}": size for name, size in expected_sizes.items()}:
        raise HubReportError("pinned report repository file set or sizes disagree with the receipt")
    files: dict[str, bytes] = {}
    with TemporaryDirectory(prefix="crux-hub-download-") as cache:
        for name in expected_sizes:
            local_path = api.hf_hub_download(
                receipt.repo_id,
                f"{receipt.path}/{name}",
                repo_type=_REPO_TYPE,
                revision=receipt.commit_sha,
                force_download=True,
                local_dir=cache,
            )
            content = _read_report_file(Path(local_path))
            if name == MANIFEST_NAME:
                if content != manifest:
                    raise HubReportError("pinned report manifest disagrees with the receipt")
            elif sha256_hex(content) != receipt.files[name]["sha256"]:
                raise HubReportError(f"pinned report hash disagrees with the receipt for {name}")
            else:
                files[name] = content
    bundle = _build_bundle(
        receipt.kind,
        receipt.scope,
        receipt.provenance,
        files,
        DatasetUse.from_identity(receipt.identity),
    )
    if bundle.manifest_bytes != manifest:
        raise HubReportError("pinned report identity disagrees with the receipt")
    return bundle


def _remote_error(error: HTTPError) -> HubReportError:
    status = getattr(getattr(error, "response", None), "status_code", None)
    reason = f" (HTTP {status})" if isinstance(status, int) else ""
    return HubReportError(f"Hugging Face report request failed{reason}")


def verify_report(receipt: HubReportReceipt, *, output_dir: Path | None = None) -> ReportBundle:
    """Download a fresh revision-pinned copy and validate all hashes and report evidence."""
    try:
        manifest = _receipt_manifest(receipt)
        api, _ = _hub()
        bundle = _verify_report(api, receipt, manifest)
        if output_dir is not None:
            files = {**bundle.files, MANIFEST_NAME: manifest}
            for name, content in files.items():
                try:
                    with open_regular_file_no_follow(output_dir / name) as existing:
                        if existing.read(len(content) + 1) != content:
                            raise HubReportError(f"{name} already exists with different bytes")
                except FileNotFoundError:
                    continue
            for name, content in files.items():
                publish_immutable_file(output_dir / name, content)
        return bundle
    except HTTPError as error:
        raise _remote_error(error) from None
    except (OSError, ValueError) as error:
        if isinstance(error, HubReportError):
            raise
        raise HubReportError(f"report verification failed: {error}") from error


def _existing_receipt(
    api, repo_id: str, head: str, bundle: ReportBundle
) -> HubReportReceipt | None:
    if not api.get_paths_info(repo_id, bundle.path, revision=head, repo_type=_REPO_TYPE):
        return None
    entries = _repo_tree(api, repo_id, bundle.path, head, expand=True)
    expected = {f"{bundle.path}/{name}" for name in (*bundle.files, MANIFEST_NAME)}
    if {entry.path for entry in entries} != expected:
        raise HubReportConflict("report path already exists with a different file set")
    commits = {getattr(getattr(entry, "last_commit", None), "oid", None) for entry in entries}
    if len(commits) != 1 or None in commits:
        raise HubReportConflict("report path does not contain one atomic publication")
    original = _check_commit_sha(commits.pop())
    receipt = _receipt(repo_id, original, bundle)
    try:
        _verify_report(api, receipt, bundle.manifest_bytes)
    except HubReportError as error:
        raise HubReportConflict("report identity already exists with different evidence") from error
    except OSError as error:
        raise HubReportError("could not download the existing report for verification") from error
    return receipt


def publish_report(bundle: ReportBundle, *, repo_id: str) -> HubReportReceipt:
    """Commit a validated bundle once and verify its immutable revision before returning."""
    _check_repo_id(repo_id)
    scored_fingerprint = bundle.scored_fingerprint
    dataset = DatasetUse.from_identity(bundle.identity)
    bundle = _build_bundle(
        bundle.kind,
        bundle.scope,
        bundle.provenance,
        bundle.files,
        dataset,
    )
    if bundle.kind == "cohort" and dataset is not None and scored_fingerprint != bundle.fingerprint:
        raise HubReportError("missing or mismatched scoring receipt for cohort publication")
    try:
        api, add_file = _hub()
        for _ in range(_MAX_ATTEMPTS):
            head = _private_revision(api, repo_id, _REVISION)
            existing = _existing_receipt(api, repo_id, head, bundle)
            if existing is not None:
                return existing
            files = {**bundle.files, MANIFEST_NAME: bundle.manifest_bytes}
            try:
                commit = api.create_commit(
                    repo_id,
                    [
                        add_file(path_in_repo=f"{bundle.path}/{name}", path_or_fileobj=content)
                        for name, content in files.items()
                    ],
                    repo_type=_REPO_TYPE,
                    revision=_REVISION,
                    parent_commit=head,
                    commit_message=f"Publish Crux {bundle.kind} report {bundle.fingerprint}",
                )
            except HTTPError as error:
                if getattr(getattr(error, "response", None), "status_code", None) in {409, 412}:
                    continue
                raise
            receipt = _receipt(repo_id, _check_commit_sha(commit.oid), bundle)
            try:
                _verify_report(api, receipt, bundle.manifest_bytes)
            except OSError as error:
                raise HubReportError(
                    "could not download the published report for verification"
                ) from error
            return receipt
    except HTTPError as error:
        raise _remote_error(error) from None
    except OSError as error:
        raise HubReportError("could not complete Hugging Face report publication") from error
    raise HubReportError("Hub main kept changing during publication. Retry the same report.")
