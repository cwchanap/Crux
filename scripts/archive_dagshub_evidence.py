"""Capture the Crux DagsHub experiment into a hash-verified private archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from threading import local
from urllib.parse import quote, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

TRACKING_URI = "https://dagshub.com/cwchanap/Crux.mlflow"
REPO_API = "https://dagshub.com/api/v1/repos/cwchanap/Crux"
EXPERIMENT = "crux-benchmark"
REPORT_LIMIT = 4 * 1024 * 1024
ARCHIVE_SCHEMA = "crux.dagshub-evidence/v1"
RUN_ID_PATTERN = re.compile(r"[0-9a-f]{32}")
_HTTP = local()


class DagsHubResponseError(RuntimeError):
    def __init__(self, status_code: int):
        super().__init__(f"DagsHub API returned HTTP {status_code}")
        self.status_code = status_code


def write_json(path: Path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def has_latest_point(points, latest) -> bool:
    return any(
        all(
            point.get(field) == latest.get(field) for field in ("key", "value", "timestamp", "step")
        )
        for point in points
    )


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_id(value: str) -> str:
    if not RUN_ID_PATTERN.fullmatch(value):
        raise ValueError("Unexpected DagsHub run ID")
    return value


def source_client():
    from mlflow.tracking import MlflowClient

    uri = os.environ.get("MLFLOW_TRACKING_URI", "").rstrip("/")
    if uri != TRACKING_URI or os.environ.get("MLFLOW_TRACKING_INSECURE_TLS", "").lower() in {
        "true",
        "1",
    }:
        raise ValueError("Configure the verified Crux DagsHub HTTPS tracking endpoint")
    return MlflowClient(tracking_uri=uri)


def source_request(url: str, **kwargs):
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util import Retry

    if not hasattr(_HTTP, "session"):
        session = requests.Session()
        session.auth = (
            os.environ["MLFLOW_TRACKING_USERNAME"],
            os.environ["MLFLOW_TRACKING_PASSWORD"],
        )
        retries = Retry(
            total=2,
            backoff_factor=1,
            status_forcelist=(429, 500, 502, 503, 504),
            raise_on_status=False,
        )
        session.mount("https://dagshub.com/", HTTPAdapter(max_retries=retries))
        _HTTP.session = session
    response = _HTTP.session.get(url, allow_redirects=False, timeout=30, **kwargs)
    if response.status_code != 200:
        response.close()
        raise DagsHubResponseError(response.status_code)
    return response


def download_artifact(source_root: str, path: str) -> bytes:
    url = f"{TRACKING_URI}/api/2.0/mlflow-artifacts/artifacts{source_root}/{quote(path)}"
    with source_request(url, stream=True) as response:
        return response.raw.read(REPORT_LIMIT + 1, decode_content=True)


def inventory_artifacts(client, run, root) -> list[dict]:
    from src.benchmark.mlflow_export import REPORT_ARTIFACT_NAMES, REPORT_ARTIFACT_PATH
    from src.benchmark.stem_pilot_mlflow import stem_pilot_report_names

    source_id = run_id(run.info.run_id)
    source_uri = urlsplit(run.info.artifact_uri)
    if (
        source_uri.scheme != "mlflow-artifacts"
        or source_uri.netloc
        or not re.fullmatch(rf"/[0-9a-f]+/{source_id}/artifacts", source_uri.path)
    ):
        return [{"status": "failed", "reason": "unexpected artifact URI"}]
    report_dir = None
    try:
        root_entries = client.list_artifacts(source_id)
        report_dir = next(
            (item for item in root_entries if item.is_dir and item.path == REPORT_ARTIFACT_PATH),
            None,
        )
        report_entries = (
            client.list_artifacts(source_id, REPORT_ARTIFACT_PATH) if report_dir else []
        )
    except Exception as error:
        root_entries = []
        report_entries = []
        records = [{"status": "listing_failed", "error": type(error).__name__}]
    else:
        records = []

    listed = {item.path: item for item in [*root_entries, *report_entries] if item != report_dir}
    record_type = run.data.tags.get("crux.record_type")
    # Some older runs list the report directory but return no children. The
    # published report contract gives their exact paths for direct retrieval.
    if record_type == "paired_summary":
        expected = {
            f"{REPORT_ARTIFACT_PATH}/{name}"
            for name in stem_pilot_report_names(include_pipeline_metrics=True)
        }
    elif run.data.tags.get("crux.cohort_id"):
        expected = {f"{REPORT_ARTIFACT_PATH}/{name}" for name in REPORT_ARTIFACT_NAMES}
    elif record_type == "colab_feasibility_setup":
        expected = {"probe.json"}
    else:
        expected = set()

    for source_path in sorted(set(listed) | expected):
        entry = listed.get(source_path)
        byte_count = entry.file_size if entry else None
        record = {
            "path": source_path,
            "listed": entry is not None,
            "bytes_at_source": byte_count,
        }
        records.append(record)
        if byte_count is not None and byte_count > REPORT_LIMIT:
            record["status"] = "too_large"
            continue
        if source_path not in expected or (entry and entry.is_dir):
            record["status"] = "outside_report_allowlist"
            continue
        try:
            data = download_artifact(source_uri.path, source_path)
            if len(data) > REPORT_LIMIT:
                record["status"] = "too_large"
                continue
            if byte_count is not None and len(data) != byte_count:
                record["status"] = "size_mismatch"
                continue
            target = root / "artifacts" / source_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            record.update(status="archived", sha256=digest(data), bytes=len(data))
        except Exception as error:
            record.update(
                status="download_failed",
                error=type(error).__name__,
                http_status=getattr(error, "status_code", None),
            )
    return records


def collect_snapshot(root: Path, workers: int):
    from google.protobuf.json_format import MessageToDict
    from mlflow.entities import ViewType

    client = source_client()
    root.mkdir(mode=0o700)
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        raise ValueError(f"DagsHub did not return experiment {EXPERIMENT}")
    write_json(
        root / "experiment.json",
        MessageToDict(experiment.to_proto(), preserving_proto_field_name=True),
    )

    page = client.search_experiments(view_type=ViewType.ALL)
    experiments = []
    while True:
        experiments.extend(
            MessageToDict(item.to_proto(), preserving_proto_field_name=True) for item in page
        )
        if not page.token:
            break
        page = client.search_experiments(view_type=ViewType.ALL, page_token=page.token)
    write_json(root / "experiments.json", experiments)

    storages = source_request(f"{REPO_API}/storage").json()
    # This is the repository's default bucket. The benchmark corpus is held
    # separately in R2 and retained reports in Drive and Git.
    storage_entries = source_request(
        f"{REPO_API}/storage/content/s3/Crux", params={"paging": "true"}
    ).json()
    write_json(root / "storage.json", {"storages": storages, "default_bucket": storage_entries})

    page = client.search_runs([experiment.experiment_id], run_view_type=ViewType.ALL)
    runs = []
    while True:
        runs.extend(page)
        if not page.token:
            break
        page = client.search_runs(
            [experiment.experiment_id], run_view_type=ViewType.ALL, page_token=page.token
        )

    def collect_run(run):
        source_id = run_id(run.info.run_id)
        target = root / "runs" / source_id
        target.mkdir(parents=True)
        raw = source_request(
            f"{TRACKING_URI}/api/2.0/mlflow/runs/get", params={"run_id": source_id}
        ).json()
        if raw["run"]["info"]["run_id"] != source_id:
            raise ValueError(f"DagsHub returned different metadata for run {source_id}")
        write_json(target / "run.json", raw)
        records = inventory_artifacts(client, run, target)
        write_json(target / "artifact-inventory.json", records)
        print(
            f"{source_id} {sum(item['status'] == 'archived' for item in records)} files", flush=True
        )
        return source_id

    with ThreadPoolExecutor(max_workers=workers) as pool:
        captured = sorted(pool.map(collect_run, runs))
    write_json(
        root / "inventory.json",
        {
            "captured_at": datetime.now(UTC).isoformat(),
            "experiment": EXPERIMENT,
            "experiment_id": experiment.experiment_id,
            "tracking_uri": TRACKING_URI,
            "run_ids": captured,
            "report_byte_limit": REPORT_LIMIT,
        },
    )


def capture_history(root: Path, checkpoint: Path, workers: int):
    client = source_client()
    runs = read_json(root / "inventory.json")["run_ids"]
    latest = {}
    for source_id in runs:
        run = read_json(root / "runs" / run_id(source_id) / "run.json")["run"]
        latest.update(
            ((source_id, metric["key"]), metric) for metric in run["data"].get("metrics", [])
        )

    finished = set()
    if checkpoint.exists():
        with checkpoint.open(encoding="utf-8") as source:
            for line in source:
                record = json.loads(line)
                identity = (record["run_id"], record["key"])
                if identity in latest and has_latest_point(
                    record.get("points", []), latest[identity]
                ):
                    finished.add(identity)
    keys = {}
    for source_id, key in latest.keys() - finished:
        keys.setdefault(key, []).append(source_id)

    def fetch_history(entry):
        key, source_ids = entry
        results = [{"run_id": source_id, "key": key} for source_id in source_ids]
        by_id = {row["run_id"]: [] for row in results}
        # The server can return the full history of one metric across several
        # runs. If its per-run limit is reached, read that series unbounded.
        limit = 1000
        params = [("metric_key", key), ("max_results", limit)]
        params.extend(("run_ids", source_id) for source_id in source_ids)
        try:
            response = source_request(
                f"{TRACKING_URI}/api/2.0/mlflow/metrics/get-history-bulk-interval", params=params
            ).json()
            for point in response.get("metrics", []):
                by_id[point["run_id"]].append(point)
        except Exception as error:
            for result in results:
                result.update(
                    error=type(error).__name__, http_status=getattr(error, "status_code", None)
                )
            return results
        for result in results:
            source_id = result["run_id"]
            points = by_id[source_id]
            if len(points) >= limit:
                try:
                    points = [
                        metric.to_dictionary()
                        for metric in client.get_metric_history(source_id, key)
                    ]
                except Exception as error:
                    result.update(
                        error=type(error).__name__, error_code=getattr(error, "error_code", None)
                    )
                    continue
            result["points"] = points
        return results

    pending = [(key, sorted(source_ids)) for key, source_ids in sorted(keys.items())]
    with checkpoint.open("a", encoding="utf-8") as target:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for index, results in enumerate(pool.map(fetch_history, pending), 1):
                for result in results:
                    target.write(json.dumps(result, sort_keys=True) + "\n")
                target.flush()
                if index % 100 == 0 or index == len(pending):
                    print(f"Distinct metric keys queried {index}/{len(pending)}", flush=True)


def pack_snapshot(root: Path, archive: Path, checkpoint: Path):
    if archive.resolve().is_relative_to(root.resolve()):
        raise ValueError("Write the archive outside the evidence directory")
    inventory = read_json(root / "inventory.json")
    histories = {source_id: {} for source_id in inventory["run_ids"]}
    with checkpoint.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            previous = histories[record["run_id"]].get(record["key"], {})
            if record.get("points") or not previous.get("points"):
                histories[record["run_id"]][record["key"]] = record

    for source_id, history in histories.items():
        target = root / "runs" / run_id(source_id)
        metrics = read_json(target / "run.json")["run"]["data"].get("metrics", [])
        complete, missing = {}, {}
        for metric in metrics:
            key = metric["key"]
            result = history.get(key, {})
            points = result.get("points", [])
            if has_latest_point(points, metric):
                complete[key] = points
            else:
                missing[key] = {
                    "reason": result.get(
                        "error", "latest_point_not_verified" if points else "unavailable"
                    ),
                    "http_status": result.get("http_status"),
                }
        write_json(target / "metric-history.json", {"series": complete, "missing": missing})
        print(f"{source_id} {len(complete)}/{len(metrics)} metric series", flush=True)

    manifest = {"schema": ARCHIVE_SCHEMA, "files": {}}
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as bundle:
        for path in sorted(root.rglob("*")):
            if path.is_symlink():
                raise ValueError("Unexpected symbolic link in staged evidence")
            if path.is_file():
                name = path.relative_to(root).as_posix()
                data = path.read_bytes()
                bundle.writestr(name, data)
                manifest["files"][name] = {"bytes": len(data), "sha256": digest(data)}
        bundle.writestr("manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Archive SHA-256 {digest(archive.read_bytes())}", flush=True)


def restore_snapshot(archive: Path, target: Path, source_id: str | None):
    if source_id is not None:
        run_id(source_id)
    with ZipFile(archive) as bundle:
        manifest = json.loads(bundle.read("manifest.json"))
        names = set(bundle.namelist())
        files = manifest["files"]
        if (
            manifest["schema"] != ARCHIVE_SCHEMA
            or len(bundle.namelist()) != len(names)
            or names != {*files, "manifest.json"}
        ):
            raise ValueError("Unexpected archive manifest or file inventory")
        if source_id is not None and f"runs/{source_id}/run.json" not in files:
            raise ValueError(f"Run {source_id} is absent")
        for name, record in files.items():
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or "\\" in name or path.as_posix() != name:
                raise ValueError("Unsafe evidence archive path")
            data = bundle.read(name)
            if len(data) != record["bytes"] or digest(data) != record["sha256"]:
                raise ValueError(f"Evidence hash mismatch for {name}")
        target.mkdir(mode=0o700)
        for name in files:
            if source_id is None or name.startswith(f"runs/{source_id}/") or "/" not in name:
                path = target / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(bundle.read(name))
        (target / "manifest.json").write_bytes(bundle.read("manifest.json"))
    print(f"Verified {len(files)} file hashes at {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    collect = commands.add_parser(
        "collect", help="capture DagsHub metadata and allowlisted artifacts"
    )
    collect.add_argument("root", type=Path)
    collect.add_argument("--workers", type=int, default=4)
    history = commands.add_parser("history", help="collect or resume actual metric-history queries")
    history.add_argument("root", type=Path)
    history.add_argument("checkpoint", type=Path)
    history.add_argument("--workers", type=int, default=4)
    pack = commands.add_parser(
        "pack", help="record history coverage and hash the collected evidence"
    )
    pack.add_argument("root", type=Path)
    pack.add_argument("checkpoint", type=Path)
    pack.add_argument("archive", type=Path)
    restore = commands.add_parser("restore", help="verify an archive and restore all or one run")
    restore.add_argument("archive", type=Path)
    restore.add_argument("target", type=Path)
    restore.add_argument("--run-id")
    args = parser.parse_args()

    if args.action == "collect":
        collect_snapshot(args.root, args.workers)
    elif args.action == "history":
        capture_history(args.root, args.checkpoint, args.workers)
    elif args.action == "pack":
        pack_snapshot(args.root, args.archive, args.checkpoint)
    else:
        restore_snapshot(args.archive, args.target, args.run_id)


if __name__ == "__main__":
    main()
