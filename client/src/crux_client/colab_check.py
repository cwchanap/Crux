"""Exercise public Colab allocation, Jupyter execution, and release."""

from __future__ import annotations

import sys
from importlib.util import find_spec
from pathlib import Path

from crux_client.colab_api import Allocation, ColabError, open_colab_api


def run_checkpoint(oauth_client: Path, credentials_path: Path | None = None) -> None:
    oauth_client = oauth_client.expanduser()
    if not oauth_client.is_file():
        raise ValueError(f"Google Desktop OAuth client JSON does not exist at {oauth_client}")
    if any(find_spec(name) is None for name in ("google_auth_oauthlib", "httpx", "websockets")):
        raise ColabError(
            "Install Colab support with uv tool install './client[colab]' "
            "or run from the full project with uv run --extra colab."
        )
    if credentials_path is not None:
        credentials_path = credentials_path.expanduser()

    from crux_client.colab_jupyter import probe_jupyter

    with open_colab_api(oauth_client, credentials_path) as api:
        spec = api.eligible_runtime_spec()
        print("Colab reports eligibility for a T4 with standard memory.", flush=True)
        allocation = Allocation.new(spec)
        print(f"Requesting {allocation.runtime_name} (request {allocation.request_id})", flush=True)
        completed = False
        try:
            connection = api.allocate(allocation)
            if allocation.operation_name is not None:
                print(f"Colab completed operation {allocation.operation_name}", flush=True)
            probe_jupyter(connection)
            print("Verified Jupyter execution and password input.", flush=True)
            completed = True
        finally:
            try:
                released = api.release(allocation)
            except ColabError as error:
                if completed:
                    raise
                print(f"crux: {error}", file=sys.stderr, flush=True)
            else:
                if released:
                    print(f"Confirmed cleanup for {allocation.runtime_name}", flush=True)
