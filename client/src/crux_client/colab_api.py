"""Native OAuth and the public consumer Colab runtime lifecycle."""

from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from urllib.parse import urlsplit

COLAB_SCOPE = "https://www.googleapis.com/auth/colaboratory"
_CLIENT_ID_ENV = "COLAB_OAUTH_CLIENT_ID"
_CLIENT_SECRET_ENV = "COLAB_OAUTH_CLIENT_SECRET"
_DESKTOP_AUTH_URL = "https://accounts.google.com/o/oauth2/auth"
_GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
_API_ROOT = "https://colaboratory.googleapis.com"
_SPEC = {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}
_POLL_SECONDS = 3.0
_CREATE_SECONDS = 900.0
_CLEANUP_SECONDS = 45.0
_HTTP_SECONDS = 15.0
_CREATE_ATTEMPTS = 3
_RETRYABLE = {408, 429, 500, 502, 503, 504}


class ColabError(RuntimeError):
    """A diagnostic that omits Colab credentials."""


class _RequestError(ColabError):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status

    @property
    def retryable(self) -> bool:
        return self.status is None or self.status in _RETRYABLE


@dataclass(frozen=True)
class RuntimeConnection:
    url: str = field(repr=False)
    token: str = field(repr=False)
    expires_at: datetime


@dataclass
class Allocation:
    runtime_name: str
    request_id: str
    runtime_spec: dict[str, str]
    operation_name: str | None = field(init=False, default=None)
    _submitted: bool = field(init=False, default=False, repr=False)
    _settled: bool = field(init=False, default=False, repr=False)
    _absent: bool = field(init=False, default=False, repr=False)
    _released: bool = field(init=False, default=False, repr=False)

    @classmethod
    def new(cls, runtime_spec: dict[str, str]) -> Allocation:
        if runtime_spec != _SPEC:
            raise ColabError("Colab allocation requires the eligible T4 standard-memory spec")
        return cls(f"runtimes/crux-{uuid.uuid4().hex}", str(uuid.uuid4()), runtime_spec.copy())


class ColabAPI:
    def __init__(
        self, http: Any, access_token: Callable[[], str], *, transport_error: type[Exception]
    ) -> None:
        self._http = http
        self._access_token = access_token
        self._transport_error = transport_error
        self._owned: dict[str, Allocation] = {}

    def eligible_runtime_spec(self) -> dict[str, str]:
        response = self._request("GET", "/v1beta/runtimespecs")
        specs = response.get("runtimeSpecs", [])
        if not isinstance(specs, list):
            raise ColabError("Colab returned an invalid runtime-spec list")
        for spec in specs:
            if isinstance(spec, dict) and spec.get("key") == _SPEC and spec.get("eligible") is True:
                return _SPEC.copy()
        raise ColabError("T4 standard memory is unavailable or the Colab account is ineligible")

    def allocate(self, allocation: Allocation) -> RuntimeConnection:
        if allocation._submitted or allocation.runtime_name in self._owned:
            raise ColabError("Colab allocation has already been submitted")
        if not re.fullmatch(r"runtimes/crux-[0-9a-f]{32}", allocation.runtime_name):
            raise ColabError("invalid Crux runtime name")
        self._owned[allocation.runtime_name] = allocation
        self._submit(allocation, attempts=_CREATE_ATTEMPTS)
        self._wait_for_creation(allocation, time.monotonic() + _CREATE_SECONDS)
        return self.connection_info(allocation)

    def connection_info(self, allocation: Allocation) -> RuntimeConnection:
        self._require_owned(allocation)
        runtime = self._request("GET", f"/v1beta/{allocation.runtime_name}")
        if runtime.get("name") != allocation.runtime_name:
            raise ColabError("Colab returned connection information for an unexpected runtime")
        return _parse_connection(runtime.get("connectionInfo"))

    def release(self, allocation: Allocation) -> bool:
        """Return whether release of an owned runtime was confirmed."""
        if not allocation._submitted:
            return False
        self._require_owned(allocation)
        if allocation._absent:
            return False
        if allocation._released:
            return True
        try:
            return self._release(allocation)
        except KeyboardInterrupt:
            raise self._unconfirmed(allocation, ColabError("release was interrupted")) from None

    def _release(self, allocation: Allocation) -> bool:
        deadline = time.monotonic() + _CLEANUP_SECONDS
        try:
            if not allocation._settled and allocation.operation_name is None:
                # Recover a lost create response using the original idempotency key.
                self._submit(allocation, attempts=1)
            if not allocation._settled:
                self._wait_for_creation(allocation, deadline)
        except ColabError as error:
            if not allocation._settled:
                raise self._unconfirmed(allocation, error) from None
        if allocation._absent:
            return False
        try:
            self._delete(allocation, deadline)
        except ColabError as error:
            raise self._unconfirmed(allocation, error) from None
        allocation._released = True
        return True

    def _require_owned(self, allocation: Allocation) -> None:
        if self._owned.get(allocation.runtime_name) is not allocation:
            raise ColabError("this Colab API session does not own the runtime allocation")

    def _submit(self, allocation: Allocation, *, attempts: int) -> None:
        possibly_received = allocation._submitted
        for attempt in range(attempts):
            try:
                operation = self._request(
                    "POST",
                    "/v1beta/runtimes",
                    params={
                        "runtimeId": allocation.runtime_name.rsplit("/", 1)[1],
                        "requestId": allocation.request_id,
                    },
                    body={"runtimeSpec": allocation.runtime_spec},
                    creating=allocation,
                )
            except _RequestError as error:
                # A quota rejection can be retried, but it never created a runtime.
                possibly_received = possibly_received or (error.retryable and error.status != 429)
                allocation._absent = not possibly_received
                if not error.retryable or attempt == attempts - 1:
                    allocation._settled = allocation._absent
                    raise
                time.sleep(2**attempt)
            else:
                name = operation.get("name")
                if _operation_name_valid(name):
                    allocation.operation_name = name
                if self._creation_finished(allocation, operation):
                    return
                if allocation.operation_name is None:
                    raise ColabError("Colab create response did not identify an operation")
                return

    def _wait_for_creation(self, allocation: Allocation, deadline: float) -> None:
        while not allocation._settled and time.monotonic() < deadline:
            try:
                operation = self._request("GET", f"/v1/{allocation.operation_name}")
            except _RequestError as error:
                if error.status != 404 and not error.retryable:
                    raise
            else:
                if self._creation_finished(allocation, operation):
                    return
            time.sleep(min(_POLL_SECONDS, max(0.0, deadline - time.monotonic())))
        if not allocation._settled:
            raise ColabError(
                "Colab creation did not reach a terminal state before the wait expired"
            )

    @staticmethod
    def _creation_finished(allocation: Allocation, operation: dict[str, Any]) -> bool:
        if operation.get("done") is not True:
            return False
        error = operation.get("error")
        if isinstance(error, dict):
            # An already-existing assignment may belong to a prior invocation.
            allocation._settled = allocation._absent = True
            raise ColabError(_error_description(error))
        runtime = operation.get("response")
        if not isinstance(runtime, dict) or runtime.get("name") != allocation.runtime_name:
            raise ColabError("Colab create operation returned an unexpected runtime identity")
        allocation._settled = True
        return True

    def _delete(self, allocation: Allocation, deadline: float) -> None:
        for attempt in range(3):
            try:
                self._request(
                    "DELETE", f"/v1beta/{allocation.runtime_name}", params={"allowMissing": "true"}
                )
            except _RequestError as error:
                if error.status == 404:
                    return
                if not error.retryable or attempt == 2 or time.monotonic() >= deadline:
                    raise
                time.sleep(min(2**attempt, max(0.0, deadline - time.monotonic())))
            else:
                return

    @staticmethod
    def _unconfirmed(allocation: Allocation, error: ColabError) -> ColabError:
        operation = allocation.operation_name or "unknown"
        poll = f" via `GET /v1/{operation}`" if allocation.operation_name else ""
        return ColabError(
            f"Colab release unconfirmed for {allocation.runtime_name} "
            f"(request {allocation.request_id}, operation {operation}): {error}. "
            f"With the same authorized Google account, wait for creation to finish{poll} and use the "
            f"public Colab API `DELETE /v1beta/{allocation.runtime_name}?allowMissing=true`."
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        body: dict[str, Any] | None = None,
        creating: Allocation | None = None,
    ) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self._access_token()}"}
        try:
            if creating is not None:
                # Only a create handed to the transport needs idempotent recovery.
                creating._absent = False
                creating._submitted = True
            response = self._http.request(
                method, _API_ROOT + path, headers=headers, params=params, json=body
            )
        except self._transport_error:
            raise _RequestError("Colab API network request failed") from None
        if response.status_code >= 300:
            try:
                payload = response.json()
            except ValueError:
                payload = {}
            error = payload.get("error") if isinstance(payload, dict) else None
            raise _RequestError(
                _error_description(error, response.status_code), response.status_code
            )
        if not response.content:
            return {}
        try:
            payload = response.json()
        except ValueError:
            raise ColabError("Colab API returned invalid JSON") from None
        if not isinstance(payload, dict):
            raise ColabError("Colab API returned an invalid response object")
        return payload


def _operation_name_valid(name: object) -> bool:
    return (
        isinstance(name, str)
        and re.fullmatch(r"operations/[a-zA-Z0-9._~+=:-]+(?:/[a-zA-Z0-9._~+=:-]+)*", name)
        is not None
        and all(segment not in (".", "..") for segment in name.split("/"))
    )


def _parse_connection(value: Any) -> RuntimeConnection:
    try:
        url, token, expiry = value["url"], value["token"], value["expireTime"]
        if not all(isinstance(field, str) and field for field in (url, token, expiry)):
            raise ValueError
        endpoint = urlsplit(url)
        expires_at = datetime.fromisoformat(expiry)
        if (
            endpoint.scheme != "https"
            or not endpoint.hostname
            or endpoint.username is not None
            or endpoint.query
            or endpoint.fragment
            or expires_at.tzinfo is None
            or expires_at <= datetime.now(timezone.utc)
            or "\r" in token
            or "\n" in token
        ):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ColabError(
            "Colab returned invalid or expired runtime connection credentials"
        ) from None
    return RuntimeConnection(url, token, expires_at)


def _error_description(error: Any, http_status: int | None = None) -> str:
    error = error if isinstance(error, dict) else {}
    details = error.get("details")
    reasons = (
        [
            item["reason"]
            for item in details
            if isinstance(item, dict) and _safe_reason(item.get("reason"))
        ]
        if isinstance(details, list)
        else []
    )
    status = error.get("status")
    code = error.get("code")
    if any(reason in {"SERVICE_DISABLED", "API_DISABLED"} for reason in reasons):
        message = "enable the Colab API in the OAuth client project"
    elif http_status == 401 or code == 16:
        message = "Colab OAuth authorization was rejected"
    elif http_status == 429 or code == 8:
        message = "Colab quota or capacity was exceeded"
    elif http_status == 403 or code == 7:
        message = "the Google account or OAuth project lacks Colab API access"
    elif code == 9 or status == "FAILED_PRECONDITION":
        message = "Colab could not allocate T4 standard memory for this account"
    elif http_status == 409 or code == 6 or status == "ALREADY_EXISTS":
        message = "Colab reported that the runtime ID already exists"
    else:
        message = "Colab API request failed"
    labels = (
        ([f"HTTP {http_status}"] if http_status else [])
        + ([status] if _safe_reason(status) else [])
        + reasons
    )
    return f"{message} ({', '.join(labels)})" if labels else message


def _safe_reason(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[A-Z][A-Z0-9_]{0,62}", value) is not None


def _resolve_oauth_config(
    oauth_client: Path | None, credentials_path: Path | None
) -> tuple[dict[str, Any], Path]:
    cache = credentials_path.expanduser() if credentials_path else _default_credentials_path()
    if oauth_client is not None and oauth_client.expanduser().resolve() == cache.resolve():
        raise ColabError("the OAuth client JSON and user credentials cache must be different files")
    return resolve_desktop_config(oauth_client), cache


def authorize_colab(
    oauth_client: Path | None = None,
    credentials_path: Path | None = None,
    *,
    open_browser: bool = True,
    port: int = 0,
) -> Path:
    """Authorize a Google account for Colab and return the saved credential path."""
    if not 0 <= port <= 65535:
        raise ColabError("the OAuth callback port must be between 0 and 65535")
    config, cache = _resolve_oauth_config(oauth_client, credentials_path)
    _authorize_desktop(config, cache, open_browser=open_browser, port=port)
    return cache


def _authorize_desktop(
    config: dict[str, Any], cache: Path, *, open_browser: bool = True, port: int = 0
) -> tuple[Any, bytes]:
    try:
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError:
        raise ColabError(
            "Install Colab support with uv tool install './client[colab]' "
            "or run from the full project with uv run --extra colab."
        ) from None

    try:
        flow = InstalledAppFlow.from_client_config(
            config, [COLAB_SCOPE], autogenerate_code_verifier=True
        )
        # Use form fields for both OAuth grants so HTTP secret proxies can substitute the secret.
        flow.fetch_token = partial(flow.fetch_token, include_client_id=True, timeout=_HTTP_SECONDS)
        prompt = "Opening Google OAuth authorization in your browser."
        if not open_browser:
            authorization_url = flow.authorization_url

            def print_authorization_url(**kwargs: Any) -> tuple[str, str]:
                url, state = authorization_url(**kwargs)
                print(f"Open this URL in your browser to authorize Colab: {url}", flush=True)
                return url, state

            flow.authorization_url = print_authorization_url
            prompt = None
        with _quiet_oauth_logs():
            credentials = flow.run_local_server(
                host="127.0.0.1",
                port=port,
                open_browser=open_browser,
                timeout_seconds=600,
                authorization_prompt_message=prompt,
                success_message="Google returned to Crux. Check your terminal for the result.",
                prompt="consent",
            )
    except Exception as error:
        raise ColabError(
            f"Colab browser OAuth authorization failed ({type(error).__name__})"
        ) from None
    granted = credentials.granted_scopes or credentials.scopes or ()
    if not credentials.refresh_token or COLAB_SCOPE not in granted:
        raise ColabError("Google did not grant refreshable Colab authorization")
    return credentials, _save_credential(cache, credentials)


@contextmanager
def open_colab_api(
    oauth_client: Path | None = None, credentials_path: Path | None = None
) -> Iterator[ColabAPI]:
    config, cache = _resolve_oauth_config(oauth_client, credentials_path)
    try:
        import httpx
        from google.auth.exceptions import GoogleAuthError
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
    except ImportError:
        raise ColabError(
            "install the Crux client with the colab extra to use the Colab API"
        ) from None

    installed = config["installed"]
    if cache.exists():
        try:
            if os.name == "posix" and cache.stat().st_mode & 0o077:
                raise ColabError(
                    "the cached Colab OAuth credentials must be readable only by their owner"
                )
            snapshot = cache.read_bytes()
            saved = json.loads(snapshot.decode("utf-8"))
            scopes = saved.get("scopes")
            if (
                saved.get("client_id") != installed["client_id"]
                or not isinstance(scopes, list)
                or COLAB_SCOPE not in scopes
            ):
                raise ValueError
            saved.update(client_secret=installed["client_secret"], token_uri=installed["token_uri"])
            credentials = Credentials.from_authorized_user_info(saved, scopes=[COLAB_SCOPE])
        except (AttributeError, TypeError, OSError, ValueError):
            raise ColabError(
                "invalid cached Colab OAuth grant. Run crux colab auth with the same options"
            ) from None
    else:
        credentials, snapshot = _authorize_desktop(config, cache)

    def access_token() -> str:
        nonlocal snapshot
        if not credentials.valid:
            try:
                request = Request()

                def refresh_request(*args: Any, **kwargs: Any) -> Any:
                    kwargs.setdefault("timeout", _HTTP_SECONDS)
                    return request(*args, **kwargs)

                with _quiet_oauth_logs():
                    credentials.refresh(refresh_request)
            except (GoogleAuthError, OSError):
                raise ColabError(
                    "could not refresh Colab OAuth authorization. Run crux colab auth"
                ) from None
            try:
                snapshot = _save_credential(cache, credentials, expected=snapshot)
            except ColabError:
                logging.getLogger(__name__).warning(
                    "Could not save refreshed Colab OAuth credentials. "
                    "Using the refreshed token for this session."
                )
        if not credentials.token:
            raise ColabError("Google did not return a Colab access token")
        return credentials.token

    with httpx.Client(follow_redirects=False, timeout=_HTTP_SECONDS) as http:
        yield ColabAPI(http, access_token, transport_error=httpx.TransportError)


@contextmanager
def _quiet_oauth_logs() -> Iterator[None]:
    # The installed-app callback request line includes the authorization code.
    names = ("google_auth_oauthlib.flow", "requests_oauthlib.oauth2_session", "oauthlib")
    levels = [(logging.getLogger(name), logging.getLogger(name).level) for name in names]
    try:
        for logger, level in levels:
            logger.setLevel(max(level, logging.WARNING))
        yield
    finally:
        for logger, level in levels:
            logger.setLevel(level)


def resolve_desktop_config(oauth_client: Path | None = None) -> dict[str, Any]:
    """Load explicit Desktop OAuth JSON or build an in-memory config from the environment."""
    if oauth_client is not None:
        path = oauth_client.expanduser()
        if not path.is_file():
            raise ColabError(f"Google Desktop OAuth client JSON does not exist at {path}")
        return _read_desktop_config(path)
    client_id = os.environ.get(_CLIENT_ID_ENV, "")
    client_secret = os.environ.get(_CLIENT_SECRET_ENV, "")
    if not client_id.strip() or not client_secret.strip():
        raise ColabError(
            f"configure Google Desktop OAuth with --oauth-client or set both {_CLIENT_ID_ENV} "
            f"and {_CLIENT_SECRET_ENV}"
        )
    return {
        "installed": {
            "client_id": client_id,
            "client_secret": client_secret,
            "auth_uri": _DESKTOP_AUTH_URL,
            "token_uri": _GOOGLE_TOKEN_URL,
        }
    }


def _read_desktop_config(path: Path) -> dict[str, Any]:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or "web" in config:
            raise ValueError
        installed = config["installed"]
        if not all(
            isinstance(installed[key], str) and installed[key]
            for key in ("client_id", "client_secret")
        ):
            raise ValueError
        if installed["auth_uri"] not in {
            _DESKTOP_AUTH_URL,
            "https://accounts.google.com/o/oauth2/v2/auth",
        } or installed["token_uri"] not in {
            _GOOGLE_TOKEN_URL,
            "https://accounts.google.com/o/oauth2/token",
        }:
            raise ValueError
    except (KeyError, TypeError, ValueError, OSError):
        raise ColabError(
            "configure a Google Desktop OAuth client JSON for a project with the Colab API enabled"
        ) from None
    return config


def _default_credentials_path() -> Path:
    if os.name == "nt":
        root = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
    else:
        root = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(root) / "crux" / "colab-credentials.json"


@contextmanager
def _lock_credential_cache(path: Path, *, wait: bool = False) -> Iterator[None]:
    # Lock a separate file so atomic replacement doesn't invalidate the lock.
    with path.with_name(f"{path.name}.lock").open("ab") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            mode = msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK
            msvcrt.locking(lock.fileno(), mode, 1)
        else:
            import fcntl

            mode = fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB
            fcntl.flock(lock.fileno(), mode)
        yield


def _save_credential(path: Path, credentials: Any, *, expected: bytes | None = None) -> bytes:
    payload = credentials.to_json(strip=["client_secret"]).encode("utf-8")
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with _lock_credential_cache(path, wait=expected is None):
            if expected is not None and (not path.exists() or path.read_bytes() != expected):
                return expected
            stream = NamedTemporaryFile(dir=path.parent, delete=False)
            temporary = Path(stream.name)
            try:
                with stream:
                    stream.write(payload)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    except OSError:
        raise ColabError("could not save the local Colab OAuth credentials") from None
    return payload
