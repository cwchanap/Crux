from __future__ import annotations

import json
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from crux_client import cli, colab_api
from crux_client.colab_api import COLAB_SCOPE, Allocation, ColabAPI, ColabError, open_colab_api

T4 = {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}
OPERATION = "operations/checkpoint-123"
PROXY_TOKEN = "dummy-proxy-credential"
ACCESS_TOKEN = "dummy-access-credential"


@dataclass
class Response:
    payload: dict[str, Any]
    status_code: int = 200
    content: bytes = b"{...}"

    def json(self) -> dict[str, Any]:
        return self.payload


class HTTP:
    def __init__(self, *responses: Response | BaseException) -> None:
        self.responses = iter(responses)
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def request(self, method: str, url: str, **options: Any) -> Response:
        self.calls.append((method, url, options))
        assert url.startswith("https://colaboratory.googleapis.com/")
        assert options["headers"] == {"Authorization": f"Bearer {ACCESS_TOKEN}"}
        response = next(self.responses)
        if isinstance(response, BaseException):
            raise response
        return response


def _client(*responses: Response | BaseException) -> tuple[ColabAPI, HTTP]:
    http = HTTP(*responses)
    return ColabAPI(http, lambda: ACCESS_TOKEN, transport_error=OSError), http


def _runtime(allocation: Allocation) -> Response:
    return Response(
        {
            "name": allocation.runtime_name,
            "connectionInfo": {
                "url": "https://runtime.example.invalid/runtimes/ephemeral/",
                "token": PROXY_TOKEN,
                "expireTime": (datetime.now(timezone.utc) + timedelta(minutes=50)).isoformat(),
            },
        }
    )


def _finished(allocation: Allocation) -> Response:
    return Response(
        {"name": OPERATION, "done": True, "response": {"name": allocation.runtime_name}}
    )


@pytest.fixture
def fast_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 0.0

    class Clock:
        @staticmethod
        def monotonic() -> float:
            return now

        @staticmethod
        def sleep(seconds: float) -> None:
            nonlocal now
            now += seconds

    monkeypatch.setattr(colab_api, "time", Clock())


@pytest.mark.parametrize(
    "specs",
    [
        [],
        [{"eligible": True, "key": {**T4, "shape": "SHAPE_HIGHMEM"}}],
        [{"eligible": False, "key": T4}],
    ],
)
def test_colab_never_upgrades_an_unavailable_t4_standard_spec(specs: list[dict[str, Any]]) -> None:
    api, http = _client(Response({"runtimeSpecs": specs}))
    with pytest.raises(ColabError, match="T4 standard memory is unavailable"):
        api.eligible_runtime_spec()
    assert [method for method, _, _ in http.calls] == ["GET"]


@pytest.mark.usefixtures("fast_clock")
def test_colab_replays_same_create_identity_and_uses_public_routes() -> None:
    allocation = Allocation.new(T4)
    api, http = _client(
        Response({"runtimeSpecs": [{"key": T4, "eligible": True}]}),
        OSError("dummy lost create response"),
        Response({"name": OPERATION}),
        _finished(allocation),
        _runtime(allocation),
        _runtime(allocation),
        Response({}, 204, b""),
    )
    assert api.eligible_runtime_spec() == T4
    connection = api.allocate(allocation)
    assert connection.token == PROXY_TOKEN
    assert connection.url.startswith("https://runtime.example.invalid")
    assert connection.url not in repr(connection) and PROXY_TOKEN not in repr(connection)
    assert api.connection_info(allocation).token == PROXY_TOKEN
    assert api.release(allocation) is True
    assert api.release(allocation) is True

    requests = http.calls
    assert [method + " " + url.split(".com", 1)[1] for method, url, _ in requests] == [
        "GET /v1beta/runtimespecs",
        "POST /v1beta/runtimes",
        "POST /v1beta/runtimes",
        f"GET /v1/{OPERATION}",
        f"GET /v1beta/{allocation.runtime_name}",
        f"GET /v1beta/{allocation.runtime_name}",
        f"DELETE /v1beta/{allocation.runtime_name}",
    ]
    assert requests[1] == requests[2]
    assert requests[1][2]["params"] == {
        "runtimeId": allocation.runtime_name.split("/")[1],
        "requestId": allocation.request_id,
    }
    assert uuid.UUID(allocation.request_id).version == 4
    assert requests[1][2]["json"] == {"runtimeSpec": T4}
    assert requests[-1][2]["params"] == {"allowMissing": "true"}


@pytest.mark.usefixtures("fast_clock")
def test_colab_ctrl_c_waits_for_create_operation_before_deleting() -> None:
    allocation = Allocation.new(T4)
    api, http = _client(
        Response({"name": OPERATION}),
        KeyboardInterrupt(),
        Response({}, 404),
        _finished(allocation),
        Response({}, 204, b""),
    )
    with pytest.raises(KeyboardInterrupt):
        api.allocate(allocation)
    assert api.release(allocation) is True
    assert [method for method, _, _ in http.calls] == ["POST", "GET", "GET", "GET", "DELETE"]


def test_colab_ctrl_c_before_create_transport_does_not_allocate_during_cleanup() -> None:
    allocation = Allocation.new(T4)
    http = HTTP()
    token_reads = iter((KeyboardInterrupt(), ACCESS_TOKEN))

    def access_token() -> str:
        value = next(token_reads)
        if isinstance(value, KeyboardInterrupt):
            raise value
        return value

    api = ColabAPI(http, access_token, transport_error=OSError)
    with pytest.raises(KeyboardInterrupt):
        api.allocate(allocation)
    assert api.release(allocation) is False
    assert not http.calls


def test_colab_ctrl_c_during_create_transport_recovers_the_same_request() -> None:
    allocation = Allocation.new(T4)
    api, http = _client(KeyboardInterrupt(), _finished(allocation), Response({}, 204, b""))

    with pytest.raises(KeyboardInterrupt):
        api.allocate(allocation)
    assert api.release(allocation) is True
    assert http.calls[0] == http.calls[1]
    assert [method for method, _, _ in http.calls] == ["POST", "POST", "DELETE"]


@pytest.mark.usefixtures("fast_clock")
def test_colab_recovers_lost_create_response_with_the_same_ids() -> None:
    allocation = Allocation.new(T4)
    api, http = _client(
        OSError(),
        OSError(),
        OSError(),
        Response({"name": OPERATION}),
        _finished(allocation),
        Response({}),
    )
    with pytest.raises(ColabError, match="network request failed"):
        api.allocate(allocation)
    assert api.release(allocation) is True
    assert http.calls[:4] == [http.calls[0]] * 4
    assert [method for method, _, _ in http.calls[4:]] == ["GET", "DELETE"]


@pytest.mark.usefixtures("fast_clock")
@pytest.mark.parametrize("lost_response", [False, True])
def test_colab_quota_rejection_only_recovers_if_create_was_uncertain(lost_response):
    allocation = Allocation.new(T4)
    quota = Response({}, 429)
    first = OSError("simulated lost response") if lost_response else quota
    api, http = _client(first, quota, quota, _finished(allocation), Response({}, 204, b""))

    with pytest.raises(ColabError, match="quota or capacity"):
        api.allocate(allocation)
    assert api.release(allocation) is lost_response
    methods = [method for method, _, _ in http.calls]
    assert methods == ["POST"] * 3 + (["POST", "DELETE"] if lost_response else [])
    if lost_response:
        assert http.calls[3] == http.calls[0]


def test_colab_ctrl_c_during_quota_backoff_does_not_allocate_in_cleanup(monkeypatch):
    def interrupt(_delay):
        raise KeyboardInterrupt

    monkeypatch.setattr(colab_api, "time", SimpleNamespace(sleep=interrupt))
    allocation = Allocation.new(T4)
    api, http = _client(Response({}, 429))
    with pytest.raises(KeyboardInterrupt):
        api.allocate(allocation)
    assert api.release(allocation) is False
    assert [method for method, _, _ in http.calls] == ["POST"]


def test_colab_explains_api_access_errors_without_provider_messages() -> None:
    payload = {
        "error": {
            "code": 403,
            "status": "PERMISSION_DENIED",
            "details": [{"reason": "SERVICE_DISABLED"}],
            "message": ACCESS_TOKEN,
        }
    }
    api, _ = _client(Response(payload, 403))
    with pytest.raises(ColabError, match="enable the Colab API") as caught:
        api.eligible_runtime_spec()
    assert "HTTP 403" in str(caught.value)
    assert ACCESS_TOKEN not in str(caught.value)


@pytest.mark.usefixtures("fast_clock")
def test_colab_reports_unconfirmed_cleanup_when_create_never_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(colab_api, "_CLEANUP_SECONDS", 1)
    allocation = Allocation.new(T4)
    api, http = _client(Response({"name": OPERATION}), KeyboardInterrupt(), Response({}, 404))
    with pytest.raises(KeyboardInterrupt):
        api.allocate(allocation)
    with pytest.raises(ColabError, match="release unconfirmed") as caught:
        api.release(allocation)
    message = str(caught.value)
    assert allocation.runtime_name in message and allocation.request_id in message
    assert f"GET /v1/{OPERATION}" in message
    assert f"DELETE /v1beta/{allocation.runtime_name}?allowMissing=true" in message
    assert "Bearer" not in message and ACCESS_TOKEN not in message
    assert [method for method, _, _ in http.calls] == ["POST", "GET", "GET"]


@pytest.mark.parametrize(
    "response",
    [
        Response({"done": True, "error": {"code": 6, "message": PROXY_TOKEN}}),
        Response({"error": {"code": 409, "status": "ALREADY_EXISTS", "message": PROXY_TOKEN}}, 409),
    ],
)
def test_colab_cannot_delete_a_conflicting_or_unowned_runtime(response: Response) -> None:
    allocation = Allocation.new(T4)
    api, http = _client(response)
    with pytest.raises(ColabError, match="already exists") as caught:
        api.allocate(allocation)
    assert PROXY_TOKEN not in str(caught.value)
    other_api, _ = _client()
    with pytest.raises(ColabError, match="does not own"):
        other_api.release(allocation)
    assert api.release(allocation) is False
    assert api.release(Allocation.new(T4)) is False
    assert [method for method, _, _ in http.calls] == ["POST"]


def test_colab_ctrl_c_during_cleanup_reports_manual_release() -> None:
    allocation = Allocation.new(T4)
    api, _ = _client(_finished(allocation), _runtime(allocation), KeyboardInterrupt())
    api.allocate(allocation)
    with pytest.raises(ColabError, match="release was interrupted") as caught:
        api.release(allocation)
    assert allocation.runtime_name in str(caught.value)


def _write_desktop(path: Path) -> dict[str, str]:
    config = {
        "client_id": "test-client.apps.googleusercontent.com",
        "client_secret": "test-desktop-secret",
        "auth_uri": "https://accounts.google.com/o/oauth2/auth",
        "token_uri": "https://oauth2.googleapis.com/token",
    }
    path.write_text(json.dumps({"installed": config}), encoding="utf-8")
    return config


def test_colab_auth_rejects_web_config_and_same_cache_file(tmp_path: Path) -> None:
    path = tmp_path / "oauth.json"
    path.write_text('{"web": {}}', encoding="utf-8")
    with pytest.raises(ColabError, match="Desktop OAuth client JSON"), open_colab_api(path):
        pytest.fail("web app OAuth is outside the desktop setup")
    _write_desktop(path)
    with pytest.raises(ColabError, match="must be different files"), open_colab_api(path, path):
        pytest.fail("OAuth config must never be replaced by a user grant")


def test_colab_auth_saves_grant_for_check_and_sends_secrets_as_form_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    flow_module = pytest.importorskip("google_auth_oauthlib.flow")
    request_module = pytest.importorskip("google.auth.transport.requests")
    requests = pytest.importorskip("requests")
    pytest.importorskip("httpx")
    desktop = tmp_path / "oauth.json"
    config = _write_desktop(desktop)
    monkeypatch.setenv("COLAB_OAUTH_CLIENT_ID", config["client_id"])
    monkeypatch.setenv("COLAB_OAUTH_CLIENT_SECRET", config["client_secret"])
    cache = tmp_path / "auth" / "credentials.json"

    def sign_in(flow: Any, **settings: Any) -> Any:
        assert settings["host"] == "127.0.0.1" and settings["port"] == 53682
        assert settings["prompt"] == "consent"
        assert not settings["open_browser"]
        assert settings["authorization_prompt_message"] is None
        flow.redirect_uri = "http://127.0.0.1:53682/"
        authorization_url, _ = flow.authorization_url(prompt=settings["prompt"])
        authorization = parse_qs(urlsplit(authorization_url).query)
        assert authorization["scope"] == [COLAB_SCOPE]
        assert authorization["code_challenge_method"] == ["S256"]
        assert authorization["code_challenge"]
        flow.fetch_token(code="dummy-authorization-code")
        return flow.credentials

    def exchange(_session: Any, request: Any, **_options: Any) -> Any:
        assert request.method == "POST" and request.url == config["token_uri"]
        assert "Authorization" not in request.headers
        fields = parse_qs(request.body)
        assert fields["client_id"] == [config["client_id"]]
        assert fields["client_secret"] == [config["client_secret"]]
        assert fields["grant_type"] == ["authorization_code"]
        assert fields["code_verifier"]
        response = requests.Response()
        response.request = request
        response.status_code = 200
        response._content = json.dumps(
            {
                "access_token": ACCESS_TOKEN,
                "refresh_token": "mock-refresh-grant",
                "token_type": "Bearer",
                "expires_in": 3600,
            }
        ).encode()
        return response

    monkeypatch.setattr(flow_module.InstalledAppFlow, "run_local_server", sign_in)
    monkeypatch.setattr(requests.Session, "send", exchange)
    assert (
        cli.main(["colab", "auth", "--no-browser", "--port", "53682", "--credentials", str(cache)])
        == 0
    )
    output = capsys.readouterr().out
    assert output.startswith("Open this URL in your browser to authorize Colab: https://")
    assert output.endswith(f"Colab credentials saved to {cache}\n")
    assert config["client_secret"] not in output
    with open_colab_api(desktop, cache) as api:
        assert api._access_token() == ACCESS_TOKEN
    saved = json.loads(cache.read_bytes())
    assert saved["refresh_token"] == "mock-refresh-grant"
    assert "client_secret" not in saved
    if os.name == "posix":
        assert cache.stat().st_mode & 0o077 == 0

    saved["expiry"] = "2000-01-01T00:00:00Z"
    saved["token_uri"] = "https://untrusted.example.invalid/token"
    cache.write_text(json.dumps({**saved, "scopes": COLAB_SCOPE}), encoding="utf-8")
    with pytest.raises(ColabError, match="invalid cached Colab OAuth grant"):
        with open_colab_api(credentials_path=cache):
            pytest.fail("Malformed scopes unexpectedly loaded")
    cache.write_text(json.dumps(saved), encoding="utf-8")

    oauth = pytest.importorskip("google.oauth2.credentials")
    load_grant = oauth.Credentials.from_authorized_user_info

    def load_trusted_grant(_cls, info, *, scopes):
        assert info["token_uri"] == config["token_uri"]
        return load_grant(info, scopes=scopes)

    monkeypatch.setattr(
        oauth.Credentials, "from_authorized_user_info", classmethod(load_trusted_grant)
    )

    def refresh(
        _request: Any, url: str, method: str, body: bytes, headers: dict, **_options: Any
    ) -> Any:
        assert method == "POST" and url == config["token_uri"]
        assert "Authorization" not in headers
        fields = parse_qs(body.decode())
        assert fields["client_id"] == [config["client_id"]]
        assert fields["client_secret"] == [config["client_secret"]]
        assert fields["grant_type"] == ["refresh_token"]
        assert fields["refresh_token"] == ["mock-refresh-grant"]
        return SimpleNamespace(
            status=200, data=b'{"access_token":"refreshed-test-access","expires_in":3600}'
        )

    monkeypatch.setattr(request_module.Request, "__call__", refresh)
    with open_colab_api(credentials_path=cache) as api:
        assert api._access_token() == "refreshed-test-access"
    assert json.loads(cache.read_bytes())["token"] == "refreshed-test-access"
    assert json.loads(cache.read_bytes())["token_uri"] == config["token_uri"]


def test_colab_sign_in_save_waits_for_cache_writer(tmp_path):
    cache = tmp_path / "credentials.json"
    sign_in = SimpleNamespace(to_json=lambda **_options: '{"token":"new-sign-in-token"}')
    started = Event()

    def save_sign_in():
        started.set()
        colab_api._save_credential(cache, sign_in)

    with ThreadPoolExecutor(max_workers=1) as pool:
        with colab_api._lock_credential_cache(cache):
            pending = pool.submit(save_sign_in)
            assert started.wait(timeout=2)
            with pytest.raises(TimeoutError):
                pending.result(timeout=0.1)
        pending.result(timeout=3)
    assert json.loads(cache.read_bytes())["token"] == "new-sign-in-token"


@pytest.mark.parametrize("cache_case", ["replace-fails", "new-grant", "lock-held"])
def test_release_uses_refreshed_token_when_cache_cannot_be_updated(
    tmp_path, monkeypatch, caplog, cache_case
):
    httpx = pytest.importorskip("httpx")
    oauth = pytest.importorskip("google.oauth2.credentials")
    desktop = tmp_path / "oauth.json"
    config = _write_desktop(desktop)
    cache = tmp_path / "credentials.json"
    original = oauth.Credentials(
        ACCESS_TOKEN,
        refresh_token="original-test-grant",
        token_uri=config["token_uri"],
        client_id=config["client_id"],
        scopes=[COLAB_SCOPE],
        expiry=datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=1),
    )
    colab_api._save_credential(cache, original)
    allocation = Allocation.new(T4)
    methods = []
    needs_refresh = False
    valid = oauth.Credentials.valid
    monkeypatch.setattr(
        oauth.Credentials, "valid", property(lambda creds: not needs_refresh and valid.fget(creds))
    )

    def refresh(creds, _request):
        assert creds.refresh_token == "original-test-grant"
        creds.token = "refreshed-test-token"
        if cache_case == "new-grant":
            colab_api._save_credential(cache, oauth.Credentials("new-sign-in-token"))
        elif cache_case == "replace-fails":

            def fail_replace(_path, target):
                assert target == cache
                raise PermissionError("synthetic cache failure")

            monkeypatch.setattr(Path, "replace", fail_replace)

    def handle(request):
        nonlocal needs_refresh
        methods.append(request.method)
        if request.method == "DELETE":
            assert request.headers["Authorization"] == "Bearer refreshed-test-token"
            return httpx.Response(204)
        assert request.headers["Authorization"] == f"Bearer {ACCESS_TOKEN}"
        if request.method == "POST":
            return httpx.Response(200, json=_finished(allocation).payload)
        needs_refresh = True
        return httpx.Response(200, json=_runtime(allocation).payload)

    http_client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: http_client(transport=httpx.MockTransport(handle), **kw)
    )
    monkeypatch.setattr(oauth.Credentials, "refresh", refresh)
    with open_colab_api(desktop, cache) as api:
        api.allocate(allocation)
        if cache_case == "lock-held":
            with colab_api._lock_credential_cache(cache):
                assert api.release(allocation)
        else:
            assert api.release(allocation)

    assert methods == ["POST", "GET", "DELETE"]
    saved = json.loads(cache.read_bytes())
    if cache_case == "new-grant":
        assert saved["token"] == "new-sign-in-token"
    else:
        assert saved["token"] == ACCESS_TOKEN
        assert "Using the refreshed token for this session" in caplog.text


def test_colab_auth_keeps_previous_cache_on_failed_sign_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    flow_module = pytest.importorskip("google_auth_oauthlib.flow")
    desktop = tmp_path / "oauth.json"
    _write_desktop(desktop)
    cache = tmp_path / "credentials.json"
    cache.write_text("previous-grant", encoding="utf-8")

    def fail_sign_in(_flow: Any, **settings: Any) -> Any:
        assert settings["open_browser"] and settings["port"] == 0
        raise RuntimeError("private authorization response")

    monkeypatch.setattr(flow_module.InstalledAppFlow, "run_local_server", fail_sign_in)
    assert (
        cli.main(["colab", "auth", "--oauth-client", str(desktop), "--credentials", str(cache)])
        == 1
    )
    output = capsys.readouterr()
    assert "Colab browser OAuth authorization failed (RuntimeError)" in output.err
    assert "private authorization response" not in output.err
    assert output.out == ""
    assert cache.read_text(encoding="utf-8") == "previous-grant"


@pytest.mark.parametrize("payload", [[], None])
def test_colab_rejects_malformed_api_documents(payload):
    class MalformedResponse(Response):
        def json(self):
            if self.payload is None:
                raise ValueError("untrusted response body")
            return self.payload

    api, _ = _client(MalformedResponse(payload))
    with pytest.raises(ColabError, match="invalid (JSON|response object)"):
        api.eligible_runtime_spec()


@pytest.mark.parametrize("overrides", [{"token": ""}, {"url": "http://runtime.example"}])
def test_colab_rejects_incomplete_or_insecure_runtime_connection(overrides):
    allocation = Allocation.new(T4)
    runtime = _runtime(allocation)
    runtime.payload["connectionInfo"].update(overrides)
    api, _ = _client(_finished(allocation), runtime)
    with pytest.raises(ColabError, match="invalid or expired runtime connection"):
        api.allocate(allocation)
