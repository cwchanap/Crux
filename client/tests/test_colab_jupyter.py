"""Exercise the checkpoint's server-aware channels and secret handling."""

from __future__ import annotations

import hashlib
import json
import logging
import socket
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest

httpx = pytest.importorskip("httpx")
pytest.importorskip("websockets.sync.client")
websocket_http = pytest.importorskip("websockets.http11")
jupyter = pytest.importorskip("crux_client.colab_jupyter")

_SENTINEL = "crux-synthetic-password-sentinel"
_PROXY_TOKEN = "crux-synthetic-proxy-token"
_RENEWED_TOKEN = "crux-renewed-synthetic-proxy-token"
_CONNECTION = jupyter.RuntimeConnection(
    url="https://runtime.example/user/crux/",
    token=_PROXY_TOKEN,
    expires_at=datetime.now(UTC) + timedelta(hours=1),
)
_RENEWED = replace(_CONNECTION, token=_RENEWED_TOKEN)


def _unchanged_connection():
    return _CONNECTION


class FakeChannels:
    def __init__(self, *, prompt=None, leak_history=False, omit_execute_reply=False):
        self.frames = deque()
        self.sent = []
        self.handshake_tokens = []
        self.open_timeouts = []
        self.prompt = prompt or {"prompt": "Crux checkpoint password: ", "password": True}
        self.leak_history = leak_history
        self.omit_execute_reply = omit_execute_reply
        self.secret_request = None

    def send(self, frame):
        message = json.loads(frame)
        self.sent.append(message)
        request = message["header"]
        content = message["content"]
        match request["msg_type"]:
            case "kernel_info_request":
                self.reply(request, "shell", "kernel_info_reply", {"status": "ok"}, binary=True)
            case "execute_request":
                if content["allow_stdin"]:
                    self.secret_request = request
                    self.reply({"msg_id": "unrelated"}, "stdin", "input_request", self.prompt)
                    self.reply(request, "stdin", "input_request", self.prompt)
                else:
                    self.complete(request, "42", idle_first=True)
            case "input_reply":
                assert self.secret_request is not None
                digest = hashlib.sha256(content["value"].encode()).hexdigest()
                self.complete(self.secret_request, repr(digest), idle_first=False)
            case "history_request":
                history = [[1, 1, ["input", _SENTINEL]]] if self.leak_history else []
                self.reply(request, "shell", "history_reply", {"status": "ok", "history": history})
            case other:
                pytest.fail(f"unexpected request type {other}")

    def complete(self, request, result, *, idle_first):
        reply = {
            "status": "ok",
            "user_expressions": {"probe": {"status": "ok", "data": {"text/plain": result}}},
        }
        if idle_first:
            self.reply(request, "iopub", "status", {"execution_state": "idle"})
        if not self.omit_execute_reply:
            self.reply(request, "shell", "execute_reply", reply)
        if not idle_first:
            self.reply(request, "iopub", "status", {"execution_state": "idle"})

    def reply(self, parent, channel, msg_type, content, *, binary=False):
        payload = json.dumps(
            {
                "parent_header": parent,
                "header": {"msg_type": msg_type, "msg_id": f"server-{msg_type}"},
                "content": content,
                "channel": channel,
            }
        )
        if binary:
            data = payload.encode()
            payload = bytes.fromhex("000000020000000c") + (12 + len(data)).to_bytes(4, "big")
            payload += data + b"buffer"
        self.frames.append(payload)

    def recv(self, *, timeout):
        assert timeout > 0
        if not self.frames:
            raise TimeoutError
        return self.frames.popleft()


@pytest.fixture
def setup_transport(monkeypatch):
    http_client = httpx.Client

    def setup(channels, *, delete_status=204, interrupt=False, reject_at=None, lose_create=False):
        seen = []

        def handle(request):
            seen.append(request)
            token = request.headers["X-Colab-Runtime-Proxy-Token"]
            assert token in {_PROXY_TOKEN, _RENEWED_TOKEN}
            assert request.url.query == b""
            if request.method == reject_at and token == _PROXY_TOKEN:
                return httpx.Response(404)
            if request.method == "POST":
                assert json.loads(request.content) == {"name": "python3"}
                if lose_create:
                    raise httpx.ReadTimeout("synthetic kernel creation response lost")
                return httpx.Response(201, json={"id": "owned-kernel"})
            return httpx.Response(delete_status)

        def connect(url, **options):
            parts = urlsplit(url)
            assert (parts.scheme, parts.netloc, parts.path) == (
                "wss",
                "runtime.example",
                "/user/crux/api/kernels/owned-kernel/channels",
            )
            (session_id,) = parse_qs(parts.query)["session_id"]
            assert set(parse_qs(parts.query)) == {"session_id"}
            token = options["additional_headers"]["X-Colab-Runtime-Proxy-Token"]
            assert token in {_PROXY_TOKEN, _RENEWED_TOKEN}
            channels.handshake_tokens.append(token)
            channels.open_timeouts.append(options["open_timeout"])
            assert options["logger"].disabled
            if reject_at == "handshake" and token == _PROXY_TOKEN:
                raise jupyter.InvalidStatus(websocket_http.Response(404, "Not Found", {}))
            if interrupt:
                raise KeyboardInterrupt

            @contextmanager
            def socket():
                yield channels
                assert {message["header"]["session"] for message in channels.sent} == {session_id}

            return socket()

        monkeypatch.setattr(
            jupyter.httpx,
            "Client",
            lambda **kw: http_client(transport=httpx.MockTransport(handle), **kw),
        )
        monkeypatch.setattr(jupyter, "connect", connect)
        monkeypatch.setattr(jupyter.secrets, "token_urlsafe", lambda size: _SENTINEL)
        return seen

    return setup


def assert_owned_kernel_cleanup(requests):
    assert [(request.method, request.url.path) for request in requests] == [
        ("POST", "/user/crux/api/kernels"),
        ("DELETE", "/user/crux/api/kernels/owned-kernel"),
    ]


def test_probe_uses_private_stdin_and_no_protocol_logging(setup_transport, caplog, capsys):
    channels = FakeChannels()
    requests = setup_transport(channels)
    with caplog.at_level(logging.DEBUG):
        assert jupyter.probe_jupyter(_CONNECTION) is None
    assert_owned_kernel_cleanup(requests)

    types = [message["header"]["msg_type"] for message in channels.sent]
    assert types == [
        "kernel_info_request",
        "execute_request",
        "execute_request",
        "input_reply",
        "history_request",
    ]
    assert not channels.sent[1]["content"]["allow_stdin"]
    assert channels.sent[2]["content"]["allow_stdin"]
    for message in channels.sent[1:3]:
        assert message["content"]["store_history"] is False
        assert message["content"]["silent"] is True

    private_reply = channels.sent[3]
    assert private_reply["channel"] == "stdin"
    assert private_reply["parent_header"]["msg_id"] == "server-input_request"
    assert private_reply["content"] == {"value": _SENTINEL}
    assert all(
        _SENTINEL not in json.dumps(message)
        for message in channels.sent
        if message is not private_reply
    )
    assert channels.sent[4]["content"]["output"] is True
    logged = caplog.text + "".join(capsys.readouterr())
    assert _SENTINEL not in logged
    assert _PROXY_TOKEN not in logged


@pytest.mark.parametrize(
    "prompt",
    [
        {"prompt": "Crux checkpoint password: ", "password": False},
        {"prompt": "Different password: ", "password": True},
    ],
)
def test_probe_rejects_unapproved_stdin_and_deletes_kernel(setup_transport, prompt):
    channels = FakeChannels(prompt=prompt)
    requests = setup_transport(channels)
    with pytest.raises(jupyter.JupyterProbeError, match="unexpected stdin"):
        jupyter.probe_jupyter(_CONNECTION, refresh_connection=_unchanged_connection)
    assert_owned_kernel_cleanup(requests)
    assert all(_SENTINEL not in json.dumps(message) for message in channels.sent)


def test_probe_detects_exposed_history_without_repeating_secret(setup_transport, caplog):
    requests = setup_transport(FakeChannels(leak_history=True))
    with pytest.raises(jupyter.JupyterProbeError, match="exposed the private stdin") as error:
        jupyter.probe_jupyter(_CONNECTION, refresh_connection=_unchanged_connection)
    assert _SENTINEL not in str(error.value) + caplog.text
    assert_owned_kernel_cleanup(requests)


def test_probe_deletes_owned_kernel_after_ctrl_c(setup_transport):
    requests = setup_transport(FakeChannels(), interrupt=True)
    with pytest.raises(KeyboardInterrupt):
        jupyter.probe_jupyter(_CONNECTION, refresh_connection=_unchanged_connection)
    assert_owned_kernel_cleanup(requests)


def test_probe_requires_confirmation_of_kernel_cleanup(setup_transport):
    requests = setup_transport(FakeChannels(), delete_status=404)
    with pytest.raises(jupyter.JupyterProbeError, match="cleanup could not be confirmed"):
        jupyter.probe_jupyter(_CONNECTION, refresh_connection=_unchanged_connection)
    assert_owned_kernel_cleanup(requests)


def test_probe_refreshes_near_expiry_before_creating_kernel(setup_transport):
    channels = FakeChannels()
    requests = setup_transport(channels)
    expires_soon = replace(_CONNECTION, expires_at=datetime.now(UTC) + timedelta(seconds=1))
    refresh = Mock(return_value=_RENEWED)

    jupyter.probe_jupyter(expires_soon, refresh_connection=refresh)

    refresh.assert_called_once_with()
    assert_owned_kernel_cleanup(requests)
    assert [req.headers["X-Colab-Runtime-Proxy-Token"] for req in requests] == [_RENEWED_TOKEN] * 2
    assert channels.handshake_tokens == [_RENEWED_TOKEN]


def test_probe_refreshes_credential_that_would_expire_during_execution(setup_transport):
    channels = FakeChannels()
    requests = setup_transport(channels)
    expires_soon = replace(_CONNECTION, expires_at=datetime.now(UTC) + timedelta(seconds=30))
    refresh = Mock(return_value=_RENEWED)

    jupyter.probe_jupyter(expires_soon, refresh_connection=refresh)

    refresh.assert_called_once_with()
    assert_owned_kernel_cleanup(requests)
    assert [req.headers["X-Colab-Runtime-Proxy-Token"] for req in requests] == [
        _PROXY_TOKEN,
        _RENEWED_TOKEN,
    ]
    assert channels.handshake_tokens == [_RENEWED_TOKEN]


@pytest.mark.parametrize(
    ("rejected", "expected_http", "expected_handshakes"),
    [
        (
            "POST",
            [("POST", _PROXY_TOKEN), ("POST", _RENEWED_TOKEN), ("DELETE", _RENEWED_TOKEN)],
            [_RENEWED_TOKEN],
        ),
        (
            "handshake",
            [("POST", _PROXY_TOKEN), ("DELETE", _RENEWED_TOKEN)],
            [_PROXY_TOKEN, _RENEWED_TOKEN],
        ),
        (
            "DELETE",
            [("POST", _PROXY_TOKEN), ("DELETE", _PROXY_TOKEN), ("DELETE", _RENEWED_TOKEN)],
            [_PROXY_TOKEN],
        ),
    ],
)
def test_probe_retries_one_404_with_new_credentials(
    setup_transport, rejected, expected_http, expected_handshakes
):
    channels = FakeChannels()
    requests = setup_transport(channels, reject_at=rejected)
    refresh = Mock(return_value=_RENEWED)

    jupyter.probe_jupyter(_CONNECTION, refresh_connection=refresh)

    refresh.assert_called_once_with()
    assert [(req.method, req.headers["X-Colab-Runtime-Proxy-Token"]) for req in requests] == (
        expected_http
    )
    assert all(
        req.url.path.endswith("/api/kernels/owned-kernel")
        for req in requests
        if req.method == "DELETE"
    )
    assert channels.handshake_tokens == expected_handshakes
    assert [req["header"]["msg_type"] for req in channels.sent].count("execute_request") == 2


def test_probe_does_not_retry_lost_kernel_create_response(setup_transport):
    channels = FakeChannels()
    requests = setup_transport(channels, lose_create=True)
    refresh = Mock(return_value=_RENEWED)

    with pytest.raises(jupyter.JupyterProbeError, match="kernel creation request failed"):
        jupyter.probe_jupyter(_CONNECTION, refresh_connection=refresh)

    assert [request.method for request in requests] == ["POST"]
    assert not channels.handshake_tokens
    refresh.assert_not_called()


def test_probe_keeps_protocol_deadline_after_handshake_retry(setup_transport, monkeypatch):
    channels = FakeChannels()
    requests = setup_transport(channels, reject_at="handshake")
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(jupyter, "time", SimpleNamespace(monotonic=lambda: clock.now))

    def refresh():
        clock.now += 2.0
        return _RENEWED

    jupyter.probe_jupyter(_CONNECTION, refresh_connection=refresh, timeout=5.0)

    assert_owned_kernel_cleanup(requests)
    assert channels.open_timeouts == [5.0, 3.0]


def test_probe_requires_execute_reply_and_does_not_replay_after_timeout(setup_transport):
    channels = FakeChannels(omit_execute_reply=True)
    requests = setup_transport(channels)
    refresh = Mock(return_value=_RENEWED)

    with pytest.raises(jupyter.JupyterProbeError, match="timed out"):
        jupyter.probe_jupyter(_CONNECTION, refresh_connection=refresh)

    assert_owned_kernel_cleanup(requests)
    assert channels.handshake_tokens == [_PROXY_TOKEN]
    assert [req["header"]["msg_type"] for req in channels.sent].count("execute_request") == 1
    refresh.assert_not_called()


def test_probe_interrupts_stalled_write_and_cleans_up_without_replay(setup_transport, monkeypatch):
    channels = FakeChannels()
    requests = setup_transport(channels)
    refresh = Mock(return_value=_RENEWED)
    send = channels.send

    writer, peer = socket.socketpair()
    with writer, peer:
        # Bound the test itself even if the watchdog regresses.
        writer.settimeout(3)
        channels.socket = writer

        def stall_execute(frame):
            send(frame)
            if channels.sent[-1]["header"]["msg_type"] == "execute_request":
                # OS socket buffers can accept the entire first write. The
                # peer never reads, so keep writing until the watchdog stops us.
                block = bytes(64 * 1024)
                try:
                    while True:
                        writer.sendall(block)
                except TimeoutError:
                    pytest.fail("The checkpoint watchdog did not interrupt the stalled write")

        monkeypatch.setattr(channels, "send", stall_execute)
        with pytest.raises(jupyter.JupyterProbeError, match="timed out"):
            jupyter.probe_jupyter(_CONNECTION, refresh_connection=refresh, timeout=0.5)

    assert_owned_kernel_cleanup(requests)
    assert channels.handshake_tokens == [_PROXY_TOKEN]
    assert [request["header"]["msg_type"] for request in channels.sent] == [
        "kernel_info_request",
        "execute_request",
    ]
    refresh.assert_not_called()


def test_probe_reports_watchdog_timeout_before_monotonic_deadline(setup_transport, monkeypatch):
    channels = FakeChannels()
    requests = setup_transport(channels)
    monkeypatch.setattr(jupyter, "time", SimpleNamespace(monotonic=lambda: 0.0))

    def timer(_interval, watchdog, *, args):
        def interrupted_send(_message):
            watchdog(*args)
            raise OSError("controlled socket shutdown")

        channels.socket = Mock()
        channels.send = interrupted_send
        return Mock()

    monkeypatch.setattr(jupyter, "Timer", timer)
    with pytest.raises(jupyter.JupyterProbeError, match="timed out"):
        jupyter.probe_jupyter(_CONNECTION)
    channels.socket.shutdown.assert_called_once_with(socket.SHUT_RDWR)
    assert_owned_kernel_cleanup(requests)


def test_probe_accepts_success_when_clean_close_crosses_deadline(setup_transport, monkeypatch):
    requests = setup_transport(FakeChannels())
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(jupyter, "time", SimpleNamespace(monotonic=lambda: clock.now))
    connect = jupyter.connect

    @contextmanager
    def close_late(*args, **options):
        with connect(*args, **options) as channels:
            yield channels
        clock.now = 6.0

    monkeypatch.setattr(jupyter, "connect", close_late)
    jupyter.probe_jupyter(_CONNECTION, timeout=5)
    assert_owned_kernel_cleanup(requests)


def test_probe_reports_cleanup_unconfirmed_after_second_404(setup_transport):
    requests = setup_transport(FakeChannels(), delete_status=404)
    refresh = Mock(return_value=_RENEWED)

    with pytest.raises(jupyter.JupyterProbeError, match="cleanup could not be confirmed"):
        jupyter.probe_jupyter(_CONNECTION, refresh_connection=refresh)

    refresh.assert_called_once_with()
    assert [request.method for request in requests] == ["POST", "DELETE", "DELETE"]
    assert requests[1].url == requests[2].url


def test_probe_raises_cleanup_failure_inside_caller_exception_handler(setup_transport):
    requests = setup_transport(FakeChannels(), delete_status=404)
    outer = RuntimeError("unrelated caller error")

    with pytest.raises(jupyter.JupyterProbeError, match="cleanup could not be confirmed"):
        try:
            raise outer
        except RuntimeError:
            jupyter.probe_jupyter(_CONNECTION, refresh_connection=_unchanged_connection)

    assert_owned_kernel_cleanup(requests)
    assert not hasattr(outer, "__notes__")


@pytest.mark.parametrize("frame", [b"short", "{", "[]"])
def test_malformed_kernel_frame_runs_cleanup(setup_transport, monkeypatch, frame):
    channels = FakeChannels()
    requests = setup_transport(channels)
    monkeypatch.setattr(channels, "recv", lambda **_options: frame)
    with pytest.raises(jupyter.JupyterProbeError, match="invalid"):
        jupyter.probe_jupyter(_CONNECTION)
    assert_owned_kernel_cleanup(requests)


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        ({"status": "error"}, "did not complete"),
        ({"status": "ok"}, "unexpected probe result"),
    ],
)
def test_probe_rejects_invalid_execution_reply(setup_transport, monkeypatch, reply, message):
    channels = FakeChannels()
    requests = setup_transport(channels)

    def complete(request, _result, *, idle_first):
        channels.reply(request, "iopub", "status", {"execution_state": "idle"})
        channels.reply(request, "shell", "execute_reply", reply)

    monkeypatch.setattr(channels, "complete", complete)
    with pytest.raises(jupyter.JupyterProbeError, match=message):
        jupyter.probe_jupyter(_CONNECTION)
    assert_owned_kernel_cleanup(requests)


def test_expired_probe_does_not_send_another_request():
    channels = FakeChannels()
    with pytest.raises(TimeoutError):
        jupyter._KernelProbe(channels, "test-session", time.monotonic() - 1).run()
    assert not channels.sent
