"""Verify execution and private stdin on one kernel in an owned Colab runtime."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import secrets
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from socket import SHUT_RDWR
from threading import Event, Timer
from typing import Any
from urllib.parse import SplitResult, urlencode, urlsplit, urlunsplit
from uuid import uuid4

import httpx
from websockets.exceptions import InvalidStatus, WebSocketException
from websockets.sync.client import ClientConnection, connect

from crux_client.colab_api import ColabError, RuntimeConnection

_PROXY_TOKEN_HEADER = "X-Colab-Runtime-Proxy-Token"
_HTTP_TIMEOUT = 10.0
_PASSWORD_PROMPT = "Crux checkpoint password: "

# The WebSocket library can log handshake headers and complete frames at DEBUG.
_WIRE_LOGGER = logging.Logger("crux.colab.websocket")
_WIRE_LOGGER.disabled = True


class JupyterProbeError(RuntimeError):
    """A credential-free failure from the owned Jupyter kernel checkpoint."""


class _ProxyNotFound(JupyterProbeError):
    """An HTTP 404, which Colab also uses for proxy credential rejection."""


def probe_jupyter(
    connection: RuntimeConnection,
    *,
    refresh_connection: Callable[[], RuntimeConnection] | None = None,
    timeout: float = 60.0,
) -> None:
    """Check ordinary execution, private password stdin, and kernel history."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Jupyter probe timeout must be finite and positive")
    proxy = _RuntimeProxy(connection, refresh_connection)
    with httpx.Client(follow_redirects=False, timeout=_HTTP_TIMEOUT) as http:
        kernel_id = proxy.call(
            lambda url, headers: _create_kernel(http, url, headers), _HTTP_TIMEOUT
        )
        deadline = time.monotonic() + timeout
        original_error = None
        try:
            proxy.call(
                lambda url, headers: _run_checkpoint(f"{url}/{kernel_id}", headers, deadline),
                timeout,
            )
        except BaseException as error:
            original_error = error
            raise
        finally:
            try:
                proxy.call(
                    lambda url, headers: _delete_kernel(http, f"{url}/{kernel_id}", headers),
                    _HTTP_TIMEOUT,
                )
            except JupyterProbeError as cleanup_error:
                if original_error is None:
                    raise
                original_error.add_note(str(cleanup_error))


@dataclass
class _RuntimeProxy:
    connection: RuntimeConnection
    refresh: Callable[[], RuntimeConnection] | None

    def call[T](self, action: Callable[[str, dict[str, str]], T], valid_for: float) -> T:
        if self.refresh is None:
            return action(*self._endpoint())
        if (self.connection.expires_at - datetime.now(UTC)).total_seconds() <= valid_for:
            self._refresh()
        try:
            return action(*self._endpoint())
        except _ProxyNotFound:
            old_endpoint = self.connection.url, self.connection.token
            self._refresh()
            if (self.connection.url, self.connection.token) == old_endpoint:
                raise
        return action(*self._endpoint())

    def _refresh(self) -> None:
        assert self.refresh is not None
        try:
            self.connection = self.refresh()
        except ColabError as error:
            raise JupyterProbeError(
                f"Could not refresh Jupyter proxy credentials: {error}"
            ) from None

    def _endpoint(self) -> tuple[str, dict[str, str]]:
        base = _proxy_url(self.connection.url)
        url = urlunsplit(base._replace(path=f"{base.path.rstrip('/')}/api/kernels"))
        return url, {_PROXY_TOKEN_HEADER: self.connection.token}


def _proxy_url(url: str) -> SplitResult:
    try:
        base = urlsplit(url)
        base.port  # Validate the port, if present.
    except ValueError:
        raise JupyterProbeError("Colab returned an invalid Jupyter proxy URL") from None
    if (
        base.scheme != "https"
        or not base.hostname
        or base.username is not None
        or base.query
        or base.fragment
    ):
        raise JupyterProbeError("Colab returned an invalid HTTPS Jupyter proxy URL")
    return base


def _create_kernel(http: httpx.Client, url: str, headers: dict[str, str]) -> str:
    try:
        response = http.post(url, headers=headers, json={"name": "python3"})
    except (httpx.RequestError, httpx.InvalidURL, ValueError):
        raise JupyterProbeError("Jupyter kernel creation request failed") from None
    if response.status_code == 404:
        # A received rejection differs from losing the response to a POST.
        raise _ProxyNotFound("Jupyter kernel creation failed (HTTP 404)")
    if response.status_code != 201:
        raise JupyterProbeError(f"Jupyter kernel creation failed (HTTP {response.status_code})")
    try:
        payload = response.json()
    except ValueError:
        raise JupyterProbeError("Jupyter kernel creation returned invalid JSON") from None
    kernel_id = payload.get("id") if isinstance(payload, dict) else None
    if not isinstance(kernel_id, str) or re.fullmatch(r"[a-zA-Z0-9_-]+", kernel_id) is None:
        raise JupyterProbeError("Jupyter kernel creation returned an invalid kernel ID")
    return kernel_id


def _delete_kernel(http: httpx.Client, url: str, headers: dict[str, str]) -> None:
    try:
        response = http.delete(url, headers=headers)
    except (httpx.RequestError, httpx.InvalidURL, ValueError):
        raise JupyterProbeError("Jupyter kernel cleanup could not be confirmed") from None
    if response.status_code == 404:
        raise _ProxyNotFound("Jupyter kernel cleanup could not be confirmed (HTTP 404)")
    if response.status_code != 204:
        raise JupyterProbeError(
            f"Jupyter kernel cleanup could not be confirmed (HTTP {response.status_code})"
        )


def _run_checkpoint(kernel_url: str, headers: dict[str, str], deadline: float) -> None:
    endpoint = urlsplit(kernel_url)
    session_id = uuid4().hex
    channels_url = urlunsplit(
        endpoint._replace(
            scheme="wss",
            path=f"{endpoint.path}/channels",
            query=urlencode({"session_id": session_id}),
        )
    )
    watchdog = None
    expired = Event()
    try:
        with _connect_channels(channels_url, endpoint.netloc, headers, deadline) as socket:
            # A synchronous WebSocket send (including a close frame) can block
            # while holding the protocol lock. Interrupt the underlying I/O.
            watchdog = Timer(
                deadline - time.monotonic(), _shutdown_channels, args=(socket, expired)
            )
            watchdog.daemon = True
            watchdog.start()
            _KernelProbe(socket, session_id, deadline).run()
            if expired.is_set() or time.monotonic() >= deadline:
                raise TimeoutError
    except TimeoutError:
        raise JupyterProbeError("Jupyter kernel checkpoint timed out") from None
    except (OSError, ValueError, WebSocketException):
        if expired.is_set():
            raise JupyterProbeError("Jupyter kernel checkpoint timed out") from None
        raise JupyterProbeError("Jupyter kernel channels connection failed") from None
    finally:
        if watchdog is not None:
            watchdog.cancel()


def _shutdown_channels(connection: ClientConnection, expired: Event) -> None:
    expired.set()
    with suppress(OSError):
        connection.socket.shutdown(SHUT_RDWR)


def _connect_channels(
    url: str, host: str, headers: dict[str, str], deadline: float
) -> ClientConnection:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    try:
        return connect(
            url,
            additional_headers=headers,
            origin=f"https://{host}",
            logger=_WIRE_LOGGER,
            open_timeout=min(remaining, _HTTP_TIMEOUT),
            close_timeout=3,
        )
    except InvalidStatus as error:
        if error.response.status_code == 404:
            # connect() completes the handshake before the probe can send a request.
            raise _ProxyNotFound("Jupyter kernel channels connection failed (HTTP 404)") from None
        raise


@dataclass
class _KernelProbe:
    socket: ClientConnection
    session_id: str
    deadline: float

    def run(self) -> None:
        request = self.send("kernel_info_request", {})
        self.await_shell(request, "kernel_info_reply")
        self.execute("pass", "6 * 7", "42")

        password = secrets.token_urlsafe(32)
        digest = hashlib.sha256(password.encode("utf-8")).hexdigest()
        # IPykernel restores the terminal getpass before evaluating user_expressions.
        # Prompt during the cell and expose only the resulting digest to the reply.
        self.execute(
            "from getpass import getpass as _crux_getpass\n"
            "from hashlib import sha256 as _crux_sha256\n"
            f"_crux_digest = _crux_sha256(_crux_getpass({_PASSWORD_PROMPT!r}).encode()).hexdigest()\n"
            "del _crux_getpass, _crux_sha256",
            "_crux_digest",
            repr(digest),
            password=password,
        )
        request = self.send(
            "history_request", {"hist_access_type": "tail", "n": 10, "raw": True, "output": True}
        )
        history = self.await_shell(request, "history_reply", password=password)
        if history.get("status", "ok") != "ok" or not isinstance(history.get("history"), list):
            raise JupyterProbeError("Jupyter kernel did not return its execution history")

    def send(
        self,
        msg_type: str,
        content: dict[str, Any],
        *,
        channel: str = "shell",
        parent: dict[str, Any] | None = None,
    ) -> str:
        if time.monotonic() >= self.deadline:
            raise TimeoutError
        msg_id = uuid4().hex
        self.socket.send(
            json.dumps(
                {
                    "channel": channel,
                    "header": {
                        "msg_id": msg_id,
                        "msg_type": msg_type,
                        "session": self.session_id,
                        "username": "crux",
                        "date": datetime.now(UTC).isoformat(),
                        "version": "5.3",
                    },
                    "parent_header": {} if parent is None else parent,
                    "metadata": {},
                    "content": content,
                }
            )
        )
        return msg_id

    def receive(
        self, request: str, password: str | None = None
    ) -> tuple[str, dict[str, Any], dict[str, Any]]:
        while (remaining := self.deadline - time.monotonic()) > 0:
            raw = self.socket.recv(timeout=remaining)
            if password and (password in raw if isinstance(raw, str) else password.encode() in raw):
                raise JupyterProbeError("Jupyter kernel exposed the private stdin probe value")
            message = _decode_frame(raw)
            parent = message.get("parent_header")
            if not isinstance(parent, dict) or parent.get("msg_id") != request:
                continue
            channel = message.get("channel")
            header = message.get("header")
            content = message.get("content")
            if isinstance(channel, str) and isinstance(header, dict) and isinstance(content, dict):
                return channel, header, content
            raise JupyterProbeError("Jupyter kernel sent an invalid correlated message")
        raise TimeoutError

    def await_shell(
        self, request: str, reply_type: str, *, password: str | None = None
    ) -> dict[str, Any]:
        while True:
            channel, header, content = self.receive(request, password)
            if channel == "shell" and header.get("msg_type") == reply_type:
                return content

    def execute(
        self, code: str, expression: str, expected: str, *, password: str | None = None
    ) -> None:
        request = self.send(
            "execute_request",
            {
                "code": code,
                "silent": True,
                "store_history": False,
                "user_expressions": {"probe": expression},
                "allow_stdin": password is not None,
                "stop_on_error": True,
            },
        )
        answered, idle = False, False
        reply = None
        while not idle or reply is None:
            channel, header, content = self.receive(request, password)
            msg_type = header.get("msg_type")
            if msg_type == "input_request":
                if (
                    channel != "stdin"
                    or password is None
                    or answered
                    or content.get("password") is not True
                    or content.get("prompt") != _PASSWORD_PROMPT
                    or not isinstance(header.get("msg_id"), str)
                    or not header["msg_id"]
                ):
                    raise JupyterProbeError("Jupyter kernel sent an unexpected stdin request")
                self.send("input_reply", {"value": password}, channel="stdin", parent=header)
                answered = True
            elif channel == "iopub" and msg_type == "status":
                idle = content.get("execution_state") == "idle"
            elif channel == "iopub" and msg_type == "error":
                raise JupyterProbeError("Jupyter kernel reported an execution error")
            elif channel == "shell" and msg_type == "execute_reply":
                reply = content

        if password is not None and not answered:
            raise JupyterProbeError("Jupyter kernel did not request the private stdin check")
        _check_execution(reply, expected)


def _decode_frame(frame: str | bytes) -> dict[str, Any]:
    if isinstance(frame, bytes):
        # Default Jupyter WebSocket framing uses JSON text unless buffers are attached.
        count = int.from_bytes(frame[:4], "big")
        start = int.from_bytes(frame[4:8], "big")
        stop = int.from_bytes(frame[8:12], "big") if count > 1 else len(frame)
        if count < 1 or start != 4 * (count + 1) or not start < stop <= len(frame):
            raise JupyterProbeError("Jupyter kernel sent an invalid binary frame")
        frame = frame[start:stop]
    try:
        message = json.loads(frame)
    except ValueError:
        raise JupyterProbeError("Jupyter kernel sent invalid message JSON") from None
    if not isinstance(message, dict):
        raise JupyterProbeError("Jupyter kernel sent an invalid message")
    return message


def _check_execution(reply: dict[str, Any], expected: str) -> None:
    if reply.get("status") != "ok":
        raise JupyterProbeError("Jupyter kernel did not complete the execution successfully")
    try:
        result = reply["user_expressions"]["probe"]
        correct = result["status"] == "ok" and result["data"]["text/plain"] == expected
    except (KeyError, TypeError):
        correct = False
    if not correct:
        raise JupyterProbeError("Jupyter kernel returned an unexpected probe result")
