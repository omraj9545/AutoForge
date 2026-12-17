"""Google Colab v1beta assignments, standard Jupyter execution and local OAuth."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import threading
import time
import uuid
from contextlib import closing, suppress
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import requests
import websocket
from google.auth.transport.requests import AuthorizedSession
from google_auth_oauthlib.flow import InstalledAppFlow

from . import colab_bridge as bridge
from .bundles import validation_source
from .colab_runtime import AUTOMATIC
from .common import digest, write_json

ROOT = "https://colaboratory.googleapis.com/v1beta/"
SCOPE = "https://www.googleapis.com/auth/colaboratory"
CPU = {"variant": "VARIANT_CPU", "shape": "SHAPE_STANDARD", "accelerator": "NONE"}
CLIENT_ERROR = "Set AUTOFORGE_COLAB_CLIENT_JSON to your Google desktop OAuth client file and restart AutoForge."
ACCESS_ERROR = "Google denied Colab API access. Enable the Colab API in your OAuth project and check the consent screen and test users."
CAPACITY = "No standard Colab CPU is available. Check your account limits and active runtimes, then retry."


class ApiError(bridge.TransferError):
    """Only safe, user-facing messages. Never propagate Google response bodies."""


def client_config():
    override = os.environ.get("AUTOFORGE_COLAB_CLIENT_JSON")
    parent = Path(__file__).resolve().parents[3]
    candidates = [Path(override)] if override else list(parent.glob("*client*.json"))
    if len(candidates) != 1:
        raise ApiError(CLIENT_ERROR)
    try:
        cfg = json.loads(candidates[0].read_text(encoding="utf-8-sig"))["installed"]
        if (
            not cfg["client_id"].endswith(".apps.googleusercontent.com")
            or not cfg["client_secret"]
            or cfg["auth_uri"] != "https://accounts.google.com/o/oauth2/auth"
            or cfg["token_uri"] != "https://oauth2.googleapis.com/token"
        ):
            raise ApiError(CLIENT_ERROR)
        return {"installed": cfg}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise ApiError(CLIENT_ERROR) from None


def google(session, method, path, **kwargs):
    try:
        res = session.request(
            method, ROOT + path, timeout=(10, 75), allow_redirects=False, **kwargs
        )
        if res.status_code in (401, 403):
            raise ApiError(ACCESS_ERROR)
        if res.status_code in (412, 429):
            raise ApiError(CAPACITY)
        if (
            res.status_code == 404
            and method in {"GET", "DELETE"}
            and path.startswith("runtimes/")
        ):
            return {}
        if not 200 <= res.status_code < 300:
            raise ApiError(
                f"Colab API request failed (HTTP {res.status_code}). Check your access and retry."
            )
        return res.json() if res.content else {}
    except ApiError:
        raise
    except Exception:  # noqa: BLE001 - OAuth and kernel exception strings can contain credentials
        raise ApiError(
            "Could not reach the Colab API. Check your connection and Google sign-in."
        ) from None


def check_cpu(session):
    specs = google(session, "GET", "runtimespecs").get("runtimeSpecs", [])
    if not any(spec.get("eligible") and spec.get("key") == CPU for spec in specs):
        raise ApiError(CAPACITY)


class Account:
    """Keep credentials in this process only, separate from all training data."""

    def __init__(self):
        self.credentials = None
        self.lock = threading.Lock()

    def status(self):
        try:
            client_config()
            configured = True
        except ApiError:
            configured = False
        return {"configured": configured, "connected": self.credentials is not None}

    def disconnect(self):
        if not self.lock.acquire(blocking=False):
            raise ApiError("Finish Google sign-in before disconnecting.")
        try:
            self.credentials = None
        finally:
            self.lock.release()

    def connect(self):
        if not self.lock.acquire(blocking=False):
            raise ApiError("A Google sign-in is already in progress.")
        try:
            credentials = self.credentials
            if credentials is None:
                flow = InstalledAppFlow.from_client_config(
                    client_config(), scopes=[SCOPE], autogenerate_code_verifier=True
                )
                credentials = flow.run_local_server(
                    host="127.0.0.1",
                    port=0,
                    timeout_seconds=150,
                    authorization_prompt_message=None,
                    success_message="Return to AutoForge to check Colab API access. You may close this tab.",
                )
            with AuthorizedSession(credentials) as session:
                check_cpu(session)
            self.credentials = credentials
            return credentials
        except ApiError:
            self.credentials = None
            raise
        except Exception:  # noqa: BLE001 - OAuth and kernel exception strings can contain credentials
            self.credentials = None
            raise ApiError(
                "Google authorization did not finish. Approve Colab access in the browser and try again."
            ) from None
        finally:
            self.lock.release()


def execute(ws, session_id, code, job):
    """Send one Jupyter 5.x execution and read only its correlated output."""
    msg_id = uuid.uuid4().hex
    header = {
        "msg_id": msg_id,
        "session": session_id,
        "msg_type": "execute_request",
        "username": "autoforge",
        "date": datetime.now(UTC).isoformat(),
        "version": "5.3",
    }
    ws.send(
        json.dumps(
            {
                "header": header,
                "parent_header": {},
                "metadata": {},
                "channel": "shell",
                "content": {
                    "code": code,
                    "silent": False,
                    "store_history": False,
                    "user_expressions": {},
                    "allow_stdin": False,
                    "stop_on_error": True,
                },
            }
        )
    )
    deadline = time.monotonic() + 90
    stdout = ""
    while time.monotonic() < deadline:
        bridge.check_stop(job)
        try:
            raw = ws.recv()
        except websocket.WebSocketTimeoutException:
            continue
        if not raw or len(raw) > 1024 * 1024:
            raise ApiError("protocol")
        msg = json.loads(raw)
        if msg.get("parent_header", {}).get("msg_id") != msg_id:
            continue
        kind = msg["header"]["msg_type"]
        content = msg["content"]
        if kind == "error" or (kind == "execute_reply" and content["status"] != "ok"):
            raise ApiError("runtime")
        if kind == "stream" and content.get("name") == "stdout":
            stdout += content["text"]
            if len(stdout) > 65536:
                raise ApiError("protocol")
        if kind == "status" and content.get("execution_state") == "idle":
            return bridge.parse_response(stdout)
    raise ApiError("The Colab API kernel timed out. Retry training.")


def kernel(info, bundle, identity, job):
    base = info["url"].rstrip("/")
    url = urlsplit(base)
    if (
        url.scheme != "https"
        or not url.hostname
        or url.username
        or url.query
        or url.fragment
    ):
        raise ApiError("Invalid Colab connection URL.")
    headers = {"X-Colab-Runtime-Proxy-Token": info["token"]}
    bridge.check_stop(job)
    bridge.report(job, "api_upload")
    file = "autoforge-input.zip"
    response = requests.put(
        f"{base}/api/contents/{file}",
        headers=headers,
        json={
            "type": "file",
            "format": "base64",
            "content": base64.b64encode(bundle).decode("ascii"),
        },
        timeout=120,
        allow_redirects=False,
    )
    if response.status_code not in {200, 201}:
        raise ApiError(
            "Colab did not accept the experiment upload. Retry or train locally."
        )
    bridge.check_stop(job)
    bridge.report(job, "api_starting")
    res = requests.post(
        f"{base}/api/kernels",
        headers=headers,
        json={"name": "python3"},
        timeout=60,
        allow_redirects=False,
    )
    if res.status_code not in {200, 201}:
        raise ApiError("Could not start the Python kernel in Colab.")
    kernel_id = str(uuid.UUID(res.json()["id"]))
    session_id = uuid.uuid4().hex
    channel = (
        f"wss://{base[8:]}/api/kernels/{kernel_id}/channels?session_id={session_id}"
    )
    receive = f"""import base64
bundle_data = Path({file!r}).read_bytes()
if hashlib.sha256(bundle_data).hexdigest() != {digest(bundle)!r}:
    raise ValueError("Incomplete input transfer.")"""
    source = validation_source(identity, receive) + AUTOMATIC
    with closing(
        websocket.create_connection(
            channel, header=headers, timeout=40, suppress_origin=True, redirect_limit=0
        )
    ) as ws:
        ws.settimeout(2)
        bridge.check_stop(job)
        if execute(ws, session_id, source, job).get("state") != "started":
            raise ApiError("runtime")
        deadline = time.monotonic() + 7200
        while time.monotonic() < deadline:
            bridge.check_stop(job)
            status = execute(ws, session_id, "_af_status()", job)
            if status.get("state") == "ready":

                async def control(code):
                    return execute(ws, session_id, code, job)

                asyncio.run(bridge.receive(job, status, control))
                return
            if status.get("state") == "failed":
                raise ApiError(
                    "The Colab API training process failed. Check the dataset and retry."
                )
            bridge.report_active(job, status)
            for _ in range(8):
                bridge.check_stop(job)
                time.sleep(0.5)
        raise ApiError("Colab training exceeded two hours.")


def run(account, identity, bundle, job):
    """Own a new CPU runtime only. Never reuse or delete a user's existing runtime."""
    bridge.check_stop(job)
    bridge.report(job, "api_signin")
    credentials = account.connect()
    bridge.check_stop(job)
    bridge.report(job, "api_allocating")
    runtime_id = "autoforge-" + uuid.uuid4().hex
    name = "runtimes/" + runtime_id
    marker = job.parent / f"api-runtime-{runtime_id}.json"
    with AuthorizedSession(credentials) as session:
        try:
            write_json(marker, {"name": name})
            op = google(
                session,
                "POST",
                "runtimes",
                params={"requestId": str(uuid.uuid4()), "runtimeId": runtime_id},
                json={"runtimeSpec": CPU},
            )
            if "error" in op:
                marker.unlink(missing_ok=True)
                raise ApiError(
                    CAPACITY if op["error"].get("code") in {8, 9} else ACCESS_ERROR
                )
            try:
                runtime = op.get("response", {})
                for _ in range(60):
                    bridge.check_stop(job)
                    if runtime.get("connectionInfo"):
                        if runtime.get("name") != name:
                            raise ApiError(
                                "Google returned a different runtime. Training stopped."
                            )
                        kernel(runtime["connectionInfo"], bundle, identity, job)
                        return
                    time.sleep(2)
                    runtime = google(session, "GET", name)
                raise ApiError(
                    "The Colab runtime did not become ready. Try again later."
                )
            finally:
                with suppress(OSError):
                    bridge.report(job, "api_releasing")
                with suppress(ApiError, OSError):
                    google(session, "DELETE", name)
                    marker.unlink(missing_ok=True)
        except bridge.TransferError:
            raise
        except Exception:  # noqa: BLE001 - OAuth and kernel exception strings can contain credentials
            raise ApiError(
                "The Colab API connection failed. Check your Google account and retry."
            ) from None
