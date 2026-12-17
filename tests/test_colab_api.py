"""Offline Google OAuth, Colab REST and Jupyter contract tests."""

import base64
import io
import json
import time
import uuid
import zipfile
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from autoforge import colab_api as api
from autoforge.api import create_app
from autoforge.bundles import results_bundle
from autoforge.engine import train

PREFIX = "/api/v1"
CLIENT_TOKEN = "test-client-private"
PROXY_TOKEN = "test-runtime-private"


class Session:
    def __init__(self):
        self.calls = []
        self.fail_delete = False
        self.eligible = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def request(self, method, url, **kwargs):
        assert url.startswith(api.ROOT) and not kwargs["allow_redirects"]
        path = url.removeprefix(api.ROOT)
        self.calls.append((method, path))
        if path == "runtimespecs":
            data = {"runtimeSpecs": [{"key": api.CPU, "eligible": self.eligible}]}
        elif method == "POST":
            assert path == "runtimes" and kwargs["json"] == {"runtimeSpec": api.CPU}
            assert uuid.UUID(kwargs["params"]["requestId"]).version == 4
            self.name = "runtimes/" + kwargs["params"]["runtimeId"]
            data = {
                "done": True,
                "response": {
                    "name": self.name,
                    "connectionInfo": {
                        "url": "https://example.invalid",
                        "token": PROXY_TOKEN,
                    },
                },
            }
        elif method == "DELETE":
            assert path == self.name
            if self.fail_delete:
                raise OSError(PROXY_TOKEN)
            data = {}
        else:
            pytest.fail("Unexpected API call")
        return SimpleNamespace(status_code=200, content=b"{}", json=lambda: data)


@pytest.fixture
def setup(monkeypatch, tmp_path):
    path = tmp_path / "client.json"
    path.write_text(
        json.dumps(
            {
                "installed": {
                    "client_id": "demo.apps.googleusercontent.com",
                    "client_secret": CLIENT_TOKEN,
                    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                    "token_uri": "https://oauth2.googleapis.com/token",
                }
            }
        )
    )
    monkeypatch.setenv("AUTOFORGE_COLAB_CLIENT_JSON", str(path))
    session = Session()
    login = Mock()
    monkeypatch.setattr(api.InstalledAppFlow, "from_client_config", login)
    monkeypatch.setattr(api, "AuthorizedSession", lambda credentials: session)
    with TestClient(
        create_app(tmp_path / "data", start_worker=False), base_url="http://127.0.0.1"
    ) as client:
        yield client, session, login


def test_connection_no_runtime_and_no_secrets(setup):
    client, session, login = setup
    path = PREFIX + "/colab-api"
    assert client.get(path).json() == {"configured": True, "connected": False}
    assert (
        client.post(
            path + "/connect", headers={"Origin": "https://example.org"}, json={}
        ).status_code
        == 403
    )
    assert not login.called
    for _ in range(2):
        assert client.post(path + "/connect", json={}).json() == {
            "configured": True,
            "connected": True,
        }
    login.assert_called_once()
    assert login.call_args.kwargs == {
        "scopes": [api.SCOPE],
        "autogenerate_code_verifier": True,
    }
    assert login.return_value.run_local_server.call_args.kwargs["host"] == "127.0.0.1"
    assert session.calls == [("GET", "runtimespecs")] * 2
    assert not client.post(path + "/disconnect", json={}).json()["connected"]
    session.eligible = False
    assert client.post(path + "/connect", json={}).json()["detail"] == api.CAPACITY
    login.side_effect = ValueError(CLIENT_TOKEN)
    result = client.post(path + "/connect", json={})
    assert result.status_code == 400 and CLIENT_TOKEN not in result.text


def test_missing_or_invalid_client(setup, monkeypatch, tmp_path):
    client, _, login = setup
    bad = tmp_path / "missing.json"
    monkeypatch.setenv("AUTOFORGE_COLAB_CLIENT_JSON", str(bad))
    for content in [None, "{}", '{"web":{}}', "bad"]:
        if content is not None:
            bad.write_text(content)
        assert not client.get(PREFIX + "/colab-api").json()["configured"]
        assert client.post(PREFIX + "/colab-api/connect", json={}).status_code == 400
    assert not login.called


class Socket:
    """Run only the generated launcher in a local test workspace."""

    def __init__(self, root):
        self.path = root / "autoforge-input.zip"
        self.ns = {"popen": self.start}
        self.messages = deque()
        self.closed = False

    def start(self, *args, **kwargs):
        work = self.ns["work"]
        train(work, trial_limit=2)
        results_bundle(work)
        return SimpleNamespace(poll=lambda: 0)

    def upload(self, url, headers, json, **kwargs):
        assert url == "https://example.invalid/api/contents/autoforge-input.zip"
        assert headers == {"X-Colab-Runtime-Proxy-Token": PROXY_TOKEN}
        raw = base64.b64decode(json["content"])
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            assert all(
                CLIENT_TOKEN.encode() not in z.read(name) for name in z.namelist()
            )
        self.path.write_bytes(raw)
        return SimpleNamespace(status_code=201)

    def settimeout(self, timeout):
        pass

    def send(self, raw):
        msg = json.loads(raw)
        assert not msg["content"]["store_history"]
        source = msg["content"]["code"]
        assert PROXY_TOKEN not in source and CLIENT_TOKEN not in source
        source = (
            source.replace("Path('/content')", f"Path({str(self.path.parent)!r})")
            .replace("Path('autoforge-input.zip')", f"Path({str(self.path)!r})")
            .replace("subprocess.Popen(", "popen(")
        )
        stream = io.StringIO()
        self.ns["print"] = lambda *a, **kw: print(*a, **kw, file=stream)
        exec(source, self.ns)  # noqa: S102 - local generated code only
        self.messages.append("{}")
        for kind, data in [
            ("stream", {"name": "stdout", "text": stream.getvalue()}),
            ("status", {"execution_state": "idle"}),
        ]:
            self.messages.append(
                json.dumps(
                    {
                        "parent_header": msg["header"],
                        "header": {"msg_type": kind},
                        "content": data,
                    }
                )
            )

    def recv(self):
        return self.messages.popleft()

    def close(self):
        self.closed = True


def test_api_end_to_end(setup, tmp_path, monkeypatch):
    client, session, _ = setup
    sock = Socket(tmp_path)
    monkeypatch.setattr(api.requests, "put", sock.upload)
    monkeypatch.setattr(
        api.requests,
        "post",
        lambda *a, **kw: SimpleNamespace(
            status_code=201, json=lambda: {"id": str(uuid.uuid4())}
        ),
    )
    monkeypatch.setattr(api.websocket, "create_connection", lambda *a, **kw: sock)
    data = "x,y\n" + "".join(f"{i},{i % 2}\n" for i in range(100))
    ds = client.post(PREFIX + "/datasets", files={"file": ("test.csv", data)}).json()
    request = {
        "name": "API test",
        "target": "y",
        "task": "classification",
        "features": ["x"],
        "dataset_id": ds["id"],
        "execution": "colab",
        "colab_connection": "api",
    }
    assert client.post(PREFIX + "/experiments", json=request).status_code == 422
    assert (
        client.post(
            PREFIX + "/experiments", json={**request, "execution": "local"}
        ).status_code
        == 422
    )
    response = client.post(
        PREFIX + "/experiments", json={**request, "colab_consent": "train_in_colab"}
    )
    assert response.status_code == 201
    identity = response.json()["id"]
    url = PREFIX + "/experiments/" + identity
    end = time.monotonic() + 45
    while time.monotonic() < end:
        detail = client.get(url).json()
        if detail["status"] != "colab_running":
            break
        time.sleep(0.1)
    assert detail["status"] == "completed", detail["error"]
    assert detail["config"]["colab_connection"] == "api"
    assert sock.closed and session.calls[-1] == ("DELETE", session.name)
    assert client.get(url + "/report").status_code == 200
    assert (
        client.post(
            PREFIX + "/models/" + identity + "/predict",
            json={"records": [detail["result"]["example"]]},
        ).status_code
        == 200
    )
    body = {"dataset_id": ds["id"], "consent": "train_in_colab"}
    assert client.post(url + "/colab-mcp", json=body).status_code == 409
    assert client.post(url + "/colab-api", json=body).status_code == 409


@pytest.mark.parametrize("mode", ["cancel", "error", "cleanup_failed"])
def test_dedicated_runtime_released_even_on_failure(setup, tmp_path, monkeypatch, mode):
    _, session, _ = setup
    session.fail_delete = mode == "cleanup_failed"

    def kernel(info, bundle, identity, job):
        assert len(bundle) > 4 * 1024 * 1024
        if mode == "cancel":
            (job / "stop").touch()
            api.bridge.check_stop(job)
        raise ValueError(PROXY_TOKEN)

    monkeypatch.setattr(api, "kernel", kernel)
    job = tmp_path / "job"
    job.mkdir()
    with pytest.raises(api.bridge.TransferError) as err:
        api.run(api.Account(), "abc", b"a" * (4 * 1024 * 1024 + 1), job)
    assert PROXY_TOKEN not in str(err.value)
    assert session.calls[-1] == ("DELETE", session.name)
    assert bool(list(tmp_path.glob("api-runtime-*.json"))) == session.fail_delete
    if mode == "cancel":
        assert str(err.value) == "cancelled"
