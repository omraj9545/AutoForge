"""Offline checks for automatic Colab training. Never open a real browser in pytest."""

import asyncio
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from autoforge import colab_bridge as bridge
from autoforge.api import create_app
from autoforge.bundles import CHUNK_BYTES, MAX_EMBEDDED, notebook
from autoforge.colab_jobs import ColabJobs


@pytest.fixture
def trial(tmp_path):
    with TestClient(
        create_app(tmp_path, start_worker=False), base_url="http://127.0.0.1"
    ) as client:
        data = "x,y\n" + "".join(f"{i},{i % 2}\n" for i in range(100))
        dataset = client.post(
            "/api/v1/datasets", files={"file": ("test.csv", data)}
        ).json()
        config = {
            "dataset_id": dataset["id"],
            "name": "MCP smoke",
            "target": "y",
            "features": ["x"],
            "task": "classification",
        }
        url = "/api/v1/experiments"
        # Prepare a saved inactive experiment without touching the user's browser.
        with patch.object(
            ColabJobs, "start", side_effect=client.app.state.store.experiment
        ):
            run = client.post(
                url,
                json={
                    **config,
                    "execution": "colab",
                    "colab_consent": "train_in_colab",
                },
            ).json()
        assert run["status"] == "colab_ready"
        yield (
            client,
            url + "/" + run["id"],
            {"dataset_id": dataset["id"], "consent": "train_in_colab"},
            config,
        )


class NotebookSession:
    """Simulate dynamic discovery and Colab's cell readback API."""

    def __init__(self):
        self.connected = False
        self.cells = [{"cell_type": "code", "source": [], "id": "blank"}]
        self.mutate = False

    async def list_tools(self):
        tools = {bridge.OPEN}
        if self.connected:
            tools.update({"get_cells", "add_text_cell", "add_code_cell"})
        return SimpleNamespace(tools=[SimpleNamespace(name=t) for t in tools])

    async def call_tool(self, name, arguments):
        if name == bridge.OPEN:
            self.connected = True
            result = {"result": True}
        elif name == "get_cells":
            cells = self.cells
            if "cellIndexStart" in arguments:
                cells = cells[
                    arguments["cellIndexStart"] : arguments["cellIndexEnd"] + 1
                ]
            result = {"cells": cells}
        else:
            assert name in {"add_text_cell", "add_code_cell"}
            text = arguments.get("content") or arguments["code"]
            key = str(len(self.cells))
            self.cells.insert(
                arguments["cellIndex"],
                {
                    "id": key,
                    "source": [text + ("!" if self.mutate else "")],
                    "cell_type": "markdown" if name == "add_text_cell" else "code",
                },
            )
            result = {"newCellId": key}
        return SimpleNamespace(isError=False, structuredContent=result)


def test_removed_manual_routes_and_consent(trial):
    client, url, consent, config = trial
    schema = client.get("/openapi.json").json()
    for method, suffix in [("get", "bundle"), ("get", "notebook"), ("post", "import")]:
        assert client.request(method, url + "/" + suffix).status_code in {404, 405}
        assert all(not path.endswith("/" + suffix) for path in schema["paths"])
    assert (
        client.post(
            url + "/colab-mcp", json={**consent, "consent": "send_csv_to_colab"}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/experiments", json={**config, "execution": "colab"}
        ).status_code
        == 422
    )
    assert len(client.get("/api/v1/experiments").json()) == 1


def test_reject_unverified_notebook(tmp_path):
    session = AutomaticSession(tmp_path)
    session.mutate = True
    with pytest.raises(bridge.TransferError, match="transfer"):
        asyncio.run(
            bridge.transfer(
                session, json.loads(notebook("id", embedded=b"test")), tmp_path
            )
        )
    assert not session.calls


def test_reject_nonblank_notebook(tmp_path):
    session = AutomaticSession(tmp_path)
    session.cells[0]["source"] = ["existing content"]
    with pytest.raises(bridge.TransferError, match="occupied"):
        asyncio.run(
            bridge.transfer(
                session, json.loads(notebook("id", embedded=b"test")), tmp_path
            )
        )
    assert len(session.cells) == 1 and not session.calls


def test_multicell_checksum_and_limit():
    original = b"abc" * CHUNK_BYTES
    cells = json.loads(notebook("demo", embedded=original))["cells"]
    state = {}
    for cell in cells[1:4]:
        exec(bridge.source(cell), state)  # noqa: S102 - locally generated fixture cells only
    verification = bridge.source(cells[4]).split("run_dir = ")[0]
    state["_af_parts"][2] = b"truncated"
    with pytest.raises(ValueError, match="Incomplete"):
        exec(verification, state)  # noqa: S102 - locally generated fixture cells only
    exec(bridge.source(cells[3]), state)  # noqa: S102 - locally generated fixture cells only
    exec(verification, state)  # noqa: S102 - locally generated fixture cells only
    assert state["bundle_data"] == original
    with pytest.raises(ValueError, match="4 MiB"):
        notebook("id", embedded=b"Z" * (MAX_EMBEDDED + 1))


def test_requires_consent_and_pending_colab(trial, monkeypatch):
    client, url, consent, config = trial
    monkeypatch.setattr(
        bridge, "launch", lambda *args: pytest.fail("unexpected transfer")
    )
    path = url + "/colab-mcp"
    assert client.post(path, json={}).status_code == 422
    assert client.post(path, json={**consent, "code": "foo"}).status_code == 422
    assert client.post(path, json={**consent, "dataset_id": "other"}).status_code == 409
    assert (
        client.post(
            path, json=consent, headers={"Origin": "https://example.com"}
        ).status_code
        == 403
    )
    assert (
        client.post(path, json=consent, headers={"Host": "example.com"}).status_code
        == 403
    )
    local = client.post(
        "/api/v1/experiments", json={**config, "execution": "local"}
    ).json()
    assert (
        client.post(
            f"/api/v1/experiments/{local['id']}/colab-mcp", json=consent
        ).status_code
        == 409
    )
    store = client.app.state.store
    file = store.root / "datasets" / (consent["dataset_id"] + ".csv")
    file.write_text("changed")
    assert client.post(path, json=consent).status_code == 200
    assert "changed" in wait_for_result(client, url)["error"]
    store.update(url.split("/")[-1], status="completed")
    assert client.post(path, json=consent).status_code == 409


def test_auto_retry_after_connection_failure(trial, monkeypatch, tmp_path):
    client, url, consent, _ = trial

    def broken(*args, **kwargs):
        raise bridge.TransferError("connection")

    monkeypatch.setattr(bridge, "launch", broken)
    assert client.post(url + "/colab-mcp", json=consent).status_code == 200
    failed = wait_for_result(client, url)
    assert failed["status"] == "failed" and "connect" in failed["error"]

    def launch(cache, document, *, job):
        asyncio.run(
            bridge.transfer(AutomaticSession(tmp_path), json.loads(document), job)
        )

    monkeypatch.setattr(bridge, "launch", launch)
    assert client.post(url + "/colab-mcp", json=consent).status_code == 200
    assert wait_for_result(client, url)["status"] == "completed"
    assert client.post(url + "/colab-mcp", json=consent).status_code == 409
    assert len(client.get("/api/v1/experiments").json()) == 1


def test_oversize_stays_local_until_user_decides(trial, monkeypatch):
    from autoforge import colab_jobs

    client, url, consent, config = trial
    calls = []
    monkeypatch.setattr(
        colab_jobs, "experiment_bundle", lambda *_: b"x" * (MAX_EMBEDDED + 1)
    )
    monkeypatch.setattr(bridge, "launch", lambda *a, **kw: calls.append(a))
    client.post(url + "/colab-mcp", json=consent).raise_for_status()
    result = wait_for_result(client, url)
    assert result["status"] == "failed" and result["progress"]["stage"] == "too_large"
    assert "4 MiB" in result["error"] and not calls
    assert client.app.state.store.claim() is None
    local = client.post(
        "/api/v1/experiments", json={**config, "execution": "local"}
    ).json()
    assert (
        local["status"] == "queued"
        and local["config"]["features"] == result["config"]["features"]
    )


def test_recover_legacy_pending_run_without_sending(trial, monkeypatch):
    client, url, _, _ = trial
    store = client.app.state.store
    store.update(
        url.split("/")[-1],
        status="awaiting_results",
        progress={"colab_sent_at": "past"},
    )
    monkeypatch.setattr(
        bridge, "launch", lambda *a, **kw: pytest.fail("unexpected transfer")
    )
    ColabJobs(store).recover()
    assert client.get(url).json()["status"] == "colab_ready"


def test_bridge_timeout_and_sanitized_error(monkeypatch, tmp_path):
    import subprocess

    monkeypatch.setattr(bridge.shutil, "which", lambda name: "uv")

    def failure(command, **options):
        assert options["input"] == b"private notebook"
        assert "private notebook" not in " ".join(command)
        return subprocess.CompletedProcess(command, 1, stdout=b"private server log")

    monkeypatch.setattr(bridge.subprocess, "run", failure)
    with pytest.raises(bridge.TransferError) as error:
        bridge.launch(tmp_path, b"private notebook", job=tmp_path)
    assert str(error.value) == bridge.MESSAGES["setup"]

    def timeout(command, **options):
        raise subprocess.TimeoutExpired(command, options["timeout"])

    monkeypatch.setattr(bridge.subprocess, "run", timeout)
    with pytest.raises(bridge.TransferError, match="timed out"):
        bridge.launch(tmp_path, b"private notebook", job=tmp_path)


class AutomaticSession(NotebookSession):
    """Run generated Python locally, substituting only the Colab VM and process."""

    def __init__(self, root):
        super().__init__()
        self.root = root
        self.namespace = {"start_test_fit": self.start_fit}
        self.calls = []

    def start_fit(self, command, **kwargs):
        from autoforge.bundles import results_bundle
        from autoforge.engine import train

        cmds = json.loads(command[-1])
        assert cmds[1][:3] == ["uv", "sync", "--frozen"]
        assert cmds[2][:3] == ["uv", "run", "--frozen"]
        assert "autoforge.runner" in cmds[2] and kwargs["start_new_session"]
        work = self.namespace["work"]
        train(work, trial_limit=2)
        results_bundle(work)
        return SimpleNamespace(poll=lambda: 0)

    async def list_tools(self):
        result = await super().list_tools()
        if self.connected:
            result.tools.extend(
                SimpleNamespace(name=name) for name in ("run_code_cell", "update_cell")
            )
        return result

    async def call_tool(self, name, arguments):
        if name not in {"update_cell", "run_code_cell"}:
            return await super().call_tool(name, arguments)
        cell = next(c for c in self.cells if c["id"] == arguments["cellId"])
        if name == "update_cell":
            cell["source"] = [arguments["content"]]
            data = {}
        else:
            body = bridge.source(cell)
            self.calls.append(body.splitlines()[0])
            assert "files.download(" not in body and "files.upload(" not in body
            source = body.replace(
                "Path('/content')", f"Path({str(self.root)!r})"
            ).replace("subprocess.Popen(", "start_test_fit(")
            output = []
            self.namespace["print"] = lambda *args, **kwargs: output.append(
                " ".join(map(str, args)) + "\n"
            )
            exec(source, self.namespace)  # noqa: S102 - only the local generator is exercised
            data = {
                "outputs": [{"output_type": "stream", "name": "stdout", "text": output}]
            }
        return SimpleNamespace(isError=False, structuredContent=data)


def wait_for_result(client, url):
    import time

    end = time.monotonic() + 45
    while time.monotonic() < end:
        experiment = client.get(url).json()
        if experiment["status"] != "colab_running":
            return experiment
        time.sleep(0.08)
    pytest.fail("Automatic run timed out")


@pytest.mark.parametrize(
    "sample,metric",
    [
        (None, "macro_f1"),
        ("product-segments.csv", "macro_f1"),
        ("house-prices.csv", "rmse"),
        ("renewal-history.csv", "precision_at_capacity"),
    ],
)
def test_auto_creation_fit_and_import(trial, tmp_path, monkeypatch, sample, metric):
    client, _, _, config = trial
    if sample:
        csv = Path(__file__).resolve().parents[1] / "samples" / sample
        dataset = client.post(
            "/api/v1/datasets", files={"file": (sample, csv.read_bytes())}
        ).json()
        names = [column["name"] for column in dataset["profile"]["columns"]]
        config.update(dataset_id=dataset["id"], target=names[-1], features=names[:-1])
        if metric == "rmse":
            config["task"] = "regression"
        if metric == "precision_at_capacity":
            config["features"] = ["usage_change", "support_tickets", "plan"]
            config["retention"] = {
                "account": "account_id",
                "snapshot": "snapshot_date",
                "renewal": "renewal_date",
                "usage_change": "usage_change",
                "positive": "lost",
                "complete_through": "2025-08-31",
                "capacity": 15,
            }
    session = AutomaticSession(tmp_path)
    failures = []

    def launch(cache, document, *, job):
        try:
            asyncio.run(bridge.transfer(session, json.loads(document), job))
        except BaseException as error:
            failures.append(error)
            raise

    monkeypatch.setattr(bridge, "launch", launch)
    monkeypatch.setattr(bridge, "BLOCK", 1024)
    start = client.post(
        "/api/v1/experiments",
        json={**config, "execution": "colab", "colab_consent": "train_in_colab"},
    )
    assert start.status_code == 201, start.text
    identity = start.json()["id"]
    result = wait_for_result(client, "/api/v1/experiments/" + identity)
    assert not failures, failures
    assert result["status"] == "completed", result["error"]
    assert result["result"]["metric"] == metric
    assert len(result["result"]["trials"]) == 2
    assert len([c for c in session.calls if c.startswith("_af_read(")]) > 1
    assert session.cells[-1]["id"] == "blank"
    assert bridge.source(session.cells[-2]) == "_af_status()"
    assert not any(
        "files.download(" in bridge.source(c)
        or "files.upload(" in bridge.source(c)
        or "drive.mount" in bridge.source(c)
        for c in session.cells
    )
    assert client.get(f"/api/v1/experiments/{identity}/report").status_code == 200
    predictions = client.post(
        f"/api/v1/models/{identity}/predict",
        json={"records": [result["result"]["example"]]},
    )
    assert (
        predictions.status_code == 200 and len(predictions.json()["predictions"]) == 1
    )


def test_auto_cancel_and_concurrency(trial, monkeypatch):
    client, url, consent, config = trial
    ready = threading.Event()
    cancel_received = threading.Event()

    class ActiveSession(AutomaticSession):
        async def call_tool(self, name, arguments):
            if name != "run_code_cell":
                return await super().call_tool(name, arguments)
            cell = next(c for c in self.cells if c["id"] == arguments["cellId"])
            body = bridge.source(cell)
            outputs = []
            if "_af_commands" in body:
                value = {"state": "started"}
            elif body == "_af_status()":
                ready.set()
                value = {
                    "state": "active",
                    "stage": "tuning",
                    "elapsed": 10,
                    "trials": 17,
                }
            elif body == "_af_stop()":
                cancel_received.set()
                value = {"state": "stopped"}
            else:
                value = None
            if value:
                outputs = [
                    {
                        "output_type": "stream",
                        "text": ["AF1:" + json.dumps(value) + "\n"],
                    }
                ]
            return SimpleNamespace(
                isError=False, structuredContent={"outputs": outputs}
            )

    def launch(cache, document, *, job):
        asyncio.run(bridge.transfer(ActiveSession(job), json.loads(document), job))

    monkeypatch.setattr(bridge, "launch", launch)
    response = client.post(url + "/colab-mcp", json=consent)
    assert response.status_code == 200 and ready.wait(10)
    assert client.post(url + "/colab-mcp", json=consent).status_code == 409
    other = client.post(
        "/api/v1/experiments",
        json={**config, "execution": "colab", "colab_consent": "train_in_colab"},
    ).json()
    assert other["status"] == "colab_ready" and "already active" in other["error"]
    assert client.get("/api/v1/health").status_code == 200
    detail = client.get(url).json()
    assert detail["status"] == "colab_running"
    assert detail["progress"]["completed_trials"] == 17
    assert (
        client.post(
            url + "/cancel", json={}, headers={"Origin": "https://example.org"}
        ).status_code
        == 403
    )
    assert client.post(url + "/cancel", json={}).status_code == 200
    assert cancel_received.wait(10)
    experiment = wait_for_result(client, url)
    assert (
        client.get("/api/v1/experiments/" + other["id"]).json()["status"]
        == "colab_ready"
    )
    assert (
        experiment["status"] == "cancelled"
        and experiment["progress"]["stage"] == "stopped"
    )


def test_auto_import_validation_and_restart(trial, monkeypatch):
    client, url, consent, config = trial

    def launch(cache, document, *, job):
        (job / "results.zip").write_bytes(b"invalid")

    monkeypatch.setattr(bridge, "launch", launch)
    request = {**config, "execution": "colab", "colab_consent": "train_in_colab"}
    assert (
        client.post(
            "/api/v1/experiments",
            json=request,
            headers={"Origin": "https://example.org"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/v1/experiments", json={**request, "execution": "local"}
        ).status_code
        == 422
    )
    assert client.post(url + "/colab-mcp", json=consent).status_code == 200
    run = wait_for_result(client, url)
    assert run["status"] == "failed" and run["error"] and not run["result"]
    assert client.get(url + "/export").status_code == 409
    store = client.app.state.store
    store.update(run["id"], status="colab_running", error=None)
    with TestClient(create_app(store.root, start_worker=False)) as restarted:
        record = restarted.get(url).json()
        assert record["status"] == "failed" and "restarted" in record["error"]


@pytest.mark.parametrize("mode", ["wrong_hash", "offset", "length", "oversize"])
def test_reject_corrupt_automatic_results(tmp_path, mode):
    import base64
    import hashlib

    payload = b"result"
    metadata = {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    if mode == "wrong_hash":
        metadata["sha256"] = "0" * 64
    if mode == "oversize":
        metadata["size"] = bridge.MAX_RESULTS + 1

    async def control(command):
        assert mode != "oversize"
        return {
            "offset": 1 if mode == "offset" else 0,
            "data": base64.b64encode(
                payload[:-1] if mode == "length" else payload
            ).decode(),
        }

    with pytest.raises(bridge.TransferError, match="archive"):
        asyncio.run(bridge.receive(tmp_path, metadata, control))
    assert not (tmp_path / "results.zip").exists()


def test_auto_refuses_modified_code_before_execution(tmp_path):
    class Changed(AutomaticSession):
        async def call_tool(self, name, arguments):
            if (
                name == "get_cells"
                and len(self.cells) == 5
                and arguments.get("cellIndexStart") == 1
            ):
                self.cells[1]["source"] = ["print('changed')"]
            return await super().call_tool(name, arguments)

    session = Changed(tmp_path)
    doc = json.loads(notebook("safe", embedded=b"local fixture"))
    with pytest.raises(bridge.TransferError, match="transfer"):
        asyncio.run(bridge.transfer(session, doc, tmp_path))
    assert not session.calls


def test_auto_needs_execution_tools(tmp_path):
    session = NotebookSession()
    doc = json.loads(notebook("safe", embedded=b"local fixture"))
    with pytest.raises(bridge.TransferError, match="tools"):
        asyncio.run(bridge.transfer(session, doc, tmp_path))
    assert len(session.cells) == 1


def test_auto_rejects_runtime_errors(tmp_path):
    class RuntimeErrorSession(AutomaticSession):
        async def call_tool(self, name, arguments):
            if name == "run_code_cell":
                return SimpleNamespace(
                    isError=False,
                    structuredContent={
                        "outputs": [{"output_type": "error", "evalue": "private trace"}]
                    },
                )
            return await super().call_tool(name, arguments)

    session = RuntimeErrorSession(tmp_path)
    doc = json.loads(notebook("safe", embedded=b"local fixture"))
    with pytest.raises(bridge.TransferError, match="runtime"):
        asyncio.run(bridge.transfer(session, doc, tmp_path))
    assert not (tmp_path / "results.zip").exists()
