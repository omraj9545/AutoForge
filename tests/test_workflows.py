from __future__ import annotations

import io
import json
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import skops.io as sio
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split

from autoforge.api import create_app
from autoforge.bundles import (
    check_archive,
    experiment_bundle,
    load_model,
    notebook,
    results_bundle,
)
from autoforge.colab_jobs import ColabJobs, publish
from autoforge.common import canonical, digest, read_json
from autoforge.datasets import infer_task, parse_csv
from autoforge.engine import pipeline, prepare_features, train
from autoforge.inference import predict
from autoforge.worker import recover, run_job

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


@pytest.fixture
def client(tmp_path, monkeypatch):
    # The portable engine tests run from the isolated bundle and publish through
    # the internal validator. Browser execution is covered by test_colab_mcp.
    with TestClient(
        create_app(tmp_path / "data", start_worker=False), base_url="http://127.0.0.1"
    ) as c:
        monkeypatch.setattr(
            ColabJobs, "start", lambda self, identity: self.store.experiment(identity)
        )
        yield c


def upload(client, name="customer-churn.csv"):
    response = client.post(
        "/api/v1/datasets",
        files={"file": (name, (SAMPLES / name).read_bytes(), "text/csv")},
    )
    assert response.status_code == 201, response.text
    return response.json()


def create(client, dataset, execution="colab", task=None):
    columns = dataset["profile"]["columns"]
    body = {
        "dataset_id": dataset["id"],
        "name": "Verification experiment",
        "target": columns[-1]["name"],
        "features": [c["name"] for c in columns[:-1]],
        "task": task or columns[-1]["suggested_task"],
        "execution": execution,
        "colab_consent": "train_in_colab" if execution == "colab" else None,
        "budget_minutes": 5,
    }
    response = client.post("/api/v1/experiments", json=body)
    assert response.status_code == 201, response.text
    return response.json()


@pytest.mark.parametrize(
    "sample,task",
    [
        ("customer-churn.csv", "classification"),
        ("house-prices.csv", "regression"),
        ("product-segments.csv", "classification"),
    ],
)
def test_colab_roundtrip_and_predictions(client, tmp_path, sample, task):
    dataset = upload(client, sample)
    experiment = create(client, dataset, task=task)
    identity = experiment["id"]
    store = client.app.state.store
    bundle = experiment_bundle(store, experiment)
    # Execute the same portable package contract in an isolated work directory.
    work = tmp_path / "colab"
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        check_archive(archive)
        assert {
            "dataset.csv",
            "config.json",
            "manifest.json",
            "trainer/uv.lock",
        } <= set(archive.namelist())
        archive.extractall(work)
        assert not any(name.endswith(".ipynb") for name in archive.namelist())
    document = json.loads(notebook(identity, embedded=bundle))
    for cell in document["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "notebook", "exec")
    result = train(work, trial_limit=4)
    assert result["task"] == task
    assert len(result["trials"]) == 4
    model = load_model(work / "model.skops")
    expected = predict(model, result, [result["example"]])
    raw = results_bundle(work).read_bytes()
    publish(store, experiment, raw)
    assert store.experiment(identity)["status"] == "completed"
    predictions = client.post(
        f"/api/v1/models/{identity}/predict", json={"records": [result["example"]]}
    )
    assert predictions.status_code == 200, predictions.text
    actual = predictions.json()
    assert actual["model_id"] == expected["model_id"]
    if task == "regression":
        np.testing.assert_allclose(
            actual["predictions"], expected["predictions"], rtol=1e-12, atol=1e-10
        )
    else:
        assert actual["predictions"] == expected["predictions"]
        assert actual["classes"] == expected["classes"]
        np.testing.assert_allclose(
            actual["probabilities"], expected["probabilities"], rtol=1e-12, atol=1e-12
        )
    assert client.get(f"/api/v1/experiments/{identity}/report").status_code == 200
    assert (
        client.get(f"/api/v1/experiments/{identity}/report?format=json").json()[
            "winner"
        ]
        == result["winner"]
    )
    model_zip = client.get(f"/api/v1/experiments/{identity}/export")
    with zipfile.ZipFile(io.BytesIO(model_zip.content)) as archive:
        assert {
            "model.skops",
            "requirements.txt",
            "input-schema.json",
            "predict-example.py",
        } <= set(archive.namelist())
        exported = tmp_path / "standalone-model"
        archive.extractall(exported)
    example = subprocess.run(
        [sys.executable, str(exported / "predict-example.py")],
        check=False,
        capture_output=True,
        text=True,
    )
    assert example.returncode == 0, example.stderr
    # Feature nulls and new categorical values go through fitted preprocessing.
    record = dict(result["example"])
    record[result["schema"][0]["name"]] = None
    for column in result["schema"]:
        if column["type"] == "category":
            record[column["name"]] = "previously-unseen-category"
    assert (
        client.post(
            f"/api/v1/models/{identity}/predict", json={"records": [record]}
        ).status_code
        == 200
    )
    all_missing = {column["name"]: None for column in result["schema"]}
    assert (
        client.post(
            f"/api/v1/models/{identity}/predict", json={"records": [all_missing]}
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/api/v1/models/{identity}/predict", json={"records": [{}]}
        ).status_code
        == 422
    )
    assert (
        client.post(
            f"/api/v1/models/{identity}/predict", json={"records": []}
        ).status_code
        == 422
    )
    bad_type = dict(result["example"])
    bad_type[result["schema"][0]["name"]] = "wrong-type"
    assert (
        client.post(
            f"/api/v1/models/{identity}/predict", json={"records": [bad_type]}
        ).status_code
        == 422
    )
    with pytest.raises(ValueError, match="already"):
        publish(store, experiment, raw)
    assert client.delete(f"/api/v1/datasets/{dataset['id']}").status_code == 409


def test_local_worker_completes_without_blocking_api(client):
    experiment = create(client, upload(client), execution="local")
    store = client.app.state.store
    claimed = store.claim()
    worker = threading.Thread(
        target=run_job, args=(store, claimed), kwargs={"trial_limit": 4}
    )
    worker.start()
    started = time.monotonic()
    assert client.get("/api/v1/health").status_code == 200
    assert time.monotonic() - started < 2
    worker.join(timeout=60)
    assert not worker.is_alive()
    detail = client.get(f"/api/v1/experiments/{experiment['id']}").json()
    assert detail["status"] == "completed", detail["error"]


def test_queue_cancel_and_restart(client):
    dataset = upload(client)
    experiment = create(client, dataset, execution="local")
    assert (
        client.post(f"/api/v1/experiments/{experiment['id']}/cancel").json()["status"]
        == "cancelled"
    )
    assert client.app.state.store.claim() is None
    first = create(client, dataset, execution="local")
    second = create(client, dataset, execution="local")
    assert client.app.state.store.claim()["id"] == first["id"]
    recover(client.app.state.store)
    assert client.app.state.store.experiment(first["id"])["status"] == "failed"
    assert client.app.state.store.experiment(second["id"])["status"] == "queued"


def test_queue_continues_after_setup_error(client):
    missing = upload(client)
    first = create(client, missing, execution="local")
    second = create(client, upload(client), execution="local")
    store = client.app.state.store
    (store.root / "datasets" / (missing["id"] + ".csv")).unlink()
    run_job(store, store.claim(), trial_limit=1)
    failure = store.experiment(first["id"])
    assert failure["status"] == "failed" and ".csv" in failure["error"]
    run_job(store, store.claim(), trial_limit=1)
    assert store.experiment(second["id"])["status"] == "completed"


def test_tied_trials_use_fit_time_and_preserve_legacy_ranking():
    from autoforge.common import rank_candidates

    first = {
        "number": 0,
        "status": "completed",
        "family": "linear",
        "cv_mean": 0.75,
        "fit_seconds": 2,
        "trial_seconds": 5,
    }
    second = dict(first, number=1, fit_seconds=1, trial_seconds=6)
    assert rank_candidates([first, second], "classification")[0]["number"] == 1
    legacy = dict(first, number=2, fit_seconds=4)
    legacy.pop("trial_seconds")
    assert rank_candidates([first, second, legacy], "regression")[0]["number"] == 2


def test_running_cancellation(client):
    experiment = create(client, upload(client), execution="local")
    store = client.app.state.store
    worker = threading.Thread(target=run_job, args=(store, store.claim()))
    worker.start()
    time.sleep(0.25)
    response = client.post(f"/api/v1/experiments/{experiment['id']}/cancel")
    assert response.status_code == 200
    worker.join(timeout=15)
    assert not worker.is_alive()
    assert store.experiment(experiment["id"])["status"] == "cancelled"


def test_validation_and_task_inference(client):
    assert infer_task(pd.Series([0, 1] * 30)) == "classification"
    assert infer_task(pd.Series([1.1, 2.2, 3.3] * 20)) == "regression"
    assert infer_task(pd.Series(["a", "b"] * 30)) == "classification"
    for data in (
        b"a,a\n1,2\n",
        b",b\n1,2\n",
        b"a,b\n1\n" * 60,
        b"a,b\n1,2\n",
        b"\xff\xfe",
    ):
        response = client.post("/api/v1/datasets", files={"file": ("bad.csv", data)})
        assert response.status_code == 422, response.text
    dataset = upload(client)
    body = {
        "dataset_id": dataset["id"],
        "name": "Invalid",
        "target": "churn",
        "features": ["churn"],
        "task": "classification",
    }
    assert client.post("/api/v1/experiments", json=body).status_code == 422
    body["features"] = ["plan"]
    body["task"] = "regression"
    assert client.post("/api/v1/experiments", json=body).status_code == 422
    # Numeric targets with few unique values can be explicitly treated as regression.
    frame = pd.DataFrame({"feature": range(60), "target": [0, 1, 2] * 20})
    response = client.post(
        "/api/v1/datasets",
        files={"file": ("ambiguous.csv", frame.to_csv(index=False).encode())},
    )
    assert (
        create(client, response.json(), task="regression")["config"]["task"]
        == "regression"
    )
    frame["target"] = [0] * 59 + [1]
    response = client.post(
        "/api/v1/datasets",
        files={"file": ("rare.csv", frame.to_csv(index=False).encode())},
    )
    body = {
        "dataset_id": response.json()["id"],
        "name": "Rare",
        "target": "target",
        "features": ["feature"],
        "task": "classification",
    }
    assert client.post("/api/v1/experiments", json=body).status_code == 422


def test_preprocessing_is_learned_only_from_training_rows():
    frame = pd.DataFrame({"value": [np.nan, *range(1, 59), 1000000.0]})
    target = pd.Series([0, 1] * 30)
    X_train, X_test, y_train, _ = train_test_split(
        frame, target, test_size=0.2, random_state=42, stratify=target
    )
    fitted = pipeline(
        "classification", "linear", {}, [{"name": "value", "type": "number"}]
    ).fit(X_train, y_train)
    imputer = fitted["preprocess"].named_transformers_["numeric"]["impute"]
    assert imputer.statistics_[0] == X_train["value"].median()
    before = imputer.statistics_.copy()
    fitted.predict(X_test.assign(value=1e12))
    np.testing.assert_array_equal(before, imputer.statistics_)


def test_imports_reject_unsafe_or_mismatched_results_atomically(client, tmp_path):
    experiment = create(client, upload(client))
    identity = experiment["id"]
    work = client.app.state.store.root / "runs" / identity
    train(work, trial_limit=1)
    valid = results_bundle(work).read_bytes()

    def rewrite(mutate):
        output = io.BytesIO()
        with (
            zipfile.ZipFile(io.BytesIO(valid)) as source,
            zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as target,
        ):
            entries = {name: source.read(name) for name in source.namelist()}
            mutate(entries)
            for name, data in entries.items():
                target.writestr(name, data)
        return output.getvalue()

    def mismatch(entries):
        manifest = json.loads(entries["manifest.json"])
        manifest["experiment_id"] = "not-this-experiment"
        entries["manifest.json"] = canonical(manifest).encode()

    def tamper(entries):
        entries["result.json"] = b"{}"

    def unsafe(entries):
        entries["../outside.txt"] = b"unsafe"

    def unsupported(entries):
        path = tmp_path / "unsupported.skops"
        sio.dump(DummyClassifier().fit([[0], [1]], [0, 1]), path)
        entries["model.skops"] = path.read_bytes()
        manifest = json.loads(entries["manifest.json"])
        manifest["files"]["model.skops"] = digest(entries["model.skops"])
        entries["manifest.json"] = canonical(manifest).encode()

    store = client.app.state.store
    for mutation in (mismatch, tamper, unsafe, unsupported):
        with pytest.raises(ValueError):
            publish(store, experiment, rewrite(mutation))
        assert store.experiment(identity)["status"] == "colab_ready"
        assert not (work / "artifacts").exists()
    with pytest.raises(ValueError):
        publish(store, experiment, b"not-a-zip")
    publish(store, experiment, valid)
    assert store.experiment(identity)["status"] == "completed"


def test_checkpoint_identity_and_deterministic_split(client, tmp_path):
    experiment = create(client, upload(client))
    work = client.app.state.store.root / "runs" / experiment["id"]
    first = train(work, trial_limit=1)
    second = train(work, trial_limit=1)
    assert first["test_metrics"] == second["test_metrics"]
    assert first["train_rows"] == second["train_rows"]
    assert first["trials"] == second["trials"]
    checkpoint = work / "checkpoints" / "checkpoint.json"
    state = read_json(checkpoint)
    state["identity"]["config_sha256"] = "wrong"
    checkpoint.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="Checkpoint belongs"):
        train(work, trial_limit=1)


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize(
    "family", ["linear", "random_forest", "extra_trees", "gradient_boosting"]
)
def test_every_supported_family_serializes(task, family, tmp_path):
    name = "customer-churn.csv" if task == "classification" else "house-prices.csv"
    frame = parse_csv((SAMPLES / name).read_bytes())
    from autoforge.engine import feature_schema

    features = list(frame.columns[:-1])
    schema = feature_schema(frame, features)
    X = prepare_features(frame, schema)
    y = frame.iloc[:, -1].astype(str) if task == "classification" else frame.iloc[:, -1]
    model = pipeline(task, family, {}, schema).fit(X, y)
    path = tmp_path / "model.skops"
    sio.dump(model, path)
    loaded = load_model(path)
    if task == "regression":
        # Parallel tree reductions can differ at machine precision across calls.
        np.testing.assert_allclose(
            model.predict(X.head()), loaded.predict(X.head()), rtol=1e-12, atol=1e-10
        )
    else:
        np.testing.assert_array_equal(model.predict(X.head()), loaded.predict(X.head()))


def test_candidate_failures_do_not_stop_search(client, monkeypatch):
    from autoforge import engine

    original = engine.estimator

    def fail_linear(task, family, parameters):
        if family == "linear":
            raise ValueError("Deliberate estimator failure")
        return original(task, family, parameters)

    monkeypatch.setattr(engine, "estimator", fail_linear)
    experiment = create(client, upload(client))
    work = client.app.state.store.root / "runs" / experiment["id"]
    result = train(work, trial_limit=2)
    assert result["trials"][0]["status"] == "failed"
    assert result["trials"][0]["fit_seconds"] is None
    assert result["trials"][0]["trial_seconds"] >= 0
    assert (
        0 <= result["winner"]["fit_seconds"] <= result["winner"]["trial_seconds"] + 0.02
    )
    assert result["winner"]["family"] == "random_forest"
    assert any("failed" in message for message in result["warnings"])


def test_all_candidates_failed_is_actionable(client, monkeypatch):
    from autoforge import engine

    original = engine.estimator

    def fail_candidates(task, family, parameters):
        if family != "baseline":
            raise ValueError("Deliberate estimator failure")
        return original(task, family, parameters)

    monkeypatch.setattr(engine, "estimator", fail_candidates)
    experiment = create(client, upload(client))
    work = client.app.state.store.root / "runs" / experiment["id"]
    with pytest.raises(ValueError, match="No candidate model succeeded"):
        train(work, trial_limit=4)


def test_atomic_writes_retry_transient_windows_file_locks(tmp_path, monkeypatch):
    from autoforge import common

    original = common.os.replace
    calls = []

    def transient(source, destination):
        calls.append(destination)
        if len(calls) < 3:
            raise PermissionError("Temporary sharing violation")
        return original(source, destination)

    monkeypatch.setattr(common.os, "replace", transient)
    path = tmp_path / "status.json"
    common.write_json(path, {"stage": "completed"})
    assert common.read_json(path) == {"stage": "completed"}
    assert len(calls) == 3


def test_import_recovers_if_interrupted_before_metadata_commit(client):
    from autoforge.bundles import import_results

    experiment = create(client, upload(client))
    store = client.app.state.store
    work = store.root / "runs" / experiment["id"]
    train(work, trial_limit=1)
    content = results_bundle(work).read_bytes()
    # Simulate a process exit between the atomic artifact rename and DB update.
    import_results(store, experiment, content)
    store.update(experiment["id"], status="colab_running")
    ColabJobs(store).recover()
    assert store.experiment(experiment["id"])["status"] == "completed"
    assert client.get("/api/v1/experiments").status_code == 200


@pytest.mark.parametrize("execution", ["local", "colab"])
def test_renewal_workflow(client, tmp_path, execution):
    ds = upload(client, "renewal-history.csv")
    settings = {
        "account": "account_id",
        "snapshot": "snapshot_date",
        "renewal": "renewal_date",
        "usage_change": "usage_change",
        "positive": "lost",
        "complete_through": "2025-08-31",
        "capacity": 15,
    }
    response = client.post(
        "/api/v1/experiments",
        json={
            "dataset_id": ds["id"],
            "name": "Renewal backtest",
            "target": "outcome",
            "features": ["usage_change", "support_tickets", "plan"],
            "task": "classification",
            "execution": execution,
            "colab_consent": "train_in_colab" if execution == "colab" else None,
            "retention": settings,
        },
    )
    assert response.status_code == 201, response.text
    identity = response.json()["id"]
    url = "/api/v1/experiments/" + identity
    if execution == "local":
        store = client.app.state.store
        run_job(store, store.claim(), trial_limit=4)
    else:
        work = tmp_path / "portable"
        with zipfile.ZipFile(
            io.BytesIO(experiment_bundle(client.app.state.store, response.json()))
        ) as archive:
            assert "trainer/src/autoforge/retention.py" in archive.namelist()
            archive.extractall(work)
        train(work, trial_limit=4)
        publish(
            client.app.state.store, response.json(), results_bundle(work).read_bytes()
        )
    detail = client.get(url).json()
    assert detail["status"] == "completed", detail["error"]
    result = detail["result"]
    assert result["metric"] == "precision_at_capacity"
    assert result["details"]["positive_class"] == "lost"
    assert result["details"]["curves"][0]["label"] == "lost"
    assert result["details"]["curves"][0]["roc_auc"] == pytest.approx(
        result["test_metrics"]["roc_auc"]
    )
    backtest = result["plots"]["retention"]
    assert sum(
        bucket["count"] * bucket["observed_frequency"]
        for bucket in result["details"]["calibration"]
    ) == pytest.approx(backtest["nonrenewals"])
    assert backtest["month"] == "2025-08" and backtest["eligible"] == 32
    assert [f["month"] for f in backtest["folds"]] == ["2025-05", "2025-06", "2025-07"]
    assert (
        backtest["benchmarks"][0]["precision"]
        == backtest["benchmarks"][0]["identified"] / 15
    )
    assert backtest["benchmarks"][2]["precision"] == pytest.approx(
        backtest["nonrenewals"] / 32
    )
    assert "Renewal backtest" in client.get(url + "/report").text
    if execution == "colab":
        artifacts = client.app.state.store.root / "runs" / identity / "artifacts"
        model_hash = digest((artifacts / "model.skops").read_bytes())
        legacy = read_json(artifacts / "result.json")
        legacy["details"]["positive_class"] = "renewed"
        legacy["plots"]["roc"] = []
        (artifacts / "result.json").write_text(canonical(legacy), encoding="utf-8")
        assert "Refresh retention report" in client.get(url + "/report").text
        response = client.post(url + "/report/refresh")
        assert response.status_code == 200, response.text
        refreshed = response.json()["result"]
        assert refreshed["details"]["positive_class"] == "lost"
        assert refreshed["plots"]["roc"] == result["plots"]["roc"]
        assert refreshed["plots"]["retention"] == backtest
        assert "Refresh retention report" not in client.get(url + "/report").text
        assert digest((artifacts / "model.skops").read_bytes()) == model_hash
    q = client.post(
        f"/api/v1/models/{identity}/renewal-queue",
        data={"review_date": "2025-08-31", "capacity": 100},
        files={
            "file": ("snapshot.csv", (SAMPLES / "renewal-snapshot.csv").read_bytes())
        },
    )
    assert q.status_code == 200, q.text
    rows = q.json()["rows"]
    assert len(rows) == 32
    assert rows == sorted(rows, key=lambda row: (-row["risk_score"], row["account_id"]))


def test_renewal_cohort_boundaries_and_ties():
    import pandas as pd

    from autoforge.retention import backtest, events, historical, shortlist

    frame = parse_csv((SAMPLES / "renewal-history.csv").read_bytes())
    cfg = {
        "task": "classification",
        "features": ["usage_change"],
        "target": "outcome",
        "retention": {
            "account": "account_id",
            "snapshot": "snapshot_date",
            "renewal": "renewal_date",
            "usage_change": "usage_change",
            "positive": "lost",
            "complete_through": "2025-08-30",
            "capacity": 90,
        },
    }
    rows, train_idx, test_idx, folds = historical(frame, cfg)
    assert rows.loc[test_idx, "renewal_date"].dt.month.unique().tolist() == [7]
    for train_pos, valid_pos in folds:
        training = rows.loc[train_idx[train_pos], "renewal_date"]
        validation = rows.loc[train_idx[valid_pos], "renewal_date"]
        assert training.max() < validation.min().to_period("M").start_time
    snapshot = frame.iloc[[0]].copy()
    snapshot["snapshot_date"] = "2024-12-31"
    snapshot["usage_change"] = -999
    combined = pd.concat([frame, snapshot], ignore_index=True)
    eligible = events(combined, cfg["retention"], "2024-12-31")
    assert len(eligible) == 32 and -999 in eligible.usage_change.values
    assert (
        -999 not in events(combined, cfg["retention"], "2024-12-30").usage_change.values
    )
    with pytest.raises(ValueError, match="Duplicate"):
        events(pd.concat([combined, snapshot]), cfg["retention"], "2024-12-31")
    with pytest.raises(ValueError, match="five fully observed"):
        historical(
            frame,
            {
                **cfg,
                "retention": {**cfg["retention"], "complete_through": "2025-03-31"},
            },
        )
    with pytest.raises(ValueError, match="usage-change"):
        events(frame.drop(columns="usage_change"), cfg["retention"])
    assert list(shortlist([0.5, 0.5], 1, ["B", "A"])) == [1]

    class ConstantModel:
        classes_ = ("lost", "renewed")

        def predict_proba(self, x):
            return np.tile([0.5, 0.5], (len(x), 1))

    rows.loc[test_idx, "outcome"] = "renewed"
    stats = backtest(rows, cfg, ConstantModel(), rows.loc[test_idx], folds, train_idx)
    assert stats["reviewed"] == 32
    assert all(b["recall"] is None and b["lift"] is None for b in stats["benchmarks"])
