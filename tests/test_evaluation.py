from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    mean_squared_error,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

from autoforge.api import create_app
from autoforge.bundles import load_model, results_bundle
from autoforge.colab_jobs import publish
from autoforge.common import digest, write_json
from autoforge.datasets import parse_csv
from autoforge.engine import prepare_features, train
from autoforge.evaluation import bootstrap_interval, permutation_diagnostics
from autoforge.reports import report_html

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


@pytest.fixture(
    scope="module",
    params=["customer-churn.csv", "product-segments.csv", "house-prices.csv"],
)
def report_run(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("detailed-reports")
    with TestClient(create_app(root, start_worker=False)) as client:
        frame = parse_csv((SAMPLES / request.param).read_bytes())
        uploaded = client.post(
            "/api/v1/datasets",
            files={"file": (request.param, (SAMPLES / request.param).read_bytes())},
        ).json()
        task = "regression" if request.param == "house-prices.csv" else "classification"
        experiment = client.post(
            "/api/v1/experiments",
            json={
                "dataset_id": uploaded["id"],
                "name": "Detailed evaluation",
                "target": frame.columns[-1],
                "features": list(frame.columns[:-1]),
                "task": task,
                "execution": "local",
            },
        ).json()
        work = root / "runs" / experiment["id"]
        result = train(work, trial_limit=1)
        yield frame, result, work


def test_detailed_metrics_match_held_out_predictions(report_run):
    frame, result, work = report_run
    details = result["details"]
    usable = frame.dropna(subset=[result["config"]["target"]])
    features = prepare_features(usable, result["schema"])
    target = (
        usable.iloc[:, -1].astype(str)
        if result["task"] == "classification"
        else usable.iloc[:, -1]
    )
    _, test, _, actual = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target if result["task"] == "classification" else None,
    )
    model = load_model(work / "model.skops")
    prediction = model.predict(test)
    assert details["data"]["input_rows"] == len(frame)
    assert details["interval"]["sample_rows"] == len(test)
    assert details["interval"]["lower"] <= details["interval"]["upper"]
    assert (
        len(result["winner"]["cv_scores"])
        == len(result["winner"]["train_cv_scores"])
        == 3
    )
    if result["task"] == "classification":
        expected = precision_recall_fscore_support(
            actual, prediction, labels=result["classes"], zero_division=0
        )
        np.testing.assert_allclose(
            [row["f1"] for row in details["class_metrics"]], expected[2]
        )
        assert sum(row["support"] for row in details["class_metrics"]) == len(test)
        probability = model.predict_proba(test)
        for curve in details["curves"]:
            position = result["classes"].index(curve["label"])
            assert curve["average_precision"] == pytest.approx(
                average_precision_score(
                    actual == curve["label"], probability[:, position]
                )
            )
        if len(result["classes"]) == 2:
            assert sum(bin["count"] for bin in details["calibration"]) == len(test)
            for row in details["thresholds"]:
                assert row["predicted_positive"] == int(
                    (probability[:, 1] >= row["threshold"]).sum()
                )
        else:
            assert details["positive_class"] is None
            assert details["calibration"] == details["thresholds"] == []
    else:
        absolute = np.abs(np.asarray(actual) - prediction)
        assert result["test_metrics"]["rmse"] == pytest.approx(
            np.sqrt(mean_squared_error(actual, prediction))
        )
        assert details["regression_statistics"]["p90_absolute_error"] == pytest.approx(
            np.percentile(absolute, 90)
        )
        assert sum(bin["count"] for bin in details["residual_histogram"]) == len(test)
        assert details["error_samples"][0]["absolute_error"] == pytest.approx(
            absolute.max()
        )
    for sample in details["error_samples"]:
        raw = frame.iloc[sample["row"] - 2, -1]
        assert sample["actual"] == (
            str(raw) if result["task"] == "classification" else raw
        )


def test_report_is_self_contained_escaped_and_backward_compatible(report_run):
    _, result, _ = report_run
    html = report_html(result, '<script>alert("unsafe")</script>')
    assert "PERSONAL ML WORKSPACE" not in html
    assert "<script" not in html
    assert "&lt;script&gt;" in html
    for text in (
        "Evaluation summary",
        "Validation design",
        "Model selection",
        "Dataset profile",
        "Held-out test results",
        "Permutation feature importance",
        "Reproducibility",
        "95% bootstrap interval",
    ):
        assert text in html
    assert "<svg" in html and "Print → Save as PDF" in html
    assert ("Per-class evaluation" in html) == (result["task"] == "classification")
    old = {key: value for key, value in result.items() if key != "details"}
    legacy = report_html(old)
    assert "Generate detailed evaluation" in legacy
    assert "core evaluation" in legacy
    assert "Only default configurations were evaluated" in html


def test_bootstrap_intervals_are_reproducible_and_conditional():
    actual = np.array([0] * 20 + [1] * 20)
    exact = bootstrap_interval("classification", actual, actual, resamples=20)
    assert exact["lower"] == exact["upper"] == 1
    values = np.arange(40, dtype=float)
    first = bootstrap_interval("regression", values, values + 2, resamples=20)
    assert first["lower"] == first["upper"] == 2
    assert first == bootstrap_interval("regression", values, values + 2, resamples=20)


def test_permutation_importance_detects_signal_without_mutating_model_or_data():
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        {"signal": rng.normal(size=400), "noise": rng.normal(size=400)}
    )
    y = frame["signal"] * 10
    model = DecisionTreeRegressor(max_depth=4, random_state=42).fit(
        frame.iloc[:300], y.iloc[:300]
    )
    before = model.predict(frame.iloc[300:]).copy()
    original = frame.copy(deep=True)
    importance = permutation_diagnostics(
        model, frame.iloc[300:], y.iloc[300:], "regression"
    )
    by_feature = {row["feature"]: row["importance"] for row in importance["entries"]}
    assert by_feature["signal"] > by_feature["noise"]
    np.testing.assert_array_equal(before, model.predict(frame.iloc[300:]))
    pd.testing.assert_frame_equal(original, frame)


def test_legacy_report_expansion_preserves_model_scores_and_predictions(
    tmp_path, monkeypatch
):
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        content = (SAMPLES / "customer-churn.csv").read_bytes()
        dataset = client.post(
            "/api/v1/datasets", files={"file": ("churn.csv", content)}
        ).json()
        experiment = client.post(
            "/api/v1/experiments",
            json={
                "dataset_id": dataset["id"],
                "name": "Legacy report",
                "target": "churn",
                "features": [
                    column["name"] for column in dataset["profile"]["columns"][:-1]
                ],
                "task": "classification",
                "execution": "local",
            },
        ).json()
        identity = experiment["id"]
        work = tmp_path / "runs" / identity
        result = train(work, trial_limit=1)
        result.pop("details")
        for trial in [result["winner"], result["baseline"], *result["trials"]]:
            trial["fit_seconds"] = trial.pop("trial_seconds")
            trial.pop("cv_scores", None)
            trial.pop("train_cv_scores", None)
        write_json(work / "result.json", result)
        publish(client.app.state.store, experiment, results_bundle(work).read_bytes())
        artifacts = work / "artifacts"
        model_hash = digest((artifacts / "model.skops").read_bytes())
        before = client.post(
            f"/api/v1/models/{identity}/predict", json={"records": [result["example"]]}
        ).json()

        def forbidden_fit(*args, **kwargs):
            raise AssertionError("A report must not refit the winning model")

        monkeypatch.setattr(LogisticRegression, "fit", forbidden_fit)
        expanded = client.post(f"/api/v1/experiments/{identity}/report/refresh")
        assert expanded.status_code == 200, expanded.text
        after = expanded.json()["result"]
        assert after["details"]
        assert after["test_metrics"] == result["test_metrics"]
        assert after["winner"]["cv_mean"] == result["winner"]["cv_mean"]
        assert after["winner"]["cv_scores"] is None
        assert digest((artifacts / "model.skops").read_bytes()) == model_hash
        assert (
            client.post(
                f"/api/v1/models/{identity}/predict",
                json={"records": [result["example"]]},
            ).json()
            == before
        )
        report = client.get(f"/api/v1/experiments/{identity}/report?download=false")
        assert report.status_code == 200
        assert report.headers["content-disposition"].startswith("inline;")
        assert "default-src 'none'" in report.headers["content-security-policy"]
        assert "Per-class evaluation" in report.text
        assert "Fold-level values were not recorded" in report.text
        assert "shorter total CV duration broke ties" in report.text
        with zipfile.ZipFile(artifacts / "results.zip") as archive:
            manifest = json.loads(archive.read("manifest.json"))
            assert manifest["files"]["result.json"] == digest(
                archive.read("result.json")
            )
            assert json.loads(archive.read("result.json"))["details"]
