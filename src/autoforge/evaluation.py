"""Post-selection diagnostics shared by local training and Colab notebooks.

Diagnostics inspect a fixed fitted model. They never choose a winner, optimize a
threshold, refit the winning estimator, or change the model used for serving.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    explained_variance_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_recall_curve,
    precision_recall_fscore_support,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from .common import positive_index


class DetailModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class FeatureSummary(DetailModel):
    name: str
    type: Literal["number", "category"]
    missing: int = Field(ge=0)
    missing_percent: float = Field(ge=0, le=100)
    unique: int = Field(ge=0)


class DataSummary(DetailModel):
    input_rows: int = Field(ge=1)
    usable_rows: int = Field(ge=1)
    dropped_targets: int = Field(ge=0)
    duplicate_rows: int = Field(ge=0)
    overlapping_test_rows: int = Field(ge=0)
    features: list[FeatureSummary] = Field(max_length=100)
    class_distribution: dict[str, dict[str, int]] = Field(default_factory=dict)
    target_statistics: dict[str, float] = Field(default_factory=dict)


class MetricInterval(DetailModel):
    metric: Literal["macro_f1", "rmse"]
    lower: float
    upper: float
    resamples: int = Field(ge=1)
    sample_rows: int = Field(ge=1)
    method: str


class ClassMetric(DetailModel):
    label: str
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1: float = Field(ge=0, le=1)
    support: int = Field(ge=0)


class ProbabilityCurve(DetailModel):
    label: str
    roc_auc: float = Field(ge=0, le=1)
    average_precision: float = Field(ge=0, le=1)
    roc: list[tuple[float, float]] = Field(max_length=151)
    precision_recall: list[tuple[float, float]] = Field(max_length=151)


class CalibrationBin(DetailModel):
    predicted_probability: float = Field(ge=0, le=1)
    observed_frequency: float = Field(ge=0, le=1)
    count: int = Field(ge=1)


class ThresholdMetric(DetailModel):
    threshold: float = Field(ge=0, le=1)
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1: float = Field(ge=0, le=1)
    specificity: float = Field(ge=0, le=1)
    predicted_positive: int = Field(ge=0)


class ErrorSample(DetailModel):
    row: int = Field(ge=2)
    actual: float | str
    predicted: float | str
    confidence: float | None = Field(default=None, ge=0, le=1)
    absolute_error: float | None = Field(default=None, ge=0)


class HistogramBin(DetailModel):
    left: float
    right: float
    count: int = Field(ge=0)


class FeatureInfluence(DetailModel):
    feature: str
    importance: float
    std: float = Field(ge=0)


class ImportanceResult(DetailModel):
    entries: list[FeatureInfluence] = Field(max_length=20)
    sample_rows: int = Field(ge=1)
    repeats: int = Field(ge=1)
    total_features: int = Field(ge=1)
    evaluated_features: int = Field(ge=0)
    elapsed_seconds: float = Field(ge=0)
    notes: list[str]


class EvaluationDetails(DetailModel):
    version: Literal[1] = 1
    generated_at: str
    estimator: str
    estimator_parameters: dict[str, float | int | str | bool | None]
    data: DataSummary
    train_metrics: dict[str, float]
    baseline_test_metrics: dict[str, float]
    interval: MetricInterval
    class_metrics: list[ClassMetric] = Field(default_factory=list, max_length=100)
    probability_metrics: dict[str, float] = Field(default_factory=dict)
    curves: list[ProbabilityCurve] = Field(default_factory=list, max_length=10)
    positive_class: str | None = None
    calibration: list[CalibrationBin] = Field(default_factory=list, max_length=10)
    thresholds: list[ThresholdMetric] = Field(default_factory=list, max_length=5)
    normalized_confusion: list[list[float]] = Field(default_factory=list)
    regression_statistics: dict[str, float] = Field(default_factory=dict)
    residual_histogram: list[HistogramBin] = Field(default_factory=list, max_length=20)
    error_samples: list[ErrorSample] = Field(default_factory=list, max_length=10)
    feature_importance: ImportanceResult
    notes: list[str]
    elapsed_seconds: float = Field(ge=0)


def metrics(task, actual, predicted):
    if task == "classification":
        return {
            "accuracy": float(accuracy_score(actual, predicted)),
            "macro_precision": float(
                precision_score(actual, predicted, average="macro", zero_division=0)
            ),
            "macro_recall": float(
                recall_score(actual, predicted, average="macro", zero_division=0)
            ),
            "macro_f1": float(
                f1_score(actual, predicted, average="macro", zero_division=0)
            ),
        }
    return {
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mae": float(mean_absolute_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
    }


def bootstrap_interval(task, actual, predicted, *, resamples=200):
    """Percentile interval conditional on this fitted model and test sample."""
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    rng = np.random.default_rng(42)
    # Resample the complete test set; retain each class's observed support.
    groups = (
        [np.flatnonzero(actual == label) for label in np.unique(actual)]
        if task == "classification"
        else None
    )
    estimates = []
    for _ in range(resamples):
        if groups is not None:
            indices = np.concatenate(
                [rng.choice(group, len(group), replace=True) for group in groups]
            )
        else:
            indices = rng.integers(0, len(actual), len(actual))
        value = (
            f1_score(
                actual[indices], predicted[indices], average="macro", zero_division=0
            )
            if task == "classification"
            else np.sqrt(mean_squared_error(actual[indices], predicted[indices]))
        )
        estimates.append(float(value))
    return {
        "metric": "macro_f1" if task == "classification" else "rmse",
        "lower": float(np.percentile(estimates, 2.5)),
        "upper": float(np.percentile(estimates, 97.5)),
        "resamples": resamples,
        "sample_rows": len(indices),
        "method": "95% percentile bootstrap; stratified by true class"
        if groups is not None
        else "95% percentile bootstrap",
    }


def permutation_diagnostics(model, X, y, task, *, max_seconds=12):
    rng = np.random.default_rng(42)
    indices = rng.choice(len(X), min(300, len(X)), replace=False)
    sample, actual = X.iloc[indices].copy(), y.iloc[indices]

    def score(frame):
        predicted = model.predict(frame)
        return (
            float(
                f1_score(
                    actual,
                    predicted,
                    labels=model.classes_,
                    average="macro",
                    zero_division=0,
                )
            )
            if task == "classification"
            else float(np.sqrt(mean_squared_error(actual, predicted)))
        )

    started = time.monotonic()
    baseline = score(sample)
    entries, notes = [], []
    # Deterministic, explicitly disclosed coverage; no test-driven feature selection.
    candidates = list(X.columns)[:20]
    for feature in candidates:
        if entries and time.monotonic() - started > max_seconds:
            notes.append(
                "Stopped after the 12-second diagnostic budget; an active feature finishes first."
            )
            break
        values = []
        for _ in range(3):
            shuffled = sample.copy()
            shuffled[feature] = rng.permutation(sample[feature].to_numpy())
            changed = score(shuffled)
            values.append(
                baseline - changed if task == "classification" else changed - baseline
            )
        entries.append(
            {
                "feature": feature,
                "importance": float(np.mean(values)),
                "std": float(np.std(values)),
            }
        )
    notes.extend(
        [
            "Post-selection permutation importance on at most 300 held-out rows, with 3 shuffles per feature.",
            "Positive values mean shuffling worsened macro F1 (classification) or RMSE (regression). Negative values are retained.",
            "Correlated features can share or obscure importance. These values are not causal effects.",
            f"Evaluated {len(entries)} of {X.shape[1]} features, considering the first 20 selected columns in their configured order.",
        ]
    )
    return {
        "entries": sorted(entries, key=lambda row: -row["importance"]),
        "sample_rows": len(sample),
        "repeats": 3,
        "total_features": X.shape[1],
        "evaluated_features": len(entries),
        "elapsed_seconds": time.monotonic() - started,
        "notes": notes,
    }


def short_curve(x, y):
    indices = np.unique(np.linspace(0, len(x) - 1, min(150, len(x))).astype(int))
    return [(float(x[i]), float(y[i])) for i in indices]


def build_details(model, frame, config, schema):
    """Reconstruct the original split; never fit or mutate the winning model."""
    from .engine import prepare_features

    started = time.monotonic()
    task, target = config["task"], config["target"]
    usable = frame.dropna(subset=[target])
    if config.get("retention"):
        from .retention import historical

        usable, train_idx, test_idx, _ = historical(frame, config)
    X = prepare_features(usable, schema)
    y = (
        usable[target].astype(str)
        if task == "classification"
        else usable[target].astype(float)
    )
    if config.get("retention"):
        X_train, X_test, y_train, y_test = (
            X.loc[train_idx],
            X.loc[test_idx],
            y.loc[train_idx],
            y.loc[test_idx],
        )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=config.get("test_fraction", 0.2),
            random_state=config.get("seed", 42),
            stratify=y if task == "classification" else None,
        )
    train_prediction, prediction = model.predict(X_train), model.predict(X_test)
    train_metrics = metrics(task, y_train, train_prediction)
    # Reference estimator uses identical train/test rows and feature pipeline input.
    baseline = (
        DummyClassifier(strategy="prior")
        if task == "classification"
        else DummyRegressor(strategy="mean")
    )
    baseline.fit(np.zeros((len(y_train), 1)), y_train)
    baseline_metrics = metrics(
        task, y_test, baseline.predict(np.zeros((len(y_test), 1)))
    )
    row_hashes = pd.util.hash_pandas_object(
        usable[config["features"] + [target]], index=False
    )
    overlap = int(
        row_hashes.loc[X_test.index].isin(set(row_hashes.loc[X_train.index])).sum()
    )
    data = {
        "input_rows": len(frame),
        "usable_rows": len(usable),
        "dropped_targets": int(frame[target].isna().sum()),
        "duplicate_rows": int(row_hashes.duplicated().sum()),
        "overlapping_test_rows": overlap,
        "features": [
            {
                "name": column["name"],
                "type": column["type"],
                "missing": int(frame[column["name"]].isna().sum()),
                "missing_percent": float(frame[column["name"]].isna().mean() * 100),
                "unique": int(frame[column["name"]].nunique()),
            }
            for column in schema
        ],
    }
    details = {
        "version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "estimator": type(model["model"]).__name__,
        "estimator_parameters": model["model"].get_params(),
        "data": data,
        "train_metrics": train_metrics,
        "baseline_test_metrics": baseline_metrics,
        "interval": bootstrap_interval(task, y_test, prediction),
        "feature_importance": permutation_diagnostics(model, X_test, y_test, task),
        "notes": [
            "All diagnostic test-set inspection happens after cross-validation selected the winner. No thresholds or features are selected using these diagnostics.",
            "Training scores are in-sample and optimistic. A train–test gap can reflect overfitting, distribution differences, or sampling variation; it is not proof on its own.",
            "Bootstrap intervals describe test-sample variation for a fixed fitted model. They omit training/search uncertainty and are not prediction intervals for individual rows.",
            "If these diagnostics inform changes to features, parameters, or thresholds, use a fresh holdout for the next final evaluation.",
        ],
    }
    actual = np.asarray(y_test)
    if task == "classification":
        classes = [str(value) for value in model.classes_]
        probability = model.predict_proba(X_test)
        precision, recall, f1, support = precision_recall_fscore_support(
            y_test, prediction, labels=classes, zero_division=0
        )
        details["class_metrics"] = [
            {
                "label": label,
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
                "support": int(s),
            }
            for label, p, r, f, s in zip(classes, precision, recall, f1, support)
        ]
        details["probability_metrics"] = {
            "log_loss": float(log_loss(y_test, probability, labels=classes)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, prediction)),
            "weighted_f1": float(
                f1_score(y_test, prediction, average="weighted", zero_division=0)
            ),
        }
        data["class_distribution"] = {
            label: {
                "all": int((y == label).sum()),
                "train": int((y_train == label).sum()),
                "test": int((y_test == label).sum()),
            }
            for label in classes
        }
        from sklearn.metrics import confusion_matrix

        matrix = confusion_matrix(y_test, prediction, labels=classes)
        details["normalized_confusion"] = (
            matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        ).tolist()
        curves = []
        positions = (
            [positive_index(config, classes)]
            if len(classes) == 2
            else list(range(min(10, len(classes))))
        )
        for index in positions:
            binary = (actual == classes[index]).astype(int)
            if len(np.unique(binary)) < 2:
                continue
            fpr, tpr, _ = roc_curve(binary, probability[:, index])
            pr_precision, pr_recall, _ = precision_recall_curve(
                binary, probability[:, index]
            )
            curves.append(
                {
                    "label": classes[index],
                    "roc_auc": float(roc_auc_score(binary, probability[:, index])),
                    "average_precision": float(
                        average_precision_score(binary, probability[:, index])
                    ),
                    "roc": short_curve(fpr, tpr),
                    "precision_recall": short_curve(pr_recall, pr_precision),
                }
            )
        details["curves"] = curves
        if len(classes) == 2:
            index = positions[0]
            details["positive_class"] = classes[index]
            binary = (actual == classes[index]).astype(int)
            positive_probability = probability[:, index]
            details["probability_metrics"]["brier_score"] = float(
                np.mean((positive_probability - binary) ** 2)
            )
            calibration = []
            bucket = np.minimum((positive_probability * 10).astype(int), 9)
            for bin_id in range(10):
                mask = bucket == bin_id
                if mask.any():
                    calibration.append(
                        {
                            "predicted_probability": float(
                                positive_probability[mask].mean()
                            ),
                            "observed_frequency": float(binary[mask].mean()),
                            "count": int(mask.sum()),
                        }
                    )
            details["calibration"] = calibration
            thresholds = []
            for threshold in (0.1, 0.25, 0.5, 0.75, 0.9):
                positive = positive_probability >= threshold
                negatives = binary == 0
                thresholds.append(
                    {
                        "threshold": threshold,
                        "precision": float(
                            precision_score(binary, positive, zero_division=0)
                        ),
                        "recall": float(
                            recall_score(binary, positive, zero_division=0)
                        ),
                        "f1": float(f1_score(binary, positive, zero_division=0)),
                        "specificity": float(
                            (~positive & negatives).sum() / max(1, negatives.sum())
                        ),
                        "predicted_positive": int(positive.sum()),
                    }
                )
            details["thresholds"] = thresholds
            details["notes"].append(
                f"Binary probability curves use {classes[index]!r} as the positive outcome. Threshold rows are descriptive; serving retains the estimator's original predict() behavior."
            )
        elif len(classes) > 10:
            details["notes"].append(
                "One-vs-rest curves show the first 10 saved class labels; the per-class metrics table includes every class."
            )
        wrong = np.flatnonzero(actual != prediction)
        confidence = probability.max(axis=1)
        wrong = sorted(wrong, key=lambda index: -confidence[index])[:10]
        details["error_samples"] = [
            {
                "row": int(X_test.index[i]) + 2,
                "actual": str(actual[i]),
                "predicted": str(prediction[i]),
                "confidence": float(confidence[i]),
            }
            for i in wrong
        ]
    else:
        errors = actual - prediction
        absolute = np.abs(errors)
        details["regression_statistics"] = {
            "median_absolute_error": float(median_absolute_error(y_test, prediction)),
            "p90_absolute_error": float(np.percentile(absolute, 90)),
            "max_absolute_error": float(absolute.max()),
            "mean_residual": float(errors.mean()),
            "residual_std": float(errors.std()),
            "explained_variance": float(explained_variance_score(y_test, prediction)),
        }
        counts, edges = np.histogram(
            errors, bins=min(20, max(5, int(np.sqrt(len(errors)))))
        )
        details["residual_histogram"] = [
            {"left": float(edges[i]), "right": float(edges[i + 1]), "count": int(count)}
            for i, count in enumerate(counts)
        ]
        quantiles = usable[target].quantile([0, 0.25, 0.5, 0.75, 1])
        data["target_statistics"] = {
            "minimum": float(quantiles.iloc[0]),
            "q25": float(quantiles.iloc[1]),
            "median": float(quantiles.iloc[2]),
            "q75": float(quantiles.iloc[3]),
            "maximum": float(quantiles.iloc[4]),
        }
        worst = np.argsort(-absolute)[:10]
        details["error_samples"] = [
            {
                "row": int(X_test.index[i]) + 2,
                "actual": float(actual[i]),
                "predicted": float(prediction[i]),
                "absolute_error": float(absolute[i]),
            }
            for i in worst
        ]
    if len(y_test) < 100:
        details["notes"].append(
            f"Only {len(y_test)} test rows were available. Metrics and curves can be unstable on small samples."
        )
    if overlap:
        details["notes"].append(
            f"{overlap} test rows duplicate selected-feature and target values in training; repeated rows can inflate evaluation scores."
        )
    details["elapsed_seconds"] = time.monotonic() - started
    return EvaluationDetails.model_validate(details).model_dump(mode="json")
