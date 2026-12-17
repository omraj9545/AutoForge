from __future__ import annotations

import os

# Bound native BLAS threads before importing numerical libraries in training subprocesses.
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "2")

import time
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import skops.io as sio
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .common import (
    canonical,
    digest,
    positive_index,
    rank_candidates,
    read_json,
    versions,
    write_json,
)
from .datasets import parse_csv, validate_config
from .retention import backtest, historical, precision_scorer
from .schemas import TrainingResult

FAMILIES = ("linear", "random_forest", "extra_trees", "gradient_boosting")


def feature_schema(frame: pd.DataFrame, features: list[str]) -> list[dict]:
    return [
        {
            "name": name,
            "type": "number"
            if pd.api.types.is_numeric_dtype(frame[name])
            and not pd.api.types.is_bool_dtype(frame[name])
            else "category",
        }
        for name in features
    ]


def prepare_features(frame: pd.DataFrame, schema: list[dict]) -> pd.DataFrame:
    result = pd.DataFrame(index=frame.index)
    for col in schema:
        values = frame[col["name"]]
        if col["type"] == "number":
            result[col["name"]] = pd.to_numeric(values).astype(float)
        else:
            result[col["name"]] = values.map(
                lambda value: str(value) if pd.notna(value) else np.nan
            )
    return result


def estimator(task: str, family: str, params: dict):
    classification = task == "classification"
    if family == "baseline":
        return (
            DummyClassifier(strategy="prior")
            if classification
            else DummyRegressor(strategy="mean")
        )
    if family == "linear":
        return (
            LogisticRegression(max_iter=1500, random_state=42, **params)
            if classification
            else Ridge(solver="lsqr", **params)
        )
    if family == "random_forest":
        cls = RandomForestClassifier if classification else RandomForestRegressor
        return cls(n_jobs=2, random_state=42, **params)
    if family == "extra_trees":
        cls = ExtraTreesClassifier if classification else ExtraTreesRegressor
        return cls(n_jobs=2, random_state=42, **params)
    cls = GradientBoostingClassifier if classification else GradientBoostingRegressor
    return cls(random_state=42, **params)


def pipeline(task: str, family: str, params: dict, schema: list[dict]) -> Pipeline:
    numeric = [c["name"] for c in schema if c["type"] == "number"]
    categorical = [c["name"] for c in schema if c["type"] == "category"]
    number_steps = [
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True))
    ]
    if family == "linear":
        number_steps.append(("scale", StandardScaler()))
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline(number_steps), numeric))
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy="constant",
                                fill_value="__MISSING__",
                                keep_empty_features=True,
                            ),
                        ),
                        (
                            "encode",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                max_categories=32,
                                sparse_output=True,
                            ),
                        ),
                    ]
                ),
                categorical,
            )
        )
    return Pipeline(
        [
            ("preprocess", ColumnTransformer(transformers, sparse_threshold=1.0)),
            ("model", estimator(task, family, params)),
        ]
    )


def sample_parameters(trial: optuna.Trial, family: str, task: str) -> dict:
    if family == "linear":
        return (
            {
                "C": trial.suggest_float("C", 0.001, 100, log=True),
                "class_weight": trial.suggest_categorical(
                    "class_weight", [None, "balanced"]
                ),
            }
            if task == "classification"
            else {"alpha": trial.suggest_float("alpha", 0.001, 100, log=True)}
        )
    if family in ("random_forest", "extra_trees"):
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 200, step=50),
            "max_depth": trial.suggest_categorical("max_depth", [None, 5, 10, 20]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
            "max_features": trial.suggest_categorical(
                "max_features", ["sqrt", 0.7, 1.0]
            ),
        }
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 150, step=50),
        "max_depth": trial.suggest_int("max_depth", 1, 4),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
    }


def evaluate(task, family, params, schema, X, y, cv, number, scoring=None):
    started = time.monotonic()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            validation = cross_validate(
                pipeline(task, family, params, schema),
                X,
                y,
                cv=cv,
                scoring=scoring or "f1_macro"
                if task == "classification"
                else "neg_root_mean_squared_error",
                n_jobs=1,
                error_score="raise",
                return_train_score=True,
            )
        scores = validation["test_score"]
        train_scores = validation["train_score"]
        if task == "regression":
            scores = -scores
            train_scores = -train_scores
        return {
            "family": family,
            "number": number,
            "parameters": params,
            "status": "completed",
            "cv_mean": float(np.mean(scores)),
            "cv_std": float(np.std(scores)),
            "fit_seconds": float(np.sum(validation["fit_time"])),
            "trial_seconds": time.monotonic() - started,
            "error": None,
            "cv_scores": scores.tolist(),
            "train_cv_scores": train_scores.tolist(),
        }
    except Exception as exc:  # noqa: BLE001 - Isolate estimator failures and continue the search.
        return {
            "family": family,
            "number": number,
            "parameters": params,
            "status": "failed",
            "cv_mean": None,
            "cv_std": None,
            "fit_seconds": None,
            "trial_seconds": time.monotonic() - started,
            "error": f"{type(exc).__name__}: {str(exc)[:500]}",
        }


def train(
    work: Path, *, trial_limit: int | None = None, checkpoint_dir: Path | None = None
) -> dict:
    """Shared training entrypoint. trial_limit is only used by the verification suite."""
    manifest = read_json(work / "manifest.json")
    config = read_json(work / "config.json")
    if (
        digest((work / "dataset.csv").read_bytes()) != manifest["dataset_sha256"]
        or digest(canonical(config).encode()) != manifest["config_sha256"]
    ):
        raise ValueError("Dataset/configuration checksum mismatch.")
    if manifest["versions"] != versions():
        raise ValueError(
            "Training environment differs from the experiment's locked versions."
        )
    frame = parse_csv(
        (work / "dataset.csv").read_bytes(),
        id_column=config.get("retention", {}).get("account"),
    )
    dropped = validate_config(
        frame,
        config["target"],
        config["features"],
        config["task"],
        chronological=bool(config.get("retention")),
    )
    usable = frame.dropna(subset=[config["target"]])
    retention = config.get("retention")
    scoring = None
    if retention:
        usable, train_idx, test_idx, folds = historical(frame, config)
        scoring = precision_scorer(usable, retention)
    schema = feature_schema(
        usable.loc[train_idx] if retention else usable, config["features"]
    )
    X = prepare_features(usable, schema)
    task = config["task"]
    y = (
        usable[config["target"]].astype(str)
        if task == "classification"
        else usable[config["target"]].astype(float)
    )
    if retention:
        X_train, X_test, y_train, y_test = (
            X.loc[train_idx],
            X.loc[test_idx],
            y.loc[train_idx],
            y.loc[test_idx],
        )
        cv = folds
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y if task == "classification" else None,
        )
        cv = (
            StratifiedKFold(3, shuffle=True, random_state=42)
            if task == "classification"
            else KFold(3, shuffle=True, random_state=42)
        )
    checkpoint_dir = checkpoint_dir or work / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_dir / "checkpoint.json"
    state = {
        "identity": manifest,
        "trials": [],
        "baseline": None,
        "elapsed": 0.0,
        "studies": {},
    }
    if checkpoint.exists():
        state = read_json(checkpoint)
        if state["identity"] != manifest:
            raise ValueError(
                "Checkpoint belongs to a different experiment or training version."
            )
    trials = state["trials"]
    started = time.monotonic()
    prior_elapsed = state["elapsed"]
    studies = {}
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for family in FAMILIES:
        study = optuna.create_study(
            direction="maximize" if task == "classification" else "minimize",
            sampler=optuna.samplers.TPESampler(seed=42),
        )
        for item in state["studies"].get(family, []):
            study.add_trial(
                optuna.trial.create_trial(
                    params=item["params"],
                    distributions={
                        key: optuna.distributions.json_to_distribution(value)
                        for key, value in item["distributions"].items()
                    },
                    value=item["value"],
                    state=optuna.trial.TrialState[item["state"]],
                )
            )
        studies[family] = study

    def progress(stage, **extra):
        elapsed = prior_elapsed + time.monotonic() - started
        data = {
            "stage": stage,
            "elapsed_seconds": elapsed,
            "completed_trials": len(trials),
            "budget_seconds": config["budget_minutes"] * 60,
            "trials": trials,
            **extra,
        }
        write_json(work / "progress.json", data)
        print(f"[{stage}] {len(trials)} trials · {elapsed:.0f}s", flush=True)

    def save():
        state["elapsed"] = prior_elapsed + time.monotonic() - started
        state["studies"] = {
            family: [
                {
                    "params": t.params,
                    "distributions": {
                        key: optuna.distributions.distribution_to_json(value)
                        for key, value in t.distributions.items()
                    },
                    "value": t.value,
                    "state": t.state.name,
                }
                for t in study.trials
                if t.state.is_finished()
            ]
            for family, study in studies.items()
        }
        write_json(checkpoint, state)

    progress("baseline")
    if state["baseline"] is None:
        state["baseline"] = evaluate(
            task,
            "baseline",
            {},
            schema,
            X_train,
            y_train,
            cv,
            0,
            **({"scoring": scoring} if scoring else {}),
        )
        save()
    budget = config["budget_minutes"] * 60
    for family in FAMILIES:
        if any(t["family"] == family for t in trials):
            continue
        if prior_elapsed + time.monotonic() - started >= budget or (
            trial_limit is not None and len(trials) >= trial_limit
        ):
            break
        progress("training", current_family=family)
        trials.append(
            evaluate(
                task,
                family,
                {},
                schema,
                X_train,
                y_train,
                cv,
                len(trials),
                **({"scoring": scoring} if scoring else {}),
            )
        )
        save()
    while prior_elapsed + time.monotonic() - started < budget and (
        trial_limit is None or len(trials) < trial_limit
    ):
        family = FAMILIES[len(trials) % len(FAMILIES)]
        study = studies[family]
        trial = study.ask()
        params = sample_parameters(trial, family, task)
        progress("tuning", current_family=family)
        record = evaluate(
            task,
            family,
            params,
            schema,
            X_train,
            y_train,
            cv,
            len(trials),
            **({"scoring": scoring} if scoring else {}),
        )
        trials.append(record)
        if record["status"] == "completed":
            study.tell(trial, record["cv_mean"])
        else:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
        save()
        if len(trials) >= 10_000:
            break
    successful = rank_candidates(trials, task)
    if not successful:
        raise ValueError(
            "No candidate model succeeded. Review the dataset and trial errors."
        )
    winner = successful[0]
    progress("finalizing", current_family=winner["family"])
    fitted = pipeline(task, winner["family"], winner["parameters"], schema)
    fitted.fit(X_train, y_train)
    predictions = fitted.predict(X_test)
    classes = None
    if task == "classification":
        classes = [str(c) for c in fitted.classes_]
        metrics = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "macro_precision": float(
                precision_score(y_test, predictions, average="macro", zero_division=0)
            ),
            "macro_recall": float(
                recall_score(y_test, predictions, average="macro", zero_division=0)
            ),
            "macro_f1": float(
                f1_score(y_test, predictions, average="macro", zero_division=0)
            ),
        }
        probability = fitted.predict_proba(X_test)
        plots = {
            "confusion_matrix": confusion_matrix(
                y_test, predictions, labels=classes
            ).tolist(),
            "labels": classes,
        }
        try:
            if y_test.nunique() < 2:
                raise ValueError("Single-class test cohort")
            if len(classes) == 2:
                index = positive_index(config, classes)
                binary = y_test == classes[index]
                metrics["roc_auc"] = float(roc_auc_score(binary, probability[:, index]))
                fpr, tpr, _ = roc_curve(binary, probability[:, index])
                plots["roc"] = [
                    {"fpr": float(x), "tpr": float(y)} for x, y in zip(fpr, tpr)
                ]
            else:
                metrics["roc_auc"] = float(
                    roc_auc_score(
                        y_test,
                        probability,
                        multi_class="ovr",
                        average="macro",
                        labels=classes,
                    )
                )
        except ValueError:
            metrics["roc_auc"] = None
    else:
        metrics = {
            "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
            "mae": float(mean_absolute_error(y_test, predictions)),
            "r2": float(r2_score(y_test, predictions)),
        }
        plots = {
            "predictions": [
                {"actual": float(a), "predicted": float(p), "residual": float(a - p)}
                for a, p in zip(y_test.iloc[:500], predictions[:500])
            ]
        }
    notes = [
        "Independent-row validation; not suitable for grouped or time-dependent data.",
        "The exported model is fitted on the training partition; test rows remain held out.",
    ]
    if retention:
        notes[0] = (
            "Renewals are evaluated by renewal month with three expanding-window validation folds."
        )
        plots["retention"] = backtest(usable, config, fitted, X_test, folds, train_idx)
        metrics["precision_at_capacity"] = plots["retention"]["benchmarks"][0][
            "precision"
        ]
    if dropped:
        notes.append(f"Dropped {dropped} rows with missing targets.")
    if any(t["status"] == "failed" for t in trials):
        notes.append("Some candidates failed; see trial history.")
    if (
        not retention
        and task == "classification"
        and y.value_counts(normalize=True).max() > 0.8
    ):
        notes.append("Target classes are imbalanced; selection uses macro F1.")
    result = {
        "experiment_id": manifest["experiment_id"],
        "task": task,
        "metric": "precision_at_capacity"
        if retention
        else "macro_f1"
        if task == "classification"
        else "rmse",
        "winner": winner,
        "baseline": state["baseline"],
        "trials": trials,
        "test_metrics": metrics,
        "plots": plots,
        "schema": schema,
        "classes": classes,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "dropped_targets": dropped,
        "warnings": notes,
        "duration_seconds": prior_elapsed + time.monotonic() - started,
        "versions": versions(),
        "config": config,
        "example": X_test.head(1)
        .astype(object)
        .where(pd.notna(X_test.head(1)), None)
        .to_dict("records")[0],
    }
    progress("diagnostics", current_family=winner["family"])
    from .evaluation import build_details

    result["details"] = build_details(fitted, frame, config, schema)
    result["duration_seconds"] = prior_elapsed + time.monotonic() - started
    result = TrainingResult.model_validate(result).model_dump(
        mode="json", by_alias=True
    )
    sio.dump(fitted, work / "model.skops")
    write_json(work / "result.json", result)
    progress("completed", current_family=winner["family"])
    return result
