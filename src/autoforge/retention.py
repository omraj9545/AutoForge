"""Dated renewal cohorts, capacity-based model selection and review queues."""

from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field


class RenewalSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Literal[1] = 1
    account: str
    snapshot: str
    renewal: str
    usage_change: str
    positive: str
    complete_through: date
    capacity: int = Field(default=15, ge=1, le=50000)


def shortlist(scores, capacity, ids=None):
    """Order descending scores, breaking ties by account ID or original order."""
    order = pd.DataFrame(
        {"score": scores, "tie": ids if ids is not None else range(len(scores))}
    )
    return order.sort_values(["score", "tie"], ascending=[False, True]).index[:capacity]


def events(frame, settings, review=None):
    account, snapshot, renewal, usage = (
        settings[k] for k in ("account", "snapshot", "renewal", "usage_change")
    )
    columns = [account, snapshot, renewal, usage]
    if len(set(columns)) != 4 or not set(columns) <= set(frame):
        raise ValueError(
            "Map four distinct account, snapshot, renewal and usage-change columns."
        )
    rows = frame.copy()
    rows[account] = rows[account].astype("string").str.strip()
    if rows[account].isna().any() or rows[account].eq("").any():
        raise ValueError("Account identifiers must be present.")
    for col in (snapshot, renewal):
        rows[col] = pd.to_datetime(rows[col], format="%Y-%m-%d", errors="coerce")
        if rows[col].isna().any():
            raise ValueError(f"{col} must contain dates in YYYY-MM-DD format.")
    month = rows[renewal].dt.to_period("M")
    if review is None:
        cutoff = pd.Timestamp(settings["complete_through"])
        rows = rows[
            (month.dt.end_time.dt.normalize() <= cutoff)
            & (rows[snapshot] < month.dt.start_time)
        ]
    else:
        day = pd.Timestamp(review)
        rows = rows[(rows[snapshot] <= day) & (month == day.to_period("M") + 1)]
    if rows.duplicated([account, renewal, snapshot]).any():
        raise ValueError("Duplicate account, renewal and snapshot dates are ambiguous.")
    rows = rows.sort_values(snapshot).drop_duplicates([account, renewal], keep="last")
    if (
        pd.DataFrame({"id": rows[account], "month": rows[renewal].dt.to_period("M")})
        .duplicated()
        .any()
    ):
        raise ValueError("An account has multiple renewal dates in one month.")
    rows[usage] = pd.to_numeric(rows[usage], errors="raise")
    if not np.isfinite(rows[usage].astype(float)).all():
        raise ValueError(
            "Eligible records need a finite numeric usage change for comparison."
        )
    return rows


def historical(frame, config):
    s = config["retention"]
    target = config["target"]
    reserved = {s["account"], s["snapshot"], s["renewal"]}
    if (
        config["task"] != "classification"
        or reserved.intersection(config["features"])
        or target in reserved | {s["usage_change"]}
    ):
        raise ValueError(
            "Choose binary renewal classification and exclude identifiers, dates and outcome from predictors."
        )
    rows = events(frame, s)
    if target not in rows or rows[target].isna().any():
        raise ValueError("Eligible completed renewals require observed outcomes.")
    labels = rows[target].astype(str)
    if labels.nunique() != 2 or s["positive"] not in set(labels):
        raise ValueError("Map the non-renewal label from a binary outcome.")
    months = rows[s["renewal"]].dt.to_period("M")
    periods = sorted(months.unique())
    if len(periods) < 5:
        raise ValueError(
            "Provide at least five fully observed renewal months for three validation folds and a final backtest."
        )
    train = rows.loc[months < periods[-1]].index
    test = rows.loc[months == periods[-1]].index
    folds = []
    for period in periods[-4:-1]:
        prior = np.flatnonzero(months.loc[train] < period)
        valid = np.flatnonzero(months.loc[train] == period)
        if labels.loc[train[prior]].nunique() != 2:
            raise ValueError(
                f"Training before {period} requires both renewal outcomes."
            )
        folds.append((prior, valid))
    return rows, train, test, folds


def precision_scorer(rows, settings):
    def score(model, features, actual):
        prob = model.predict_proba(features)[
            :, list(model.classes_).index(settings["positive"])
        ]
        ids = rows.loc[features.index, settings["account"]].to_numpy()
        chosen = shortlist(prob, settings["capacity"], ids)
        return float((actual.iloc[chosen] == settings["positive"]).mean())

    return score


def backtest(rows, config, model, X, folds, train):
    s = config["retention"]
    cohort = rows.loc[X.index]
    positive = cohort[config["target"]].astype(str).eq(s["positive"]).to_numpy()
    size, total = min(s["capacity"], len(X)), int(positive.sum())
    ids = cohort[s["account"]].to_numpy()
    risk = model.predict_proba(X)[:, list(model.classes_).index(s["positive"])]
    scores = {}
    for name, order in [
        ("Selected model", risk),
        ("Usage decline", -cohort[s["usage_change"]].to_numpy()),
    ]:
        scores[name] = int(positive[shortlist(order, size, ids)].sum())
    scores["Random (expected)"] = size * total / len(X)
    return {
        "month": str(cohort[s["renewal"]].iloc[0].to_period("M")),
        "eligible": len(X),
        "nonrenewals": total,
        "reviewed": size,
        "folds": [
            {
                "month": str(rows.loc[train[v[0]], s["renewal"]].to_period("M")),
                "train": len(t),
                "validation": len(v),
            }
            for t, v in folds
        ],
        "benchmarks": [
            {
                "name": name,
                "identified": hits,
                "precision": hits / size,
                "recall": hits / total if total else None,
                "lift": hits / size / (total / len(X)) if total else None,
            }
            for name, hits in scores.items()
        ],
    }
