from __future__ import annotations

import csv
import io

import numpy as np
import pandas as pd

MAX_UPLOAD = 20 * 1024 * 1024


def parse_csv(content: bytes, *, min_rows=50, id_column=None) -> pd.DataFrame:
    if len(content) > MAX_UPLOAD:
        raise ValueError("CSV exceeds the 20 MB upload limit.")
    try:
        text = content.decode("utf-8-sig")
        rows = csv.reader(io.StringIO(text), strict=True)
        headers = next(rows)
        if not headers or any(not h.strip() for h in headers):
            raise ValueError("Every column must have a non-empty header.")
        if len(headers) != len(set(headers)):
            raise ValueError("CSV headers must be unique.")
        if len(headers) > 100:
            raise ValueError("CSV exceeds the 100-column limit.")
        count = 0
        for row in rows:
            if not row:
                continue
            if len(row) != len(headers):
                raise ValueError(f"CSV row {count + 2} does not match its headers.")
            count += 1
            if count > 50_000:
                raise ValueError("CSV exceeds the 50,000-row limit.")
        if count < min_rows:
            raise ValueError(f"Upload at least {min_rows} rows.")
        frame = pd.read_csv(
            io.StringIO(text), converters={id_column: str} if id_column else None
        )
    except (UnicodeError, csv.Error, pd.errors.ParserError, StopIteration) as exc:
        raise ValueError("Upload a valid UTF-8 CSV with a header row.") from exc
    if frame.select_dtypes(include="number").isin([np.inf, -np.inf]).any().any():
        raise ValueError("Numeric columns must not contain infinite values.")
    return frame


def infer_task(series: pd.Series) -> str:
    values = series.dropna()
    if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
        return "classification"
    if len(values) and (values % 1 == 0).all() and values.nunique() <= 20:
        return "classification"
    return "regression"


def profile(frame: pd.DataFrame) -> dict:
    columns = []
    for name in frame.columns:
        series = frame[name]
        values = series.dropna()
        numeric = pd.api.types.is_numeric_dtype(
            series
        ) and not pd.api.types.is_bool_dtype(series)
        flags = []
        if name.lower() in {"id", "index", "uuid"} or name.lower().endswith("_id"):
            flags.append("Potential identifier")
        elif len(values) and series.nunique() == len(values):
            flags.append("Unique values; review for identifiers")
        if not numeric and len(values):
            sample = values.astype(str).head(100)
            if sample.str.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}").mean() > 0.8:
                flags.append("Date column; exclude for this release")
            elif (
                sample.str.len().mean() > 60 or sample.str.contains(r"\s").mean() > 0.7
            ):
                flags.append("Possible free text; exclude for this release")
        if len(values) == 0:
            flags.append("Entirely missing")
        if series.nunique() == 1:
            flags.append("Constant feature")
        distribution = series.value_counts(dropna=True).head(20)
        columns.append(
            {
                "name": name,
                "type": "number" if numeric else "category",
                "missing": int(series.isna().sum()),
                "unique": int(series.nunique()),
                "flags": flags,
                "suggested_task": infer_task(series),
                "distribution": [
                    {"value": str(k), "count": int(v)} for k, v in distribution.items()
                ],
                "summary": {
                    "min": float(values.min()),
                    "max": float(values.max()),
                    "mean": float(values.mean()),
                }
                if numeric and len(values)
                else None,
            }
        )
    preview = (
        frame.head(8)
        .astype(object)
        .where(pd.notna(frame.head(8)), None)
        .to_dict("records")
    )
    return {
        "rows": len(frame),
        "columns": columns,
        "preview": preview,
        "missing": int(frame.isna().sum().sum()),
    }


def validate_config(
    frame: pd.DataFrame,
    target: str,
    features: list[str],
    task: str,
    *,
    chronological=False,
) -> int:
    if target not in frame:
        raise ValueError("Choose a target column from this dataset.")
    if not features or len(features) != len(set(features)):
        raise ValueError("Select at least one unique feature column.")
    if target in features or any(feature not in frame for feature in features):
        raise ValueError("Features must exist and must not include the target.")
    usable = frame.dropna(subset=[target])
    if len(usable) < 50:
        raise ValueError("At least 50 rows with a non-missing target are required.")
    y = usable[target]
    if y.nunique() < 2:
        raise ValueError("The target must contain at least two distinct values.")
    if task == "regression" and (
        not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y)
    ):
        raise ValueError("Regression requires a numeric target.")
    if task == "classification" and not chronological:
        if y.nunique() > 100:
            raise ValueError(
                "Classification supports at most 100 classes. Check the target and task."
            )
        if y.value_counts().min() < 10:
            raise ValueError(
                "Every class needs at least 10 examples for stratified evaluation."
            )
    if usable[features].notna().sum().sum() == 0:
        raise ValueError("The selected features are entirely missing.")
    return len(frame) - len(usable)
