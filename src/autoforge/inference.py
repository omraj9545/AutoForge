from __future__ import annotations

import math
import numbers

import pandas as pd

from .engine import prepare_features


def predict(model, result: dict, records: list[dict]) -> dict:
    expected = {c["name"] for c in result["schema"]}
    for index, record in enumerate(records):
        if set(record) != expected:
            missing, extra = expected - set(record), set(record) - expected
            raise ValueError(
                f"Record {index + 1}: missing columns {sorted(missing)}; unexpected columns {sorted(extra)}."
            )
        for column in result["schema"]:
            value = record[column["name"]]
            if value is None:
                continue
            if column["type"] == "number":
                if (
                    isinstance(value, bool)
                    or not isinstance(value, numbers.Real)
                    or not math.isfinite(value)
                ):
                    raise ValueError(
                        f"Record {index + 1}: {column['name']} must be a finite number or null."
                    )
            elif not isinstance(value, (str, bool, int, float)) or (
                isinstance(value, float) and not math.isfinite(value)
            ):
                raise ValueError(
                    f"Record {index + 1}: {column['name']} must be a scalar category or null."
                )
    frame = prepare_features(pd.DataFrame(records), result["schema"])
    predictions = model.predict(frame).tolist()
    if result["task"] == "regression" and not all(
        math.isfinite(value) for value in predictions
    ):
        raise ValueError(
            "The model could not produce finite predictions for these feature values."
        )
    output = {"model_id": result["experiment_id"], "predictions": predictions}
    if result["task"] == "classification":
        output["classes"] = result["classes"]
        probabilities = model.predict_proba(frame).tolist()
        if any(not math.isfinite(value) for row in probabilities for value in row):
            raise ValueError("The model could not produce finite class probabilities.")
        output["probabilities"] = probabilities
    return output
