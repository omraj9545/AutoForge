"""Create a capacity-limited review queue using a completed AutoForge classifier."""

import argparse
import json
import math
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

import pandas as pd

from autoforge.retention import shortlist


def rank_accounts(frame, result, positive, capacity, id_column, score):
    if result["task"] != "classification" or positive not in result["classes"]:
        raise ValueError("Choose a classification model and one of its class labels.")
    if frame.empty or capacity < 1:
        raise ValueError("Provide at least one input record and a positive capacity.")
    schema = result["schema"]
    required = {col["name"] for col in schema} | {id_column}
    if missing := required - set(frame):
        raise ValueError(f"Missing input columns: {sorted(missing)}")
    ids = frame[id_column].astype("string").str.strip()
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError("Each account needs a unique, nonblank identifier.")
    if id_column in {"rank", "risk_score"}:
        raise ValueError("Use an identifier column other than rank or risk_score.")
    features = frame[[col["name"] for col in schema]].copy()
    for col in schema:
        if col["type"] == "number":
            values = pd.to_numeric(features[col["name"]], errors="raise")
            if not values.dropna().map(math.isfinite).all():
                raise ValueError(f"Nonfinite value in {col['name']}.")
            features[col["name"]] = values
    scores = []
    for start in range(0, len(frame), 1000):
        batch = features.iloc[start : start + 1000]
        records = json.loads(batch.to_json(orient="records", double_precision=15))
        response = score(records)
        index = response["classes"].index(positive)
        scores.extend(row[index] for row in response["probabilities"])
    queue = pd.DataFrame({id_column: ids, "risk_score": scores})
    queue = queue.iloc[shortlist(scores, capacity)]
    queue.insert(0, "rank", range(1, len(queue) + 1))
    return queue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_id")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--id-column", required=True)
    parser.add_argument("--positive-class", default="yes")
    parser.add_argument("--capacity", type=int, required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}/api/v1"
    model = quote(args.model_id, safe="")

    def request(path, payload=None):
        body = (
            None if payload is None else json.dumps(payload, allow_nan=False).encode()
        )
        req = Request(
            base + path, data=body, headers={"Content-Type": "application/json"}
        )
        with urlopen(req, timeout=120) as response:
            return json.load(response)

    try:
        run = request(f"/experiments/{model}")
        if run["status"] != "completed":
            raise ValueError("Select a completed experiment.")
        frame = pd.read_csv(
            args.csv, dtype="string", keep_default_na=False, na_values=[""]
        )
        queue = rank_accounts(
            frame,
            run["result"],
            args.positive_class,
            args.capacity,
            args.id_column,
            lambda rows: request(f"/models/{model}/predict", {"records": rows}),
        )
        with args.output.open("x", encoding="utf-8", newline="") as output:
            queue.to_csv(output, index=False)
    except HTTPError as error:
        parser.exit(1, f"AutoForge returned {error.code}: {error.read().decode()}\n")
    except (ValueError, OSError, URLError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Ranked {len(frame)} records. Wrote {len(queue)} to {args.output}.")


if __name__ == "__main__":
    main()
