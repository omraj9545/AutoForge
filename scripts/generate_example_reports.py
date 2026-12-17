"""Create synthetic portfolio examples in an isolated local QA workspace.

These short verification runs exercise the local worker without sending data to Google.
"""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from autoforge.api import create_app
from autoforge.worker import run_job

project = Path(__file__).resolve().parents[1]
root = project / "data" / "report-preview"
reports = root / "reports"
reports.mkdir(parents=True, exist_ok=True)
with TestClient(create_app(root, start_worker=False)) as client:
    examples = []
    for sample, task, title in [
        (
            "customer-churn.csv",
            "classification",
            "Customer churn · detailed evaluation",
        ),
        (
            "house-prices.csv",
            "regression",
            "House prices · detailed evaluation",
        ),
        (
            "product-segments.csv",
            "classification",
            "Product segments · per-class evaluation",
        ),
    ]:
        uploaded = client.post(
            "/api/v1/datasets",
            files={"file": (sample, (project / "samples" / sample).read_bytes())},
        )
        uploaded.raise_for_status()
        dataset = uploaded.json()
        columns = dataset["profile"]["columns"]
        response = client.post(
            "/api/v1/experiments",
            json={
                "dataset_id": dataset["id"],
                "name": title,
                "target": columns[-1]["name"],
                "features": [c["name"] for c in columns[:-1]],
                "task": task,
                "execution": "local",
                "budget_minutes": 5,
            },
        )
        response.raise_for_status()
        experiment = response.json()
        identity = experiment["id"]
        run_job(client.app.state.store, client.app.state.store.claim(), trial_limit=4)
        detail = client.get(f"/api/v1/experiments/{identity}").json()
        if detail["status"] != "completed":
            raise RuntimeError(detail["error"])
        report = client.get(f"/api/v1/experiments/{identity}/report")
        report.raise_for_status()
        destination = reports / (sample.removesuffix(".csv") + "-evaluation.html")
        destination.write_text(report.text, encoding="utf-8")
        examples.append({"id": identity, "name": title, "report": str(destination)})
    (root / "examples.json").write_text(
        json.dumps(examples, indent=2), encoding="utf-8"
    )
    print(json.dumps({"workspace": str(root), "examples": examples}, indent=2))
