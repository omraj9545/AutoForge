"""Check the Colab trainer and its frozen lock locally on synthetic data."""

import io
import json
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from autoforge.api import create_app
from autoforge.bundles import check_archive, experiment_bundle, import_results

project = Path(__file__).resolve().parents[1]
base = project / "data" / "portable-verification"
base.mkdir(parents=True, exist_ok=True)
destination = Path(tempfile.mkdtemp(dir=base))
sample = project / "samples" / "customer-churn.csv"
with TestClient(create_app(destination / "workspace", start_worker=False)) as client:
    upload = client.post(
        "/api/v1/datasets", files={"file": (sample.name, sample.read_bytes())}
    )
    upload.raise_for_status()
    dataset = upload.json()
    columns = [c["name"] for c in dataset["profile"]["columns"]]
    response = client.post(
        "/api/v1/experiments",
        json={
            "dataset_id": dataset["id"],
            "name": "Portable trainer verification",
            "target": columns[-1],
            "features": columns[:-1],
            "task": "classification",
            "execution": "local",
            "budget_minutes": 5,
        },
    )
    response.raise_for_status()
    experiment = response.json()
    store = client.app.state.store
    with zipfile.ZipFile(io.BytesIO(experiment_bundle(store, experiment))) as archive:
        check_archive(archive)
        archive.extractall(destination)
environment = dict(os.environ)
environment["UV_PYTHON_INSTALL_DIR"] = str(project / ".python")
environment["UV_CACHE_DIR"] = str(project / "data" / ".cache" / "uv")
environment["TEMP"] = environment["TMP"] = str(destination)
subprocess.run(
    ["uv", "sync", "--frozen", "--project", str(destination / "trainer"), "--no-dev"],
    check=True,
    env=environment,
)
program = "from pathlib import Path; import autoforge,sys; from autoforge.engine import train; from autoforge.bundles import results_bundle; p=Path(sys.argv[1]); assert str(p / 'trainer') in autoforge.__file__; train(p,trial_limit=8); print(results_bundle(p))"
subprocess.run(
    [
        "uv",
        "run",
        "--frozen",
        "--no-dev",
        "--project",
        str(destination / "trainer"),
        "python",
        "-c",
        program,
        str(destination),
    ],
    check=True,
    env=environment,
)
result = import_results(store, experiment, (destination / "results.zip").read_bytes())
print(
    json.dumps(
        {
            "results": str(destination / "results.zip"),
            "verification": "local isolated trainer",
            "verified_trials": len(result["trials"]),
        }
    )
)
