from __future__ import annotations

import os
import subprocess
import sys
import time
import uuid
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated

import psutil
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from filelock import FileLock, Timeout
from starlette.concurrency import run_in_threadpool

from .bundles import (
    export_model,
    load_model,
    prepare_work,
    refresh_evaluation,
)
from .colab_api import ApiError
from .colab_jobs import ColabJobs, Conflict
from .common import canonical, digest, read_json
from .datasets import MAX_UPLOAD, parse_csv, profile, validate_config
from .inference import predict
from .retention import events, historical, shortlist
from .schemas import ColabRetry, ExperimentCreate, PredictRequest
from .storage import Store, now
from .worker import terminate_tree


def create_app(root: Path | None = None, *, start_worker=True) -> FastAPI:
    store = Store(root or Path(os.environ.get("AUTOFORGE_DATA_DIR", "data")))

    jobs = ColabJobs(store)

    @asynccontextmanager
    async def lifespan(app):
        jobs.recover()
        worker = None
        log = None
        if start_worker:
            log = (store.root / "worker.log").open("a", encoding="utf-8")
            worker = await run_in_threadpool(
                subprocess.Popen,
                [sys.executable, "-m", "autoforge.worker", "--root", str(store.root)],
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        app.state.worker = worker
        try:
            yield
        finally:
            await run_in_threadpool(jobs.close)
            if worker and worker.poll() is None:
                await run_in_threadpool(terminate_tree, worker)
            if log:
                log.close()

    app = FastAPI(
        title="AutoForge API",
        version="0.1.0",
        lifespan=lifespan,
        description="Local-first AutoML. Local and automatic Google Colab training share one engine.",
    )
    app.state.store = store
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(ValueError)
    async def value_error_handler(request, exc):
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=422, content={"detail": str(exc)[:2000]})

    def dataset_or_404(identity):
        dataset = store.dataset(identity)
        if dataset is None:
            raise HTTPException(404, "Dataset not found.")
        return dataset

    def experiment_or_404(identity):
        experiment = store.experiment(identity)
        if experiment is None:
            raise HTTPException(404, "Experiment not found.")
        return experiment

    def completed(identity):
        experiment = experiment_or_404(identity)
        if experiment["status"] != "completed":
            raise HTTPException(409, "This experiment has no completed model yet.")
        return experiment, store.root / "runs" / identity / "artifacts"

    async def bounded_upload(file, limit):
        data = bytearray()
        while chunk := await file.read(1024 * 1024):
            data.extend(chunk)
            if len(data) > limit:
                raise HTTPException(
                    413, f"Upload exceeds the {limit // (1024 * 1024)} MB limit."
                )
        return bytes(data)

    @app.get("/api/v1/health")
    def health():
        worker_status = {"available": False, "active_experiment": None}
        try:
            state = read_json(store.root / "worker.json")
            alive = (
                psutil.pid_exists(state["pid"])
                and time.time() - state["heartbeat"] < 10
            )
            worker_status = {
                "available": alive,
                "active_experiment": state["experiment_id"] if alive else None,
            }
        except (OSError, ValueError, KeyError):
            pass
        return {"status": "ok", "version": "0.1.0", "worker": worker_status}

    @app.get("/api/v1/datasets")
    def datasets():
        with store.connect() as db:
            rows = db.execute(
                "SELECT * FROM datasets ORDER BY created_at DESC"
            ).fetchall()
        return [store.decode(row) for row in rows]

    @app.get("/api/v1/samples/{name}")
    def sample_dataset(name: str):
        if name not in {
            "customer-churn.csv",
            "house-prices.csv",
            "product-segments.csv",
            "renewal-history.csv",
            "renewal-snapshot.csv",
        }:
            raise HTTPException(404, "Sample not found.")
        path = Path(__file__).parent.parent.parent / "samples" / name
        if not path.exists():
            raise HTTPException(404, "Sample file is unavailable.")
        return FileResponse(path, media_type="text/csv", filename=name)

    @app.post("/api/v1/datasets", status_code=201)
    async def upload_dataset(file: Annotated[UploadFile, File()]):
        if not (file.filename or "").lower().endswith(".csv"):
            raise ValueError("Choose a .csv file.")
        content = await bounded_upload(file, MAX_UPLOAD)
        frame = parse_csv(content)
        metadata = profile(frame)
        identity = uuid.uuid4().hex
        name = Path(file.filename.replace("\\", "/")).name[:150]
        path = store.root / "datasets" / f"{identity}.csv"
        path.write_bytes(content)
        try:
            with store.connect() as db:
                db.execute(
                    "INSERT INTO datasets VALUES (?,?,?,?,?)",
                    (identity, name, digest(content), canonical(metadata), now()),
                )
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return store.dataset(identity)

    @app.get("/api/v1/datasets/{identity}")
    def dataset_detail(identity: str):
        return dataset_or_404(identity)

    @app.delete("/api/v1/datasets/{identity}", status_code=204)
    def delete_dataset(identity: str):
        dataset_or_404(identity)
        with store.connect() as db:
            if db.execute(
                "SELECT 1 FROM experiments WHERE dataset_id=? LIMIT 1", (identity,)
            ).fetchone():
                raise HTTPException(
                    409,
                    "This dataset is referenced by saved experiments and cannot be deleted.",
                )
            db.execute("DELETE FROM datasets WHERE id=?", (identity,))
        (store.root / "datasets" / f"{identity}.csv").unlink(missing_ok=True)
        return Response(status_code=204)

    @app.get("/api/v1/experiments")
    def experiments():
        with store.connect() as db:
            rows = db.execute(
                "SELECT * FROM experiments ORDER BY created_at DESC"
            ).fetchall()
        items = []
        for row in rows:
            item = store.decode(row)
            if item["result"]:
                result = item["result"]
                item["result"] = {
                    key: result[key]
                    for key in (
                        "winner",
                        "metric",
                        "test_metrics",
                        "train_rows",
                        "test_rows",
                        "task",
                    )
                }
            # Trial history is fetched on the detail endpoint, not every list poll.
            item["progress"] = {
                k: v for k, v in item["progress"].items() if k != "trials"
            }
            items.append(
                jobs.detail(item) if item["status"] == "colab_running" else item
            )
        return items

    def require_local_dashboard(request: Request):
        origin = request.headers.get("origin")
        if (
            request.url.hostname not in {"127.0.0.1", "localhost", "::1"}
            or (origin and origin != f"{request.url.scheme}://{request.url.netloc}")
            or request.headers.get("content-type", "").split(";")[0]
            != "application/json"
        ):
            raise HTTPException(
                403, "Control Colab from the local AutoForge dashboard."
            )

    @app.get("/api/v1/colab-api")
    def colab_status():
        """Local OAuth configuration and sign-in state. No access tokens or account data."""
        return jobs.account.status()

    @app.post("/api/v1/colab-api/connect")
    def connect_colab(request: Request):
        """Sign in and check standard CPU eligibility without creating a runtime."""
        require_local_dashboard(request)
        if jobs.active:
            raise HTTPException(409, "Wait for the current Colab session to finish.")
        try:
            jobs.account.connect()
        except ApiError as error:
            raise HTTPException(400, str(error)) from None
        return jobs.account.status()

    @app.post("/api/v1/colab-api/disconnect")
    def disconnect_colab(request: Request):
        require_local_dashboard(request)
        if jobs.active:
            raise HTTPException(409, "Wait for the current Colab session to finish.")
        try:
            jobs.account.disconnect()
        except ApiError as error:
            raise HTTPException(409, str(error)) from None
        return jobs.account.status()

    @app.post("/api/v1/experiments", status_code=201)
    def create_experiment(request: ExperimentCreate, http: Request):
        if request.execution == "colab":
            require_local_dashboard(http)
        dataset = dataset_or_404(request.dataset_id)
        frame = parse_csv(
            (store.root / "datasets" / f"{dataset['id']}.csv").read_bytes(),
            id_column=request.retention.account if request.retention else None,
        )
        dropped = validate_config(
            frame,
            request.target,
            request.features,
            request.task,
            chronological=bool(request.retention),
        )
        identity = uuid.uuid4().hex
        config = {
            "target": request.target,
            "features": request.features,
            "task": request.task,
            "execution": request.execution,
            "budget_minutes": request.budget_minutes,
            "seed": 42,
            "test_fraction": 0.2,
            "cv_folds": 3,
        }
        if request.colab_connection == "api":
            config["colab_connection"] = "api"
        if request.retention:
            config["retention"] = request.retention.model_dump(mode="json")
            del config["test_fraction"]
            historical(frame, config)
        stamp = now()
        # Prepare artifacts before publishing a queued row to the worker.
        draft = {"id": identity, "dataset_id": dataset["id"], "config": config}
        prepare_work(store, draft)
        with store.connect() as db:
            db.execute(
                "INSERT INTO experiments (id,dataset_id,name,config,status,progress,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?)",
                (
                    identity,
                    request.dataset_id,
                    request.name.strip() or "Untitled experiment",
                    canonical(config),
                    "queued" if request.execution == "local" else "colab_ready",
                    canonical({"dropped_targets": dropped}),
                    stamp,
                    stamp,
                ),
            )
        if request.execution == "colab":
            try:
                return jobs.start(identity)
            except Conflict as error:
                # Preserve the saved configuration and offer a retry without a duplicate run.
                store.update(identity, error=str(error))
        return store.experiment(identity)

    @app.get("/api/v1/experiments/{identity}")
    def experiment_detail(identity: str):
        experiment = experiment_or_404(identity)
        return jobs.detail(experiment)

    @app.post("/api/v1/experiments/{identity}/cancel")
    def cancel_experiment(identity: str, http: Request):
        experiment = experiment_or_404(identity)
        if experiment["status"] == "colab_running":
            require_local_dashboard(http)
            try:
                return jobs.stop(identity)
            except Conflict as error:
                raise HTTPException(409, str(error)) from None
        if experiment["config"]["execution"] != "local":
            raise HTTPException(409, "This Colab experiment is not running.")
        with store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute(
                "SELECT status FROM experiments WHERE id=?", (identity,)
            ).fetchone()["status"]
            if current == "queued":
                db.execute(
                    "UPDATE experiments SET status='cancelled',cancel_requested=1,updated_at=? WHERE id=?",
                    (now(), identity),
                )
            elif current == "running":
                db.execute(
                    "UPDATE experiments SET cancel_requested=1,updated_at=? WHERE id=?",
                    (now(), identity),
                )
            else:
                raise HTTPException(
                    409, "Only queued or running experiments can be cancelled."
                )
        return store.experiment(identity)

    @app.post("/api/v1/experiments/{identity}/colab-api")
    @app.post("/api/v1/experiments/{identity}/colab-mcp")
    def retry_colab(identity: str, body: ColabRetry, request: Request):
        """Retry an unfinished Colab run with explicit consent and automatic import."""
        require_local_dashboard(request)
        experiment = experiment_or_404(identity)
        method = experiment["config"].get("colab_connection", "mcp")
        if not request.url.path.endswith("/colab-" + method):
            raise HTTPException(409, "Retry with the original Colab connection.")
        if body.dataset_id != experiment["dataset_id"]:
            raise HTTPException(
                409, "The selected dataset does not match the experiment."
            )
        try:
            return jobs.start(identity)
        except Conflict as error:
            raise HTTPException(409, str(error)) from None

    @app.get("/api/v1/experiments/{identity}/report")
    def download_report(
        identity: str,
        format: str = Query("html", pattern="^(html|json)$"),
        download: bool = True,
    ):
        experiment, artifacts = completed(identity)
        if format == "html":
            from .reports import report_html

            return HTMLResponse(
                report_html(read_json(artifacts / "result.json"), experiment["name"]),
                headers={
                    "Content-Disposition": f'{"attachment" if download else "inline"}; filename="autoforge-report-{identity[:8]}.html"',
                    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'",
                },
            )
        return FileResponse(
            artifacts / "result.json",
            media_type="application/json",
            filename=f"autoforge-report-{identity[:8]}.{format}",
        )

    @app.post("/api/v1/experiments/{identity}/report/refresh")
    def expand_report(identity: str):
        experiment, _ = completed(identity)
        try:
            with FileLock(
                store.root / "runs" / identity / "evaluation.lock", timeout=0
            ):
                return refresh_evaluation(store, experiment)
        except Timeout:
            raise HTTPException(
                409, "A detailed evaluation is already running for this model."
            )

    @app.get("/api/v1/experiments/{identity}/export")
    def download_model(identity: str):
        experiment, artifacts = completed(identity)
        return Response(
            export_model(artifacts, experiment["name"]),
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="autoforge-model-{identity[:8]}.zip"'
            },
        )

    @app.post("/api/v1/models/{identity}/predict")
    def model_predict(identity: str, request: PredictRequest):
        experiment, artifacts = completed(identity)
        model = load_model(artifacts / "model.skops")
        return predict(model, experiment["result"], request.records)

    @app.post("/api/v1/models/{identity}/renewal-queue")
    def renewal_queue(
        identity: str,
        review_date: Annotated[date, Form()],
        file: Annotated[UploadFile, File()],
        capacity: Annotated[int, Form(ge=1, le=50000)] = 15,
    ):
        run, artifacts = completed(identity)
        s = run["config"].get("retention")
        if not s:
            raise ValueError("Choose a completed retention experiment.")
        frame = parse_csv(
            file.file.read(MAX_UPLOAD + 1), min_rows=1, id_column=s["account"]
        )
        rows = events(frame, s, review_date)
        features = run["config"]["features"]
        if missing := set(features) - set(frame):
            raise ValueError(f"Missing predictors: {sorted(missing)}")
        queue = []
        if len(rows):
            from .engine import prepare_features

            model = load_model(artifacts / "model.skops")
            X = prepare_features(rows, run["result"]["schema"])
            scores = model.predict_proba(X)[
                :, list(model.classes_).index(s["positive"])
            ]
            for index in shortlist(scores, capacity, rows[s["account"]].to_numpy()):
                row = rows.iloc[index]
                queue.append(
                    {
                        "rank": len(queue) + 1,
                        "account_id": row[s["account"]],
                        "renewal_date": row[s["renewal"]].date().isoformat(),
                        "usage_change": float(row[s["usage_change"]]),
                        "risk_score": float(scores[index]),
                    }
                )
        return {
            "eligible": len(rows),
            "excluded": len(frame) - len(rows),
            "rows": queue,
        }

    frontend = Path(__file__).parent.parent.parent / "frontend" / "dist"
    if (frontend / "index.html").is_file() and (frontend / "assets").is_dir():
        app.mount(
            "/assets",
            StaticFiles(directory=frontend / "assets", check_dir=False),
            name="assets",
        )

        @app.get("/{path:path}")
        def spa(path: str):
            if path.startswith("api/"):
                raise HTTPException(404, "Endpoint not found.")
            return FileResponse(frontend / "index.html")
    else:

        @app.get("/")
        def index():
            return {
                "message": "AutoForge API is running. Start the frontend with npm run dev in frontend/, or build it with npm run build.",
                "docs": "/docs",
            }

    return app


app = create_app()
