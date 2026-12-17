from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
from filelock import FileLock, Timeout

from .bundles import import_results, prepare_work
from .common import read_json, write_json
from .storage import Store


def terminate_tree(process: subprocess.Popen):
    try:
        parent = psutil.Process(process.pid)
        children = parent.children(recursive=True)
        for child in children:
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
        parent.terminate()
        _, alive = psutil.wait_procs([parent, *children], timeout=3)
        for item in alive:
            try:
                item.kill()
            except psutil.NoSuchProcess:
                pass
    except psutil.NoSuchProcess:
        pass


def recover(store):
    with store.connect() as db:
        interrupted = db.execute(
            "SELECT id,status FROM experiments WHERE status='running'"
        ).fetchall()
    for row in interrupted:
        identity = row["id"]
        result_file = store.root / "runs" / identity / "artifacts" / "result.json"
        if result_file.exists():
            store.update(
                identity, status="completed", result=read_json(result_file), error=None
            )
        else:
            store.update(
                identity,
                status="failed",
                error="Training was interrupted when the local worker stopped. Use Retry to create a new run.",
            )


def run_job(store: Store, experiment: dict, *, trial_limit: int | None = None):
    process = None
    identity = experiment["id"]
    try:
        work = prepare_work(store, experiment)
        environment = dict(os.environ)
        environment.update(
            {
                "OMP_NUM_THREADS": "2",
                "OPENBLAS_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
            }
        )
        command = [sys.executable, "-m", "autoforge.runner", "--work", str(work)]
        # Internal test hook, not exposed as an API setting or user training preset.
        if trial_limit is not None:
            command = [
                sys.executable,
                "-c",
                "from pathlib import Path; from autoforge.engine import train; from autoforge.bundles import results_bundle; import sys; p=Path(sys.argv[1]); train(p,trial_limit=int(sys.argv[2])); results_bundle(p)",
                str(work),
                str(trial_limit),
            ]
        with (work / "training.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            write_json(
                store.root / "worker.json",
                {
                    "pid": os.getpid(),
                    "active_pid": process.pid,
                    "experiment_id": identity,
                    "heartbeat": time.time(),
                },
            )
            while process.poll() is None:
                write_json(
                    store.root / "worker.json",
                    {
                        "pid": os.getpid(),
                        "active_pid": process.pid,
                        "experiment_id": identity,
                        "heartbeat": time.time(),
                    },
                )
                current = store.experiment(identity)
                if current["cancel_requested"]:
                    terminate_tree(process)
                    process.wait()
                    store.update(identity, status="cancelled", error=None)
                    return
                progress = work / "progress.json"
                if progress.exists():
                    store.update(identity, progress=read_json(progress))
                time.sleep(0.5)
        if store.experiment(identity)["cancel_requested"]:
            store.update(identity, status="cancelled", error=None)
            return
        if process.returncode != 0:
            error = (
                read_json(work / "error.json")["error"]
                if (work / "error.json").exists()
                else "Training process failed. See the local training log."
            )
            raise ValueError(error)
        result = import_results(store, experiment, (work / "results.zip").read_bytes())
        store.update(
            identity,
            status="completed",
            result=result,
            error=None,
            progress=read_json(work / "progress.json"),
        )
    except Exception as exc:  # noqa: BLE001 - Record failed jobs without killing the queue.
        store.update(
            identity, status="failed", error=f"{type(exc).__name__}: {str(exc)[:1500]}"
        )
    finally:
        if process is not None and process.poll() is None:
            terminate_tree(process)


def serve(root: Path):
    store = Store(root)
    try:
        with FileLock(store.root / "worker.lock", timeout=0):
            recover(store)
            while True:
                write_json(
                    store.root / "worker.json",
                    {
                        "pid": os.getpid(),
                        "active_pid": None,
                        "experiment_id": None,
                        "heartbeat": time.time(),
                    },
                )
                experiment = store.claim()
                if experiment:
                    run_job(store, experiment)
                else:
                    time.sleep(0.5)
    except Timeout:
        print("A worker is already running for this data directory.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    serve(parser.parse_args().root)
