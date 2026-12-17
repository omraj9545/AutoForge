"""One automatic Colab run per AutoForge process, independent of the local queue."""

from __future__ import annotations

import tempfile
import threading
from pathlib import Path

from filelock import FileLock, Timeout

from . import colab_api, colab_bridge
from .bundles import (
    MAX_ARCHIVE,
    ColabBundleTooLarge,
    experiment_bundle,
    import_results,
    notebook,
)
from .common import read_json
from .storage import Store, now


class Conflict(RuntimeError):
    pass


def publish(store, experiment, content):
    """Publish only a result validated against the originating experiment."""
    result = import_results(store, experiment, content)
    store.update(
        experiment["id"],
        status="completed",
        result=result,
        error=None,
        progress={"stage": "completed"},
        cancel_requested=0,
    )


class ColabJobs:
    def __init__(self, store: Store):
        self.store = store
        self.account = colab_api.Account()
        self.session_lock = threading.Lock()
        self.guard = threading.Lock()
        self.active = None
        self.folder = None
        self.thread = None
        self.verifying = False

    def recover(self):
        # An expired browser connection cannot safely be replayed on startup.
        with self.store.connect() as db:
            rows = db.execute(
                "SELECT id,status FROM experiments WHERE status IN ('colab_running','awaiting_results')"
            ).fetchall()
        for row in rows:
            identity = row["id"]
            artifact = self.store.root / "runs" / identity / "artifacts" / "result.json"
            if artifact.is_file():
                self.store.update(
                    identity,
                    status="completed",
                    result=read_json(artifact),
                    progress={"stage": "completed"},
                    error=None,
                    cancel_requested=0,
                )
            elif row["status"] == "awaiting_results":
                # Old pending runs have no consent to start automatically.
                self.store.update(
                    identity,
                    status="colab_ready",
                    progress={"stage": "ready"},
                    cancel_requested=0,
                    error=None,
                )
            else:
                self.store.update(
                    identity,
                    status="failed",
                    cancel_requested=0,
                    error="AutoForge restarted during training. Check the Colab runtime before retrying.",
                    progress={"stage": "interrupted"},
                )

    def detail(self, experiment):
        with self.guard:
            if self.active == experiment["id"] and self.folder and not self.verifying:
                try:
                    experiment["progress"].update(
                        read_json(self.folder / "progress.json")
                    )
                except (OSError, ValueError):
                    pass
        if (
            experiment["config"].get("colab_connection") == "api"
            and experiment["status"] != "colab_running"
        ):
            work = self.store.root / "runs" / experiment["id"]
            pending = [
                p.stem.removeprefix("api-runtime-")
                for p in work.glob("api-runtime-*.json")
            ]
            if pending:
                experiment["progress"]["unreleased"] = pending
        return experiment

    def start(self, identity):
        if not self.session_lock.acquire(blocking=False):
            raise Conflict(
                "A Colab session is already active. Wait for it to finish before starting another."
            )
        work = self.store.root / "runs" / identity
        try:
            with FileLock(work / "import.lock", timeout=0):
                experiment = self.store.experiment(identity)
                if (
                    experiment["status"] not in {"colab_ready", "failed", "cancelled"}
                    or experiment["config"]["execution"] != "colab"
                ):
                    raise Conflict(
                        "Only unfinished, inactive Colab experiments can be retried."
                    )
                with self.guard:
                    self.store.update(
                        identity,
                        status="colab_running",
                        cancel_requested=0,
                        error=None,
                        progress={"stage": "preparing", "started_at": now()},
                    )
                    self.active = identity
                    self.verifying = False
                    self.thread = threading.Thread(
                        target=self._run, args=(experiment,), daemon=True
                    )
                    self.thread.start()
        except Timeout:
            self.session_lock.release()
            raise Conflict("Results are being imported.") from None
        except BaseException:
            if self.active == identity:
                self.active = None
                self.store.update(
                    identity, status="failed", error="Could not start Colab."
                )
            self.session_lock.release()
            raise
        return self.store.experiment(identity)

    def stop(self, identity):
        with self.guard:
            if self.active != identity or self.verifying:
                raise Conflict("There is no cancellable Colab session for this run.")
            self.store.update(identity, cancel_requested=1)
            if self.folder:
                (self.folder / "stop").touch()
        return self.store.experiment(identity)

    def close(self):
        with self.guard:
            thread = self.thread
            if self.active and not self.verifying:
                self.store.update(self.active, cancel_requested=1)
                if self.folder:
                    (self.folder / "stop").touch()
        if thread and thread.is_alive():
            thread.join(timeout=12)

    def _run(self, experiment):
        identity = experiment["id"]
        work = self.store.root / "runs" / identity
        try:
            with tempfile.TemporaryDirectory(prefix="colab-", dir=work) as directory:
                job = Path(directory)
                with self.guard:
                    self.folder = job
                    if self.store.experiment(identity)["cancel_requested"]:
                        raise colab_bridge.TransferError(
                            colab_bridge.MESSAGES["cancelled"]
                        )
                bundle = experiment_bundle(self.store, experiment)
                if experiment["config"].get("colab_connection") == "api":
                    colab_api.run(self.account, identity, bundle, job)
                else:
                    document = notebook(identity, embedded=bundle)
                    colab_bridge.launch(
                        self.store.root / ".cache" / "colab", document, job=job
                    )
                with self.guard:
                    if (job / "stop").exists():
                        raise colab_bridge.TransferError(
                            colab_bridge.MESSAGES["cancelled"]
                        )
                    self.verifying = True
                    self.store.update(identity, progress={"stage": "verifying"})
                archive = job / "results.zip"
                if not archive.is_file() or archive.stat().st_size > MAX_ARCHIVE:
                    raise colab_bridge.TransferError(colab_bridge.MESSAGES["archive"])
                with FileLock(work / "import.lock", timeout=5):
                    publish(self.store, experiment, archive.read_bytes())
        except ColabBundleTooLarge as error:
            self._failed(identity, str(error), stage="too_large")
        except (ValueError, colab_bridge.TransferError) as error:
            self._failed(
                identity, colab_bridge.MESSAGES.get(str(error), str(error)[:500])
            )
        except Exception:  # noqa: BLE001 - keep the experiment recoverable on a worker failure
            self._failed(
                identity,
                "Colab training or model verification stopped unexpectedly. Check the runtime before retrying.",
            )
        finally:
            with self.guard:
                self.active = self.folder = None
                self.verifying = False
            self.session_lock.release()

    def _failed(self, identity, message, *, stage="interrupted"):
        # Avoid overwriting successfully published results on a cleanup failure.
        run = self.store.experiment(identity)
        if run["status"] == "colab_running":
            stopped = message == colab_bridge.MESSAGES["cancelled"] or bool(
                run["cancel_requested"]
            )
            self.store.update(
                identity,
                status="cancelled" if stopped else "failed",
                cancel_requested=0,
                progress={"stage": "stopped" if stopped else stage},
                error=None if stopped else message,
            )
