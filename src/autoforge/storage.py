from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from .common import canonical


def now() -> str:
    return datetime.now(UTC).isoformat()


class Store:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        for name in ("datasets", "runs", "imports"):
            (self.root / name).mkdir(exist_ok=True)
        with self.connect() as db:
            db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS datasets (
              id TEXT PRIMARY KEY, name TEXT NOT NULL, sha256 TEXT NOT NULL,
              profile TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS experiments (
              id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL REFERENCES datasets(id),
              name TEXT NOT NULL, config TEXT NOT NULL, status TEXT NOT NULL,
              progress TEXT NOT NULL DEFAULT '{}', result TEXT, error TEXT,
              cancel_requested INTEGER NOT NULL DEFAULT 0,
              created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.root / "autoforge.db", timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def dataset(self, identity: str):
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM datasets WHERE id=?", (identity,)
            ).fetchone()
        return self.decode(row)

    def experiment(self, identity: str):
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM experiments WHERE id=?", (identity,)
            ).fetchone()
        return self.decode(row)

    @staticmethod
    def decode(row):
        if row is None:
            return None
        item = dict(row)
        for key in ("profile", "config", "progress", "result"):
            if item.get(key) is not None:
                item[key] = json.loads(item[key])
        return item

    def update(self, identity: str, **values):
        allowed = {"status", "progress", "result", "error", "cancel_requested"}
        if not values.keys() <= allowed:
            raise ValueError("Invalid update.")
        values["updated_at"] = now()
        for key in ("progress", "result"):
            if key in values and values[key] is not None:
                values[key] = canonical(values[key])
        with self.connect() as db:
            db.execute(
                f"UPDATE experiments SET {','.join(f'{k}=?' for k in values)} WHERE id=?",
                (*values.values(), identity),
            )

    def claim(self):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT * FROM experiments WHERE status='queued' ORDER BY created_at LIMIT 1"
            ).fetchone()
            if row:
                db.execute(
                    "UPDATE experiments SET status='running', updated_at=? WHERE id=?",
                    (now(), row["id"]),
                )
        return self.decode(row)
