from __future__ import annotations

import base64
import io
import json
import os
import stat
import tempfile
import zipfile
from pathlib import Path

import skops.io as sio

from .common import (
    PACKAGES,
    canonical,
    digest,
    read_json,
    versions,
    write_bytes,
    write_json,
)
from .reports import report_html
from .schemas import TrainingResult

MAX_ARCHIVE = 250 * 1024 * 1024
MAX_EXTRACTED = 512 * 1024 * 1024
# No artifact-provided type is ever automatically added here. Standard supported
# sklearn/numpy objects are trusted by skops itself. Reviewed extra types only.
SUPPORTED_EXTRA_TYPES = frozenset(
    {
        "numpy.dtype",
        "numpy.dtypes.ObjectDType",
        "numpy.dtypes.StrDType",
        # Reviewed scikit-learn 1.7 gradient-boosting loss/link objects. These are
        # fixed by the dependency lock; never inferred from uploaded files.
        "sklearn._loss.link.Interval",
        "sklearn._loss.link.LogitLink",
        "sklearn._loss.link.IdentityLink",
        "sklearn._loss.link.MultinomialLogit",
        "sklearn._loss.loss.HalfBinomialLoss",
        "sklearn._loss.loss.HalfSquaredError",
        "sklearn._loss.loss.HalfMultinomialLoss",
        "_loss.CyHalfMultinomialLoss",
    }
)


def manifest_for(experiment: dict, dataset: dict) -> dict:
    return {
        "format_version": 1,
        "experiment_id": experiment["id"],
        "dataset_sha256": dataset["sha256"],
        "config_sha256": digest(canonical(experiment["config"]).encode()),
        "versions": versions(),
    }


def prepare_work(store, experiment: dict) -> Path:
    work = store.root / "runs" / experiment["id"]
    work.mkdir(parents=True, exist_ok=True)
    dataset = store.dataset(experiment["dataset_id"])
    source = store.root / "datasets" / f"{dataset['id']}.csv"
    if not source.is_file():
        raise ValueError(
            f"The saved CSV for {dataset['name']} is missing. Restore the file or upload the dataset and create a new experiment."
        )
    content = source.read_bytes()
    if digest(content) != dataset["sha256"]:
        raise ValueError(
            "The saved dataset has changed. Restore the original CSV before training or export."
        )
    write_bytes(work / "dataset.csv", content)
    write_json(work / "config.json", experiment["config"])
    manifest_path = work / "manifest.json"
    if not manifest_path.exists():
        write_json(manifest_path, manifest_for(experiment, dataset))
    return work


def check_archive(archive: zipfile.ZipFile, *, max_files=500, max_bytes=MAX_EXTRACTED):
    entries = archive.infolist()
    names = [i.filename for i in entries]
    if len(entries) > max_files or len(names) != len(set(names)):
        raise ValueError("Archive contains duplicate entries or too many files.")
    total = 0
    for item in entries:
        path = Path(item.filename.replace("\\", "/"))
        if (
            path.is_absolute()
            or ".." in path.parts
            or ":" in item.filename
            or "\\" in item.filename
        ):
            raise ValueError("Unsafe archive path.")
        if stat.S_ISLNK(item.external_attr >> 16) or item.flag_bits & 1:
            raise ValueError("Links and encrypted archive entries are not supported.")
        total += item.file_size
        if total > max_bytes:
            raise ValueError("Archive exceeds the extracted-size limit.")
    return names


def load_model(path: Path):
    with zipfile.ZipFile(path) as archive:
        check_archive(archive, max_files=20_000)
    unknown = set(sio.get_untrusted_types(file=path))
    if not unknown <= SUPPORTED_EXTRA_TYPES:
        raise ValueError(
            f"Unsupported model types: {', '.join(sorted(unknown - SUPPORTED_EXTRA_TYPES))}"
        )
    model = sio.load(path, trusted=list(SUPPORTED_EXTRA_TYPES))
    # Restrict the supported top-level serving interface as well as serialization types.
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        ExtraTreesRegressor,
        GradientBoostingClassifier,
        GradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    supported = (
        LogisticRegression,
        Ridge,
        RandomForestClassifier,
        RandomForestRegressor,
        ExtraTreesClassifier,
        ExtraTreesRegressor,
        GradientBoostingClassifier,
        GradientBoostingRegressor,
    )
    if (
        type(model) is not Pipeline
        or list(model.named_steps) != ["preprocess", "model"]
        or type(model["preprocess"]) is not ColumnTransformer
        or type(model["model"]) not in supported
    ):
        raise ValueError("Model is not a supported AutoForge pipeline.")
    preprocess = model["preprocess"]
    if preprocess.remainder != "drop" or preprocess.sparse_threshold != 1.0:
        raise ValueError("Unsupported preprocessing configuration.")
    seen = []
    sections = set()
    for name, transformer, columns in preprocess.transformers_:
        if name == "remainder" and transformer == "drop":
            continue
        if (
            name not in {"numeric", "categorical"}
            or name in sections
            or type(transformer) is not Pipeline
        ):
            raise ValueError("Unsupported fitted preprocessing transformer.")
        sections.add(name)
        if not isinstance(columns, list) or any(
            not isinstance(column, str) for column in columns
        ):
            raise ValueError("Unsupported feature selectors.")
        seen.extend(columns)
        steps = transformer.named_steps
        if name == "numeric":
            expected_steps = (
                ["impute", "scale"]
                if type(model["model"]) in {LogisticRegression, Ridge}
                else ["impute"]
            )
            if (
                list(steps) != expected_steps
                or type(steps["impute"]) is not SimpleImputer
                or steps["impute"].strategy != "median"
            ):
                raise ValueError("Unsupported numeric preprocessing.")
            if "scale" in steps and type(steps["scale"]) is not StandardScaler:
                raise ValueError("Unsupported numeric scaler.")
        elif (
            list(steps) != ["impute", "encode"]
            or type(steps["impute"]) is not SimpleImputer
            or steps["impute"].strategy != "constant"
            or steps["impute"].fill_value != "__MISSING__"
            or type(steps["encode"]) is not OneHotEncoder
            or steps["encode"].handle_unknown != "ignore"
            or steps["encode"].max_categories != 32
        ):
            raise ValueError("Unsupported categorical preprocessing.")
    if len(seen) != len(set(seen)) or set(seen) != set(model.feature_names_in_):
        raise ValueError("Model preprocessing does not match its input features.")
    return model


# Bound the size of the embedded notebook before opening a browser.
MAX_EMBEDDED = 4 * 1024 * 1024
CHUNK_BYTES = 96 * 1024


class ColabBundleTooLarge(ValueError):
    pass


def validation_source(experiment_id: str, receive: str) -> str:
    """Use the same input validation in the API kernel and the MCP notebook."""
    return f"""from pathlib import Path
import hashlib, json, os, stat, subprocess, sys, tempfile, zipfile

EXPERIMENT_ID = {experiment_id!r}
{receive}
if len(bundle_data) > 250 * 1024 * 1024:
    raise ValueError("Bundle is too large.")
run_dir = Path('/content') / ('autoforge-' + EXPERIMENT_ID)
run_dir.mkdir(exist_ok=True)
work = Path(tempfile.mkdtemp(dir=run_dir))
with zipfile.ZipFile(__import__('io').BytesIO(bundle_data)) as z:
    entries = z.infolist()
    if len(entries) > 500 or sum(i.file_size for i in entries) > 512 * 1024 * 1024:
        raise ValueError("Archive exceeds safety limits.")
    if len(set(i.filename for i in entries)) != len(entries):
        raise ValueError("Duplicate archive entries.")
    for i in entries:
        p = Path(i.filename)
        if p.is_absolute() or '..' in p.parts or ':' in i.filename or chr(92) in i.filename or stat.S_ISLNK(i.external_attr >> 16):
            raise ValueError("Unsafe archive path.")
    z.extractall(work)
manifest = json.loads((work / 'manifest.json').read_text())
config = json.loads((work / 'config.json').read_text())
canonical = json.dumps(config, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
if manifest['experiment_id'] != EXPERIMENT_ID or manifest['format_version'] != 1:
    raise ValueError("Wrong experiment bundle.")
if hashlib.sha256((work / 'dataset.csv').read_bytes()).hexdigest() != manifest['dataset_sha256'] or hashlib.sha256(canonical).hexdigest() != manifest['config_sha256']:
    raise ValueError("Bundle checksum mismatch.")
print('Bundle validated. Preparing locked Python 3.12 environment…')
"""


def notebook(experiment_id: str, *, embedded: bytes) -> bytes:
    from .colab_runtime import AUTOMATIC

    if not embedded:
        raise ValueError("Colab requires a verified experiment bundle.")
    if len(embedded) > MAX_EMBEDDED:
        raise ColabBundleTooLarge(
            "This compressed experiment exceeds the 4 MiB Colab limit. Train locally or choose a smaller dataset."
        )

    def code(source):
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": source.splitlines(keepends=True),
        }

    def markdown(source):
        return {
            "cell_type": "markdown",
            "metadata": {},
            "source": source.splitlines(keepends=True),
        }

    cells = [
        markdown(
            f"# AutoForge · Automatic training\nExperiment `{experiment_id}`\n\n"
            "**Keep this tab open and private.** This notebook contains the complete CSV. "
            "AutoForge runs the cells, monitors training and imports the verified model. "
            "Use the AutoForge dashboard to cancel. Leave the cells unchanged while connected."
        )
    ]
    count = (len(embedded) + CHUNK_BYTES - 1) // CHUNK_BYTES
    for i in range(count):
        chunk = embedded[i * CHUNK_BYTES : (i + 1) * CHUNK_BYTES]
        data = base64.b64encode(chunk).decode("ascii")
        initialize = "import base64\n_af_parts = {}\n" if i == 0 else ""
        cells.append(
            code(
                f"#@title Experiment data · {i + 1} of {count}\n"
                f"{initialize}_af_parts[{i}] = base64.b64decode('{data}', validate=True)"
            )
        )
    receive = f"""bundle_data = b''.join(_af_parts[i] for i in range({count}))
if hashlib.sha256(bundle_data).hexdigest() != {digest(embedded)!r}:
    raise ValueError("Incomplete or changed notebook. Send the experiment again.")
del _af_parts"""

    validation = validation_source(experiment_id, receive)
    cells.extend([code(validation + AUTOMATIC), code("_af_status()")])
    return json.dumps(
        {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {
                "colab": {"name": f"AutoForge-{experiment_id[:8]}.ipynb"},
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3",
                },
            },
            "cells": cells,
        },
        indent=2,
    ).encode()


def experiment_bundle(store, experiment: dict) -> bytes:
    work = prepare_work(store, experiment)
    package_dir = Path(__file__).parent
    project = package_dir.parent.parent
    if not (project / "uv.lock").exists():
        raise ValueError("Source checkout and uv.lock are required to train in Colab.")
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("dataset.csv", "config.json", "manifest.json"):
            archive.write(work / name, name)
        for name in ("pyproject.toml", "uv.lock", ".python-version"):
            archive.write(project / name, f"trainer/{name}")
        for path in package_dir.glob("*.py"):
            archive.write(path, f"trainer/src/autoforge/{path.name}")
    return output.getvalue()


def results_bundle(work: Path) -> Path:
    manifest = read_json(work / "manifest.json")
    manifest["files"] = {
        name: digest((work / name).read_bytes())
        for name in ("model.skops", "result.json")
    }
    destination = work / "results.zip"
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", canonical(manifest))
        for name in ("model.skops", "result.json"):
            archive.write(work / name, name)
    return destination


def import_results(store, experiment: dict, content: bytes) -> dict:
    if len(content) > MAX_ARCHIVE:
        raise ValueError("Results ZIP exceeds 250 MB.")
    with tempfile.TemporaryDirectory(dir=store.root / "imports") as temp:
        staging = Path(temp)
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                names = check_archive(archive, max_files=3)
                if set(names) != {"manifest.json", "model.skops", "result.json"}:
                    raise ValueError(
                        "Expected manifest.json, model.skops, and result.json only."
                    )
                if (
                    archive.getinfo("manifest.json").file_size > 64 * 1024
                    or archive.getinfo("result.json").file_size > 20 * 1024 * 1024
                ):
                    raise ValueError("Result metadata exceeds the size limit.")
                archive.extractall(staging)
            manifest = read_json(staging / "manifest.json")
            original = read_json(
                store.root / "runs" / experiment["id"] / "manifest.json"
            )
            if {k: v for k, v in manifest.items() if k != "files"} != original:
                raise ValueError(
                    "Results belong to a different experiment, dataset, or environment."
                )
            if original["versions"] != versions():
                raise ValueError(
                    "Environment changed since export. Restore the locked versions or create a new experiment."
                )
            for name in ("model.skops", "result.json"):
                if manifest.get("files", {}).get(name) != digest(
                    (staging / name).read_bytes()
                ):
                    raise ValueError("Result artifact checksum mismatch.")
            result = TrainingResult.model_validate(
                read_json(staging / "result.json")
            ).model_dump(by_alias=True)
            if (
                result["experiment_id"] != experiment["id"]
                or result["config"] != experiment["config"]
                or result["versions"] != original["versions"]
            ):
                raise ValueError("Results do not match the originating experiment.")
            if [c["name"] for c in result["schema"]] != experiment["config"][
                "features"
            ]:
                raise ValueError("Result feature schema does not match the experiment.")
            if result["task"] != experiment["config"]["task"]:
                raise ValueError("Result task does not match the experiment.")
            from .datasets import parse_csv, validate_config
            from .engine import estimator, feature_schema

            frame = parse_csv(
                (store.root / "runs" / experiment["id"] / "dataset.csv").read_bytes(),
                id_column=experiment["config"].get("retention", {}).get("account"),
            )
            expected_dropped = validate_config(
                frame,
                experiment["config"]["target"],
                experiment["config"]["features"],
                result["task"],
                chronological=bool(experiment["config"].get("retention")),
            )
            usable = frame.dropna(subset=[experiment["config"]["target"]])
            import math

            cfg = experiment["config"]
            expected_test = math.ceil(len(usable) * 0.2)
            schema_rows = usable
            if cfg.get("retention"):
                from .engine import prepare_features
                from .retention import backtest, historical

                usable, train_idx, test_idx, folds = historical(frame, cfg)
                expected_test = len(test_idx)
                schema_rows = usable.loc[train_idx]
            if (
                result["schema"]
                != feature_schema(schema_rows, experiment["config"]["features"])
                or result["dropped_targets"] != expected_dropped
                or result["test_rows"] != expected_test
                or result["train_rows"] + result["test_rows"] != len(usable)
            ):
                raise ValueError(
                    "Result schema or split counts do not match the dataset."
                )
            model = load_model(staging / "model.skops")
            if list(model.feature_names_in_) != experiment["config"]["features"]:
                raise ValueError("Model feature schema does not match the experiment.")
            expected_estimator = estimator(
                result["task"],
                result["winner"]["family"],
                result["winner"]["parameters"],
            )
            if type(model["model"]) is not type(expected_estimator) or canonical(
                model["model"].get_params()
            ) != canonical(expected_estimator.get_params()):
                raise ValueError(
                    "Model algorithm or parameters do not match the winning trial."
                )
            if (
                result["task"] == "classification"
                and [str(c) for c in model.classes_] != result["classes"]
            ):
                raise ValueError("Model class labels do not match the evaluation.")
            from .inference import predict

            predict(model, result, [result["example"]])
            if cfg.get("retention"):
                expected = backtest(
                    usable,
                    cfg,
                    model,
                    prepare_features(usable.loc[test_idx], result["schema"]),
                    folds,
                    train_idx,
                )
                if (
                    result["plots"].get("retention") != expected
                    or result["test_metrics"]["precision_at_capacity"]
                    != expected["benchmarks"][0]["precision"]
                ):
                    raise ValueError("Renewal benchmark differs from the local cohort.")
            # One atomic directory rename publishes the complete validated artifact set.
            destination = store.root / "runs" / experiment["id"] / "artifacts"
            if destination.exists():
                raise ValueError(
                    "This experiment already has imported results. Create a new experiment to rerun."
                )
            (staging / "report.html").write_text(
                report_html(result, experiment["name"]), encoding="utf-8"
            )
            (staging / "results.zip").write_bytes(content)
            (staging / "README.txt").write_text(
                "AutoForge model export. Use the exact versions in manifest.json. Load model.skops using skops.io after reviewing trusted types. See input-schema.json and predict-example.py.\n",
                encoding="utf-8",
            )
            write_json(
                staging / "input-schema.json",
                {
                    "features": result["schema"],
                    "classes": result["classes"],
                    "example": result["example"],
                },
            )
            (staging / "requirements.txt").write_text(
                "\n".join(
                    f"{k}=={v}"
                    for k, v in result["versions"].items()
                    if k not in {"python", "autoforge"}
                )
                + "\n",
                encoding="utf-8",
            )
            (staging / "predict-example.py").write_text(
                """import json
from pathlib import Path
import numpy as np
import pandas as pd
import skops.io as sio

root = Path(__file__).resolve().parent
schema = json.loads((root / "input-schema.json").read_text())
unknown = set(sio.get_untrusted_types(file=root / "model.skops"))
allowed = SUPPORTED_TYPES_PLACEHOLDER
if not unknown <= allowed:
    raise ValueError(f"Unsupported model types: {unknown - allowed}")
model = sio.load(root / "model.skops", trusted=list(allowed))
frame = pd.DataFrame([schema["example"]])
for col in schema["features"]:
    values = frame[col["name"]]
    frame[col["name"]] = pd.to_numeric(values).astype(float) if col["type"] == "number" else values.map(lambda x: str(x) if pd.notna(x) else np.nan)
print(model.predict(frame))
""".replace("SUPPORTED_TYPES_PLACEHOLDER", repr(set(SUPPORTED_EXTRA_TYPES))),
                encoding="utf-8",
            )
            os.replace(staging, destination)
            return result
        except (
            zipfile.BadZipFile,
            KeyError,
            TypeError,
            AttributeError,
            IndexError,
            EOFError,
            json.JSONDecodeError,
        ) as exc:
            raise ValueError("Malformed or incomplete results bundle.") from exc


def export_model(artifacts: Path, title: str = "AutoForge evaluation") -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in (
            "model.skops",
            "manifest.json",
            "input-schema.json",
            "requirements.txt",
            "README.txt",
            "predict-example.py",
            "result.json",
            "report.html",
        ):
            if name == "report.html":
                archive.writestr(
                    name, report_html(read_json(artifacts / "result.json"), title)
                )
            else:
                archive.write(artifacts / name, name)
    return output.getvalue()


def refresh_evaluation(store, experiment: dict) -> dict:
    """Expand a completed run without changing its estimator or search history."""
    from .datasets import parse_csv
    from .evaluation import build_details

    work = store.root / "runs" / experiment["id"]
    artifacts = work / "artifacts"
    result = read_json(artifacts / "result.json")
    current = versions()
    if any(
        result["versions"].get(key) != current[key] for key in (*PACKAGES, "python")
    ):
        raise ValueError(
            "Restore the saved Python/dependency versions before expanding this report."
        )
    model = load_model(artifacts / "model.skops")
    frame = parse_csv(
        (work / "dataset.csv").read_bytes(),
        id_column=result["config"].get("retention", {}).get("account"),
    )
    manifest = read_json(artifacts / "manifest.json")
    if digest((work / "dataset.csv").read_bytes()) != manifest["dataset_sha256"]:
        raise ValueError("The saved dataset checksum does not match this experiment.")
    result["details"] = build_details(model, frame, result["config"], result["schema"])
    if result["config"].get("retention"):
        # The legacy dashboard curve may have used the other class.
        curves = result["details"]["curves"]
        if curves:
            result["plots"]["roc"] = [{"fpr": x, "tpr": y} for x, y in curves[0]["roc"]]
        else:
            result["plots"].pop("roc", None)
    result = TrainingResult.model_validate(result).model_dump(
        mode="json", by_alias=True
    )
    result_bytes = canonical(result).encode()
    model_bytes = (artifacts / "model.skops").read_bytes()
    manifest["files"] = {
        "model.skops": digest(model_bytes),
        "result.json": digest(result_bytes),
    }
    # Each file is published atomically, and the database is updated last. The
    # estimator bytes are only read; a report refresh never retrains the winner.
    result_zip = io.BytesIO()
    with zipfile.ZipFile(result_zip, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", canonical(manifest))
        archive.writestr("result.json", result_bytes)
        archive.writestr("model.skops", model_bytes)
    write_bytes(artifacts / "result.json", result_bytes)
    write_json(artifacts / "manifest.json", manifest)
    write_bytes(
        artifacts / "report.html", report_html(result, experiment["name"]).encode()
    )
    write_bytes(artifacts / "results.zip", result_zip.getvalue())
    store.update(experiment["id"], result=result)
    return store.experiment(experiment["id"])
