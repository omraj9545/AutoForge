from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .common import rank_candidates
from .evaluation import EvaluationDetails
from .retention import RenewalSettings


class ExperimentCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    retention: RenewalSettings | None = None
    dataset_id: str
    name: str = Field(min_length=1, max_length=100)
    target: str
    features: list[str]
    task: Literal["classification", "regression"]
    execution: Literal["local", "colab"] = "local"
    budget_minutes: Literal[5, 15, 30] = 5
    colab_connection: Literal["mcp", "api"] | None = None
    colab_consent: Literal["train_in_colab"] | None = None

    @model_validator(mode="after")
    def validate_colab_consent(self):
        if self.execution == "colab" and self.colab_consent != "train_in_colab":
            raise ValueError("Colab training requires explicit train_in_colab consent.")
        if self.execution == "local" and (
            self.colab_consent is not None or self.colab_connection is not None
        ):
            raise ValueError("Colab consent only applies to Google Colab training.")
        return self


class ColabRetry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    dataset_id: str
    consent: Literal["train_in_colab"]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: list[dict[str, Any]] = Field(min_length=1, max_length=1000)


class TrialResult(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    family: Literal[
        "baseline", "linear", "random_forest", "extra_trees", "gradient_boosting"
    ]
    number: int = Field(ge=0)
    parameters: dict[str, Any]
    status: Literal["completed", "failed"]
    cv_mean: float | None = None
    cv_std: float | None = None
    fit_seconds: float | None = Field(ge=0)
    trial_seconds: float | None = Field(default=None, ge=0)
    error: str | None = None
    cv_scores: list[float] | None = None
    train_cv_scores: list[float] | None = None

    @model_validator(mode="after")
    def scores_present(self):
        if self.fit_seconds is None and (
            self.status == "completed" or self.trial_seconds is None
        ):
            raise ValueError("Missing trial timing.")
        if self.status == "completed" and (self.cv_mean is None or self.cv_std is None):
            raise ValueError("Completed trials require CV scores.")
        for scores in (self.cv_scores, self.train_cv_scores):
            if scores is not None and (self.status != "completed" or len(scores) != 3):
                raise ValueError(
                    "Fold diagnostics require three scores for a completed trial."
                )
        return self


class TrainingResult(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    experiment_id: str
    task: Literal["classification", "regression"]
    metric: Literal["macro_f1", "rmse", "precision_at_capacity"]
    winner: TrialResult
    baseline: TrialResult
    trials: list[TrialResult] = Field(min_length=1, max_length=10000)
    test_metrics: dict[str, float | None]
    plots: dict[str, Any]
    input_schema: list[dict[str, str]] = Field(alias="schema")
    classes: list[str] | None
    train_rows: int = Field(ge=1)
    test_rows: int = Field(ge=1)
    dropped_targets: int = Field(ge=0)
    warnings: list[str]
    duration_seconds: float = Field(ge=0)
    versions: dict[str, str]
    config: dict[str, Any]
    example: dict[str, Any]
    details: EvaluationDetails | None = None

    @model_validator(mode="after")
    def valid_selection(self):
        completed = rank_candidates([t.model_dump() for t in self.trials], self.task)
        if not completed:
            raise ValueError("No successful trained candidate.")
        if self.winner.model_dump() != completed[0] or self.metric != (
            "precision_at_capacity"
            if self.config.get("retention")
            else "macro_f1"
            if self.task == "classification"
            else "rmse"
        ):
            raise ValueError("Winner does not match the cross-validation ranking.")
        if self.baseline.family != "baseline" or any(
            t.family == "baseline" for t in self.trials
        ):
            raise ValueError(
                "The dummy baseline is separate from competing candidates."
            )
        if len({t.number for t in self.trials}) != len(self.trials):
            raise ValueError("Trial numbers must be unique.")
        required = (
            {"accuracy", "macro_precision", "macro_recall", "macro_f1", "roc_auc"}
            if self.task == "classification"
            else {"rmse", "mae", "r2"}
        )
        if self.config.get("retention"):
            required.add("precision_at_capacity")
        if set(self.test_metrics) != required:
            raise ValueError("Unexpected evaluation metrics for this task.")
        if self.task == "classification":
            if not self.classes or len(set(self.classes)) != len(self.classes):
                raise ValueError("Classification results require unique class labels.")
            if any(
                value is not None and not 0 <= value <= 1
                for value in self.test_metrics.values()
            ):
                raise ValueError("Classification metrics must be between zero and one.")
            matrix = self.plots.get("confusion_matrix")
            if (
                self.plots.get("labels") != self.classes
                or not isinstance(matrix, list)
                or len(matrix) != len(self.classes)
            ):
                raise ValueError("Invalid confusion matrix labels.")
            if any(
                not isinstance(row, list)
                or len(row) != len(self.classes)
                or any(type(v) is not int or v < 0 for v in row)
                for row in matrix
            ):
                raise ValueError("Invalid confusion matrix counts.")
            if sum(sum(row) for row in matrix) != self.test_rows:
                raise ValueError(
                    "Confusion matrix does not account for the test partition."
                )
        elif (
            self.classes is not None
            or self.test_metrics["rmse"] is None
            or self.test_metrics["rmse"] < 0
            or self.test_metrics["mae"] is None
            or self.test_metrics["mae"] < 0
        ):
            raise ValueError("Invalid regression results.")
        if len(self.input_schema) == 0 or any(
            set(c) != {"name", "type"} or c["type"] not in {"number", "category"}
            for c in self.input_schema
        ):
            raise ValueError("Invalid input feature schema.")
        return self
