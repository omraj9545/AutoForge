export type Column = {
  name: string;
  type: "number" | "category";
  missing: number;
  unique: number;
  flags: string[];
  suggested_task: "classification" | "regression";
  distribution: { value: string; count: number }[];
  summary: { min: number; max: number; mean: number } | null;
};
export type Dataset = {
  id: string;
  name: string;
  sha256: string;
  created_at: string;
  profile: {
    rows: number;
    columns: Column[];
    preview: Record<string, unknown>[];
    missing: number;
  };
};
import type { RenewalSettings, Backtest } from "./Renewal";
export type Config = {
  retention?: RenewalSettings;
  target: string;
  features: string[];
  task: "classification" | "regression";
  execution: "local" | "colab";
  colab_connection?: "api" | "mcp";
  budget_minutes: number;
  seed: number;
  cv_folds: number;
  test_fraction: number;
};
export type Trial = {
  family: string;
  number: number;
  status: "completed" | "failed";
  parameters: Record<string, unknown>;
  cv_mean: number | null;
  cv_std: number | null;
  fit_seconds: number | null;
  trial_seconds?: number | null;
  error: string | null;
};
export type Result = {
  experiment_id: string;
  task: string;
  metric: string;
  winner: Trial;
  baseline: Trial;
  trials: Trial[];
  test_metrics: Record<string, number | null>;
  plots: {
    retention?: Backtest;
    confusion_matrix?: number[][];
    labels?: string[];
    roc?: { fpr: number; tpr: number }[];
    predictions?: { actual: number; predicted: number; residual: number }[];
  };
  schema: { name: string; type: string }[];
  classes: string[] | null;
  train_rows: number;
  test_rows: number;
  dropped_targets: number;
  warnings: string[];
  duration_seconds: number;
  example: Record<string, unknown>;
  versions: Record<string, string>;
  details?: {
    version: number;
    generated_at: string;
    positive_class?: string | null;
    estimator: string;
    train_metrics: Record<string, number>;
    baseline_test_metrics: Record<string, number>;
    interval: {
      metric: string;
      lower: number;
      upper: number;
      resamples: number;
      sample_rows: number;
    };
    class_metrics: {
      label: string;
      precision: number;
      recall: number;
      f1: number;
      support: number;
    }[];
    probability_metrics: Record<string, number>;
    regression_statistics: Record<string, number>;
    feature_importance: {
      entries: { feature: string; importance: number; std: number }[];
      evaluated_features: number;
      total_features: number;
      sample_rows: number;
    };
    notes: string[];
  } | null;
};
export type Experiment = {
  id: string;
  dataset_id: string;
  name: string;
  config: Config;
  status: string;
  cancel_requested: number;
  created_at: string;
  updated_at: string;
  error: string | null;
  progress: {
    unreleased?: string[];
    received?: number;
    total?: number;
    stage?: string;
    current_family?: string;
    elapsed_seconds?: number;
    completed_trials?: number;
    budget_seconds?: number;
    trials?: Trial[];
  };
  result: Result | null;
};
export type Health = {
  status: string;
  version: string;
  worker: { available: boolean; active_experiment: string | null };
};
