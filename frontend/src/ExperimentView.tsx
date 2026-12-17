import { useEffect, useState } from "react";
import {
  ArrowLeft,
  CheckCircle2,
  Cloud,
  Code2,
  Download,
  ExternalLink,
  FlaskConical,
  Info,
  Loader2,
  Monitor,
  Play,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Square,
  Zap,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { API, modelName, number, post, request } from "./api";
import type { Dataset, Experiment, Trial } from "./types";
import { Status } from "./App";
import {RenewalReview} from "./Renewal";
import { ColabProgress } from "./ColabProgress";
import DetailedEvaluation from "./DetailedEvaluation";

type Props = {
  id: string;
  datasets: Dataset[];
  refresh: () => Promise<void>;
  notify: (toast: { message: string; error?: boolean }) => void;
  back: () => void;
  retry: (experiment: Experiment) => void;
};

export default function ExperimentView({
  id,
  datasets,
  refresh,
  notify,
  back,
  retry,
}: Props) {
  const [experiment, setExperiment] = useState<Experiment | null>(null);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [tab, setTab] = useState("evaluation");
  const [busy, setBusy] = useState(false);
  const [predictionText, setPredictionText] = useState("[]");
  const [predictionResult, setPredictionResult] = useState<unknown>(null);
  const [predictionError, setPredictionError] = useState("");
  const [predicting, setPredicting] = useState(false);
  useEffect(() => {
    let mounted = true;
    setExperiment(null);
    setError("");
    setTab("evaluation");
    setPredictionResult(null);
    let timer: ReturnType<typeof setTimeout> | undefined;
    const load = async () => {
      try {
        const data = await request<Experiment>(`/experiments/${id}`);
        if (mounted) {
          setExperiment((prior) =>
            prior?.status === "completed" && data.status !== "completed" ? prior : data,
          );
          setError("");
          if (!["queued", "running", "colab_running"].includes(data.status)) return;
        }
      } catch (e) {
        if (mounted) setError((e as Error).message);
      }
      if (mounted) timer = setTimeout(load, 2000);
    };
    void load();
    return () => {
      mounted = false;
      clearTimeout(timer);
    };
  }, [id, attempt]);
  const direct = experiment?.config.colab_connection === "api";
  const result = experiment?.result;
  const hasResult = !!result;
  useEffect(() => {
    if (result) setPredictionText(JSON.stringify([result.example], null, 2));
  }, [id, hasResult]);
  async function cancel() {
    setBusy(true);
    try {
      setExperiment(await post<Experiment>(`/experiments/${id}/cancel`, {}));
      await refresh();
      notify({ message: "Cancellation requested." });
    } catch (e) {
      notify({ message: (e as Error).message, error: true });
    } finally {
      setBusy(false);
    }
  }
  async function retryColab(datasetId: string) {
    setBusy(true);
    try {
      const updated = await post<Experiment>(`/experiments/${id}/colab-${direct ? "api" : "mcp"}`, {
        dataset_id: datasetId,
        consent: "train_in_colab",
      });
      setExperiment(updated);
      setAttempt((n) => n + 1);
      await refresh();
    } catch (e) {
      notify({ message: (e as Error).message, error: true });
    } finally {
      setBusy(false);
    }
  }
  async function runPrediction() {
    setPredicting(true);
    setPredictionError("");
    setPredictionResult(null);
    try {
      const records = JSON.parse(predictionText);
      if (!Array.isArray(records))
        throw new Error("Enter a JSON array of feature records.");
      setPredictionResult(await post(`/models/${id}/predict`, { records }));
    } catch (e) {
      setPredictionError((e as Error).message);
    } finally {
      setPredicting(false);
    }
  }
  if (!experiment)
    return (
      <>
        <button className="back-link" onClick={back}>
          <ArrowLeft size={16} />
          All experiments
        </button>
        {error ? (
          <div className="alert error">{error}</div>
        ) : (
          <div className="loading">
            <Loader2 className="spin" />
            Opening experiment…
          </div>
        )}
      </>
    );
  const local = experiment.config.execution === "local";
  const dataset = datasets.find((d) => d.id === experiment.dataset_id);
  const running = ["queued", "running"].includes(experiment.status);
  const remote = experiment.status === "colab_running";
  const canRetryColab = !local && ["failed", "cancelled", "colab_ready"].includes(experiment.status);
  const tooLarge = experiment.progress.stage === "too_large";
  const trials = result?.trials || experiment.progress.trials || [];
  const legacyTiming = trials.some(
    (t) => t.status === "completed" && t.trial_seconds == null,
  );
  const tieTime = (t: Trial) =>
    (legacyTiming ? (t.trial_seconds ?? t.fit_seconds) : t.fit_seconds) ??
    Infinity;
  const successful = trials
    .filter((t) => t.status === "completed")
    .sort((a, b) =>
      experiment.config.task === "classification"
        ? b.cv_mean! - a.cv_mean! || tieTime(a) - tieTime(b)
        : a.cv_mean! - b.cv_mean! || tieTime(a) - tieTime(b),
    );
  const familyBest = [...new Set(successful.map((t) => t.family))].map(
    (family) => successful.find((t) => t.family === family)!,
  );
  const chartData = familyBest.map((trial) => ({
    name: modelName(trial.family),
    score: trial.cv_mean,
    deviation: trial.cv_std,
  }));
  const budgetPercent = Math.min(
    97,
    ((experiment.progress.elapsed_seconds || 0) /
      (experiment.config.budget_minutes * 60)) *
      100,
  );

  return (
    <>
      <button className="back-link" onClick={back}>
        <ArrowLeft size={16} />
        All experiments
      </button>
      <div className="detail-heading">
        <div>
          <div className="eyebrow">
            EXPERIMENT / {id.slice(0, 8).toUpperCase()}
          </div>
          <h1>{experiment.name}</h1>
          <div className="detail-meta">
            <span>{dataset?.name || "Dataset"}</span>
            <i /> <span className="task-label">{experiment.config.task}</span>
            <i />
            <span className="location-label">
              {local ? <Monitor size={14} /> : <Cloud size={14} />}
              {local ? "Local training" : direct ? "Google Colab API" : "Google Colab MCP"}
            </span>
            <Status value={experiment.status} />
          </div>
        </div>
        <div className="heading-actions">
          {(running || (remote && experiment.progress.stage !== "verifying")) && (
            <button
              className="button secondary"
              disabled={busy || !!experiment.cancel_requested}
              onClick={() => void cancel()}
            >
              <Square size={14} />
              {experiment.cancel_requested ? "Cancelling…" : "Cancel training"}
            </button>
          )}
          {local && ["failed", "cancelled"].includes(experiment.status) && (
            <button
              className="button primary"
              onClick={() => retry(experiment)}
            >
              <RotateCcw size={16} />
              Retry experiment
            </button>
          )}
          {result && (
            <a
              className="button primary"
              href={`${API}/experiments/${id}/export`}
            >
              <Download size={16} />
              Export model
            </a>
          )}
        </div>
      </div>
      {error && <div className="alert error">{error}</div>}
      {experiment.error && (
        <div className="alert error" role="alert">
          <Info size={18} />
          <span>{experiment.error}</span>
        </div>
      )}
      {running && (
        <section className="panel progress-panel">
          <div className="progress-title">
            <div className="progress-symbol">
              <Loader2 size={25} className="spin" />
            </div>
            <div>
              <h2>
                {experiment.status === "queued"
                  ? "Experiment queued"
                  : experiment.progress.stage === "diagnostics"
                    ? "Generating the evaluation report."
                    : experiment.progress.stage === "finalizing"
                      ? "Evaluating the selected model."
                      : "Evaluating candidate models."}
              </h2>
              <p>
                {experiment.status === "queued"
                  ? "The local worker processes one experiment at a time. Training starts automatically."
                  : experiment.progress.stage === "diagnostics"
                    ? "Model search has finished. Computing uncertainty, error analysis, and feature importance."
                    : experiment.progress.current_family
                      ? `Working on ${modelName(experiment.progress.current_family).toLowerCase()}. You can leave this page while training continues.`
                      : "Preparing the dataset and baseline evaluation."}
              </p>
            </div>
            <span className="stage-pill">
              {experiment.progress.stage || experiment.status}
            </span>
          </div>
          <div className="progress-track">
            <div
              style={{
                width:
                  experiment.status === "queued"
                    ? "3%"
                    : `${Math.max(5, budgetPercent)}%`,
              }}
            />
          </div>
          <div className="progress-footer">
            <span>
              <strong>{experiment.progress.completed_trials || 0}</strong>{" "}
              trials finished
            </span>
            <span>
              {number((experiment.progress.elapsed_seconds || 0) / 60, 1)} /{" "}
              {experiment.config.budget_minutes} min search budget
            </span>
          </div>
          <p className="form-hint">
            Progress reflects elapsed search time. The active fit and final
            evaluation may extend beyond the budget.
          </p>
        </section>
      )}
      {experiment.progress.unreleased?.length && (
        <div className="error-banner" role="alert">
          AutoForge could not confirm shutdown of {experiment.progress.unreleased.join(", ")}.
          Check active sessions in Google Colab and stop any remaining runtime.
        </div>
      )}
      {remote && <ColabProgress experiment={experiment} />}
      {canRetryColab && (
        <section className="panel colab-panel">
          <div className="colab-heading">
            <h2>{tooLarge ? "Local training available" : experiment.status === "cancelled" ? "Training cancelled" : "Colab training"}</h2>
            {tooLarge ? (
              <button className="button primary" onClick={() =>
                retry({ ...experiment, config: { ...experiment.config, execution: "local" } })}>
                <Monitor size={16} /> Train locally
              </button>
            ) : (
              <button className="button primary" disabled={busy} onClick={() => void retryColab(experiment.dataset_id)}>
                {busy ? <Loader2 className="spin" size={16} /> : <RotateCcw size={16} />}
                Retry training
              </button>
            )}
          </div>
          <p className="colab-caption">
            {tooLarge
              ? "Review the same settings in a new local experiment. Training starts when you confirm."
              : direct ? <>Retrying sends the full <strong>{dataset?.name || "CSV"}</strong> to a new Colab CPU runtime through the API.</>
              : <>Retrying sends the full <strong>{dataset?.name || "CSV"}</strong> to a new Colab notebook. Keep it private and open, and approve any Google prompts.</>}
          </p>
        </section>
      )}
      <div className="detail-tabs tabs">
        <button
          className={tab === "evaluation" ? "active" : ""}
          onClick={() => setTab("evaluation")}
        >
          <ActivityIcon />
          Evaluation
        </button>
        <button
          className={tab === "trials" ? "active" : ""}
          onClick={() => setTab("trials")}
        >
          <FlaskConical size={16} />
          Trial history<span className="count-pill">{remote ? (experiment.progress.completed_trials ?? "…") : trials.length}</span>
        </button>
        <button
          className={tab === "predictions" ? "active" : ""}
          onClick={() => setTab("predictions")}
          disabled={!result}
        >
          <Zap size={16} />
          Predictions
        </button>
        <button
          className={tab === "configuration" ? "active" : ""}
          onClick={() => setTab("configuration")}
        >
          <Code2 size={16} />
          Configuration
        </button>
      </div>
      {tab === "evaluation" &&
        (result ? (
          <>
            {experiment.config.retention && <RenewalReview key={id} experiment={experiment}/>}
            <div className="winner-banner">
              <div>
                <span>Selected model</span>
                <h2>{modelName(result.winner.family)}</h2>
              </div>
              {[
                ["Cross-validation", result.winner.cv_mean],
                ["Baseline CV", result.baseline.cv_mean],
                ["Held-out test", result.test_metrics[result.metric]],
              ].map(([label, value]) => (
                <div key={label} className="winner-score">
                  <span>{label} · {result.metric === "precision_at_capacity" ? "Precision at capacity" : result.metric === "macro_f1" ? "Macro F1" : "RMSE"}</span>
                  <strong>{number(Number(value), 4)}</strong>
                </div>
              ))}
            </div>
            <div className="metric-grid">
              {Object.entries(result.test_metrics).map(([key, value]) => (
                <div className="metric-card" key={key}>
                  <span>
                    {key
                      .replace(/_/g, " ")
                      .replace("r2", "R²")
                      .replace("rmse", "RMSE")
                      .replace("mae", "MAE")
                      .replace("roc auc", "ROC AUC")}
                  </span>
                  <strong>{number(value, 4)}</strong>
                  <small>On {result.test_rows} held-out test rows</small>
                </div>
              ))}
            </div>
            <div className="evaluation-grid">
              <section className="panel chart-panel">
                <div className="section-heading">
                  <div>
                    <h2>Model comparison</h2>
                    <p>Best cross-validation score per algorithm.</p>
                  </div>
                  <span className="subtle-pill">
                    {result.metric !== "rmse"
                      ? "HIGHER IS BETTER"
                      : "LOWER IS BETTER"}
                  </span>
                </div>
                <div className="chart-wrap">
                  <ResponsiveContainer width="100%" height={255}>
                    <BarChart
                      data={chartData}
                      layout="vertical"
                      margin={{ left: 5, right: 20, bottom: 5 }}
                    >
                      <CartesianGrid
                        strokeDasharray="3 3"
                        horizontal={false}
                        stroke="#edf0f5"
                      />
                      <XAxis type="number" tick={{ fontSize: 11 }} />
                      <YAxis
                        type="category"
                        dataKey="name"
                        width={110}
                        tick={{ fontSize: 11 }}
                        axisLine={false}
                        tickLine={false}
                      />
                      <Tooltip
                        formatter={(value) => number(Number(value), 4)}
                      />
                      <Bar
                        dataKey="score"
                        fill="#80d8cc"
                        radius={[0, 5, 5, 0]}
                        maxBarSize={27}
                        name={result.metric}
                      />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div className="baseline-note">
                  Dummy baseline:{" "}
                  <strong>
                    {number(result.baseline.cv_mean, 4)}{" "}
                    {result.metric.replace(/_/g, " ")}
                  </strong>
                </div>
              </section>
              <section className="panel chart-panel">
                <div className="section-heading">
                  <div>
                    <h2>
                      {result.task === "classification"
                        ? "Confusion matrix"
                        : "Actual vs predicted"}
                    </h2>
                    <p>
                      {result.task === "classification"
                        ? "Rows are actual labels; columns are predictions."
                        : "Each point is a held-out test prediction."}
                    </p>
                  </div>
                </div>
                {result.task === "classification" ? (
                  <div className="confusion-scroll">
                    <table className="confusion">
                      <thead>
                        <tr>
                          <th />
                          <th colSpan={result.classes?.length}>PREDICTED</th>
                        </tr>
                        <tr>
                          <th>ACTUAL</th>
                          {result.plots.labels?.map((label) => (
                            <th key={label}>{label}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {result.plots.confusion_matrix?.map((row, index) => (
                          <tr key={index}>
                            <th>{result.plots.labels?.[index]}</th>
                            {row.map((value, col) => (
                              <td
                                key={col}
                                className={index === col ? "diagonal" : ""}
                                style={{ opacity: value ? 1 : 0.55 }}
                              >
                                {value}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <ResponsiveContainer width="100%" height={280}>
                    <ScatterChart
                      margin={{ left: 10, right: 20, top: 10, bottom: 20 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#edf0f5" />
                      <XAxis
                        dataKey="actual"
                        name="Actual"
                        type="number"
                        tick={{ fontSize: 10 }}
                        label={{
                          value: "Actual",
                          position: "insideBottom",
                          offset: -15,
                          fontSize: 11,
                        }}
                      />
                      <YAxis
                        dataKey="predicted"
                        name="Predicted"
                        type="number"
                        tick={{ fontSize: 10 }}
                      />
                      <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                      <Scatter
                        data={result.plots.predictions}
                        fill="#80d8cc"
                        fillOpacity={0.65}
                      />
                    </ScatterChart>
                  </ResponsiveContainer>
                )}
              </section>
            </div>
            {result.plots.roc && (
              <section className="panel chart-panel secondary-chart">
                <div className="section-heading">
                  <div>
                    <h2>ROC curve</h2>
                    <p>
                      Positive outcome {result.details?.positive_class ?? result.classes?.[1]} · Held-out
                      predictions
                    </p>
                  </div>
                </div>
                <ResponsiveContainer width="100%" height={240}>
                  <LineChart data={result.plots.roc}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis
                      type="number"
                      dataKey="fpr"
                      name="False positive rate"
                      tick={{ fontSize: 11 }}
                    />
                    <YAxis
                      type="number"
                      dataKey="tpr"
                      domain={[0, 1]}
                      tick={{ fontSize: 11 }}
                    />
                    <Tooltip />
                    <Line
                      dataKey="tpr"
                      stroke="#80d8cc"
                      dot={false}
                      strokeWidth={2}
                      name="True positive rate"
                    />
                  </LineChart>
                </ResponsiveContainer>
              </section>
            )}
            {result.task === "regression" && (
              <section className="panel chart-panel secondary-chart">
                <div className="section-heading">
                  <div>
                    <h2>Residuals</h2>
                    <p>
                      Actual minus predicted. Inspect for systematic patterns.
                    </p>
                  </div>
                </div>
                <ResponsiveContainer width="100%" height={240}>
                  <ScatterChart>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis
                      dataKey="predicted"
                      type="number"
                      name="Predicted"
                      tick={{ fontSize: 11 }}
                    />
                    <YAxis
                      dataKey="residual"
                      type="number"
                      name="Residual"
                      tick={{ fontSize: 11 }}
                    />
                    <Tooltip />
                    <Scatter
                      data={result.plots.predictions}
                      fill="#20a98f"
                      fillOpacity={0.6}
                    />
                  </ScatterChart>
                </ResponsiveContainer>
              </section>
            )}
            <DetailedEvaluation
              id={id}
              result={result}
              nonrenewal={experiment.config.retention?.positive}
              updated={setExperiment}
              notify={notify}
            />
            <div className="notes-panel">
              <h3>
                <Info size={16} />
                Know your model’s limits
              </h3>
              {result.warnings.map((note) => (
                <p key={note}>{note}</p>
              ))}
            </div>
          </>
        ) : (
          <div className="panel evaluation-pending">
            <div className="empty-icon">
              <Sparkles size={27} />
            </div>
            <h3>Evaluation pending</h3>
            <p>
              {remote ? "AutoForge will open the evaluation here after it imports and verifies the model."
                : running
                  ? "Evaluation appears here once the search finishes and the winning model is tested."
                  : canRetryColab
                    ? "Evaluation is available after training completes."
                    : "This run did not produce a completed model. Create a new experiment to try again."}
            </p>
            <div className="validation-chips">
              <span>{experiment.config.retention?"Monthly holdout":"80/20 holdout"}</span>
              <span>{experiment.config.retention ? "3 expanding monthly folds" : "3-fold cross-validation"}</span>
              <span>Seed 42</span>
            </div>
          </div>
        ))}
      {tab === "trials" && (
        <section className="panel">
          <div className="panel-title">
            <h2>Every attempt, in context</h2>
            <p>
              Rankings use cross-validation scores. Test metrics never influence
              model selection.
            </p>
          </div>
          {trials.length ? (
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Trial</th>
                    <th>Algorithm</th>
                    <th>Status</th>
                    <th>CV mean ± std</th>
                    <th>Fit (s)</th>
                    <th>Total CV (s)</th>
                    <th>Parameters</th>
                  </tr>
                </thead>
                <tbody>
                  {[...trials].reverse().map((trial) => (
                    <TrialRow
                      key={trial.number}
                      trial={trial}
                      winner={result?.winner.number === trial.number}
                    />
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="empty">
              <FlaskConical size={25} />
              <h3>{remote ? "Trial history pending" : "No trials recorded yet"}</h3>
              <p>
                {remote
                  ? "The full trial history will be available automatically after the model is verified."
                  : "Completed and failed trials appear here after training."}
              </p>
            </div>
          )}
        </section>
      )}
      {tab === "predictions" && result && (
        <>
          <div className="section-heading">
            <div>
              <h2>Meet your model in the real world.</h2>
              <p>
                Send feature records through the complete fitted preprocessing
                pipeline.
              </p>
            </div>
          </div>
          <div className="prediction-grid">
            <section className="panel prediction-panel">
              <div className="editor-heading">
                <span>
                  <Code2 size={16} />
                  INPUT RECORDS
                </span>
                <button
                  className="link-button"
                  onClick={() =>
                    setPredictionText(JSON.stringify([result.example], null, 2))
                  }
                >
                  Reset example
                </button>
              </div>
              <label className="sr-only" htmlFor="prediction-input">
                Prediction input JSON
              </label>
              <textarea
                id="prediction-input"
                spellCheck={false}
                value={predictionText}
                onChange={(e) => setPredictionText(e.target.value)}
              />
              <div className="prediction-footer">
                <span>JSON array · 1–1,000 records · nulls allowed</span>
                <button
                  className="button primary"
                  disabled={predicting}
                  onClick={() => void runPrediction()}
                >
                  {predicting ? (
                    <Loader2 size={15} className="spin" />
                  ) : (
                    <Play size={15} />
                  )}
                  {predicting ? "Predicting…" : "Run prediction"}
                </button>
              </div>
            </section>
            <section className="panel prediction-panel">
              <div className="editor-heading">
                <span>
                  <Sparkles size={16} />
                  MODEL RESPONSE
                </span>
              </div>
              {predictionError ? (
                <div className="alert error" role="alert">
                  {predictionError}
                </div>
              ) : predictionResult ? (
                <pre className="prediction-output">
                  {JSON.stringify(predictionResult, null, 2)}
                </pre>
              ) : (
                <div className="response-placeholder">
                  <div className="step-icon purple">
                    <Zap size={23} />
                  </div>
                  <h3>A prediction is one click away.</h3>
                  <p>
                    We’ve filled in a real example from the test set. Change its
                    features to explore your model.
                  </p>
                </div>
              )}
            </section>
          </div>
          <section className="panel api-example">
            <div className="section-heading">
              <div>
                <h2>Make it part of your workflow.</h2>
                <p>This endpoint runs locally while AutoForge is open.</p>
              </div>
              <a
                className="link-button"
                href="/docs"
                target="_blank"
                rel="noreferrer"
              >
                API reference
                <ExternalLink size={13} />
              </a>
            </div>
            <code>POST /api/v1/models/{id}/predict</code>
            <pre>{JSON.stringify({ records: [result.example] }, null, 2)}</pre>
            <p className="form-hint">
              Include every selected feature, omit the target, and use JSON
              numbers for numeric fields. Unknown categorical values are
              supported.
            </p>
          </section>
        </>
      )}
      {tab === "configuration" && (
        <div className="configuration-grid">
          <section className="panel settings-panel">
            <h2>Experiment recipe</h2>
            <dl>
              <dt>Dataset</dt>
              <dd>{dataset?.name}</dd>
              <dt>Target</dt>
              <dd>
                <code>{experiment.config.target}</code>
              </dd>
              <dt>Task</dt>
              <dd className="task-label">{experiment.config.task}</dd>
              <dt>Training location</dt>
              <dd>{local ? "This computer" : direct ? "Google Colab API" : "Google Colab notebook"}</dd>
              <dt>Search budget</dt>
              <dd>{experiment.config.budget_minutes} minutes</dd>
              <dt>Validation</dt>
              <dd>{experiment.config.retention?"Three expanding monthly folds · Latest complete month held out":"80/20 split · 3-fold CV · Seed 42"}</dd>
              <dt>Selection</dt>
              <dd>
                {experiment.config.retention ? "Highest precision at capacity" : experiment.config.task === "classification"
                  ? "Highest macro F1"
                  : "Lowest RMSE"}
                {legacyTiming
                  ? " · total CV duration breaks ties"
                  : " · fit time breaks ties"}
              </dd>
              <dt>Features</dt>
              <dd>{experiment.config.features.join(", ")}</dd>
            </dl>
          </section>
          <section className="panel settings-panel">
            <h2>Preprocessing & reproducibility</h2>
            <div className="recipe-list">
              <p>
                <CheckCircle2 size={16} />
                Numeric median imputation
              </p>
              <p>
                <CheckCircle2 size={16} />
                Categorical missing-value markers
              </p>
              <p>
                <CheckCircle2 size={16} />
                One-hot encoding, capped at 32 categories per feature
              </p>
              <p>
                <CheckCircle2 size={16} />
                Scaling for linear models
              </p>
              <p>
                <ShieldCheck size={16} />
                Preprocessing fitted independently in each fold
              </p>
            </div>
            {result && (
              <>
                <h3>Environment</h3>
                <pre className="versions">
                  {JSON.stringify(result.versions, null, 2)}
                </pre>
                <p className="form-hint">
                  The model export includes its environment versions and a
                  standalone prediction example.
                </p>
              </>
            )}
          </section>
        </div>
      )}
      <footer>
        <span>
          <ShieldCheck size={14} />
          {local ? "Local training" : "Google Colab training"} · Local predictions
        </span>
        <span>Experiment settings are immutable.</span>
      </footer>
    </>
  );
}

function ActivityIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
      <path
        d="M2 12V8m4 4V4m4 8V6m4 6V2"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
      />
    </svg>
  );
}
function TrialRow({ trial, winner }: { trial: Trial; winner: boolean }) {
  return (
    <tr>
      <td>
        <span className="muted">#{trial.number + 1}</span>
      </td>
      <td>
        <strong>{modelName(trial.family)}</strong>
        {winner && (
          <span className="best-pill">
            <Sparkles size={11} />
            Best
          </span>
        )}
      </td>
      <td>
        <Status value={trial.status} />
      </td>
      <td>
        {trial.status === "completed" ? (
          `${number(trial.cv_mean, 4)} ± ${number(trial.cv_std, 4)}`
        ) : (
          <span className="trial-error">{trial.error}</span>
        )}
      </td>
      <td>
        {number(trial.trial_seconds == null ? null : trial.fit_seconds, 3)}
      </td>
      <td>{number(trial.trial_seconds ?? trial.fit_seconds, 3)}</td>
      <td>
        <code className="parameter-text">
          {Object.keys(trial.parameters).length
            ? JSON.stringify(trial.parameters)
            : "Defaults"}
        </code>
      </td>
    </tr>
  );
}
