import { useState } from "react";
import {
  ArrowUpRight,
  Download,
  FileCheck2,
  FileJson,
  Info,
  Loader2,
  Sparkles,
} from "lucide-react";
import { API, number, post } from "./api";
import type { Experiment, Result } from "./types";

export default function DetailedEvaluation({
  id,
  result,
  nonrenewal,
  updated,
  notify,
}: {
  id: string;
  result: Result;
  nonrenewal?: string;
  updated: (experiment: Experiment) => void;
  notify: (toast: { message: string; error?: boolean }) => void;
}) {
  const [busy, setBusy] = useState(false);
  const details = result.details;
  const staleOutcome = !!details && nonrenewal !== undefined &&
    details.positive_class !== nonrenewal;
  async function generate() {
    setBusy(true);
    try {
      updated(await post<Experiment>(`/experiments/${id}/report/refresh`, {}));
      notify({
        message:
          "Detailed evaluation generated. Your fitted model and predictions are unchanged.",
      });
    } catch (error) {
      notify({ message: (error as Error).message, error: true });
    } finally {
      setBusy(false);
    }
  }
  const metric = result.task === "classification" ? "Macro F1" : "RMSE";
  const diagnostic = result.task === "classification" ? "macro_f1" : "rmse";
  const baseline = details?.baseline_test_metrics[diagnostic];
  const improvement =
    baseline == null
      ? null
      : result.task === "classification"
        ? result.test_metrics[diagnostic]! - baseline
        : baseline - result.test_metrics[diagnostic]!;
  return (
    <section className="detailed-evaluation panel">
      <div className="detailed-report-header">
        <div className="step-icon purple">
          <FileCheck2 size={23} />
        </div>
        <div>
          <h2>Model evaluation report</h2>
          <p>
            Validation, model selection, error analysis, feature importance, and
            reproducibility settings.
          </p>
        </div>
      </div>
      {details ? (
        <>
          <div className="report-highlights">
            <div>
              <span>Test {metric} · 95% bootstrap interval</span>
              <strong>
                {number(details.interval.lower, 4)} –{" "}
                {number(details.interval.upper, 4)}
              </strong>
              <small>Fixed-model test-sample uncertainty</small>
            </div>
            <div>
              <span>Improvement over dummy baseline</span>
              <strong>
                {improvement == null
                  ? "—"
                  : `${improvement >= 0 ? "+" : ""}${number(improvement, 4)}`}
              </strong>
              <small>
                {metric}{" "}
                {result.task === "classification"
                  ? "points gained"
                  : "units reduced"}{" "}
                on the test set
              </small>
            </div>
            <div>
              <span>Permutation feature importance</span>
              <strong>
                {details.feature_importance.evaluated_features} /{" "}
                {details.feature_importance.total_features} features
              </strong>
              <small>
                {details.feature_importance.sample_rows} sampled test rows · 3
                shuffles
              </small>
            </div>
          </div>
          <div className="report-contents">
            <span>Included in your report</span>
            <p>
              {result.task === "classification"
                ? "Per-class precision, recall, F1 and support · Confusion matrix · ROC and precision–recall curves · Probability quality · Binary calibration and threshold tradeoffs"
                : "Actual versus predicted · Residual plots and distribution · Bias and absolute-error diagnostics · Largest prediction errors"}
            </p>
            <p>
              Train/test/baseline comparison · Bootstrap interval · Data quality
              · Feature importance · Full parameters · Complete trial history
            </p>
          </div>
        </>
      ) : (
        <div className="info-box">
          <Info size={18} />
          <p>
            This saved run predates detailed diagnostics. Generate its extended
            evaluation using the existing fitted model. Model search is not
            rerun, and recorded scores and predictions are preserved.
          </p>
        </div>
      )}
      {staleOutcome && (
        <div className="panel-footnote" role="status">
          <Info size={17} />
          <p>
            This report measures <strong>{details?.positive_class ?? "another outcome"}</strong> as positive.
            Refresh the curves, calibration and thresholds for <strong>{nonrenewal}</strong> using
            the saved model. Predictions and outreach rankings stay the same.
          </p>
        </div>
      )}
      {busy && (
        <p className="report-progress" role="status">
          <Loader2 size={15} className="spin" />
          Computing held-out diagnostics. The current feature analysis finishes
          before the diagnostic budget stops.
        </p>
      )}
      <div className="report-actions">
        {(!details || staleOutcome) && (
          <button
            className="button primary"
            disabled={busy}
            onClick={() => void generate()}
          >
            {busy ? (
              <Loader2 size={15} className="spin" />
            ) : (
              <Sparkles size={15} />
            )}
            {staleOutcome ? "Refresh retention report" : "Generate detailed evaluation"}
          </button>
        )}
        <a
          className={`button ${details ? "primary" : "secondary"}`}
          href={`${API}/experiments/${id}/report?download=false`}
          target="_blank"
          rel="noreferrer"
        >
          View {details ? "detailed" : "current"} report
          <ArrowUpRight size={15} />
        </a>
        <a
          className="button secondary"
          href={`${API}/experiments/${id}/report`}
        >
          <Download size={15} />
          Download HTML
        </a>
        <a
          className="button secondary"
          href={`${API}/experiments/${id}/report?format=json`}
        >
          <FileJson size={15} />
          JSON
        </a>
      </div>
      <p className="form-hint">
        Self-contained HTML, ready to share. Open the report and use Print →
        Save as PDF for a document copy. Diagnostic intervals are not individual
        prediction intervals.
      </p>
    </section>
  );
}
