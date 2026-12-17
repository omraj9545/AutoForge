"""Self-contained evaluation reports. All content is escaped; no JavaScript."""

from __future__ import annotations

import html
import json

from .common import rank_candidates


def esc(value):
    return html.escape(str(value), quote=True)


def fmt(value, digits=4):
    return "—" if value is None else f"{value:,.{digits}f}"


NAMES = {
    "linear": "Linear model",
    "random_forest": "Random forest",
    "extra_trees": "Extra trees",
    "gradient_boosting": "Gradient boosting",
    "baseline": "Dummy baseline",
}
METRICS = {
    "accuracy": "Accuracy",
    "macro_precision": "Macro precision",
    "macro_recall": "Macro recall",
    "precision_at_capacity": "Precision at review capacity",
    "macro_f1": "Macro F1",
    "roc_auc": "ROC AUC",
    "rmse": "RMSE",
    "mae": "MAE",
    "r2": "R²",
    "log_loss": "Log loss",
    "brier_score": "Brier score",
    "balanced_accuracy": "Balanced accuracy",
    "weighted_f1": "Weighted F1",
}


def table(headers, rows, css=""):
    return (
        f'<div class="table-wrap"><table class="{esc(css)}"><thead><tr>'
        + "".join(f"<th>{esc(h)}</th>" for h in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def plot(points, title, x_label, y_label, *, unit=False, diagonal=False, scatter=False):
    if not points:
        return "<p>No eligible observations for this plot.</p>"
    xs, ys = zip(*points)
    xmin, xmax, ymin, ymax = (
        (0, 1, 0, 1) if unit else (min(xs), max(xs), min(ys), max(ys))
    )
    if not unit:
        if diagonal:
            xmin = ymin = min(xmin, ymin)
            xmax = ymax = max(xmax, ymax)
        xp, yp = (xmax - xmin or 1) * 0.06, (ymax - ymin or 1) * 0.08
        xmin, xmax, ymin, ymax = xmin - xp, xmax + xp, ymin - yp, ymax + yp

    def xy(x, y):
        return 62 + (x - xmin) / (xmax - xmin or 1) * 478, 270 - (y - ymin) / (
            ymax - ymin or 1
        ) * 234

    body = ""
    for i in range(5):
        x, y = xmin + i / 4 * (xmax - xmin), ymin + i / 4 * (ymax - ymin)
        px, py = xy(x, y)
        body += f'<path d="M{px:.2f} 36V270 M62 {py:.2f}H540" stroke="#e8edf5" fill="none"/><text x="{px:.2f}" y="290" text-anchor="middle">{x:.3g}</text><text x="54" y="{py + 4:.2f}" text-anchor="end">{y:.3g}</text>'
    if diagonal:
        a, b = (
            xy(max(xmin, ymin), max(xmin, ymin)),
            xy(min(xmax, ymax), min(xmax, ymax)),
        )
        body += f'<path d="M{a[0]:.2f} {a[1]:.2f}L{b[0]:.2f} {b[1]:.2f}" stroke="#a5bfbc" stroke-dasharray="5 4"/>'
    if scatter:
        body += "".join(
            f'<circle cx="{xy(x, y)[0]:.2f}" cy="{xy(x, y)[1]:.2f}" r="3" fill="#6cd2c4" opacity=".55"><title>{x:.4g}, {y:.4g}</title></circle>'
            for x, y in points
        )
    else:
        coordinates = " ".join(
            f"{xy(x, y)[0]:.2f},{xy(x, y)[1]:.2f}" for x, y in points
        )
        body += f'<polyline points="{coordinates}" stroke="#6cd2c4" stroke-width="2.5" fill="none"/>'
    return f'<figure><svg viewBox="0 0 580 330" role="img" aria-label="{esc(title)}"><title>{esc(title)}</title>{body}<text x="300" y="319" text-anchor="middle">{esc(x_label)}</text><text x="65" y="20">{esc(y_label)}</text></svg><figcaption>{esc(title)}</figcaption></figure>'


def importance_chart(entries):
    if not entries:
        return "<p>No features were evaluated within the diagnostic budget.</p>"
    low, high = (
        min([0] + [r["importance"] for r in entries]),
        max([0] + [r["importance"] for r in entries]),
    )
    x = lambda value: 160 + (value - low) / (high - low or 1) * 340
    height = 45 + len(entries) * 29
    body = f'<path d="M{x(0):.2f} 10V{height - 20}" stroke="#c1c9d8"/>'
    for i, row in enumerate(entries):
        y, value = 12 + 29 * i, row["importance"]
        label = (
            row["feature"] if len(row["feature"]) <= 21 else row["feature"][:19] + "…"
        )
        body += f'<text x="149" y="{y + 14}" text-anchor="end"><title>{esc(row["feature"])}</title>{esc(label)}</text><rect x="{min(x(0), x(value)):.2f}" y="{y}" width="{max(1, abs(x(value) - x(0))):.2f}" height="20" rx="3" fill="{"#6cd2c4" if value >= 0 else "#d19b5d"}"><title>{esc(row["feature"])}: {fmt(value)} ± {fmt(row["std"])}</title></rect><text x="510" y="{y + 14}">{fmt(value, 3)}</text>'
    return f'<svg viewBox="0 0 580 {height}" role="img" aria-label="Permutation feature importance">{body}</svg>'


def residual_histogram(bins):
    left, right = bins[0]["left"], bins[-1]["right"]
    maximum = max(row["count"] for row in bins) or 1
    body = '<path d="M60 25V245H540" stroke="#c1c9d8" fill="none"/>'
    for row in bins:
        x = 60 + (row["left"] - left) / (right - left or 1) * 480
        width = (row["right"] - row["left"]) / (right - left or 1) * 480
        height = row["count"] / maximum * 205
        body += f'<rect x="{x:.2f}" y="{245 - height:.2f}" width="{max(1, width - 2):.2f}" height="{height:.2f}" fill="#80d4c9"><title>{fmt(row["left"])} to {fmt(row["right"])}: {row["count"]} rows</title></rect>'
    for i in range(5):
        value = left + i / 4 * (right - left)
        body += f'<text x="{60 + i * 120}" y="266" text-anchor="middle">{value:.3g}</text><text x="52" y="{249 - i * 51.25:.2f}" text-anchor="end">{round(maximum * i / 4)}</text>'
    body += '<text x="300" y="293" text-anchor="middle">Actual − predicted</text><text x="65" y="17">Test rows</text>'
    return f'<figure><svg viewBox="0 0 580 310" role="img" aria-label="Residual histogram">{body}</svg><figcaption>Residual distribution on all held-out rows</figcaption></figure>'


def report_html(result: dict, name: str = "AutoForge evaluation") -> str:
    classification, metric, details = (
        result["task"] == "classification",
        result["metric"],
        result.get("details"),
    )
    winner = result["winner"]
    completed = rank_candidates(result["trials"], result["task"])
    tie_time = (
        "total CV duration"
        if any(t.get("trial_seconds") is None for t in completed)
        else "fit time"
    )

    def timing_cells(trial):
        total = trial.get("trial_seconds")
        fit = trial["fit_seconds"]
        if total is None:
            total, fit = fit, None
        return [fmt(fit, 3) if fit is not None else "—", fmt(total, 3)]

    best = []
    for trial in completed:
        if trial["family"] not in [t["family"] for t in best]:
            best.append(trial)
    sections = []

    def section(anchor, title, content):
        sections.append(f'<section id="{anchor}"><h2>{title}</h2>{content}</section>')

    cards = "".join(
        f'<div class="metric"><span>{esc(METRICS.get(k, k))}</span><strong>{fmt(v)}</strong><small>Held-out test set</small></div>'
        for k, v in result["test_metrics"].items()
    )
    section(
        "summary",
        "Evaluation summary",
        f'<p><strong>{esc(NAMES[winner["family"]])}</strong> won among {len(best)} successfully evaluated algorithm families. Mean cross-validation {esc(METRICS[metric])}: <strong>{fmt(winner["cv_mean"])} ± {fmt(winner["cv_std"])}</strong>. {"Higher" if classification else "Lower"} is better. Held-out test {esc(METRICS[metric])}: <strong>{fmt(result["test_metrics"][metric])}</strong>.</p><p>{len(result["trials"])} configurations · {sum(t["status"] == "failed" for t in result["trials"])} failed · {result["train_rows"]:,} training rows · {result["test_rows"]:,} test rows</p><div class="metrics">{cards}</div><div class="callout">The winner was selected using cross-validation on training rows only. Test scores and post-selection diagnostics did not choose it. Results from different experiments are comparable only when the dataset, target, split, and metric match.</div>',
    )
    design = f"<ol><li>Removed {result['dropped_targets']:,} rows with missing targets.</li><li>Reserved 20% as a test set using seed 42{', stratified by class' if classification else ''}.</li><li>Used three-fold cross-validation on the remaining 80%. Each fold fitted its own imputation, encoding, and applicable scaling.</li><li>Evaluated default configurations, then searched bounded hyperparameters with Optuna.</li><li>Selected by mean {esc(METRICS[metric])}; shorter fit time broke ties. The dummy baseline could not win.</li><li>Fitted the winning configuration on the training partition, then evaluated held-out rows. This same fitted pipeline is exported and served.</li></ol>"
    if renewal := result["plots"].get("retention"):
        design = f"<p>Expanding-window validation by renewal month. Held-out month: {esc(renewal['month'])}. Capacity: {result['config']['retention']['capacity']}. Selection: mean monthly precision at capacity.</p>"
        design += table(
            ["Validation month", "Training events", "Validation events"],
            [
                [esc(f["month"]), str(f["train"]), str(f["validation"])]
                for f in renewal["folds"]
            ],
        )
        outcome = result["config"]["retention"]["positive"]
        outcome_note = f"<p>Nonrenewal label <strong>{esc(outcome)}</strong></p>"
        if details and details.get("positive_class") != outcome:
            outcome_note += (
                '<div class="callout">This older report uses '
                f"<strong>{esc(details.get('positive_class'))}</strong> for probability diagnostics. "
                "Choose “Refresh retention report” in AutoForge to align the curves, calibration "
                "and thresholds with the nonrenewal label.</div>"
            )
        section(
            "renewal",
            "Renewal backtest",
            outcome_note
            + f"<p>{renewal['eligible']} eligible accounts · {renewal['nonrenewals']} non-renewals · {renewal['reviewed']} reviewed.</p>"
            + table(
                ["Ranking", "Identified", "Precision", "Recall", "Lift"],
                [
                    [esc(b["name"])]
                    + [fmt(b[k]) for k in ("identified", "precision", "recall", "lift")]
                    for b in renewal["benchmarks"]
                ],
            ),
        )
    design = design.replace("shorter fit time", f"shorter {tie_time}")
    if not any(trial["parameters"] for trial in result["trials"]):
        design = design.replace(
            "Evaluated default configurations, then searched bounded hyperparameters with Optuna.",
            "Only default configurations were evaluated in this run; no tuned configurations were recorded.",
        )
    design += (
        "<p><strong>Reading the metrics:</strong> "
        + (
            "Accuracy is the fraction correct. Macro precision, recall, and F1 give each class equal weight. ROC AUC measures probability ranking rather than a fixed decision threshold."
            if classification
            else "RMSE emphasizes larger errors; MAE measures average absolute error. Both use the target’s units. R² compares squared error with predicting the test-set mean and can be negative; it is not percentage accuracy."
        )
        + "</p><p>The ± value is standard deviation across three validation folds, not a confidence interval. Setup, an active fit, final fitting, and diagnostics can extend beyond the search budget.</p>"
    )
    folds, train_folds = winner.get("cv_scores"), winner.get("train_cv_scores")
    design += (
        (
            "<h3>Winning configuration: fold-by-fold scores</h3>"
            + table(
                ["Fold", "Training (in-sample)", "Validation"],
                [
                    [str(i + 1), fmt(train_folds[i]) if train_folds else "—", fmt(v)]
                    for i, v in enumerate(folds)
                ],
            )
        )
        if folds
        else '<p class="muted">Fold-level values were not recorded for this older run. Saved CV mean and standard deviation remain available; new runs record all three folds.</p>'
    )
    section(
        "validation",
        "Validation design",
        design,
    )
    rows = []
    for rank, trial in enumerate(best, 1):
        defaults = next(
            (
                t
                for t in completed
                if t["family"] == trial["family"] and not t["parameters"]
            ),
            None,
        )
        rows.append(
            [
                str(rank),
                esc(NAMES[trial["family"]]),
                fmt(defaults["cv_mean"]) if defaults else "—",
                fmt(trial["cv_mean"]) + " ± " + fmt(trial["cv_std"]),
                *timing_cells(trial),
                esc(json.dumps(trial["parameters"]))
                if trial["parameters"]
                else "Defaults",
            ]
        )
    baseline = result["baseline"]["cv_mean"]
    improvement = (
        None
        if baseline is None
        else (
            winner["cv_mean"] - baseline
            if classification
            else baseline - winner["cv_mean"]
        )
    )
    comparison = (
        "<p>Fit time sums the pipeline fits across the three folds. Total CV duration includes fitting, scoring and overhead. Older trials record only total duration.</p>"
        + table(
            [
                "Rank",
                "Algorithm",
                "Default CV",
                "Best CV ± std",
                "Fit (s)",
                "Total CV (s)",
                "Search parameters",
            ],
            rows,
        )
        + f"<p>Dummy baseline CV: <strong>{fmt(baseline)}</strong>. Improvement over baseline: <strong>{fmt(improvement)}</strong> {METRICS[metric] + ' points' if classification else 'RMSE units reduced'}. Negative improvement means the winner did not beat the reference baseline.</p>"
    )
    if len(best) > 1:
        comparison += f"<p>Gap to the next algorithm family: {fmt(abs(best[0]['cv_mean'] - best[1]['cv_mean']))}. A small gap relative to fold variability is not evidence of a statistically meaningful advantage.</p>"
    all_rows = [
        [
            str(t["number"] + 1),
            esc(NAMES[t["family"]]),
            esc(t["status"]),
            fmt(t["cv_mean"]),
            fmt(t["cv_std"]),
            *timing_cells(t),
            esc(json.dumps(t["parameters"]))
            if t["status"] == "completed"
            else esc(t["error"]),
        ]
        for t in result["trials"]
    ]
    comparison += (
        f"<details><summary>Complete trial history · {len(all_rows)} configurations</summary>"
        + table(
            [
                "Trial",
                "Algorithm",
                "Status",
                "CV mean",
                "CV std",
                "Fit (s)",
                "Total CV (s)",
                "Parameters / error",
            ],
            all_rows,
        )
        + "</details>"
    )
    section("comparison", "Model selection", comparison)
    if details:
        data = details["data"]
        body = f"<p>{data['input_rows']:,} input rows · {data['usable_rows']:,} usable targets · {len(data['features'])} selected features · {data['duplicate_rows']:,} duplicate selected-feature/target rows · {data['overlapping_test_rows']:,} test rows with an identical training counterpart.</p><p>Missing and unique counts describe the input CSV before missing-target rows were removed.</p>"
        body += table(
            ["Feature", "Type", "Missing", "Missing %", "Unique"],
            [
                [
                    esc(c["name"]),
                    esc(c["type"]),
                    str(c["missing"]),
                    fmt(c["missing_percent"], 2) + "%",
                    str(c["unique"]),
                ]
                for c in data["features"]
            ],
        )
        if classification:
            body += "<h3>Target distribution</h3>" + table(
                ["Class", "All usable", "Training", "Test"],
                [
                    [esc(k), str(v["all"]), str(v["train"]), str(v["test"])]
                    for k, v in data["class_distribution"].items()
                ],
            )
        else:
            body += "<h3>Target range and quartiles</h3>" + table(
                ["Statistic", "Value"],
                [[esc(k), fmt(v)] for k, v in data["target_statistics"].items()],
            )
        section("data", "Dataset profile", body)
        rows = [
            [
                esc(METRICS.get(k, k)),
                fmt(details["train_metrics"].get(k)),
                fmt(v),
                fmt(details["baseline_test_metrics"].get(k)),
            ]
            for k, v in result["test_metrics"].items()
            if k != "roc_auc"
        ]
        interval = details["interval"]
        body = table(
            [
                "Metric",
                "Winner: training (in-sample)",
                "Winner: test",
                "Dummy baseline: test",
            ],
            rows,
        )
        body += f'<h3>How stable is the held-out score?</h3><p>95% bootstrap interval for test {esc(METRICS[interval["metric"]])}: <strong>{fmt(interval["lower"])} to {fmt(interval["upper"])}</strong>, from {interval["resamples"]} resamples of {interval["sample_rows"]} test rows. {esc(interval["method"])}.</p><div class="callout">This interval describes test-sample variation for a fixed fitted model. It omits training/search uncertainty and is not an uncertainty bound for an individual prediction. In-sample training scores are optimistic; a train–test gap is not proof of overfitting on its own.</div>'
        section(
            "generalization",
            "Held-out test results",
            body,
        )
    else:
        section(
            "data",
            "Available diagnostics",
            '<div class="callout">This older run has a core evaluation. Use “Generate detailed evaluation” in AutoForge to add error analysis, probability diagnostics, uncertainty, feature importance, and data quality using its saved model. Model search is not rerun.</div>',
        )
    body, plots = "", result["plots"]
    if classification:
        normalized = details["normalized_confusion"] if details else None
        body += (
            "<h3>Confusion matrix</h3><p>Rows: actual classes. Columns: predicted classes. Counts"
            + (" and percentages within each actual class." if normalized else ".")
            + "</p>"
        )
        rows = [
            [
                esc(label),
                *[
                    f"<strong>{count}</strong>"
                    + (f"<small>{normalized[i][j]:.1%}</small>" if normalized else "")
                    for j, count in enumerate(row)
                ],
            ]
            for i, (label, row) in enumerate(
                zip(plots["labels"], plots["confusion_matrix"])
            )
        ]
        body += table(["Actual / predicted", *plots["labels"]], rows, "confusion")
        if details:
            body += (
                "<h3>Per-class evaluation</h3><p>Support is the number of true test examples. Undefined precision or recall is recorded as zero; inspect support alongside the score.</p>"
                + table(
                    ["Class", "Precision", "Recall", "F1", "Support"],
                    [
                        [
                            esc(r["label"]),
                            fmt(r["precision"]),
                            fmt(r["recall"]),
                            fmt(r["f1"]),
                            str(r["support"]),
                        ]
                        for r in details["class_metrics"]
                    ],
                )
            )
            body += (
                "<h3>Probability quality and aggregate measures</h3>"
                + table(
                    ["Metric", "Test value"],
                    [
                        [esc(METRICS.get(k, k)), fmt(v)]
                        for k, v in details["probability_metrics"].items()
                    ],
                )
                + "<p>Lower log loss and Brier score are better. Both reflect calibration and discrimination; neither alone isolates calibration. Weighted F1 weights classes by support.</p>"
            )
            for curve in details["curves"]:
                body += f'<h3>One-vs-rest curves: {esc(curve["label"])}</h3><p>ROC AUC {fmt(curve["roc_auc"])} · Average precision {fmt(curve["average_precision"])}. Display uses up to 150 curve points; metrics use all test rows.</p><div class="chart-grid">'
                body += (
                    plot(
                        curve["roc"],
                        "ROC curve",
                        "False positive rate",
                        "True positive rate",
                        unit=True,
                        diagonal=True,
                    )
                    + plot(
                        curve["precision_recall"],
                        "Precision–recall curve",
                        "Recall",
                        "Precision",
                        unit=True,
                    )
                    + "</div>"
                )
            if details["positive_class"] is not None:
                bins = details["calibration"]
                body += f"<h3>Probability calibration</h3><p>Positive class: <strong>{esc(details['positive_class'])}</strong>. Ten equal-width probability bins; empty bins are omitted. The diagonal represents perfect calibration on the sample.</p>"
                body += plot(
                    [
                        (b["predicted_probability"], b["observed_frequency"])
                        for b in bins
                    ],
                    "Reliability curve",
                    "Mean predicted probability",
                    "Observed positive frequency",
                    unit=True,
                    diagonal=True,
                )
                body += table(
                    ["Mean predicted probability", "Observed frequency", "Test rows"],
                    [
                        [
                            fmt(b["predicted_probability"]),
                            fmt(b["observed_frequency"]),
                            str(b["count"]),
                        ]
                        for b in bins
                    ],
                )
                body += (
                    "<h3>Threshold tradeoffs (descriptive only)</h3><p>Fixed thresholds illustrate precision/recall tradeoffs on the test set. No threshold was optimized or applied to the exported model. A ≥ 0.5 rule can differ from predict() when probabilities tie.</p>"
                    + table(
                        [
                            "Threshold",
                            "Precision",
                            "Recall",
                            "F1",
                            "Specificity",
                            "Predicted positives",
                        ],
                        [
                            [
                                fmt(r["threshold"], 2),
                                fmt(r["precision"]),
                                fmt(r["recall"]),
                                fmt(r["f1"]),
                                fmt(r["specificity"]),
                                str(r["predicted_positive"]),
                            ]
                            for r in details["thresholds"]
                        ],
                    )
                )
    else:
        points = plots["predictions"]
        body += (
            '<p>Plots show up to 500 test rows; numerical metrics and error summaries use every test row. A positive residual means the model underpredicted.</p><div class="chart-grid">'
            + plot(
                [(p["actual"], p["predicted"]) for p in points],
                "Actual versus predicted",
                "Actual target",
                "Predicted target",
                diagonal=True,
                scatter=True,
            )
            + plot(
                [(p["predicted"], p["residual"]) for p in points],
                "Residuals versus prediction",
                "Predicted target",
                "Actual − predicted",
                scatter=True,
            )
            + "</div>"
        )
        if details:
            body += "<h3>Error distribution and bias</h3>" + table(
                ["Diagnostic", "Value"],
                [
                    [esc(k.replace("_", " ").capitalize()), fmt(v)]
                    for k, v in details["regression_statistics"].items()
                ],
            )
            body += (
                "<h3>Residual histogram</h3>"
                + residual_histogram(details["residual_histogram"])
                + table(
                    ["Residual from", "Residual to", "Test rows"],
                    [
                        [fmt(r["left"]), fmt(r["right"]), str(r["count"])]
                        for r in details["residual_histogram"]
                    ],
                )
            )
    if details:
        errors = details["error_samples"]
        body += (
            "<h3>"
            + (
                "Most confident mistakes"
                if classification
                else "Largest absolute errors"
            )
            + "</h3><p>Up to ten held-out records. Row numbers refer to parsed CSV records (header = row 1), not physical lines when quoted records span lines. Predicted-class probability is not a correctness guarantee.</p>"
        )
        body += (
            table(
                [
                    "CSV record",
                    "Actual",
                    "Predicted",
                    "Predicted-class probability"
                    if classification
                    else "Absolute error",
                ],
                [
                    [
                        str(r["row"]),
                        esc(r["actual"]),
                        esc(r["predicted"]),
                        fmt(
                            r.get("confidence")
                            if classification
                            else r.get("absolute_error")
                        ),
                    ]
                    for r in errors
                ],
            )
            if errors
            else "<p>No misclassified test rows were observed.</p>"
        )
    section(
        "diagnostics",
        "Error analysis",
        body,
    )
    if details:
        importance = details["feature_importance"]
        body = (
            f"<p>{importance['evaluated_features']} of {importance['total_features']} features evaluated on {importance['sample_rows']} held-out rows. Positive values mean shuffling worsened macro F1 or RMSE. Negative values are retained.</p>"
            + importance_chart(importance["entries"])
            + table(
                ["Feature", "Mean score degradation", "Std across shuffles"],
                [
                    [esc(r["feature"]), fmt(r["importance"]), fmt(r["std"])]
                    for r in importance["entries"]
                ],
            )
            + "<ul>"
            + "".join(f"<li>{esc(n)}</li>" for n in importance["notes"])
            + '</ul><p><a href="https://scikit-learn.org/stable/modules/permutation_importance.html">Method reference: scikit-learn permutation importance</a></p>'
        )
        section(
            "importance",
            "Feature importance",
            body,
        )
    notes = list(
        dict.fromkeys(result["warnings"] + (details["notes"] if details else []))
    )
    body = (
        "<ul>"
        + "".join(f"<li>{esc(n)}</li>" for n in notes)
        + "</ul><p>Review label quality and whether these rows represent your prediction setting. Grouped, repeated, or time-dependent observations need a matching validation design. No universal score cutoff establishes readiness for a particular application.</p>"
    )
    section(
        "limitations",
        "Interpretation and limitations",
        body,
    )
    parameters = details["estimator_parameters"] if details else winner["parameters"]
    body = f"<p>Experiment: <code>{esc(result['experiment_id'])}</code><br>Recorded run duration: {fmt(result['duration_seconds'], 2)} seconds."
    if details:
        body += f"<br>Estimator: {esc(details['estimator'])}<br>Detailed evaluation generated: {esc(details['generated_at'])} · diagnostic time {fmt(details['elapsed_seconds'], 2)} seconds."
    body += (
        "</p><h3>"
        + (
            "Full fitted estimator parameters"
            if details
            else "Search parameters; other values use saved defaults"
        )
        + "</h3><pre>"
        + esc(json.dumps(parameters, indent=2))
        + "</pre><h3>Configuration and selected features</h3><pre>"
        + esc(json.dumps(result["config"], indent=2))
        + "</pre><h3>Dependency versions</h3><pre>"
        + esc(json.dumps(result["versions"], indent=2))
        + "</pre><p>The exported pipeline includes fitted preprocessing. Recreate its Python and dependency versions when loading it. The report does not independently attest to the provenance of imported notebook results.</p>"
    )
    section(
        "reproducibility",
        "Reproducibility",
        body,
    )
    nav = "".join(
        f'<a href="#{a}">{b}</a>'
        for a, b in [
            ("summary", "Summary"),
            ("validation", "Validation"),
            ("comparison", "Models"),
            ("data", "Data"),
            ("diagnostics", "Diagnostics"),
            ("importance", "Features"),
            ("limitations", "Limitations"),
            ("reproducibility", "Reproducibility"),
        ]
        if a != "importance" or details
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{esc(name)} · AutoForge evaluation</title><style>
    :root{{font-family:Inter,"Segoe UI",system-ui,sans-serif;color:#334155;background:#f4fbfa;font-size:14px}}*{{box-sizing:border-box}}body{{margin:0}}a{{color:#53bdaf}}header{{background:linear-gradient(115deg,#285c55,#55a69b);color:white;padding:44px max(24px,calc((100vw - 1100px)/2))}}.eyebrow{{font-size:11px;letter-spacing:2px;color:#c8eae6}}h1{{font-size:34px;letter-spacing:-1px;margin:12px 0}}header p{{color:#d5efec}}main{{max-width:1150px;margin:auto;padding:25px}}nav{{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 24px}}nav a{{font-size:11px;background:white;border:1px solid #e2efed;padding:9px 13px;border-radius:6px;text-decoration:none}}section{{background:white;border:1px solid #e2e7f0;padding:28px 32px;border-radius:12px;margin-bottom:20px;scroll-margin-top:20px}}.section-label{{font-size:10px;letter-spacing:1.5px;color:#7bb9b1}}h2{{color:#2d4945;font-size:23px;margin:9px 0 17px;letter-spacing:-.5px}}h3{{color:#526f6b;font-size:15px;margin-top:26px}}p,li{{line-height:1.8}}li{{margin:7px 0}}p{{color:#66738a}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:12px;margin:24px 0}}.metric{{border:1px solid #e4f1ef;background:#fbfefd;padding:18px;border-radius:8px}}.metric span{{display:block;color:#6c948f;font-size:12px}}.metric strong{{display:block;font-size:26px;color:#528d85;margin:8px 0}}small{{display:block;color:#8a94a7;font-size:11px;margin-top:5px}}.callout{{background:#f5fcfb;border:1px solid #e3f5f3;border-left:3px solid #82cac0;padding:15px 18px;color:#6b948f;font-size:12px;line-height:1.8;margin:20px 0}}.muted{{font-size:12px;color:#8da6a3}}.table-wrap{{overflow-x:auto;border:1px solid #e8ecf3;border-radius:7px;margin:17px 0}}table{{width:100%;border-collapse:collapse;font-size:12px}}th{{background:#f7fcfb;color:#7f9996;font-size:11px;text-align:left;font-weight:600}}td,th{{padding:12px 14px;border-bottom:1px solid #edf6f5;vertical-align:top;overflow-wrap:anywhere;min-width:65px}}tr:last-child td{{border-bottom:0}}.confusion td:not(:first-child){{text-align:center;background:#f4fbfa}}.confusion strong{{color:#5fa49b;font-size:17px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f7fcfb;border:1px solid #e9edf5;padding:18px;border-radius:7px;color:#68768d;font-size:11px;line-height:1.8}}code{{overflow-wrap:anywhere;font-size:12px}}.chart-grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}figure{{margin:18px 0;background:#fdfefe;border:1px solid #edf7f6;border-radius:8px;padding:10px}}svg{{width:100%;max-width:720px;display:block}}svg text{{font-family:inherit;font-size:11px;fill:#7d8798}}figcaption{{text-align:center;font-size:11px;color:#969fb0;margin:4px 0 9px}}details{{margin:20px 0;background:#fcfefe;padding:15px;border:1px solid #e8edf6;border-radius:8px}}summary{{cursor:pointer;color:#6b9c96;font-size:12px}}details .table-wrap{{max-height:500px}}.print-note{{font-size:11px;color:#8b94a6;text-align:center;margin:24px}}@media(max-width:700px){{main{{padding:15px}}section{{padding:22px 18px}}header{{padding:30px 22px}}h1{{font-size:27px}}h2{{font-size:20px}}.chart-grid{{grid-template-columns:1fr}}.metrics{{grid-template-columns:repeat(2,1fr)}}}}@media print{{:root{{background:white;font-size:11px}}header{{background:white!important;color:#285c55;padding:15px 25px}}header p,.eyebrow{{color:#5a7c78}}nav,.print-note{{display:none}}main{{padding:0;max-width:none}}section{{border:0;border-top:1px solid #e4f0ee;border-radius:0;margin:0;padding:20px 15px}}h2,h3{{break-after:avoid}}figure,tr,.metric,.callout{{break-inside:avoid}}.table-wrap{{overflow:visible}}details .table-wrap{{max-height:none}}a{{color:inherit;text-decoration:none}}@page{{margin:14mm}}}}
:root {{background:white;color:#202726;font-variant-numeric:tabular-nums}}
header {{background:#202626;color:white}}
header p,header .eyebrow {{color:#c2ddd5}}
h1,h2 {{font-family:Georgia,Cambria,serif;letter-spacing:-.03em}}
h2,h3 {{color:#202726}}
a,summary,.metric strong,.confusion strong {{color:#006d62}}
section {{border:0;border-top:1px solid #bdcdc7;border-radius:0}}
.metric,.callout {{background:#eff7f4;color:#314e45;border-color:#c8dcd5}}
.metric span,small,.muted,p,figcaption {{color:#52645e}}
th {{background:#f0f5f2;color:#374940}}
section,.table-wrap,figure {{min-width:0}}
@media print {{header,section,.metric,.callout {{background:white}} header,header p,header .eyebrow {{color:#202726}} thead {{display:table-header-group}} }}
</style></head><body><header><div class="eyebrow">AutoForge</div><h1>{esc(name)}</h1><p>{esc(result["task"].capitalize())} · Target: {esc(result["config"]["target"])} · {esc(result["config"]["execution"].capitalize())} execution</p></header><main><nav aria-label="Report sections">{nav}</nav>{"".join(sections)}<p class="print-note">Self-contained report · Use Print → Save as PDF in your browser. Expand trial history before printing if you want every configuration included.</p></main></body></html>"""
