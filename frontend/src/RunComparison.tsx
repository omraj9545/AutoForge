import { useState } from "react";
import { modelName, number } from "./api";
import type { Dataset, Experiment } from "./types";

type Props = { runs: Experiment[]; datasets: Dataset[] };

export default function RunComparison({ runs, datasets }: Props) {
  const [firstId, setFirstId] = useState("");
  const [secondId, setSecondId] = useState("");
  const first = runs.find((run) => run.id === firstId) ?? runs[0];
  const second =
    runs.find((run) => run.id === secondId && run.id !== first?.id) ??
    runs.find((run) => run.id !== first?.id);
  if (!first || !second) return null;

  const pair = [first, second];
  const source = (run: Experiment) =>
    datasets.find((d) => d.id === run.dataset_id);
  const split = ({ config: c }: Experiment) =>
    c.retention ? `Monthly holdout · through ${c.retention.complete_through} · capacity ${c.retention.capacity} · positive ${c.retention.positive}` : `${100 * c.test_fraction}% test · ${c.cv_folds}-fold CV · seed ${c.seed}`;
  const differences = [
    (source(first)?.sha256 ?? first.dataset_id) !==
      (source(second)?.sha256 ?? second.dataset_id) && "dataset",
    first.config.target !== second.config.target && "target",
    (first.config.task !== second.config.task ||
      first.result!.metric !== second.result!.metric) &&
      "task or metric",
    split(first) !== split(second) && "validation settings",
  ].filter(Boolean);

  const rows: [string, (run: Experiment) => string][] = [
    ["Dataset", (r) => source(r)?.name ?? r.dataset_id],
    ["Target", (r) => r.config.target],
    ["Validation", split],
    [
      "Metric",
      (r) =>
        r.config.retention ? "Precision at capacity · higher is better" : r.result!.metric === "macro_f1"
          ? "Macro F1 · higher is better"
          : "RMSE · lower is better",
    ],
    [
      "Mean CV ± SD",
      (r) =>
        `${number(r.result!.winner.cv_mean, 4)} ± ${number(r.result!.winner.cv_std, 4)}`,
    ],
    [
      "Held-out score",
      (r) => number(r.result!.test_metrics[r.result!.metric], 4),
    ],
    [
      "Winning model",
      (r) =>
        r.result!.winner.family === "linear"
          ? r.config.task === "classification"
            ? "Logistic regression"
            : "Ridge regression"
          : modelName(r.result!.winner.family),
    ],
    [
      "Training",
      (r) =>
        `${r.config.execution === "local" ? "Local" : r.config.colab_connection === "api" ? "Colab API" : "Colab MCP"} · ${r.config.budget_minutes} min`,
    ],
    ["Features", (r) => r.config.features.join(", ")],
  ];
  return (
    <details className="panel run-comparison">
      <summary>Compare saved experiments</summary>
      <div className="comparison-inputs">
        {pair.map((run, i) => (
          <label key={i}>
            Experiment {i + 1}
            <select
              value={run.id}
              onChange={(event) => {
                const id = event.target.value;
                if (i === 0) {
                  setFirstId(id);
                  setSecondId(id === second.id ? first.id : second.id);
                } else {
                  setFirstId(first.id);
                  setSecondId(id);
                }
              }}
            >
              {runs
                .filter((r) => i === 0 || r.id !== first.id)
                .map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.name} · {r.id.slice(0, 8)}
                  </option>
                ))}
            </select>
          </label>
        ))}
      </div>
      <p className="comparison-note" role="status">
        {differences.length
          ? `These runs differ in ${differences.join(", ")}. Their scores answer different evaluation questions.`
          : "Both scores use the same dataset, target, metric and validation settings."}
      </p>
      <table aria-label="Saved experiment comparison">
        <thead>
          <tr>
            <th scope="col">Measure</th>
            {pair.map((r) => (
              <th scope="col" key={r.id}>
                {r.name} · {r.id.slice(0, 8)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map(([label, value]) => (
            <tr key={label}>
              <th scope="row">{label}</th>
              {pair.map((r) => (
                <td key={r.id}>{value(r)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </details>
  );
}
