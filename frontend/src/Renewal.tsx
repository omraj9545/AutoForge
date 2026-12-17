import { useState } from "react";
import { API, request } from "./api";
import type { Dataset, Experiment } from "./types";

export type RenewalSettings = {
  account: string;
  snapshot: string;
  renewal: string;
  usage_change: string;
  positive: string;
  complete_through: string;
  capacity: number;
};
export const initialRenewal: RenewalSettings = {
  account: "account_id",
  snapshot: "snapshot_date",
  renewal: "renewal_date",
  usage_change: "usage_change",
  positive: "lost",
  complete_through: "",
  capacity: 15,
};
const roles = {
  account: "Account ID",
  snapshot: "Snapshot date",
  renewal: "Renewal date",
  usage_change: "Usage change (lower means greater decline)",
} as const;
export function RenewalFields({
  dataset,
  settings,
  change,
}: {
  dataset: Dataset;
  settings: RenewalSettings;
  change: (s: RenewalSettings) => void;
}) {
  return (
    <fieldset className="renewal-fields">
      <legend>Renewal backtest</legend>
      {Object.entries(roles).map(([key, label]) => (
        <label key={key}>
          {label}
          <select
            required
            value={settings[key as keyof typeof roles]}
            onChange={(e) => change({ ...settings, [key]: e.target.value })}
          >
            <option value="">Choose column</option>
            {dataset.profile.columns.map((c) => (
              <option key={c.name}>{c.name}</option>
            ))}
          </select>
        </label>
      ))}
      <label>
        Non-renewal label
        <input
          required
          value={settings.positive}
          onChange={(e) => change({ ...settings, positive: e.target.value })}
        />
      </label>
      <label>
        Outcomes complete through
        <input
          required
          type="date"
          value={settings.complete_through}
          onChange={(e) =>
            change({ ...settings, complete_through: e.target.value })
          }
        />
      </label>
      <label>
        Monthly review capacity
        <input
          type="number"
          min={1}
          max={50000}
          required
          value={settings.capacity || ""}
          onChange={(e) =>
            change({ ...settings, capacity: Number(e.target.value) })
          }
        />
      </label>
    </fieldset>
  );
}

type Row = {
  rank: number;
  account_id: string;
  renewal_date: string;
  risk_score: number;
  usage_change: number;
};
type Queue = { eligible: number; excluded: number; rows: Row[] };
type Benchmark = {
  name: string;
  identified: number;
  precision: number;
  recall: number | null;
  lift: number | null;
};
export type Backtest = {
  month: string;
  eligible: number;
  reviewed: number;
  nonrenewals: number;
  benchmarks: Benchmark[];
};
const format = (n: number | null) =>
  n == null ? "—" : n.toLocaleString(undefined, { maximumFractionDigits: 3 });

export function RenewalReview({ experiment }: { experiment: Experiment }) {
  const settings = experiment.config.retention!;
  const test = experiment.result?.plots.retention;
  const [queue, setQueue] = useState<Queue | null>(null),
    [busy, setBusy] = useState(false),
    [error, setError] = useState("");
  async function score(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setQueue(null);
    setBusy(true);
    setError("");
    try {
      setQueue(
        await request<Queue>(`/models/${experiment.id}/renewal-queue`, {
          method: "POST",
          body: new FormData(event.currentTarget),
        }),
      );
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  function download() {
    if (!queue) return;
    const columns = [
      "rank",
      "account_id",
      "renewal_date",
      "risk_score",
      "usage_change",
    ] as const;
    const csv = [
      columns.join(","),
      ...queue.rows.map((row) =>
        columns
          .map((key) => {
            const value = row[key];
            const safe =
              typeof value === "string" && /^[=+@\-\t\r]/.test(value)
                ? "'" + value
                : String(value);
            return '"' + safe.replace(/"/g, '""') + '"';
          })
          .join(","),
      ),
    ].join("\r\n");
    const url = URL.createObjectURL(
      new Blob([csv], { type: "text/csv;charset=utf-8" }),
    );
    const a = document.createElement("a");
    a.href = url;
    a.download = "renewal-review.csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  return (
    <section className="panel renewal-panel">
      {test && (
        <>
          <h2>Renewal backtest · {test.month}</h2>
          <p>
            {test.reviewed} reviewed from {test.eligible} eligible accounts ·{" "}
            {test.nonrenewals} observed non-renewals
          </p>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  {["Ranking", "Identified", "Precision", "Recall", "Lift"].map(
                    (c) => (
                      <th key={c}>{c}</th>
                    ),
                  )}
                </tr>
              </thead>
              <tbody>
                {test.benchmarks.map((b) => (
                  <tr key={b.name}>
                    <td>{b.name}</td>
                    {[b.identified, b.precision, b.recall, b.lift].map(
                      (v, i) => (
                        <td key={i}>{format(v)}</td>
                      ),
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      <h2>Review upcoming renewals</h2>
      <p>
        Upload account snapshots to rank renewals due in the calendar month
        after your review date.
      </p>
      <form onSubmit={score} onChange={() => setQueue(null)}>
        <fieldset className="renewal-fields" disabled={busy}>
          <label>
            Snapshot CSV
            <input name="file" type="file" accept=".csv" required />
          </label>
          <label>
            Review date
            <input
              name="review_date"
              type="date"
              required
              defaultValue={settings.complete_through}
            />
          </label>
          <label>
            Capacity
            <input
              name="capacity"
              type="number"
              required
              min={1}
              max={50000}
              defaultValue={settings.capacity}
            />
          </label>
          <button className="button primary" disabled={busy}>
            {busy ? "Scoring…" : "Generate review queue"}
          </button>
        </fieldset>
      </form>
      <a
        className="link-button"
        href={API + "/samples/renewal-snapshot.csv"}
        download
      >
        Download sample snapshot · review date August 31, 2025
      </a>
      {error && <p role="alert">{error}</p>}
      {queue && (
        <>
          <p role="status">
            {queue.eligible} eligible accounts · {queue.excluded} excluded input
            rows · {queue.rows.length} selected
          </p>
          {queue.rows.length > 0 && (
            <>
              <button className="button secondary" onClick={download}>
                Download queue CSV
              </button>
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      {[
                        "Rank",
                        "Account",
                        "Renewal",
                        "Risk score",
                        "Usage change",
                      ].map((c) => (
                        <th key={c}>{c}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {queue.rows.slice(0, 100).map((row) => (
                      <tr key={row.account_id}>
                        <td>{row.rank}</td>
                        <td>{row.account_id}</td>
                        <td>{row.renewal_date}</td>
                        <td>{format(row.risk_score)}</td>
                        <td>{row.usage_change}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {queue.rows.length > 100 && (
                <p>
                  Preview shows the first 100 accounts. The CSV includes the
                  entire queue.
                </p>
              )}
            </>
          )}
        </>
      )}
    </section>
  );
}
