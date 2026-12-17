import { Loader2 } from "lucide-react";
import type { Experiment } from "./types";

const colabStages: Record<string, string> = {
  api_signin: "Checking Google sign-in and CPU access",
  api_allocating: "Requesting a Colab CPU runtime",
  api_upload: "Uploading the experiment",
  api_starting: "Starting the Python kernel",
  api_releasing: "Releasing the Colab runtime",
  preparing: "Preparing the experiment",
  connecting: "Waiting for Google Colab",
  sending: "Sending and checking the notebook",
  starting: "Starting the Colab runtime",
  installing: "Installing the training environment",
  baseline: "Evaluating the baseline",
  training: "Comparing model families",
  tuning: "Tuning model parameters",
  finalizing: "Fitting the winning model",
  diagnostics: "Generating evaluation diagnostics",
  packaging: "Packaging the trained model",
  receiving: "Retrieving results",
  verifying: "Verifying and importing the model",
};

export function ColabProgress({ experiment }: { experiment: Experiment }) {
  const p = experiment.progress;
  const stage = p.stage || "preparing";
  const time = p.elapsed_seconds || 0;
  const minutes = experiment.config.budget_minutes;
  const percent = p.total
    ? Math.floor(((p.received || 0) * 100) / p.total)
    : stage !== "installing" && p.elapsed_seconds !== undefined ? Math.min(100, Math.floor(time * 100 / (60 * minutes))) : null;
  const stopping = !!experiment.cancel_requested;
  return (
    <section className="panel colab-panel">
      <div className="colab-heading" role="status">
        <h2><Loader2 className="spin" size={19} /> {stopping ? "Stopping Colab training" : colabStages[stage] || "Training in Colab"}</h2>
        {p.completed_trials !== undefined && <strong>{p.completed_trials} trials completed</strong>}
      </div>
      {percent !== null && <>
        <div className="progress-track"><div style={{ width: percent + "%" }} /></div>
        <p className="colab-caption">{p.total ? percent + "% of the results ZIP received" :
          (time / 60).toFixed(1) + " min elapsed · " + minutes + " min search budget"}</p>
      </>}
      <p className="colab-caption">
        {experiment.config.colab_connection === "api"
          ? stopping ? "Waiting for the current Google request to finish before releasing the runtime."
          : stage === "api_signin" ? "Approve Google access in your browser if prompted."
          : "Keep AutoForge running. The report opens automatically after validation."
          : stopping ? "Waiting for the notebook to confirm. If the connection closes, check the Colab runtime." :
          ["preparing", "connecting", "sending", "starting"].includes(stage)
          ? "First setup can take a few minutes. Sign in and approve the connection in the new tab within 60 seconds. Leave the notebook open."
          : "Keep AutoForge and the Colab tab open. The report will appear here automatically after validation."}
      </p>
    </section>
  );
}
