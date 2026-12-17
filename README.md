# AutoForge

AutoForge trains, tunes, and evaluates models for tabular classification and regression. Import a CSV, select a target, and compare candidate models using cross-validation. Train on your computer or in Google Colab, then inspect the evaluation report, export the fitted pipeline, or serve predictions through the local REST API.

## Run on Windows

Install Git, [uv](https://docs.astral.sh/uv/getting-started/installation/), and Node.js 22 or newer. uv installs the Python 3.12 environment used by AutoForge.

```powershell
git clone https://github.com/omraj9545/AutoForge.git
Set-Location -LiteralPath '.\AutoForge'
.\start.ps1
```

For an existing checkout or an extracted ZIP, open PowerShell in the project folder and run `.\start.ps1`.

Open [the dashboard](http://127.0.0.1:8000) or [the API documentation](http://127.0.0.1:8000/docs). The launcher starts the dashboard and local training worker. Use `.\start.ps1 -SkipInstall` on later launches. Press Ctrl+C to stop. At the next startup, interrupted jobs are marked failed and queued jobs can continue.

If your shell does not permit PowerShell scripts, run these commands directly:

```powershell
$env:UV_PYTHON_INSTALL_DIR = Join-Path (Get-Location) '.python'
$env:UV_CACHE_DIR = Join-Path (Get-Location) 'data/.cache/uv'
$env:npm_config_cache = Join-Path (Get-Location) 'data/.cache/npm'
$env:TEMP = Join-Path (Get-Location) 'data/.cache/tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
uv sync --frozen --extra dev
cd frontend
npm ci
npm run build
cd ..
.venv/Scripts/python.exe -m autoforge.cli
```

macOS/Linux equivalent: `uv sync --frozen --extra dev`, build `frontend/` with `npm ci && npm run build`, then run `uv run --frozen --extra dev autoforge`. Use one API process/worker per data directory. Do not use multiple uvicorn workers.

## First experiment

1. Open **Datasets** and upload a CSV or load one of the three synthetic sample datasets.
2. Review the column profile and data preview; click **Create experiment**.
3. Choose the target, review the inferred classification/regression task, and select features. Exclude identifiers, free text, and dates.
4. Select **On this computer** or **Google Colab**, then choose a 5-, 15-, or 30-minute search budget.
5. Start training and follow progress in the dashboard. For Colab, approve any Google prompts in the new tab.
6. Inspect model rankings and the held-out test evaluation. Download an HTML/JSON report, export the model, or try the prediction playground.
7. With two completed runs, open **Experiments → Compare saved experiments**. Pick the runs to compare their targets, input features, execution locations, validation settings, CV variability and held-out scores. AutoForge flags differences in dataset contents, target, task, metric or split.

See the [five-minute customer churn case study](docs/customer-churn-case-study.md) for the full report and a capacity-limited retention workflow that exports a ranked CSV through the prediction API.

### Google Colab

Both General and Retention mode support local training and Google Colab. Local training is the default. Under **Google Colab**, choose **Notebook via MCP** or **Direct via Colab API**. Both connections send the **entire original CSV**, including excluded columns, and the trainer to Google. Use local training for confidential data.

#### Direct via Colab API

1. Enable the [Colab API](https://console.cloud.google.com/apis/library/colaboratory.googleapis.com) in your Google Cloud project. Configure the OAuth consent screen, add your Google account as a test user if required, and create a [Desktop app OAuth client](https://developers.google.com/identity/protocols/oauth2/native-app).
2. Store the client JSON outside the checkout. Set `AUTOFORGE_COLAB_CLIENT_JSON` to its absolute path before launching AutoForge. In a source checkout AutoForge can also discover a single `*client*.json` in the directory containing the project. Multiple candidates require an explicit path. Never commit the client file.
3. Select **Direct via Colab API** and click **Connect Google** to check access. Complete sign-in in the default browser within 150 seconds. This check only lists eligible runtime specifications. You can also sign in when starting your first run.
4. Click **Train in Colab**. AutoForge requests an eligible standard CPU through the [Colab v1beta REST API](https://developers.google.com/colab/api/reference/rest/v1beta/runtimes), uploads the experiment through Jupyter, validates the inputs and starts the locked trainer. Keep AutoForge running. No notebook tab is required. The usual CSV limits apply without the MCP embedding limit.
5. Progress and results appear on the experiment page. AutoForge requests deletion of its dedicated runtime on completion, cancellation or error. If release cannot be confirmed, the experiment shows the runtime identifier. Check your active sessions in Google Colab and stop any leftover runtime there.

The only requested OAuth scope is `https://www.googleapis.com/auth/colaboratory`. The desktop sign-in flow uses PKCE and a temporary loopback callback. Credentials remain in the server process and are forgotten on **Disconnect** or restart. Disconnecting locally leaves Google's grant in place. The client file and tokens stay out of experiment bundles and reports. Google controls availability, account eligibility, quotas and usage limits. AutoForge never requests GPU, TPU or high-memory machines.

See the [Colab API verification results](docs/VERIFICATION.md#hosted-colab).

#### Notebook via MCP

1. Click **Train in Colab**. Keep the new scratch notebook private. Anyone with the notebook can read the CSV.
2. If Google prompts you, sign in and approve the browser connection within 60 seconds. Keep the Colab tab open, leave its cells untouched, and keep the AutoForge service running. You can navigate away from the experiment in the dashboard.
3. AutoForge checks the notebook cells, installs the locked environment, starts training, and displays progress and trial counts. MCP embeds up to **4 MiB** compressed. Larger experiments stay on your computer. Choose **Train locally** to review a local run or create a new experiment using the direct API.

#### Training and recovery

Both connections verify result size, SHA-256, experiment identity and model compatibility before publishing the report, fitted model and predictions. One Colab session runs at a time, independently of the local worker.

**Cancel training** asks Colab to stop the training process and its children. The current browser operation may need time to finish. Final validation runs to completion. A lost connection or service restart can leave the remote process running. Check the Google runtime and stop any remaining work before choosing **Retry training**. A retry starts a fresh session for the same saved experiment. AutoForge never restarts a disconnected session on its own. Sessions time out after two hours. [Colab availability and limits](https://research.google.com/colaboratory/faq.html) vary.

The MCP integration requires Git, uv, internet access and a browser on the same computer as the API. At first use, uv prepares a separate Python 3.13+ environment for the pinned [Google Colab MCP server](https://github.com/googlecolab/colab-mcp). The model trainer still uses the project's Python 3.12 lock. MCP setup reuses a sibling `Colab MCP/cache` if present or the local data cache. Set `AUTOFORGE_MCP_CACHE` to override it.

To verify the local MCP handshake without opening a browser or sending any data, run this from the project folder:

```powershell
.venv/Scripts/python.exe -c "from pathlib import Path; from autoforge.colab_bridge import launch; launch(Path('data/.cache/colab').resolve()); print('Colab MCP ready')"
```

See the [MCP verification results](docs/VERIFICATION.md#hosted-colab).

## What the ML engine does

- UTF-8 CSV validation: at most 20 MB, 50,000 rows, 100 columns, and at least 50 rows with a valid target. Rejects malformed rows, blank/duplicate headers, infinite numeric values, constant targets, and classification classes with fewer than 10 examples. Supports up to 100 classes.
- Suggests classification for categorical/Boolean targets and integer-valued numeric targets with at most 20 unique values; otherwise suggests regression for numeric targets. The user can override ambiguous suggestions.
- Drops missing-target rows, records the count, and reserves a reproducible 20% test partition. Classification splits are stratified. The remaining 80% uses three-fold cross-validation with seed 42.
- Fits preprocessing independently inside each fold: numeric median imputation, categorical missing markers, one-hot encoding capped at 32 categories per feature, and scaling for linear models. Entirely missing numeric features use the imputer's zero fallback. Unseen categories are accepted at prediction time.
- Compares a dummy baseline with logistic regression/ridge, random forest, extra trees, and gradient boosting. Default configurations are tried first, followed by bounded Optuna TPE search spaces, rotating between families.
- Selects by highest mean macro F1 or lowest mean RMSE. Ties use the sum of the three pipeline fit times. Trial history also records total CV duration, including scoring and overhead. A run containing legacy trials uses total CV duration to break ties because those trials recorded only that measurement. Individual failed candidates are recorded and the dummy baseline is excluded from selection.
- Stops scheduling trials when the budget expires; the current fit and final evaluation finish afterward. Setup and bundle transfer are outside the search budget. A long default fit can prevent later families from being reached within a short budget; the report shows exactly what ran.
- Fits the selected pipeline on the training partition, evaluates it once on untouched test rows, and exports that same pipeline. It does not refit on all rows after reporting test scores.

New experiments automatically include detailed diagnostics. Classification reports include per-class precision/recall/F1/support, count and normalized confusion matrices, ROC and precision–recall curves, average precision, log loss, weighted F1, balanced accuracy, and (for binary targets) Brier score, calibration bins, and fixed-threshold tradeoffs. Regression reports include RMSE/MAE/R², median and 90th-percentile absolute error, worst errors, residual bias and spread, explained variance, prediction/residual plots, and a residual histogram.

## Detailed evaluation reports

The evaluation screen provides **View detailed report**, **Download HTML**, and **JSON**. Reports are self-contained, with an executive summary, metric explanations, ranked algorithm families, default-versus-best CV scores, all trial configurations, validation design, data-quality counts, class distributions or target quartiles, train/test/baseline comparisons, error examples, interpretation, and full fitted-estimator parameters and dependency versions. New fold records include training and validation scores for each of the three folds.

For a completed older experiment, click **Generate detailed evaluation**. This reconstructs its original split and inspects the saved pipeline; it does not refit the winning estimator, rerun search, change recorded selection/test scores, or change its serialized model. Original fold-level scores cannot be recovered without rerunning validation, so older reports explicitly state they are unavailable. Retain the original dataset and compatible dependencies.

Reports include a seeded **95% percentile bootstrap interval** for the primary test metric, using 200 full-test-set resamples, stratified by observed class for classification. It describes sampling variation conditional on the fitted model and observed class counts; it does not include model-search/training uncertainty and is not an individual prediction interval.

Permutation importance uses up to 300 held-out rows and three shuffles per feature. It considers the first 20 configured features and stops starting new features after a 12-second soft diagnostic budget. Reports disclose the exact coverage and retain negative importance values. Correlated features can obscure importance; these measure model reliance, not causal effects. Curves show at most 150 points and ten one-vs-rest classes; per-class metrics include every class. Prediction scatter plots show up to 500 rows; error summaries, numerical metrics, and bootstrap resampling use all test rows.

General binary reports use the second saved class label as positive. Retention reports use the configured nonrenewal label for probability curves, calibration and threshold comparisons. For older runs with a different positive class, **Refresh retention report** recalculates the diagnostics from the existing fitted model and keeps outreach rankings intact. Threshold comparisons are descriptive: they never tune the serving threshold. After using test diagnostics to guide model changes, reserve a fresh final holdout for the next evaluation.

Open the HTML report and use your browser’s **Print → Save as PDF** for a document copy. Expand the complete trial-history section before printing if you want every configuration included. The app produces HTML/JSON directly; PDF saving uses the browser.

Generate synthetic example reports with `.venv/Scripts/python.exe scripts/generate_example_reports.py`. The HTML reports are saved under `data/report-preview/reports/`. Each run evaluates the reporting workflow on sample data.

This validation assumes independent rows. Grouped observations, forecasting, feature leakage already present in the dataset, causal inference, and domain-specific decisions require a suitable external validation design.

## Predictions and model exports

```python
import requests

response = requests.post(
    'http://127.0.0.1:8000/api/v1/models/YOUR_EXPERIMENT_ID/predict',
    json={'records': [{
        'tenure_months': 24,
        'monthly_spend': 80.0,
        'support_tickets': 2,
        'usage_score': 0.5,
        'plan': 'standard',
    }]},
)
response.raise_for_status()
print(response.json())
```

Use exactly the selected features, omit the target, and send JSON numbers for numeric features. Nulls are imputed. Requests accept 1–1,000 records and reject missing/unexpected columns and incompatible types. Classification responses include the class ordering and probabilities.

The model export ZIP includes `model.skops`, the experiment manifest, input schema and class labels, `requirements.txt`, a standalone `predict-example.py`, and the evaluation report. Recreate the exact dependency versions with Python 3.12 and run the example from the extracted directory. Persistence is not guaranteed across dependency upgrades.

Result imports validate originating experiment checksums, environment versions, schema, split counts, winner ranking, estimator parameters, class labels, and prediction compatibility. Imports publish the validated artifact directory atomically. Archives are bounded to 250 MB compressed / 512 MB extracted with duplicate/path/link checks. `skops` uses a fixed reviewed type allowlist; artifact-provided unknown types are never automatically trusted. Imported metrics remain the notebook's evaluation output, not cryptographically verified evidence that training occurred.

## API

All endpoints are under `/api/v1`; interactive schemas are in `/docs`.

| Endpoint | Purpose |
|---|---|
| `GET /health` | API status and worker heartbeat |
| `GET /colab-api` | Check OAuth client availability and connection state |
| `POST /colab-api/connect` | Sign in and check standard CPU access without uploading data |
| `POST /colab-api/disconnect` | Discard the local Google session |
| `GET, POST /datasets` | List or upload CSV datasets |
| `GET, DELETE /datasets/{id}` | Profile or delete an unreferenced dataset |
| `GET, POST /experiments` | List or create an immutable experiment |
| `GET /experiments/{id}` | Status, progress, trials, and results |
| `POST /experiments/{id}/cancel` | Cancel local training or an active automatic Colab run with a JSON POST |
| `POST /experiments/{id}/colab-api` | Retry a direct API experiment with `{"dataset_id":"…","consent":"train_in_colab"}` |
| `POST /experiments/{id}/colab-mcp` | Retry an inactive MCP experiment on localhost with `{"dataset_id":"…","consent":"train_in_colab"}` |
| `GET /experiments/{id}/report?format=html\|json` | Download evaluation report |
| `GET /experiments/{id}/report?download=false` | Open the HTML report inline |
| `POST /experiments/{id}/report/refresh` | Generate detailed diagnostics for a saved model |
| `GET /experiments/{id}/export` | Download model package |
| `POST /models/{id}/predict` | Batch predictions |

Local runs progress from `queued` to `running` and finish as `completed`, `failed`, or `cancelled`. A local retry creates a new experiment.

Starting Colab requires `"execution":"colab"` and `"colab_consent":"train_in_colab"` in the creation JSON. Include `"colab_connection":"api"` to request a direct runtime. Omitting the connection preserves MCP behavior. Retries retain the original connection. Use the localhost dashboard origin and JSON for Colab control requests. Colab runs progress from `colab_running` to `completed`, `failed`, or `cancelled`. An experiment saved while another session is active stays `colab_ready` until you explicitly retry. Older pending experiments also become retryable without any automatic transfer. Completed runs are immutable. Datasets used by saved experiments cannot be deleted.

## Development and verification

```powershell
uv sync --frozen --extra dev
.venv/Scripts/python.exe -m pytest -q
cd frontend
npm ci
npm run build
npm run dev
```

Vite runs on `http://127.0.0.1:5173` and proxies API requests to port 8000; start the backend separately. Production serves the built UI from port 8000. Set `AUTOFORGE_DATA_DIR` to choose a separate data directory. Database, raw CSVs, trial checkpoints, logs, and artifacts default to ignored `data/`. Python installations, virtual environments, and frontend dependencies are ignored as well.

The tests cover all three task types, local execution/cancellation/recovery, portable result round trips, prediction parity, unseen categories/nulls, validation/leakage checks, incompatible/tampered/unsupported bundles, checkpoint identity, and serialization for every supported estimator family.

Run `.venv/Scripts/python.exe scripts/verify_portable.py` to verify the Colab trainer locally. It uses synthetic churn data, creates a fresh uv environment with the frozen lock, runs eight trials, and validates the returned artifacts. To test a hosted runtime, start a synthetic experiment with **Train in Colab** and check that its evaluation and predictions become available.

## Project layout

```text
src/autoforge/     API, queue worker, shared engine, bundles, inference, reports
frontend/         React dashboard
samples/          Synthetic datasets for general and retention workflows
docs/             Verification, a churn case study, and one detailed evaluation
tests/            Integration, persistence, lifecycle, and validation tests
scripts/          Sample generation and isolated portable-package verification
start.ps1         Install, build, and run on Windows
uv.lock           Universal Python dependency lock
```

Bind to localhost only. This local application has no authentication or tenant isolation and should not be exposed publicly. Cloud deployment, headless Google sign-in, GPU algorithms, forecasting, text models, and merged datasets are outside this release.

## Renewal retention mode

Use the sidebar **Mode** selector to switch between General and Retention. Both modes share datasets. General lists all experiments, while Retention lists renewal experiments. Switching modes keeps training jobs running.

1. In Retention, choose **Load renewal sample**, then **Create experiment**. The synthetic history contains 256 account renewals from January through August 2025. For your own history, map the account ID, snapshot date, renewal date, binary outcome, non-renewal label, and numeric usage change (lower values mean a larger decline). Supply the date through which all renewal outcomes are known.
2. Choose predictors known on the review date and a monthly capacity (default 15). Each event uses its latest snapshot before the renewal month. At least five complete monthly cohorts are needed, with both outcomes available in the training history for each validation fold. Three expanding monthly folds select by mean precision at capacity. The latest complete month is held out.
3. Train locally or in Google Colab. Completed results compare the model, a usage-decline rule and random selection on the same accounts. Lift is precision divided by cohort prevalence. Recall and lift are unavailable when the cohort has no non-renewals.
4. Under **Review upcoming renewals**, upload a fresh snapshot. For the sample, download the supplied September snapshot and review it as of August 31, 2025. Download the ranked queue as CSV. The latest snapshot at or before the review date is used. IDs break score ties. Excluded input rows include out-of-period renewals, future snapshots and superseded snapshots.

The local endpoint `POST /api/v1/models/{id}/renewal-queue` accepts multipart fields `file`, `review_date` (YYYY-MM-DD), and `capacity`. It returns eligible and excluded counts and the selected rows in ranked order. A scoring file may contain one or more rows and needs no outcome column.
