# Verification

## Automated checks

The Windows verification suite uses Python 3.12 and the frozen lock files.

- The 64 Python tests cover local worker execution and cancellation, Colab API and MCP orchestration, malformed archives, preprocessing, model selection, detailed evaluation, and prediction parity after import.
- TypeScript compilation and the Vite production build verify the frontend.
- The portable trainer check installs from its frozen lock in an isolated environment, completes eight trials, and validates the results.

## Local training

The [customer churn case study](customer-churn-case-study.md) follows a five-minute local search on 240 synthetic customer records. AutoForge completed 387 training configurations and selected Extra Trees by cross-validation. The [detailed evaluation](customer-churn-full-report.html) includes the 48-record holdout, model comparisons, feature importance, and classification diagnostics.

Browser checks covered the experiment setup, General and Retention modes, narrow layouts, trial history, report export, and comparison of saved experiments.

## Hosted Colab

Both hosted checks used the synthetic customer-churn sample. AutoForge downloaded the results automatically, verified the archive and model, and served predictions locally.

| Connection | Completed trials | Selected model | Held-out accuracy | Macro F1 | ROC AUC |
| --- | ---: | --- | ---: | ---: | ---: |
| Direct Colab API | 358 | Extra Trees | 85.42% | 0.8426 | 0.9274 |
| Notebook via MCP | 360 | Extra Trees | 85.42% | 0.8426 | 0.9274 |

The API run used a dedicated standard CPU runtime. AutoForge confirmed runtime release and checked prediction parity against the exported model, including an input with an unseen category and a missing value. The MCP run checked progress polling, retrieval, and evaluation after reload. Automated tests exercised cancellation with a controlled session.
