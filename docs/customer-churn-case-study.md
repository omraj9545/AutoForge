# Which customers did AutoForge miss?

AutoForge selected an Extra Trees classifier for a synthetic customer churn dataset. It correctly identified **14 of the 19 customers who churned** in the held-out sample. It missed five others, including one it classified as staying with 94% probability.

## The experiment

The CSV contains 240 synthetic customer records. The task was to predict `churn` from tenure, monthly spend, support tickets, usage score and plan. Five spend values and three plan values were missing. Each training fold learned its own preprocessing. Macro F1 gave churners and customers who stayed equal weight in model selection.

AutoForge reserved 48 stratified test records and used three-fold cross-validation on the other 192. A five-minute local CPU search evaluated four default configurations and 383 Optuna configurations. All 387 finished successfully.

| Candidate | Mean validation macro F1 |
| --- | ---: |
| Dummy classifier, always predicts the majority class | 0.3725 |
| Best default, random forest | 0.8240 |
| Extra Trees with default settings | 0.8236 |
| Selected Extra Trees configuration | **0.8849** |

Searching improved the best observed validation score by **0.0609** over the strongest default. The winner used 150 trees, maximum depth 20, at least two samples per leaf and all features available at each split. Its three validation scores ranged from 0.8551 to 0.9352. Only the selected trained model and the dummy reference were evaluated on the test partition in this run, so the search comparison above is a validation result.

## Reading the held-out results

| Actual outcome | Predicted staying | Predicted churn |
| --- | ---: | ---: |
| Stayed | 27 | 2 |
| Churned | 5 | 14 |

The fitted model scored **0.8426 macro F1** on the test set. The dummy classifier scored 0.3766. If a churn prediction triggered a retention call, 14 of 16 calls would reach a churner in this sample, while five churners would receive no call. CSV row 36 was the most confident mistake. A high score for the predicted class can still accompany a wrong decision.

The fixed-model 95% bootstrap interval for test macro F1 was **0.738–0.934**, using 200 stratified resamples. With only 48 held-out observations, the point estimate has considerable uncertainty. A real retention decision would also require customer data from the intended population and an independent evaluation of contact costs and missed churn.

## Inspect or reproduce the run

Open the [detailed HTML evaluation](customer-churn-full-report.html) to expand the trial history or inspect calibration, feature importance, and individual errors. Use your browser’s print dialog to save a PDF.

To run the same experiment, load the [customer churn CSV](../samples/customer-churn.csv), select `churn` as the classification target, keep all five predictors, and choose **Local → Quick (5 minutes)**. The split uses seed 42. Hardware speed and concurrent workloads affect how many trials fit in the budget and which configuration wins.

## Retention review with a ten-call budget

A retention analyst has more accounts to review than the team can contact. For each weekly snapshot, score each eligible account, sort by its score for churn, and allocate the available calls to the first ten. Set capacity from staffing before checking the outcomes.

I tested this rule on the same 48 held-out synthetic records as the case study above. The ranking tool received only the five predictors and a record identifier. I joined the observed churn labels after ranking. The model was already fitted.

| Measure | Ten highest scores | Ten selected at random, in expectation |
| --- | ---: | ---: |
| Accounts reviewed | 10 | 10 |
| Actual churners reached | 9 | 3.96 |
| Precision among reviewed accounts | 90.0% | 39.6% |
| Share of all 19 churners reached | 47.4% | 20.8% |

The queue concentrated churners by 2.27× relative to random selection. One reviewed account stayed and ten churners fell outside capacity. The random benchmark is calculated from the observed prevalence. The [example queue](churn-review-example.csv) includes one-based source record numbers and retrospective outcomes for audit.

### Run it on a new snapshot

Start AutoForge and select a completed churn classifier. Use its experiment ID from the URL. Prepare a CSV with one row per eligible account, a unique account ID, and the model's feature columns as they were known at scoring time. Outcomes are optional and ignored unless configured as predictors, so exclude outcome-derived features during training.

From the project root, run the following with your own model ID and file paths. Use the port shown in your AutoForge URL.

```powershell
uv run python scripts/rank_accounts.py YOUR_MODEL_ID weekly_accounts.csv --id-column account_id --positive-class yes --capacity 10 --port 8000 --output review_queue.csv
```

The output contains rank, account ID, and model score. Equal scores retain input order. Score all eligible accounts together before distributing the queue. On real data, define churn over a fixed future window and test the rule on a later cohort. To measure whether outreach prevents churn, randomize outreach within a comparable eligible group and observe outcomes after that window closes.
