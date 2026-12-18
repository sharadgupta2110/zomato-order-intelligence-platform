# Zomato Order Intelligence Platform

This capstone uses synthetic food-delivery data. The planned system will estimate delivery time, flag orders at risk of cancellation, segment customers, detect unusual baskets, recommend restaurants, and answer support questions from a fictional policy corpus. A FastAPI service will expose the predictions and support answers.

The required packages run on a CPU and are pinned to the versions installed during setup. The raw datasets are generated locally with seed 2026.

## Setup

From the repository root in Windows PowerShell, run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import numpy, pandas, scipy, sklearn; print(numpy.__version__, pandas.__version__, scipy.__version__, sklearn.__version__)"
```

The commands use the virtual environment's Python directly. On macOS or Linux, use `python3.12 -m venv .venv` and replace `.\.venv\Scripts\python.exe` with `./.venv/bin/python`.

## Reproduce the raw datasets

Run from the repository root after setup. The generator writes all eight files into `data/` and replaces any existing copies.

```powershell
.\.venv\Scripts\python.exe data/generate_data.py
```

The first line reports 12,400 rows, 12,000 unique order IDs, and 400 exact duplicate rows. The full run output and schema checks are in [the verification log](docs/verification_log.md).

### Raw orders data dictionary

`orders.csv` contains 12,400 raw rows with deliberate data-quality issues.

| Column | Meaning |
| --- | --- |
| `order_id` | Order identifier. |
| `customer_id` | Customer identifier that joins to `customers.csv`. |
| `restaurant_id` | Restaurant identifier that joins to `restaurants.csv`. |
| `order_ts` | Order time in `YYYY-MM-DD HH:MM` or `DD/MM/YYYY HH:MM`. |
| `city` | Order city. Raw values may have inconsistent case, stray spaces, or the spelling Bangalore. |
| `items` | Number of items in the basket. |
| `order_value_inr` | Basket value in Indian rupees. Some values appear as text such as `INR 1,240`. |
| `distance_km` | Restaurant-to-customer distance in kilometres. |
| `prep_time_min` | Kitchen preparation time in minutes. |
| `rider_load` | Number of orders already assigned to the rider. |
| `weather` | `clear`, `rain`, `heavy_rain`, or the literal missing marker `NA`. |
| `payment_mode` | Method used to pay for the order. |
| `promo_used` | Whether a promotion was used (0 or 1). |
| `delivery_time_min` | Delivery time in minutes, the Part B Stage 1 regression target. |
| `cancelled` | Whether the order was cancelled (0 or 1), the Part B Stage 2 classification target. |
| `refund_issued` | Whether a refund was issued (0 or 1), recorded after the order outcome. |

### Other generated files

| File | Rows or records | Fields and meaning |
| --- | ---: | --- |
| `restaurants.csv` | 240 | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, and `price_tier` from 1 to 3. |
| `customers.csv` | 1,800 | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share` describe customers drawn from three hidden behavioural segments. |
| `anomaly_truth.csv` | 120 | `order_id` identifies an injected abnormal basket. Use these IDs only to score anomaly detection. |
| `interactions.csv` | 19,694 | `user_id`, `restaurant_id`, and `rating` from 1 to 5. The rating panel has its own user IDs, separate from customer IDs. |
| `tickets.csv` | 600 | `ticket_id`, `text`, and `category` (`delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, `account`). |
| `help_center.json` | 18 | Fictional policy documents with `doc_id` and `text`. |
| `golden_set.json` | 16 | Evaluation records with a `question` and the policy's `expected_doc_id`. |

## Reproduce the Part A data audit

Run from the repository root with the raw datasets present.

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts/partA_clean_and_audit.py
```

```text
Training join: 9,568 rows, unmatched restaurant/customer: 0/0. NumPy max absolute differences (percentage points/minutes): 3.55e-15/1.07e-13. All assertions passed.
Shapiro p (clear/rain): 2.17467e-09/9.23174e-06. Mann-Whitney U p: 3.26992e-65. Kruskal-Wallis H p: 0.558898. Chi-square p: 2.91723e-39. Mean delivery 95% CI: [53.6249, 54.2083] min.
Cleaned orders: 11,960. Train/test rows: 9,568/2,392. Outliers: 124/30. Imputed missing cells: 0/0. All assertions passed.
```

The command writes `data/train.csv` and `data/test.csv` with missing cells preserved, and `data/train_imputed.csv` and `data/test_imputed.csv` with those cells filled using training statistics. It reads the imputed training CSV for the joins, delivery summaries, exploratory analysis, and hypothesis tests. The results are in [the data audit](reports/partA_data_audit.md).

## Reproduce Part B Stage 1 delivery-time regression

| Item | Command or result |
| --- | --- |
| Run from the repository root after Part A | In PowerShell, set `$env:PYTHONPATH = "."` and run `.\.venv\Scripts\python.exe -W error scripts/partB_eta.py`. |
| Final result | Lasso finished with a test RMSE of 6.110596 minutes, a 58.57% reduction from the 14.749624-minute baseline. The script logged 86 rows and verified five predictions after reloading the pipeline. |
| Outputs | `experiments/experiment_log.csv`, `reports/partB_eta_model.md`, and `models/eta_pipeline.joblib`. Only the `FINAL` experiment row contains test metrics. |
| CPU stack | XGBoost 3.0.5 uses CPU histogram trees. The other ETA models use the pinned scikit-learn stack. |

## Reproduce Part B Stage 2 cancellation-risk classification

| Item | Command or result |
| --- | --- |
| Run from the repository root after Part A | In PowerShell, set `$env:PYTHONPATH = "."` and run `.\.venv\Scripts\python.exe -W error scripts/partB_cancel.py` after installing the pinned requirements. |
| Measured results | Weighted XGBoost achieved mean CV PR-AUC 0.213858 and held-out PR-AUC 0.253664. The training-selected threshold is 0.62. Modeled test cost was INR 6,208.19 per 1,000 orders versus INR 6,440.22 at 0.50. |
| Reports and experiments | `reports/partB_cancel_risk.md`, `experiments/cancel_experiment_log.csv`, and the 91-row `experiments/cancel_cost_sweep.csv`. |
| Model outputs | `models/cancel_pipeline.joblib` and `models/cancel_threshold.json`. Use the JSON threshold to flag scores at or above the cutoff. |
| Explanation and fitted inputs | SHAP 0.49.1 explains the XGBoost raw log-odds. `fitted_cancel_features` in `src/cancel_evaluation.py` exposes the saved feature and preprocessing steps for reuse. |

## Reproduce Part B Stage 3 neural challenger

| Item | Command or result |
| --- | --- |
| Install | Run the setup install command with the updated requirements. The PyTorch CPU wheel is pinned to `2.7.1+cpu`. |
| Run from the repository root after Stage 2 | In PowerShell, set `$env:PYTHONPATH = "."` and run `.\.venv\Scripts\python.exe -W error scripts/partB_neural.py`. |
| Measured result | The best epoch was 13. The challenger achieved test PR-AUC 0.204874 and modeled cost INR 6,170.57 per 1,000 orders at its validation-selected threshold of 0.64. |
| Outputs | `models/cancel_mlp.pt` stores the best weights. `reports/partB_neural_challenger.md` records epoch history, threshold selection, reload verification, and the Stage 2 comparison. |

## Reproduce Part C customer intelligence

From the repository root in PowerShell, set `$env:PYTHONPATH = "."` and run
`.\.venv\Scripts\python.exe -W error scripts/partC_customer_intelligence.py`
after Part A. The script writes `reports/partC_customer_intelligence.md`.
It selected three customer segments, measured a Z-score basket detection F1
of 1.000000, and measured item-based rating RMSE of 1.005450.

## Reproduce Part D ticket triage and retrieval

Install the pinned requirements, then run from the repository root in PowerShell.

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts/partD_build_index.py
.\.venv\Scripts\python.exe scripts/partD_evaluate.py
```

The first run needs the public model weights. The scripts use pinned revisions of
Qwen2.5-0.5B-Instruct, all-MiniLM-L6-v2, and the ms-marco MiniLM cross-encoder on
CPU. To reuse local snapshots, set `PARTD_TRIAGE_MODEL`, `PARTD_EMBED_MODEL`, and
`PARTD_RERANK_MODEL` to their directories. The build recreates the policy
collection in the ignored `chroma_store/` directory, and evaluation writes
`reports/partD_support_assistant.md`.

On the fixed evaluation samples, triage accuracy was 80% zero-shot and 94%
few-shot, with zero invalid outputs. Hybrid and reranked retrieval both reached
87.5% Hit Rate@3. Reranking increased MRR from 0.743229 to 0.861979.

### Part D tasks 4–6

From the repository root, build the index with the Day 7 command above. With
the same Python 3.12 virtual environment, pinned dependencies, and three local
model snapshots, run:

```powershell
$env:PYTHONPATH = "."
$env:PARTD_TRIAGE_MODEL = ".cache/partd/triage"
$env:PARTD_EMBED_MODEL = ".cache/partd/embed"
$env:PARTD_RERANK_MODEL = ".cache/partd/rerank"
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -u scripts/partD_evaluate_answers.py
```

The command prints the selected threshold (0.25, with 20 of 24 correct gate
decisions) and the guardrail and judge results, refreshes
the Day 8 section of `reports/partD_support_assistant.md`, and saves judge
details in ignored `.cache/partd/day8_judge.json`. Qwen runs locally for answer
generation, injection screening and judging. This run uses the verified Day 7
MiniLM embeddings and cross-encoder. No new dependency pins are needed.
The snapshots must already be available for the offline command.

The human review uses answer IDs 9 through 16 in order. After scoring them
independently, rerun the script with `--ratings` followed by the eight integer
scores. That mode uses the saved judge results to update the comparison.
To reproduce the submitted comparison after generating the judge cache, run:

```powershell
.\.venv\Scripts\python.exe scripts/partD_evaluate_answers.py --ratings 2 5 3 1 5 5 5 2
```

The mean absolute difference was 1.375 points, with 5 of 8 answers within
one point.
When reproducing Day 7 and Day 8 together, run the Day 7 evaluator first and
the Day 8 evaluator second to regenerate the full report.

## Run the API and its checks

From the repository root, use the existing pinned environment. Build the
Chroma index with the Part D command above if it is absent. With the cached
Day 7 model snapshots, use this PowerShell setup and startup command:

```powershell
$env:PYTHONPATH = "."
$env:PARTD_TRIAGE_MODEL = ".cache/partd/triage"
$env:PARTD_EMBED_MODEL = ".cache/partd/embed"
$env:PARTD_RERANK_MODEL = ".cache/partd/rerank"
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Run the checks from the repository root with the same environment variables.
TestClient starts and shuts down the app in-process:

```powershell
.\.venv\Scripts\python.exe -u tests/api_checks.py
```

The checks cover all six endpoints, invalid request bodies, prediction parity
on five eligible test orders, cancellation flags, and support override refusal.
Use `GET /info` for the order fields, model feature lists and artifact versions.

## Package and check a release

Run from the repository root in PowerShell. The gates use the saved models and threshold without fitting.

```powershell
$env:PYTHONPATH = "."
$python = ".\.venv\Scripts\python.exe"
& $python -m mlops.pipeline_gates
```

The verified run passed all three gates and exited 0. Any failed gate exits 1.
Use `--train PATH` for a disposable training copy or `--min-minority-share 0.05` to set the minimum fraction.
A naturally rare event may need a lower minimum because a representative sample can contain fewer than 5% positive cases.

With Docker installed, build and start the CPU image, then check health once Uvicorn is ready.

```powershell
docker build -t zomato-api .
docker run --rm -d --name zomato-api -p 127.0.0.1:8000:8000 zomato-api
(Invoke-WebRequest http://127.0.0.1:8000/health -UseBasicParsing).Content
docker stop zomato-api
```

Docker was unavailable here. The local Uvicorn command above served HTTP 200 with `{"status":"ok"}`.
The image excludes Chroma and cached model weights. With `PARTD_SUPPORT_DISABLED=1`, ordinary policy requests return a refusal with empty sources.
Only set it to 0 after providing the Part D snapshots and the index built by `scripts/partD_build_index.py`.
See [verification evidence](docs/verification_log.md) for the fallback and isolated failure commands.

## Verify service monitoring and drift

Run from the root with the saved pipelines available and no other process writing to the same log.

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe -u scripts/partE_verify.py
```

The script compares both test distributions, sends 200 seeded POST requests through TestClient,
checks the metrics against just the appended records and prints the first 20 of those records.
The recorded run had 200 successes, zero errors and a 10% rolling cancellation flag rate.
P50, P95 and P99 were 21.5183, 32.4448 and 34.0245 ms on this machine. Timing varies by run.
Only shifted distance and weather exceeded 0.2 PSI.

The API appends to ignored `logs/predictions.jsonl`. Use `app.state.monitor.snapshot()` inside the running process
to read the counters, rolling flag rate and latency samples. The confidence fields are model-specific proxies.
See the [Part E report](reports/partE_serving_and_responsible_ai.md) for definitions and both comparisons,
and the [verification log](docs/verification_log.md) for the actual records.

## Planned layout

| Path | Purpose |
| --- | --- |
| `data/` | Synthetic data generator, generated files, and cleaned splits |
| `src/` | Reusable cleaning, feature engineering, and modelling code |
| `scripts/` | Commands that reproduce each part of the capstone |
| `reports/` | Analysis and evaluation reports |
| `experiments/` | Experiment results and settings |
| `models/` | Saved models and the cancellation threshold |
| `prompts/` | Support assistant prompt templates |
| `app/` | API and support assistant |
| `guardrails/` | Support input and output checks |
| `mlops/` | Release checks, monitoring, and drift detection |
| `tests/` | Verification scripts |
| `docs/` | Verification evidence, model cards, and decision records |

The local project instructions (`CAPSTONE_BRIEF.md`, `AGENTS.md`, and `DAY_*_TASKS.md`) are excluded by `.gitignore`.

## Phase 1 verification

The last three setup commands produced this output on Windows:

```text
Python 3.12.10
No broken requirements found.
2.2.6 3.0.0 1.15.3 1.6.1
```
