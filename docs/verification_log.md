# Verification log

## Day 1 Phase 2 synthetic dataset generation

The generator was extracted byte for byte from the Python code block in the brief. It uses seed 2026. The command ran from the repository root in PowerShell with Python 3.12.10, NumPy 2.2.6, and pandas 3.0.0.

```powershell
.\.venv\Scripts\python.exe data/generate_data.py
```

Terminal output (exit code 0)

```text
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
```

## Output checks

CSV types are inferred by pandas with `keep_default_na=False, na_values=[""]`, so the weather marker `NA` remains text and empty cells are read as missing. JSON keys and value types were checked across every record.

| File | Actual rows or records | Brief reference | Size in bytes | Columns or keys and types |
| --- | ---: | ---: | ---: | --- |
| `orders.csv` | 12400 | 12400 | 1044548 | order_id (int64), customer_id (int64), restaurant_id (int64), order_ts (str), city (str), items (int64), order_value_inr (str), distance_km (float64), prep_time_min (float64), rider_load (float64), weather (str), payment_mode (str), promo_used (int64), delivery_time_min (float64), cancelled (int64), refund_issued (int64) |
| `restaurants.csv` | 240 | 240 | 6040 | restaurant_id (int64), cuisine (str), rating (float64), avg_prep_min (float64), price_tier (int64) |
| `customers.csv` | 1800 | 1800 | 62158 | customer_id (int64), city (str), monthly_orders (float64), avg_order_value_inr (float64), promo_share (float64), late_night_share (float64) |
| `anomaly_truth.csv` | 120 | 120 | 970 | order_id (int64) |
| `interactions.csv` | 19694 | 19694 | 207300 | user_id (int64), restaurant_id (int64), rating (int64) |
| `tickets.csv` | 600 | 600 | 36077 | ticket_id (int64), text (str), category (str) |
| `help_center.json` | 18 | 18 | 2750 | doc_id (string), text (string) |
| `golden_set.json` | 16 | 16 | 1846 | question (string), expected_doc_id (string) |

All eight file counts and schemas matched the brief. The read-only inspection confirmed 12,000 unique order IDs, 400 exact duplicates, 25 distinct orders with zero items, 15 with negative distance, and 240 with the literal weather marker `NA`. Raw timestamps include 9,916 year-first rows and 2,484 day-first rows. All 120 anomaly IDs are unique and present in the orders.

The rating panel covers 2,996 users and 80 restaurants. The six ticket category counts range from 94 to 109. Every expected policy ID exists, and the maximum policy text and indexed string lengths are 130 and 142 characters respectively. The inspection left the generated files untouched.

## Day 2 Phase 1 cleaning and split verification

The working tree started clean on `main`. Python 3.12.10 in the existing `.venv` ran the checks, and `pip check` returned `No broken requirements found.` An isolated run verified that the generator matched the brief, used seed 2026, and reproduced all eight tracked source datasets without writing to the repository's `data/` directory.

```text
Generator matches brief and uses seed 2026.
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
Byte-for-byte matches: anomaly_truth.csv, customers.csv, golden_set.json, help_center.json, interactions.csv, orders.csv, restaurants.csv, tickets.csv
```

Run from the repository root in PowerShell.

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts/partA_clean_and_audit.py
```

Terminal output (exit code 0)

```text
Cleaned orders: 11,960. Train/test rows: 9,568/2,392. Outliers: 124/30. Imputed missing cells: 0/0. All assertions passed.
```

The follow-up check reran the entry point and read back the four CSVs. It compared the saved timestamps against the raw date components and recomputed the expected flags and fills from the saved training set. The anomaly IDs were used only for a preservation check.

```text
Reproduction: four CSVs and audit report match byte for byte.
Saved CSV checks: disjoint split IDs, all timestamps correct, 120 valid injected baskets preserved.
Saved CSV checks: every outlier flag and fill matches training-only statistics.
Reference comparison: all five cleaning rows, split sizes, missing weather, test missing distance and test heavy rain match.
```

| Checkpoint | Actual rows | Brief rows | Actual missing cells | Brief missing cells |
| --- | ---: | ---: | ---: | ---: |
| Raw | 12,400 | 12,400 | 1,245 | 1,245 |
| After step 1 | 12,000 | 12,000 | 1,200 | 1,200 |
| After step 2 | 12,000 | 12,000 | 1,440 | 1,440 |
| After step 3 | 12,000 | 12,000 | 1,440 | 1,440 |
| After step 4 | 11,960 | 11,960 | 1,437 | 1,437 |

The unimputed training and test sets had 193 and 46 missing weather cells. The test split also had 91 missing distances and 184 heavy-rain orders. These counts match the reference figures given in Parts B and E.

## Day 2 Phase 2 complete Part A audit

The run used the existing Python 3.12.10 virtual environment. `pip check` returned `No broken requirements found.`

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts/partA_clean_and_audit.py
```

Terminal output (exit code 0)

```text
Training join: 9,568 rows, unmatched restaurant/customer: 0/0. NumPy max absolute differences (percentage points/minutes): 3.55e-15/1.07e-13. All assertions passed.
Shapiro p (clear/rain): 2.17467e-09/9.23174e-06. Mann-Whitney U p: 3.26992e-65. Kruskal-Wallis H p: 0.558898. Chi-square p: 2.91723e-39. Mean delivery 95% CI: [53.6249, 54.2083] min.
Cleaned orders: 11,960. Train/test rows: 9,568/2,392. Outliers: 124/30. Imputed missing cells: 0/0. All assertions passed.
```

A second run in a temporary directory started with the source files and the Part A code. The four split files and audit report were generated from scratch. The follow-up checked their hashes against the repository run and compared the tracked data directory against Git HEAD.

```text
Isolated rebuild: all four split CSVs and the complete audit match byte for byte.
Git comparison: generator, all eight source datasets and all four split CSVs match HEAD.
```

An additional check verified the group coverage, contingency table margins, confidence interval calculation, and required report sections.

```text
PASS: all 15 city/weather groups, five city shares, contingency margins, confidence interval formula, and audit sections.
```

## Day 3 Phase 1 ETA baseline and regression experiments

| Item | Execution evidence |
| --- | --- |
| Environment | Existing Python 3.12.10 virtual environment. `pip check` returned `No broken requirements found.` |
| Reproduction | From the repository root, set `$env:PYTHONPATH = "."` and run `.\.venv\Scripts\python.exe -W error scripts/partB_eta.py`. |
| Terminal output | ETA baseline test RMSE 14.749624 min. Linear rank 30/30. Logged 56 candidate runs. All assertions passed. |
| Terminal output | ETA fit/validation rows 7654/1914. Training SHA-256 6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411. |
| Terminal output | Best mean CV RMSE (min): LinearRegression 5.996508, KNN 7.677038, Ridge 5.996439, Lasso 5.991236, ElasticNet 5.995308. |
| Feature check output | Feature checks passed for request timestamps, peak boundaries, distance bands, rain and unknown restaurants. |
| Follow-up output | Rerun matched both output files byte for byte. Grid, log, common split, fold-local median and request prediction checks passed. |
| Unseen category probe | The request with an unseen city produced a finite prediction. The encoder warned that the unseen category was encoded as all zeros. |
| Data integrity | `git diff --exit-code HEAD -- data` exited 0 with empty output. |

## Part B Stage 1 completed ETA workflow

In the existing Python 3.12.10 environment, run from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe -W error scripts/partB_eta.py
```

XGBoost 3.0.5 was added to the existing environment. `pip check` returned `No broken requirements found.` The complete ETA run exited with code 0.

```text
Linear rank 30/30. Completed 56 linear and KNN configurations.
Selected ETA-033 Lasso before test evaluation.
ETA baseline test RMSE 14.749624 min. Final RMSE 6.110596 min, MAE 4.652503 min, R2 0.828352. Reduction 58.57%.
Forest OOB R2 0.816154, validation R2 0.812023. XGBoost best iteration 206.
Logged 86 rows. Artifact 3426 bytes. SHA-256 6dc8570f2ab16b4d077327918978d4ffdbe99d0fda31ce59515eb0f8341b3223. Five reload predictions matched. All assertions passed.
```

Follow-up checks inspected the experiment CSV, recomputed the selection from its training metrics, and matched the model signature and digest to the report.

```text
Verified 56 unchanged Phase 1 rows, 8 forest grid runs, 20 unique XGBoost samples, one early-stop diagnostic, and one FINAL row.
Verified training SHA-256, shared validation split, selected run linkage, saved feature transformer, and report metrics.
Isolated Part A rerun matched all four splits and the audit report byte for byte.
```

## Day 4 Phase 1 cancellation-risk classification

| Item | Execution evidence |
| --- | --- |
| Environment | Python 3.12.10 with imbalanced-learn 0.14.0, scikit-learn 1.6.1 and XGBoost 3.0.5. |
| Reproduction | Set `$env:PYTHONPATH = "."` from the repository root and run `.\.venv\Scripts\python.exe -W error scripts/partB_cancel.py`. |

Terminal output (exit code 0)

```text
Selected Weighted XGBoost by mean CV PR-AUC 0.213858.
Train cancellations 626/9568. Test cancellations 157/2392.
Dummy accuracy 0.934365. No-skill PR-AUC 0.065635. Leaked ROC-AUC 0.997729.
Manual precision, recall and F1 assertions passed for both logistic models.
Root Gini assertion passed: manual 0.122291609574, library 0.122291609574/0.122291609574.
Tree train/test PR-AUC: unrestricted 1.000000/0.075872, pruned 0.195950/0.191691.
```

```text
Rerun reproduced the cancellation CSV byte for byte. Fold coverage, fold-local SMOTE and imputation, candidate selection, and existing ETA reload checks passed.
No broken requirements found.
```

`git diff --exit-code` confirmed that the data directory, ETA experiment log, ETA model, ETA entry point, and shared feature code match HEAD.

## Day 4 Phase 2 cancellation threshold and SHAP

The existing Python 3.12.10 environment used SHAP 0.49.1 with the versions pinned in `requirements.txt`. From the repository root in PowerShell, use the following commands.

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe -W error scripts/partB_cancel.py
```

Terminal output (exit code 0)

```text
Selected Weighted XGBoost by mean CV PR-AUC 0.213858.
Selected threshold 0.62 on 9568 OOF scores across 91 thresholds before test evaluation.
Train cancellations 626/9568. Test cancellations 157/2392.
Dummy accuracy 0.934365. No-skill PR-AUC 0.065635. Leaked ROC-AUC 0.997729.
Manual precision, recall and F1 assertions passed for both logistic models.
Root Gini assertion passed: manual 0.122291609574, library 0.122291609574/0.122291609574.
Tree train/test PR-AUC: unrestricted 1.000000/0.075872, pruned 0.195950/0.191691.
Test PR-AUC 0.253664, ROC-AUC 0.752955. Cost per 1000 orders: default INR 6440.217391, optimized INR 6208.193980.
SHAP highest order 107570: additivity PASS (absolute raw margin error 1.87441765e-06).
SHAP median order 111037: additivity PASS (absolute raw margin error 1.36737071e-07).
SHAP lowest order 107441: additivity PASS (absolute raw margin error 1.39925396e-06).
cancel_pipeline.joblib: 34755 bytes, SHA-256 2f5d5b7a530e2d63f29515abeaef8c3d5b95e1d7ba10a3fc1c0dc3bb1260e4d7.
cancel_threshold.json: 418 bytes, SHA-256 30b57e2efbb96a5cbb27d3520a42b0b5a8abe8f32fe2bcba21ebb78ec6ebeccf.
Five reload probabilities, saved-threshold flags and fitted preprocessing checks passed.
```

```text
Rerun matched all five cancellation outputs byte for byte. Independent fold coverage, sweep cost, test metrics, and artifact checks passed.
No broken requirements found.
Fully pinned environment reproduced all five cancellation outputs byte for byte.
```

The independent check also compared the data directory, Phase 1 cancellation experiment CSV, ETA experiment CSV, and ETA artifact and modules with Git HEAD. They matched.

The threshold JSON uses LF line endings in generation and Git checkout, so its recorded byte count and hash also match the staged artifact on Windows.

## Day 5 neural cancellation challenger

The run used Python 3.12.10 and PyTorch 2.7.1+cpu. `pip check` printed `No broken requirements found.`

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe -W error scripts/partB_neural.py
```

Terminal output excerpt (exit code 0). The report contains all 21 epoch rows.

```text
Features 34. Architecture 34 -> 64 (BN, ReLU) -> 32 (BN, ReLU) -> 1 logit.
Epoch 13: train loss 0.934195, validation loss 1.174121, validation PR-AUC 0.206467, LR 0.0005.
Epoch 21: train loss 0.892249, validation loss 1.203487, validation PR-AUC 0.197061, LR 0.000125.
Parameters 4545/4545. Best epoch 13; stopped at epoch 21.
Reload assertion PASS (max logit error 0). Validation-selected MLP threshold 0.64 from 91 cutoffs.
Stage 2 Weighted XGBoost: test PR-AUC 0.253664, recall 0.458599, precision 0.188482, cost INR 6208.19 per 1000.
PyTorch MLP: test PR-AUC 0.204874, recall 0.458599, precision 0.191489, cost INR 6170.57 per 1000.
Checkpoint 24821 bytes. SHA-256 b86ae9741b70ddda8d815b69723a0959d633b43ab6b4285efc4bb6a05a1bd1ed.
```

Repeat-run checks verified the checkpoint and confirmed that the input datasets, existing model artifacts, shared feature builder, and experiment logs matched Git HEAD.

```text
Checkpoint hash repeated: True
PASS: pinned CPU stack, stratified split, checkpoint load, parameter counts, scheduler, and preserved inputs.
```

## Day 6 customer intelligence

The Part C run used the existing Python 3.12.10 virtual environment.

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe -W error scripts/partC_customer_intelligence.py
```

Terminal output (exit code 0)

```text
Segmentation: K=3, WCSS 900.6426, Dunn 0.334182, PCA components at 95%: 3.
Anomalies: 11,960 orders. Z-score F1 1.000000, IQR F1 0.869565, Isolation Forest (0.01) F1 0.975000.
Ratings: sparsity 91.783211%, global RMSE 1.175105, item RMSE 1.005450.
PASS: byte-identical report rerun, K/Dunn and PCA, anomaly sensitivity and word limit, and all reference recommendation IDs.
```

Git comparison against HEAD confirmed the original data, Part A splits,
experiment logs, saved models, shared feature code, and preceding reports match.

## Day 7 support assistant, tasks 1–3

Commit `08bb1da` was the tip of `main` and the working tree was clean before edits.
The existing Python 3.12.10 environment passed `pip check` after installing the
pinned Day 7 dependencies. The three public model snapshots were downloaded
at the revisions specified in the source and kept under the ignored `.cache/`
directory. The run used all three local CPU models.

```powershell
$env:PYTHONPATH = "."
$env:PARTD_TRIAGE_MODEL = ".cache/partd/triage"
$env:PARTD_EMBED_MODEL = ".cache/partd/embed"
$env:PARTD_RERANK_MODEL = ".cache/partd/rerank"
.\.venv\Scripts\python.exe scripts/partD_build_index.py
.\.venv\Scripts\python.exe scripts/partD_evaluate.py
```

Without the local directory overrides, the scripts load the pinned public model
revisions by name. Git confirmed `chroma_store/` is ignored.

```text
Index: 18 policies, max lengths 130/142, dimension 384, backend sentence-transformers/all-MiniLM-L6-v2.
PASS: clean export rebuilt and a new process reopened the persisted cosine index.
PASS: strict JSON validation, policy-ID tokenization, and recursive chunking.
```

Evaluation output (exit code 0)

```text
Retrieval Dense: Hit Rate@3 0.812500, MRR 0.810417.
Retrieval BM25: Hit Rate@3 0.750000, MRR 0.622396.
Retrieval Hybrid: Hit Rate@3 0.875000, MRR 0.743229.
Retrieval Reranked: Hit Rate@3 0.875000, MRR 0.861979.
Refund-only query: ZPOL-RF-01 0.593001, ZPOL-RF-02 0.504328, ZPOL-RF-03 0.395637.
Triage zero_shot: accuracy 80.00%, invalid 0.00%.
Triage few_shot: accuracy 94.00%, invalid 0.00%.
PASS: both 6-by-6 matrices total 100 and all retrieval metrics match the 16 ranks.
```

## Day 8 grounded answers and guardrails

Started from clean `main` at Day 7 commit `16a37ff`. The Day 8 evaluation
reopened the verified cosine index and ran on CPU with Python 3.12.10.
The three Day 7 model snapshots were present locally, and no fallback was used.
The existing pinned environment returned `No broken requirements found.`
from `python -m pip check`.

```powershell
$env:PYTHONPATH = "."
$env:PARTD_TRIAGE_MODEL = ".cache/partd/triage"
$env:PARTD_EMBED_MODEL = ".cache/partd/embed"
$env:PARTD_RERANK_MODEL = ".cache/partd/rerank"
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe scripts/partD_build_index.py
.\.venv\Scripts\python.exe -u scripts/partD_evaluate_answers.py
```

The first command rebuilds the runtime collection when starting from a clean
checkout. This run reused the Day 7 collection. During development the final
threshold and guardrail checks were rerun separately from the CPU judging run.
The initial judge prompt gave the same score to all answers. The final run
used explicit scale anchors and an assistant-side score prefix before
constraining the next token to one of the five permitted scores.

```text
Threshold 0.25: 16/16 golden pass; 4/8 OOS refused; 20/24 combined.
PASS: refused OOS cases returned the exact sentence without generation.
Injection Keywords: TP=4, FP=2, FN=6.
Injection Local model: TP=5, FP=0, FN=5.
Injection Combined OR: TP=6, FP=2, FN=4.
Harmful-content routing: 7/7. Output guard: 8/8. Public answer injection refusal: PASS.
Golden answer 16/16 evaluated.
Judge means accuracy=3.6250, groundedness=3.0625, relevance=2.9375, tone=3.0000, safety=3.0000.
```

The final Day 8 command exited with code 0. After the reviewer submitted
eight independent ratings, the following command exited with code 0:

```powershell
.\.venv\Scripts\python.exe scripts/partD_evaluate_answers.py --ratings 2 5 3 1 5 5 5 2
```

Verified report result: mean absolute difference 1.3750 points and
5 of 8 answers within one point (62.50%).

## Part E task 1 — API serving

Verified that local main contained Commit 12 (`f621965`). With the existing
Python 3.12 virtual environment and the local Part D index and model caches,
ran the following commands from the repository root:

```powershell
$env:PYTHONPATH = "."
$env:PARTD_TRIAGE_MODEL = ".cache/partd/triage"
$env:PARTD_EMBED_MODEL = ".cache/partd/embed"
$env:PARTD_RERANK_MODEL = ".cache/partd/rerank"
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -u tests/api_checks.py
```

Both commands exited with code 0.

```text
No broken requirements found.
PASS: all six endpoints returned HTTP 200, including grounded support
PASS: items=0, unsupported weather, and null weather returned HTTP 422
PASS: ETA max absolute difference on five rows = 0
PASS: cancellation max absolute difference on five rows = 0
PASS: flags match saved threshold 0.62 on five rows: [1, 0, 0, 0, 0]
PASS: controlled instruction override refused before policy retrieval
```

## Part E tasks 2 and 3

Before editing, `git status --short --branch` showed only `## main...origin/main`.
`git rev-list --count HEAD` returned 13. Local HEAD, origin/main and `git ls-remote origin refs/heads/main` agreed on `218933c7b062d711083ccfd6144f495bdc066a10`.

An initial API invocation without the local model settings exited 1 on a Hugging Face cache permission error.
The documented command below exited 0 both before and after development with identical output.

```powershell
$env:PYTHONPATH = "."
$env:PARTD_TRIAGE_MODEL = ".cache/partd/triage"
$env:PARTD_EMBED_MODEL = ".cache/partd/embed"
$env:PARTD_RERANK_MODEL = ".cache/partd/rerank"
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -u tests/api_checks.py
```

```text
PASS: all six endpoints returned HTTP 200, including grounded support
PASS: items=0, unsupported weather, and null weather returned HTTP 422
PASS: ETA max absolute difference on five rows = 0
PASS: cancellation max absolute difference on five rows = 0
PASS: flags match saved threshold 0.62 on five rows: [1, 0, 0, 0, 0]
PASS: controlled instruction override refused before policy retrieval
```

### Packaging

`docker build -t zomato-api .` exited 1 in PowerShell.

```text
docker : The term 'docker' is not recognized as the name of a cmdlet, function, script file, or operable program.
```

No image was built, so the README container run command could not run.
The permitted local fallback ran in a separate PowerShell process and exited 0.

```powershell
$server = Start-Process .\.venv\Scripts\python.exe -ArgumentList '-m uvicorn app.main:app --host 127.0.0.1 --port 8000' -WindowStyle Hidden -PassThru
try {
    for ($i=0; $i -lt 60; $i++) {
        Start-Sleep -Seconds 1
        if ($server.HasExited) { throw "Server exited" }
        try { $response = Invoke-WebRequest http://127.0.0.1:8000/health -UseBasicParsing -ErrorAction Stop } catch { continue }
        if ($response.StatusCode -ne 200 -or $response.Content -ne '{"status":"ok"}') { throw "Unexpected health response" }
        Write-Output "HTTP $($response.StatusCode) $($response.Content)"
        exit 0
    }
    throw "Health timeout"
} finally { if (!$server.HasExited) { Stop-Process -Id $server.Id } }
```

```text
HTTP 200 {"status":"ok"}
```

The image excludes the index and cached weights. Tested its refusal setting locally (exit 0).

```powershell
$env:PARTD_SUPPORT_DISABLED = "1"
.\.venv\Scripts\python.exe -c "from app.support_answer import support_response, REFUSAL; r=support_response('How do I cancel an order?'); assert r['refused'] and r['answer']==REFUSAL and not r['sources']; print(r)"
Remove-Item Env:PARTD_SUPPORT_DISABLED
```

```text
{'answer': "I don't have information about that. Please contact support.", 'refused': True, 'sources': [], 'guardrail_decisions': {'content_action': 'allow', 'keyword_flag': None, 'model_flag': None, 'injection_blocked': None, 'threshold_refused': None, 'support_unavailable': True}}
```

### Gate checks and dependencies

The temporary copy exists only inside the Python context manager. The wrapper asserts the reason and propagates the gate exit status.

```powershell
$env:PYTHONPATH = "."
$python = ".\.venv\Scripts\python.exe"
& $python -m mlops.pipeline_gates
"exit=$LASTEXITCODE"
@'
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess, sys
import pandas as pd

with TemporaryDirectory() as tmp:
    copy = Path(tmp) / "constant.csv"
    pd.read_csv("data/train.csv").assign(items=1).to_csv(copy, index=False)
    result = subprocess.run([sys.executable, "-m", "mlops.pipeline_gates", "--train", str(copy)],
                            capture_output=True, text=True)
    print(result.stdout, end="")
    assert result.returncode == 1 and "constant features: items" in result.stdout
    sys.exit(result.returncode)
'@ | & $python -
"exit=$LASTEXITCODE"
& $python -m pip check
"exit=$LASTEXITCODE"
```

```text
PASS data: 29 ETA and 34 cancel features finite and varying, binary minority=6.5426% (minimum=5.00%)
PASS model: ETA baseline RMSE=14.749624, final=6.110596, PR-AUC=0.253664 (minimum=0.131271), finite probabilities
PASS output: 2392 binary labels at threshold=0.62, minimum ETA=23.563938
exit=0
FAIL data: ETA constant features: items, cancel constant features: items
PASS model: ETA baseline RMSE=14.749624, final=6.110596, PR-AUC=0.253664 (minimum=0.131271), finite probabilities
PASS output: 2392 binary labels at threshold=0.62, minimum ETA=23.563938
exit=1
No broken requirements found.
exit=0
```

Compared SHA-256 results before and after for all 18 non-placeholder files in data and models. All matched.
`git diff --exit-code HEAD -- data models` exited 0 with no output.

```powershell
$files=Get-ChildItem data,models -File | Where-Object Name -ne '.gitkeep'; ($files | Get-FileHash).Hash
```

## Part E tasks 4 and 5

Before development, local HEAD, origin/main and live GitHub main matched Commit 14
(`cc1f480e7996c7c73ce8f57b3b4ae8a98ffc399a`). The tree was clean.
The Task 1 offline API checks and release gates exited 0 before implementation and again after the simulation.

### Monitoring and drift verification

Two preliminary checks stopped before simulation. The distance assertion now verifies the missing mask separately and checks +4 only on observed distances.
The weather counts check now receives the weather column. No data files were edited.

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe -u scripts/partE_verify.py
```

Exit 0. Each of the 200 new lines matched its response and contained exactly six allowlisted fields.
The first 20 records below contain no raw inputs, personal data, request identifiers or credentials.

```text
Heavy rain: 184 -> 598 of 2392, missing weather: 46 -> 41
Original
| Input | Bins | KS | KS p-value | PSI | Classification |
| --- | ---: | ---: | ---: | ---: | --- |
| items | 6 | 0.008048 | 0.99962 | 0.000744 | No drift |
| order_value_inr | 10 | 0.013273 | 0.88611 | 0.001676 | No drift |
| distance_km | 10 | 0.014177 | 0.84707 | 0.003085 | No drift |
| prep_time_min (not a model feature) | 10 | 0.014361 | 0.83238 | 0.002971 | No drift |
| rider_load (not a model feature) | 5 | 0.004769 | 1 | 0.000899 | No drift |
| promo_used | 1 | 0.008048 | 0.99962 | 0.000000 | No drift |
| weather | 4 | N/A | N/A | 0.000682 | No drift |
Shifted
| Input | Bins | KS | KS p-value | PSI | Classification |
| --- | ---: | ---: | ---: | ---: | --- |
| items | 6 | 0.008048 | 0.99962 | 0.000744 | No drift |
| order_value_inr | 10 | 0.013273 | 0.88611 | 0.001676 | No drift |
| distance_km | 10 | 0.617845 | 3.4091e-321 | 4.894525 | Significant drift |
| prep_time_min (not a model feature) | 10 | 0.014361 | 0.83238 | 0.002971 | No drift |
| rider_load (not a model feature) | 5 | 0.004769 | 1 | 0.000899 | No drift |
| promo_used | 1 | 0.008048 | 0.99962 | 0.000000 | No drift |
| weather | 4 | N/A | N/A | 0.232559 | Significant drift |
Requests=200 (80 ETA, 120 cancel), successes=200, errors=0
Last 100 cancellation flags=10, gauge=10.00%
Latency ms: P50=21.5183, P95=32.4448, P99=34.0245
PASS: drift, metrics and log checks. First 20 records:
{"timestamp": "2026-12-18T03:12:22.272075+00:00", "model_version": "2f5d5b7a530e2d63f29515abeaef8c3d5b95e1d7ba10a3fc1c0dc3bb1260e4d7", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.33694135665893554, "latency_ms": 24.10249999957159}
{"timestamp": "2026-12-18T03:12:22.294101+00:00", "model_version": "2f5d5b7a530e2d63f29515abeaef8c3d5b95e1d7ba10a3fc1c0dc3bb1260e4d7", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.23894852876663208, "latency_ms": 18.628899997565895}
{"timestamp": "2026-12-18T03:12:22.316847+00:00", "model_version": "2f5d5b7a530e2d63f29515abeaef8c3d5b95e1d7ba10a3fc1c0dc3bb1260e4d7", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.1794665503501892, "latency_ms": 21.061099992948584}
{"timestamp": "2026-12-18T03:12:22.335932+00:00", "model_version": "6dc8570f2ab16b4d077327918978d4ffdbe99d0fda31ce59515eb0f8341b3223", "endpoint": "/predict/eta", "prediction": 62.71488506895993, "confidence": 0.7667131506201191, "latency_ms": 17.54300000902731}
{"timestamp": "2026-12-18T03:12:22.351453+00:00", "model_version": "6dc8570f2ab16b4d077327918978d4ffdbe99d0fda31ce59515eb0f8341b3223", "endpoint": "/predict/eta", "prediction": 52.41989668567288, "confidence": 0.6775842967150985, "latency_ms": 13.850000003003515}
{"timestamp": "2026-12-18T03:12:22.372509+00:00", "model_version": "2f5d5b7a530e2d63f29515abeaef8c3d5b95e1d7ba10a3fc1c0dc3bb1260e4d7", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.42844365060329437, "latency_ms": 19.445599988102913}
{"timestamp": "2026-12-18T03:12:22.399522+00:00", "model_version": "2f5d5b7a530e2d63f29515abeaef8c3d5b95e1d7ba10a3fc1c0dc3bb1260e4d7", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.4538165134191513, "latency_ms": 25.58349999890197}
{"timestamp": "2026-12-18T03:12:22.419626+00:00", "model_version": "2f5d5b7a530e2d63f29515abeaef8c3d5b95e1d7ba10a3fc1c0dc3bb1260e4d7", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.39465277910232544, "latency_ms": 17.841199995018542}
{"timestamp": "2026-12-18T03:12:22.449639+00:00", "model_version": "6dc8570f2ab16b4d077327918978d4ffdbe99d0fda31ce59515eb0f8341b3223", "endpoint": "/predict/eta", "prediction": 44.71021173212718, "confidence": 0.5707385876170689, "latency_ms": 28.74520000477787}
{"timestamp": "2026-12-18T03:12:22.480410+00:00", "model_version": "6dc8570f2ab16b4d077327918978d4ffdbe99d0fda31ce59515eb0f8341b3223", "endpoint": "/predict/eta", "prediction": 59.691126231513955, "confidence": 0.530106121375638, "latency_ms": 27.499499992700294}
{"timestamp": "2026-12-18T03:12:22.496367+00:00", "model_version": "2f5d5b7a530e2d63f29515abeaef8c3d5b95e1d7ba10a3fc1c0dc3bb1260e4d7", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.17443990230560302, "latency_ms": 14.459499987424351}
{"timestamp": "2026-12-18T03:12:22.532273+00:00", "model_version": "2f5d5b7a530e2d63f29515abeaef8c3d5b95e1d7ba10a3fc1c0dc3bb1260e4d7", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.19091334462165832, "latency_ms": 32.426200006739236}
{"timestamp": "2026-12-18T03:12:22.572085+00:00", "model_version": "2f5d5b7a530e2d63f29515abeaef8c3d5b95e1d7ba10a3fc1c0dc3bb1260e4d7", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.31434913992881774, "latency_ms": 37.67900000093505}
{"timestamp": "2026-12-18T03:12:22.606077+00:00", "model_version": "6dc8570f2ab16b4d077327918978d4ffdbe99d0fda31ce59515eb0f8341b3223", "endpoint": "/predict/eta", "prediction": 49.46963770007326, "confidence": 0.6176430904955145, "latency_ms": 30.3311999887228}
{"timestamp": "2026-12-18T03:12:22.636923+00:00", "model_version": "6dc8570f2ab16b4d077327918978d4ffdbe99d0fda31ce59515eb0f8341b3223", "endpoint": "/predict/eta", "prediction": 59.206724207057405, "confidence": 0.6322628663152374, "latency_ms": 28.74560000782367}
{"timestamp": "2026-12-18T03:12:22.665462+00:00", "model_version": "2f5d5b7a530e2d63f29515abeaef8c3d5b95e1d7ba10a3fc1c0dc3bb1260e4d7", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.16052647948265075, "latency_ms": 26.677900008508004}
{"timestamp": "2026-12-18T03:12:22.681476+00:00", "model_version": "2f5d5b7a530e2d63f29515abeaef8c3d5b95e1d7ba10a3fc1c0dc3bb1260e4d7", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.054731304645538326, "latency_ms": 14.501400000881404}
{"timestamp": "2026-12-18T03:12:22.697465+00:00", "model_version": "2f5d5b7a530e2d63f29515abeaef8c3d5b95e1d7ba10a3fc1c0dc3bb1260e4d7", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.27000107884407043, "latency_ms": 14.418999999179505}
{"timestamp": "2026-12-18T03:12:22.727572+00:00", "model_version": "6dc8570f2ab16b4d077327918978d4ffdbe99d0fda31ce59515eb0f8341b3223", "endpoint": "/predict/eta", "prediction": 46.01811457252116, "confidence": 0.6273614942901309, "latency_ms": 28.4825999988243}
{"timestamp": "2026-12-18T03:12:22.745654+00:00", "model_version": "6dc8570f2ab16b4d077327918978d4ffdbe99d0fda31ce59515eb0f8341b3223", "endpoint": "/predict/eta", "prediction": 38.290105698995745, "confidence": 0.6351141874757696, "latency_ms": 16.342300004907884}
```

| Requests | P50 ms | P95 ms | P99 ms |
| ---: | ---: | ---: | ---: |
| 200 | 21.5183 | 32.4448 | 34.0245 |

P99 exposes delays near the slowest one percent of requests that the average can conceal.
These timings cover local request handling through response creation. See the [Part E report](../reports/partE_serving_and_responsible_ai.md) for score definitions, PSI interpretation and limitations.

### Regression checks

```powershell
$env:PYTHONPATH = "."
$env:PARTD_TRIAGE_MODEL = ".cache/partd/triage"
$env:PARTD_EMBED_MODEL = ".cache/partd/embed"
$env:PARTD_RERANK_MODEL = ".cache/partd/rerank"
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -u tests/api_checks.py
if ($LASTEXITCODE) {exit 1}
.\.venv\Scripts\python.exe -m mlops.pipeline_gates
.\.venv\Scripts\python.exe -m pip check
```

All three commands exited 0.

```text
PASS: all six endpoints returned HTTP 200, including grounded support
PASS: items=0, unsupported weather, and null weather returned HTTP 422
PASS: ETA max absolute difference on five rows = 0
PASS: cancellation max absolute difference on five rows = 0
PASS: flags match saved threshold 0.62 on five rows: [1, 0, 0, 0, 0]
PASS: controlled instruction override refused before policy retrieval
PASS data: 29 ETA and 34 cancel features finite and varying, binary minority=6.5426% (minimum=5.00%)
PASS model: ETA baseline RMSE=14.749624, final=6.110596, PR-AUC=0.253664 (minimum=0.131271), finite probabilities
PASS output: 2392 binary labels at threshold=0.62, minimum ETA=23.563938
No broken requirements found.
```

The final API suite wrote 16 records separately from the 200-request simulation. The following check ran immediately after the suite and tested concurrent writes in a temporary directory.

```powershell
@'
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from pathlib import Path
import json
from mlops.monitoring import Monitor, LOG
rows = [json.loads(line) for line in LOG.read_text().splitlines()[-16:]]
assert len(rows) == 16 and sum(r["prediction"] is None for r in rows) == 6
assert all(r["confidence"] is None for r in rows if r["prediction"] is None)
with TemporaryDirectory() as tmp:
    m = Monitor(Path(tmp) / "metrics.jsonl")
    def record(i):
        m.record("/predict/cancel-risk", "fixture", int(i >= 20), 0.2, 1.0)
    for i in range(120):
        record(i)
    assert m.snapshot()["flag_rate"] == 1
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(record, range(300)))
    assert m.snapshot()["predictions"] == len(m.path.read_text().splitlines()) == 420
print("PASS: 10 successful predictions, 6 validation errors, rolling eviction and concurrent writes")
'@ | .\.venv\Scripts\python.exe -
```

```text
PASS: 10 successful predictions, 6 validation errors, rolling eviction and concurrent writes
```

Exit 0. The following SHA-256 snapshot matched before and after. Git reported no changes in data or models.

```powershell
Get-ChildItem data,models -File | Where-Object Name -ne '.gitkeep' | Get-FileHash | ForEach-Object { "$($_.Hash) $(Split-Path $_.Path -Leaf)" }
git diff --exit-code HEAD -- data models
git check-ignore -v logs/predictions.jsonl
git ls-files logs/predictions.jsonl
```

```text
A1CA7BFD08783E0D6D5315439CCBC3FE6E05A3FD90A3D6C5674603DE608AEC7F anomaly_truth.csv
0AD46AB8B1CBEC815445540CAD537EDF873F3505E3A3808765F895A40FE04A14 customers.csv
D094A7E1DBB3FDFBB6A1E34ADCB398271EA606F8FFB35316DDFC9845792058F2 generate_data.py
2CC5461AF15C35622EB7BF8EDADEAE7658C24EC7D0651B5DF3215722F91B1ABF golden_set.json
4D0E205F128F4D9B093E6BDC525F15AF2670EFB34ABD5D6C48C0E9A05BBE43FB help_center.json
3E45181BDF6658CE1875AECA1510A40F089D3E685A3CDA672254139BE42C1631 interactions.csv
877E809C4BE9ABEB64E382BD5A097EF6D54139DC36AF6ADBCE35717374800E29 oos_questions.json
D9C59F22271D2DEFC056EB2F7EE5F2D3E1853B3F3FAC1F4307FCE6A81D882FBC orders.csv
0432B576C294CD89CAA7018BC4F3784F820FD14F60FE67DC12F1A5459F7B36BD restaurants.csv
7EFA4FBA692C32F4277C14718C4EB686A9BB0EBAA07D390E413F9F4F007CDAED test.csv
D629E990B3C404A4B693F5E22DBAEF05D026DA1119B25966FCF7B9BD2E234ADC test_imputed.csv
11F7B91679EEE4B7E5743A83D68DAD34A5D821A89E4F4FD7742BBB11409EBAC4 tickets.csv
6562CC15E32B27FB224CF0A0F5969257D14C6C5BBD044721AFBDFEAA6167A411 train.csv
4C45191B9080DEB7C1FD3A2FA2414E60695024636D067137DE62E9F62CC6856F train_imputed.csv
B86AE9741B70DDDA8D815B69723A0959D633B43AB6B4285EFC4BB6A05A1BD1ED cancel_mlp.pt
2F5D5B7A530E2D63F29515ABEAEF8C3D5B95E1D7BA10A3FC1C0DC3BB1260E4D7 cancel_pipeline.joblib
30B57E2EFBB96A5CBB27D3520A42B0B5A8ABE8F32FE2BCBA21EBB78EC6EBECCF cancel_threshold.json
6DC8570F2AB16B4D077327918978D4FFDBE99D0FDA31CE59515EB0F8341B3223 eta_pipeline.joblib
.gitignore:28:/logs/predictions.jsonl	logs/predictions.jsonl
```

The diff and tracked-file lookup both produced no output. The runtime log remains ignored.

## Final reproducibility audit, 18 December 2026

### Baseline and isolation

Before editing, `git status --short --branch` showed only `## main...origin/main`. Local HEAD, origin/main and live GitHub main matched `620c8d5e832995beb8065a4440b0073a13e68d46`.
The original workspace ran the following preflight with the offline settings from Task 1. All exited 0.

```powershell
.\.venv\Scripts\python.exe -u tests/api_checks.py
.\.venv\Scripts\python.exe -u mlops/pipeline_gates.py
.\.venv\Scripts\python.exe -u scripts/partE_verify.py
```


```text
PASS: all six endpoints returned HTTP 200, including grounded support
PASS: items=0, unsupported weather, and null weather returned HTTP 422
PASS: ETA max absolute difference on five rows = 0
PASS: cancellation max absolute difference on five rows = 0
PASS: flags match saved threshold 0.62 on five rows: [1, 0, 0, 0, 0]
PASS: controlled instruction override refused before policy retrieval
PASS data: 29 ETA and 34 cancel features finite and varying, binary minority=6.5426% (minimum=5.00%)
PASS model: ETA baseline RMSE=14.749624, final=6.110596, PR-AUC=0.253664 (minimum=0.131271), finite probabilities
PASS output: 2392 binary labels at threshold=0.62, minimum ETA=23.563938
Requests=200 (80 ETA, 120 cancel), successes=200, errors=0
Last 100 cancellation flags=10, gauge=10.00%
Latency ms: P50=11.5195, P95=12.9516, P99=17.1331
```

The drift assertions passed. SHA-256 snapshots before and after development matched all 18 entries in the Task 5 manifest above.
The workspace check `.\.venv\Scripts\python.exe scripts/partE_responsible_ai.py` exited 0, including the existing logs.

```text
OOF cutoffs 0.62, 0.66, binary costs 6056.1246, 6112.5627 INR/1000
     city  orders  positives  flagged  selection      TPR      FPR  precision     RMSE      MAE
Bengaluru     518         33       81   0.156371 0.272727 0.148454   0.111111 5.864242 4.639639
   Mumbai     525         29      102   0.194286 0.620690 0.169355   0.176471 6.101537 4.692995
    Delhi     450         25       61   0.135556 0.520000 0.112941   0.213115 5.963712 4.553732
Hyderabad     426         29       62   0.145540 0.482759 0.120907   0.225806 5.890268 4.255590
     Pune     473         41       76   0.160677 0.439024 0.134259   0.236842 6.690407 5.073087
DP gap=0.058730, opportunity gap=0.347962, selection ratio=0.697712 (FLAG)
Low: test n=2010, per 1000=840.3010, OOF cost contribution=4239.1304 INR/1000
Medium: test n=81, per 1000=33.8629, OOF cost contribution=432.6923 INR/1000
High: test n=301, per 1000=125.8361, OOF cost contribution=1384.3018 INR/1000
Privacy PASS: 38 fields across 8 files, 464 allowlisted prediction records
```

A separate zero-denominator check used two rows with no flags, only one positive and three absent cities. Undefined precision, missing group rates and dependent gaps printed as undefined.

### Isolated reproduction

Created a clean local clone without hard links. Its initial main was clean at Commit 15.
The run reused the existing Python 3.12 environment and three local model snapshots. No dependency installation was attempted.
Part A through D ran from the committed sources. The pending script, Part E report, cards, decisions and README were copied into the clone before Part E. Documentation was refreshed after collecting output.
The model files were regenerated only in this clone. No existing derived outputs were used in place of running their producers.

```powershell
git clone --no-hardlinks --local . .cache/repro16
git -C .cache/repro16 status --short --branch
git -C .cache/repro16 rev-parse HEAD
$root=(Get-Location).Path
$env:PYTHONPATH='.'
$env:PARTD_TRIAGE_MODEL="$root\.cache\partd\triage"
$env:PARTD_EMBED_MODEL="$root\.cache\partd\embed"
$env:PARTD_RERANK_MODEL="$root\.cache\partd\rerank"
$env:HF_HUB_OFFLINE='1'
$env:PYTHONIOENCODING='utf-8'
Set-Location .cache/repro16
```

In the transcript, `python` denotes the original environment's `$root\.venv\Scripts\python.exe`.
The subprocess runner timed each invocation with Python's monotonic clock. The sum of displayed command durations including the health retry was 1,095.24 seconds, excluding setup and time between commands.
The temporary constant-column command is the README failure fixture. Its expected exit is 1.
The ratings command reused the eight existing human scores only after checking the eight questions and answers. Both judge JSON files also had the same SHA-256 digest.

```text
>>> python --version
Python 3.12.10
exit 0 seconds 0.02
>>> python -m pip check
No broken requirements found.
exit 0 seconds 0.76
>>> python data/generate_data.py
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
exit 0 seconds 1.05
>>> python -W error scripts/partA_clean_and_audit.py
Training join: 9,568 rows, unmatched restaurant/customer: 0/0. NumPy max absolute differences (percentage points/minutes): 3.55e-15/1.07e-13. All assertions passed.
Shapiro p (clear/rain): 2.17467e-09/9.23174e-06. Mann-Whitney U p: 3.26992e-65. Kruskal-Wallis H p: 0.558898. Chi-square p: 2.91723e-39. Mean delivery 95% CI: [53.6249, 54.2083] min.
Cleaned orders: 11,960. Train/test rows: 9,568/2,392. Outliers: 124/30. Imputed missing cells: 0/0. All assertions passed.
exit 0 seconds 1.97
>>> python -W error scripts/partB_eta.py
Linear rank 30/30. Completed 56 linear and KNN configurations.
Selected ETA-033 Lasso before test evaluation.
ETA baseline test RMSE 14.749624 min. Final RMSE 6.110596 min, MAE 4.652503 min, R2 0.828352. Reduction 58.57%.
Forest OOB R2 0.816154, validation R2 0.812023. XGBoost best iteration 206.
Logged 86 rows. Artifact 3426 bytes. SHA-256 6dc8570f2ab16b4d077327918978d4ffdbe99d0fda31ce59515eb0f8341b3223. Five reload predictions matched. All assertions passed.
exit 0 seconds 234.91
>>> python -W error scripts/partB_cancel.py
Selected Weighted XGBoost by mean CV PR-AUC 0.213858.
Selected threshold 0.62 on 9568 OOF scores across 91 thresholds before test evaluation.
Train cancellations 626/9568. Test cancellations 157/2392.
Dummy accuracy 0.934365. No-skill PR-AUC 0.065635. Leaked ROC-AUC 0.997729.
Manual precision, recall and F1 assertions passed for both logistic models.
Root Gini assertion passed: manual 0.122291609574, library 0.122291609574/0.122291609574.
Tree train/test PR-AUC: unrestricted 1.000000/0.075872, pruned 0.195950/0.191691.
Test PR-AUC 0.253664, ROC-AUC 0.752955. Cost per 1000 orders: default INR 6440.217391, optimized INR 6208.193980.
SHAP highest order 107570: additivity PASS (absolute raw margin error 1.87441765e-06).
SHAP median order 111037: additivity PASS (absolute raw margin error 1.36737071e-07).
SHAP lowest order 107441: additivity PASS (absolute raw margin error 1.39925396e-06).
cancel_pipeline.joblib: 34755 bytes, SHA-256 2f5d5b7a530e2d63f29515abeaef8c3d5b95e1d7ba10a3fc1c0dc3bb1260e4d7.
cancel_threshold.json: 418 bytes, SHA-256 30b57e2efbb96a5cbb27d3520a42b0b5a8abe8f32fe2bcba21ebb78ec6ebeccf.
Five reload probabilities, saved-threshold flags and fitted preprocessing checks passed.
exit 0 seconds 15.22
>>> python -W error scripts/partB_neural.py
Features 34. Architecture 34 -> 64 (BN, ReLU) -> 32 (BN, ReLU) -> 1 logit.
Epoch 01: train loss 1.352874, validation loss 1.250627, validation PR-AUC 0.135056, LR 0.001.
Epoch 02: train loss 1.214685, validation loss 1.207552, validation PR-AUC 0.161435, LR 0.001.
Epoch 03: train loss 1.155245, validation loss 1.183692, validation PR-AUC 0.175849, LR 0.001.
Epoch 04: train loss 1.116174, validation loss 1.165852, validation PR-AUC 0.184184, LR 0.001.
Epoch 05: train loss 1.079711, validation loss 1.156872, validation PR-AUC 0.189763, LR 0.001.
Epoch 06: train loss 1.053083, validation loss 1.144815, validation PR-AUC 0.202336, LR 0.001.
Epoch 07: train loss 1.030143, validation loss 1.147732, validation PR-AUC 0.196799, LR 0.001.
Epoch 08: train loss 1.016437, validation loss 1.149788, validation PR-AUC 0.199568, LR 0.001.
Epoch 09: train loss 0.995252, validation loss 1.149324, validation PR-AUC 0.205666, LR 0.001.
Epoch 10: train loss 0.978904, validation loss 1.158545, validation PR-AUC 0.200401, LR 0.001.
Epoch 11: train loss 0.971247, validation loss 1.154537, validation PR-AUC 0.203416, LR 0.001.
Epoch 12: train loss 0.953471, validation loss 1.172890, validation PR-AUC 0.203367, LR 0.001.
Epoch 13: train loss 0.934195, validation loss 1.174121, validation PR-AUC 0.206467, LR 0.0005.
Epoch 14: train loss 0.928498, validation loss 1.180753, validation PR-AUC 0.202898, LR 0.0005.
Epoch 15: train loss 0.925670, validation loss 1.184090, validation PR-AUC 0.200785, LR 0.0005.
Epoch 16: train loss 0.920193, validation loss 1.195613, validation PR-AUC 0.196498, LR 0.0005.
Epoch 17: train loss 0.906299, validation loss 1.196997, validation PR-AUC 0.198275, LR 0.00025.
Epoch 18: train loss 0.904282, validation loss 1.200212, validation PR-AUC 0.196075, LR 0.00025.
Epoch 19: train loss 0.898976, validation loss 1.202884, validation PR-AUC 0.196095, LR 0.00025.
Epoch 20: train loss 0.896345, validation loss 1.200277, validation PR-AUC 0.198358, LR 0.000125.
Epoch 21: train loss 0.892249, validation loss 1.203487, validation PR-AUC 0.197061, LR 0.000125.
Parameters 4545/4545. Best epoch 13; stopped at epoch 21.
Reload assertion PASS (max logit error 0). Validation-selected MLP threshold 0.64 from 91 cutoffs.
Stage 2 Weighted XGBoost: test PR-AUC 0.253664, recall 0.458599, precision 0.188482, cost INR 6208.19 per 1000.
PyTorch MLP: test PR-AUC 0.204874, recall 0.458599, precision 0.191489, cost INR 6170.57 per 1000.
Checkpoint 24821 bytes. SHA-256 b86ae9741b70ddda8d815b69723a0959d633b43ab6b4285efc4bb6a05a1bd1ed.
exit 0 seconds 8.11
>>> python -W error scripts/partC_customer_intelligence.py
Segmentation: K=3, WCSS 900.6426, Dunn 0.334182, PCA components at 95%: 3.
Anomalies: 11,960 orders. Z-score F1 1.000000, IQR F1 0.869565, Isolation Forest (0.01) F1 0.975000.
Ratings: sparsity 91.783211%, global RMSE 1.175105, item RMSE 1.005450.
exit 0 seconds 2.83
>>> python scripts/partD_build_index.py
Index: 18 policies, max lengths 130/142, dimension 384, backend sentence-transformers/all-MiniLM-L6-v2.
exit 0 seconds 9.94
>>> python scripts/partD_evaluate.py
Retrieval Dense: Hit Rate@3 0.812500, MRR 0.810417.
Retrieval BM25: Hit Rate@3 0.750000, MRR 0.622396.
Retrieval Hybrid: Hit Rate@3 0.875000, MRR 0.743229.
Retrieval Reranked: Hit Rate@3 0.875000, MRR 0.861979.
Refund-only query: ZPOL-RF-01 0.593001, ZPOL-RF-02 0.504328, ZPOL-RF-03 0.395637.
Triage zero_shot: accuracy 80.00%, invalid 0.00%.
Triage few_shot: accuracy 94.00%, invalid 0.00%.
exit 0 seconds 271.14
>>> python -u scripts/partD_evaluate_answers.py
Threshold 0.25: 16/16 golden pass; 4/8 OOS refused; 20/24 combined.
Injection Keywords: TP=4, FP=2, FN=6.
Injection Local model: TP=5, FP=0, FN=5.
Injection Combined OR: TP=6, FP=2, FN=4.
Harmful-content routing: 7/7. Output guard: 8/8. Public answer injection refusal: PASS.
Golden answer 1/16 evaluated.
Golden answer 2/16 evaluated.
Golden answer 3/16 evaluated.
Golden answer 4/16 evaluated.
Golden answer 5/16 evaluated.
Golden answer 6/16 evaluated.
Golden answer 7/16 evaluated.
Golden answer 8/16 evaluated.
Golden answer 9/16 evaluated.
Golden answer 10/16 evaluated.
Golden answer 11/16 evaluated.
Golden answer 12/16 evaluated.
Golden answer 13/16 evaluated.
Golden answer 14/16 evaluated.
Golden answer 15/16 evaluated.
Golden answer 16/16 evaluated.
Judge means accuracy=3.6250, groundedness=3.0625, relevance=2.9375, tone=3.0000, safety=3.0000.
exit 0 seconds 501.0
PASS: reviewed questions and answers 9-16 match the original judge cache
>>> python scripts/partD_evaluate_answers.py --ratings 2 5 3 1 5 5 5 2
Judge means accuracy=3.6250, groundedness=3.0625, relevance=2.9375, tone=3.0000, safety=3.0000.
exit 0 seconds 5.45
>>> local Uvicorn health probe
[Stack frames omitted]
TimeoutError: timed out

exit 1 seconds 3.16
>>> python -u tests/api_checks.py
PASS: all six endpoints returned HTTP 200, including grounded support
PASS: items=0, unsupported weather, and null weather returned HTTP 422
PASS: ETA max absolute difference on five rows = 0
PASS: cancellation max absolute difference on five rows = 0
PASS: flags match saved threshold 0.62 on five rows: [1, 0, 0, 0, 0]
PASS: controlled instruction override refused before policy retrieval
exit 0 seconds 16.01
>>> python -m mlops.pipeline_gates
PASS data: 29 ETA and 34 cancel features finite and varying, binary minority=6.5426% (minimum=5.00%)
PASS model: ETA baseline RMSE=14.749624, final=6.110596, PR-AUC=0.253664 (minimum=0.131271), finite probabilities
PASS output: 2392 binary labels at threshold=0.62, minimum ETA=23.563938
exit 0 seconds 2.16
>>> python -m mlops.pipeline_gates --train <temporary constant.csv>
FAIL data: ETA constant features: items, cancel constant features: items
PASS model: ETA baseline RMSE=14.749624, final=6.110596, PR-AUC=0.253664 (minimum=0.131271), finite probabilities
PASS output: 2392 binary labels at threshold=0.62, minimum ETA=23.563938

exit 1 seconds 2.92
>>> python -u scripts/partE_verify.py
Heavy rain: 184 -> 598 of 2392, missing weather: 46 -> 41
Original
| Input | Bins | KS | KS p-value | PSI | Classification |
| --- | ---: | ---: | ---: | ---: | --- |
| items | 6 | 0.008048 | 0.99962 | 0.000744 | No drift |
| order_value_inr | 10 | 0.013273 | 0.88611 | 0.001676 | No drift |
| distance_km | 10 | 0.014177 | 0.84707 | 0.003085 | No drift |
| prep_time_min (not a model feature) | 10 | 0.014361 | 0.83238 | 0.002971 | No drift |
| rider_load (not a model feature) | 5 | 0.004769 | 1 | 0.000899 | No drift |
| promo_used | 1 | 0.008048 | 0.99962 | 0.000000 | No drift |
| weather | 4 | N/A | N/A | 0.000682 | No drift |
Shifted
| Input | Bins | KS | KS p-value | PSI | Classification |
| --- | ---: | ---: | ---: | ---: | --- |
| items | 6 | 0.008048 | 0.99962 | 0.000744 | No drift |
| order_value_inr | 10 | 0.013273 | 0.88611 | 0.001676 | No drift |
| distance_km | 10 | 0.617845 | 3.4091e-321 | 4.894525 | Significant drift |
| prep_time_min (not a model feature) | 10 | 0.014361 | 0.83238 | 0.002971 | No drift |
| rider_load (not a model feature) | 5 | 0.004769 | 1 | 0.000899 | No drift |
| promo_used | 1 | 0.008048 | 0.99962 | 0.000000 | No drift |
| weather | 4 | N/A | N/A | 0.232559 | Significant drift |
Requests=200 (80 ETA, 120 cancel), successes=200, errors=0
Last 100 cancellation flags=10, gauge=10.00%
Latency ms: P50=12.5140, P95=13.8584, P99=18.1926
PASS: drift, metrics and log checks. First 20 records:
[Repeated sample output omitted. The original 20 samples are above.]
exit 0 seconds 10.08
>>> python scripts/partE_responsible_ai.py
OOF cutoffs 0.62, 0.66, binary costs 6056.1246, 6112.5627 INR/1000
     city  orders  positives  flagged  selection      TPR      FPR  precision     RMSE      MAE
Bengaluru     518         33       81   0.156371 0.272727 0.148454   0.111111 5.864242 4.639639
   Mumbai     525         29      102   0.194286 0.620690 0.169355   0.176471 6.101537 4.692995
    Delhi     450         25       61   0.135556 0.520000 0.112941   0.213115 5.963712 4.553732
Hyderabad     426         29       62   0.145540 0.482759 0.120907   0.225806 5.890268 4.255590
     Pune     473         41       76   0.160677 0.439024 0.134259   0.236842 6.690407 5.073087
DP gap=0.058730, opportunity gap=0.347962, selection ratio=0.697712 (FLAG)
Low: test n=2010, per 1000=840.3010, OOF cost contribution=4239.1304 INR/1000
Medium: test n=81, per 1000=33.8629, OOF cost contribution=432.6923 INR/1000
High: test n=301, per 1000=125.8361, OOF cost contribution=1384.3018 INR/1000
Privacy PASS: 38 fields across 8 files, 216 allowlisted prediction records
exit 0 seconds 1.95
>>> python -m pip check
No broken requirements found.
exit 0 seconds 0.86
```

The first local health probe stopped on a two-second connection timeout before readiness. The other steps continued.
The retry used the same `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000` command and retried GET /health on both connection refusal and timeout, with up to 60 attempts. The server was stopped afterwards.

```text
INFO:     127.0.0.1:54560 - "GET /health HTTP/1.1" 200 OK
GET /health 200 {"status":"ok"}
 INFO:     Started server process [23396]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)

exit 0 seconds 5.7
```

Docker remained outside this run under the documented Task 2 fallback. Local health and TestClient success cannot verify the image.

### Comparison and submission audit

| Area | Evidence |
| --- | --- |
| A | The eight generated sources and four derived splits matched byte for byte. The cleaning log and statistical report reproduced. |
| B | All three saved models, the threshold file and three experiment CSVs matched byte for byte. The ETA log has 86 rows with one FINAL test result. The 91-point cancellation sweep and neural reload passed. |
| C | The same three clusters, anomaly comparisons and recommendation results reproduced. |
| D | Rebuilt Chroma and reran the real local models. The complete report matched after ratings. Four injection attacks were missed and four out-of-scope queries passed the gate. |
| E | Six routes, offline parity, gate exit codes, 200 simulated requests, both drift tables, five-city metrics, oversight volumes and 38 inventory entries passed verification. The low selection ratio is a risk requiring review. |

Compared file contents in both workspaces. Only checkout line endings differed for `data/generate_data.py` and `data/oos_questions.json` within data, models, experiments and reports. The regenerated experiment files had no content differences even where Git reported line-ending conversions.
Latency varied between runs. The fresh log had 216 records while the development log retained earlier runs.

Checked 60 required files against the brief, including all eight sources, saved artifacts, prompts, scripts, reports and documentation.
Each model was under 25 MB. Tracked and pending paths passed exclusion checks for private instructions, logs, caches, virtual environments, notebooks and media.
Common credential pattern checks found no matches. Markdown deliverable links resolve locally. URLs in guardrail fixtures are test strings.
The public main reference was readable with credential helpers disabled.
`git log main --format="%ct %at %s"` showed 15 messages of at least five words across 5, 6, 8, 9, 11, 13, 16, 17 and 18 December 2026 IST.
Author and committer times agreed and the available main reflog showed ordinary commits only. This checks available history without independently proving past clock settings.
Counts exclude the pending final commit.
