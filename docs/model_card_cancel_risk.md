# Cancellation risk model card

**Weighted XGBoost** · XGBoost 3.0.5 · `models/cancel_pipeline.joblib`

Version (SHA-256) `2f5d5b7a530e2d63f29515abeaef8c3d5b95e1d7ba10a3fc1c0dc3bb1260e4d7`

## Scope and training

Prioritise voluntary support for synthetic checkout orders. Never cancel automatically, restrict access, alter prices or penalise customers or staff.
The target is cancelled. The 9,568 training orders include 626 positives. The 2,392 test orders include 157 positives.
The seed-2026 generator simulates five cities. Geographic differences may reflect generator assumptions.

The saved feature builder joins restaurant metadata and training-only frequency counts to checkout time, city, items, value, distance, weather, payment and promotion.
Customer and order identifiers, realised preparation time, rider assignment load, delivery duration and refunds are excluded.
Preprocessing is fitted within training folds. Stratified five-fold training CV ranked candidates by average precision.
Weighted XGBoost led a close comparison with weighted random forest. Training out-of-fold scores determined the operating point before final test reporting.

## Operating point and results

Flag scores at or above 0.62 from `models/cancel_threshold.json`. A missed cancellation costs INR 120 and a false flag INR 15 under the exercise assumptions.
The minimum training out-of-fold cost was INR 6,056.12 per 1,000. The test cost was INR 6,208.19 per 1,000 (310 false positives and 85 false negatives).
Test average precision was 0.253664 against prevalence 0.065635, ROC-AUC 0.752955, precision 0.188482, recall 0.458599 and F1 0.267161.
The MLP matched recall and cost INR 6,170.57 per 1,000 at its own validation cutoff.
The incumbent retains the stronger ranking result (MLP average precision 0.204874) and verified individual SHAP explanations.
One synthetic split gives limited evidence that the challenger's small cost advantage will persist.

| City | Orders | Actual positives | Flags | Selection | TPR | FPR | Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bengaluru | 518 | 33 | 81 | 15.64% | 27.27% | 14.85% | 11.11% |
| Mumbai | 525 | 29 | 102 | 19.43% | 62.07% | 16.94% | 17.65% |
| Delhi | 450 | 25 | 61 | 13.56% | 52.00% | 11.29% | 21.31% |
| Hyderabad | 426 | 29 | 62 | 14.55% | 48.28% | 12.09% | 22.58% |
| Pune | 473 | 41 | 76 | 16.07% | 43.90% | 13.43% | 23.68% |

## Limitations, ethics and monitoring

Selection disparity is 0.058730, opportunity disparity 0.347962 and selection ratio 0.697712, triggering review below 0.80.
Only 25–41 cancellations per city make recall estimates unstable. Unnecessary calls can disproportionately burden customers.
Review contact preferences and local error rates before deployment. Weighted scores and margins are uncalibrated.
Monitor the last 100 flags, error counts, P99 and input PSI. Review precision, recall, group gaps and cost when labels mature.
Require validation of any mitigation before changing thresholds. See the [oversight proposal](../reports/partE_serving_and_responsible_ai.md) and [challenger comparison](../reports/partB_neural_challenger.md).
