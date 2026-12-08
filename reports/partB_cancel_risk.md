# Part B Stage 2 cancellation risk

## 9. Problem and imbalance

Predict cancellation risk at order placement so operations can identify orders that may need confirmation. The target is `cancelled` and the positive class is `1`.

| Split | Class | Orders | Share |
| --- | --- | --- | --- |
| Train | 0 | 8,942 | 93.46% |
| Train | 1 | 626 | 6.54% |
| Test | 0 | 2,235 | 93.44% |
| Test | 1 | 157 | 6.56% |

| Test baseline | Value |
| --- | --- |
| Never-cancelled accuracy | 0.934365 (93.44%) |
| No-skill PR-AUC | 0.065635, the test positive rate |
| Metric convention | PR-AUC is average precision from sklearn.metrics.average_precision_score. In CV, use the equivalent average_precision scorer on positive-class probabilities. |

Accuracy can look high when a classifier misses every cancellation, and ROC-AUC can look favourable because a small false-positive rate can still flag many completed orders. Average precision focuses on how well the classifier retrieves cancellations while keeping false alarms in check.

## 10. Leakage audit

| Reporting-only demonstration | Test ROC-AUC |
| --- | --- |
| Invalid logistic model with refund_issued and delivery_time_min | 0.997729 |

The invalid model sees information recorded after checkout. Its score was excluded from model selection.

| Field | Order-time decision |
| --- | --- |
| order_id | Exclude the row identifier. |
| customer_id | Exclude the raw customer identifier to limit memorization. |
| restaurant_id | Exclude the raw identifier after the catalogue join and frequency lookup. |
| order_ts | Exclude the raw timestamp after deriving hour, peak hour, sine and cosine. |
| cancelled | Target only. The outcome is unknown at placement. |
| refund_issued | Exclude. Refunds are determined after the outcome. |
| delivery_time_min | Exclude. Realized delivery time is measured after placement. |
| prep_time_min | Exclude actual preparation time. The catalogue average is available at placement. |
| rider_load | Exclude. The assigned rider and their load are unavailable before assignment. |
| is_value_outlier | Exclude the derived flag. Order value is already available directly. |

The legitimate classifiers read the original Part A splits. `build_features` joins restaurant metadata and applies a target-free frequency lookup fitted once on all Part A training orders. Each fit learns median and mode imputation, numeric scaling and one-hot categories from its fitting rows. Logistic Regression drops a reference category per field. Trees use full one-hot encoding.

## 11. Logistic Regression on the test set at 0.5

| Model | TN | FP | FN | TP | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Default | 2232 | 3 | 150 | 7 | 0.700000 | 0.044586 | 0.083832 |
| Balanced | 1596 | 639 | 48 | 109 | 0.145722 | 0.694268 | 0.240884 |

The confusion matrix counts compare actual rows 0 and 1 against predicted columns 0 and 1. The manual precision, recall and F1 assertions passed for both models.

| Test order | Actual | Default probability | Default label | Balanced probability | Balanced label |
| --- | --- | --- | --- | --- | --- |
| 100376 | 0 | 0.034489 | 0 | 0.299263 | 0 |
| 105045 | 0 | 0.037254 | 0 | 0.355413 | 0 |
| 105272 | 0 | 0.020867 | 0 | 0.204567 | 0 |
| 104708 | 0 | 0.020562 | 0 | 0.229906 | 0 |
| 101619 | 1 | 0.141448 | 0 | 0.692728 | 1 |

Class weighting changed recall by +64.97 percentage points and changed the false-positive count by +636. A probability is the model's score for cancellation. The label applies the 0.5 cutoff. These test results are reporting figures.

## 12. Five-approach training cross-validation

All candidates use the same five folds from StratifiedKFold with shuffle enabled and seed 42. Precision, recall and F1 use the default class decision. Average precision and ROC-AUC use probabilities. XGBoost's positive weight is the full training negative-to-positive ratio specified by the brief.

| Approach | Precision | Recall | F1 | PR-AUC | PR-AUC SD | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.326667 | 0.014375 | 0.027417 | 0.205507 | 0.020197 | 0.741208 |
| Weighted Logistic Regression | 0.136376 | 0.648559 | 0.225280 | 0.198225 | 0.018781 | 0.738375 |
| SMOTE Logistic Regression | 0.134639 | 0.637397 | 0.222266 | 0.199609 | 0.016508 | 0.736756 |
| Weighted Random Forest | 0.271969 | 0.265257 | 0.267491 | 0.206583 | 0.024628 | 0.739503 |
| Weighted XGBoost | 0.145419 | 0.614959 | 0.235158 | 0.213858 | 0.028875 | 0.747422 |

Selected **Weighted XGBoost** (`weighted_xgb`) by the highest mean training CV PR-AUC. The gap to Weighted Random Forest was 0.007275, a near-tie under the one-fold-SD rule. The leaders' fold SDs were 0.028875 and 0.024628, respectively.

SMOTE is applied after preprocessing, during each fit inside the imbalanced-learn pipeline. Its synthetic examples can contain fractional one-hot features. Weighted and oversampled scores may need a different cutoff for operational use. The selected configuration is recorded in the experiment CSV. `cancel_folds` in `src/cancel.py` recreates the folds from the same ordered training file.

## 13. Gini decision trees and pruning

| Depth limit | Minimum leaf | Mean CV PR-AUC | Fold SD |
| --- | --- | --- | --- |
| 2 | 25 | 0.117044 | 0.013407 |
| 2 | 75 | 0.118043 | 0.012775 |
| 2 | 150 | 0.118043 | 0.012775 |
| 3 | 25 | 0.142509 | 0.017430 |
| 3 | 75 | 0.142810 | 0.016994 |
| 3 | 150 | 0.136766 | 0.011452 |
| 4 | 25 | 0.151412 | 0.016465 |
| 4 | 75 | 0.146093 | 0.016721 |
| 4 | 150 | 0.145101 | 0.014213 |

The selected pruning run was `tree_d4_leaf25` based on training CV average precision.

| Tree | Train PR-AUC | Test PR-AUC | Train minus test gap |
| --- | --- | --- | --- |
| Unrestricted | 1.000000 | 0.075872 | 0.924128 |
| Pruned | 0.195950 | 0.191691 | 0.004259 |

Pruning changed the gap by -0.919868. The smaller tree limits how closely its rules can fit individual training orders.

| Root Gini check | Value |
| --- | --- |
| Manual 1 − sum of squared class shares | 0.122291609574 |
| Unrestricted library root | 0.122291609574 |
| Pruned library root | 0.122291609574 |
| Assertion | PASS within 1e-9 |

Rules below use transformed features. Numeric cutoffs are in scaled units and a one-hot cutoff of 0.5 splits orders by whether that category is present. A leaf's class is its majority label. Tree PR-AUC uses the leaf probabilities.

```text
|--- distance_km <= 1.517
|   |--- payment_mode_cod <= 0.500
|   |   |--- order_value_inr <= 0.021
|   |   |   |--- distance_km <= 0.267
|   |   |   |   |--- class: 0
|   |   |   |--- distance_km >  0.267
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.021
|   |   |   |--- weather_heavy_rain <= 0.500
|   |   |   |   |--- class: 0
|   |   |   |--- weather_heavy_rain >  0.500
|   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.500
|   |   |--- order_value_inr <= 0.049
|   |   |   |--- order_value_inr <= -0.097
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.097
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.049
|   |   |   |--- distance_km <= 0.719
|   |   |   |   |--- class: 0
|   |   |   |--- distance_km >  0.719
|   |   |   |   |--- class: 0
|--- distance_km >  1.517
|   |--- weather_heavy_rain <= 0.500
|   |   |--- order_value_inr <= -0.149
|   |   |   |--- hour_cos <= -1.367
|   |   |   |   |--- class: 0
|   |   |   |--- hour_cos >  -1.367
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  -0.149
|   |   |   |--- payment_mode_cod <= 0.500
|   |   |   |   |--- class: 0
|   |   |   |--- payment_mode_cod >  0.500
|   |   |   |   |--- class: 0
|   |--- weather_heavy_rain >  0.500
|   |   |--- hour_sin <= -0.472
|   |   |   |--- class: 1
|   |   |--- hour_sin >  -0.472
|   |   |   |--- class: 0
```
