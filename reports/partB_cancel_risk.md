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

## 14. Business-cost threshold

The selected candidate generated one out-of-fold probability per training order (9,568 orders) using the same five stratified folds as the comparison. A probability at or above the threshold triggers a flag. Cost per 1,000 orders is `((120 × FN + 15 × FP) / number of orders) × 1,000` in INR. Ties choose the lowest threshold.

The selected threshold was **0.62** with an out-of-fold cost of **INR 6,056.12 per 1,000**. The full sweep is also available in `experiments/cancel_cost_sweep.csv`.

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | INR per 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.05 | 33 | 8909 | 0 | 626 | 0.065653 | 1.000000 | 0.123216 | 13966.868729 |
| 0.06 | 54 | 8888 | 1 | 625 | 0.065700 | 0.998403 | 0.123286 | 13946.488294 |
| 0.07 | 105 | 8837 | 1 | 625 | 0.066054 | 0.998403 | 0.123910 | 13866.534281 |
| 0.08 | 165 | 8777 | 3 | 623 | 0.066277 | 0.995208 | 0.124277 | 13797.554348 |
| 0.09 | 254 | 8688 | 3 | 623 | 0.066910 | 0.995208 | 0.125390 | 13658.026756 |
| 0.10 | 334 | 8608 | 5 | 621 | 0.067288 | 0.992013 | 0.126027 | 13557.692308 |
| 0.11 | 447 | 8495 | 7 | 619 | 0.067917 | 0.988818 | 0.127105 | 13405.622910 |
| 0.12 | 564 | 8378 | 7 | 619 | 0.068801 | 0.988818 | 0.128650 | 13222.198997 |
| 0.13 | 703 | 8239 | 9 | 617 | 0.069670 | 0.985623 | 0.130141 | 13029.368729 |
| 0.14 | 840 | 8102 | 13 | 613 | 0.070338 | 0.979233 | 0.131249 | 12864.757525 |
| 0.15 | 1011 | 7931 | 17 | 609 | 0.071311 | 0.972843 | 0.132882 | 12646.843645 |
| 0.16 | 1180 | 7762 | 18 | 608 | 0.072640 | 0.971246 | 0.135171 | 12394.439799 |
| 0.17 | 1346 | 7596 | 23 | 603 | 0.073546 | 0.963259 | 0.136657 | 12196.906355 |
| 0.18 | 1556 | 7386 | 27 | 599 | 0.075016 | 0.956869 | 0.139124 | 11917.851171 |
| 0.19 | 1749 | 7193 | 37 | 589 | 0.075687 | 0.940895 | 0.140105 | 11740.698161 |
| 0.20 | 1958 | 6984 | 40 | 586 | 0.077411 | 0.936102 | 0.142997 | 11450.668896 |
| 0.21 | 2176 | 6766 | 45 | 581 | 0.079080 | 0.928115 | 0.145742 | 11171.613712 |
| 0.22 | 2408 | 6534 | 47 | 579 | 0.081400 | 0.924920 | 0.149632 | 10832.984950 |
| 0.23 | 2651 | 6291 | 53 | 573 | 0.083479 | 0.915335 | 0.153004 | 10527.278428 |
| 0.24 | 2872 | 6070 | 57 | 569 | 0.085706 | 0.908946 | 0.156641 | 10230.978261 |
| 0.25 | 3139 | 5803 | 69 | 557 | 0.087579 | 0.889776 | 0.159462 | 9962.897157 |
| 0.26 | 3370 | 5572 | 78 | 548 | 0.089542 | 0.875399 | 0.162467 | 9713.628763 |
| 0.27 | 3603 | 5339 | 79 | 547 | 0.092932 | 0.873802 | 0.167998 | 9360.890468 |
| 0.28 | 3822 | 5120 | 84 | 542 | 0.095726 | 0.865815 | 0.172392 | 9080.267559 |
| 0.29 | 3997 | 4945 | 89 | 537 | 0.097957 | 0.857827 | 0.175835 | 8868.624582 |
| 0.30 | 4182 | 4760 | 96 | 530 | 0.100189 | 0.846645 | 0.179175 | 8666.387960 |
| 0.31 | 4352 | 4590 | 100 | 526 | 0.102815 | 0.840256 | 0.183211 | 8450.041806 |
| 0.32 | 4495 | 4447 | 103 | 523 | 0.105231 | 0.835463 | 0.186919 | 8263.482441 |
| 0.33 | 4640 | 4302 | 111 | 515 | 0.106913 | 0.822684 | 0.189234 | 8136.496656 |
| 0.34 | 4770 | 4172 | 115 | 511 | 0.109118 | 0.816294 | 0.192503 | 7982.859532 |
| 0.35 | 4893 | 4049 | 118 | 508 | 0.111477 | 0.811502 | 0.196025 | 7827.654682 |
| 0.36 | 5033 | 3909 | 126 | 500 | 0.113404 | 0.798722 | 0.198610 | 7708.507525 |
| 0.37 | 5147 | 3795 | 138 | 488 | 0.113939 | 0.779553 | 0.198818 | 7680.288462 |
| 0.38 | 5251 | 3691 | 145 | 481 | 0.115292 | 0.768371 | 0.200500 | 7605.037625 |
| 0.39 | 5347 | 3595 | 154 | 472 | 0.116056 | 0.753994 | 0.201151 | 7567.412207 |
| 0.40 | 5464 | 3478 | 161 | 465 | 0.117931 | 0.742812 | 0.203546 | 7471.780936 |
| 0.41 | 5589 | 3353 | 165 | 461 | 0.120870 | 0.736422 | 0.207658 | 7325.982441 |
| 0.42 | 5707 | 3235 | 172 | 454 | 0.123069 | 0.725240 | 0.210429 | 7228.783445 |
| 0.43 | 5838 | 3104 | 178 | 448 | 0.126126 | 0.715655 | 0.214457 | 7098.662207 |
| 0.44 | 5970 | 2972 | 191 | 435 | 0.127678 | 0.694888 | 0.215720 | 7054.765886 |
| 0.45 | 6082 | 2860 | 199 | 427 | 0.129906 | 0.682109 | 0.218247 | 6979.515050 |
| 0.46 | 6200 | 2742 | 212 | 414 | 0.131179 | 0.661342 | 0.218932 | 6957.566890 |
| 0.47 | 6335 | 2607 | 220 | 406 | 0.134749 | 0.648562 | 0.223138 | 6846.258361 |
| 0.48 | 6453 | 2489 | 221 | 405 | 0.139945 | 0.646965 | 0.230114 | 6673.808528 |
| 0.49 | 6561 | 2381 | 233 | 393 | 0.141673 | 0.627796 | 0.231176 | 6654.995819 |
| 0.50 | 6679 | 2263 | 241 | 385 | 0.145393 | 0.615016 | 0.235186 | 6570.338629 |
| 0.51 | 6762 | 2180 | 250 | 376 | 0.147105 | 0.600639 | 0.236329 | 6553.093645 |
| 0.52 | 6860 | 2082 | 258 | 368 | 0.150204 | 0.587859 | 0.239272 | 6499.790970 |
| 0.53 | 6967 | 1975 | 265 | 361 | 0.154538 | 0.576677 | 0.243754 | 6419.836957 |
| 0.54 | 7074 | 1868 | 275 | 351 | 0.158179 | 0.560703 | 0.246749 | 6377.508361 |
| 0.55 | 7170 | 1772 | 282 | 344 | 0.162571 | 0.549521 | 0.250912 | 6314.799331 |
| 0.56 | 7245 | 1697 | 290 | 336 | 0.165273 | 0.536741 | 0.252727 | 6297.554348 |
| 0.57 | 7355 | 1587 | 294 | 332 | 0.173007 | 0.530351 | 0.260904 | 6175.271739 |
| 0.58 | 7447 | 1495 | 302 | 324 | 0.178120 | 0.517572 | 0.265031 | 6131.375418 |
| 0.59 | 7537 | 1405 | 316 | 310 | 0.180758 | 0.495208 | 0.264844 | 6165.865385 |
| 0.60 | 7614 | 1328 | 328 | 298 | 0.183272 | 0.476038 | 0.264654 | 6195.652174 |
| 0.61 | 7701 | 1241 | 333 | 293 | 0.191004 | 0.468051 | 0.271296 | 6121.969064 |
| 0.62 | 7783 | 1159 | 338 | 288 | 0.199032 | 0.460064 | 0.277858 | 6056.124582 |
| 0.63 | 7861 | 1081 | 354 | 272 | 0.201035 | 0.434505 | 0.274886 | 6134.510870 |
| 0.64 | 7929 | 1013 | 357 | 269 | 0.209828 | 0.429712 | 0.281971 | 6065.530936 |
| 0.65 | 7998 | 944 | 365 | 261 | 0.216598 | 0.416933 | 0.285090 | 6057.692308 |
| 0.66 | 8059 | 883 | 377 | 249 | 0.219965 | 0.397764 | 0.283276 | 6112.562709 |
| 0.67 | 8129 | 813 | 387 | 239 | 0.227186 | 0.381789 | 0.284863 | 6128.239967 |
| 0.68 | 8190 | 752 | 404 | 222 | 0.227926 | 0.354633 | 0.277500 | 6245.819398 |
| 0.69 | 8259 | 683 | 409 | 217 | 0.241111 | 0.346645 | 0.284404 | 6200.355351 |
| 0.70 | 8310 | 632 | 418 | 208 | 0.247619 | 0.332268 | 0.283765 | 6233.277592 |
| 0.71 | 8360 | 582 | 433 | 193 | 0.249032 | 0.308307 | 0.275517 | 6343.018395 |
| 0.72 | 8419 | 523 | 445 | 181 | 0.257102 | 0.289137 | 0.272180 | 6401.024247 |
| 0.73 | 8468 | 474 | 458 | 168 | 0.261682 | 0.268371 | 0.264984 | 6487.249164 |
| 0.74 | 8522 | 420 | 466 | 160 | 0.275862 | 0.255591 | 0.265340 | 6502.926421 |
| 0.75 | 8582 | 360 | 481 | 145 | 0.287129 | 0.231629 | 0.256410 | 6596.989967 |
| 0.76 | 8627 | 315 | 498 | 128 | 0.288939 | 0.204473 | 0.239476 | 6739.653010 |
| 0.77 | 8679 | 263 | 506 | 120 | 0.313316 | 0.191693 | 0.237859 | 6758.465719 |
| 0.78 | 8717 | 225 | 521 | 105 | 0.318182 | 0.167732 | 0.219665 | 6887.019231 |
| 0.79 | 8745 | 197 | 537 | 89 | 0.311189 | 0.142173 | 0.195175 | 7043.791806 |
| 0.80 | 8787 | 155 | 549 | 77 | 0.331897 | 0.123003 | 0.179487 | 7128.448997 |
| 0.81 | 8818 | 124 | 559 | 67 | 0.350785 | 0.107029 | 0.164015 | 7205.267559 |
| 0.82 | 8848 | 94 | 566 | 60 | 0.389610 | 0.095847 | 0.153846 | 7246.028428 |
| 0.83 | 8864 | 78 | 579 | 47 | 0.376000 | 0.075080 | 0.125166 | 7383.988294 |
| 0.84 | 8883 | 59 | 583 | 43 | 0.421569 | 0.068690 | 0.118132 | 7404.368729 |
| 0.85 | 8904 | 38 | 591 | 35 | 0.479452 | 0.055911 | 0.100143 | 7471.780936 |
| 0.86 | 8913 | 29 | 601 | 25 | 0.462963 | 0.039936 | 0.073529 | 7583.089465 |
| 0.87 | 8921 | 21 | 605 | 21 | 0.500000 | 0.033546 | 0.062874 | 7620.714883 |
| 0.88 | 8925 | 17 | 611 | 15 | 0.468750 | 0.023962 | 0.045593 | 7689.694816 |
| 0.89 | 8927 | 15 | 616 | 10 | 0.400000 | 0.015974 | 0.030722 | 7749.268395 |
| 0.90 | 8936 | 6 | 623 | 3 | 0.333333 | 0.004792 | 0.009449 | 7822.951505 |
| 0.91 | 8938 | 4 | 626 | 0 | 0.000000 | 0.000000 | 0.000000 | 7857.441472 |
| 0.92 | 8940 | 2 | 626 | 0 | 0.000000 | 0.000000 | 0.000000 | 7854.306020 |
| 0.93 | 8941 | 1 | 626 | 0 | 0.000000 | 0.000000 | 0.000000 | 7852.738294 |
| 0.94 | 8942 | 0 | 626 | 0 | 0.000000 | 0.000000 | 0.000000 | 7851.170569 |
| 0.95 | 8942 | 0 | 626 | 0 | 0.000000 | 0.000000 | 0.000000 | 7851.170569 |

### Held-out test comparison

The classifier was refitted on the entire training split after the threshold had been fixed. The confusion matrix counts below use actual classes as rows and predicted classes as columns.

| Rule | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | INR per 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Default | 0.50 | 1680 | 555 | 59 | 98 | 0.150077 | 0.624204 | 0.241975 | 6440.217391 |
| Training-optimized | 0.62 | 1925 | 310 | 85 | 72 | 0.188482 | 0.458599 | 0.267161 | 6208.193980 |

| Held-out metric | Value |
| --- | --- |
| PR-AUC (average precision) | 0.253664 |
| ROC-AUC | 0.752955 |
| Test cancellation rate | 0.065635 |
| Later Part E PR-AUC gate | PASS. PR-AUC compared with twice the test rate (0.131271). |
| Optimized minus default cost | INR -232.02 per 1,000 orders |

The optimized rule missed 85 cancellations and flagged 310 completed orders. The default rule missed 59 and flagged 555, respectively. The comparison uses the assignment's assumed costs and synthetic order mix. Weighted classifier scores can rank risk without being calibrated cancellation frequencies, and a different cost ratio or cancellation rate can change the best cutoff.

## 15. SHAP explanations

TreeExplainer used the same legitimately fitted XGBoost model saved for prediction.

All test orders were transformed with the explained model's fitted preprocessing. SHAP contributions are in raw log-odds units, where positive contributions raise modeled risk. They describe how the model combined its inputs. They do not establish causes of cancellation.

| Feature | Mean absolute SHAP (log-odds) |
| --- | --- |
| distance_km | 0.416913 |
| payment_mode_cod | 0.412441 |
| order_value_inr | 0.382124 |
| promo_used | 0.226829 |
| weather_heavy_rain | 0.126911 |

The examples are the highest, upper-middle, and lowest rows when sorted by predicted score and then by order ID. Additivity uses all contributions and compares their sum plus the base value with XGBoost's raw margin.

| Risk | Order ID | Probability | Raw margin | Base | Base + SHAP | Absolute error | Check | Three largest contributions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Highest | 107570 | 0.930186 | +2.589555 | +0.000280 | +2.589557 | 1.87e-06 | PASS | `distance_km` +0.752537, `weather_heavy_rain` +0.678530, `payment_mode_cod` +0.519339 |
| Median | 111037 | 0.334096 | -0.689718 | +0.000280 | -0.689719 | 1.37e-07 | PASS | `order_value_inr` +0.717160, `promo_used` -0.482900, `distance_km` -0.378990 |
| Lowest | 107441 | 0.041135 | -3.148899 | +0.000280 | -3.148898 | 1.4e-06 | PASS | `items` -0.780407, `promo_used` -0.725340, `hour` -0.495848 |

| Order ID | Operations interpretation |
| --- | --- |
| 107570 | The model assigned this order the highest risk score (93.0%), and its strongest signal, `distance_km`, raised that score. |
| 111037 | The model assigned this order the median risk score (33.4%), and its strongest signal, `order_value_inr`, raised that score. |
| 107441 | The model assigned this order the lowest risk score (4.1%), and its strongest signal, `items`, lowered that score. |

## 16. Saved cancellation pipeline

| Artifact | Size in bytes | SHA-256 |
| --- | --- | --- |
| `models/cancel_pipeline.joblib` | 34,755 | `2f5d5b7a530e2d63f29515abeaef8c3d5b95e1d7ba10a3fc1c0dc3bb1260e4d7` |
| `models/cancel_threshold.json` | 418 | `30b57e2efbb96a5cbb27d3520a42b0b5a8abe8f32fe2bcba21ebb78ec6ebeccf` |

The pipeline is under 25 MB. Its first step is FunctionTransformer wrapping build_features with the saved training frequency counts. The reloaded pipeline reproduced five complete test rows within 1e-9, and flags were checked against the reloaded JSON threshold. `fitted_cancel_features` exposes the first two fitted steps for later use and skips resampling. Never load an untrusted joblib file because deserialization can execute code.

Reproduce from the repository root using the pinned environment with `PYTHONPATH=.` and `python -W error scripts/partB_cancel.py`.
