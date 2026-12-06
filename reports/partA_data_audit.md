# Part A data audit

## Cleaning and split log

Missing cells are counted across `distance_km`, `prep_time_min`, `rider_load` and `weather`. The CSV reader keeps the literal `NA` until cleaning step 2.

| Stage | Rows | Missing cells |
| --- | ---: | ---: |
| Raw orders | 12,400 | 1,245 |
| 1. Remove exact duplicates | 12,000 | 1,200 |
| 2. Standardize strings and mark missing weather | 12,000 | 1,440 |
| 3. Parse currency and timestamps | 12,000 | 1,440 |
| 4. Remove impossible orders | 11,960 | 1,437 |
| Train with outlier flags | 9,568 | 1,148 |
| Test with outlier flags | 2,392 | 289 |
| Train after imputation | 9,568 | 0 |
| Test after imputation | 2,392 | 0 |

## Split counts

The cleaned orders were split 80/20 using seed 42 and stratification on `cancelled` to keep cancellation rates similar.

| File | Rows | Cancelled | Cancellation rate | Flagged | Distance missing | Prep missing | Rider load missing | Weather missing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train.csv` | 9,568 | 626 | 6.54% | 124 | 388 | 286 | 281 | 193 |
| `test.csv` | 2,392 | 157 | 6.56% | 30 | 91 | 74 | 78 | 46 |
| `train_imputed.csv` | 9,568 | 626 | 6.54% | 124 | 0 | 0 | 0 | 0 |
| `test_imputed.csv` | 2,392 | 157 | 6.56% | 30 | 0 | 0 | 0 | 0 |

## Basket value outliers

Training quartiles were INR 404.00 and INR 1,066.00 (IQR INR 662.00). The fences were INR -589.00 and INR 2,059.00. A value strictly outside either fence receives `is_value_outlier = 1`. Both splits use those same training fences. Flagged orders retain their original basket values and item counts.

## Imputation

Medians for numeric columns and the mode for weather come from the training split. The table lists the fill values used for columns with missing cells. The two unimputed CSVs retain their missing values for later modelling.

| Column | Training fill value |
| --- | --- |
| `distance_km` | 3.56 |
| `prep_time_min` | 18.2 |
| `rider_load` | 2.0 |
| `weather` | clear |

## Assertions

| Check | Result |
| --- | --- |
| No exact duplicate rows after cleaning | PASS |
| Cities are exactly Bengaluru, Mumbai, Delhi, Hyderabad and Pune | PASS |
| Item counts are at least 1 and known distances are positive | PASS |
| Timestamps parsed and are within January 1 through April 30, 2026 | PASS |
| Order values are numeric | PASS |
| Training and test rows are disjoint and cover the cleaned data | PASS |
| Flags preserve every order and fill operations preserve known values | PASS |
| Both imputed datasets have zero missing cells across all columns | PASS |
