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

## Reproducing the audit

Run from the repository root in PowerShell with the pinned environment.

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts/partA_clean_and_audit.py
```

## Training joins and delivery summaries

All exploratory statistics and tests use `data/train_imputed.csv`. The left joins keep the order city and check both merge indicators.

| Indicator | Unmatched orders |
| --- | --- |
| _merge_restaurant | 0 |
| _merge_customer | 0 |

| City | Weather | Mean delivery (min) | Orders | Cancellation rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.6830 | 1,332 | 5.93% |
| Bengaluru | heavy_rain | 65.6164 | 140 | 16.43% |
| Bengaluru | rain | 57.9879 | 420 | 5.24% |
| Delhi | clear | 51.3877 | 1,304 | 5.21% |
| Delhi | heavy_rain | 64.7141 | 149 | 13.42% |
| Delhi | rain | 57.2132 | 409 | 4.65% |
| Hyderabad | clear | 51.4180 | 1,249 | 5.68% |
| Hyderabad | heavy_rain | 65.8387 | 119 | 11.76% |
| Hyderabad | rain | 56.6504 | 365 | 6.30% |
| Mumbai | clear | 51.4955 | 1,502 | 7.32% |
| Mumbai | heavy_rain | 64.6113 | 186 | 13.44% |
| Mumbai | rain | 58.1499 | 431 | 7.42% |
| Pune | clear | 51.6214 | 1,372 | 5.10% |
| Pune | heavy_rain | 67.6938 | 162 | 16.05% |
| Pune | rain | 57.2152 | 428 | 5.61% |

| City | Orders above 60 minutes (%) |
| --- | --- |
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

### NumPy cross-check

The NumPy matrix uses the same merged training rows and groups.

| City | clear | rain | heavy_rain |
| --- | --- | --- | --- |
| Bengaluru | 51.6830 | 57.9879 | 65.6164 |
| Delhi | 51.3877 | 57.2132 | 64.7141 |
| Hyderabad | 51.4180 | 56.6504 | 65.8387 |
| Mumbai | 51.4955 | 58.1499 | 64.6113 |
| Pune | 51.6214 | 57.2152 | 67.6938 |

Both comparisons passed within 1e-6. Maximum absolute differences were 3.55e-15 percentage points for the late-order shares and 1.07e-13 minutes for the mean matrix.

## Exploratory training analysis

| Variable | Original skewness | Natural-log skewness |
| --- | --- | --- |
| delivery_time_min | 0.717260 | -0.089204 |
| order_value_inr | 10.577801 | 0.667194 |

Pearson correlations are ranked by absolute magnitude among numeric training-order columns after excluding identifiers and delivery time itself. The coefficients are descriptive.

| Variable | Pearson r |
| --- | --- |
| distance_km | 0.782005 |
| prep_time_min | 0.370282 |
| rider_load | 0.191450 |

## Source data quality

Counts use the raw orders after exact deduplication to show cleaning defects before the split. Within each dimension, orders with multiple defects are counted once in the total. For mixed date formats, the year-first format is the baseline.

| Dimension | Observed issue | Affected orders | Cleaning or validation |
| --- | --- | --- | --- |
| Accuracy | 25 zero-item orders and 15 negative distances | 40 | Step 4 removes impossible orders |
| Completeness | 1,165 orders with empty cells and 240 with weather `NA` | 1382 | Step 2 recognizes `NA`. Task 4 fills missing cells in the imputed copies |
| Consistency | 2,400 day-first dates mixed with 9,600 year-first dates, 1,438 city labels needing normalization, and 1,200 currency strings | 4408 | Steps 2 and 3 normalize cities and parse values and dates |
| Timeliness | Timestamp outside the required January–April 2026 window | 0 | Step 3 parses timestamps. Task 3 checks the window |

## Hypothesis tests and confidence interval

### Clear and rain normality checks

Each Shapiro–Wilk test samples 500 orders without replacement using seed 42. For each weather group, H0 is that delivery times follow a normal distribution and H1 is that they depart from normality.

| Weather | Sample size | Shapiro W | p-value | Alpha | Decision |
| --- | --- | --- | --- | --- | --- |
| Clear | 500 | 0.965823 | 2.17467e-09 | 0.05 | Delivery times show evidence of departing from a normal distribution. |
| Rain | 500 | 0.982344 | 9.23174e-06 | 0.05 | Delivery times show evidence of departing from a normal distribution. |

At least one Shapiro–Wilk test rejects normality, so the comparisons use Mann–Whitney U and Kruskal–Wallis as specified. These tests compare ranks to assess differences in distributions. The comparisons use all eligible imputed training orders after the normality checks.

### Weather, city, and payment comparisons

| Test | H0 | H1 | Statistic | p-value | Alpha | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Mann-Whitney U | Clear and rain delivery times have the same distribution. | Clear and rain delivery-time distributions differ. | 5216525.000000 | 3.26992e-65 | 0.05 | Reject H0. There is evidence that delivery times differ between clear weather and rain. |
| Kruskal-Wallis H | All five cities have the same delivery-time distribution. | At least one city has a different delivery-time distribution. | 2.993592 | 0.558898 | 0.05 | Fail to reject H0. The training data provide insufficient evidence of a difference across cities. |
| Chi-square | Payment mode and cancellation are independent. | Payment mode and cancellation are associated. | 182.224912 | 2.91723e-39 | 0.05 | Reject H0. Cancellation rates show evidence of varying by payment mode. |

Chi-square degrees of freedom are 3. An association alone cannot establish causation because orders using different payment modes may also differ in other ways.

### Observed payment counts

| Payment mode | Not cancelled (0) | Cancelled (1) |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

### Expected payment counts under independence

| Payment mode | Not cancelled (0) | Cancelled (1) |
| --- | --- | --- |
| card | 1810.269 | 126.731 |
| cod | 1701.858 | 119.142 |
| upi | 4577.541 | 320.459 |
| wallet | 852.331 | 59.669 |

### Confidence interval for mean delivery time

The 95% interval uses mean ± 1.96 × sample standard deviation / √n (alpha 0.05). This is an estimate, so a null hypothesis and p-value do not apply.

| Orders | Mean (min) | Sample SD (min) | Margin (min) | 95% interval (min) |
| --- | --- | --- | --- | --- |
| 9,568 | 53.9166 | 14.5575 | 0.2917 | [53.6249, 54.2083] |

If the same sampling and interval procedure were repeated many times under its assumptions, about 95% of the intervals would contain the true mean delivery time.

For the clear-versus-rain comparison, a Type I error would be concluding that delivery times differ when they do not. A Type II error would be missing a real difference.
