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

| File | Rows or records | Fields and meaning |
| --- | ---: | --- |
| `orders.csv` | 12,400 | `order_id` identifies an order. `customer_id` and `restaurant_id` join to their respective tables. `order_ts` is order time in `YYYY-MM-DD HH:MM` or `DD/MM/YYYY HH:MM`. `city` can contain inconsistent case, spaces, or the spelling Bangalore. `items` is the basket count. `order_value_inr` is the basket value in Indian rupees, sometimes written as text such as `INR 1,240`. `distance_km` is restaurant-to-customer distance. `prep_time_min` is kitchen preparation time. `rider_load` counts orders already assigned to the rider. `weather` is `clear`, `rain`, `heavy_rain`, or the literal `NA`. `payment_mode` is the payment method. `promo_used` is a 0/1 flag. `delivery_time_min` is the ETA regression target, and `cancelled` is the 0/1 cancellation target. `refund_issued` is a 0/1 flag recorded after the outcome. |
| `restaurants.csv` | 240 | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, and `price_tier` from 1 to 3. |
| `customers.csv` | 1,800 | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share` describe customers drawn from three hidden behavioural segments. |
| `anomaly_truth.csv` | 120 | `order_id` identifies an injected abnormal basket. Use these IDs only to score anomaly detection. |
| `interactions.csv` | 19,694 | `user_id`, `restaurant_id`, and `rating` from 1 to 5. The rating panel has its own user IDs, separate from customer IDs. |
| `tickets.csv` | 600 | `ticket_id`, `text`, and `category` across six support categories. |
| `help_center.json` | 18 | Fictional policy documents with `doc_id` and `text`. |
| `golden_set.json` | 16 | Evaluation records with a `question` and the policy's `expected_doc_id`. |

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
