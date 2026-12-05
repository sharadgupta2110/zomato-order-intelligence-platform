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
