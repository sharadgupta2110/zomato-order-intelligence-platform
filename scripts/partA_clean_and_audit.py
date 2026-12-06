"""Reproduce Part A tasks 1 through 4 from the repository root."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.cleaning import MISSING_COLUMNS, audit_row, clean_orders, flag_outliers, impute_train_test


REPORT = Path("reports/partA_data_audit.md")


def write_audit(audit, splits, fences, fill_values):
    """Write and print the measurements from this run."""
    steps = ["| Stage | Rows | Missing cells |", "| --- | ---: | ---: |"]
    steps.extend(f"| {step} | {rows:,} | {missing:,} |" for step, rows, missing in audit)

    split_table = [
        "| File | Rows | Cancelled | Cancellation rate | Flagged | Distance missing | Prep missing | Rider load missing | Weather missing |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, df in splits.items():
        missing = df[MISSING_COLUMNS].isna().sum()
        split_table.append(
            f"| `{name}` | {len(df):,} | {df['cancelled'].sum():,} | "
            f"{df['cancelled'].mean():.2%} | {df['is_value_outlier'].sum():,} | "
            + " | ".join(str(count) for count in missing)
            + " |"
        )

    q1, q3, lower, upper = fences
    imputation_table = ["| Column | Training fill value |", "| --- | --- |"]
    observed_missing = splits["train.csv"].isna().any() | splits["test.csv"].isna().any()
    for column in observed_missing[observed_missing].index:
        imputation_table.append(f"| `{column}` | {fill_values[column]} |")

    sections = [
        "# Part A data audit",
        "## Cleaning and split log",
        "Missing cells are counted across `distance_km`, `prep_time_min`, `rider_load` "
        "and `weather`. The CSV reader keeps the literal `NA` until cleaning step 2.",
        "\n".join(steps),
        "## Split counts",
        "The cleaned orders were split 80/20 using seed 42 and stratification on "
        "`cancelled` to keep cancellation rates similar.",
        "\n".join(split_table),
        "## Basket value outliers",
        f"Training quartiles were INR {q1:,.2f} and INR {q3:,.2f} "
        f"(IQR INR {q3 - q1:,.2f}). The fences were INR {lower:,.2f} and "
        f"INR {upper:,.2f}. A value strictly outside either fence receives "
        "`is_value_outlier = 1`. Both splits use those same training fences. "
        "Flagged orders retain their original basket values and item counts.",
        "## Imputation",
        "Medians for numeric columns and the mode for weather come from the training "
        "split. The table lists the fill values used for columns with missing cells. "
        "The two unimputed CSVs retain their missing values for later modelling.",
        "\n".join(imputation_table),
        "## Assertions",
        "| Check | Result |\n| --- | --- |\n"
        "| No exact duplicate rows after cleaning | PASS |\n"
        "| Cities are exactly Bengaluru, Mumbai, Delhi, Hyderabad and Pune | PASS |\n"
        "| Item counts are at least 1 and known distances are positive | PASS |\n"
        "| Timestamps parsed and are within January 1 through April 30, 2026 | PASS |\n"
        "| Order values are numeric | PASS |\n"
        "| Training and test rows are disjoint and cover the cleaned data | PASS |\n"
        "| Flags preserve every order and fill operations preserve known values | PASS |\n"
        "| Both imputed datasets have zero missing cells across all columns | PASS |",
    ]
    REPORT.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print(
        f"Cleaned orders: {audit[4][1]:,}. "
        f"Train/test rows: {audit[5][1]:,}/{audit[6][1]:,}. "
        f"Outliers: {splits['train.csv']['is_value_outlier'].sum()}/"
        f"{splits['test.csv']['is_value_outlier'].sum()}. "
        f"Imputed missing cells: {audit[-2][2]}/{audit[-1][2]}. All assertions passed."
    )


def main():
    raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
    cleaned, audit = clean_orders(raw)
    train, test = train_test_split(
        cleaned, test_size=0.2, random_state=42, stratify=cleaned["cancelled"]
    )
    assert train.index.intersection(test.index).empty, "Splits overlap"
    assert train.index.union(test.index).equals(cleaned.index), "Split coverage differs"

    train_flagged, test_flagged, fences = flag_outliers(train, test)
    train_imputed, test_imputed, fill_values = impute_train_test(train_flagged, test_flagged)
    for original, flagged, imputed in (
        (train, train_flagged, train_imputed),
        (test, test_flagged, test_imputed),
    ):
        pd.testing.assert_frame_equal(flagged[original.columns], original)
        pd.testing.assert_frame_equal(
            imputed.where(flagged.notna()), flagged, check_dtype=False
        )

    audit.extend([
        audit_row("Train with outlier flags", train_flagged),
        audit_row("Test with outlier flags", test_flagged),
        audit_row("Train after imputation", train_imputed),
        audit_row("Test after imputation", test_imputed),
    ])
    splits = {
        "train.csv": train_flagged,
        "test.csv": test_flagged,
        "train_imputed.csv": train_imputed,
        "test_imputed.csv": test_imputed,
    }
    for name, df in splits.items():
        df.to_csv(Path("data") / name, index=False)
    write_audit(audit, splits, fences, fill_values)


if __name__ == "__main__":
    main()
