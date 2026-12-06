"""Reproduce the complete Part A audit from the repository root."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.cleaning import MISSING_COLUMNS, audit_row, clean_orders, flag_outliers, impute_train_test
from src.parta_analysis import (
    ALPHA, SAMPLE_SIZE, WEATHER, cancellation_test, delivery_tests, explore_training,
    mean_delivery_interval, merge_training, source_quality_rows, summarize_delivery,
)


REPORT = Path("reports/partA_data_audit.md")


def write_audit(audit, splits, fences, fill_values, analysis_sections):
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
    REPORT.write_text("\n\n".join(sections + analysis_sections) + "\n", encoding="utf-8")
    print(
        f"Cleaned orders: {audit[4][1]:,}. "
        f"Train/test rows: {audit[5][1]:,}/{audit[6][1]:,}. "
        f"Outliers: {splits['train.csv']['is_value_outlier'].sum()}/"
        f"{splits['test.csv']['is_value_outlier'].sum()}. "
        f"Imputed missing cells: {audit[-2][2]}/{audit[-1][2]}. All assertions passed."
    )


def markdown_table(headers, rows):
    """Render preformatted values without adding a table dependency."""
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in lines)


def hypothesis_sections(train):
    normality, looks_normal, weather, city = delivery_tests(train)
    observed, expected, payment = cancellation_test(train)
    n, mean, sd, margin, lower, upper = mean_delivery_interval(train)

    samples = []
    for label, result in zip(("Clear", "Rain"), normality):
        decision = (
            "Delivery times show evidence of departing from a normal distribution."
            if result.pvalue < ALPHA else
            "The sample gives insufficient evidence against a normal distribution."
        )
        samples.append((label, SAMPLE_SIZE, f"{result.statistic:.6f}", f"{result.pvalue:.6g}", ALPHA, decision))

    if looks_normal:
        selection = "Neither Shapiro–Wilk test rejects normality, so the comparisons use Welch's independent t-test and one-way ANOVA."
        weather_test, city_test = "Welch t", "ANOVA F"
        weather_h0, weather_h1 = "Mean delivery times are equal.", "Mean delivery times differ."
        city_h0, city_h1 = "All five mean delivery times are equal.", "At least one city mean differs."
    else:
        selection = (
            "At least one Shapiro–Wilk test rejects normality, so the comparisons use "
            "Mann–Whitney U and Kruskal–Wallis as specified. These tests compare ranks "
            "to assess differences in distributions."
        )
        weather_test, city_test = "Mann-Whitney U", "Kruskal-Wallis H"
        weather_h0 = "Clear and rain delivery times have the same distribution."
        weather_h1 = "Clear and rain delivery-time distributions differ."
        city_h0 = "All five cities have the same delivery-time distribution."
        city_h1 = "At least one city has a different delivery-time distribution."

    comparisons = [
        (weather_test, weather_h0, weather_h1, weather,
         "There is evidence that delivery times differ between clear weather and rain.",
         "The training data provide insufficient evidence of a clear-versus-rain difference."),
        (city_test, city_h0, city_h1, city,
         "There is evidence that delivery-time patterns vary across cities.",
         "The training data provide insufficient evidence of a difference across cities."),
        ("Chi-square", "Payment mode and cancellation are independent.",
         "Payment mode and cancellation are associated.", payment,
         "Cancellation rates show evidence of varying by payment mode.",
         "The training data provide insufficient evidence of an association with payment mode."),
    ]
    print(
        f"Shapiro p (clear/rain): {normality[0].pvalue:.6g}/{normality[1].pvalue:.6g}. "
        f"{weather_test} p: {weather.pvalue:.6g}. {city_test} p: {city.pvalue:.6g}. "
        f"Chi-square p: {payment.pvalue:.6g}. Mean delivery 95% CI: [{lower:.4f}, {upper:.4f}] min."
    )
    return [
        "## Hypothesis tests and confidence interval",
        f"### Clear and rain normality checks\n\nEach Shapiro–Wilk test samples {SAMPLE_SIZE} orders without "
        "replacement using seed 42. For each weather group, H0 is that delivery times follow "
        "a normal distribution and H1 is that they depart from normality.",
        markdown_table(("Weather", "Sample size", "Shapiro W", "p-value", "Alpha", "Decision"), samples),
        selection + " The comparisons use all eligible imputed training orders after the normality checks.",
        "### Weather, city, and payment comparisons",
        markdown_table(
            ("Test", "H0", "H1", "Statistic", "p-value", "Alpha", "Decision"),
            [(name, h0, h1, f"{result.statistic:.6f}", f"{result.pvalue:.6g}", ALPHA,
              f"{'Reject H0' if result.pvalue < ALPHA else 'Fail to reject H0'}. "
              + (reject if result.pvalue < ALPHA else retain))
             for name, h0, h1, result, reject, retain in comparisons],
        ),
        f"Chi-square degrees of freedom are {payment.dof}. An association alone cannot establish "
        "causation because orders using different payment modes may also differ in other ways.",
        "### Observed payment counts",
        markdown_table(("Payment mode", "Not cancelled (0)", "Cancelled (1)"), observed.itertuples()),
        "### Expected payment counts under independence",
        markdown_table(
            ("Payment mode", "Not cancelled (0)", "Cancelled (1)"),
            [(mode, f"{not_cancelled:.3f}", f"{cancelled:.3f}")
             for mode, not_cancelled, cancelled in expected.itertuples()],
        ),
        "### Confidence interval for mean delivery time",
        "The 95% interval uses mean ± 1.96 × sample standard deviation / √n "
        "(alpha 0.05). This is an estimate, so a null hypothesis and p-value do not apply.",
        markdown_table(
            ("Orders", "Mean (min)", "Sample SD (min)", "Margin (min)", "95% interval (min)"),
            [(f"{n:,}", f"{mean:.4f}", f"{sd:.4f}", f"{margin:.4f}", f"[{lower:.4f}, {upper:.4f}]")],
        ),
        "If the same sampling and interval procedure were repeated many times under its assumptions, "
        "about 95% of the intervals would contain the true mean delivery time.",
        "For the clear-versus-rain comparison, a Type I error would be concluding that delivery "
        "times differ when they do not. A Type II error would be missing a real difference.",
    ]


def analyze_training(raw):
    train = pd.read_csv("data/train_imputed.csv")
    merged = merge_training(train, pd.read_csv("data/restaurants.csv"), pd.read_csv("data/customers.csv"))
    groups, late_percent, numpy_means, (late_diff, mean_diff) = summarize_delivery(merged)
    skewness, correlations = explore_training(train)
    indicators = ("_merge_restaurant", "_merge_customer")
    unmatched = [int(merged[indicator].eq("left_only").sum()) for indicator in indicators]
    print(
        f"Training join: {len(merged):,} rows, unmatched restaurant/customer: "
        f"{unmatched[0]}/{unmatched[1]}. NumPy max absolute differences "
        f"(percentage points/minutes): {late_diff:.3g}/{mean_diff:.3g}. All assertions passed."
    )
    return [
        "## Reproducing the audit",
        "Run from the repository root in PowerShell with the pinned environment.\n\n"
        '```powershell\n$env:PYTHONPATH = "."\n'
        '.\\.venv\\Scripts\\python.exe scripts/partA_clean_and_audit.py\n```',
        "## Training joins and delivery summaries",
        "All exploratory statistics and tests use `data/train_imputed.csv`. "
        "The left joins keep the order city and check both merge indicators.",
        markdown_table(("Indicator", "Unmatched orders"), zip(indicators, unmatched)),
        markdown_table(
            ("City", "Weather", "Mean delivery (min)", "Orders", "Cancellation rate"),
            [(city, weather, f"{mean:.4f}", f"{count:,}", f"{rate:.2%}")
             for (city, weather), mean, count, rate in groups.itertuples()],
        ),
        markdown_table(
            ("City", "Orders above 60 minutes (%)"),
            [(city, f"{percent:.4f}") for city, percent in late_percent.items()],
        ),
        "### NumPy cross-check",
        "The NumPy matrix uses the same merged training rows and groups.",
        markdown_table(
            ("City", *WEATHER),
            [(city, *(f"{value:.4f}" for value in row)) for city, row in zip(late_percent.index, numpy_means)],
        ),
        f"Both comparisons passed within 1e-6. Maximum absolute differences were {late_diff:.3g} "
        f"percentage points for the late-order shares and {mean_diff:.3g} minutes for the mean matrix.",
        "## Exploratory training analysis",
        markdown_table(("Variable", "Original skewness", "Natural-log skewness"),
                       [(name, f"{before:.6f}", f"{after:.6f}")
                        for name, before, after in skewness.itertuples()]),
        "Pearson correlations are ranked by absolute magnitude among numeric training-order "
        "columns after excluding identifiers and delivery time itself. The coefficients are descriptive.",
        markdown_table(("Variable", "Pearson r"), [(name, f"{r:.6f}") for name, r in correlations.items()]),
        "## Source data quality",
        "Counts use the raw orders after exact deduplication to show cleaning defects before the split. "
        "Within each dimension, orders with multiple defects are counted once in the total. "
        "For mixed date formats, the year-first format is the baseline.",
        markdown_table(("Dimension", "Observed issue", "Affected orders", "Cleaning or validation"),
                       source_quality_rows(raw)),
        *hypothesis_sections(train),
    ]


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
    write_audit(audit, splits, fences, fill_values, analyze_training(raw))


if __name__ == "__main__":
    main()
