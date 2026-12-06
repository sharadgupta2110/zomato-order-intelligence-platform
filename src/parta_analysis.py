"""Training-only Part A analysis and source-data defect counts."""

import numpy as np
import pandas as pd
from scipy import stats

from src.cleaning import CITIES, DATE_END, DATE_START, MISSING_COLUMNS, parse_order_timestamps


TARGET = "delivery_time_min"
WEATHER = ["clear", "rain", "heavy_rain"]
ALPHA = 0.05
SAMPLE_SIZE = 500


def merge_training(train, restaurants, customers):
    """Join one restaurant and one customer to each training order."""
    merged = train.merge(
        restaurants, on="restaurant_id", how="left", validate="many_to_one",
        indicator="_merge_restaurant",
    ).merge(
        customers.drop(columns="city"), on="customer_id", how="left", validate="many_to_one",
        indicator="_merge_customer",
    )
    for indicator in ("_merge_restaurant", "_merge_customer"):
        assert merged[indicator].eq("both").all(), f"Unmatched orders in {indicator}"
    assert len(merged) == len(train), "The joins changed the order count"
    return merged


def summarize_delivery(train):
    """Produce the pandas summaries and verify both with NumPy."""
    groups = train.groupby(["city", "weather"]).agg(
        mean_minutes=(TARGET, "mean"), orders=(TARGET, "size"),
        cancellation_rate=("cancelled", "mean"),
    )
    cities = sorted(CITIES)
    late_percent = train[TARGET].gt(60).groupby(train["city"]).mean().reindex(cities) * 100
    mean_matrix = groups["mean_minutes"].unstack("weather").loc[cities, WEATHER]

    minutes = train[TARGET].to_numpy()
    city_matches = train["city"].to_numpy()[:, None] == np.array(cities)
    weather_matches = train["weather"].to_numpy()[:, None] == np.array(WEATHER)
    late_by_city = (city_matches & (minutes > 60)[:, None]).sum(axis=0)
    numpy_percent = 100 * late_by_city / city_matches.sum(axis=0)

    # The three axes represent order, city and weather, respectively.
    group_matches = city_matches[:, :, None] & weather_matches[:, None, :]
    group_counts = group_matches.sum(axis=0)
    assert group_counts.shape == (5, 3) and (group_counts > 0).all()
    numpy_means = (group_matches * minutes[:, None, None]).sum(axis=0) / group_counts
    differences = (
        float(np.abs(late_percent.to_numpy() - numpy_percent).max()),
        float(np.abs(mean_matrix.to_numpy() - numpy_means).max()),
    )
    assert max(differences) <= 1e-6, f"NumPy and pandas disagree: {differences}"
    return groups, late_percent, numpy_means, differences


def explore_training(train):
    """Measure skewness and rank numeric order variables by absolute correlation."""
    values = train[[TARGET, "order_value_inr"]]
    assert values.gt(0).all().all(), "Natural logarithms need positive values"
    skewness = pd.DataFrame({"Original": values.skew(), "Natural log": np.log(values).skew()})
    numeric = train.select_dtypes(include="number").drop(
        columns=["order_id", "customer_id", "restaurant_id"]
    )
    correlations = numeric.corr()[TARGET].drop(TARGET).dropna()
    strongest = correlations.loc[correlations.abs().nlargest(3).index]
    return skewness, strongest


def source_quality_rows(raw):
    """Count defects across distinct source orders for the cleaning audit."""
    orders = raw.drop_duplicates()
    zero_items = orders["items"].eq(0)
    negative_distance = orders["distance_km"].lt(0)
    empty = orders[MISSING_COLUMNS].isna().any(axis=1)
    missing_weather = orders["weather"].str.strip().eq("NA")
    city = orders["city"]
    irregular_city = city.ne(city.str.strip().str.title().replace("Bangalore", "Bengaluru"))
    day_first = orders["order_ts"].str.contains("/", regex=False)
    currency_text = orders["order_value_inr"].str.strip().str.startswith("INR", na=False)
    timestamps = parse_order_timestamps(orders["order_ts"].str.strip())
    outside_window = ~timestamps.between(DATE_START, DATE_END)
    return [
        ("Accuracy", f"{zero_items.sum():,} zero-item orders and {negative_distance.sum():,} negative distances",
         (zero_items | negative_distance).sum(), "Step 4 removes impossible orders"),
        ("Completeness", f"{empty.sum():,} orders with empty cells and {missing_weather.sum():,} with weather `NA`",
         (empty | missing_weather).sum(), "Step 2 recognizes `NA`. Task 4 fills missing cells in the imputed copies"),
        ("Consistency", f"{day_first.sum():,} day-first dates mixed with {(~day_first).sum():,} year-first dates, "
         f"{irregular_city.sum():,} city labels needing normalization, and {currency_text.sum():,} currency strings",
         (day_first | irregular_city | currency_text).sum(), "Steps 2 and 3 normalize cities and parse values and dates"),
        ("Timeliness", "Timestamp outside the required January–April 2026 window",
         outside_window.sum(), "Step 3 parses timestamps. Task 3 checks the window"),
    ]


def delivery_tests(train):
    """Run the brief's decision tree using imputed training delivery times."""
    weather_groups = [train.loc[train["weather"].eq(weather), TARGET] for weather in ("clear", "rain")]
    normality = [
        stats.shapiro(group.sample(n=SAMPLE_SIZE, random_state=42)) for group in weather_groups
    ]
    looks_normal = all(result.pvalue >= ALPHA for result in normality)
    city_groups = [group[TARGET] for _, group in train.groupby("city")]
    if looks_normal:
        weather_result = stats.ttest_ind(*weather_groups, equal_var=False)
        city_result = stats.f_oneway(*city_groups)
    else:
        weather_result = stats.mannwhitneyu(*weather_groups, alternative="two-sided")
        city_result = stats.kruskal(*city_groups)
    return normality, looks_normal, weather_result, city_result


def cancellation_test(train):
    """Compare observed counts to counts expected under independence."""
    observed = pd.crosstab(train["payment_mode"], train["cancelled"])
    result = stats.chi2_contingency(observed)
    expected = pd.DataFrame(result.expected_freq, index=observed.index, columns=observed.columns)
    return observed, expected, result


def mean_delivery_interval(train):
    """Use the assignment's normal-approximation interval for the mean."""
    minutes = train[TARGET]
    n, mean, sample_sd = len(minutes), minutes.mean(), minutes.std(ddof=1)
    margin = 1.96 * sample_sd / np.sqrt(n)
    return n, mean, sample_sd, margin, mean - margin, mean + margin
