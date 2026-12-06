"""Clean raw orders and apply rules learned from the training split."""

import pandas as pd
from pandas.api.types import is_numeric_dtype


MISSING_COLUMNS = ["distance_km", "prep_time_min", "rider_load", "weather"]
CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
DATE_START = "2026-01-01 00:00"
DATE_END = "2026-04-30 23:59"


def audit_row(step, df):
    """Count rows and missing cells in the four audited columns."""
    return step, len(df), int(df[MISSING_COLUMNS].isna().sum().sum())


def parse_order_timestamps(timestamps):
    """Parse each raw date format explicitly to preserve the day and month."""
    day_first = timestamps.str.contains("/", regex=False, na=False)
    parsed = pd.Series(pd.NaT, index=timestamps.index, dtype="datetime64[us]")
    parsed.loc[~day_first] = pd.to_datetime(
        timestamps.loc[~day_first], format="%Y-%m-%d %H:%M"
    )
    parsed.loc[day_first] = pd.to_datetime(
        timestamps.loc[day_first], format="%d/%m/%Y %H:%M"
    )
    return parsed


def clean_orders(df):
    """Return the cleaned orders and their step-by-step audit rows."""
    audit = [audit_row("Raw orders", df)]

    orders = df.drop_duplicates(keep="first").copy()
    audit.append(audit_row("1. Remove exact duplicates", orders))

    for column in orders.select_dtypes(include=["str", "object", "string"]):
        orders[column] = orders[column].astype("string").str.strip()
    orders["city"] = orders["city"].str.title().replace("Bangalore", "Bengaluru")
    orders["weather"] = orders["weather"].replace("NA", pd.NA)
    audit.append(audit_row("2. Standardize strings and mark missing weather", orders))

    values = orders["order_value_inr"].astype("string")
    values = values.str.removeprefix("INR").str.replace(",", "", regex=False).str.strip()
    orders["order_value_inr"] = pd.to_numeric(values).astype(float)

    orders["order_ts"] = parse_order_timestamps(orders["order_ts"])
    audit.append(audit_row("3. Parse currency and timestamps", orders))

    impossible = orders["items"].eq(0) | orders["distance_km"].lt(0)
    orders = orders.loc[~impossible.fillna(False)].copy()
    audit.append(audit_row("4. Remove impossible orders", orders))

    assert not orders.duplicated().any(), "Exact duplicate rows remain"
    assert set(orders["city"]) == CITIES, "Expected exactly the five standard cities"
    assert orders["items"].notna().all() and orders["items"].ge(1).all(), (
        "Item counts must be at least 1"
    )
    assert orders["distance_km"].dropna().gt(0).all(), "Known distances must be positive"
    assert orders["order_ts"].notna().all(), "Every timestamp must parse"
    assert orders["order_ts"].between(DATE_START, DATE_END).all(), (
        "Timestamps must be in the January to April 2026 window"
    )
    assert is_numeric_dtype(orders["order_value_inr"]), "Order values must be numeric"
    return orders, audit


def flag_outliers(train, test):
    """Return flagged copies of the splits and the training quartiles and fences."""
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    flagged = []
    for split in (train, test):
        values = split["order_value_inr"]
        flagged.append(split.assign(is_value_outlier=(values.lt(lower) | values.gt(upper)).astype(int)))
    return flagged[0], flagged[1], (q1, q3, lower, upper)


def impute_train_test(train, test):
    """Return imputed copies of the splits and the training fill values."""
    medians = train.select_dtypes(include="number").median()
    # pandas returns modes in sorted order, so the first also breaks ties consistently.
    fill_values = medians.to_dict()
    fill_values["weather"] = train["weather"].mode().iloc[0]

    train_imputed = train.fillna(fill_values)
    test_imputed = test.fillna(fill_values)
    assert not train_imputed.isna().any().any(), "Imputed training data contains missing values"
    assert not test_imputed.isna().any().any(), "Imputed test data contains missing values"
    return train_imputed, test_imputed, fill_values
