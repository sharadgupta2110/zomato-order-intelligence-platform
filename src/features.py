"""Build order-time features from cleaned orders or future API requests."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


ORDER_INPUTS = (
    "restaurant_id", "order_ts", "city", "items", "order_value_inr",
    "distance_km", "weather", "payment_mode", "promo_used",
)
NUMERIC_FEATURES = [
    "items", "order_value_inr", "distance_km", "promo_used", "rating",
    "avg_prep_min", "price_tier", "restaurant_frequency", "hour",
    "peak_hour", "hour_sin", "hour_cos", "distance_in_rain",
]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
DISTANCE_BINS = [-np.inf, 3, 7, np.inf]
DISTANCE_LABELS = ["short", "medium", "long"]
RESTAURANTS = Path(__file__).resolve().parents[1] / "data" / "restaurants.csv"


def eta_validation_split(train):
    """Return the common ETA fit and validation partitions."""
    return train_test_split(train, test_size=0.2, random_state=42)


def build_features(df, freq_counts):
    """Return model features using the supplied training-only frequency lookup."""
    orders = df.loc[:, ORDER_INPUTS].merge(
        pd.read_csv(RESTAURANTS), on="restaurant_id", how="left",
        validate="many_to_one", sort=False,
    )
    orders.index = df.index
    hour = pd.to_datetime(orders["order_ts"], format="ISO8601").dt.hour
    angle = 2 * np.pi * hour / 24
    orders["hour"] = hour
    orders["peak_hour"] = hour.between(19, 21).astype(float).where(hour.notna())
    orders["hour_sin"] = np.sin(angle)
    orders["hour_cos"] = np.cos(angle)
    orders["restaurant_frequency"] = orders["restaurant_id"].map(freq_counts).fillna(0)

    # An unknown weather value leaves the interaction missing for fold-local imputation.
    rain = orders["weather"].map({"clear": 0.0, "rain": 1.0, "heavy_rain": 1.0})
    distance = pd.to_numeric(orders["distance_km"])
    orders["distance_in_rain"] = distance * rain
    orders["distance_band"] = pd.cut(
        distance, bins=DISTANCE_BINS, labels=DISTANCE_LABELS
    )
    # Use one missing sentinel for scikit-learn, including requests containing None.
    categories = orders[CATEGORICAL_FEATURES].astype(object)
    categories = categories.where(categories.notna(), np.nan)
    return pd.concat([orders[NUMERIC_FEATURES], categories], axis=1)
