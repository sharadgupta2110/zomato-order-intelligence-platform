"""Compare order inputs using training quantiles and fixed weather categories."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.features import ORDER_INPUTS

NUMERIC = ("items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used")
WEATHER = ("clear", "rain", "heavy_rain", "missing")


def psi(reference_counts, actual_counts):
    def shares(counts):
        fractions = counts / counts.sum()
        return np.where(fractions == 0, 1e-4, fractions)

    expected, actual = shares(reference_counts), shares(actual_counts)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def numeric_counts(reference, actual):
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))
    if len(edges) == 1:
        return np.array([len(reference)]), np.array([len(actual)])
    edges[0], edges[-1] = -np.inf, np.inf
    return np.histogram(reference, edges)[0], np.histogram(actual, edges)[0]


def weather_counts(series):
    values = series.fillna("missing")
    if not values.isin(WEATHER).all():
        raise ValueError("Unknown weather category")
    return values.value_counts().reindex(WEATHER, fill_value=0).to_numpy()


def classify(value):
    if value < 0.1:
        return "No drift"
    return "Monitor" if value <= 0.2 else "Significant drift"


def compare(reference, actual):
    rows = []
    for name in (*NUMERIC, "weather"):
        if name == "weather":
            expected, observed = weather_counts(reference[name]), weather_counts(actual[name])
            statistic = pvalue = None
        else:
            left, right = reference[name].dropna(), actual[name].dropna()
            expected, observed = numeric_counts(left, right)
            assert expected.sum() == len(left) and observed.sum() == len(right)
            statistic, pvalue = ks_2samp(left, right)
        score = psi(expected, observed)
        rows.append(dict(feature=name, bins=len(expected), ks=statistic, p=pvalue,
                         psi=score, classification=classify(score)))
    return pd.DataFrame(rows).set_index("feature")


def shifted_copy(test):
    shifted = test.copy()
    shifted["distance_km"] += 4
    heavy = shifted["weather"].eq("heavy_rain").fillna(False)
    count = round(len(test) * 0.25) - int(heavy.sum())
    chosen = np.random.default_rng(42).choice(test.index[~heavy], count, replace=False)
    shifted.loc[chosen, "weather"] = "heavy_rain"
    return shifted


def markdown(results):
    lines = ["| Input | Bins | KS | KS p-value | PSI | Classification |",
             "| --- | ---: | ---: | ---: | ---: | --- |"]
    for name, row in results.iterrows():
        label = name if name in ORDER_INPUTS else f"{name} (not a model feature)"
        ks = "N/A | N/A" if pd.isna(row.ks) else f"{row.ks:.6f} | {row.p:.5g}"
        lines.append(f"| {label} | {row.bins} | {ks} | {row.psi:.6f} | {row.classification} |")
    return "\n".join(lines)
