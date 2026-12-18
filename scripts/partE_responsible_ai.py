"""Reporting only. Fix the policy on training OOF costs before opening the test split."""

from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.features import ORDER_INPUTS

CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]


def ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def policy():
    config = json.loads(Path("models/cancel_threshold.json").read_text())
    assert sha256(Path("data/train.csv").read_bytes()).hexdigest() == config["data_version"]
    sweep = pd.read_csv("experiments/cancel_cost_sweep.csv").sort_values("threshold")
    n = config["training_orders"]
    assert (sweep[["tn", "fp", "fn", "tp"]].sum(axis=1) == n).all()
    costs = (120 * sweep.fn + 15 * sweep.fp) * 1000 / n
    np.testing.assert_allclose(costs, sweep.cost_per_1000_inr)
    best = sweep.loc[costs.idxmin()]
    assert best.threshold == config["threshold"]
    # Proposed 1% tolerance limits call volume while retaining the original flag.
    high = sweep.loc[costs <= costs.min() * 1.01].iloc[-1]
    assert high.threshold > best.threshold
    contributions = np.array([120 * best.fn, 15 * (best.fp - high.fp), 15 * high.fp]) * 1000 / n
    assert np.isclose(contributions.sum(), costs.min())
    print(f"OOF cutoffs {best.threshold:.2f}, {high.threshold:.2f}, binary costs "
          f"{best.cost_per_1000_inr:.4f}, {high.cost_per_1000_inr:.4f} INR/1000")
    return best.threshold, high.threshold, contributions


def city_metrics(test, flags, minutes):
    rows = []
    for city in CITIES:
        mask = test.city.eq(city)
        positive = test.loc[mask, "cancelled"].to_numpy() == 1
        selected = flags[mask]
        tp = (positive & selected).sum()
        fp = (~positive & selected).sum()
        actual = test.loc[mask, "delivery_time_min"]
        n = len(actual)
        rows.append(dict(city=city, orders=n, positives=positive.sum(), flagged=selected.sum(),
                         selection=ratio(selected.sum(), n), TPR=ratio(tp, positive.sum()),
                         FPR=ratio(fp, (~positive).sum()), precision=ratio(tp, selected.sum()),
                         RMSE=root_mean_squared_error(actual, minutes[mask]) if n else np.nan,
                         MAE=mean_absolute_error(actual, minutes[mask]) if n else np.nan))
    table = pd.DataFrame(rows)
    assert table.orders.sum() == len(test)
    print(table.to_string(index=False, float_format="{:.6f}".format, na_rep="undefined"))
    selection, tpr = table.selection.to_numpy(), table.TPR.to_numpy()
    relative = ratio(selection.min(), selection.max())
    status = "undefined" if np.isnan(relative) else ("FLAG" if relative < 0.80 else "above or at 0.80")
    print(f"DP gap={np.ptp(selection):.6f}, opportunity gap={np.ptp(tpr):.6f}, "
          f"selection ratio={relative:.6f} ({status})".replace("nan", "undefined"))


def check_privacy():
    report = Path("reports/partE_serving_and_responsible_ai.md").read_text(encoding="utf-8")
    fields = set()
    for stem in ("orders", "restaurants", "customers", "anomaly_truth", "interactions", "tickets"):
        fields.update((stem + ".csv", key) for key in pd.read_csv(f"data/{stem}.csv", nrows=0))
    for name in ("help_center.json", "golden_set.json"):
        for row in json.loads((Path("data") / name).read_text(encoding="utf-8")):
            fields.update((name, key) for key in row)
    inventory = set()
    for line in report.splitlines():
        parts = [part.strip() for part in line.strip("|").split("|")]
        if len(parts) == 4 and parts[2] in {"Direct identifier", "Quasi-identifier", "Non-identifying"}:
            assert parts[3] and tuple(parts[:2]) not in inventory
            inventory.add(tuple(parts[:2]))
    assert inventory == fields, inventory ^ fields
    log = Path("logs/predictions.jsonl")
    versions = {route: sha256(Path(f"models/{name}_pipeline.joblib").read_bytes()).hexdigest()
                for route, name in [("/predict/eta", "eta"), ("/predict/cancel-risk", "cancel")]}
    count = 0
    with log.open(encoding="utf-8") as stream:
        for count, line in enumerate(stream, 1):
            event = json.loads(line)
            assert set(event) == {"timestamp", "model_version", "endpoint", "prediction",
                                  "confidence", "latency_ms"}
            assert datetime.fromisoformat(event["timestamp"]).tzinfo
            assert versions[event["endpoint"]] == event["model_version"]
            assert np.isfinite(event["latency_ms"]) and event["latency_ms"] >= 0
            if event["prediction"] is None:
                assert event["confidence"] is None
            else:
                assert np.isfinite(event["prediction"]) and 0 <= event["confidence"] <= 1
    assert count
    print(f"Privacy PASS: {len(fields)} fields across 8 files, {count} allowlisted prediction records")


def main():
    low, high, costs = policy()
    test = pd.read_csv("data/test.csv")
    inputs = test.loc[:, ORDER_INPUTS]
    scores = joblib.load("models/cancel_pipeline.joblib").predict_proba(inputs)[:, 1]
    minutes = joblib.load("models/eta_pipeline.joblib").predict(inputs)
    assert np.isfinite(scores).all() and set(test.cancelled) == {0, 1}
    city_metrics(test, scores >= low, minutes)
    bands = np.bincount(np.digitize(scores, [low, high]), minlength=3)
    volumes = bands * 1000 / len(test)
    assert bands.sum() == len(test) and np.isclose(volumes.sum(), 1000)
    for label, n, volume, cost in zip(["Low", "Medium", "High"], bands, volumes, costs, strict=True):
        print(f"{label}: test n={n}, per 1000={volume:.4f}, OOF cost contribution={cost:.4f} INR/1000")
    check_privacy()


if __name__ == "__main__":
    main()
