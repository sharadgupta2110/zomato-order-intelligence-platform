"""Refit the selected ETA configuration and audit its frozen test predictions."""

from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBRegressor

from src.eta import TARGET, candidate_specs, eta_pipeline
from src.features import DISTANCE_BINS, DISTANCE_LABELS, build_features


MODEL_PATH = Path("models/eta_pipeline.joblib")
MIN_REDUCTION = 30


def refit_eta(selected, train, freq_counts):
    constructors = {name: constructor for name, constructor, _ in candidate_specs()}
    trees = {"RandomForest": RandomForestRegressor, "XGBoost": XGBRegressor}
    constructors.update(trees)
    name = selected["model"]
    estimator = constructors[name](**json.loads(selected["params_json"]))
    pipeline = eta_pipeline(estimator, freq_counts, drop_first=name not in trees)
    return pipeline.fit(train.drop(columns=TARGET), train[TARGET])


def evaluate_eta(pipeline, selected, train, test, freq_counts):
    """Score once, then reuse those predictions for all diagnostics."""
    x_test, y_test = test.drop(columns=TARGET), test[TARGET]
    predictions = pipeline.predict(x_test)
    assert np.isfinite(predictions).all()
    mean = train[TARGET].mean()
    baseline = mean, root_mean_squared_error(y_test, np.full(len(y_test), mean))
    final = {
        **selected, "run_id": "FINAL",
        "test_rmse": root_mean_squared_error(y_test, predictions),
        "test_mae": mean_absolute_error(y_test, predictions),
        "test_r2": r2_score(y_test, predictions),
        "notes": f"Selected {selected['run_id']} on training-only evidence. Refit on full Part A train.",
    }
    reduction = 100 * (1 - final["test_rmse"] / baseline[1])

    residuals = test[["city", "distance_km"]].assign(residual=y_test - predictions)
    bins = pd.cut(residuals["distance_km"], bins=DISTANCE_BINS, labels=DISTANCE_LABELS)
    residuals["distance_band"] = bins.astype("string").fillna("distance missing")
    cities = segment_errors(residuals, "city")
    distances = segment_errors(residuals, "distance_band")
    assert cities["orders"].sum() == distances["orders"].sum() == len(test)
    assert distances.loc["distance missing", "orders"] == test["distance_km"].isna().sum()

    joblib.dump(pipeline, MODEL_PATH, compress=3)
    size = MODEL_PATH.stat().st_size
    assert size < 25_000_000, f"ETA model exceeds 25 MB: {size} bytes"
    loaded = joblib.load(MODEL_PATH)
    first = loaded.steps[0][1]
    assert isinstance(first, FunctionTransformer) and first.func is build_features
    assert first.kw_args["freq_counts"] == freq_counts
    np.testing.assert_allclose(loaded.predict(x_test.iloc[:5]), predictions[:5], rtol=0, atol=1e-9)
    artifact = size, sha256(MODEL_PATH.read_bytes()).hexdigest()
    return baseline, final, reduction, residuals["residual"], cities, distances, artifact


def segment_errors(residuals, group):
    return residuals.groupby(group)["residual"].agg(
        orders="size", rmse=lambda values: np.sqrt(np.mean(values ** 2)), residual_sd="std",
    )
