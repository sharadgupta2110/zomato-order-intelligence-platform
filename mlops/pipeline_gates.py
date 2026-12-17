"""Check saved release candidates without fitting or selecting models."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error

from src.features import ORDER_INPUTS


def data_gate(train, eta, cancel, minimum):
    errors = []
    target = train["cancelled"]
    share = target.value_counts(normalize=True).min()
    if set(target.unique()) != {0, 1}:
        errors.append("cancelled must contain both 0 and 1 only")
    elif share < minimum:
        errors.append(f"minority {share:.4%} below {minimum:g}")

    for name, pipeline, expected in [("ETA", eta, 29), ("cancel", cancel, 34)]:
        matrix = pipeline[:-1].transform(train.loc[:, ORDER_INPUTS])
        if matrix.shape[1] != expected:
            errors.append(f"{name} features={matrix.shape[1]}, expected {expected}")
        if not np.isfinite(matrix).all():
            errors.append(f"{name} missing or infinite values after imputation")
        names = pipeline.named_steps["preprocess"].get_feature_names_out()
        constants = names[np.ptp(matrix, axis=0) == 0]
        if constants.size:
            errors.append(f"{name} constant features: {', '.join(constants)}")
    return errors, f"29 ETA and 34 cancel features finite and varying, binary minority={share:.4%} (minimum={minimum:.2%})"


def model_gate(train, test, minutes, probabilities):
    errors = []
    actual = test["delivery_time_min"]
    baseline = root_mean_squared_error(actual, np.full(len(test), train["delivery_time_min"].mean()))
    final = root_mean_squared_error(actual, minutes)
    if baseline <= 0 or final > 0.70 * baseline:
        errors.append(f"ETA RMSE {final:.6f} fails 30% reduction from {baseline:.6f}")
    required = 2 * test["cancelled"].mean()
    if not np.isfinite(probabilities).all():
        errors.append("cancellation probabilities contain NaN or infinity")
        return errors, ""
    score = average_precision_score(test["cancelled"], probabilities)
    if not np.isfinite(score) or score < required:
        errors.append(f"PR-AUC {score:.6f} below {required:.6f}")
    return errors, (f"ETA baseline RMSE={baseline:.6f}, final={final:.6f}, "
                    f"PR-AUC={score:.6f} (minimum={required:.6f}), finite probabilities")


def output_gate(minutes, probabilities):
    threshold = json.loads(Path("models/cancel_threshold.json").read_text(encoding="utf-8"))["threshold"]
    errors = []
    if not 0 <= threshold <= 1 or not np.isfinite(probabilities).all():
        errors.append("invalid threshold or probabilities")
    labels = (probabilities >= threshold).astype(int)
    if not np.isin(labels, [0, 1]).all():
        errors.append("non-binary cancellation labels")
    if not np.isfinite(minutes).all() or not (minutes > 0).all():
        errors.append("non-positive or non-finite ETA")
    return errors, f"{len(labels)} binary labels at threshold={threshold}, minimum ETA={minutes.min():.6f}"


def check(name, gate, *args):
    try:
        errors, summary = gate(*args)
    except Exception as exc:
        errors = [str(exc)]
    if errors:
        print(f"FAIL {name}: {', '.join(errors)}")
        return False
    print(f"PASS {name}: {summary}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--min-minority-share", type=float, default=0.05)
    args = parser.parse_args()
    if not 0 <= args.min_minority_share <= 0.5:
        parser.error("minimum minority share must be between 0 and 0.5")

    train = pd.read_csv(args.train)
    test = pd.read_csv("data/test.csv")
    eta = joblib.load("models/eta_pipeline.joblib")
    cancel = joblib.load("models/cancel_pipeline.joblib")
    data_ok = check("data", data_gate, train, eta, cancel, args.min_minority_share)
    inputs = test.loc[:, ORDER_INPUTS]
    minutes = eta.predict(inputs)
    probabilities = cancel.predict_proba(inputs)[:, 1]
    model_ok = check("model", model_gate, train, test, minutes, probabilities)
    output_ok = check("output", output_gate, minutes, probabilities)
    return 0 if data_ok and model_ok and output_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
