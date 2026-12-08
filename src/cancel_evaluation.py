"""Training OOF threshold selection, held-out scoring and artifact validation."""

from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import FunctionTransformer

from src.cancel import SEED, TARGET, cancellation_candidate
from src.features import ORDER_INPUTS, build_features


MODEL_PATH = Path("models/cancel_pipeline.joblib")
THRESHOLD_PATH = Path("models/cancel_threshold.json")
SWEEP_PATH = Path("experiments/cancel_cost_sweep.csv")
FALSE_NEGATIVE_COST = 120
FALSE_POSITIVE_COST = 15


def risk_flags(probabilities, threshold):
    return (np.asarray(probabilities) >= threshold).astype(int)


def score_threshold(actual, probabilities, threshold):
    """Use the same threshold and cost definition for OOF and test evaluation."""
    flags = risk_flags(probabilities, threshold)
    positive = np.asarray(actual) == 1
    tn = int(np.sum((flags == 0) & ~positive))
    fp = int(np.sum((flags == 1) & ~positive))
    fn = int(np.sum((flags == 0) & positive))
    tp = int(np.sum((flags == 1) & positive))
    return {
        "threshold": threshold, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "cost_per_1000_inr": (FALSE_NEGATIVE_COST * fn + FALSE_POSITIVE_COST * fp) / len(positive) * 1000,
    }


def train_threshold_model(train, selected, freq_counts, folds, data_version):
    """Select the threshold before final refitting or accessing held-out inputs."""
    x, y = train.loc[:, ORDER_INPUTS], train[TARGET]
    pipeline = cancellation_candidate(selected.run_id, y, freq_counts)
    probabilities = cross_val_predict(pipeline, x, y, cv=folds, method="predict_proba")[:, 1]
    assert len(probabilities) == len(train) and np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    sweep = pd.DataFrame([score_threshold(y, probabilities, i / 100) for i in range(5, 96)])
    assert len(sweep) == 91 and sweep["threshold"].is_unique
    assert sweep[["tn", "fp", "fn", "tp"]].sum(axis=1).eq(len(train)).all()
    # In the ascending sweep, idxmin takes the first, lowest threshold on ties.
    best = sweep.loc[sweep["cost_per_1000_inr"].idxmin()]
    config = {
        "threshold": float(best["threshold"]), "run_id": selected.run_id, "model": selected.model,
        "data_version": data_version, "cv_seed": SEED, "folds": len(folds),
        "training_orders": len(train), "false_negative_cost_inr": FALSE_NEGATIVE_COST,
        "false_positive_cost_inr": FALSE_POSITIVE_COST,
        "oof_cost_per_1000_inr": float(best["cost_per_1000_inr"]),
        "flag_rule": "probability >= threshold", "tie_break": "lowest threshold",
    }
    return pipeline.fit(x, y), config, sweep


def evaluate_cancel(pipeline, test, threshold):
    x, y = test.loc[:, ORDER_INPUTS], test[TARGET]
    probabilities = pipeline.predict_proba(x)[:, 1]
    assert np.isfinite(probabilities).all()
    return (
        probabilities, (score_threshold(y, probabilities, 0.5), score_threshold(y, probabilities, threshold)),
        average_precision_score(y, probabilities), roc_auc_score(y, probabilities),
    )


def fitted_cancel_features(pipeline, orders):
    """Transform with the saved feature and preprocessing steps, skipping any sampler."""
    return pipeline[:2].transform(orders.loc[:, ORDER_INPUTS])


def save_and_verify_cancel(pipeline, config, sweep, test, probabilities, freq_counts):
    sweep.to_csv(SWEEP_PATH, index=False, lineterminator="\n")
    THRESHOLD_PATH.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    joblib.dump(pipeline, MODEL_PATH, compress=3)
    size = MODEL_PATH.stat().st_size
    assert size < 25_000_000
    reloaded = joblib.load(MODEL_PATH)
    first = reloaded.steps[0][1]
    assert isinstance(first, FunctionTransformer) and first.func is build_features
    assert first.kw_args == {"freq_counts": freq_counts}
    assert reloaded.named_steps["preprocess"].transformers_
    saved_config = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    assert saved_config == config
    inputs = test.loc[:, ORDER_INPUTS]
    eligible = np.flatnonzero(inputs.notna().all(axis=1).to_numpy())[:5]
    assert len(eligible) == 5
    scores = reloaded.predict_proba(inputs.iloc[eligible])[:, 1]
    np.testing.assert_allclose(scores, probabilities[eligible], rtol=0, atol=1e-9)
    np.testing.assert_array_equal(
        risk_flags(scores, saved_config["threshold"]),
        risk_flags(probabilities[eligible], config["threshold"]),
    )
    # A known probability between the two thresholds detects an accidental fixed 0.5 rule.
    threshold = saved_config["threshold"]
    edge = np.array([threshold])
    assert risk_flags(edge, threshold)[0] == 1
    if threshold != 0.5:
        midpoint = np.array([(threshold + 0.5) / 2])
        assert risk_flags(midpoint, threshold)[0] != risk_flags(midpoint, 0.5)[0]
    matrix = fitted_cancel_features(reloaded, test.iloc[eligible])
    np.testing.assert_allclose(
        reloaded.named_steps["classifier"].predict_proba(matrix)[:, 1], scores,
        rtol=0, atol=1e-9,
    )
    return {
        path.name: (path.stat().st_size, sha256(path.read_bytes()).hexdigest())
        for path in (MODEL_PATH, THRESHOLD_PATH)
    }
