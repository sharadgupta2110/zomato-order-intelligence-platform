"""Explain the legitimate XGBoost model using raw log-odds SHAP values."""

import numpy as np
import shap
from xgboost import XGBClassifier

from src.cancel import TARGET, cancellation_candidate
from src.cancel_evaluation import fitted_cancel_features
from src.features import ORDER_INPUTS


ADDITIVITY_TOLERANCE = 1e-4


def explain_cancellations(pipeline, train, test, freq_counts):
    xgb = pipeline.named_steps["classifier"]
    same_model = isinstance(xgb, XGBClassifier)
    if not same_model:
        pipeline = cancellation_candidate("weighted_xgb", train[TARGET], freq_counts)
        pipeline.fit(train.loc[:, ORDER_INPUTS], train[TARGET])
        xgb = pipeline.named_steps["classifier"]

    matrix = fitted_cancel_features(pipeline, test)
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    explainer = shap.TreeExplainer(xgb, model_output="raw")
    explanation = explainer(matrix, check_additivity=False)
    values = np.asarray(explanation.values)
    base = np.broadcast_to(np.asarray(explanation.base_values), (len(matrix),))
    margins = xgb.predict(matrix, output_margin=True)
    probabilities = xgb.predict_proba(matrix)[:, 1]
    assert values.shape == matrix.shape and np.isfinite(values).all()

    importance = np.abs(values).mean(axis=0)
    global_top = [(names[i], importance[i]) for i in np.argsort(-importance, kind="stable")[:5]]
    # Break score ties by order ID and use the upper middle observed row.
    order = np.lexsort((test["order_id"].to_numpy(), probabilities))
    local = []
    for label, i in zip(("Highest", "Median", "Lowest"), (order[-1], order[len(order) // 2], order[0])):
        contribution = values[i]
        total = base[i] + contribution.sum(dtype=np.float64)
        np.testing.assert_allclose(total, margins[i], rtol=0, atol=ADDITIVITY_TOLERANCE)
        strongest = np.argsort(-np.abs(contribution), kind="stable")[:3]
        local.append({
            "risk": label, "order_id": int(test["order_id"].iloc[i]),
            "probability": float(probabilities[i]), "margin": float(margins[i]),
            "base": float(base[i]), "total": float(total), "error": float(abs(total - margins[i])),
            "top": [(names[j], float(contribution[j])) for j in strongest],
        })
    return same_model, global_top, local
