"""Cancellation pipelines and training-only comparison protocol."""

import json

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, make_scorer,
    precision_score, recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.eta import eta_pipeline
from src.features import NUMERIC_FEATURES, ORDER_INPUTS, build_features


TARGET = "cancelled"
SEED = 42
LEAKED_COLUMNS = ["refund_issued", "delivery_time_min"]
SCORING = {
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
}


def cancel_folds(y_train):
    """Rebuild the same positional folds from the original ordered train CSV."""
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return list(splitter.split(np.zeros(len(y_train)), y_train))


def cancellation_pipeline(classifier, freq_counts, *, tree=False, sampler=None):
    """Reuse the ETA preprocessing prefix with a classification estimator."""
    preprocessing = eta_pipeline(classifier, freq_counts, drop_first=not tree).steps[:-1]
    if sampler is None:
        return Pipeline([*preprocessing, ("classifier", classifier)])
    return ImbalancedPipeline([*preprocessing, ("sampler", sampler), ("classifier", classifier)])


def candidate_specs(y_train):
    """Declare the five approaches so later work can reconstruct the winner."""
    weight = float(y_train.eq(0).sum() / y_train.eq(1).sum())
    yield "logistic", "Logistic Regression", LogisticRegression, {}, {}
    yield "weighted_logistic", "Weighted Logistic Regression", LogisticRegression, {"class_weight": "balanced"}, {}
    yield "smote_logistic", "SMOTE Logistic Regression", LogisticRegression, {}, {"random_state": SEED, "k_neighbors": 5}
    yield "weighted_forest", "Weighted Random Forest", RandomForestClassifier, {
        "n_estimators": 160, "min_samples_leaf": 8, "class_weight": "balanced",
        "random_state": SEED, "n_jobs": 1,
    }, {}
    yield "weighted_xgb", "Weighted XGBoost", XGBClassifier, {
        "n_estimators": 150, "max_depth": 3, "learning_rate": 0.05, "min_child_weight": 5,
        "scale_pos_weight": weight, "tree_method": "hist", "eval_metric": "logloss",
        "random_state": SEED, "n_jobs": 1,
    }, {}


def compare_candidates(train, freq_counts, folds):
    x, y = train.loc[:, ORDER_INPUTS], train[TARGET]
    rows = []
    for run_id, name, _, params, sampler_params in candidate_specs(y):
        model = cancellation_candidate(run_id, y, freq_counts)
        assert model.steps[0][1].func is build_features
        result = cross_validate(model, x, y, cv=folds, scoring=SCORING, error_score="raise")
        rows.append({
            "run_id": run_id, "model": name,
            "params_json": json.dumps({"classifier": params, "smote": sampler_params}, sort_keys=True),
            **{metric: result[f"test_{metric}"].mean() for metric in SCORING},
            "pr_auc_sd": result["test_pr_auc"].std(),
        })
    return pd.DataFrame(rows)


def cancellation_candidate(run_id, y_train, freq_counts):
    """Reconstruct a Phase 1 candidate from its stable experiment ID."""
    specs = {spec[0]: spec[2:] for spec in candidate_specs(y_train)}
    constructor, params, sampler_params = specs[run_id]
    return cancellation_pipeline(
        constructor(**params), freq_counts,
        tree=constructor is not LogisticRegression,
        sampler=SMOTE(**sampler_params) if sampler_params else None,
    )


def build_leaked_features(df, freq_counts):
    """Append post-order outcomes for the explicitly invalid audit model."""
    return build_features(df, freq_counts).join(df[LEAKED_COLUMNS])


def leakage_pipeline(freq_counts):
    pipeline = cancellation_pipeline(LogisticRegression(), freq_counts)
    preprocess = pipeline.named_steps["preprocess"]
    numeric, categorical = preprocess.transformers
    pipeline.set_params(
        features__func=build_leaked_features,
        preprocess__transformers=[
            (numeric[0], numeric[1], [*NUMERIC_FEATURES, *LEAKED_COLUMNS]), categorical,
        ],
    )
    return pipeline


def logistic_metrics(y, probabilities):
    labels = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, labels, labels=[0, 1]).ravel()
    manual = (
        tp / (tp + fp) if tp + fp else 0,
        tp / (tp + fn) if tp + fn else 0,
        2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
    )
    library = (
        precision_score(y, labels, zero_division=0),
        recall_score(y, labels, zero_division=0),
        f1_score(y, labels, zero_division=0),
    )
    np.testing.assert_allclose(manual, library, atol=1e-12, rtol=0)
    return (tn, fp, fn, tp), library, labels


def train_decision_trees(train, freq_counts, folds):
    """Choose pruning on training AP and fit both trees before test reporting."""
    x, y = train.loc[:, ORDER_INPUTS], train[TARGET]
    rows = []
    for depth in (2, 3, 4):
        for leaf_size in (25, 75, 150):
            params = {"criterion": "gini", "max_depth": depth, "min_samples_leaf": leaf_size, "random_state": SEED}
            pipe = cancellation_pipeline(DecisionTreeClassifier(**params), freq_counts, tree=True)
            scores = cross_validate(pipe, x, y, cv=folds, scoring={"pr_auc": "average_precision"},
                                    error_score="raise")["test_pr_auc"]
            rows.append({
                "run_id": f"tree_d{depth}_leaf{leaf_size}", "model": "Pruned Decision Tree",
                "params_json": json.dumps(params, sort_keys=True),
                "pr_auc": scores.mean(), "pr_auc_sd": scores.std(),
            })
    winner = max(rows, key=lambda row: row["pr_auc"])
    full = cancellation_pipeline(
        DecisionTreeClassifier(criterion="gini", random_state=SEED), freq_counts, tree=True
    ).fit(x, y)
    pruned = cancellation_pipeline(
        DecisionTreeClassifier(**json.loads(winner["params_json"])), freq_counts, tree=True
    ).fit(x, y)
    manual = 1 - np.square(y.value_counts(normalize=True)).sum()
    roots = [model.named_steps["classifier"].tree_.impurity[0] for model in (full, pruned)]
    np.testing.assert_allclose(roots, manual, atol=1e-9, rtol=0)
    return pd.DataFrame(rows), winner, full, pruned, manual, roots


def tree_ap(model, train, test):
    return tuple(
        average_precision_score(data[TARGET], model.predict_proba(data.loc[:, ORDER_INPUTS])[:, 1])
        for data in (train, test)
    )


def pruned_rules(model):
    columns = model.named_steps["preprocess"].get_feature_names_out().tolist()
    return export_text(model.named_steps["classifier"], feature_names=columns, max_depth=4, decimals=3)
