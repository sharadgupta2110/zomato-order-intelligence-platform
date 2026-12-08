"""ETA tree searches and the validation-only early-stopping experiment."""

import json

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from xgboost import XGBRegressor

from src.eta import SEED, TARGET, eta_cv, eta_pipeline, experiment_record


FOREST_GRID = {
    "regressor__n_estimators": [100, 160],
    "regressor__min_samples_leaf": [5, 10],
    "regressor__max_depth": [9, 15],
}
BOOST_GRID = {
    "regressor__n_estimators": [150, 250, 400],
    "regressor__max_depth": [2, 3, 4, 5],
    "regressor__learning_rate": [0.03, 0.05, 0.08, 0.1],
    "regressor__min_child_weight": [3, 8, 15],
    "regressor__subsample": [0.8, 1.0],
    "regressor__reg_lambda": [1.0, 5.0, 15.0],
}
FOREST_DEFAULTS = {"oob_score": True, "random_state": SEED, "n_jobs": 1}
BOOST_DEFAULTS = {
    "objective": "reg:squarederror", "eval_metric": "rmse",
    "tree_method": "hist", "random_state": SEED, "n_jobs": 1,
}


def record_search(search, name, defaults, prefix, train, fit, validation, data_version):
    """Log each CV configuration with a separate fit on the shared ETA split."""
    search.fit(train.drop(columns=TARGET), train[TARGET])
    records = []
    best_model = None
    results = search.cv_results_
    for index, params in enumerate(results["params"]):
        model = clone(search.estimator).set_params(**params)
        model.fit(fit.drop(columns=TARGET), fit[TARGET])
        predictions = model.predict(validation.drop(columns=TARGET))
        # Keep individual fold scores so the shared logger computes the same SD convention.
        scores = -np.array([results[f"split{fold}_test_score"][index] for fold in range(search.n_splits_)])
        records.append(experiment_record(
            f"{prefix}-{index + 1:03d}", name, data_version,
            {**defaults, **{key.removeprefix("regressor__"): value for key, value in params.items()}},
            scores, root_mean_squared_error(validation[TARGET], predictions),
            "Five-fold CV on Part A train. Validation fit on ETA 80% partition.",
        ))
        if index == search.best_index_:
            best_model = model
    return records, records[search.best_index_], best_model


def forest_diagnostics(model, validation):
    regressor = model.named_steps["regressor"]
    val_x = model[:-1].transform(validation.drop(columns=TARGET))
    val_y = validation[TARGET]
    permuted = permutation_importance(
        regressor, val_x, val_y, scoring="neg_root_mean_squared_error",
        n_repeats=10, random_state=SEED, n_jobs=1,
    )
    names = model.named_steps["preprocess"].get_feature_names_out()
    impurity = sorted(zip(names, regressor.feature_importances_), key=lambda pair: -pair[1])[:5]
    permutation = sorted(
        zip(names, permuted.importances_mean, permuted.importances_std), key=lambda row: -row[1]
    )[:5]
    return regressor.oob_score_, regressor.score(val_x, val_y), impurity, permutation


def early_stopping_trial(selected, fit, validation, freq_counts):
    """Fit the pipeline prefix on the 80% partition and transform both XGB inputs."""
    params = json.loads(selected["params_json"])
    params.update(n_estimators=800, early_stopping_rounds=30)
    pipeline = eta_pipeline(XGBRegressor(**params), freq_counts, drop_first=False)
    preprocessing = pipeline[:-1]
    x_fit = preprocessing.fit_transform(fit.drop(columns=TARGET), fit[TARGET])
    x_val = preprocessing.transform(validation.drop(columns=TARGET))
    regressor = pipeline.named_steps["regressor"]
    regressor.fit(x_fit, fit[TARGET], eval_set=[(x_val, validation[TARGET])], verbose=False)
    best_iteration = regressor.best_iteration
    record = experiment_record(
        "XGB-EARLY", selected["model"], selected["data_version"], params, None,
        root_mean_squared_error(validation[TARGET], regressor.predict(x_val)),
        f"Validation-only diagnostic initialized from {selected['run_id']}. "
        f"Best iteration {best_iteration} (zero-based). Excluded from final selection.",
    )
    return record, best_iteration


def run_tree_experiments(train, fit, validation, freq_counts, data_version):
    common = dict(cv=eta_cv(), scoring="neg_root_mean_squared_error", refit=False, error_score="raise")
    forest = GridSearchCV(
        eta_pipeline(RandomForestRegressor(**FOREST_DEFAULTS), freq_counts, drop_first=False),
        FOREST_GRID, **common,
    )
    xgb = RandomizedSearchCV(
        eta_pipeline(XGBRegressor(**BOOST_DEFAULTS), freq_counts, drop_first=False),
        BOOST_GRID, n_iter=20, random_state=SEED, **common,
    )
    forest_rows, best_forest, forest_model = record_search(
        forest, "RandomForest", FOREST_DEFAULTS, "RF", train, fit, validation, data_version
    )
    diagnostics = forest_diagnostics(forest_model, validation)
    xgb_rows, best_xgb, _ = record_search(
        xgb, "XGBoost", BOOST_DEFAULTS, "XGB", train, fit, validation, data_version
    )
    early, iteration = early_stopping_trial(best_xgb, fit, validation, freq_counts)
    return forest_rows + xgb_rows + [early], best_forest, best_xgb, diagnostics, iteration
