"""ETA pipelines, fixed validation protocol and experiment records."""

import json

import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features


TARGET = "delivery_time_min"
SEED = 42
ALPHAS = tuple(float(f"{alpha:.8g}") for alpha in np.logspace(-4, 1, 8))
L1_RATIOS = (0.2, 0.5, 0.8)
LOG_COLUMNS = [
    "run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std",
    "val_rmse", "test_rmse", "test_mae", "test_r2", "notes",
]


def eta_pipeline(estimator, freq_counts, *, drop_first=True):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(
            drop="first" if drop_first else None, handle_unknown="ignore", sparse_output=False
        )),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ], verbose_feature_names_out=False)
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("preprocess", preprocess),
        ("regressor", estimator),
    ])


def candidate_specs():
    """Yield every configuration in the exhaustive sweeps."""
    yield "LinearRegression", LinearRegression, {}
    for k in range(3, 32, 2):
        yield "KNN", KNeighborsRegressor, {"n_neighbors": k}
    for alpha in ALPHAS:
        yield "Ridge", Ridge, {"alpha": alpha}
        yield "Lasso", Lasso, {"alpha": alpha, "max_iter": 20_000, "tol": 1e-6}
        for ratio in L1_RATIOS:
            yield "ElasticNet", ElasticNet, {
                "alpha": alpha, "l1_ratio": ratio, "max_iter": 20_000, "tol": 1e-6,
            }


def eta_cv():
    return KFold(n_splits=5, shuffle=True, random_state=SEED)


def experiment_record(run_id, model, data_version, params, scores, val_rmse, notes):
    return {
        "run_id": run_id, "model": model, "data_version": data_version,
        "params_json": json.dumps(params, sort_keys=True),
        "cv_rmse_mean": scores.mean() if scores is not None else None,
        "cv_rmse_std": scores.std() if scores is not None else None,
        "val_rmse": val_rmse, "test_rmse": "", "test_mae": "", "test_r2": "", "notes": notes,
    }


def run_eta_experiments(train, fit, validation, freq_counts, data_version):
    """Score every configuration on the same training folds and validation split."""
    cv = eta_cv()
    x_train, y_train = train.drop(columns=TARGET), train[TARGET]
    x_fit, y_fit = fit.drop(columns=TARGET), fit[TARGET]
    x_val, y_val = validation.drop(columns=TARGET), validation[TARGET]
    records = []
    for number, (model, constructor, params) in enumerate(candidate_specs(), start=1):
        pipeline = eta_pipeline(constructor(**params), freq_counts)
        scores = -cross_val_score(
            pipeline, x_train, y_train, cv=cv, scoring="neg_root_mean_squared_error",
            error_score="raise",
        )
        validation_model = clone(pipeline).fit(x_fit, y_fit)
        records.append(experiment_record(
            f"ETA-{number:03d}", model, data_version, params, scores,
            root_mean_squared_error(y_val, validation_model.predict(x_val)),
            "Five-fold CV on Part A train. Validation fit on ETA 80% partition.",
        ))

    selected = {
        name: min((row for row in records if row["model"] == name), key=lambda row: row["cv_rmse_mean"])
        for name in ("LinearRegression", "KNN", "Ridge", "Lasso", "ElasticNet")
    }
    linear = eta_pipeline(LinearRegression(), freq_counts).fit(x_train, y_train)
    lasso = eta_pipeline(Lasso(**json.loads(selected["Lasso"]["params_json"])), freq_counts)
    lasso.fit(x_train, y_train)
    return records, selected, linear, lasso


def linear_design(linear, train):
    """Check independence of all design columns, including the intercept."""
    design = linear[:-1].transform(train.drop(columns=TARGET))
    with_intercept = np.column_stack([np.ones(len(design)), design])
    rank = np.linalg.matrix_rank(with_intercept)
    columns = with_intercept.shape[1]
    assert rank == columns, f"Linear design rank {rank} differs from column count {columns}"
    return rank, columns
