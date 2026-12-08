"""Run the Day 3 ETA baseline and training-only regression experiments."""

from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error
from threadpoolctl import threadpool_limits

from src.eta import LOG_COLUMNS, TARGET, linear_design, run_eta_experiments
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, ORDER_INPUTS, build_features


TRAIN_PATH = Path("data/train.csv")
REPORT = Path("reports/partB_eta_model.md")
EXPERIMENT_LOG = Path("experiments/experiment_log.csv")


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in [headers, ["---"] * len(headers), *rows])


def coefficient_sections(linear, lasso):
    preprocess = linear.named_steps["preprocess"]
    encoder = preprocess.named_transformers_["categorical"].named_steps["encode"]
    scaler = preprocess.named_transformers_["numeric"].named_steps["scale"]
    baselines = dict(zip(CATEGORICAL_FEATURES, (cats[0] for cats in encoder.categories_)))
    comparisons = {
        f"{feature}_{value}": f"{value} versus {baseline}"
        for feature, categories, baseline in zip(CATEGORICAL_FEATURES, encoder.categories_, baselines.values())
        for value in categories[1:]
    }
    scales = dict(zip(NUMERIC_FEATURES, scaler.scale_))
    coefficients = pd.Series(linear.named_steps["regressor"].coef_, index=preprocess.get_feature_names_out())
    strongest = coefficients.abs().nlargest(3).index
    terms = []
    for feature in strongest:
        coefficient = coefficients[feature]
        if feature in scales:
            meaning = f"{coefficient:+.4f} min per training standard deviation ({scales[feature]:.4f} input units)"
        else:
            meaning = f"{coefficient:+.4f} min for {comparisons[feature]}"
        terms.append((f"`{feature}`", f"{coefficient:+.4f}", meaning))

    lasso_names = lasso.named_steps["preprocess"].get_feature_names_out()
    zero_mask = lasso.named_steps["regressor"].coef_ == 0
    zeros = ", ".join(f"`{feature}`" for feature in lasso_names[zero_mask]) or "None"
    return [
        "## Linear coefficients and Lasso feature selection",
        table(("Feature", "Coefficient (min)", "Change in prediction with other inputs held fixed"), terms),
        table(("Categorical feature", "Dropped baseline"), list(baselines.items())),
        table(("Result", "Explanation"), [
            ("Interpreting units", "Numeric coefficients use standard deviations because the inputs are scaled. Each dummy compares its category with the dropped baseline. Coefficients describe the fitted model, and correlated or derived inputs can limit their interpretation."),
            ("Exact Lasso zeros", f"{zero_mask.sum()} of {len(zero_mask)} coefficients. {zeros}."),
            ("Why Lasso selects features", "Lasso adds an absolute-value (L1) penalty whose corner at zero can set a coefficient exactly to zero. Ridge uses a smooth squared (L2) penalty that generally shrinks coefficients without selecting features this way. A zeroed dummy gives its category the same fitted contribution as its baseline."),
        ]),
    ]


def write_report(records, selected, linear, lasso, dimensions, rank, baseline, data_version):
    mean, test_rmse = baseline
    fit_count, val_count = dimensions
    score_headers = ("Run", "Model", "Parameters", "Mean CV RMSE", "CV RMSE SD", "Validation RMSE")

    def score_row(row):
        parameters = json.loads(row["params_json"])
        display = ", ".join(f"{key}={value}" for key, value in parameters.items())
        return (
            row["run_id"], row["model"], display or "Defaults",
            f"{row['cv_rmse_mean']:.6f}", f"{row['cv_rmse_std']:.6f}", f"{row['val_rmse']:.6f}",
        )

    report = [
        "# Part B Stage 1 delivery-time regression",
        "## Problem and baseline",
        table(("Item", "Definition or measured result"), [
            ("Business goal", "Give customers an estimated delivery duration when they place an order."),
            ("Regression target", "`delivery_time_min`, a continuous duration in minutes."),
            ("RMSE", "Take the square root of the average squared prediction error. The result is in minutes and gives larger misses more weight."),
            ("Mean baseline", f"Predict the training mean of **{mean:.6f} minutes** for every order."),
            ("Baseline test RMSE", f"**{test_rmse:.6f} minutes**, reported for future comparison."),
            ("Success criterion", f"The final test RMSE must be at least 30% lower, at most **{0.7 * test_rmse:.6f} minutes**. Final-model performance is pending."),
        ]),
        "## Features and preprocessing",
        table(("Step", "How it works"), [
            ("Order-time inputs", ", ".join(f"`{name}`" for name in ORDER_INPUTS)),
            ("Restaurant lookup", "Left join by restaurant ID for cuisine, historical rating, average prep time and price tier. This assumes the catalogue is available at prediction time."),
            ("Clock features", "Extract local order hour. Mark 19–21 inclusive as peak. Use sine and cosine so consecutive hours remain close across midnight."),
            ("Restaurant frequency", "Count orders per restaurant once over the full original training split, as allowed by the brief because the lookup uses no target. Store the dictionary in FunctionTransformer. A restaurant absent from the lookup receives zero."),
            ("Interaction", "Multiply distance by an indicator for rain or heavy rain. Missing inputs leave the interaction missing."),
            ("Distance band", "Short is ≤3 km, medium is >3 to 7 km, and long is >7 km. These fixed boundaries use no fitted statistics."),
            ("Pipeline", "Use the same build_features function each time. Fit median imputation and standard scaling for numeric inputs, and mode imputation and one-hot encoding for categorical inputs, inside each fit. Drop the first category and ignore unfamiliar categories."),
            ("Serving assumption", "The API will need the same restaurant catalogue and order-time inputs. A missing restaurant lookup produces missing catalogue features for the fitted imputers to fill."),
        ]),
        "## Leakage register",
        table(("Original column or derived field", "Decision and reason"), [
            ("`order_id`", "Exclude. Identifier used to track rows."),
            ("`customer_id`", "Exclude. Raw customer identifier can encourage memorization."),
            ("`restaurant_id`", "Exclude the raw ID. Use it as the catalogue join key and training-frequency lookup key."),
            ("`order_ts`", "Exclude raw timestamp after extracting hour, peak and cyclical features."),
            ("`prep_time_min`", "Exclude. The current order's actual preparation time is unknown at checkout. Historical restaurant average prep time is available from the catalogue."),
            ("`rider_load`", "Exclude. Load for the assigned rider is unavailable at checkout before rider assignment."),
            ("`delivery_time_min`", "Exclude from features. This is the observed target."),
            ("`cancelled`", "Exclude. The cancellation outcome becomes known after placement."),
            ("`refund_issued`", "Exclude. The refund decision follows the order outcome."),
            ("`is_value_outlier` (derived in Part A)", "Exclude. The available order value already describes basket size directly."),
        ]),
        "## Validation protocol and rank",
        table(("Check", "Protocol or result"), [
            ("Training version", f"`{data_version}` is the SHA-256 of `data/train.csv`."),
            ("Five-fold CV", "Shuffle with seed 42, use the same folds on the full Part A training split for each configuration, and select each family’s lowest mean CV RMSE. Report the population standard deviation across fold scores."),
            ("Fixed validation split", f"Split Part A training once with test_size=0.2 and seed 42. Refit each configuration on {fit_count:,} orders and score on {val_count:,} orders."),
            ("How to read the scores", "The ETA validation orders also participate in full-training cross-validation. The two measures are complementary checks on the training data. Final generalization will be measured on the separate Part A test set."),
            ("Design rank with intercept", f"**{rank[0]} of {rank[1]} columns**, full rank. Dropping a reference category removes the exact redundancy between a complete set of dummies and the intercept."),
        ]),
        "## Selected by mean cross-validation RMSE",
        table(score_headers, [score_row(row) for row in selected.values()]),
        "## KNN grid",
        table(score_headers, [score_row(row) for row in records if row["model"] == "KNN"]),
        "## Regularisation grids",
        table(("Grid", "Method"), [
            ("Ridge and Lasso", "Eight alpha values spaced logarithmically from 0.0001 to 10."),
            ("ElasticNet", "The same eight alpha values crossed with L1 ratios 0.2, 0.5 and 0.8."),
        ]),
        table(score_headers, [score_row(row) for row in records if row["model"] in ("Ridge", "Lasso", "ElasticNet")]),
        *coefficient_sections(linear, lasso),
    ]
    REPORT.write_text("\n\n".join(report) + "\n", encoding="utf-8")


def main():
    train = pd.read_csv(TRAIN_PATH)
    data_version = sha256(TRAIN_PATH.read_bytes()).hexdigest()
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    with threadpool_limits(limits=1):
        records, selected, linear, lasso, dimensions = run_eta_experiments(train, freq_counts, data_version)
        rank = linear_design(linear, train)

    # A request-shaped row uses exactly the same computation as a training row.
    pd.testing.assert_frame_equal(
        build_features(train.iloc[:1], freq_counts),
        build_features(train.iloc[:1].loc[:, ORDER_INPUTS], freq_counts),
    )
    unknown = train.iloc[:1].loc[:, ORDER_INPUTS].assign(restaurant_id=-1)
    assert build_features(unknown, freq_counts)["restaurant_frequency"].iat[0] == 0
    log = pd.DataFrame.from_records(records, columns=LOG_COLUMNS)
    assert log["run_id"].is_unique and len(log) >= 12
    assert log[["test_rmse", "test_mae", "test_r2"]].eq("").all().all()
    assert np.isfinite(log[["cv_rmse_mean", "cv_rmse_std", "val_rmse"]]).all().all()

    # Only the baseline reads held-out outcomes, after all candidate work.
    mean = train[TARGET].mean()
    test_target = pd.read_csv("data/test.csv", usecols=[TARGET])[TARGET]
    baseline = mean, root_mean_squared_error(test_target, np.full(len(test_target), mean))
    log.to_csv(EXPERIMENT_LOG, index=False, lineterminator="\n")
    write_report(records, selected, linear, lasso, dimensions, rank, baseline, data_version)

    print(f"ETA baseline test RMSE {baseline[1]:.6f} min. Linear rank {rank[0]}/{rank[1]}. "
          f"Logged {len(log)} candidate runs. All assertions passed.")
    print(f"ETA fit/validation rows {dimensions[0]}/{dimensions[1]}. Training SHA-256 {data_version}.")
    print("Best mean CV RMSE (min): " + ", ".join(
        f"{name} {row['cv_rmse_mean']:.6f}" for name, row in selected.items()
    ) + ".")


if __name__ == "__main__":
    main()
