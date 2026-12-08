"""Reproduce the complete ETA regression stage and its saved pipeline."""

from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error
from threadpoolctl import threadpool_limits

from src.eta import LOG_COLUMNS, TARGET, linear_design, run_eta_experiments
from src.eta_evaluation import MIN_REDUCTION, evaluate_eta, refit_eta
from src.eta_trees import run_tree_experiments
from src.features import (
    CATEGORICAL_FEATURES, NUMERIC_FEATURES, ORDER_INPUTS, build_features, eta_validation_split,
)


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


def write_report(records, selected, linear, lasso, dimensions, rank, evaluation, data_version,
                 diagnostics, iteration):
    baseline, final, reduction, residuals, cities, distances, artifact = evaluation
    mean, test_rmse = baseline
    fit_count, val_count = dimensions
    score_headers = ("Run", "Model", "Parameters", "Mean CV RMSE", "CV RMSE SD", "Validation RMSE")

    def score_row(row):
        parameters = json.loads(row["params_json"])
        display = ", ".join(f"{key}={value}" for key, value in parameters.items())
        return (
            row["run_id"], row["model"], display or "Defaults",
            "—" if row["cv_rmse_mean"] is None else f"{row['cv_rmse_mean']:.6f}",
            "—" if row["cv_rmse_std"] is None else f"{row['cv_rmse_std']:.6f}",
            f"{row['val_rmse']:.6f}",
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
            ("Success criterion", f"The final test RMSE must be at least 30% lower, at most **{0.7 * test_rmse:.6f} minutes**."),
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
            ("How to read the scores", "The ETA validation orders also participate in full-training cross-validation. These two measures share data. The held-out Part A test set supplies the final generalization estimate."),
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
        "## Tree search results",
        table(("Search", "Protocol"), [
            ("Random forest", "Exhaustive grid over 100 or 160 trees, maximum depth 9 or 15, and minimum leaf size 5 or 10."),
            ("XGBoost", "Seed 42 randomized search of 20 configurations without replacement over tree count, depth, learning rate, minimum child weight, row subsampling, and L2 penalty."),
            ("Validation-only early stopping", f"Start from the XGBoost CV winner's settings, allow up to 800 trees, and stop after 30 rounds without improvement. Best iteration **{iteration}** (zero-based, {iteration + 1} trees). The same validation set guides stopping and measures its diagnostic RMSE, so this row is excluded from final selection."),
        ]),
        table(score_headers, [score_row(row) for row in records if row["model"] in ("RandomForest", "XGBoost")]),
        *forest_sections(selected["RandomForest"], diagnostics),
        *final_sections(final, reduction, residuals, cities, distances, artifact),
    ]
    REPORT.write_text("\n\n".join(report) + "\n", encoding="utf-8")


def forest_sections(selected, diagnostics):
    oob, validation, impurity, permutation = diagnostics
    return [
        "## Random forest diagnostics",
        table(("Run", "Out-of-bag R²", "ETA validation R²"), [
            (selected["run_id"], f"{oob:.6f}", f"{validation:.6f}"),
        ]),
        table(("Feature", "Impurity importance"), [(name, f"{value:.6f}") for name, value in impurity]),
        table(("Feature", "Mean validation RMSE increase (min)", "Permutation SD"), [
            (name, f"{mean:.6f}", f"{std:.6f}") for name, mean, std in permutation
        ]),
        "Out-of-bag predictions use trees that skipped a training order when drawing their bootstrap samples. "
        "Impurity scores reward split gains during fitting and can favour variables with many split points, "
        "while validation permutation measures how much predictions suffer when a transformed column is shuffled "
        "and can assign less importance to predictors that have correlated substitutes.",
    ]


def final_sections(final, reduction, residuals, cities, distances, artifact):
    size, digest = artifact
    goal = "Met" if reduction >= MIN_REDUCTION else "Missed"
    ordered = distances.loc[["short", "medium", "long", "distance missing"]]
    spread = ordered.iloc[:3]["residual_sd"].to_numpy()
    spread_pattern = "increased in each band" if (np.diff(spread) > 0).all() else "did not increase in every band"
    weakest_city, weakest_distance = cities["rmse"].idxmax(), ordered["rmse"].idxmax()

    def segment_table(metrics):
        return table(("Segment", "Orders", "RMSE (min)", "Residual SD (min)"), [
            (name, count, f"{rmse:.6f}", f"{sd:.6f}")
            for name, count, rmse, sd in metrics.itertuples()
        ])

    return [
        "## Final selection and held-out evaluation",
        "Select the lowest mean CV RMSE configuration within each model family. Among those family winners, "
        "select the lowest fixed validation RMSE, breaking ties by mean CV RMSE. Refit that configuration "
        "on the full training split before reading the test set.",
        table(("Result", "Value"), [
            ("Selected model", f"{final['model']}. {final['notes']}"),
            ("Parameters", f"`{final['params_json']}`"),
            ("Pre-refit validation RMSE", f"{final['val_rmse']:.6f} min"),
            ("Test RMSE", f"{final['test_rmse']:.6f} min"),
            ("Test MAE", f"{final['test_mae']:.6f} min"),
            ("Test R²", f"{final['test_r2']:.6f}"),
            ("RMSE reduction", f"**{reduction:.2f}%** versus the mean baseline. **{goal}** the 30% target."),
            ("Test residual mean (actual − predicted)", f"{residuals.mean():+.6f} min"),
            ("Test residual sample SD", f"{residuals.std():.6f} min"),
        ]),
        f"The average absolute miss was {final['test_mae']:.2f} minutes. "
        "RMSE gives larger misses extra weight.",
        "### Test errors by city",
        segment_table(cities),
        "### Test errors by distance",
        "Short covers up to 3 km, medium covers over 3 through 7 km, and long covers over 7 km. "
        "Orders with missing distance have a separate row. Spread uses the sample standard deviation.",
        segment_table(ordered),
        f"Residual spread {spread_pattern} from short to medium to long trips "
        f"({spread[0]:.2f}, {spread[1]:.2f}, {spread[2]:.2f} minutes). "
        "ETA ranges should reflect the observed spread in each segment.",
        f"The least reliable segments by RMSE were {weakest_city} by city and {weakest_distance} by distance grouping, "
        "so the overall error understates uncertainty for those orders. "
        "The evaluation uses synthetic orders and cannot establish accuracy on a live delivery network.",
        "## Saved pipeline",
        table(("Check", "Result"), [
            ("Path", "`models/eta_pipeline.joblib`"),
            ("Size", f"{size:,} bytes, below 25 MB"),
            ("SHA-256", f"`{digest}`"),
            ("Reload", "The first step was FunctionTransformer with build_features and the training restaurant frequencies. Five reloaded test predictions matched the original fit within 1e-9 minutes."),
            ("Safe loading", "Never load an untrusted joblib file because deserialization can execute arbitrary code."),
        ]),
    ]


def main():
    train = pd.read_csv(TRAIN_PATH)
    data_version = sha256(TRAIN_PATH.read_bytes()).hexdigest()
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    fit, validation = eta_validation_split(train)
    with threadpool_limits(limits=1):
        records, selected, linear, lasso = run_eta_experiments(train, fit, validation, freq_counts, data_version)
        rank = linear_design(linear, train)
        print(f"Linear rank {rank[0]}/{rank[1]}. Completed {len(records)} linear and KNN configurations.", flush=True)
        trees, forest, xgb, diagnostics, iteration = run_tree_experiments(
            train, fit, validation, freq_counts, data_version
        )
        records.extend(trees)
        selected.update(RandomForest=forest, XGBoost=xgb)
        winner = min(selected.values(), key=lambda row: (row["val_rmse"], row["cv_rmse_mean"]))
        print(f"Selected {winner['run_id']} {winner['model']} before test evaluation.", flush=True)
        pipeline = refit_eta(winner, train, freq_counts)
        evaluation = evaluate_eta(pipeline, winner, train, pd.read_csv("data/test.csv"), freq_counts)

    # A request-shaped row uses exactly the same computation as a training row.
    pd.testing.assert_frame_equal(
        build_features(train.iloc[:1], freq_counts),
        build_features(train.iloc[:1].loc[:, ORDER_INPUTS], freq_counts),
    )
    unknown = train.iloc[:1].loc[:, ORDER_INPUTS].assign(restaurant_id=-1)
    assert build_features(unknown, freq_counts)["restaurant_frequency"].iat[0] == 0
    baseline, final, reduction, _, _, _, artifact = evaluation
    log = pd.DataFrame.from_records([*records, final], columns=LOG_COLUMNS)
    assert log["run_id"].is_unique and len(log) >= 12
    assert log.iloc[-1]["run_id"] == "FINAL"
    assert log.iloc[:-1][["test_rmse", "test_mae", "test_r2"]].eq("").all().all()
    assert np.isfinite(log["val_rmse"]).all()
    assert np.isfinite(log.loc[log["run_id"].ne("XGB-EARLY"), ["cv_rmse_mean", "cv_rmse_std"]]).all().all()
    log.to_csv(EXPERIMENT_LOG, index=False, lineterminator="\n")
    write_report(records, selected, linear, lasso, (len(fit), len(validation)), rank, evaluation,
                 data_version, diagnostics, iteration)

    print(f"ETA baseline test RMSE {baseline[1]:.6f} min. Final RMSE {final['test_rmse']:.6f} min, "
          f"MAE {final['test_mae']:.6f} min, R2 {final['test_r2']:.6f}. Reduction {reduction:.2f}%.")
    print(f"Forest OOB R2 {diagnostics[0]:.6f}, validation R2 {diagnostics[1]:.6f}. XGBoost best iteration {iteration}.")
    print(f"Logged {len(log)} rows. Artifact {artifact[0]} bytes. SHA-256 {artifact[1]}. "
          "Five reload predictions matched. All assertions passed.")


if __name__ == "__main__":
    main()
