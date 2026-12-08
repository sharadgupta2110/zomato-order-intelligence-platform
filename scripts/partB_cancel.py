"""Reproduce the full cancellation-risk stage and its saved pipeline."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from src.cancel import (
    LEAKED_COLUMNS, TARGET, cancel_folds, cancellation_pipeline, compare_candidates,
    leakage_pipeline, logistic_metrics, pruned_rules, train_decision_trees, tree_ap,
)
from src.cancel_evaluation import evaluate_cancel, save_and_verify_cancel, train_threshold_model
from src.cancel_explanations import explain_cancellations
from src.features import ORDER_INPUTS


TRAIN = Path("data/train.csv")
REPORT = Path("reports/partB_cancel_risk.md")
EXPERIMENTS = Path("experiments/cancel_experiment_log.csv")


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in [headers, ["---"] * len(headers), *rows])


def logistic_reporting(train, test, counts):
    x_train, x_test = train.loc[:, ORDER_INPUTS], test.loc[:, ORDER_INPUTS]
    results = []
    for name, params in (("Default", {}), ("Balanced", {"class_weight": "balanced"})):
        pipeline = cancellation_pipeline(LogisticRegression(**params), counts).fit(x_train, train[TARGET])
        p = pipeline.predict_proba(x_test)[:, 1]
        matrix, scores, labels = logistic_metrics(test[TARGET], p)
        results.append((name, matrix, scores, p, labels))
    return results


def write_report(train, test, baseline, leaked_auc, logistic, comparison, selected, pruning,
                 pruned, full_ap, pruned_ap, gini, gini_roots, rules, final_sections):
    top, second = comparison.nlargest(2, "pr_auc").itertuples(index=False)
    delta = top.pr_auc - second.pr_auc
    near = "a near-tie" if delta < max(top.pr_auc_sd, second.pr_auc_sd) else "outside the near-tie range"
    counts = [(name, label, f"{int(data[TARGET].eq(label).sum()):,}", f"{data[TARGET].eq(label).mean():.2%}")
              for name, data in (("Train", train), ("Test", test)) for label in (0, 1)]
    default, balanced = logistic
    delta_recall = balanced[2][1] - default[2][1]
    delta_fp = balanced[1][1] - default[1][1]
    full_gap = full_ap[0] - full_ap[1]
    pruned_gap = pruned_ap[0] - pruned_ap[1]
    sections = [
        "# Part B Stage 2 cancellation risk",
        "## 9. Problem and imbalance",
        "Predict cancellation risk at order placement so operations can identify orders that may need "
        "confirmation. The target is `cancelled` and the positive class is `1`.",
        table(("Split", "Class", "Orders", "Share"), counts),
        table(("Test baseline", "Value"), [
            ("Never-cancelled accuracy", f"{baseline[0]:.6f} ({baseline[0]:.2%})"),
            ("No-skill PR-AUC", f"{baseline[1]:.6f}, the test positive rate"),
            ("Metric convention", "PR-AUC is average precision from sklearn.metrics.average_precision_score. In CV, use the equivalent average_precision scorer on positive-class probabilities."),
        ]),
        "Accuracy can look high when a classifier misses every cancellation, and ROC-AUC can look favourable "
        "because a small false-positive rate can still flag many completed orders. Average precision focuses "
        "on how well the classifier retrieves cancellations while keeping false alarms in check.",
        "## 10. Leakage audit",
        table(("Reporting-only demonstration", "Test ROC-AUC"), [
            ("Invalid logistic model with refund_issued and delivery_time_min", f"{leaked_auc:.6f}"),
        ]),
        "The invalid model sees information recorded after checkout. Its score was excluded from model selection.",
        table(("Field", "Order-time decision"), [
            ("order_id", "Exclude the row identifier."),
            ("customer_id", "Exclude the raw customer identifier to limit memorization."),
            ("restaurant_id", "Exclude the raw identifier after the catalogue join and frequency lookup."),
            ("order_ts", "Exclude the raw timestamp after deriving hour, peak hour, sine and cosine."),
            ("cancelled", "Target only. The outcome is unknown at placement."),
            ("refund_issued", "Exclude. Refunds are determined after the outcome."),
            ("delivery_time_min", "Exclude. Realized delivery time is measured after placement."),
            ("prep_time_min", "Exclude actual preparation time. The catalogue average is available at placement."),
            ("rider_load", "Exclude. The assigned rider and their load are unavailable before assignment."),
            ("is_value_outlier", "Exclude the derived flag. Order value is already available directly."),
        ]),
        "The legitimate classifiers read the original Part A splits. `build_features` joins restaurant metadata "
        "and applies a target-free frequency lookup fitted once on all Part A training orders. Each fit learns "
        "median and mode imputation, numeric scaling and one-hot categories from its fitting rows. Logistic "
        "Regression drops a reference category per field. Trees use full one-hot encoding.",
        "## 11. Logistic Regression on the test set at 0.5",
        table(("Model", "TN", "FP", "FN", "TP", "Precision", "Recall", "F1"), [
            (name, *matrix, *(f"{value:.6f}" for value in scores))
            for name, matrix, scores, _, _ in logistic
        ]),
        "The confusion matrix counts compare actual rows 0 and 1 against predicted columns 0 and 1. "
        "The manual precision, recall and F1 assertions passed for both models.",
        table(("Test order", "Actual", "Default probability", "Default label", "Balanced probability", "Balanced label"), [
            (row.order_id, row.cancelled, f"{default[3][i]:.6f}", default[4][i],
             f"{balanced[3][i]:.6f}", balanced[4][i])
            for i, row in enumerate(test.head(5).itertuples())
        ]),
        f"Class weighting changed recall by {100 * delta_recall:+.2f} percentage points and changed the "
        f"false-positive count by {delta_fp:+,}. A probability is the model's score for cancellation. "
        "The label applies the 0.5 cutoff. These test results are reporting figures.",
        "## 12. Five-approach training cross-validation",
        "All candidates use the same five folds from StratifiedKFold with shuffle enabled and seed 42. "
        "Precision, recall and F1 use the default class decision. Average precision and ROC-AUC use probabilities. "
        "XGBoost's positive weight is the full training negative-to-positive ratio specified by the brief.",
        table(("Approach", "Precision", "Recall", "F1", "PR-AUC", "PR-AUC SD", "ROC-AUC"), [
            (row.model, *(f"{getattr(row, k):.6f}" for k in ("precision", "recall", "f1", "pr_auc", "pr_auc_sd", "roc_auc")))
            for row in comparison.itertuples(index=False)
        ]),
        f"Selected **{selected.model}** (`{selected.run_id}`) by the highest mean training CV PR-AUC. "
        f"The gap to {second.model} was {delta:.6f}, {near} under the one-fold-SD rule. "
        f"The leaders' fold SDs were {top.pr_auc_sd:.6f} and {second.pr_auc_sd:.6f}, respectively.",
        "SMOTE is applied after preprocessing, during each fit inside the imbalanced-learn pipeline. "
        "Its synthetic examples can contain fractional one-hot features. Weighted and oversampled scores "
        "may need a different cutoff for operational use. The selected configuration is recorded in the "
        "experiment CSV. `cancel_folds` in `src/cancel.py` recreates the folds from the same ordered training file.",
        "## 13. Gini decision trees and pruning",
        table(("Depth limit", "Minimum leaf", "Mean CV PR-AUC", "Fold SD"), [
            (params["max_depth"], params["min_samples_leaf"], f"{row.pr_auc:.6f}", f"{row.pr_auc_sd:.6f}")
            for row in pruning.itertuples(index=False) for params in [json.loads(row.params_json)]
        ]),
        f"The selected pruning run was `{pruned['run_id']}` based on training CV average precision.",
        table(("Tree", "Train PR-AUC", "Test PR-AUC", "Train minus test gap"), [
            ("Unrestricted", f"{full_ap[0]:.6f}", f"{full_ap[1]:.6f}", f"{full_gap:.6f}"),
            ("Pruned", f"{pruned_ap[0]:.6f}", f"{pruned_ap[1]:.6f}", f"{pruned_gap:.6f}"),
        ]),
        f"Pruning changed the gap by {pruned_gap - full_gap:+.6f}. The smaller tree limits how closely "
        "its rules can fit individual training orders.",
        table(("Root Gini check", "Value"), [
            ("Manual 1 − sum of squared class shares", f"{gini:.12f}"),
            ("Unrestricted library root", f"{gini_roots[0]:.12f}"),
            ("Pruned library root", f"{gini_roots[1]:.12f}"),
            ("Assertion", "PASS within 1e-9"),
        ]),
        "Rules below use transformed features. Numeric cutoffs are in scaled units and a one-hot cutoff of "
        "0.5 splits orders by whether that category is present. A leaf's class is its majority label. "
        "Tree PR-AUC uses the leaf probabilities.",
        "```text\n" + rules.rstrip() + "\n```",
    ]
    REPORT.write_text("\n\n".join([*sections, *final_sections]) + "\n", encoding="utf-8")


def final_report(config, sweep, test, evaluation, explanation, artifacts):
    _, (default, optimized), pr_auc, roc_auc = evaluation
    test_rate = test[TARGET].mean()
    gate = "PASS" if pr_auc >= 2 * test_rate else "FAIL"
    cost_delta = optimized["cost_per_1000_inr"] - default["cost_per_1000_inr"]
    same_model, importance, local = explanation
    headers = ("Threshold", "TN", "FP", "FN", "TP", "Precision", "Recall", "F1", "INR per 1,000")

    def score_row(row):
        return (
            f"{row['threshold']:.2f}", *(row[key] for key in ("tn", "fp", "fn", "tp")),
            *(f"{row[key]:.6f}" for key in ("precision", "recall", "f1")),
            f"{row['cost_per_1000_inr']:.6f}",
        )

    sections = [
        "## 14. Business-cost threshold",
        f"The selected candidate generated one out-of-fold probability per training order "
        f"({config['training_orders']:,} orders) using the same five stratified folds as the comparison. "
        "A probability at or above the threshold triggers a flag. Cost per 1,000 orders is "
        "`((120 × FN + 15 × FP) / number of orders) × 1,000` in INR. Ties choose the lowest threshold.",
        f"The selected threshold was **{config['threshold']:.2f}** with an out-of-fold cost of "
        f"**INR {config['oof_cost_per_1000_inr']:,.2f} per 1,000**. The full sweep is also available in "
        "`experiments/cancel_cost_sweep.csv`.",
        table(headers, [score_row(row) for row in sweep.to_dict("records")]),
        "### Held-out test comparison",
        "The classifier was refitted on the entire training split after the threshold had been fixed. "
        "The confusion matrix counts below use actual classes as rows and predicted classes as columns.",
        table(("Rule", *headers), [
            ("Default", *score_row(default)), ("Training-optimized", *score_row(optimized)),
        ]),
        table(("Held-out metric", "Value"), [
            ("PR-AUC (average precision)", f"{pr_auc:.6f}"),
            ("ROC-AUC", f"{roc_auc:.6f}"),
            ("Test cancellation rate", f"{test_rate:.6f}"),
            ("Later Part E PR-AUC gate", f"{gate}. PR-AUC compared with twice the test rate ({2 * test_rate:.6f})."),
            ("Optimized minus default cost", f"INR {cost_delta:+,.2f} per 1,000 orders"),
        ]),
        f"The optimized rule missed {optimized['fn']} cancellations and flagged {optimized['fp']} completed "
        f"orders. The default rule missed {default['fn']} and flagged {default['fp']}, respectively. "
        "The comparison uses the assignment's assumed costs and synthetic order mix. "
        "Weighted classifier scores can rank risk without being calibrated cancellation frequencies, "
        "and a different cost ratio or cancellation rate can change the best cutoff.",
        "## 15. SHAP explanations",
        ("TreeExplainer used the same legitimately fitted XGBoost model saved for prediction."
         if same_model else
         "TreeExplainer used the separately fitted legitimate Weighted XGBoost candidate for explanation."),
        "All test orders were transformed with the explained model's fitted preprocessing. "
        "SHAP contributions are in raw log-odds units, where positive contributions raise modeled risk. "
        "They describe how the model combined its inputs. They do not establish causes of cancellation.",
        table(("Feature", "Mean absolute SHAP (log-odds)"),
              [(name, f"{value:.6f}") for name, value in importance]),
        "The examples are the highest, upper-middle, and lowest rows when sorted by predicted score "
        "and then by order ID. Additivity uses all contributions and compares their sum plus the base "
        "value with XGBoost's raw margin.",
        table(("Risk", "Order ID", "Probability", "Raw margin", "Base", "Base + SHAP", "Absolute error", "Check",
               "Three largest contributions"), [
            (row["risk"], row["order_id"], f"{row['probability']:.6f}", f"{row['margin']:+.6f}",
             f"{row['base']:+.6f}", f"{row['total']:+.6f}", f"{row['error']:.3g}", "PASS",
             ", ".join(f"`{name}` {value:+.6f}" for name, value in row["top"]))
            for row in local
        ]),
        table(("Order ID", "Operations interpretation"), [
            (row["order_id"], operations_interpretation(row)) for row in local
        ]),
        "## 16. Saved cancellation pipeline",
        table(("Artifact", "Size in bytes", "SHA-256"), [
            (f"`models/{name}`", f"{size:,}", f"`{digest}`")
            for name, (size, digest) in artifacts.items()
        ]),
        "The pipeline is under 25 MB. Its first step is FunctionTransformer wrapping build_features "
        "with the saved training frequency counts. The reloaded pipeline reproduced five complete test "
        "rows within 1e-9, and flags were checked against the reloaded JSON threshold. "
        "`fitted_cancel_features` exposes the first two fitted steps for later use and skips resampling. "
        "Never load an untrusted joblib file because deserialization can execute code.",
        "Reproduce from the repository root using the pinned environment with `PYTHONPATH=.` and "
        "`python -W error scripts/partB_cancel.py`.",
    ]
    return sections


def operations_interpretation(row):
    feature, contribution = row["top"][0]
    action = "raised" if contribution >= 0 else "lowered"
    score = row["probability"]
    label = row["risk"].lower()
    return (f"The model assigned this order the {label} risk score ({score:.1%}), "
            f"and its strongest signal, `{feature}`, {action} that score.")


def main():
    train = pd.read_csv(TRAIN)
    y = train[TARGET]
    freq = train["restaurant_id"].value_counts().to_dict()
    folds = cancel_folds(y)
    data_version = sha256(TRAIN.read_bytes()).hexdigest()
    with threadpool_limits(limits=1):
        comparison = compare_candidates(train, freq, folds)
        selected = comparison.loc[comparison["pr_auc"].idxmax()]
        pruning, best_pruning, full_tree, pruned_tree, gini, roots = train_decision_trees(train, freq, folds)
        print(f"Selected {selected.model} by mean CV PR-AUC {selected.pr_auc:.6f}.", flush=True)
        final_model, threshold_config, sweep = train_threshold_model(train, selected, freq, folds, data_version)
        print(f"Selected threshold {threshold_config['threshold']:.2f} on {len(y)} OOF scores "
              f"across {len(sweep)} thresholds before test evaluation.", flush=True)

        test = pd.read_csv("data/test.csv")
        y_test = test[TARGET]
        evaluation = evaluate_cancel(final_model, test, threshold_config["threshold"])
        explanation = explain_cancellations(final_model, train, test, freq)
        artifacts = save_and_verify_cancel(
            final_model, threshold_config, sweep, test, evaluation[0], freq
        )
        dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y), 1)), y)
        dummy_x = np.zeros((len(y_test), 1))
        baseline = dummy.score(dummy_x, y_test), average_precision_score(y_test, dummy.predict_proba(dummy_x)[:, 1])
        assert np.isclose(baseline[1], y_test.mean())
        columns = [*ORDER_INPUTS, *LEAKED_COLUMNS]
        leaked = leakage_pipeline(freq).fit(train[columns], y)
        leaked_auc = roc_auc_score(y_test, leaked.predict_proba(test[columns])[:, 1])
        logistic = logistic_reporting(train, test, freq)
        full_ap, pruned_ap = tree_ap(full_tree, train, test), tree_ap(pruned_tree, train, test)

    run_log = pd.concat([
        comparison.assign(scope="candidate_cv", selected=comparison.run_id.eq(selected.run_id)),
        pruning.assign(scope="pruning_cv", selected=pruning.run_id.eq(best_pruning["run_id"])),
    ], ignore_index=True)
    run_log.insert(2, "data_version", data_version)
    run_log.to_csv(EXPERIMENTS, index=False, lineterminator="\n")
    write_report(train, test, baseline, leaked_auc, logistic, comparison, selected, pruning,
                 best_pruning, full_ap, pruned_ap, gini, roots, pruned_rules(pruned_tree),
                 final_report(threshold_config, sweep, test, evaluation, explanation, artifacts))
    print(f"Train cancellations {y.sum()}/{len(y)}. Test cancellations {y_test.sum()}/{len(y_test)}.")
    print(f"Dummy accuracy {baseline[0]:.6f}. No-skill PR-AUC {baseline[1]:.6f}. Leaked ROC-AUC {leaked_auc:.6f}.")
    print("Manual precision, recall and F1 assertions passed for both logistic models.")
    print(f"Root Gini assertion passed: manual {gini:.12f}, library {roots[0]:.12f}/{roots[1]:.12f}.")
    print(f"Tree train/test PR-AUC: unrestricted {full_ap[0]:.6f}/{full_ap[1]:.6f}, "
          f"pruned {pruned_ap[0]:.6f}/{pruned_ap[1]:.6f}.")
    _, (default, optimized), pr_auc, roc_auc = evaluation
    print(f"Test PR-AUC {pr_auc:.6f}, ROC-AUC {roc_auc:.6f}. Cost per 1000 orders: "
          f"default INR {default['cost_per_1000_inr']:.6f}, optimized INR {optimized['cost_per_1000_inr']:.6f}.")
    for row in explanation[2]:
        print(f"SHAP {row['risk'].lower()} order {row['order_id']}: additivity PASS "
              f"(absolute raw margin error {row['error']:.9g}).")
    for name, (size, digest) in artifacts.items():
        print(f"{name}: {size} bytes, SHA-256 {digest}.")
    print("Five reload probabilities, saved-threshold flags and fitted preprocessing checks passed.")


if __name__ == "__main__":
    main()
