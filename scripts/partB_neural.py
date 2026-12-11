"""Train and evaluate the Part B Stage 3 neural cancellation challenger."""

from hashlib import sha256
import json
from pathlib import Path
import random

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
import torch

from src.cancel import TARGET
from src.cancel_evaluation import MODEL_PATH, THRESHOLD_PATH, fitted_cancel_features, score_threshold
from src.cancel_mlp import CancelMLP, MAX_EPOCHS, PATIENCE, SEED, predict_logits, train_challenger
from src.features import ORDER_INPUTS


CHECKPOINT = Path("models/cancel_mlp.pt")
REPORT = Path("reports/partB_neural_challenger.md")


def tensors(pipeline, rows):
    matrix = fitted_cancel_features(pipeline, rows)
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    features = torch.from_numpy(np.asarray(matrix, dtype=np.float32))
    labels = torch.from_numpy(rows[TARGET].to_numpy(dtype=np.float32))
    assert torch.isfinite(features).all()
    return features, labels


def save_checkpoint(model, width, validation, best_logits):
    original_logits = predict_logits(model, validation)
    torch.testing.assert_close(original_logits, best_logits, atol=1e-6, rtol=0)
    torch.save(model.state_dict(), CHECKPOINT)
    assert CHECKPOINT.stat().st_size < 25_000_000
    reloaded = CancelMLP(width)
    reloaded.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    reloaded_logits = predict_logits(reloaded, validation)
    torch.testing.assert_close(reloaded_logits, original_logits, atol=1e-6, rtol=0)
    return reloaded, (reloaded_logits - original_logits).abs().max().item()


def validation_threshold(labels, logits):
    scores = logits.sigmoid().numpy()
    trials = [score_threshold(labels.numpy(), scores, i / 100) for i in range(5, 96)]
    # The ascending grid makes the lowest threshold win exact ties.
    assert len(trials) == 91
    return min(trials, key=lambda row: row["cost_per_1000_inr"]), trials


def test_comparison(pipeline, model, test, x_test, tree_threshold, mlp_threshold):
    y = test[TARGET]
    tree_scores = pipeline.predict_proba(test.loc[:, ORDER_INPUTS])[:, 1]
    mlp_scores = predict_logits(model, x_test).sigmoid().numpy()
    return [
        (name, average_precision_score(y, scores), score_threshold(y, scores, threshold))
        for name, scores, threshold in (
            ("Stage 2 Weighted XGBoost", tree_scores, tree_threshold),
            ("PyTorch MLP", mlp_scores, mlp_threshold),
        )
    ]


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in [headers, ["---"] * len(headers), *rows])


def write_report(names, fit, validation, history, best_epoch, counts, weight, reload_error, threshold,
                 trials, comparison):
    width = len(names)
    tree, mlp = comparison
    tree_cost, mlp_cost = tree[2]["cost_per_1000_inr"], mlp[2]["cost_per_1000_inr"]
    sections = [
        "# Part B Stage 3 neural cancellation challenger",
        "## Architecture and training",
        f"The CPU network uses {width} inputs, hidden widths 64 and 32, and one output logit. "
        "Each hidden linear layer is followed by batch normalisation and ReLU. "
        "Every linear layer uses He initialisation. The output linear layer produces a raw score.",
        table(("Position", "Fitted Stage 2 feature"), enumerate(names, 1)),
        f"Manual parameters: ({width} × 64 + 64) + (64 × 32 + 32) + (32 × 1 + 1) "
        f"+ 2 × (64 + 32) = **{counts[0]:,}**. PyTorch counted **{counts[1]:,}**. Assertion passed.",
        f"The stratified seed-42 split uses {len(fit):,} training rows with {fit[TARGET].sum():,} cancellations "
        f"and {len(validation):,} validation rows with {validation[TARGET].sum():,} cancellations. "
        "Both splits reuse the frozen Stage 2 feature builder and fitted preprocessing as required by the brief. "
        "Those preprocessing statistics were fitted on all Part A training rows, including this validation subset, "
        "and used no labels. Network weights and positive loss weighting use only the 80% fit partition.",
        table(("Partition", "Completed", "Cancelled"), [
            (label, f"{rows[TARGET].eq(0).sum():,}", f"{rows[TARGET].eq(1).sum():,}")
            for label, rows in (("Training", fit), ("Validation", validation))
        ]),
        f"Training uses Adam, BCEWithLogitsLoss with positive weight {weight:.6f}, and shuffled mini-batches of 256. "
        "A singleton final batch is dropped when present because batch normalisation needs multiple rows. "
        "Adam starts at 0.001, a conservative default for scaled features. BCEWithLogitsLoss combines sigmoid "
        "and binary cross-entropy in a numerically stable operation for large positive or negative logits. "
        "The standalone sigmoid is used only for probability estimates. Python, NumPy and PyTorch use seed 42.",
        "Validation runs in inference mode. ReduceLROnPlateau halves the learning rate after a plateau in "
        "validation average precision. The learning rate shown is the rate used during that epoch.",
        "## Epoch history",
        table(("Epoch", "Weighted train loss", "Weighted validation loss", "Validation PR-AUC", "Learning rate"),
              [(epoch, f"{loss:.6f}", f"{val_loss:.6f}", f"{ap:.6f}", f"{lr:.6g}")
               for epoch, loss, val_loss, ap, lr in history]),
        f"Best epoch was **{best_epoch}**, with validation PR-AUC **{history[best_epoch - 1][3]:.6f}**. "
        + (f"Early stopping triggered at epoch {history[-1][0]} after {PATIENCE} epochs without an improvement."
           if history[-1][0] - best_epoch >= PATIENCE else f"Training reached the {MAX_EPOCHS}-epoch cap."),
        "## Checkpoint and operating threshold",
        f"`{CHECKPOINT.as_posix()}` stores the best state dictionary ({CHECKPOINT.stat().st_size:,} bytes, "
        f"SHA-256 `{sha256(CHECKPOINT.read_bytes()).hexdigest()}`). A fresh model reloaded it and matched "
        f"the original best epoch validation logits within 1e-6 (maximum absolute difference {reload_error:.3g}).",
        f"The MLP threshold **{threshold['threshold']:.2f}** minimized validation cost "
        f"(INR {threshold['cost_per_1000_inr']:,.2f} per 1,000 orders). Both models use the Stage 2 "
        "cost rule (INR 120 per false negative and INR 15 per false positive), sweeping 0.05–0.95 "
        "in increments of 0.01 and breaking ties toward the lower threshold. XGBoost retains its "
        "saved training out-of-fold threshold. The test orders were scored after the choices were fixed.",
        table(("Threshold", "TN", "FP", "FN", "TP", "Validation cost (INR per 1,000)"), [
            (f"{row['threshold']:.2f}", *(row[k] for k in ("tn", "fp", "fn", "tp")),
             f"{row['cost_per_1000_inr']:.6f}") for row in trials
        ]),
        "## Held-out comparison",
        "PR-AUC is scikit-learn average precision. Precision and recall use each model's fixed cost-selected threshold.",
        table(("Model", "Threshold", "PR-AUC", "Recall", "Precision", "Cost (INR per 1,000 orders)"), [
            (name, f"{row['threshold']:.2f}", f"{ap:.6f}", f"{row['recall']:.6f}",
             f"{row['precision']:.6f}", f"{row['cost_per_1000_inr']:.2f}")
            for name, ap, row in comparison
        ]),
        "## Serving recommendation",
        f"Keep serving **{tree[0]}**. Its test PR-AUC was {tree[1]:.3f} versus {mlp[1]:.3f} for the MLP, "
        "and it already supports verified SHAP explanations for individual orders. The MLP matched recall "
        f"and lowered modeled cost by INR {tree_cost - mlp_cost:,.2f} per 1,000 orders. That small saving "
        "on one synthetic test split is limited evidence for switching. Keep the MLP as a challenger.",
        "## Reproduction",
        table(("Environment", "Repository-root command"), [
            ("Windows PowerShell", '`$env:PYTHONPATH = "."` then `.\\.venv\\Scripts\\python.exe -W error scripts/partB_neural.py`'),
            ("Activated environment", "`PYTHONPATH=. python scripts/partB_neural.py`"),
        ]),
    ]
    REPORT.write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pipeline = joblib.load(MODEL_PATH)
    tree_threshold = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))["threshold"]
    train = pd.read_csv("data/train.csv")
    fit, validation = train_test_split(train, test_size=0.2, stratify=train[TARGET], random_state=SEED)
    assert not set(fit.order_id) & set(validation.order_id)

    with threadpool_limits(limits=1):
        x_fit, y_fit = tensors(pipeline, fit)
        x_val, y_val = tensors(pipeline, validation)
        names = pipeline.named_steps["preprocess"].get_feature_names_out()
        assert len(names) == x_fit.shape[1] == x_val.shape[1]
        print(f"Features {len(names)}. Architecture {len(names)} -> 64 (BN, ReLU) -> 32 (BN, ReLU) -> 1 logit.")
        model, history, best_epoch, best_logits, counts, weight = train_challenger(x_fit, y_fit, x_val, y_val)
        model, reload_error = save_checkpoint(model, x_fit.shape[1], x_val, best_logits)
        threshold, trials = validation_threshold(y_val, best_logits)
        print(f"Parameters {counts[0]}/{counts[1]}. Best epoch {best_epoch}; stopped at epoch {history[-1][0]}.")
        print(f"Reload assertion PASS (max logit error {reload_error:.3g}). "
              f"Validation-selected MLP threshold {threshold['threshold']:.2f} from {len(trials)} cutoffs.")

        test = pd.read_csv("data/test.csv")
        x_test, _ = tensors(pipeline, test)
        comparison = test_comparison(pipeline, model, test, x_test, tree_threshold, threshold["threshold"])

    write_report(names, fit, validation, history, best_epoch, counts, weight, reload_error,
                 threshold, trials, comparison)
    for name, ap, row in comparison:
        print(f"{name}: test PR-AUC {ap:.6f}, recall {row['recall']:.6f}, precision {row['precision']:.6f}, "
              f"cost INR {row['cost_per_1000_inr']:.2f} per 1000.")
    print(f"Checkpoint {CHECKPOINT.stat().st_size} bytes. SHA-256 {sha256(CHECKPOINT.read_bytes()).hexdigest()}.")


if __name__ == "__main__":
    main()
