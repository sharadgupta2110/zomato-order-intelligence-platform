"""Run Part C and write the reproducible customer intelligence report."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from src.customer_intelligence import (
    SEED, ItemRecommender, flag_baskets, score_baskets, segment_customers,
)


REPORT = Path("reports/partC_customer_intelligence.md")


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in [headers, ["---"] * len(headers), *rows])


def segmentation_report():
    customers = pd.read_csv("data/customers.csv")
    metrics, profiles, ratios, centers = segment_customers(customers, chosen_k=3)
    retained = int(np.searchsorted(ratios.cumsum(), 0.95) + 1)
    drop_to_three = 1 - metrics.loc[3, "wcss"] / metrics.loc[2, "wcss"]
    drop_to_four = 1 - metrics.loc[4, "wcss"] / metrics.loc[3, "wcss"]
    names = {
        0: ("Late-night premium diners", "Feature premium restaurants that deliver late."),
        1: ("Occasional value diners", "Send a reorder reminder with affordable nearby options."),
        2: ("Frequent deal seekers", "Offer a repeat-order reward after a set number of purchases."),
    }
    print(f"Segmentation: K=3, WCSS {metrics.loc[3, 'wcss']:.4f}, "
          f"Dunn {metrics.loc[3, 'dunn']:.6f}, PCA components at 95%: {retained}.")
    return [
        "## Customer segmentation",
        "K-Means uses the four standardized behavioral features, 10 initializations, and seed 42. "
        "Dunn divides the shortest Euclidean distance between clusters by the longest distance within a cluster.",
        table(("K", "WCSS", "Dunn"), [(k, f"{w:.6f}", f"{d:.6f}") for k, w, d in metrics.itertuples()]),
        f"Choose **K=3**. WCSS fell by {drop_to_three:.1%} from K=2 to K=3 and by {drop_to_four:.1%} "
        f"from K=3 to K=4, showing an elbow at three. K=3 also gives the highest Dunn index "
        f"({metrics.loc[3, 'dunn']:.6f}), indicating the best separation relative to spread among these fits.",
        table(("Segment", "Customers", "Monthly orders", "Mean basket (INR)", "Promo share",
               "Late-night share", "Action"), [
            (names[i][0], count, f"{monthly:.2f}", f"{basket:.2f}", f"{promo:.2%}", f"{late:.2%}", names[i][1])
            for i, monthly, basket, promo, late, count in profiles.itertuples()
        ]),
        "### PCA",
        table(("Component", "Explained variance ratio", "Cumulative ratio"), [
            (i, f"{ratio:.9f}", f"{total:.9f}")
            for i, (ratio, total) in enumerate(zip(ratios, ratios.cumsum()), 1)
        ]),
        f"The ratios sum to {ratios.sum():.9f}. **{retained} components** retain at least 95% of variance.",
        table(("Segment", "PC1 centroid", "PC2 centroid"), [
            (names[i][0], f"{x:.6f}", f"{y:.6f}") for i, (x, y) in enumerate(centers)
        ]),
        "The two-component view drops some variance and can obscure differences between customers. "
        "PCA captures linear directions of variation, so component scores may mix behaviors that have distinct business meanings.",
    ]


def anomaly_report():
    train = pd.read_csv("data/train.csv")
    orders = pd.concat([train, pd.read_csv("data/test.csv")], ignore_index=True)
    assert orders.order_id.is_unique
    methods, forests = flag_baskets(orders)
    truth_ids = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
    headers = ("Method", "Flagged", "True positives", "Precision", "Recall", "F1")

    def score_rows(results):
        for name, mask in results.items():
            count, tp, precision, recall, f1 = score_baskets(orders.order_id, mask, truth_ids)
            yield name, count, tp, f"{precision:.6f}", f"{recall:.6f}", f"{f1:.6f}"

    measured = list(score_rows(methods))
    print(f"Anomalies: {len(orders):,} orders. " + ", ".join(
        f"{name} F1 {f1}" for name, _, _, _, _, f1 in measured
    ) + ".")
    return [
        "## Abnormal basket detection",
        f"The combined cleaned data contain {len(orders):,} orders. Missing numeric detector inputs "
        "use medians from this combined dataset. The Z-score rule uses population standard deviation "
        "and flags absolute scores above 3. IQR uses the 1.5-IQR fences. Isolation Forest uses item count, "
        "basket value, distance, prep time, and rider load. The anomaly IDs are used only to score the flags.",
        table(headers, measured),
        "### Isolation Forest contamination sensitivity",
        table(("Contamination", *headers[1:]), score_rows(forests)),
        f"I would deploy the Z-score rule for this synthetic basket check. It found {measured[0][2]} of "
        f"{len(truth_ids)} injected baskets with {measured[0][1] - measured[0][2]} false positives, compared "
        f"with {measured[2][2]} true positives from Isolation Forest at 0.01. "
        f"Part A basket-value skewness was {train.order_value_inr.skew():.2f}, so strong right "
        "skew is present. Many extreme values can raise the mean and standard deviation enough to hide "
        "moderate anomalies. That masking did not prevent detection of these injected baskets. Their "
        "large values make this result specific to the synthetic data.",
    ]


def recommendation_report():
    ratings = pd.read_csv("data/interactions.csv")
    users = ratings.user_id.nunique()
    items = ratings.restaurant_id.nunique()
    sparsity = 1 - len(ratings) / (users * items)
    train, test = train_test_split(ratings, test_size=0.2, random_state=SEED)
    assert train.index.intersection(test.index).empty
    model = ItemRecommender(train)
    predictions = [model.predict(row.user_id, row.restaurant_id) for row in test.itertuples()]
    global_rmse = root_mean_squared_error(test.rating, np.full(len(test), model.global_mean))
    item_rmse = root_mean_squared_error(test.rating, predictions)
    assert item_rmse < global_rmse
    refit = ItemRecommender(ratings)
    examples = []
    for user in (1, 2, 3):
        recommendations = refit.recommend(user)
        rated = set(ratings.loc[ratings.user_id.eq(user), "restaurant_id"])
        assert len(recommendations) == 5 and not rated.intersection(item for item, _ in recommendations)
        examples.extend((user, rank, item, f"{score:.6f}")
                        for rank, (item, score) in enumerate(recommendations, 1))
    print(f"Ratings: sparsity {sparsity:.6%}, global RMSE {global_rmse:.6f}, item RMSE {item_rmse:.6f}.")
    return [
        "## Item-based restaurant recommendations",
        f"{len(ratings):,} ratings cover {users:,} users and {items} restaurants. Matrix sparsity is "
        f"**{sparsity:.6%}**. The random seed-42 split uses {len(train):,} training and {len(test):,} "
        "held-out ratings. Panel user IDs are separate from customer IDs.",
        "For evaluation, user means and item similarities are fitted on training ratings. Item-item cosine "
        "similarities use mean-centered ratings and zeros for missing entries. Each prediction adds the "
        "similarity-weighted centered ratings of up to ten positively similar rated neighbors to the user "
        "mean, dividing by the sum of absolute similarities. Similarity ties favor smaller restaurant IDs. "
        "The user mean is the fallback without eligible neighbors. Unseen users get the global training mean.",
        table(("Predictor", "Test RMSE (rating points)"),
              [("Global training mean", f"{global_rmse:.6f}"), ("Item-based", f"{item_rmse:.6f}")]),
        f"The item-based RMSE is lower. With {sparsity:.1%} of cells empty, the global average ignores the "
        "few ratings each user did provide. The item-based predictor uses that evidence where positive neighbors overlap.",
        "### Example recommendations",
        "The examples refit on all ratings and exclude every already rated restaurant. Ranking uses "
        "predictions rounded to six decimals, with restaurant ID breaking ties in ascending order.",
        table(("User", "Rank", "Restaurant", "Predicted rating"), examples),
    ]


def main():
    with threadpool_limits(limits=1):
        sections = segmentation_report() + anomaly_report() + recommendation_report()
    REPORT.write_text("\n\n".join(["# Part C customer intelligence", *sections]) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
