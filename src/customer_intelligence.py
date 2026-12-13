"""Segmentation, basket anomaly scoring, and item-based rating predictions."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler


BEHAVIOUR = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
BASKET_FEATURES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
CONTAMINATION = (0.005, 0.01, 0.02)
SEED = 42


def dunn_index(distances, labels):
    same_cluster = labels[:, None] == labels[None, :]
    return distances[~same_cluster].min() / distances[same_cluster].max()


def segment_customers(customers, chosen_k):
    values = customers[BEHAVIOUR]
    standardized = StandardScaler().fit_transform(values)
    distances = cdist(standardized, standardized)
    fits = {k: KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(standardized)
            for k in range(2, 8)}
    diagnostics = pd.DataFrame(
        [(k, fit.inertia_, dunn_index(distances, fit.labels_)) for k, fit in fits.items()],
        columns=["k", "wcss", "dunn"],
    ).set_index("k")
    fit = fits[chosen_k]
    groups = values.groupby(fit.labels_)
    profiles = groups.mean().assign(size=groups.size())
    pca = PCA().fit(standardized)
    ratios = pca.explained_variance_ratio_
    assert abs(ratios.sum() - 1) <= 1e-6
    assert profiles["size"].sum() == len(customers)
    return diagnostics, profiles, ratios, pca.transform(fit.cluster_centers_)[:, :2]


def flag_baskets(orders):
    """Fit unsupervised rules on the combined cleaned orders."""
    values = orders[BASKET_FEATURES]
    values = values.fillna(values.median())
    assert not values.isna().any().any()
    basket = values["order_value_inr"]
    z = (basket - basket.mean()) / basket.std(ddof=0)
    q1, q3 = basket.quantile([0.25, 0.75])
    spread = 1.5 * (q3 - q1)
    masks = {"Z-score": z.abs() > 3, "IQR": (basket < q1 - spread) | (basket > q3 + spread)}
    forest = {
        level: IsolationForest(contamination=level, random_state=SEED).fit_predict(values) == -1
        for level in CONTAMINATION
    }
    masks["Isolation Forest (0.01)"] = forest[0.01]
    return masks, forest


def score_baskets(order_ids, flagged, truth_ids):
    flagged_ids = set(order_ids[np.asarray(flagged)])
    tp = len(flagged_ids & truth_ids)
    count = len(flagged_ids)
    precision = tp / count if count else 0
    recall = tp / len(truth_ids)
    f1 = 2 * tp / (count + len(truth_ids))
    return count, tp, precision, recall, f1


class ItemRecommender:
    def __init__(self, ratings):
        matrix = ratings.pivot(index="user_id", columns="restaurant_id", values="rating")
        self.global_mean = ratings["rating"].mean()
        self.means = matrix.mean(axis=1)
        self.centered = matrix.sub(self.means, axis=0)
        self.items = matrix.columns.to_numpy()
        self.item_positions = {item: i for i, item in enumerate(self.items)}
        self.similarity = cosine_similarity(self.centered.fillna(0).to_numpy().T)

    def predict(self, user, item):
        if user not in self.means:
            return self.global_mean
        mean = self.means[user]
        if item not in self.item_positions:
            return mean
        ratings = self.centered.loc[user].to_numpy()
        similarities = self.similarity[self.item_positions[item]]
        eligible = np.flatnonzero(~np.isnan(ratings) & (similarities > 0))
        if not eligible.size:
            return mean
        order = np.lexsort((self.items[eligible], -similarities[eligible]))
        neighbors = eligible[order[:10]]
        weights = similarities[neighbors]
        return mean + np.dot(weights, ratings[neighbors]) / np.abs(weights).sum()

    def recommend(self, user):
        rated = set(self.centered.loc[user].dropna().index)
        ranked = [(int(item), round(float(self.predict(user, item)), 6))
                  for item in self.items if item not in rated]
        return sorted(ranked, key=lambda pair: (-pair[1], pair[0]))[:5]
