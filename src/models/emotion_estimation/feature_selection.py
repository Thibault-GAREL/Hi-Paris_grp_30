"""Train-only Pearson redundancy clustering and axis-specific weighting."""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata


def select_representatives(scaled: np.ndarray, features: list[str], cut: float
                           ) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Keep the most central feature in each average-linkage Pearson cluster."""
    matrix = np.atleast_2d(np.corrcoef(scaled, rowvar=False)) if len(features) > 1 else np.ones((1, 1))
    if not np.isfinite(matrix).all():
        raise ValueError("Pearson clustering requires finite, nonconstant columns.")
    distance = np.clip(1 - np.abs(matrix), 0, 1)
    distance = (distance + distance.T) / 2
    np.fill_diagonal(distance, 0.)
    groups = (fcluster(linkage(squareform(distance), method="average"), cut, criterion="distance")
              if len(features) > 1 else np.ones(1, dtype=int))
    representatives = []
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        centrality = np.abs(matrix[np.ix_(members, members)]).mean(axis=1)
        ranked = sorted(zip(centrality, members), key=lambda item: (-round(item[0], 12), features[item[1]]))
        representatives.append(ranked[0][1])
    indices = np.sort(representatives)
    chosen = set(indices)
    clusters = pd.DataFrame({"feature": features, "cluster": groups,
                             "representative": [i in chosen for i in range(len(features))]})
    return indices, pd.DataFrame(matrix, index=features, columns=features), clusters


def feature_weights(values: np.ndarray, target: np.ndarray, method: str
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Normalize absolute lexical associations to average one."""
    covered = np.isfinite(target)
    x, y = values[covered], target[covered]
    raw = np.zeros(values.shape[1])
    if len(y) >= 4 and np.ptp(y) > 0:
        if method == "spearman":
            x, y = rankdata(x, axis=0), rankdata(y)
        x, y = x - x.mean(axis=0), y - y.mean()
        denominator = np.linalg.norm(x, axis=0) * np.linalg.norm(y)
        raw = np.abs(np.divide(y @ x, denominator, out=raw, where=denominator > 0))
    return raw, raw / raw.mean() if raw.mean() > 0 else np.ones_like(raw)
