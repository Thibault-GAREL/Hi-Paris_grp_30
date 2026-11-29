"""Exact weighted-space neighbors and development-calibrated quality."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from .config import EPSILON, EmotionEstimationConfig


@dataclass
class NeighborBatch:
    """Padded results in reference-bank order, with invalid indices set to -1."""

    indices: np.ndarray
    distances: np.ndarray


def retrieve_neighbors(
    reference_space: np.ndarray, reference_ids: np.ndarray, queries: np.ndarray,
    query_ids: np.ndarray, max_k: int, batch_size: int,
    fitted_index: NearestNeighbors | None = None,
) -> NeighborBatch:
    """Retrieve exact Euclidean neighbors in small batches and exclude equal IDs."""
    indices = np.full((len(queries), max_k), -1, dtype=np.int64)
    distances = np.full(indices.shape, np.inf)
    if not len(reference_space):
        return NeighborBatch(indices, distances)
    count = min(max_k + 1, len(reference_space))
    index = fitted_index
    if index is None:
        index = NearestNeighbors(algorithm="kd_tree", metric="euclidean").fit(reference_space)
    for start in range(0, len(queries), batch_size):
        stop = min(start + batch_size, len(queries))
        dd, ii = index.kneighbors(queries[start:stop], n_neighbors=count)
        for offset, (row_distances, row_indices) in enumerate(zip(dd, ii)):
            keep = reference_ids[row_indices] != query_ids[start + offset]
            ids = row_indices[keep][:max_k]
            indices[start + offset, :len(ids)] = ids
            distances[start + offset, :len(ids)] = row_distances[keep][:max_k]
    return NeighborBatch(indices, distances)


def distance_scale(values: pd.Series) -> float:
    """Use the development median, with a positive-distance fallback."""
    observed = values.dropna()
    median = observed.median()
    if np.isfinite(median) and median > 0:
        return float(median)
    positive = observed[observed > 0]
    return float(positive.median()) if len(positive) else 1.0


def neighborhood_quality(
    stats: pd.DataFrame, nearest_scale: float, mean_scale: float
) -> pd.Series:
    """Combine calibrated proximity, weighted lexical confidence and agreement."""
    distance_factor = 1 / (1 + 0.5 * (stats["nearest_distance"] / nearest_scale
                                     + stats["mean_distance"] / mean_scale))
    homogeneity = (1 - 2 * stats["weighted_dispersion"]).clip(0, 1)
    quality = (
        distance_factor
        * stats["weighted_confidence"].clip(0, 1)
        * homogeneity
    )
    return quality.where(stats["context"].notna(), 0.0).fillna(0.0).clip(0, 1)


def build_index(space: np.ndarray, workers: int) -> NearestNeighbors:
    """Fit the exact Euclidean KD-tree in projected coordinates."""
    return NearestNeighbors(algorithm="kd_tree", metric="euclidean", n_jobs=workers).fit(space)


def normalized_neighbor_weights(
    confidence: np.ndarray, distances: np.ndarray, available: np.ndarray, power: float, epsilon: float = EPSILON,
) -> np.ndarray:
    """Normalize confidence divided by powered distance, retaining zero-distance ties."""
    weights = np.divide(confidence, (distances + epsilon) ** power, out=np.zeros_like(distances), where=available)
    sums = weights.sum(axis=1)
    return np.divide(weights, sums[:, None], out=np.zeros_like(weights), where=sums[:, None] > 0)


def neighbor_profile(indices: np.ndarray, distances: np.ndarray, scores: np.ndarray,
                     confidence: np.ndarray, k: int, power: float, epsilon: float) -> pd.DataFrame:
    """Evaluate the selected neighbors, including ties at zero distance and empty banks."""
    indices, distances = indices[:, :k], distances[:, :k]
    available = indices >= 0
    y = np.r_[scores, 0.][indices]
    c = np.r_[confidence, 0.][indices]
    normalized = normalized_neighbor_weights(c, distances, available, power, epsilon)
    sums = normalized.sum(axis=1)
    estimate = (normalized * y).sum(axis=1)
    count = available.sum(axis=1)
    return pd.DataFrame({
        "context": np.where(sums > 0, estimate, np.nan), "neighbor_count": count,
        "nearest_distance": np.where(count > 0, distances[:, 0], np.nan),
        "mean_distance": np.divide(np.where(available, distances, 0.).sum(axis=1), count,
                                   out=np.full(len(count), np.nan), where=count > 0),
        "weighted_confidence": (normalized * c).sum(axis=1),
        "weighted_dispersion": np.sqrt((normalized * (y - estimate[:, None])**2).sum(axis=1)),
    })


def unique_query_neighbors(model: dict, projected: np.ndarray, query_ids: np.ndarray,
                           config: EmotionEstimationConfig) -> pd.DataFrame:
    """Search each distinct projected test vector exactly once within a batch."""
    if not len(projected):
        raise ValueError("An inference batch cannot be empty.")
    unique, first, inverse = np.unique(projected, axis=0, return_index=True, return_inverse=True)
    index = model["index"]
    if index.n_jobs != config.knn_workers:
        index.set_params(n_jobs=config.knn_workers)
    recipe = model["recipe"]
    if np.isin(query_ids, model["reference_ids"]).any():
        unique, inverse, first = projected, np.arange(len(projected)), np.arange(len(projected))
    batch = retrieve_neighbors(model["reference_space"], model["reference_ids"], unique, query_ids[first],
                               recipe["k"], config.knn_query_batch_size, fitted_index=index)
    details = neighbor_profile(batch.indices, batch.distances, model["reference_scores"],
                               model["reference_confidence"], recipe["k"], recipe["power"], EPSILON)
    return details.iloc[inverse].reset_index(drop=True)
