# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Unsupervised estimate of speech valence and arousal from the input features.

No label is given and no pretrained model is allowed, so the targets are rebuilt
from the features alone, in two steps.

1. Denoise the lexicon mean. `nrc_V_mean` is an average over the speech's words
   found in the NRC VAD lexicon. With 2 words it is mostly noise. Empirical Bayes
   shrinks it towards the parliament's average, the more so the fewer words:
       w = tau2 / (tau2 + sigma2 / n),   estimate = mu + w * (mean - mu)
   where n is the number of lexicon words, sigma2 the spread of word scores and
   tau2 the true spread of speech means (method of moments, no label needed).

2. Aggregate. Several columns measure the same thing with their own noise (lexicon
   quantiles, extreme-word shares, positive and negative frames, exclamations...).
   Each is mapped to a normal score (rank based, robust to heavy tails), given the
   sign it should have, and the first principal component of these scores gives
   the weights. Averaging independent noisy proxies raises the correlation with
   the latent quantity they all measure.

Everything is fitted on the train split and stored in a small JSON file, so the
prediction of any file (the test set, or the 10,000 rows of the live assessment)
only applies the stored numbers.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri

# Columns combined for each target, with the sign they should have. Chosen from
# their definition in the features dictionary, never from a label. Near-duplicate
# columns (|rho| > 0.97 on the sample) are kept once, so one cluster does not
# outweigh the others.
VALENCE_PROXIES: dict[str, int] = {
    "v_shrunk": +1,                               # step 1, the denoised lexicon mean
    "nrc_V_median": +1,
    "nrc_V_fraction_above_060": +1,
    "nrc_V_fraction_below_040": -1,
    "ctx_extreme_positive_fraction": +1,
    "ctx_extreme_negative_fraction": -1,
    "ctx_negation_scope_positive_fraction": -1,   # "not good" is not positive
    "ctx_negation_scope_negative_fraction": +1,   # "not bad" is not negative
    "en_positive_frame_density": +1,
    "en_negative_frame_density": -1,
    "native_positive_frame_density": +1,
    "native_negative_frame_density": -1,
    "en_thanks_density": +1,
    "en_cooperation_density": +1,
    "en_confrontation_density": -1,
}

AROUSAL_PROXIES: dict[str, int] = {
    "a_shrunk": +1,                               # step 1, the denoised lexicon mean
    "nrc_A_median": +1,
    "nrc_A_fraction_above_060": +1,               # identical to ctx_high_arousal_fraction
    "nrc_A_fraction_below_040": -1,
    "ctx_negative_high_arousal_fraction": +1,
    "ctx_positive_high_arousal_fraction": +1,
    "ctx_lexical_emotional_magnitude_mean": +1,
    "nrc_V_mean_abs_neutral": +1,                 # strong feelings, either way
    "exclamation_density": +1,                    # stands for the 3 exclamation columns
    "repeated_punctuation_density": +1,
    "en_intensifier_density": +1,
    "en_emphasis_density": +1,
    "en_confrontation_density": +1,
    "en_negative_frame_density": +1,
    "interruption_cue_present": +1,
}

TARGET_SETUP = {
    "valence_chunks_weighted_mean": ("V", "v_shrunk", VALENCE_PROXIES),
    "arousal_chunks_weighted_mean": ("A", "a_shrunk", AROUSAL_PROXIES),
}


# --- Step 1: empirical Bayes shrinkage of the lexicon mean ----------------------


def lexicon_hits(features: pd.DataFrame) -> np.ndarray:
    """Number of words found in the NRC lexicon (the column stores log(1 + n))."""
    return np.clip(np.expm1(features["nrc_hit_count_log"].to_numpy(dtype=float)), 0.0, None)


def fit_shrinkage(features: pd.DataFrame, axis: str) -> dict[str, dict[str, float]]:
    """Prior mean, true spread and word spread of the lexicon mean, per parliament.

    Args:
        features: train rows with `source`, `nrc_hit_count_log`, `nrc_{axis}_mean`
            and `nrc_{axis}_std`.
        axis: "V" (valence) or "A" (arousal).

    Returns:
        source -> {"mu", "tau2", "sigma2"}.
    """
    params = {}
    n_all = lexicon_hits(features)
    for source, part in features.groupby("source"):
        n = n_all[part.index]
        mean = part[f"nrc_{axis}_mean"].to_numpy(dtype=float)
        std = part[f"nrc_{axis}_std"].to_numpy(dtype=float)
        has_words = n >= 1
        mu = float(np.mean(mean[has_words]))
        # Spread of single word scores, pooled over speeches long enough to measure
        # it (the column is a population std, so n / (n - 1) unbiases it).
        long = n >= 5
        sigma2 = float(np.sum(std[long] ** 2 * n[long]) / np.sum(n[long] - 1))
        # Observed spread of speech means = true spread + sampling noise.
        tau2 = float(np.var(mean[has_words]) - np.mean(sigma2 / n[has_words]))
        params[str(source)] = {"mu": mu, "tau2": max(tau2, 1e-6), "sigma2": sigma2}
    return params


def shrink(features: pd.DataFrame, axis: str, params: dict[str, dict[str, float]]) -> np.ndarray:
    """Denoised lexicon mean: mu + w * (mean - mu), w = tau2 / (tau2 + sigma2 / n)."""
    n = lexicon_hits(features)
    mean = features[f"nrc_{axis}_mean"].to_numpy(dtype=float)
    out = np.empty(len(features))
    sources = features["source"].to_numpy()
    for source, p in params.items():
        rows = sources == source
        with np.errstate(divide="ignore"):
            noise = np.where(n[rows] >= 1, p["sigma2"] / np.maximum(n[rows], 1e-9), np.inf)
        weight = p["tau2"] / (p["tau2"] + noise)
        out[rows] = p["mu"] + weight * (mean[rows] - p["mu"])
    return out


# --- Step 2: rank-normal scores and principal component weights ------------------


def fit_quantiles(values: np.ndarray, n_quantiles: int) -> list[float]:
    """Quantiles of a column on the train split, the grid of its rank-normal map."""
    grid = np.linspace(0, 1, n_quantiles)
    return np.quantile(values[np.isfinite(values)], grid).tolist()


def rank_normal(values: np.ndarray, quantiles: list[float]) -> np.ndarray:
    """Map values to normal scores through the stored train quantiles.

    Ties (for example the many zeros of a sparse density) get the middle of their
    quantile range, so they all share one score.
    """
    q = np.asarray(quantiles)
    # A missing value gets the median, so it never lands at an extreme.
    values = np.where(np.isfinite(values), values, q[len(q) // 2])
    # Position among the train quantiles: the middle of the range of equal ones.
    left = np.searchsorted(q, values, side="left")
    right = np.searchsorted(q, values, side="right")
    u = (left + right) / (2 * len(q))
    eps = 0.5 / len(q)
    return ndtri(np.clip(u, eps, 1 - eps))


def add_shrunk_columns(features: pd.DataFrame, shrinkage: dict) -> pd.DataFrame:
    """Return the features with `v_shrunk` and `a_shrunk` added."""
    return features.assign(
        v_shrunk=shrink(features, "V", shrinkage["V"]),
        a_shrunk=shrink(features, "A", shrinkage["A"]),
    )


def fit(train: pd.DataFrame, n_quantiles: int = 1001, min_loading: float = 0.05) -> dict:
    """Fit every number the prediction needs, on the train split only.

    Returns:
        A JSON-friendly dict: shrinkage per axis and parliament, and per target the
        quantiles, signs and weights of each proxy, plus the output scale.
    """
    shrinkage = {"V": fit_shrinkage(train, "V"), "A": fit_shrinkage(train, "A")}
    data = add_shrunk_columns(train, shrinkage)

    model = {"shrinkage": shrinkage, "targets": {}}
    for target, (_, base, proxies) in TARGET_SETUP.items():
        quantiles = {c: fit_quantiles(data[c].to_numpy(dtype=float), n_quantiles) for c in proxies}
        scores = np.column_stack([proxies[c] * rank_normal(data[c].to_numpy(dtype=float), quantiles[c])
                                  for c in proxies])
        corr = np.corrcoef(scores, rowvar=False)
        eigval, eigvec = np.linalg.eigh(corr)
        first = eigvec[:, -1] * np.sign(eigvec[list(proxies).index(base), -1])
        # A proxy that loads against the others is dropped rather than flipped:
        # its sign comes from its definition, not from the data.
        loadings = np.where(first >= min_loading, first, 0.0)
        weights = loadings / loadings.sum()
        composite = scores @ weights
        base_values = data[base].to_numpy(dtype=float)
        model["targets"][target] = {
            "proxies": proxies,
            "quantiles": quantiles,
            "loadings": dict(zip(proxies, first.round(4).tolist())),
            "weights": dict(zip(proxies, weights.round(6).tolist())),
            "explained_variance": float(eigval[-1] / eigval.sum()),
            "composite_mean": float(composite.mean()),
            "composite_std": float(composite.std()),
            "output_mean": float(base_values.mean()),
            "output_std": float(base_values.std()),
        }
    return model


def predict(features: pd.DataFrame, model: dict) -> pd.DataFrame:
    """Valence and arousal estimates for any feature table (one row per speech).

    The composite is put back on the scale of the denoised lexicon mean, so the
    numbers read like NRC scores (0 = negative or calm, 1 = positive or excited).
    """
    data = add_shrunk_columns(features, model["shrinkage"])
    out = pd.DataFrame({"id": features["id"].astype("int64").to_numpy()})
    for target, spec in model["targets"].items():
        composite = np.zeros(len(data))
        for column, weight in spec["weights"].items():
            if weight == 0:
                continue
            score = spec["proxies"][column] * rank_normal(data[column].to_numpy(dtype=float), spec["quantiles"][column])
            composite += weight * score
        z = (composite - spec["composite_mean"]) / spec["composite_std"]
        out[target] = spec["output_mean"] + z * spec["output_std"]
    return out


def shrunk_only(features: pd.DataFrame, model: dict) -> pd.DataFrame:
    """Step 1 alone (denoised lexicon means), to measure what step 2 adds."""
    data = add_shrunk_columns(features, model["shrinkage"])
    return pd.DataFrame({
        "id": features["id"].astype("int64").to_numpy(),
        "valence_chunks_weighted_mean": data["v_shrunk"].to_numpy(),
        "arousal_chunks_weighted_mean": data["a_shrunk"].to_numpy(),
    })


def baseline(features: pd.DataFrame) -> pd.DataFrame:
    """The raw lexicon means, the reference every improvement is compared with."""
    return pd.DataFrame({
        "id": features["id"].astype("int64").to_numpy(),
        "valence_chunks_weighted_mean": features["nrc_V_mean"].to_numpy(dtype=float),
        "arousal_chunks_weighted_mean": features["nrc_A_mean"].to_numpy(dtype=float),
    })


def save(model: dict, path: Path) -> None:
    path.write_text(json.dumps(model), encoding="utf-8")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
