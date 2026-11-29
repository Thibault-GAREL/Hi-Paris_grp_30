"""The final adaptive fusion of NRC and contextual scores."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    ADAPTIVE_MAX, ADAPTIVE_SCALE, CONFIDENCE_K, CONTEXT_ONLY_MIN_QUALITY, FAR_DISTANCE_RATIO, NEUTRAL_SCORE,
)


def fuse(
    scores: pd.DataFrame, confidence: pd.Series, quality: pd.Series,
) -> pd.DataFrame:
    """Apply the validated adaptive fusion and report explicit fallback flags."""
    stat, context = (scores[name].to_numpy(dtype=float) for name in ("stat", "context"))
    tokens = scores["nrc_matched_tokens"].to_numpy(dtype=float, na_value=np.nan)
    c = confidence.clip(0, 1).fillna(0.).to_numpy()
    q = quality.clip(0, 1).fillna(0.).to_numpy()
    valid_stat = np.isfinite(stat) & (tokens > 0)
    valid_ctx = np.isfinite(context) & scores["neighbor_count"].gt(0).to_numpy()
    ratio = (scores["nearest_distance"] / scores["nearest_distance_scale"]).to_numpy()
    usable = valid_ctx & np.isfinite(ratio) & (ratio <= FAR_DISTANCE_RATIO) & (q > 0)
    raw = (1 - c) * np.where(usable, q, 0.)
    proposed = np.divide(raw, c + raw, out=np.zeros_like(raw), where=c + raw > 0)
    coverage = scores["nrc_word_coverage"].clip(0, 1).fillna(0.).to_numpy()
    n = np.where(np.isfinite(tokens), np.maximum(tokens, 0), 0.)
    lexical_evidence = coverage * n / (n + CONFIDENCE_K)
    cap = ADAPTIVE_MAX * q / (q + ADAPTIVE_SCALE) * (1 - lexical_evidence)

    use_context_alone = ~valid_stat & usable & (q >= CONTEXT_ONLY_MIN_QUALITY)
    context_weight = np.where(valid_stat, np.minimum(proposed, cap), use_context_alone.astype(float))
    stat_weight = np.where(valid_stat, 1 - context_weight, 0.)
    neutral = ~valid_stat & ~use_context_alone
    value = stat_weight * np.where(valid_stat, stat, 0.) + context_weight * np.where(valid_ctx, context, 0.)
    return pd.DataFrame({
        "prediction": np.where(neutral, NEUTRAL_SCORE, value).clip(0, 1),
        "stat_weight": stat_weight, "context_weight": context_weight, "neutral_fallback": neutral,
        "cap_applied": valid_stat & (proposed > cap), "usable_context": usable,
        "low_quality": ~usable | (q < CONTEXT_ONLY_MIN_QUALITY),
    }, index=scores.index)
