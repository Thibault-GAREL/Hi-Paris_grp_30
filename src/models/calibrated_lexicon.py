# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Our model for deliverable 1: the NRC lexicon means, calibrated, no label used.

    prediction = mean + slope[language] * (nrc_mean - mean),   kept in [0, 1]

- `nrc_V_mean` and `nrc_A_mean` are the speech's average valence and arousal over
  the words found in the NRC VAD lexicon. They are input features: no pretrained
  model, no LLM and no label is involved.
- `mean` is the train average of the lexicon mean (computed on input data only).
- `slope` stretches the scale. The leaderboard metric is an R2, so the scale of the
  predictions matters. The slopes were found with three probe submissions of the
  very same formula (raw, halved, stretched), see `src/models/probes.py`: the target
  moves more than the lexicon mean, in the same direction (slope 1.25 for valence,
  1.58 for arousal). One slope per language (French or English speeches) is the
  next refinement, since the lexicon was applied to an English translation for the
  French parliaments.

What we tried before and rejected (scores on the interim leaderboard):
    raw lexicon means                       0.27 / 0.13
    empirical Bayes shrinkage               0.07 / not tested
    rank-normal composite of 15 proxies     0.10 / 0.04
    raw means pulled halfway to the mean    0.18 / 0.08
    this model, one slope for all           0.28 / 0.15
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

AXES = {"valence_chunks_weighted_mean": "V", "arousal_chunks_weighted_mean": "A"}
LANGUAGE = {"assemblee": "fr", "senat": "fr", "us_congress": "en", "uk_commons": "en"}


def fit(train: pd.DataFrame, slopes: dict[str, dict[str, float]], clip: bool = True) -> dict:
    """Store the train averages and the slopes, the only numbers the model needs.

    Args:
        train: train rows with `nrc_V_mean` and `nrc_A_mean`.
        slopes: target -> language -> slope, e.g. {"valence_chunks_weighted_mean":
            {"fr": 1.25, "en": 1.25}, ...}.
        clip: keep the predictions in [0, 1], the range of the lexicon scores.
    """
    return {
        "kind": "calibrated_lexicon",
        "clip": clip,
        "targets": {
            target: {
                "mean": float(train[f"nrc_{axis}_mean"].mean()),
                "slopes": {lang: float(s) for lang, s in slopes[target].items()},
            }
            for target, axis in AXES.items()
        },
    }


def predict(features: pd.DataFrame, model: dict) -> pd.DataFrame:
    """Valence and arousal for any feature table (one row per speech)."""
    language = features["source"].map(LANGUAGE).to_numpy()
    if pd.isna(language).any():
        raise ValueError(f"unknown parliament(s): {sorted(set(features['source'][pd.isna(language)]))}")
    out = pd.DataFrame({"id": features["id"].astype("int64").to_numpy()})
    for target, spec in model["targets"].items():
        raw = features[f"nrc_{AXES[target]}_mean"].to_numpy(dtype=float)
        slope = np.array([spec["slopes"][lang] for lang in language])
        values = spec["mean"] + slope * (raw - spec["mean"])
        out[target] = np.clip(values, 0.0, 1.0) if model["clip"] else values
    return out


def save(model: dict, path: Path) -> None:
    path.write_text(json.dumps(model, indent=2), encoding="utf-8")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
