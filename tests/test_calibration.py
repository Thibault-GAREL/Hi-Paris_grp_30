# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Unit tests of the calibrated lexicon and of the leaderboard probe algebra.

Run with `python -m tests.test_calibration` (no pytest needed) or with pytest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models import calibrated_lexicon
from src.models.probes import fit_curve, split_slopes

TARGET = "valence_chunks_weighted_mean"


def r2(y: np.ndarray, pred: np.ndarray) -> float:
    return float(1 - np.mean((y - pred) ** 2) / np.var(y))


def world(n: int = 200_000, seed: int = 0):
    """French and English speeches whose target follows the lexicon with its own slope."""
    rng = np.random.default_rng(seed)
    lang = np.where(rng.random(n) < 0.5, "fr", "en")
    m = 0.56 + np.where(lang == "fr", 0.09, 0.05) * rng.standard_normal(n)
    true_slope = np.where(lang == "fr", 1.4, 0.9)
    y = 0.56 + true_slope * (m - 0.56) + 0.12 * rng.standard_normal(n)
    return lang, m, y


def test_the_model_applies_one_slope_per_language_and_clips():
    train = pd.DataFrame({"nrc_V_mean": [0.4, 0.6], "nrc_A_mean": [0.4, 0.6]})
    slopes = {TARGET: {"fr": 2.0, "en": 1.0}, "arousal_chunks_weighted_mean": {"fr": 1.0, "en": 1.0}}
    model = calibrated_lexicon.fit(train, slopes, clip=True)
    test = pd.DataFrame({"id": [1, 2, 3], "source": ["assemblee", "us_congress", "senat"],
                         "nrc_V_mean": [0.6, 0.6, 1.0], "nrc_A_mean": [0.5, 0.5, 0.5]})
    out = calibrated_lexicon.predict(test, model)
    assert np.allclose(out[TARGET], [0.7, 0.6, 1.0])  # 0.5 + 2 * 0.1, 0.5 + 0.1, clipped


def test_fit_curve_recovers_the_best_global_slope():
    lang, m, y = world()
    mean = m.mean()
    points = [(a, r2(y, mean + a * (m - mean))) for a in (0.5, 1.0, 1.25)]
    c0, beta, gamma = fit_curve(points)
    best = beta / gamma
    exact = np.cov(y, m)[0, 1] / np.var(m)
    assert abs(best - exact) < 0.01
    assert abs(c0) < 0.01


def test_split_probe_recovers_the_slope_of_each_language():
    lang, m, y = world()
    mean = m.mean()
    points = [(a, r2(y, mean + a * (m - mean))) for a in (0.5, 1.0, 1.25)]
    split = np.where(lang == "fr", mean + 1.25 * (m - mean), mean)
    squares = pd.Series((m - mean) ** 2).groupby(lang).sum()
    shares = (squares / squares.sum()).to_dict()
    result = split_slopes(points, 1.25, r2(y, split), shares)
    for code in ("fr", "en"):
        rows = lang == code
        exact = np.cov(y[rows], m[rows])[0, 1] / np.var(m[rows])
        assert abs(result["slopes"][code] - exact) < 0.02, (code, result["slopes"][code], exact)
    assert result["expected_score"] > result["global_best"]


if __name__ == "__main__":
    tests = [obj for name, obj in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} tests passed")
