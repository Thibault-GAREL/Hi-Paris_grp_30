# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Unit tests of the unsupervised valence and arousal model, on synthetic data.

Run with `python -m tests.test_vad_composite` (no pytest needed) or with pytest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models import vad_composite
from src.models.vad_composite import AROUSAL_PROXIES, VALENCE_PROXIES


def synthetic(n: int = 4000, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Speeches with a hidden valence and arousal, measured by noisy proxies."""
    rng = np.random.default_rng(seed)
    valence = rng.normal(0.55, 0.04, n)
    arousal = rng.normal(0.46, 0.04, n)
    hits = rng.integers(0, 60, n)
    noise = 0.15 / np.sqrt(np.maximum(hits, 1))
    data = {
        "id": np.arange(n),
        "source": rng.choice(["assemblee", "us_congress"], n),
        "nrc_hit_count_log": np.log1p(hits),
        "nrc_V_mean": np.where(hits > 0, valence + rng.normal(0, 1, n) * noise, 0.5),
        "nrc_A_mean": np.where(hits > 0, arousal + rng.normal(0, 1, n) * noise, 0.5),
        "nrc_V_std": np.where(hits > 1, 0.15, 0.0),
        "nrc_A_std": np.where(hits > 1, 0.13, 0.0),
    }
    for column, sign in {**VALENCE_PROXIES, **AROUSAL_PROXIES}.items():
        if column in data or column.endswith("_shrunk"):
            continue
        hidden = valence if column in VALENCE_PROXIES else arousal
        data[column] = sign * (hidden - hidden.mean()) + rng.normal(0, 0.06, n)
    return pd.DataFrame(data), valence, arousal


def test_a_speech_without_lexicon_word_gets_the_prior_mean():
    features, _, _ = synthetic()
    params = vad_composite.fit_shrinkage(features, "V")
    shrunk = vad_composite.shrink(features, "V", params)
    empty = (np.expm1(features["nrc_hit_count_log"]) < 1).to_numpy()
    expected = features.loc[empty, "source"].map(lambda s: params[s]["mu"]).to_numpy()
    assert np.allclose(shrunk[empty], expected)


def test_shrinkage_brings_the_lexicon_mean_closer_to_the_truth():
    features, valence, _ = synthetic()
    params = vad_composite.fit_shrinkage(features, "V")
    raw_error = np.mean((features["nrc_V_mean"] - valence) ** 2)
    shrunk_error = np.mean((vad_composite.shrink(features, "V", params) - valence) ** 2)
    assert shrunk_error < raw_error


def test_rank_normal_gives_ties_one_score_and_keeps_the_order():
    quantiles = vad_composite.fit_quantiles(np.array([0, 0, 0, 0, 1, 2, 3, 4], float), 101)
    scores = vad_composite.rank_normal(np.array([0, 0, 2, 4, np.nan]), quantiles)
    assert scores[0] == scores[1]
    assert scores[1] < scores[2] < scores[3]
    assert np.isfinite(scores).all()


def test_the_composite_tracks_the_hidden_values_better_than_the_raw_mean():
    features, valence, arousal = synthetic()
    model = vad_composite.fit(features, n_quantiles=201)
    predictions = vad_composite.predict(features, model)
    for target, hidden, raw in (("valence_chunks_weighted_mean", valence, "nrc_V_mean"),
                                ("arousal_chunks_weighted_mean", arousal, "nrc_A_mean")):
        composite_r = np.corrcoef(predictions[target], hidden)[0, 1]
        raw_r = np.corrcoef(features[raw], hidden)[0, 1]
        assert composite_r > raw_r, (target, composite_r, raw_r)


if __name__ == "__main__":
    tests = [obj for name, obj in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} tests passed")
