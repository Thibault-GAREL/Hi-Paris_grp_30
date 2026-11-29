# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Unit tests of the label-free emotion index, on small synthetic data.

Run with `python -m tests.test_emotion_index` (no pytest needed) or with pytest.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.emotion_index import SUBMISSION_COLUMNS, EmotionIndexModel, TargetIndex
from src.models.specs import CANDIDATES, build
from src.models.train_index import check_submission


def _synthetic(n_rows: int = 4000, seed: int = 0) -> pd.DataFrame:
    """Speeches whose lexicon score = true valence + noise shrinking with length."""
    rng = np.random.default_rng(seed)
    hits = rng.integers(1, 300, n_rows)
    true_v = rng.normal(0.56, 0.03, n_rows)
    within_std = np.full(n_rows, 0.15)
    observed = true_v + rng.normal(0, within_std / np.sqrt(hits))
    return pd.DataFrame(
        {
            "id": np.arange(n_rows),
            "nrc_hit_count_log": np.log1p(hits),
            "nrc_V_mean": observed,
            "nrc_V_std": within_std,
            "nrc_A_mean": rng.normal(0.46, 0.05, n_rows),
            "nrc_A_std": within_std,
            "true_v": true_v,
        }
    )


def _lexicon_model(mode: str) -> EmotionIndexModel:
    def index(anchor: str, std: str) -> TargetIndex:
        return TargetIndex(components={anchor: 1}, anchor=anchor, anchor_std=std, mode=mode)

    return EmotionIndexModel("test", index("nrc_V_mean", "nrc_V_std"), index("nrc_A_mean", "nrc_A_std"))


def test_shrinkage_recovers_the_true_score_better_than_the_raw_one():
    df = _synthetic()
    pred = _lexicon_model("shrink").fit(df).predict(df)["valence_chunks_weighted_mean"]
    assert np.corrcoef(pred, df["true_v"])[0, 1] > np.corrcoef(df["nrc_V_mean"], df["true_v"])[0, 1]


def test_long_speeches_keep_more_of_their_own_score():
    df = _synthetic()
    index = _lexicon_model("shrink").fit(df).valence
    n = np.expm1(df["nrc_hit_count_log"].to_numpy())
    tau2 = np.asarray(index.length_tau2)[index._length_bin(n)]
    weight = tau2 / (tau2 + index._noise(df, n))  # share of its own score a speech keeps
    assert np.all((weight > 0) & (weight <= 1))
    assert np.median(weight[n > 200]) > np.median(weight[n < 10])


def test_raw_mode_without_clipping_returns_the_lexicon_unchanged():
    df = _synthetic()
    model = _lexicon_model("none")
    model.valence.winsorize = model.arousal.winsorize = False
    pred = model.fit(df).predict(df)
    assert np.allclose(pred["valence_chunks_weighted_mean"], df["nrc_V_mean"], atol=1e-9)


def test_predictions_stay_in_the_train_range():
    df = _synthetic()
    model = _lexicon_model("length_z").fit(df)
    extreme = df.copy()
    extreme["nrc_V_mean"] = 5.0  # absurd input
    pred = model.predict(extreme)["valence_chunks_weighted_mean"]
    assert pred.max() <= df["nrc_V_mean"].max() + 1e-12


def test_save_and_load_give_identical_predictions():
    df = _synthetic()
    model = _lexicon_model("shrink").fit(df)
    with tempfile.TemporaryDirectory() as tmp:
        path = model.save(Path(tmp) / "model.json")
        reloaded = EmotionIndexModel.load(path)
    pd.testing.assert_frame_equal(model.predict(df), reloaded.predict(df))


def test_length_expand_stretches_only_the_flattened_deciles():
    df = _synthetic()  # the lexicon score flattens with length (noise ~ 1 / sqrt(hits))
    index = _lexicon_model("length_expand").fit(df).valence
    n = np.expm1(df["nrc_hit_count_log"].to_numpy())
    b = index._length_bin(n)
    before = pd.Series(index._composite(df)).groupby(b).std()
    after = pd.Series(index._final(df)).groupby(b).std()
    flat = before < index.length_ref_std
    assert np.allclose(after[flat], index.length_ref_std, rtol=1e-6)  # lifted to the median spread
    assert np.allclose(after[~flat], before[~flat])  # the spread ones are untouched
    means_before = pd.Series(index._composite(df)).groupby(b).mean()
    assert np.allclose(pd.Series(index._final(df)).groupby(b).mean(), means_before)  # decile means kept


def test_pca1_weighting_gives_a_lone_noise_component_a_small_weight():
    rng = np.random.default_rng(1)
    common = rng.normal(size=5000)
    df = pd.DataFrame({"id": np.arange(5000), "nrc_hit_count_log": np.log1p(rng.integers(1, 50, 5000)),
                       "nrc_V_std": 0.15, "nrc_A_std": 0.15, "nrc_A_mean": rng.normal(size=5000),
                       "a": common + rng.normal(0, 0.3, 5000), "b": common + rng.normal(0, 0.3, 5000),
                       "nrc_V_mean": common + rng.normal(0, 0.3, 5000), "noise": rng.normal(size=5000)})
    index = TargetIndex(components={"a": 1, "b": 1, "nrc_V_mean": 1, "noise": 1}, anchor="nrc_V_mean",
                        anchor_std="nrc_V_std", mode="none", weighting="pca1").fit(df)
    w = index.learned_weights
    assert min(w["a"], w["b"], w["nrc_V_mean"]) > 5 * abs(w["noise"])


def test_every_candidate_lists_existing_feature_names():
    for name in CANDIDATES:
        cols = build(name).required_columns()
        assert "id" in cols and "nrc_hit_count_log" in cols
        assert all(c.isidentifier() for c in cols), cols


def test_submission_check_rejects_a_wrong_order():
    template = pd.DataFrame({c: [0.0, 0.0] for c in SUBMISSION_COLUMNS})
    template["id"] = [10, 11]
    good = template.copy()
    check_submission(good, template)
    bad = good.iloc[::-1].reset_index(drop=True)
    try:
        check_submission(bad, template)
    except ValueError:
        return
    raise AssertionError("a reversed id order should be rejected")


if __name__ == "__main__":
    tests = [obj for name, obj in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} tests passed")
