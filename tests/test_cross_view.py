# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Unit tests of the Gaussian output shape and of the cross-view (teacher-student) model.

Run with `python -m tests.test_cross_view` (no pytest needed) or with pytest.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, spearmanr

from src.models.cross_view import MIRRORS, CrossViewModel, fit_student, student_columns
from src.models.emotion_index import EmotionIndexModel, TargetIndex, gaussian_scores
from src.models.specs import build


def _heavy_tailed(n_rows: int = 6000, seed: int = 0) -> pd.DataFrame:
    """Lexicon scores with heavy tails (a few extreme interjections), plus a second view."""
    rng = np.random.default_rng(seed)
    true = rng.standard_t(df=3, size=(n_rows, 2)) * 0.05
    view = np.column_stack([true[:, 0], true[:, 1], rng.normal(size=n_rows)]) + rng.normal(0, 0.03, (n_rows, 3))
    return pd.DataFrame({
        "id": np.arange(n_rows),
        "nrc_hit_count_log": np.log1p(rng.integers(1, 200, n_rows)),
        "nrc_V_mean": np.clip(0.56 + true[:, 0] + rng.normal(0, 0.02, n_rows), 0, 1),
        "nrc_V_std": 0.15,
        "nrc_A_mean": np.clip(0.46 + true[:, 1] + rng.normal(0, 0.02, n_rows), 0, 1),
        "nrc_A_std": 0.15,
        "glove_mean_00": view[:, 0], "glove_mean_01": view[:, 1], "glove_mean_02": view[:, 2],
    })


def _lexicon_model(shape: str, spread: float = 1.3) -> EmotionIndexModel:
    def index(anchor: str, std: str) -> TargetIndex:
        return TargetIndex(components={anchor: 1}, anchor=anchor, anchor_std=std, mode="none",
                           spread=spread, shape=shape)

    return EmotionIndexModel("test", index("nrc_V_mean", "nrc_V_std"), index("nrc_A_mean", "nrc_A_std"))


def test_gaussian_shape_keeps_the_order_mean_and_spread_but_not_the_tails():
    df = _heavy_tailed()
    linear = _lexicon_model("linear").fit(df).predict(df)["valence_chunks_weighted_mean"]
    model = _lexicon_model("gaussian").fit(df)
    gauss = model.predict(df)["valence_chunks_weighted_mean"]
    asked_std = model.valence.spread * model.valence.out_std
    assert spearmanr(linear, gauss).statistic > 0.999  # same order
    assert abs(gauss.mean() - linear.mean()) < 0.003
    # The Gaussian output gets exactly the spread asked for; the linear one loses a bit of
    # it, because its heavy tails get clipped at the train range.
    assert abs(gauss.std() / asked_std - 1) < 0.01 and linear.std() < gauss.std()
    assert kurtosis(linear) > 1.0 and abs(kurtosis(gauss)) < 0.3  # heavy tails -> normal tails


def test_gaussian_score_does_not_depend_on_the_batch():
    df = _heavy_tailed()
    model = _lexicon_model("gaussian").fit(df)
    full = model.predict(df)["arousal_chunks_weighted_mean"].to_numpy()
    part = model.predict(df.iloc[:100])["arousal_chunks_weighted_mean"].to_numpy()
    assert np.allclose(full[:100], part)


def test_gaussian_scores_give_equal_ranks_to_tied_values():
    quantiles = [0.0, 0.5, 0.5, 0.5, 1.0]  # a mass point at 0.5
    z = gaussian_scores(np.array([0.5, 0.5]), quantiles)
    assert z[0] == z[1]


def test_student_view_reads_nothing_the_teacher_reads():
    teacher = build("cfinal")
    names = teacher.required_columns() + sorted(MIRRORS) + ["glove_mean_00", "native_laughter_cue", "log_n_words"]
    view = student_columns(names, teacher)
    assert set(view) == {"glove_mean_00", "native_laughter_cue", "log_n_words"}


def test_cross_view_save_and_load_give_identical_predictions_for_both_shapes():
    df = _heavy_tailed()
    teacher = _lexicon_model("linear").fit(df)
    columns = ["glove_mean_00", "glove_mean_01", "glove_mean_02"]
    X = df[columns].to_numpy(dtype="float32")
    students = {}
    for target in ("valence", "arousal"):
        y = getattr(teacher, target)._final(df)
        students[target] = fit_student("ridge", {"alpha": 1.0}, X[:4000], y[:4000], X[4000:5000], y[4000:5000])
    model = CrossViewModel("cv_test", teacher, columns, students, params={}).calibrate(df.iloc[5000:])
    for shape in ("linear", "gaussian"):
        model.shape = shape
        with tempfile.TemporaryDirectory() as tmp:
            reloaded = CrossViewModel.load(model.save(Path(tmp) / "model.json"))
            pd.testing.assert_frame_equal(model.predict(df), reloaded.predict(df))
        pred = model.predict(df)["valence_chunks_weighted_mean"]
        assert pred.between(0, 1).all()


def test_zero_student_weight_gives_exactly_the_teacher():
    df = _heavy_tailed()
    teacher = _lexicon_model("linear").fit(df)
    columns = ["glove_mean_00", "glove_mean_01", "glove_mean_02"]
    X = df[columns].to_numpy(dtype="float32")
    y = teacher.valence._final(df)
    student = fit_student("ridge", {"alpha": 1.0}, X[:4000], y[:4000], X[4000:5000], y[4000:5000])
    model = CrossViewModel("cv_mix", teacher, columns, {"valence": student}, params={},
                           weight={"valence": 1.0, "arousal": 0.0}).calibrate(df.iloc[5000:])
    pred, alone = model.predict(df), teacher.predict(df)
    assert np.array_equal(pred["arousal_chunks_weighted_mean"], alone["arousal_chunks_weighted_mean"])
    assert not np.allclose(pred["valence_chunks_weighted_mean"], alone["valence_chunks_weighted_mean"])


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
