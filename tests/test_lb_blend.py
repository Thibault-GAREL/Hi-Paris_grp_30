# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Unit tests of the leaderboard blend (src.models.lb_blend), with fake members and no files.

Run with `python -m tests.test_lb_blend` (no pytest needed) or with pytest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.emotion_index import SUBMISSION_COLUMNS
from src.models.lb_blend import LbBlendModel

V, A = SUBMISSION_COLUMNS[1:]


class FakeMember:
    """Stands for a fitted model: valence = v0 + scale * column, arousal = a0 - scale * column."""

    def __init__(self, column: str, v0: float, a0: float, scale: float):
        self.column, self.v0, self.a0, self.scale = column, v0, a0, scale

    def required_columns(self) -> list[str]:
        return ["id", self.column]

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        x = df[self.column].to_numpy(dtype="float64")
        return pd.DataFrame({"id": df["id"].to_numpy(), V: self.v0 + self.scale * x, A: self.a0 - self.scale * x})


def _targets(n_weights: int = 2) -> dict[str, dict]:
    valence = {"weights": [1.0, -0.5], "member_means": [0.5, 0.6], "blend_std": 0.2, "out_mean": 0.56,
               "out_std": 0.1, "range": [0.2, 0.9]}
    arousal = {"weights": [0.5, 2.0], "member_means": [0.4, 0.45], "blend_std": 0.5, "out_mean": 0.46,
               "out_std": 0.1, "range": [0.2, 0.9]}
    valence["weights"] = (valence["weights"] + [0.3])[:n_weights]
    return {"valence": valence, "arousal": arousal}


def _model() -> LbBlendModel:
    members = {"a": FakeMember("x", 0.5, 0.4, 0.1), "b": FakeMember("y", 0.6, 0.45, 0.2)}
    return LbBlendModel(name="test", members=members, paths={}, targets=_targets())


def _speeches() -> pd.DataFrame:
    return pd.DataFrame({"id": [7, 3, 5], "x": [0.0, 1.0, -1.0], "y": [0.5, -0.5, 1.0]})


def test_blend_follows_the_formula_row_by_row():
    # By hand: valence members a = [0.5, 0.6, 0.4], b = [0.7, 0.5, 0.8];
    # sum w (m - mean) = [-0.05, 0.15, -0.2], / 0.2 * 0.1 + 0.56 = [0.535, 0.635, 0.46].
    # Arousal members a = [0.4, 0.3, 0.5], b = [0.35, 0.55, 0.25];
    # sum w (m - mean) = [-0.2, 0.15, -0.35], / 0.5 * 0.1 + 0.46 = [0.42, 0.49, 0.39].
    pred = _model().predict(_speeches())
    assert list(pred.columns) == SUBMISSION_COLUMNS
    assert pred["id"].tolist() == [7, 3, 5]
    assert np.allclose(pred[V], [0.535, 0.635, 0.46], rtol=0, atol=1e-12)
    assert np.allclose(pred[A], [0.42, 0.49, 0.39], rtol=0, atol=1e-12)


def test_output_is_clipped_to_the_range():
    extreme = pd.DataFrame({"id": [1, 2], "x": [100.0, -100.0], "y": [0.0, 0.0]})
    pred = _model().predict(extreme)  # unclipped: valence 5.56 / -4.44, arousal -0.54 / 1.46
    assert pred[V].tolist() == [0.9, 0.2]
    assert pred[A].tolist() == [0.2, 0.9]


def test_a_speech_gets_the_same_score_in_any_batch():
    model, df = _model(), _speeches()
    full = model.predict(df)
    for i in range(len(df)):
        alone = model.predict(df.iloc[[i]])
        assert np.array_equal(alone[[V, A]].to_numpy(), full.iloc[[i]][[V, A]].to_numpy())


def test_required_columns_are_the_members_union_with_id():
    assert _model().required_columns() == ["id", "x", "y"]


def test_a_spec_without_one_weight_per_member_is_rejected():
    members = {"a": FakeMember("x", 0.5, 0.4, 0.1), "b": FakeMember("y", 0.6, 0.45, 0.2)}
    try:
        LbBlendModel(name="test", members=members, paths={}, targets=_targets(n_weights=3))
    except ValueError:
        return
    raise AssertionError("3 valence weights for 2 members should be rejected")


if __name__ == "__main__":
    tests = [obj for name, obj in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} tests passed")
