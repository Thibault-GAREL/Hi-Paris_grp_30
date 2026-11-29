# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""cfinal3: the teacher splits its arousal so the student only learns what it can see.

Leaderboard facts (interim): the XGBoost student of `cross_view` lifted valence from
0.30 to 0.35 but dropped arousal from 0.37 to 0.29. cfinal's arousal averages two
halves: a VOCABULARY half (lexicon arousal, activating words, anger, extremity,
magnitude) and a FORM half (exclamations, questions, "you", confrontation,
intensifiers). The student sees GloVe and native markers only, so it learns the
vocabulary half; blending it with the whole teacher over-weights vocabulary and
under-weights the form cues that made arousal climb from 0.13 to 0.37.

cfinal3 changes ONE thing compared with cfinal2 (valence of cv_xgboost, arousal of
cfinal): the vocabulary half of arousal is replaced by its denoised version, the
equal-weight mean of its own z-score and of an XGBoost student trained on it, rescaled
to the vocabulary half's own mean and spread. The form half is untouched, and the two
halves keep exactly the balance they have in cfinal. With a student weight of 0 the
arousal is cfinal's, which `build` checks on the holdout.

Usage:
    python -m src.models.split_view            # fits the arousal student (~5 min), writes cfinal3
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from src.config import config
from src.data.feature_store import load_features
from src.models.cross_view import CrossViewModel, _write_submission, fit_student, prepare
from src.models.emotion_index import SUBMISSION_COLUMNS, TargetIndex, _std
from src.models.predict import latest_model_path
from src.models.specs import A_ADDRESS, A_ANGER, A_CONFRONT, A_EXCLAIM, A_EXTREMITY, A_HIGH, A_INTENSITY, A_LEX, \
    A_MAGNITUDE, A_QUESTION
from src.models.train_index import TEMPLATE_FILE
from src.run_logger import RunLogger

NAME = "cfinal3"
VALENCE_SOURCE = "cfinal2"  # valence = cv_xgboost's, already scored 0.35
STUDENT_PARAMS = {"max_depth": 10, "learning_rate": 0.05, "min_child_weight": 20}  # best arousal grid point
VOCABULARY = [A_LEX, A_HIGH, A_ANGER, A_EXTREMITY, A_MAGNITUDE]  # lexicon-based half (families B, H)
FORM = [A_EXCLAIM, A_QUESTION, A_ADDRESS, A_CONFRONT, A_INTENSITY]  # how the speech is delivered (A, G)


def _block(components: list[str]) -> TargetIndex:
    return TargetIndex(components={c: 1 for c in components}, anchor="nrc_A_mean", anchor_std="nrc_A_std", mode="none")


@dataclass
class SplitArousalModel:
    """Valence of a cross-view model + arousal = (denoised vocabulary half + form half) / 2."""

    name: str
    valence_model: CrossViewModel
    output: TargetIndex  # cfinal's arousal index: lexicon mean, spread 1.6, train range
    vocabulary: TargetIndex
    form: TargetIndex
    columns: list[str]
    student: object
    weight: float = 1.0  # student weight inside the vocabulary half
    stats: dict[str, float] = field(default_factory=dict)  # learned on the holdout

    def _composite(self, df: pd.DataFrame) -> np.ndarray:
        s = self.stats
        vocab = self.vocabulary._final(df)
        student = np.asarray(self.student.predict(df[self.columns].to_numpy(dtype="float32")), dtype="float64")
        z_vocab = (vocab - s["vocab_mean"]) / s["vocab_std"]
        z_student = (student - s["student_mean"]) / s["student_std"]
        denoised = (z_vocab + self.weight * z_student) / (1.0 + self.weight)
        # Back to the vocabulary half's own scale, so the two halves keep cfinal's balance.
        vocab_denoised = s["vocab_mean"] + s["vocab_std"] * (denoised - s["denoised_mean"]) / s["denoised_std"]
        return (vocab_denoised + self.form._final(df)) / 2.0

    def calibrate(self, holdout: pd.DataFrame) -> SplitArousalModel:
        vocab = self.vocabulary._final(holdout)
        student = np.asarray(self.student.predict(holdout[self.columns].to_numpy(dtype="float32")), dtype="float64")
        self.stats = {"vocab_mean": float(vocab.mean()), "vocab_std": _std(vocab),
                      "student_mean": float(student.mean()), "student_std": _std(student),
                      "denoised_mean": 0.0, "denoised_std": 1.0}
        z_vocab = (vocab - self.stats["vocab_mean"]) / self.stats["vocab_std"]
        z_student = (student - self.stats["student_mean"]) / self.stats["student_std"]
        denoised = (z_vocab + self.weight * z_student) / (1.0 + self.weight)
        self.stats.update(denoised_mean=float(denoised.mean()), denoised_std=_std(denoised))
        composite = self._composite(holdout)
        self.stats.update(final_mean=float(composite.mean()), final_std=_std(composite))
        return self

    def predict_arousal(self, df: pd.DataFrame) -> np.ndarray:
        o, s = self.output, self.stats
        z = (self._composite(df) - s["final_mean"]) / s["final_std"]
        return np.clip(o.out_mean + o.spread * o.out_std * z, o.out_min, o.out_max)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({SUBMISSION_COLUMNS[0]: df["id"].to_numpy(),
                             SUBMISSION_COLUMNS[1]: self.valence_model.predict_target(df, "valence"),
                             SUBMISSION_COLUMNS[2]: self.predict_arousal(df)})

    def required_columns(self) -> list[str]:
        return sorted(set(self.valence_model.required_columns()) | set(self.columns)
                      | set(_columns(self.vocabulary)) | set(_columns(self.form)))

    def save(self, path: Path) -> Path:
        """model.json + arousal_student.joblib here, the valence model in ./valence/."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.valence_model.save(path.parent / "valence" / "model.json")
        joblib.dump(self.student, path.parent / "arousal_student.joblib")
        state = {"kind": "split_view", "name": self.name, "columns": self.columns, "weight": self.weight,
                 "stats": self.stats, "output": self.output.to_dict(), "vocabulary": self.vocabulary.to_dict(),
                 "form": self.form.to_dict(), "student_params": STUDENT_PARAMS,
                 "student_file": "arousal_student.joblib", "valence_model": "valence/model.json"}
        path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> SplitArousalModel:
        path = Path(path)
        state = json.loads(path.read_text(encoding="utf-8"))
        return cls(name=state["name"], valence_model=CrossViewModel.load(path.parent / state["valence_model"]),
                   output=TargetIndex.from_dict(state["output"]),
                   vocabulary=TargetIndex.from_dict(state["vocabulary"]), form=TargetIndex.from_dict(state["form"]),
                   columns=state["columns"], student=joblib.load(path.parent / state["student_file"]),
                   weight=state["weight"], stats=state["stats"])


def _columns(index: TargetIndex) -> list[str]:
    """Feature columns one index reads (same rule as EmotionIndexModel.required_columns)."""
    names = {index.anchor, index.anchor_std, "id"}
    for expr in index.components:
        names.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expr))
    return sorted(names)


def build() -> pd.DataFrame:
    """Fit the vocabulary student, check the weight-0 identity, write cfinal3."""
    with RunLogger(f"emotion-index-{NAME}") as run:
        start = time.time()
        valence_model = CrossViewModel.load(latest_model_path(VALENCE_SOURCE))
        data = prepare()
        train = data.train
        cfinal_arousal: TargetIndex = data.teacher.arousal
        missing = set(_columns(_block(VOCABULARY)) + _columns(_block(FORM))) - set(train.columns)
        if missing:
            raise ValueError(f"train table lacks {sorted(missing)}")
        vocabulary, form = _block(VOCABULARY).fit(train), _block(FORM).fit(train)

        # The two halves must rebuild cfinal's arousal composite exactly.
        rebuilt = (vocabulary._final(train) + form._final(train)) / 2.0
        gap = float(np.max(np.abs(rebuilt - cfinal_arousal._final(train))))
        run.log(f"check    : (vocabulary + form) / 2 vs cfinal arousal composite, max gap {gap:.2e}")
        # Features are stored as float32 (7 significant digits): sums of 10 z-scores of up
        # to ~20 differ by ~1e-6 depending on the order of operations. A logic error
        # would show gaps of order 0.1.
        if gap > 1e-5:
            raise ValueError(f"the two halves do not rebuild cfinal's arousal (gap {gap})")

        y = vocabulary._final(train)
        run.config({"valence_source": VALENCE_SOURCE, "student_params": STUDENT_PARAMS,
                    "vocabulary": VOCABULARY, "form": FORM, "student_columns": data.columns})
        t0 = time.time()
        student = fit_student("xgboost", STUDENT_PARAMS, data.X[data.fit], y[data.fit],
                              data.X[data.early], y[data.early])
        pred = student.predict(data.X[data.holdout])
        r2 = r2_score(y[data.holdout], pred)
        run.metric(show=True, **{"arousal_vocabulary/holdout_r2": r2, "arousal_vocabulary/seconds": time.time() - t0})

        holdout = train.iloc[data.holdout]
        model = SplitArousalModel(NAME, valence_model, cfinal_arousal, vocabulary, form, data.columns, student)
        zero = SplitArousalModel(NAME, valence_model, cfinal_arousal, vocabulary, form, data.columns, student,
                                 weight=0.0).calibrate(holdout)
        gap0 = float(np.corrcoef(zero._composite(holdout), cfinal_arousal._final(holdout))[0, 1])
        run.log(f"check    : with student weight 0, corr with cfinal arousal composite = {gap0:.6f}")
        if gap0 < 0.999999:
            raise ValueError("weight 0 does not give back cfinal's arousal")
        model.calibrate(holdout)
        model_path = model.save(run.model_dir / "model.json")

        test = load_features("test", model.required_columns())
        template = pd.read_csv(config.RAW_DIR / TEMPLATE_FILE)
        test = test.set_index("id").loc[template["id"]].reset_index()
        sub = _write_submission(model.predict(test), template, NAME, run)
        run.log(f"model    : {model_path} in {time.time() - start:.0f} s")
        run.done()
    return sub


if __name__ == "__main__":
    build()
