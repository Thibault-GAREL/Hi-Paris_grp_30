# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Lead 1: a student that READS the text, trained from scratch (no pre-trained model).

The GloVe student of `cross_view` lifted valence from 0.30 to 0.35: reading the meaning
of ALL words, not only the ~20 000 lexicon words, helps. This student goes one step
further: TF-IDF of words and word pairs of the SOURCE text (French for the Assemblée
and the Sénat, so no translation in between), then a Ridge regression on the teacher's
valence (cfinal). Everything is learned on our own train speeches.

Two candidates, arousal = cfinal's in both (so they compare with cfinal2 on valence):
- cv_tfidf:        valence = mean of the z-scores of the teacher and the text student;
- cv_glove_tfidf:  valence = mean of the teacher, the GloVe student and the text student.

Memory: only the rows used (400 000 fit + the 20 % holdout) are vectorized, in chunks.

Usage:
    python -m src.models.text_view
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline

from src.config import PROJECT_ROOT, config
from src.data.feature_store import load_features
from src.models.cross_view import CrossViewModel, _write_submission, prepare
from src.models.emotion_index import SUBMISSION_COLUMNS, EmotionIndexModel, TargetIndex, _std
from src.models.predict import latest_model_path
from src.models.train_index import TEMPLATE_FILE
from src.run_logger import RunLogger

TEXT = "clean_text"
GLOVE_SOURCE = "cfinal2"  # its valence student is the GloVe XGBoost already scored (0.35)
ALPHAS = [1.0, 4.0]
CHUNK = 50_000


def text_pipeline(alpha: float) -> Pipeline:
    """Words and word pairs, hashed (no vocabulary to store), TF-IDF, Ridge."""
    return Pipeline([
        ("hash", HashingVectorizer(n_features=2**20, ngram_range=(1, 2), alternate_sign=False, norm=None,
                                   dtype=np.float32)),
        ("tfidf", TfidfTransformer(sublinear_tf=True)),
        ("ridge", Ridge(alpha=alpha, solver="sag", max_iter=40, tol=1e-3, random_state=0)),
    ])


def hashed_rows(path: Path, keep: np.ndarray, ids: np.ndarray | None = None) -> tuple[sp.csr_matrix, np.ndarray]:
    """Hashed counts of the kept row positions, read in chunks; checks the ids if given."""
    hasher = text_pipeline(1.0).named_steps["hash"]
    wanted = np.zeros(len(ids) if ids is not None else keep.max() + 1, dtype=bool)
    wanted[keep] = True
    blocks, positions, start = [], [], 0
    for chunk in pd.read_csv(path, usecols=["id", TEXT], chunksize=CHUNK, dtype={"id": str}):
        stop = start + len(chunk)
        if ids is not None and not (chunk["id"].to_numpy() == ids[start:stop]).all():
            raise ValueError("feature store and CSV rows are not aligned")
        mask = wanted[start:stop] if start < len(wanted) else np.zeros(len(chunk), dtype=bool)
        if mask.any():
            blocks.append(hasher.transform(chunk[TEXT].fillna("").astype(str).to_numpy()[mask]))
            positions.append(np.arange(start, stop)[mask])
        start = stop
    order = np.concatenate(positions)
    return sp.vstack(blocks).tocsr(), order


@dataclass
class TextBlendModel:
    """Valence = equal-weight mean of z(teacher) and z(each student); arousal = the teacher's."""

    name: str
    teacher: EmotionIndexModel
    students: dict[str, object]  # "glove" -> tabular estimator, "text" -> text pipeline
    glove_columns: list[str]
    stats: dict[str, float] = field(default_factory=dict)

    def _scores(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        out = {"teacher": self.teacher.valence._final(df)}
        if "glove" in self.students:
            X = df[self.glove_columns].to_numpy(dtype="float32")
            out["glove"] = np.asarray(self.students["glove"].predict(X), dtype="float64")
        if "text" in self.students:
            out["text"] = np.asarray(self.students["text"].predict(df[TEXT].fillna("").astype(str).to_numpy()),
                                     dtype="float64")
        return out

    def _blend(self, scores: dict[str, np.ndarray]) -> np.ndarray:
        zs = [(v - self.stats[f"{k}_mean"]) / self.stats[f"{k}_std"] for k, v in scores.items()]
        return np.mean(zs, axis=0)

    def calibrate(self, scores: dict[str, np.ndarray]) -> TextBlendModel:
        for k, v in scores.items():
            self.stats[f"{k}_mean"], self.stats[f"{k}_std"] = float(v.mean()), _std(v)
        blend = self._blend(scores)
        self.stats["blend_mean"], self.stats["blend_std"] = float(blend.mean()), _std(blend)
        return self

    def predict_valence_from_scores(self, scores: dict[str, np.ndarray]) -> np.ndarray:
        index: TargetIndex = self.teacher.valence
        z = (self._blend(scores) - self.stats["blend_mean"]) / self.stats["blend_std"]
        return np.clip(index.out_mean + index.spread * index.out_std * z, index.out_min, index.out_max)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({SUBMISSION_COLUMNS[0]: df["id"].to_numpy(),
                             SUBMISSION_COLUMNS[1]: self.predict_valence_from_scores(self._scores(df)),
                             SUBMISSION_COLUMNS[2]: self.teacher.arousal.predict(df)})

    def required_columns(self) -> list[str]:
        cols = set(self.teacher.required_columns()) | {TEXT}
        return sorted(cols | (set(self.glove_columns) if "glove" in self.students else set()))

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.students, path.parent / "students.joblib")
        state = {"kind": "text_blend", "name": self.name, "glove_columns": self.glove_columns, "stats": self.stats,
                 "students": sorted(self.students), "students_file": "students.joblib",
                 "teacher": {"name": self.teacher.name, "valence": self.teacher.valence.to_dict(),
                             "arousal": self.teacher.arousal.to_dict()}}
        path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> TextBlendModel:
        path = Path(path)
        state = json.loads(path.read_text(encoding="utf-8"))
        teacher = EmotionIndexModel(name=state["teacher"]["name"],
                                    valence=TargetIndex.from_dict(state["teacher"]["valence"]),
                                    arousal=TargetIndex.from_dict(state["teacher"]["arousal"]))
        return cls(name=state["name"], teacher=teacher, students=joblib.load(path.parent / state["students_file"]),
                   glove_columns=state["glove_columns"], stats=state["stats"])


def build() -> None:
    start = time.time()
    data = prepare()  # same seed, same holdout as the GloVe student
    teacher, train = data.teacher, data.train
    y = teacher.valence._final(train)
    ids = train["id"].astype(str).to_numpy() if "id" in train else None
    if ids is None:
        ids = load_features("train", ["id"])["id"].astype(str).to_numpy()
    fit_rows = np.concatenate([data.fit, data.early])  # Ridge needs no early stopping
    keep = np.concatenate([fit_rows, data.holdout])
    counts, order = hashed_rows(config.RAW_DIR / "x_train_final.csv", keep, ids)
    where = pd.Series(np.arange(len(order)), index=order)
    X_fit, X_hold = counts[where[fit_rows].to_numpy()], counts[where[data.holdout].to_numpy()]
    print(f"text     : {X_fit.shape[0]:,} fit + {X_hold.shape[0]:,} holdout speeches hashed "
          f"({counts.nnz / 1e6:.0f} M non-zeros) in {time.time() - start:.0f} s")

    best = None
    for alpha in ALPHAS:
        t0 = time.time()
        pipe = text_pipeline(alpha)
        tfidf = pipe.named_steps["tfidf"].fit(X_fit)
        ridge = pipe.named_steps["ridge"].fit(tfidf.transform(X_fit), y[fit_rows])
        pred = ridge.predict(tfidf.transform(X_hold))
        r2 = r2_score(y[data.holdout], pred)
        print(f"student  : alpha {alpha}: holdout R2 vs teacher {r2:.3f} in {time.time() - t0:.0f} s")
        if best is None or r2 > best[0]:
            best = (r2, alpha, pipe, pred)
    r2, alpha, text_student, text_hold = best

    glove_model = CrossViewModel.load(latest_model_path(GLOVE_SOURCE))
    holdout = train.iloc[data.holdout]
    hold_scores = {"teacher": y[data.holdout], "text": text_hold,
                   "glove": np.asarray(glove_model.students["valence"].predict(
                       holdout[glove_model.columns].to_numpy(dtype="float32")), dtype="float64")}

    template = pd.read_csv(config.RAW_DIR / TEMPLATE_FILE)
    test_texts = pd.concat(pd.read_csv(config.RAW_DIR / "x_test_final.csv", usecols=["id", TEXT], chunksize=CHUNK,
                                       dtype={"id": str}))
    for name, members in (("cv_tfidf", ("text",)), ("cv_glove_tfidf", ("glove", "text"))):
        with RunLogger(f"emotion-index-{name}") as run:
            students = {m: (text_student if m == "text" else glove_model.students["valence"]) for m in members}
            model = TextBlendModel(name, teacher, students, glove_model.columns)
            model.calibrate({k: hold_scores[k] for k in ("teacher", *members)})
            run.config({"members": ["teacher", *members], "text_alpha": alpha, "text_holdout_r2": r2})
            run.metric(show=True, **{"text_student/holdout_r2": r2, "text_student/alpha": alpha})
            model.save(run.model_dir / "model.json")
            test = load_features("test", sorted(set(model.required_columns()) - {TEXT}))
            test["id"] = test["id"].astype(str)
            test = test.merge(test_texts, on="id", how="left")
            test = test.set_index("id").loc[template["id"].astype(str)].reset_index()
            sub = model.predict(test)
            sub["id"] = template["id"].to_numpy()
            _write_submission(sub, template, name, run)
            run.done()
    print(f"done     : cv_tfidf and cv_glove_tfidf in {time.time() - start:.0f} s")


if __name__ == "__main__":
    build()
