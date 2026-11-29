# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Cross-view self-training: Ridge, XGBoost & co. learn the label-free index from another view.

Why: there are no labels, so a supervised model has no target and a hyperparameter
sweep has no score. Co-training (Blum & Mitchell, 1998) provides both:

- the TEACHER is the label-free cfinal index (families B, H, G and A);
- a STUDENT model sees only the OTHER view: GloVe embeddings (family D) and the
  native-language markers (family F), minus the native twins of the teacher's inputs
  (exclamations, questions, framing, "you", negations), and learns to predict the
  teacher.

If the teacher's error is independent of the student's view (conditional
independence), then for every student g:

    E[(teacher - g)^2] = E[(a T - g)^2] + Var(teacher error)

so the student that best predicts the teacher on held-out speeches also best predicts
the true emotion T (up to the scale a). The held-out R^2 against the teacher is
therefore a legitimate criterion to compare model families and hyperparameters,
without labels and without spending leaderboard submissions.

Final prediction: equal-weight mean of the teacher's and the student's z-scores
(Dawes, 1979), calibrated like cfinal (lexicon mean, spread 1.3 / 1.6, train range),
with a linear or a Gaussian output shape (see emotion_index). Every family writes both:
cv_<family>.csv (linear) and cv_<family>_gauss.csv. The z-scores and the quantiles are
measured on held-out speeches, so they match what the test will see.

Usage:
    python -m src.models.cross_view                    # every model family
    python -m src.models.cross_view xgboost ridge      # some families
    python -m src.models.cross_view --quick xgboost    # 1-minute end-to-end check
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.config import PROJECT_ROOT, config
from src.data.feature_store import load_features
from src.models.emotion_index import (SHAPE_PROBS, SHAPES, SUBMISSION_COLUMNS, EmotionIndexModel, TargetIndex,
                                      _std, gaussian_scores, lexicon_hits)
from src.models.predict import latest_model_path
from src.models.train_index import FLOAT_FORMAT, SUBMISSIONS_DIR, TEMPLATE_FILE, check_submission
from src.run_logger import RunLogger

TEACHER = "cfinal"
TARGETS = ("valence", "arousal")
SEED = 0
HOLDOUT_FRAC = 0.2  # train speeches never seen by the students: selection + calibration
N_FIT, N_EARLY = 400_000, 50_000  # student fit rows, early-stopping rows (taken outside the holdout)
SHORT_HITS = 3  # "short" speeches for the diagnostics: at most 3 lexicon words
STUDENT_PREFIXES = ("glove_mean_", "native_")
STUDENT_EXTRA = ("log_n_words",)
# Native-language twins of the teacher's inputs (same cue read on the source text). A
# student that sees them copies the teacher instead of bringing a second view, which
# breaks the independence the selection criterion relies on.
MIRRORS = frozenset({
    "native_exclamation_sentence_fraction", "native_exclamation_first_quarter",
    "native_exclamation_last_quarter", "native_end_exclamation",
    "native_question_sentence_fraction", "native_question_first_quarter",
    "native_question_last_quarter", "native_end_question",
    "native_positive_frame_density", "native_negative_frame_density",
    "native_second_person_density", "native_address_density",
    "native_negations_density", "native_punctuation_entropy", "native_char_punctuation_fraction",
})


def _xgboost(**params) -> XGBRegressor:
    return XGBRegressor(n_estimators=3000, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                        early_stopping_rounds=50, n_jobs=-1, random_state=SEED, **params)


def _ridge(**params):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(**params))


def _hgb(**params) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(max_iter=2000, early_stopping=True, validation_fraction=0.1,
                                         n_iter_no_change=30, random_state=SEED, **params)


def _mlp(**params):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         MLPRegressor(early_stopping=True, max_iter=60, batch_size=1024,
                                      random_state=SEED, **params))


# Model family -> (factory, hyperparameter grid). Every grid point is fitted and scored.
FAMILIES: dict[str, tuple] = {
    "ridge": (_ridge, [{"alpha": 1.0}, {"alpha": 30.0}, {"alpha": 1000.0}]),
    "hgb": (_hgb, [{"max_leaf_nodes": 31, "learning_rate": 0.1},
                   {"max_leaf_nodes": 63, "learning_rate": 0.1},
                   {"max_leaf_nodes": 127, "learning_rate": 0.05}]),
    "xgboost": (_xgboost, [{"max_depth": 4, "learning_rate": 0.1, "min_child_weight": 1},
                           {"max_depth": 6, "learning_rate": 0.1, "min_child_weight": 5},
                           {"max_depth": 8, "learning_rate": 0.05, "min_child_weight": 10},
                           {"max_depth": 10, "learning_rate": 0.05, "min_child_weight": 20}]),
    "mlp": (_mlp, [{"hidden_layer_sizes": (128,), "alpha": 1e-4},
                   {"hidden_layer_sizes": (256, 128), "alpha": 1e-4}]),
}


def student_columns(names: list[str], teacher: EmotionIndexModel) -> list[str]:
    """The student's view: GloVe + native markers + length, nothing the teacher reads."""
    taken = set(teacher.required_columns())
    view = [c for c in names if c.startswith(STUDENT_PREFIXES) or c in STUDENT_EXTRA]
    return [c for c in view if c not in taken and c not in MIRRORS]


def fit_student(family: str, params: dict, X: np.ndarray, y: np.ndarray,
                X_early: np.ndarray, y_early: np.ndarray):
    """Fit one student; XGBoost stops early on rows outside its fit set and the holdout."""
    factory, _ = FAMILIES[family]
    model = factory(**params)
    if family == "xgboost":
        model.fit(X, y, eval_set=[(X_early, y_early)], verbose=False)
    else:
        model.fit(X, y)  # HGB and MLP keep their own validation slice for early stopping
    return model


@dataclass
class CrossViewModel:
    """Teacher index + one student per target, blended with equal weights."""

    name: str
    teacher: EmotionIndexModel
    columns: list[str]  # the student's view
    students: dict[str, object]  # target -> fitted estimator
    params: dict[str, dict]  # target -> chosen hyperparameters
    # Student weight in the blend: one number for both targets, or one per target.
    # 1 = equal weights; 0 = the teacher alone, exactly (its own predict, no student).
    weight: float | dict[str, float] = 1.0
    shape: str = "linear"  # output shape, as in emotion_index: "linear" or "gaussian"
    stats: dict[str, dict] = field(default_factory=dict)  # learned on the holdout

    def _weight(self, target: str) -> float:
        return float(self.weight[target] if isinstance(self.weight, dict) else self.weight)

    def _parts(self, df: pd.DataFrame, target: str) -> tuple[np.ndarray, np.ndarray]:
        teacher = getattr(self.teacher, target)._final(df)
        student = np.asarray(self.students[target].predict(df[self.columns].to_numpy(dtype="float32")),
                             dtype="float64")
        return teacher, student

    def _blend(self, teacher: np.ndarray, student: np.ndarray, target: str) -> np.ndarray:
        s = self.stats[target]
        z_teacher = (teacher - s["teacher_mean"]) / s["teacher_std"]
        z_student = (student - s["student_mean"]) / s["student_std"]
        weight = self._weight(target)
        return (z_teacher + weight * z_student) / (1.0 + weight)

    def calibrate(self, holdout: pd.DataFrame) -> CrossViewModel:
        """z-score and blend parameters, measured on speeches the students never saw."""
        for target in TARGETS:
            if self._weight(target) == 0:
                continue  # teacher alone: nothing to calibrate
            teacher, student = self._parts(holdout, target)
            self.stats[target] = {"teacher_mean": float(teacher.mean()), "teacher_std": _std(teacher),
                                  "student_mean": float(student.mean()), "student_std": _std(student)}
            blend = self._blend(teacher, student, target)
            quantiles = np.quantile(blend, SHAPE_PROBS).tolist()
            self.stats[target].update(blend_mean=float(blend.mean()), blend_std=_std(blend), quantiles=quantiles,
                                      shape_std=_std(gaussian_scores(blend, quantiles)))
        return self

    def predict_target(self, df: pd.DataFrame, target: str) -> np.ndarray:
        """Blend, then the cfinal calibration: lexicon mean, cfinal spread, train range."""
        index: TargetIndex = getattr(self.teacher, target)
        if self._weight(target) == 0:
            return index.predict(df)  # teacher alone: identical to its own submission
        s = self.stats[target]
        if self.shape not in SHAPES:
            raise ValueError(f"unknown shape {self.shape!r}, choose among {SHAPES}")
        blend = self._blend(*self._parts(df, target), target)
        if self.shape == "gaussian":
            z = gaussian_scores(blend, s["quantiles"]) / s["shape_std"]
        else:
            z = (blend - s["blend_mean"]) / s["blend_std"]
        return np.clip(index.out_mean + index.spread * index.out_std * z, index.out_min, index.out_max)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({SUBMISSION_COLUMNS[0]: df["id"].to_numpy(),
                             SUBMISSION_COLUMNS[1]: self.predict_target(df, "valence"),
                             SUBMISSION_COLUMNS[2]: self.predict_target(df, "arousal")})

    def required_columns(self) -> list[str]:
        return sorted(set(self.teacher.required_columns()) | set(self.columns))

    def save(self, path: Path) -> Path:
        """model.json (readable state) + students.joblib (the fitted estimators)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.students, path.parent / "students.joblib")
        state = {
            "kind": "cross_view", "name": self.name, "columns": self.columns, "params": self.params,
            "weight": self.weight, "shape": self.shape, "stats": self.stats, "students_file": "students.joblib",
            "teacher": {"name": self.teacher.name, "valence": self.teacher.valence.to_dict(),
                        "arousal": self.teacher.arousal.to_dict()},
        }
        path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> CrossViewModel:
        path = Path(path)
        state = json.loads(path.read_text(encoding="utf-8"))
        teacher = EmotionIndexModel(name=state["teacher"]["name"],
                                    valence=TargetIndex.from_dict(state["teacher"]["valence"]),
                                    arousal=TargetIndex.from_dict(state["teacher"]["arousal"]))
        return cls(name=state["name"], teacher=teacher, columns=state["columns"],
                   students=joblib.load(path.parent / state["students_file"]), params=state["params"],
                   weight=state["weight"], shape=state.get("shape", "linear"), stats=state["stats"])


@dataclass
class SweepData:
    """Everything the family loops share: loaded once."""

    teacher: EmotionIndexModel
    columns: list[str]
    train: pd.DataFrame
    X: np.ndarray
    targets: dict[str, np.ndarray]
    hits: np.ndarray
    fit: np.ndarray
    early: np.ndarray
    holdout: np.ndarray


def prepare(quick: bool = False) -> SweepData:
    """Load train, compute the teacher's scores, and split fit / early stopping / holdout."""
    teacher = EmotionIndexModel.load(latest_model_path(TEACHER))
    names = pq.read_schema(config.PROCESSED_DIR / "features_train.parquet").names
    columns = student_columns(names, teacher)
    train = load_features("train", sorted(set(teacher.required_columns()) | set(columns)))
    order = np.random.default_rng(SEED).permutation(len(train))
    n_holdout = int(HOLDOUT_FRAC * len(train))
    n_fit, n_early = (20_000, 5_000) if quick else (N_FIT, N_EARLY)
    rest = order[n_holdout:]
    return SweepData(
        teacher=teacher, columns=columns, train=train,
        X=train[columns].to_numpy(dtype="float32"),
        targets={t: getattr(teacher, t)._final(train) for t in TARGETS},
        hits=lexicon_hits(train),
        fit=rest[:n_fit], early=rest[n_fit:n_fit + n_early], holdout=order[:n_holdout],
    )


def _scores(y: np.ndarray, pred: np.ndarray, short: np.ndarray) -> dict[str, float]:
    return {"r2": r2_score(y, pred), "r2_short": r2_score(y[short], pred[short]),
            "r2_long": r2_score(y[~short], pred[~short]), "corr": float(np.corrcoef(y, pred)[0, 1])}


def train_family(family: str, data: SweepData, quick: bool = False) -> dict:
    """Sweep one family's grid for both targets, keep the best, write the submission."""
    name = f"cv_{family}" + ("_quick" if quick else "")
    _, grid = FAMILIES[family]
    grid = grid[:1] if quick else grid
    with RunLogger(f"emotion-index-{name}") as run:
        start = time.time()
        run.config({"teacher": TEACHER, "family": family, "grid": grid, "student_columns": data.columns,
                    "n_fit": len(data.fit), "n_early": len(data.early), "n_holdout": len(data.holdout)})
        run.log(f"view     : {len(data.columns)} student columns, none read by the teacher")
        short = data.hits[data.holdout] <= SHORT_HITS
        best: dict[str, dict] = {}
        step = 0
        for target in TARGETS:
            y = data.targets[target]
            for params in grid:
                t0 = time.time()
                model = fit_student(family, params, data.X[data.fit], y[data.fit],
                                    data.X[data.early], y[data.early])
                scores = _scores(y[data.holdout], model.predict(data.X[data.holdout]), short)
                scores["seconds"] = time.time() - t0
                run.metric(step=step, **{f"{target}/{k}": v for k, v in scores.items()})
                run.log(f"{target:8s} {params}: holdout R2 {scores['r2']:.3f} "
                        f"(short {scores['r2_short']:.3f}, long {scores['r2_long']:.3f}) in {scores['seconds']:.0f} s")
                step += 1
                if target not in best or scores["r2"] > best[target]["r2"]:
                    best[target] = {**scores, "params": params, "model": model}

        model = CrossViewModel(name=name, teacher=data.teacher, columns=data.columns,
                               students={t: best[t]["model"] for t in TARGETS},
                               params={t: best[t]["params"] for t in TARGETS})
        model.calibrate(data.train.iloc[data.holdout])
        test = load_features("test", model.required_columns())
        template = pd.read_csv(config.RAW_DIR / TEMPLATE_FILE)
        test = test.set_index("id").loc[template["id"]].reset_index()
        subs = {}
        for shape, suffix, file_name in (("gaussian", "_gauss", "model_gauss.json"), ("linear", "", "model.json")):
            model.shape = shape
            model_path = model.save(run.model_dir / file_name)
            subs[shape] = _write_submission(model.predict(test), template, f"{name}{suffix}", run)
            run.log(f"model    : {shape} shape saved to {model_path.relative_to(PROJECT_ROOT)}")
        sub = subs["linear"]

        # Label-free diagnostics: how far the blend moves away from cfinal on the test.
        base = data.teacher.predict(test)
        row = {"family": family}
        for target, col in zip(TARGETS, SUBMISSION_COLUMNS[1:]):
            row[f"{target}_corr_gauss_with_cfinal_test"] = float(np.corrcoef(subs["gaussian"][col], base[col])[0, 1])
            row.update({f"{target}_params": json.dumps(best[target]["params"]),
                        f"{target}_holdout_r2": best[target]["r2"],
                        f"{target}_holdout_r2_short": best[target]["r2_short"],
                        f"{target}_holdout_r2_long": best[target]["r2_long"],
                        f"{target}_corr_with_cfinal_test": float(np.corrcoef(sub[col], base[col])[0, 1]),
                        f"{target}_test_std": float(sub[col].std())})
        run.metric(show=True, **{k: v for k, v in row.items() if isinstance(v, float)})
        run.log(f"done     : {name}.csv and {name}_gauss.csv in {time.time() - start:.0f} s")
        run.done()
    return row


def mix(source: str, name: str, weights: dict[str, float]) -> pd.DataFrame:
    """Reuse the students of a fitted cross-view model with other per-target weights.

    No refit: the students are loaded, the blend is recalibrated on the same holdout
    (same seed), and a target with weight 0 is exactly the teacher's own prediction.
    Example: the leaderboard showed the XGBoost student helps valence (0.30 -> 0.35)
    and hurts arousal (0.37 -> 0.29), so cfinal2 keeps it for valence only.
    """
    with RunLogger(f"emotion-index-{name}") as run:
        base = CrossViewModel.load(latest_model_path(source))
        model = CrossViewModel(name=name, teacher=base.teacher, columns=base.columns,
                               students={t: m for t, m in base.students.items() if weights[t] != 0},
                               params={t: p for t, p in base.params.items() if weights[t] != 0},
                               weight=dict(weights))
        run.config({"source": source, "weights": weights, "params": model.params})
        data = prepare()
        model.calibrate(data.train.iloc[data.holdout])
        model.save(run.model_dir / "model.json")
        test = load_features("test", model.required_columns())
        template = pd.read_csv(config.RAW_DIR / TEMPLATE_FILE)
        test = test.set_index("id").loc[template["id"]].reset_index()
        sub = _write_submission(model.predict(test), template, name, run)
        run.done()
    return sub


def _write_submission(sub: pd.DataFrame, template: pd.DataFrame, name: str, run: RunLogger) -> pd.DataFrame:
    """Check, write with 6 decimals, re-check the written file, copy to outputs/submissions."""
    check_submission(sub, template)
    out = run.results_dir / f"submission_{name}.csv"
    sub.to_csv(out, index=False, float_format=FLOAT_FORMAT)
    check_submission(pd.read_csv(out), template)
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(out, SUBMISSIONS_DIR / f"{name}.csv")
    run.log(f"submit   : {SUBMISSIONS_DIR.relative_to(PROJECT_ROOT) / (name + '.csv')} (format OK)")
    return sub


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # Checked by hand: with nargs="*", Python 3.10's argparse tests the empty list (or a
    # list default) against `choices` as if it were one value, and always fails.
    parser.add_argument("families", nargs="*", help=f"among {sorted(FAMILIES)} (default: all)")
    parser.add_argument("--quick", action="store_true", help="tiny fit set and one grid point")
    parser.add_argument("--mix", metavar="NAME", help="reuse a fitted model with per-target weights")
    parser.add_argument("--source", default="cv_xgboost", help="fitted cross-view model used by --mix")
    parser.add_argument("--valence-weight", type=float, default=1.0)
    parser.add_argument("--arousal-weight", type=float, default=1.0)
    args = parser.parse_args()
    if args.mix:
        mix(args.source, args.mix, {"valence": args.valence_weight, "arousal": args.arousal_weight})
        return
    unknown = sorted(set(args.families) - set(FAMILIES))
    if unknown:
        parser.error(f"unknown families {unknown}, choose among {sorted(FAMILIES)}")
    data = prepare(args.quick)
    rows = [train_family(family, data, args.quick) for family in args.families or list(FAMILIES)]
    summary = pd.DataFrame(rows)
    summary["mean_holdout_r2"] = summary[["valence_holdout_r2", "arousal_holdout_r2"]].mean(axis=1)
    summary = summary.sort_values("mean_holdout_r2", ascending=False)
    out = PROJECT_ROOT / "outputs" / ("cross_view_summary_quick.csv" if args.quick else "cross_view_summary.csv")
    summary.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    print(summary.round(3).to_string(index=False))
    print(f"summary  : {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
