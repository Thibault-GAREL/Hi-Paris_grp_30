# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Fit an emotion-index candidate on the train split and write a leaderboard file.

Steps: load only the needed columns of the parquet feature store, fit the candidate
(no labels: z-score parameters, noise curve, length deciles), save it as JSON, predict
the test split, check the submission format against the organizers' template, write
the CSV. Everything is logged with RunLogger (run.log + MLflow).

Usage:
    python -m src.models.train_index c1_shrink           # one candidate
    python -m src.models.train_index c1_shrink c5_length_z c6_all_families_raw
"""

from __future__ import annotations

import argparse
import shutil
import time

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, config
from src.data.feature_store import load_features
from src.models.emotion_index import SUBMISSION_COLUMNS, EmotionIndexModel
from src.models.specs import CANDIDATES, build
from src.run_logger import RunLogger

SUBMISSIONS_DIR = PROJECT_ROOT / "outputs" / "submissions"
TEMPLATE_FILE = "y_test_zero.csv"
FLOAT_FORMAT = "%.6f"


def check_submission(sub: pd.DataFrame, template: pd.DataFrame) -> None:
    """Raise if the submission does not match the organizers' template exactly.

    Checks: same columns in the same order, same number of rows, same ids in the same
    order, no missing or infinite value.
    """
    if list(sub.columns) != list(template.columns):
        raise ValueError(f"columns {list(sub.columns)} != template {list(template.columns)}")
    if len(sub) != len(template):
        raise ValueError(f"{len(sub):,} rows != template {len(template):,}")
    if not np.array_equal(sub["id"].to_numpy(), template["id"].to_numpy()):
        raise ValueError("ids differ from the template (value or order)")
    values = sub[SUBMISSION_COLUMNS[1:]].to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("missing or infinite predictions")


def train_one(name: str) -> pd.DataFrame:
    """Fit one candidate, save the model and its test submission. Returns the submission."""
    with RunLogger(f"emotion-index-{name}") as run:
        start = time.time()
        model: EmotionIndexModel = build(name)
        columns = model.required_columns()
        run.config({"candidate": name, "columns": columns,
                    "valence": model.valence.components, "arousal": model.arousal.components,
                    "mode": model.valence.mode})

        train = load_features("train", columns)
        run.log(f"train    : {len(train):,} speeches, {len(columns)} columns")
        model.fit(train)
        model_path = model.save(run.model_dir / "model.json")
        run.log(f"model    : saved to {model_path.relative_to(PROJECT_ROOT)}")
        for target, index in (("valence", model.valence), ("arousal", model.arousal)):
            run.metric(**{f"{target}/tau2_shortest_decile": index.length_tau2[0],
                          f"{target}/tau2_median_decile": index.length_tau2[len(index.length_tau2) // 2],
                          f"{target}/out_std": index.out_std}, show=True)

        test = load_features("test", columns)
        template = pd.read_csv(config.RAW_DIR / TEMPLATE_FILE)
        # Put the test rows in the template order before predicting (ids must match).
        test = test.set_index("id").loc[template["id"]].reset_index()
        sub = model.predict(test)
        check_submission(sub, template)

        out = run.results_dir / f"submission_{name}.csv"
        # 6 decimals: a millionth is invisible to any metric, and the file is half as
        # heavy (17.5 MB at full precision made the HFactory upload crash).
        sub.to_csv(out, index=False, float_format=FLOAT_FORMAT)
        check_submission(pd.read_csv(out), template)  # re-check what was really written
        SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy(out, SUBMISSIONS_DIR / f"{name}.csv")
        for col in SUBMISSION_COLUMNS[1:]:
            run.metric(**{f"test/{col}_mean": float(sub[col].mean()), f"test/{col}_std": float(sub[col].std())}, show=True)
        run.log(f"submit   : {SUBMISSIONS_DIR.relative_to(PROJECT_ROOT) / (name + '.csv')} "
                f"({len(sub):,} rows, format OK) in {time.time() - start:.1f} s")
        run.done()
    return sub


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("candidates", nargs="+", choices=sorted(CANDIDATES))
    for name in parser.parse_args().candidates:
        train_one(name)


if __name__ == "__main__":
    main()
