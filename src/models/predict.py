# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Live run: preprocessing + inference of the final task 1 model on a raw organizers' CSV.

Nothing is trained here. Two small JSON files are reloaded:
1. the emotion index fitted by `python -m src.models.train_index cfinal`
   (outputs/models/emotion-index-cfinal_run-XX/model.json),
2. the CCC recentring written by `python -m src.models.ccc_recenter`
   (outputs/models/ccc-recenter/cfinal_ccc_c050.json): a fixed affine map onto
   the target's centre (0.5) and spread. It is the submitted model (0.42 / 0.43).

Only the 24 columns the index needs are read, so 10 000 rows take under a second.

Usage (the code assessment), from the project root:
    python -m src.models.predict --input Info/sample_x_test.csv --nrows 10000
    python -m src.models.predict --input Info/sample_x_test.csv --no-recenter   # index alone
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT
from src.models import ccc_recenter
from src.models.emotion_index import SUBMISSION_COLUMNS, EmotionIndexModel

MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
DEFAULT_CANDIDATE = "cfinal"


def latest_model_path(candidate: str) -> Path:
    """Most recent `model.json` saved for a candidate (run folders sort by name)."""
    runs = sorted(MODELS_DIR.glob(f"emotion-index-{candidate}_run-*/model.json"))
    if not runs:
        raise FileNotFoundError(
            f"no fitted model for {candidate!r} in {MODELS_DIR}. "
            f"Fit it first: python -m src.models.train_index {candidate}"
        )
    return runs[-1]


def recenter_path(candidate: str) -> Path:
    """Constants of the CCC recentring written by `src.models.ccc_recenter`."""
    path = ccc_recenter.MODEL_DIR / f"{candidate}_ccc_c050.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"no recentring constants in {path}. Write them first: python -m src.models.ccc_recenter "
            f"--input outputs/submissions/{candidate}.csv --score-valence 0.30 --score-arousal 0.37"
        )
    return path


def preprocess(path: Path, columns: list[str], nrows: int | None) -> pd.DataFrame:
    """Read only the model's columns, check them, and cast features to float.

    Raises a clear error if a column is missing, reports and keeps missing values
    (the model fills them with the train medians).
    """
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in columns if c not in header]
    if missing:
        raise ValueError(f"{path.name} lacks the columns {missing}")
    df = pd.read_csv(path, usecols=columns, nrows=nrows)
    features = [c for c in columns if c != "id"]
    df[features] = df[features].astype("float64")
    n_missing = int(df[features].isna().sum().sum())
    if n_missing:
        print(f"preprocess: {n_missing} missing values, filled with train medians")
    return df


def run(model_path: Path, recenter: Path | None, input_path: Path, nrows: int | None,
        output: Path) -> pd.DataFrame:
    """Load the model, preprocess the CSV, predict, recentre, write and summarise."""
    start = time.time()
    model = EmotionIndexModel.load(model_path)
    print(f"model     : {model.name} ({model_path.relative_to(PROJECT_ROOT)})")

    df = preprocess(input_path, model.required_columns(), nrows)
    print(f"preprocess: {len(df):,} speeches, {df.shape[1]} columns read from {input_path.name}")

    pred = model.predict(df)
    if recenter is not None:
        pred = ccc_recenter.apply(pred, recenter)
        print(f"recentre  : {recenter.relative_to(PROJECT_ROOT)}")
    else:
        print("recentre  : skipped (--no-recenter), raw index")
    if not np.isfinite(pred[SUBMISSION_COLUMNS[1:]].to_numpy()).all():
        raise ValueError("non-finite predictions")
    output.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(output, index=False, float_format="%.6f")

    summary = pred[SUBMISSION_COLUMNS[1:]].describe().loc[["mean", "std", "min", "max"]]
    print(summary.round(4).to_string())
    print(f"output    : {output} written in {time.time() - start:.1f} s")
    return pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 1 model: preprocessing + inference")
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "Info" / "sample_x_test.csv")
    parser.add_argument("--nrows", type=int, default=None, help="read only the first rows")
    parser.add_argument("--candidate", default=DEFAULT_CANDIDATE)
    parser.add_argument("--model", type=Path, default=None, help="explicit model.json path")
    parser.add_argument("--no-recenter", action="store_true", help="output the raw index")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs" / "predictions" / "live_predictions.csv")
    args = parser.parse_args()
    model_path = args.model or latest_model_path(args.candidate)
    recenter = None if args.no_recenter else recenter_path(args.candidate)
    run(model_path, recenter, args.input, args.nrows, args.output)


if __name__ == "__main__":
    main()
