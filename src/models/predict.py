# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Live run: preprocessing + inference of the emotion index on a raw organizers' CSV.

Nothing is trained here. The model fitted by `src.models.train_index` is reloaded from
its JSON file, and only the columns it needs are read from the CSV, so 10 000 rows
take a few seconds on a laptop CPU.

Usage (the code assessment):
    python -m src.models.predict --input Info/sample_x_test.csv --nrows 10000
    python -m src.models.predict --candidate c4_all_families --input Info/x_test_final.csv
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT
from src.models.emotion_index import SUBMISSION_COLUMNS, EmotionIndexModel

MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
DEFAULT_CANDIDATE = "cfinal"
NON_NUMERIC = {"id", "clean_text", "source", "date"}


def latest_model_path(candidate: str) -> Path:
    """Most recent `model.json` saved for a candidate (run folders sort by name)."""
    runs = sorted(MODELS_DIR.glob(f"emotion-index-{candidate}_run-*/model.json"))
    if not runs and candidate.endswith("_gauss"):  # cross-view runs save both shapes side by side
        base = candidate[: -len("_gauss")]
        runs = sorted(MODELS_DIR.glob(f"emotion-index-{base}_run-*/model_gauss.json"))
    if not runs:
        raise FileNotFoundError(
            f"no fitted model for {candidate!r} in {MODELS_DIR}. "
            f"Fit it first: python -m src.models.train_index {candidate}"
        )
    return runs[-1]


def load_model(path: Path):
    """Load an emotion index or a cross-view model (see src.models.cross_view) from its JSON."""
    state = json.loads(Path(path).read_text(encoding="utf-8"))
    if state.get("kind") == "cross_view":
        from src.models.cross_view import CrossViewModel  # lazy: cross_view imports this module

        return CrossViewModel.load(path)
    if state.get("kind") == "split_view":
        from src.models.split_view import SplitArousalModel  # lazy, same reason

        return SplitArousalModel.load(path)
    if state.get("kind") == "seed_lexicon":
        from src.models.seed_lexicon import SeedLexiconModel  # lazy, same reason

        return SeedLexiconModel.load(path)
    if state.get("kind") == "text_blend":
        from src.models.text_view import TextBlendModel  # lazy, same reason

        return TextBlendModel.load(path)
    if state.get("kind") == "lb_blend":
        from src.models.lb_blend import LbBlendModel  # lazy, same reason

        return LbBlendModel.load(path)
    return EmotionIndexModel.load(path)


def preprocess(path: Path, columns: list[str], nrows: int | None) -> pd.DataFrame:
    """Read only the model's columns, check them, and cast features to float.

    Raises a clear error if a column is missing; reports and keeps missing values
    (the model fills them with the train medians).
    """
    header = pd.read_csv(path, nrows=0).columns
    no_id = "id" in columns and "id" not in header  # the organizers' x_Italia.csv has no id
    wanted = [c for c in columns if not (no_id and c == "id")]
    missing = [c for c in wanted if c not in header]
    if missing:
        raise ValueError(f"{path.name} lacks the columns {missing}")
    df = pd.read_csv(path, usecols=wanted, nrows=nrows)
    if no_id:
        df.insert(0, "id", np.arange(len(df)))
        print("preprocess: no id column, speeches numbered from 0 in file order")
    features = [c for c in columns if c not in NON_NUMERIC]  # the text student reads clean_text as is
    # Round-trip through float32: the models were fitted, and every submission written, from the
    # parquet feature store, which holds float32. Without it, a speech with exactly 3, 4 or 7
    # lexicon words can fall on the other side of a length-decile edge (ln(1 + hits) differs in the
    # 8th digit), and 14 % of the live rows of c1_shrink / c4 would not match the submitted files.
    df[features] = df[features].astype("float32").astype("float64")
    n_missing = int(df[features].isna().sum().sum())
    if n_missing:
        print(f"preprocess: {n_missing} missing values, filled with train medians")
    return df


def run(model_path: Path, input_path: Path, nrows: int | None, output: Path) -> pd.DataFrame:
    """Load the model, preprocess the CSV, predict, write and summarise the result."""
    start = time.time()
    model = load_model(model_path)
    print(f"model     : {model.name} ({model_path.relative_to(PROJECT_ROOT)})")

    df = preprocess(input_path, model.required_columns(), nrows)
    print(f"preprocess: {len(df):,} speeches, {df.shape[1]} columns read from {input_path.name}")

    pred = model.predict(df)
    if not np.isfinite(pred[SUBMISSION_COLUMNS[1:]].to_numpy()).all():
        raise ValueError("non-finite predictions")
    output.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(output, index=False, float_format="%.6f")

    summary = pred[SUBMISSION_COLUMNS[1:]].describe().loc[["mean", "std", "min", "max"]]
    print(summary.round(4).to_string())
    print(f"output    : {output} written in {time.time() - start:.1f} s")
    return pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Emotion index: preprocessing + inference")
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "Info" / "sample_x_test.csv")
    parser.add_argument("--nrows", type=int, default=None, help="read only the first rows")
    parser.add_argument("--candidate", default=DEFAULT_CANDIDATE)
    parser.add_argument("--model", type=Path, default=None, help="explicit model.json path")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs" / "predictions" / "live_predictions.csv")
    args = parser.parse_args()
    model_path = args.model or latest_model_path(args.candidate)
    run(model_path, args.input, args.nrows, args.output)


if __name__ == "__main__":
    main()
