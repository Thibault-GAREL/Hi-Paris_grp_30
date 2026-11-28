# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Preprocess a raw CSV and predict valence and arousal with the fitted model.

This is the command of the live code assessment (10,000 rows), from the project root:

    python -m src.models.predict --input Info/sample_x_test.csv

It reads the organizers' CSV as is, applies the model fitted by
`python -m src.models.make_submission` (the latest one by default) and writes
outputs/predictions_<input name>.csv (never versioned).
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

from src.config import PROJECT_ROOT
from src.data.make_dataset import read_feature_csv
from src.models import calibrated_lexicon

MODELS_ROOT = PROJECT_ROOT / "outputs" / "models"
RUN_PATTERN = re.compile(r"^vad-lexicon_run-(\d+)_date-")
MODEL_FILE = "calibrated_lexicon.json"


def latest_model() -> Path:
    """The calibrated_lexicon.json of the most recent run."""
    runs = [(int(m.group(1)), p / MODEL_FILE) for p in MODELS_ROOT.iterdir()
            if (m := RUN_PATTERN.match(p.name)) and (p / MODEL_FILE).is_file()]
    if not runs:
        raise SystemExit("no fitted model, run `python -m src.models.make_submission` first")
    return max(runs)[1]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Predict valence and arousal for a raw CSV.")
    parser.add_argument("--input", required=True, help="organizers' CSV (same columns as x_test_final.csv)")
    parser.add_argument("--model", help="calibrated_lexicon.json (default: the latest run)")
    parser.add_argument("--output", help="output CSV (default: outputs/predictions_<input>.csv)")
    args = parser.parse_args(argv)

    start = time.time()
    model_path = Path(args.model) if args.model else latest_model()
    features = read_feature_csv(Path(args.input))
    print(f"input    : {args.input}, {len(features):,} rows, {features.shape[1]} columns (text left out)")
    predictions = calibrated_lexicon.predict(features, calibrated_lexicon.load(model_path))
    out_path = Path(args.output) if args.output else PROJECT_ROOT / "outputs" / f"predictions_{Path(args.input).stem}.csv"
    predictions.to_csv(out_path, index=False, float_format="%.6f", lineterminator="\n")
    print(f"model    : {model_path.relative_to(PROJECT_ROOT)}")
    print(f"output   : {out_path}")
    print(predictions.describe().loc[["mean", "std", "min", "max"]].round(3).to_string())
    print(f"done in {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
