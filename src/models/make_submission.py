# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Fit the unsupervised valence and arousal model and write the leaderboard file.

Usage, from the project root, with the venv pytorch_py310:

    python -m src.models.make_submission                # main model only
    python -m src.models.make_submission --experiments  # also the rejected variants

Writes, in outputs/results/vad-lexicon_run-<NN>_date-<YYYY-MM-DD>/:
    - submission.csv            the calibrated lexicon (main submission)
    - submission_baseline.csv   the raw lexicon means, the reference point
    - with --experiments: submission_shrunk.csv and submission_composite.csv
and the fitted model in outputs/models/.../calibrated_lexicon.json. Every CSV
follows the organizers' template (id, valence_chunks_weighted_mean,
arousal_chunks_weighted_mean) row for row, and is never versioned.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import config
from src.data.make_dataset import build_feature_table, load_feature_table
from src.models import calibrated_lexicon, vad_composite
from src.run_logger import RunLogger


def write_submission(predictions: pd.DataFrame, template_path: Path, out_path: Path) -> None:
    """Write predictions in the exact row order and columns of the template.

    Stops with an error if an id is missing or a value is not finite, so a broken
    file never reaches the leaderboard (10 submissions only).
    """
    template = pd.read_csv(template_path, usecols=["id"])
    merged = template.merge(predictions, on="id", how="left", validate="one_to_one")
    values = merged[config.TARGETS].to_numpy(dtype=float)
    if len(merged) != len(template) or not np.isfinite(values).all():
        raise ValueError(f"{out_path.name}: {np.isfinite(values).all(axis=1).sum()} complete rows "
                         f"out of {len(template)}, nothing written")
    merged.to_csv(out_path, index=False, float_format="%.6f", lineterminator="\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write the leaderboard files.")
    parser.add_argument("--experiments", action="store_true", help="also write the rejected variants")
    args = parser.parse_args(argv)

    with RunLogger("vad-lexicon") as run:
        run.config({"slopes": config.VAD_SLOPES, "clip": config.VAD_CLIP, "experiments": args.experiments})

        run.section("1. features")
        build_feature_table(config, log=run.log)
        train = load_feature_table(config, split="train")
        test = load_feature_table(config, split="test")
        run.log(f"rows     : {len(train):,} train, {len(test):,} test")

        run.section("2. fit (train averages, no label)")
        model = calibrated_lexicon.fit(train, config.VAD_SLOPES, config.VAD_CLIP)
        model_path = run.model_dir / "calibrated_lexicon.json"
        calibrated_lexicon.save(model, model_path)
        for target, spec in model["targets"].items():
            short = target.split("_")[0]
            run.log(f"  {short}: mean {spec['mean']:.4f}, slopes {spec['slopes']}")
            run.metric(**{f"{short}/mean": spec["mean"], **{f"{short}/slope_{k}": v for k, v in spec["slopes"].items()}})

        run.section("3. predict and write")
        files = {
            "submission.csv": calibrated_lexicon.predict(test, model),
            "submission_baseline.csv": vad_composite.baseline(test),
        }
        if args.experiments:
            composite = vad_composite.fit(train, config.VAD_QUANTILES, config.VAD_MIN_LOADING)
            files["submission_composite.csv"] = vad_composite.predict(test, composite)
            files["submission_shrunk.csv"] = vad_composite.shrunk_only(test, composite)

        out = run.results_dir
        template = config.RAW_DIR / config.SUBMISSION_TEMPLATE
        for name, predictions in files.items():
            write_submission(predictions, template, out / name)
            check = pd.read_csv(out / name)
            run.log(f"  {name}: {len(check):,} rows, valence std {check[config.TARGETS[0]].std():.4f}, "
                    f"arousal std {check[config.TARGETS[1]].std():.4f}")
        run.log(f"model    : {model_path}")
        run.log(f"files    : {out}")
        run.done()


if __name__ == "__main__":
    main()
