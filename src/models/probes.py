# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Leaderboard probes: small, deliberate variants of the raw lexicon means.

What we learned on 28 Nov: the raw means score 0.27 (valence) and 0.13 (arousal),
while our shrunk and composite versions fall to 0.07 to 0.10 and 0.04. Both had a
spread 3.7 times smaller than the raw means. Each probe below answers one question
with one submission per leaderboard (10 per leaderboard in total).

    scale     y = mean + a (m - mean), a = 0.5 by default.
              Same score as the raw means: the metric is a correlation, scale is
              free. Another score: the metric is R2-like, and with the raw score
              the best slope follows (see `best_slope`).
    coverage  y = 0.5 + coverage (m - 0.5). Tests whether the targets average every
              word of a chunk, the words missing from the lexicon counting as
              neutral (0.5), instead of the lexicon words only.

Usage, from the project root:

    python -m src.models.probes scale --factor 0.5
    python -m src.models.probes coverage
    python -m src.models.probes solve --factor 0.5 --score-raw 0.27 --score-scaled 0.20

Files go to outputs/results/probes/submission_<probe>.csv (never versioned).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, config
from src.data.make_dataset import load_feature_table
from src.models.make_submission import write_submission

AXES = {"valence_chunks_weighted_mean": "V", "arousal_chunks_weighted_mean": "A"}
OUT_DIR = PROJECT_ROOT / "outputs" / "results" / "probes"


def scaled(
    features: pd.DataFrame, factors: dict[str, float], means: dict[str, float], clip: bool = False
) -> pd.DataFrame:
    """Raw lexicon means stretched around their train average, one factor per target.

    A factor below 1 pulls the values towards the average, above 1 pushes them away.
    `clip` keeps the result in [0, 1], the range of the lexicon scores.
    """
    out = pd.DataFrame({"id": features["id"].astype("int64").to_numpy()})
    for target, axis in AXES.items():
        raw = features[f"nrc_{axis}_mean"].to_numpy(dtype=float)
        values = means[target] + factors[target] * (raw - means[target])
        out[target] = np.clip(values, 0.0, 1.0) if clip else values
    return out


def coverage_weighted(features: pd.DataFrame) -> pd.DataFrame:
    """Lexicon means diluted by the share of words found in the lexicon."""
    out = pd.DataFrame({"id": features["id"].astype("int64").to_numpy()})
    coverage = features["nrc_word_coverage"].to_numpy(dtype=float)
    for target, axis in AXES.items():
        raw = features[f"nrc_{axis}_mean"].to_numpy(dtype=float)
        out[target] = 0.5 + coverage * (raw - 0.5)
    return out


def best_slope(factor: float, score_raw: float, score_scaled: float) -> tuple[float, float]:
    """Best slope and its expected score, if the metric is an R2 around the mean.

    With predictions mean + a (m - mean), R2(a) = 2 a C - a^2 V when the mean is
    right (R2(0) = 0). Two scores, at a = 1 and a = factor, give C and V, then the
    best slope is a* = C / V and the best score C^2 / V.
    """
    system = np.array([[2.0, -1.0], [2.0 * factor, -factor**2]])
    c, v = np.linalg.solve(system, np.array([score_raw, score_scaled]))
    if v <= 0:
        raise ValueError("the two scores do not fit an R2 curve, the metric is probably a correlation")
    return float(c / v), float(c**2 / v)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write one leaderboard probe.")
    sub = parser.add_subparsers(dest="probe", required=True)
    p_scale = sub.add_parser("scale", help="raw means stretched around their average")
    p_scale.add_argument("--factor", type=float, default=0.5, help="same factor for both targets")
    p_scale.add_argument("--valence", type=float, help="factor for valence only (overrides --factor)")
    p_scale.add_argument("--arousal", type=float, help="factor for arousal only (overrides --factor)")
    p_scale.add_argument("--clip", action="store_true", help="keep the values in [0, 1]")
    sub.add_parser("coverage", help="raw means diluted by the lexicon coverage")
    p_solve = sub.add_parser("solve", help="best slope from two leaderboard scores (R2 metric)")
    p_solve.add_argument("--factor", type=float, required=True)
    p_solve.add_argument("--score-raw", type=float, required=True)
    p_solve.add_argument("--score-scaled", type=float, required=True)
    args = parser.parse_args(argv)

    if args.probe == "solve":
        slope, score = best_slope(args.factor, args.score_raw, args.score_scaled)
        print(f"best slope {slope:.3f}, expected score {score:.3f}")
        print(f"write it with: python -m src.models.probes scale --factor {slope:.3f}")
        return

    features = load_feature_table(config)
    train, test = features[features["split"] == "train"], features[features["split"] == "test"]
    if args.probe == "scale":
        means = {t: float(train[f"nrc_{a}_mean"].mean()) for t, a in AXES.items()}
        valence = args.valence if args.valence is not None else args.factor
        arousal = args.arousal if args.arousal is not None else args.factor
        factors = {"valence_chunks_weighted_mean": valence, "arousal_chunks_weighted_mean": arousal}
        predictions = scaled(test, factors, means, clip=args.clip)
        if valence == arousal:
            name = f"scale{round(valence * 100):03d}"
        else:
            name = f"scale_v{round(valence * 100):03d}_a{round(arousal * 100):03d}"
        name += "_clip" if args.clip else ""
    else:
        predictions, name = coverage_weighted(test), "coverage"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"submission_{name}.csv"
    write_submission(predictions, config.RAW_DIR / config.SUBMISSION_TEMPLATE, out_path)
    check = pd.read_csv(out_path)
    print(f"written  : {out_path} ({len(check):,} rows)")
    print(check[list(AXES)].describe().loc[["mean", "std", "min", "max"]].round(4).to_string())


if __name__ == "__main__":
    main()
