# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Recentre and rescale any submission for the CCC leaderboard (no label, no model).

The leaderboard metric behaves as Lin's concordance correlation coefficient

    CCC = 2 cov(y, p) / (var_y + var_p + (mean_y - mean_p)^2)

The three scale probes of 28 Nov (raw lexicon x1, x0.5, x1.25 or x1.583) fit it
within the rounding of the leaderboard, and an R2 cannot explain them together with
a 0.83 submission. Two consequences:

1. Once the mean and the spread of p match the target, the CCC equals the plain
   correlation. Scale and centre are free points to take, the ranking is the model.
2. Every file we sent was centred on the lexicon mean (0.564 in valence, 0.459 in
   arousal). The term (mean_y - mean_p)^2 then eats a large part of the score.

What is known without any label:
- The probes give K = var_y + (mean_y - m)^2, m being the mean of the raw lexicon.
- The target lives on [0, 1] and 0.5 is its neutral point, so we take mean_y = 0.5
  (a hypothesis, one submission checks it). Then sd_y = sqrt(K - (0.5 - m)^2).
- For a file already scored, its correlation with the target follows from its score:
  cov = score * (var_y + var_p + (mean_y - mean_p)^2) / 2, rho = cov / (sd_y sd_p).
  That rho is the CCC the file reaches once recentred, the estimate printed below.

Usage, from the project root:

    python -m src.models.ccc_recenter --input outputs/results/cfinal.csv --score-valence 0.30 --score-arousal 0.37

The file goes to outputs/results/probes/submission_<stem>_ccc_c050.csv (never versioned),
the four constants per target to outputs/models/ccc-recenter/<stem>_ccc_c050.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, config
from src.data.make_dataset import load_feature_table
from src.models.make_submission import write_submission

OUT_DIR = PROJECT_ROOT / "outputs" / "results" / "probes"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models" / "ccc-recenter"
TARGETS = {"valence_chunks_weighted_mean": "V", "arousal_chunks_weighted_mean": "A"}
# Leaderboard scores of the raw lexicon means stretched by a factor (28 Nov):
# factor -> score. Source: info.md, "Résultats obtenus (28 nov.)".
SCALE_PROBES = {
    "valence_chunks_weighted_mean": {1.0: 0.27, 0.5: 0.18, 1.25: 0.29},
    "arousal_chunks_weighted_mean": {1.0: 0.13, 0.5: 0.08, 1.583: 0.15},
}


def fit_scale_probe(points: dict[float, float]) -> tuple[float, float]:
    """Solve CCC(a) = 2 a c / (K + a^2) for K and c, in units of var(raw lexicon).

    A grid on K, with the least-squares c for each K, keeps the fit stable with
    leaderboard scores rounded to two decimals.

    Returns:
        K = (var_y + (mean_y - m)^2) / var_raw and c = cov(y, raw) / var_raw.
    """
    factors = np.array(list(points))
    scores = np.array(list(points.values()))
    best = (np.inf, 0.0, 0.0)
    for k in np.linspace(0.2, 20.0, 19801):
        basis = 2 * factors / (k + factors ** 2)
        c = float(basis @ scores / (basis @ basis))
        error = float(((c * basis - scores) ** 2).sum())
        if error < best[0]:
            best = (error, float(k), c)
    return best[1], best[2]


def target_moments(raw: np.ndarray, points: dict[float, float], center: float) -> tuple[float, float]:
    """Target spread implied by the scale probe for a target centred on `center`."""
    k, _ = fit_scale_probe(points)
    budget = k * raw.var()
    spread = budget - (center - raw.mean()) ** 2
    if spread <= 0:
        raise ValueError(f"centre {center} is too far from the lexicon mean {raw.mean():.3f}")
    return center, float(np.sqrt(spread))


def correlation_from_score(score: float, pred: np.ndarray, mean_y: float, sd_y: float) -> float:
    """Correlation with the target of a file whose CCC score is known."""
    cov = score * (sd_y ** 2 + pred.var() + (mean_y - pred.mean()) ** 2) / 2
    return float(cov / (sd_y * pred.std()))


def recenter(pred: np.ndarray, spec: dict[str, float]) -> np.ndarray:
    """Fixed affine map onto the target mean and spread, kept in [0, 1].

    `spec` holds the input moments measured once on the full test file, so a batch of
    10 000 rows (live assessment) gets exactly the same transformation.
    """
    z = (pred - spec["in_mean"]) / spec["in_std"]
    return np.clip(spec["out_mean"] + spec["out_std"] * z, 0.0, 1.0)


def apply(predictions: pd.DataFrame, params_path: Path) -> pd.DataFrame:
    """Recentre any prediction table with the constants saved by `main`."""
    params = json.loads(params_path.read_text(encoding="utf-8"))
    out = predictions[["id"]].copy()
    for target in TARGETS:
        out[target] = recenter(predictions[target].to_numpy(dtype=float), params[target])
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True, help="any submission file (id + 2 targets)")
    parser.add_argument("--center", type=float, default=0.5, help="assumed target mean, both axes")
    parser.add_argument("--score-valence", type=float, help="leaderboard score of --input, if known")
    parser.add_argument("--score-arousal", type=float, help="leaderboard score of --input, if known")
    args = parser.parse_args(argv)

    features = load_feature_table(config, split="test")[["id", "nrc_V_mean", "nrc_A_mean"]]
    sub = pd.read_csv(args.input).merge(features, on="id", how="left", validate="one_to_one")
    known = {"valence_chunks_weighted_mean": args.score_valence,
             "arousal_chunks_weighted_mean": args.score_arousal}

    out, params = sub[["id"]].copy(), {}
    for target, axis in TARGETS.items():
        raw = sub[f"nrc_{axis}_mean"].to_numpy(dtype=float)
        pred = sub[target].to_numpy(dtype=float)
        k, _ = fit_scale_probe(SCALE_PROBES[target])
        print(f"\n{target}: probe K = {k:.2f} x var(raw lexicon), lexicon mean {raw.mean():.4f}")
        print(f"  input mean {pred.mean():.4f}, std {pred.std():.4f}")
        mean_y, sd_y = target_moments(raw, SCALE_PROBES[target], args.center)
        params[target] = {"in_mean": float(pred.mean()), "in_std": float(pred.std()),
                          "out_mean": mean_y, "out_std": sd_y}
        out[target] = recenter(pred, params[target])
        print(f"  written with mean {mean_y:.3f} and std {sd_y:.4f}")
        if known[target] is not None:
            for center in (args.center - 0.01, args.center, args.center + 0.01):
                m_c, s_c = target_moments(raw, SCALE_PROBES[target], center)
                rho = correlation_from_score(known[target], pred, m_c, s_c)
                print(f"  if the target mean is {center:.2f}: expected score {rho:.3f} "
                      f"(was {known[target]:.2f})")

    tag = f"{args.input.stem}_ccc_c{round(args.center * 100):03d}"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    params_path = MODEL_DIR / f"{tag}.json"
    params_path.write_text(json.dumps(params, indent=2), encoding="utf-8")
    print(f"\nconstants: {params_path} (use apply() in the live run)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"submission_{tag}.csv"
    write_submission(out, config.RAW_DIR / config.SUBMISSION_TEMPLATE, out_path)
    check = pd.read_csv(out_path)
    print(f"\nwritten : {out_path} ({len(check):,} rows)")
    print(check[list(TARGETS)].describe().loc[["mean", "std", "min", "max"]].round(4).to_string())


if __name__ == "__main__":
    main()
