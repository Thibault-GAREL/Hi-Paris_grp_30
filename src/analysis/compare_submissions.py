# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Compare candidate submission files with each other and with a scored reference.

No labels: nothing here says which file scores best. What it measures is how far each
candidate moves away from the reference (cfinal, 0.30 / 0.37 on the interim
leaderboard), and in what way: correlation (order), spread, tails, mean. A candidate
almost identical to the reference cannot change the score much; one that moves far is
a bigger bet, up or down.

Usage:
    python -m src.analysis.compare_submissions cv_xgboost cfinal_gauss cv_xgboost_gauss
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, spearmanr

from src.config import PROJECT_ROOT
from src.models.emotion_index import SUBMISSION_COLUMNS
from src.models.train_index import SUBMISSIONS_DIR

TARGETS = {"valence": SUBMISSION_COLUMNS[1], "arousal": SUBMISSION_COLUMNS[2]}


def ccc(p: np.ndarray, r: np.ndarray) -> float:
    """Lin's concordance correlation: correlation penalized by any gap in mean or spread."""
    p, r = np.asarray(p, dtype="float64"), np.asarray(r, dtype="float64")
    cov = np.mean((p - p.mean()) * (r - r.mean()))
    return float(2 * cov / (p.var() + r.var() + (p.mean() - r.mean()) ** 2))


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(SUBMISSIONS_DIR / f"{name}.csv")


def compare(names: list[str], reference: str = "cfinal") -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Per-file statistics against the reference, and the correlation matrix per target."""
    files = {name: load(name) for name in [reference, *names]}
    ids = files[reference]["id"].to_numpy()
    for name, sub in files.items():
        if not np.array_equal(sub["id"].to_numpy(), ids):
            raise ValueError(f"{name}: ids differ from {reference}")
    rows, matrices = [], {}
    for target, col in TARGETS.items():
        ref = files[reference][col].to_numpy()
        for name, sub in files.items():
            p = sub[col].to_numpy()
            rows.append({
                "file": name, "target": target, "mean": p.mean(), "std": p.std(),
                "excess_kurtosis": kurtosis(p), "at_bounds_pct": 100 * np.mean((p <= 1e-6) | (p >= 1 - 1e-6)),
                "ccc_vs_ref": ccc(p, ref),  # the metric we believe the leaderboard uses
                "pearson_vs_ref": np.corrcoef(p, ref)[0, 1], "spearman_vs_ref": spearmanr(p, ref).statistic,
                "mean_abs_diff_vs_ref": np.abs(p - ref).mean(),
            })
        matrices[target] = pd.DataFrame({a: {b: np.corrcoef(files[a][col], files[b][col])[0, 1] for b in files}
                                         for a in files})
    return pd.DataFrame(rows), matrices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="+", help="file names in outputs/submissions, without .csv")
    parser.add_argument("--reference", default="cfinal")
    args = parser.parse_args()
    table, matrices = compare(args.names, args.reference)
    pd.set_option("display.width", 220)
    print(table.round(4).to_string(index=False))
    for target, matrix in matrices.items():
        print(f"\nPearson correlation between files, {target}\n{matrix.round(3).to_string()}")
    out = PROJECT_ROOT / "outputs" / "submission_comparison.csv"
    table.to_csv(out, index=False)
    print(f"\ntable    : {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
