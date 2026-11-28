# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Review of the 214 input features, one line per column.

Usage, from the project root:

    python -m src.analysis.feature_review

For every column, on a random sample of the train split: share of zeros, spread,
Spearman correlation with the lexicon valence and arousal means and with the speech
length, its closest other column (near duplicates), and its role in the
unsupervised model. Written to outputs/results/feature-review_run-<NN>_.../.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import config
from src.data.make_dataset import load_feature_table
from src.models.vad_composite import AROUSAL_PROXIES, VALENCE_PROXIES
from src.run_logger import RunLogger

FAMILIES = [  # prefix -> family letter of the features dictionary
    ("nrc_", "B lexicon NRC"),
    ("glove_mean_", "D GloVe"),
    ("native_", "F native markers"),
    ("en_", "G English markers"),
    ("ctx_", "H lexicon in context"),
]
ANCHORS = {"rho_valence": "nrc_V_mean", "rho_arousal": "nrc_A_mean", "rho_length": "log_n_words"}


def family(column: str) -> str:
    for prefix, name in FAMILIES:
        if column.startswith(prefix):
            return name
    return "A surface"


def role(column: str) -> str:
    roles = []
    if column in VALENCE_PROXIES:
        roles.append(f"valence {'+' if VALENCE_PROXIES[column] > 0 else '-'}")
    if column in AROUSAL_PROXIES:
        roles.append(f"arousal {'+' if AROUSAL_PROXIES[column] > 0 else '-'}")
    if column in ("nrc_V_mean", "nrc_A_mean", "nrc_hit_count_log", "nrc_V_std", "nrc_A_std"):
        roles.append("shrinkage input")
    return ", ".join(roles)


def review(sample: pd.DataFrame) -> pd.DataFrame:
    """One row per feature column, sorted by family then name."""
    features = sample.drop(columns=["id", "date", "source", "split"])
    ranks = features.rank().to_numpy(dtype=float)
    ranks = (ranks - ranks.mean(axis=0)) / np.where(ranks.std(axis=0) > 0, ranks.std(axis=0), 1)
    rho = (ranks.T @ ranks) / len(ranks)
    np.fill_diagonal(rho, 0)
    columns = list(features.columns)
    closest = np.abs(rho).argmax(axis=1)

    table = pd.DataFrame({
        "column": columns,
        "family": [family(c) for c in columns],
        "share_zero": (features == 0).mean().to_numpy(),
        "median": features.median().to_numpy(),
        "std": features.std().to_numpy(),
        **{name: rho[:, columns.index(anchor)] for name, anchor in ANCHORS.items()},
        "closest_column": [columns[i] for i in closest],
        "closest_rho": [rho[i, j] for i, j in enumerate(closest)],
        "role_in_model": [role(c) for c in columns],
    })
    for name, anchor in ANCHORS.items():
        table.loc[table["column"] == anchor, name] = 1.0
    return table.sort_values(["family", "column"]).reset_index(drop=True)


def main() -> None:
    with RunLogger("feature-review") as run:
        run.config({"sample_rows": config.VAD_REVIEW_SAMPLE})
        train = load_feature_table(config, split="train")
        sample = train.sample(n=min(config.VAD_REVIEW_SAMPLE, len(train)), random_state=0)
        table = review(sample)
        table.round(4).to_csv(run.results_dir / "feature_review.csv", index=False)

        run.section("per family")
        for name, part in table.groupby("family"):
            duplicates = int((part["closest_rho"].abs() > 0.95).sum())
            run.log(f"  {name:22s}: {len(part):3d} columns, {duplicates:2d} near duplicates, "
                    f"median |rho| valence {part['rho_valence'].abs().median():.2f}, "
                    f"arousal {part['rho_arousal'].abs().median():.2f}, length {part['rho_length'].abs().median():.2f}")
            run.metric(**{f"review/{name.split()[0]}/near_duplicates": duplicates})
        run.section("strongest links with the lexicon means (outside family B)")
        outside = table[table["family"] != "B lexicon NRC"]
        for name in ("rho_valence", "rho_arousal"):
            top = outside.reindex(outside[name].abs().sort_values(ascending=False).index).head(8)
            run.log(f"  {name}: " + ", ".join(f"{c} {r:+.2f}" for c, r in zip(top["column"], top[name])))
        run.log(f"table    : {run.results_dir / 'feature_review.csv'}")
        run.done()


if __name__ == "__main__":
    main()
