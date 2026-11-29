# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Label-free validation of the emotion indices: convergent validity.

Without targets we cannot compute an error. We can still check that an index agrees
better with an *independent* measure of the same construct: if a denoising step only
removes noise, its correlation with any independent correlate of the true signal must
go up. The criteria below come from feature families or word lists that the index
does not use; a criterion that an index uses is reported as "not independent".

Protocol: parameters fitted on one random half of a train sample, correlations
measured on the other half (no overfitting of the judge).

Usage:
    python -m src.validation.convergent            # all candidates, 200k-row sample
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.data.feature_store import load_features
from src.models.specs import CANDIDATES, build

CRITERIA = {
    "valence": {
        "framing_G": "en_positive_frame_density - en_negative_frame_density",
        "social_G": "en_thanks_density - en_confrontation_density",
    },
    "arousal": {
        "exclaim_A": "exclamation_density",
        "confront_G": "en_confrontation_density",
    },
}
SAMPLE_SIZE = 200_000
SEED = 42


def _uses(model_index, criterion: str) -> bool:
    """True when the criterion's columns appear in one of the index components."""
    cols = {c.strip() for c in criterion.replace("-", " ").replace("+", " ").split()}
    used = " ".join(model_index.components)
    return any(c in used for c in cols)


def evaluate(sample_size: int = SAMPLE_SIZE, seed: int = SEED) -> pd.DataFrame:
    """Fit every candidate on half a random train sample, score it on the other half."""
    df = load_features("train").sample(n=sample_size, random_state=seed)
    fit_half, eval_half = df.iloc[: sample_size // 2], df.iloc[sample_size // 2 :]
    rows = []
    for name in CANDIDATES:
        model = build(name).fit(fit_half)
        pred = model.predict(eval_half)
        for target, index in (("valence", model.valence), ("arousal", model.arousal)):
            col = f"{target}_chunks_weighted_mean"
            x = pd.Series(pred[col].to_numpy(), index=eval_half.index)
            for crit_name, expr in CRITERIA[target].items():
                crit = eval_half.eval(expr)
                rows.append(
                    {
                        "candidate": name,
                        "target": target,
                        "criterion": crit_name,
                        "independent": not _uses(index, expr),
                        "pearson": x.corr(crit),
                        "spearman": x.corr(crit, method="spearman"),
                    }
                )
            rows.append(
                {
                    "candidate": name,
                    "target": target,
                    "criterion": "corr_with_raw_lexicon",
                    "independent": False,
                    "pearson": x.corr(eval_half[index.anchor]),
                    "spearman": x.corr(eval_half[index.anchor], method="spearman"),
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    start = time.time()
    table = evaluate()
    pd.set_option("display.width", 200)
    for target in ("valence", "arousal"):
        sub = table[table.target == target]
        print(f"\n=== {target} (fit on {SAMPLE_SIZE // 2:,} speeches, scored on {SAMPLE_SIZE // 2:,})")
        print(
            sub.pivot_table(index="candidate", columns="criterion", values=["pearson", "spearman"])
            .round(4)
            .to_string()
        )
        dep = sub[~sub.independent & (sub.criterion != "corr_with_raw_lexicon")]
        if len(dep):
            print("  not independent (criterion used by the index):", sorted(set(zip(dep.candidate, dep.criterion))))
    print(f"\ndone in {time.time() - start:.1f} s")
