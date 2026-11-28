# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Fit the unsupervised valence and arousal model and write the leaderboard files.

Usage, from the project root, with the venv pytorch_py310:

    python -m src.models.make_submission

Writes, in outputs/results/vad-composite_run-<NN>_date-<YYYY-MM-DD>/:
    - submission.csv            the composite estimate (main submission)
    - submission_shrunk.csv     step 1 only, the denoised lexicon means
    - submission_baseline.csv   the raw lexicon means, as a reference point
and the fitted model in outputs/models/.../vad_composite.json. Both CSV files
follow the organizers' template (id, valence_chunks_weighted_mean,
arousal_chunks_weighted_mean) row for row, and are never versioned.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import config
from src.data.make_dataset import build_feature_table, load_feature_table
from src.models import vad_composite
from src.run_logger import RunLogger


def write_submission(predictions: pd.DataFrame, template_path, out_path) -> None:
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


def main() -> None:
    with RunLogger("vad-composite") as run:
        run.config({k: v for k, v in config.model_dump().items() if k.startswith("VAD_")})

        run.section("1. features")
        build_feature_table(config, log=run.log)
        train = load_feature_table(config, split="train")
        test = load_feature_table(config, split="test")
        run.log(f"rows     : {len(train):,} train, {len(test):,} test")

        run.section("2. fit on the train split (no label used)")
        model = vad_composite.fit(train, config.VAD_QUANTILES, config.VAD_MIN_LOADING)
        model_path = run.model_dir / "vad_composite.json"
        vad_composite.save(model, model_path)
        for axis, per_source in model["shrinkage"].items():
            for source, p in per_source.items():
                reliability = p["tau2"] / (p["tau2"] + p["sigma2"] / 20)
                run.log(f"  shrink {axis} {source:12s}: mu {p['mu']:.3f}, true sd {p['tau2'] ** 0.5:.3f}, "
                        f"word sd {p['sigma2'] ** 0.5:.3f}, weight at 20 words {reliability:.2f}")
                run.metric(**{f"shrink/{axis}/{source}/weight_at_20_words": reliability})
        for target, spec in model["targets"].items():
            short = target.split("_")[0]
            kept = {c: w for c, w in spec["weights"].items() if w > 0}
            run.log(f"  {short}: first component explains {spec['explained_variance']:.0%}, "
                    f"{len(kept)} of {len(spec['weights'])} proxies kept")
            for column, weight in sorted(spec["weights"].items(), key=lambda kv: -kv[1]):
                run.log(f"    {column:38s} loading {spec['loadings'][column]:+.3f}  weight {weight:.3f}")
            run.metric(**{f"{short}/explained_variance": spec["explained_variance"], f"{short}/n_proxies": len(kept)})

        run.section("3. predict and check")
        train_pred = vad_composite.predict(train, model)
        train_base = vad_composite.baseline(train)
        for target in config.TARGETS:
            short = target.split("_")[0]
            rho = pd.Series(train_pred[target]).corr(pd.Series(train_base[target]), method="spearman")
            run.log(f"  {short}: Spearman correlation composite vs raw lexicon mean (train) {rho:.3f}")
            run.metric(**{f"{short}/spearman_with_baseline": rho})

        out = run.results_dir
        template = config.RAW_DIR / config.SUBMISSION_TEMPLATE
        files = {
            "submission.csv": vad_composite.predict(test, model),
            "submission_shrunk.csv": vad_composite.shrunk_only(test, model),
            "submission_baseline.csv": vad_composite.baseline(test),
        }
        for name, predictions in files.items():
            write_submission(predictions, template, out / name)
        for name in files:
            check = pd.read_csv(out / name)
            run.log(f"  {name}: {len(check):,} rows, columns {list(check.columns)}, "
                    f"valence {check[config.TARGETS[0]].min():.3f} to {check[config.TARGETS[0]].max():.3f}")
        run.log(f"model    : {model_path}")
        run.log(f"files    : {out}")
        run.done()


if __name__ == "__main__":
    main()
