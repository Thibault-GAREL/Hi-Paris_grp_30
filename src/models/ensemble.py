# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Lead 3: equal-weight ensemble of label-free prediction files (ours and the team's).

Averaging DIFFERENT label-free predictors is the most robust gain available without
labels: their errors partly cancel. Each member column is standardized with its own
mean and spread on the test set (stored, so the live run reuses them), the z-scores are
averaged, and the result is calibrated like cfinal (lexicon mean, spread x1.3 / x1.6,
train range), the scale the leaderboard rewards. Members can differ per target.

The correlation matrix printed first tells whether a member brings anything: two
members correlated at 0.99 are the same predictor; a member correlated below ~0.3 with
all the others is probably measuring something else (check it before keeping it).

Usage (a member is a name in outputs/submissions or a CSV path):
    python -m src.models.ensemble ens_equipe --valence cfinal2 ../joao.csv --arousal cfinal ../rayane.csv
    python -m src.models.ensemble ens_equipe --valence ... --arousal ... --dry-run   # diagnostics only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, config
from src.models.emotion_index import SUBMISSION_COLUMNS, EmotionIndexModel, _std
from src.models.predict import latest_model_path
from src.models.train_index import FLOAT_FORMAT, SUBMISSIONS_DIR, TEMPLATE_FILE, check_submission
from src.run_logger import RunLogger

TARGETS = {"valence": SUBMISSION_COLUMNS[1], "arousal": SUBMISSION_COLUMNS[2]}
CALIBRATION = "cfinal"  # output scale: cfinal's lexicon mean, spread and range


def resolve(member: str) -> Path:
    """A submission name (outputs/submissions/<name>.csv) or a path to a CSV."""
    named = SUBMISSIONS_DIR / f"{member}.csv"
    return named if named.exists() else Path(member).resolve()


def load_member(member: str, template: pd.DataFrame) -> pd.DataFrame:
    """Read a member file and put it in the template's id order; refuse anything incomplete."""
    path = resolve(member)
    if not path.exists():
        raise FileNotFoundError(f"member {member!r}: no file {path}")
    df = pd.read_csv(path)
    if list(df.columns) != list(template.columns):
        raise ValueError(f"{member}: columns {list(df.columns)} != {list(template.columns)}")
    df = df.set_index("id").reindex(template["id"])
    if df.isna().any().any():
        raise ValueError(f"{member}: {int(df.isna().any(axis=1).sum())} test ids missing or empty")
    return df.reset_index()


def diagnostics(members: dict[str, list[str]], frames: dict[str, pd.DataFrame]) -> None:
    pd.set_option("display.width", 200)
    for target, names in members.items():
        col = TARGETS[target]
        matrix = pd.DataFrame({a: {b: np.corrcoef(frames[a][col], frames[b][col])[0, 1] for b in names}
                               for a in names})
        stats = pd.DataFrame({n: {"mean": frames[n][col].mean(), "std": frames[n][col].std()} for n in names}).T
        print(f"\n{target}: correlations between members\n{matrix.round(3).to_string()}\n{stats.round(4).to_string()}")


def build(name: str, members: dict[str, list[str]], weights: dict[str, list[float]] | None = None,
          dry_run: bool = False) -> pd.DataFrame | None:
    template = pd.read_csv(config.RAW_DIR / TEMPLATE_FILE)
    frames = {m: load_member(m, template) for names in members.values() for m in names}
    diagnostics(members, frames)
    if dry_run:
        return None
    calibration = EmotionIndexModel.load(latest_model_path(CALIBRATION))
    spec = {"kind": "ensemble", "name": name, "members": members, "calibration": CALIBRATION, "targets": {}}
    out = pd.DataFrame({"id": template["id"].to_numpy()})
    for target, names in members.items():
        col = TARGETS[target]
        w = np.asarray((weights or {}).get(target, [1.0] * len(names)), dtype="float64")
        stats = {n: (float(frames[n][col].mean()), _std(frames[n][col])) for n in names}
        z = sum(wi * (frames[n][col].to_numpy() - stats[n][0]) / stats[n][1] for wi, n in zip(w, names)) / w.sum()
        index = getattr(calibration, target)
        blend_mean, blend_std = float(z.mean()), _std(z)
        scaled = index.out_mean + index.spread * index.out_std * (z - blend_mean) / blend_std
        out[col] = np.clip(scaled, index.out_min, index.out_max)
        spec["targets"][target] = {"weights": w.tolist(), "member_stats": stats, "blend_mean": blend_mean,
                                   "blend_std": blend_std, "out_mean": index.out_mean,
                                   "out_std": index.spread * index.out_std, "range": [index.out_min, index.out_max]}
    out = out[list(template.columns)]
    check_submission(out, template)
    with RunLogger(f"emotion-index-{name}") as run:
        run.config(spec)
        (run.model_dir / "ensemble.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
        path = run.results_dir / f"submission_{name}.csv"
        out.to_csv(path, index=False, float_format=FLOAT_FORMAT)
        check_submission(pd.read_csv(path), template)
        SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
        (SUBMISSIONS_DIR / f"{name}.csv").write_bytes(path.read_bytes())
        run.log(f"submit   : {SUBMISSIONS_DIR.relative_to(PROJECT_ROOT) / (name + '.csv')} (format OK)")
        run.done()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name")
    parser.add_argument("--valence", nargs="+", required=True, help="members for the valence column")
    parser.add_argument("--arousal", nargs="+", required=True, help="members for the arousal column")
    parser.add_argument("--dry-run", action="store_true", help="print the diagnostics, write nothing")
    args = parser.parse_args()
    build(args.name, {"valence": args.valence, "arousal": args.arousal}, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
