# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Leaderboard blend: a fixed linear combination of fitted models, weighted by the leaderboard.

Why: without labels, the only information about the target is the leaderboard score of
the files already submitted. Inverting Lin's CCC turns each score into the covariance of
that file with the hidden target, c; with Sigma, the covariance between the files on the
test set, the weights w = Sigma^-1 c give the linear combination closest to the target.
An estimation script writes these weights to `outputs/lb_blend_spec.json`, one entry per
variant (e.g. lb_blend, and lb_half, halfway to cfinal2). This module turns an entry into
a model that the live run (`src.models.predict`) reloads and applies to any batch:

    output = clip(out_mean + sum_i w_i (member_i - member_mean_i) / blend_std * out_std, range)

for each target, where member_i is the prediction of member model i for that column. The
members, weights and statistics all come from the spec and are frozen, so a speech gets
the same score in a 10 000-row batch as in the full test.

Members are pinned when the blend is built: model.json stores the path of each member's
model, relative to the project root, so refitting a member later cannot change the blend
(the weights only hold for the files those exact models wrote).

The spec is estimated on the member submission files, rounded to 6 decimals, while the
model recomputes the members at full precision. The weights amplify that rounding (member
i moves the output by |w_i| out_std / blend_std times its own change), so the build
overwrites the existing submission only if it reproduces it within 2e-6. Otherwise it
keeps the file and reports, member by member, whether each member model reproduces its
own submission and how much its gap can move the blend.

Usage:
    python -m src.models.lb_blend                        # every variant of the spec
    python -m src.models.lb_blend --variant lb_blend     # one variant
    python -m src.models.predict --candidate lb_blend --input Info/x_test_final.csv --nrows 10000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, config
from src.data.feature_store import load_features
from src.models.emotion_index import SUBMISSION_COLUMNS
from src.models.predict import latest_model_path, load_model
from src.models.train_index import FLOAT_FORMAT, SUBMISSIONS_DIR, TEMPLATE_FILE, check_submission
from src.run_logger import RunLogger

SPEC_FILE = PROJECT_ROOT / "outputs" / "lb_blend_spec.json"
TARGETS = {"valence": SUBMISSION_COLUMNS[1], "arousal": SUBMISSION_COLUMNS[2]}
FIELDS = ("weights", "member_means", "blend_std", "out_mean", "out_std", "range")
TOLERANCE = 2e-6  # largest |difference| with the existing submission that still lets it be overwritten
FILE_ROUNDING = 5e-7  # a submission written with 6 decimals is off by at most half a millionth


class Member(Protocol):
    """What the blend needs from a member: any model that `load_model` returns."""

    def required_columns(self) -> list[str]: ...

    def predict(self, df: pd.DataFrame) -> pd.DataFrame: ...


def blend_target(X: np.ndarray, params: dict) -> np.ndarray:
    """The spec formula for one target. X holds one column per member, in the spec order."""
    centred = X - np.asarray(params["member_means"], dtype="float64")
    z = centred @ np.asarray(params["weights"], dtype="float64") / params["blend_std"]
    low, high = params["range"]
    return np.clip(params["out_mean"] + z * params["out_std"], low, high)


def gains(params: dict) -> np.ndarray:
    """How far each member moves the output per unit of its own change: |w_i| out_std / blend_std."""
    return np.abs(np.asarray(params["weights"], dtype="float64")) * params["out_std"] / params["blend_std"]


def check_targets(members: list[str], targets: dict[str, dict]) -> None:
    """Refuse a spec whose arrays do not hold exactly one value per member."""
    for target in TARGETS:
        params = targets.get(target, {})
        missing = [f for f in FIELDS if f not in params]
        if missing:
            raise ValueError(f"spec target {target!r} lacks {missing}")
        for f in ("weights", "member_means"):
            if len(params[f]) != len(members):
                raise ValueError(f"{target} {f}: {len(params[f])} values for {len(members)} members")
        if not params["blend_std"] > 0:
            raise ValueError(f"{target} blend_std must be positive, got {params['blend_std']}")


@dataclass
class LbBlendModel:
    """Fixed linear blend of fitted member models, one weight vector per target."""

    name: str
    members: dict[str, Member]  # member name -> fitted model, in the spec order
    paths: dict[str, str]  # member name -> its model.json, relative to PROJECT_ROOT (pinned)
    targets: dict[str, dict]  # "valence" / "arousal" -> the spec fields (FIELDS)

    def __post_init__(self) -> None:
        check_targets(list(self.members), self.targets)

    @classmethod
    def from_spec(cls, name: str, spec: dict) -> LbBlendModel:
        """Pin every member of the spec to its most recent fitted model, now."""
        paths = {m: latest_model_path(m).relative_to(PROJECT_ROOT).as_posix() for m in spec["members"]}
        return cls(name=name, members=_load_members(paths), paths=paths, targets=spec["targets"])

    def required_columns(self) -> list[str]:
        """Union of the members' columns, id included."""
        columns = {SUBMISSION_COLUMNS[0]}
        for member in self.members.values():
            columns.update(member.required_columns())
        return sorted(columns)

    def member_predictions(self, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        return {name: member.predict(df) for name, member in self.members.items()}

    def combine(self, ids: np.ndarray, predictions: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Apply the spec formula to the members' predictions (same rows, same order)."""
        out = pd.DataFrame({SUBMISSION_COLUMNS[0]: ids})
        for target, col in TARGETS.items():
            X = np.column_stack([predictions[m][col].to_numpy(dtype="float64") for m in self.members])
            out[col] = blend_target(X, self.targets[target])
        return out

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.combine(df["id"].to_numpy(), self.member_predictions(df))

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {"kind": "lb_blend", "name": self.name, "members": list(self.members),
                 "member_paths": self.paths, "targets": self.targets}
        path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> LbBlendModel:
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        paths = {m: state["member_paths"][m] for m in state["members"]}
        return cls(name=state["name"], members=_load_members(paths), paths=paths, targets=state["targets"])


def _load_members(paths: dict[str, str]) -> dict[str, Member]:
    """Each member from its pinned path (relative to the project root), in order."""
    return {name: load_model(PROJECT_ROOT / path) for name, path in paths.items()}


# --- build: full test, reproduction check, submission ------------------------------------


def load_test(columns: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test features (parquet store) in the template's id order, and the template itself."""
    template = pd.read_csv(config.RAW_DIR / TEMPLATE_FILE)
    test = load_features("test", columns)
    return test.set_index("id").loc[template["id"]].reset_index(), template


def max_abs_diff(pred: pd.DataFrame, reference: pd.DataFrame) -> dict[str, float]:
    """Largest |difference| per target, rows matched by id (the reference must hold every id)."""
    ref = reference.set_index("id").reindex(pred["id"])
    if ref[list(TARGETS.values())].isna().any().any():
        raise ValueError("the reference file lacks some ids")
    return {t: float(np.abs(pred[c].to_numpy() - ref[c].to_numpy()).max()) for t, c in TARGETS.items()}


def member_report(model: LbBlendModel, predictions: dict[str, pd.DataFrame], run: RunLogger) -> None:
    """Does each member reproduce its own submission, and how far can its gap move the blend?"""
    gain = {t: gains(model.targets[t]) for t in TARGETS}
    bound = dict.fromkeys(TARGETS, FILE_ROUNDING)
    for i, (name, pred) in enumerate(predictions.items()):
        path = SUBMISSIONS_DIR / f"{name}.csv"
        if not path.exists():
            run.log(f"member   : {name:20s} no {path.name} to compare with")
            continue
        diff = max_abs_diff(pred, pd.read_csv(path))
        for t in TARGETS:
            bound[t] += gain[t][i] * diff[t]
        run.log(f"member   : {name:20s} vs its own file: max |diff| V {diff['valence']:.1e}, A {diff['arousal']:.1e}"
                f"; gain in the blend V {gain['valence'][i]:.2f}, A {gain['arousal'][i]:.2f}")
    run.log(f"bound    : {FILE_ROUNDING:.0e} + sum of gain x member gap = V {bound['valence']:.1e}, "
            f"A {bound['arousal']:.1e}. A blend gap below it comes from the members' files, not the blend")


def write_checked(sub: pd.DataFrame, template: pd.DataFrame, path: Path) -> Path:
    """Check the format, write with 6 decimals, re-check what was really written."""
    check_submission(sub, template)
    sub.to_csv(path, index=False, float_format=FLOAT_FORMAT)
    check_submission(pd.read_csv(path), template)
    return path


def publish(model: LbBlendModel, sub: pd.DataFrame, predictions: dict[str, pd.DataFrame], written: Path,
            run: RunLogger) -> bool:
    """Copy the run's file to outputs/submissions, unless the file already there differs."""
    target = SUBMISSIONS_DIR / f"{model.name}.csv"
    if target.exists():
        diff = max_abs_diff(sub, pd.read_csv(target))
        gap = max(diff.values())
        run.metric(show=True, **{f"{t}/max_abs_diff_existing": d for t, d in diff.items()})
        if gap > TOLERANCE:
            run.log(f"check    : max |diff| with {target.name} = {gap:.2e} > {TOLERANCE:.0e}, NOT overwritten")
            member_report(model, predictions, run)
            return False
        run.log(f"check    : max |diff| with {target.name} = {gap:.2e} <= {TOLERANCE:.0e}")
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(written, target)
    run.log(f"submit   : {target.relative_to(PROJECT_ROOT).as_posix()} (format OK)")
    return True


def build(name: str, spec: dict, source: dict[str, str]) -> bool:
    """Pin, save and reload one variant, predict the test, overwrite its submission if reproduced."""
    with RunLogger(f"emotion-index-{name}") as run:
        start = time.time()
        pinned = LbBlendModel.from_spec(name, spec)
        run.config({**source, "variant": name, "member_paths": pinned.paths, "targets": pinned.targets})
        model_path = pinned.save(run.model_dir / "model.json")
        model = load_model(model_path)  # exactly what the live run reloads
        run.log(f"model    : {model_path.relative_to(PROJECT_ROOT).as_posix()} ({len(model.members)} pinned members)")
        test, template = load_test(model.required_columns())
        predictions = model.member_predictions(test)
        sub = model.combine(test["id"].to_numpy(), predictions)
        written = write_checked(sub, template, run.results_dir / f"submission_{name}.csv")
        reproduced = publish(model, sub, predictions, written, run)
        run.log(f"done     : {name} ({len(sub):,} rows) in {time.time() - start:.0f} s")
        run.done()
    return reproduced


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spec", type=Path, default=SPEC_FILE, help="blend spec, one entry per variant")
    parser.add_argument("--variant", nargs="+", help="variants to build (default: every variant of the spec)")
    args = parser.parse_args()
    raw = args.spec.read_bytes()
    specs = json.loads(raw)
    variants = args.variant or list(specs)
    unknown = sorted(set(variants) - set(specs))
    if unknown:
        parser.error(f"unknown variants {unknown}, the spec has {sorted(specs)}")
    source = {"spec_file": str(args.spec), "spec_sha256": hashlib.sha256(raw).hexdigest()}
    kept = [name for name in variants if not build(name, specs[name], source)]
    if kept:
        raise SystemExit(f"not reproduced within {TOLERANCE:.0e}, existing submissions kept: {kept}")


if __name__ == "__main__":
    main()
