"""Train-only reference banks ranked by Gaussian concentration."""

import math

import numpy as np
import pandas as pd

from .config import REFERENCE_FLOOR, REFERENCE_MIN_TOKENS, R4_INTERVAL_WIDTH, R4_MIN_COVERAGE, Recipe

DEBUG_BANK_SIZE = 1294
DEBUG_DEVELOPMENT_ROWS = 8214


def reference_budget(rows: int) -> int:
    """Preserve the validated DEBUG reference ratio at the scale of the fit."""
    return max(1, math.floor(DEBUG_BANK_SIZE * rows / DEBUG_DEVELOPMENT_ROWS + .5))


def emotional_intervals(values: pd.Series) -> pd.Series:
    """Use the frozen 0.20-wide R4 intervals, with the score 1 included."""
    edges = np.round(np.linspace(0, 1, round(1 / R4_INTERVAL_WIDTH) + 1), 10)
    edges[-1] = np.nextafter(1., np.inf)
    return pd.cut(values, edges, right=False, labels=False)


def valence_bank(pool: pd.DataFrame, budget: int) -> tuple[pd.DataFrame, dict]:
    """Use S2 emotional bands with Gaussian concentration as the primary rank."""
    available = pool.loc[pool["score"].notna() & pool["confidence"].gt(0) & pool["has_context"]]
    eligible = available.loc[available["nrc_matched_tokens"].ge(REFERENCE_MIN_TOKENS)]
    fraction = min(1., (budget - .5) / max(len(eligible), 1))
    count = math.ceil(fraction * len(eligible))
    top = eligible.sort_values(["probability", "confidence", "id"], ascending=[False, False, True]).head(count)
    floor = float(top["probability"].min() * REFERENCE_FLOOR)
    ranked = eligible.loc[eligible["probability"].ge(floor)].copy()
    ranked["_band"] = pd.cut(ranked["score"], (0., .40, .45, .55, .60, 1.), include_lowest=True)
    ranked = ranked.sort_values(["probability", "confidence", "id"], ascending=[False, False, True])
    rank = ranked.groupby("_band", observed=True).cumcount()
    selected = ranked.assign(_rank=rank).sort_values(
        ["_rank", "probability", "confidence", "id"], ascending=[True, False, False, True],
    ).head(len(top)).drop(columns=["_rank", "_band"])
    return selected, {"eligible_before_floor": len(eligible), "gaussian_floor": floor,
                      "base_fraction": fraction, "neighbor_confidence": "C_gaussian"}


def arousal_bank(pool: pd.DataFrame, budget: int) -> tuple[pd.DataFrame, dict]:
    """Use R4_70 emotion and source balancing with a conditional Gaussian floor."""
    covered = pool.loc[pool["score"].notna() & pool["confidence"].gt(0) & pool["has_context"]
                       & pool["nrc_word_coverage"].ge(R4_MIN_COVERAGE)
                       & pool["nrc_matched_tokens"].ge(REFERENCE_MIN_TOKENS)]
    top = covered.sort_values(["probability", "confidence", "id"], ascending=[False, False, True]).head(budget)
    threshold = float(top["probability"].min())
    intervals = emotional_intervals(covered["score"])
    usual = covered["probability"].ge(threshold * REFERENCE_FLOOR)
    counts = intervals.loc[usual].value_counts()
    poor = intervals.map(counts).fillna(0).lt(budget / 5)
    eligible = covered.loc[covered["probability"].ge(threshold * np.where(poor, .70, REFERENCE_FLOOR))]
    ranked = eligible.assign(interval=emotional_intervals(eligible["score"])).sort_values(
        ["probability", "confidence", "id"], ascending=[False, False, True],
    )
    ranked["_source_round"] = ranked.groupby(["interval", "source"], observed=True).cumcount()
    ranked = ranked.sort_values(["_source_round", "probability", "confidence", "id"], ascending=[True, False, False, True])
    ranked["_interval_round"] = ranked.groupby("interval", observed=True).cumcount()
    selected = ranked.sort_values(["_interval_round", "probability", "confidence", "id"],
                                  ascending=[True, False, False, True]).head(budget)
    return selected, {"eligible_before_floor": len(covered), "eligible_after_floor": len(eligible),
                      "gaussian_rank_cutoff": threshold, "ordinary_gaussian_floor": threshold * REFERENCE_FLOOR,
                      "sparse_interval_gaussian_floor": threshold * .70, "neighbor_confidence": "C_gaussian"}


def select_references(data: pd.DataFrame, recipe: Recipe, budget: int,
                      has_context: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """Build the bank for a frozen recipe without consulting validation."""
    pool = data[["id", "source", "nrc_word_coverage", "nrc_matched_tokens"]].copy()
    pool["score"] = data[recipe.estimator]
    pool["confidence"] = data[f"C_{recipe.axis}"]
    pool["probability"] = data[f"{recipe.axis}_gaussian_probability"]
    pool["has_context"] = has_context
    bank, audit = (valence_bank if recipe.axis == "V" else arousal_bank)(pool, budget)
    if len(bank) < recipe.k or not bank["id"].is_unique:
        raise ValueError(f"Insufficient unique references for {recipe.estimator}.")
    return bank, {"strategy": recipe.bank, "requested_count": budget, **audit}
