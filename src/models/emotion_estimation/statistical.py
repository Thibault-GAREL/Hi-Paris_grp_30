"""Symmetric NRC moments on the supplied aggregates."""

import numpy as np
import pandas as pd

from .confidence import concentration, gaussian_confidence, unit_interval_mass_outside
from .config import GAUSSIAN_WINDOW, GAUSSIAN_WINDOWS, RECIPES

MOMENTS = ("mean", "std", "mean_abs_neutral", "min", "max")
NRC_COLUMNS = ["nrc_hit_count_log", "nrc_word_coverage",
               *(f"nrc_{axis}_{kind}" for axis in "VA"
                 for kind in (*MOMENTS, "q10", "median", "q90"))]
ROUNDING = 1e-7


def nrc_match_counts(hit_log: np.ndarray) -> pd.arrays.IntegerArray:
    """Recover integer token counts from log1p within the CSV rounding tolerance."""
    with np.errstate(over="ignore", invalid="ignore"):
        counts = np.rint(np.expm1(hit_log))
    valid = np.isfinite(counts) & (counts >= 0) & (counts < 2**53)
    return pd.array(np.where(valid, counts, np.nan), dtype="Int64")


def symmetric_moments(mean: np.ndarray, std: np.ndarray, absolute: np.ndarray,
                      minimum: np.ndarray, maximum: np.ndarray, n: np.ndarray,
                      strength: float) -> dict[str, np.ndarray]:
    """Reuse historical mean bounds and bound the unidentified absolute third moment."""
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("Extreme weighting must be finite and nonnegative.")
    valid = (
        (n > 0) & np.isfinite(n) & np.isfinite(mean) & np.isfinite(std) & np.isfinite(absolute)
        & np.isfinite(minimum) & np.isfinite(maximum) & (minimum >= 0) & (maximum <= 1)
        & (mean >= minimum - ROUNDING) & (mean <= maximum + ROUNDING)
        & (minimum <= maximum) & (std >= 0) & (absolute >= 0) & (absolute <= .5 + ROUNDING)
    )
    d, q = mean - .5, std**2 + (mean - .5)**2
    m = np.maximum(absolute, np.abs(d))
    positive, negative = (m + d) / 2, (m - d) / 2
    pos_support, neg_support = np.maximum(maximum - .5, 0), np.maximum(.5 - minimum, 0)
    q_pos_lo = np.maximum(0, np.maximum(positive**2, q - neg_support * negative) - ROUNDING)
    q_pos_hi = np.minimum(q, np.minimum(q - negative**2, pos_support * positive) + ROUNDING)
    one_sided = (minimum >= .5) | (maximum <= .5)
    valid &= one_sided | (q_pos_lo <= q_pos_hi)
    q_side = np.where(minimum >= .5, q, 0)
    q_pos_lo = np.where(one_sided, q_side, q_pos_lo)
    q_pos_hi = np.where(one_sided, q_side, q_pos_hi)
    denom = 1 + strength * m
    z_lo = (d + strength * (2 * q_pos_lo - q)) / denom
    z_hi = (d + strength * (2 * q_pos_hi - q)) / denom
    lower, upper = np.clip(.5 + z_lo, minimum, maximum), np.clip(.5 + z_hi, minimum, maximum)
    z_lo, z_hi = lower - .5, upper - .5

    # For u=|X-.5|, E[u³] >= E[u²]²/E[u] by Cauchy–Schwarz.
    # On support [a,b], u³ <= (a+b)u²-ab*u.
    u_min = np.maximum(0, np.maximum(minimum - .5, .5 - maximum))
    u_max = np.maximum(pos_support, neg_support)
    r_lo = np.divide(q**2, m, out=np.zeros_like(q), where=m > 0)
    r_hi = (u_min + u_max) * q - u_min * u_max * m
    valid &= (r_lo <= r_hi + ROUNDING) | (strength == 0)
    r_hi = np.maximum(r_lo, r_hi)
    exact_third = (u_min == u_max) | ((minimum == maximum))
    # Round exported moments conservatively for nondegenerate third-moment bounds.
    r_lo = np.where(exact_third, r_lo, np.maximum(r_lo - ROUNDING, 0))
    r_hi = np.where(exact_third, r_hi, r_hi + ROUNDING)
    min_squared = np.where((z_lo <= 0) & (z_hi >= 0), 0, np.minimum(z_lo**2, z_hi**2))
    max_squared = np.maximum(z_lo**2, z_hi**2)
    variance_lo = np.maximum(0, (q + strength * r_lo) / denom - max_squared)
    centered_cap = np.clip((minimum + maximum) / 2, lower, upper)
    support_cap = np.maximum(0, (maximum - centered_cap) * (centered_cap - minimum))
    variance_hi = np.minimum(support_cap, (q + strength * r_hi) / denom - min_squared)
    valid &= variance_lo <= variance_hi + ROUNDING
    variance_hi = np.maximum(variance_lo, variance_hi)
    # With two or three hits, extrema and the sum determine the remaining moments.
    # Reconcile the implied moments with the exported aggregates before using them.
    a, b = minimum - .5, maximum - .5
    residual_sum = n * d - a - b
    residual = np.where(n == 3, np.clip(residual_sum, a, b), 0.)
    short = (
        ((n == 2) & (np.abs(residual_sum) <= ROUNDING))
        | ((n == 3) & (np.abs(residual_sum - residual) <= ROUNDING))
    )
    count = np.where(short, n, 1.)
    short_m = (np.abs(a) + np.abs(b) + np.abs(residual)) / count
    short_q = (a**2 + b**2 + residual**2) / count
    short &= (np.abs(short_m - m) <= ROUNDING) & (np.abs(short_q - q) <= ROUNDING)
    short_t = (a * np.abs(a) + b * np.abs(b) + residual * np.abs(residual)) / count
    short_r = (np.abs(a)**3 + np.abs(b)**3 + np.abs(residual)**3) / count
    short_denominator = 1 + strength * short_m
    short_z = ((a + b + residual) / count + strength * short_t) / short_denominator
    short_variance = np.maximum(0, (short_q + strength * short_r) / short_denominator - short_z**2)
    lower = np.where(short, .5 + short_z, lower)
    upper = np.where(short, .5 + short_z, upper)
    variance_lo = np.where(short, short_variance, variance_lo)
    variance_hi = np.where(short, short_variance, variance_hi)
    if strength == 0:
        lower = upper = mean
        variance_lo = variance_hi = std**2
    degenerate = (std == 0) & (maximum - minimum <= ROUNDING)
    variance_lo = np.where(degenerate, 0, variance_lo)
    variance_hi = np.where(degenerate, 0, variance_hi)
    effective_n = n * denom**2 / (1 + 2 * strength * m + strength**2 * q)
    return {
        **{key: np.where(valid, value, np.nan) for key, value in {
            "mean": (lower + upper) / 2, "mean_lower": lower, "mean_upper": upper,
            "variance": (variance_lo + variance_hi) / 2, "variance_lower": variance_lo,
            "variance_upper": variance_hi, "effective_n": np.minimum(n, effective_n),
        }.items()},
        "mean_exact": valid & (one_sided | short | (strength == 0)),
        "variance_exact": valid & (degenerate | short | (strength == 0)),
    }


def lexical_signals(frame: pd.DataFrame) -> pd.DataFrame:
    """Prepare original, interval-valued and Gaussian signals per axis."""
    result = frame[["id", "source", "nrc_word_coverage"]].copy()
    result["nrc_matched_tokens"] = nrc_match_counts(frame["nrc_hit_count_log"].to_numpy())
    n = result["nrc_matched_tokens"].to_numpy(dtype=float, na_value=np.nan)
    coverage = result["nrc_word_coverage"].to_numpy(dtype=float)
    fields: dict[str, np.ndarray] = {}
    for recipe in RECIPES:
        axis = recipe.axis
        mean, std, absolute, minimum, maximum = (
            frame[f"nrc_{axis}_{field}"].to_numpy(dtype=float) for field in MOMENTS
        )
        moments = symmetric_moments(mean, std, absolute, minimum, maximum, n, recipe.extremes_beta)
        mean_weighted, variance = moments["mean"], moments["variance"]
        sigma = np.sqrt(variance)
        probability = concentration(sigma, n, GAUSSIAN_WINDOW)
        fields.update({
            recipe.estimator: mean_weighted, f"C_{axis}": gaussian_confidence(probability, coverage, moments["effective_n"]),
            f"{axis}_original_mean": mean, f"{axis}_original_variance": std**2,
            **{f"{axis}_weighted_{name}": values for name, values in moments.items() if name != "mean"},
            f"{axis}_gaussian_probability": probability,
            f"{axis}_gaussian_lower": concentration(np.sqrt(moments["variance_upper"]), n, GAUSSIAN_WINDOW),
            f"{axis}_gaussian_upper": concentration(np.sqrt(moments["variance_lower"]), n, GAUSSIAN_WINDOW),
            f"{axis}_gaussian_outside_unit": unit_interval_mass_outside(mean_weighted, sigma),
            f"{axis}_weighted_standard_error_proxy": sigma / np.sqrt(moments["effective_n"]),
            **{f"{axis}_gaussian_window_{width:.2f}": concentration(sigma, n, width)
               for width in GAUSSIAN_WINDOWS},
        })
        real = frame[[f"nrc_{axis}_{field}" for field in ("q10", "median", "q90")]].to_numpy(dtype=float)
        predicted = mean[:, None] + std[:, None] * np.array([-1.2815515655, 0, 1.2815515655])
        fields[f"{axis}_original_gaussian_quantile_mae"] = np.where(
            n > 0, np.abs(real - predicted).mean(axis=1), np.nan,
        )
    return result.join(pd.DataFrame(fields, index=frame.index))
