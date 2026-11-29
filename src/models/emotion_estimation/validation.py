"""Lexical concordance and uncertainty diagnostics on held-out train speeches."""

from pathlib import Path

import numpy as np
import pandas as pd

from .confidence import concentration
from .config import GAUSSIAN_CUTS, GAUSSIAN_WINDOWS, RECIPES


def summarize_debug(records: pd.DataFrame, models: dict, out: Path) -> None:
    """Describe quality and conditional dispersion without labels or fitting."""
    stats = out / "statistics"
    bands = pd.cut(records["nrc_matched_tokens"].astype(float), [-1, 0, 4, 19, np.inf],
                   labels=["0", "1–4", "5–19", "20+"])
    length_bands = pd.cut(records["length_words"].astype(float), [-1, 4, 24, 99, np.inf],
                          labels=["0–4", "5–24", "25–99", "100+"])
    metric_rows, gaussian_rows, reference_rows = [], [], []
    sources = pd.read_parquet(stats / "train_references.parquet", columns=["id", "source", "estimator"])
    for recipe in RECIPES:
        axis, name = recipe.axis, recipe.estimator
        groupings = [("all", "all", records)]
        for scope, labels in (("source", records["source"]), ("nrc_tokens", bands), ("length", length_bands)):
            groupings.extend((scope, str(label), group) for label, group in records.groupby(labels, observed=True))
        for scope, label, frame in groupings:
            original = frame[f"{axis}_original_mean"].where(frame["nrc_matched_tokens"].gt(0))
            stat, final = frame[name], frame[f"{name}_prediction"]
            context = frame[f"{name}_context"].where(frame[f"{name}_usable_context"])
            low = frame[f"{axis}_weighted_variance_lower"]
            high = frame[f"{axis}_weighted_variance_upper"]
            variance_width = high - low
            tokens = frame["nrc_matched_tokens"].to_numpy(dtype=float, na_value=np.nan)
            metadata = {"axis": axis, "scope": scope, "group": label, "rows": len(frame)}
            metric_rows.append({
                **metadata, "original_nrc_rows": original.count(), "weighted_nrc_rows": stat.count(),
                "usable_context_rows": context.count(), "original_nrc_mean": original.mean(),
                "stat_mean": stat.mean(), "final_mean": final.mean(), "stat_std": stat.std(ddof=0),
                "final_std": final.std(ddof=0), "weighted_vs_original_mae": (stat - original).abs().mean(),
                "context_vs_weighted_nrc_mae": (context - stat).abs().mean(),
                "context_vs_weighted_nrc_rmse": np.sqrt(((context - stat)**2).mean()),
                "final_vs_original_mae": (final - original).abs().mean(),
                "mean_confidence": frame[f"C_{axis}"].mean(), "mean_quality": frame[f"{name}_quality"].mean(),
                "mean_contribution_context": frame[f"{name}_context_weight"].mean(),
                "neutral_fallbacks": frame[f"{name}_neutral_fallback"].sum(),
                "context_only": frame[f"{name}_route"].eq("context_only").sum(),
                "default_context_rows": frame[f"{name}_contextual_default"].sum(),
                "zero_distance_rows": frame[f"{name}_nearest_distance"].eq(0).sum(),
            })
            for window in GAUSSIAN_WINDOWS:
                probability = frame[f"{axis}_gaussian_window_{window:.2f}"]
                valid = probability.notna()
                width = pd.Series(concentration(np.sqrt(low.to_numpy()), tokens, window)
                                  - concentration(np.sqrt(high.to_numpy()), tokens, window))
                gaussian_rows.append({
                    **metadata, "window": window, "estimated_rows": valid.sum(),
                    "mean_probability": probability.mean(), "mean_coverage": frame["nrc_word_coverage"].mean(),
                    "mean_n_effective": frame[f"{axis}_weighted_effective_n"].mean(),
                    "zero_weighted_variance_rows": frame[f"{axis}_weighted_variance"].eq(0).sum(),
                    "exact_mean_rows": frame[f"{axis}_weighted_mean_exact"].sum(),
                    "exact_variance_rows": frame[f"{axis}_weighted_variance_exact"].sum(),
                    "mean_variance_interval_width": variance_width.mean(), "mean_probability_interval_width": width.mean(),
                    "mean_outside_unit_mass": frame[f"{axis}_gaussian_outside_unit"].mean(),
                    "original_quantile_fit_mae": frame[f"{axis}_original_gaussian_quantile_mae"].mean(),
                    **{f"count_P_ge_{cut:.2f}": probability.ge(cut).sum() for cut in GAUSSIAN_CUTS},
                })
        bank = pd.DataFrame({"id": models[name]["reference_ids"], "score": models[name]["reference_scores"]})
        bank = bank.merge(sources.loc[sources["estimator"].eq(name)], on="id", validate="one_to_one")
        for source, part in [("all", bank), *bank.groupby("source")]:
            score = part["score"]
            reference_rows.append({"axis": axis, "source": source, "rows": len(part),
                                   "low": score.lt(.40).sum(), "high": score.gt(.60).sum(),
                                   "neutral": score.between(.45, .55).sum(), "min": score.min(), "max": score.max()})
    pd.DataFrame(metric_rows).to_csv(stats / "debug_concordance.csv", index=False)
    pd.DataFrame(gaussian_rows).to_csv(stats / "debug_gaussian.csv", index=False)
    pd.DataFrame(reference_rows).to_csv(stats / "debug_reference_distribution.csv", index=False)
