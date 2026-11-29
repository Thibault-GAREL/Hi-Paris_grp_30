# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Figures of the label-free emotion index, for the 2-page paper (PNG + PDF).

Every number drawn here is either computed from the feature store or copied from the
leaderboard (LEADERBOARD below), so the figures can be rebuilt at any time.

Usage:
    python -m src.analysis.emotion_paper_figures
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src.config import PROJECT_ROOT
from src.data.feature_store import load_features
from src.models.emotion_index import EmotionIndexModel, lexicon_hits
from src.models.predict import latest_model_path

OUT_DIR = PROJECT_ROOT / "paper" / "daniel_emotion"

# Reference palette (dataviz skill, light mode), validated: categorical slots 1-4.
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK_2, GRID, SURFACE, NEUTRAL = "#0b0b0b", "#52514e", "#e6e5e0", "#ffffff", "#f0efec"
PARLIAMENTS = {  # fixed colour per entity, never per rank
    "assemblee": ("Assemblée nationale", BLUE),
    "senat": ("Sénat", ORANGE),
    "uk_commons": ("UK Commons", AQUA),
    "us_congress": ("US Congress", YELLOW),
}

# Interim leaderboard scores (HFactory, 28 Nov 2026).
LEADERBOARD = pd.DataFrame(
    {
        "step": ["Lexique\nNRC brut", "+ débruitage\nbayésien (c1)", "+ agrégation\ndes familles (c6)",
                 "+ indices\nd'arousal (c7)", "+ mise à\nl'échelle (cfinal)"],
        "valence": [0.27, 0.26, 0.28, 0.27, 0.30],
        "arousal": [0.13, 0.11, 0.27, 0.32, 0.37],
    }
)


def _style(ax: plt.Axes) -> None:
    """Recessive grid and axes, text in ink tokens."""
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def _save(fig: plt.Figure, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{name}.{ext}", dpi=220, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"figure   : {name}.png / .pdf")


def fig1_noise_share(train: pd.DataFrame) -> pd.DataFrame:
    """Share of the lexicon score's variance that is measurement noise, by length."""
    n = lexicon_hits(train)
    bins = pd.qcut(n, 20, labels=False, duplicates="drop")
    rows = []
    for target, mean_col, std_col in (("valence", "nrc_V_mean", "nrc_V_std"), ("arousal", "nrc_A_mean", "nrc_A_std")):
        frame = pd.DataFrame({"x": train[mean_col], "se2": train[std_col] ** 2 / n, "n": n, "b": bins})
        g = frame.groupby("b").agg(n_med=("n", "median"), var=("x", "var"), se2=("se2", "mean"))
        g["noise_share"] = (g["se2"] / g["var"]).clip(upper=1) * 100
        g["target"] = target
        rows.append(g)
    table = pd.concat(rows)

    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    for target, color in (("valence", BLUE), ("arousal", ORANGE)):
        g = table[table.target == target]
        ax.plot(g["n_med"], g["noise_share"], color=color, linewidth=2, marker="o", markersize=4.5,
                markeredgecolor=SURFACE, markeredgewidth=1, label=target.capitalize())
        ax.annotate(target.capitalize(), (g["n_med"].iloc[-1], g["noise_share"].iloc[-1]),
                    xytext=(6, 0), textcoords="offset points", color=INK, fontsize=8, va="center")
    v = table[table.target == "valence"]
    ax.annotate("Interjections\n(« Honteux ! »)\n17 % de bruit", (v["n_med"].iloc[0], v["noise_share"].iloc[0]),
                xytext=(8, 22), textcoords="offset points", fontsize=7, color=INK_2,
                arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 0.6})
    peak = v.loc[v["noise_share"].idxmax()]
    ax.annotate(f"Discours moyens\n{peak['noise_share']:.0f} % de bruit", (peak["n_med"], peak["noise_share"]),
                xytext=(12, 10), textcoords="offset points", fontsize=7, color=INK_2,
                arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 0.6})
    ax.set_xscale("log")
    ax.set_xlabel("Mots reconnus par le lexique NRC (échelle log)", fontsize=8)
    ax.set_ylabel("Part de la variance due au bruit (%)", fontsize=8)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    _style(ax)
    _save(fig, "fig1_bruit_selon_longueur")
    return table


def fig2_arousal_dimensions(train: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlations between arousal indicators: they barely agree."""
    labels = {
        "nrc_A_mean": "Lexique arousal (B)",
        "ctx_negative_high_arousal_fraction": "Mots de colère (H)",
        "nrc_V_mean_abs_neutral": "Extrémité émotionnelle (B)",
        "exclamation_density": "Exclamations (A)",
        "en_confrontation_density": "Confrontation (G)",
        "en_pronoun_you_density": "Interpellation « you » (G)",
        "question_density": "Questions (A)",
        "en_intensifier_density": "Intensifieurs (G)",
    }
    long = train[lexicon_hits(train) >= 20].sample(n=100_000, random_state=0)
    corr = long[list(labels)].rename(columns=labels).corr(method="spearman")

    cmap = LinearSegmentedColormap.from_list("div", [ORANGE, NEUTRAL, BLUE])
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    im = ax.imshow(corr.to_numpy(), cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right", fontsize=7, color=INK_2)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=7, color=INK_2)
    for i in range(len(corr)):
        for j in range(len(corr)):
            if i != j:
                ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=6, color=INK)
    for side in ax.spines.values():
        side.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=7, colors=INK_2)
    cbar.set_label("Corrélation de Spearman", fontsize=7, color=INK)
    cbar.outline.set_visible(False)
    _save(fig, "fig2_arousal_plusieurs_dimensions")
    return corr


def fig3_scale(spread_v: float = 1.3, spread_a: float = 1.6) -> None:
    """Why widening the output helps: CCC as a function of the output spread."""
    c = np.linspace(0.25, 2.5, 200)
    curves = {  # CCC(c)/CCC(1), with K = target variance + mean gap, fitted on the 0.5x test
        "Valence": (BLUE, lambda x: 3 * x / (x**2 + 2), 0.18 / 0.27, spread_v),
        "Arousal": (ORANGE, lambda x: 4.01 * x / (x**2 + 3.01), 0.08 / 0.13, spread_a),
    }
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    ax.axvline(1, color=GRID, linewidth=1, zorder=0)
    for name, (color, f, observed_half, chosen) in curves.items():
        ax.plot(c, f(c), color=color, linewidth=2, label=name)
        ax.plot([0.5], [observed_half], "o", color=color, markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.2)
        ax.plot([chosen], [f(chosen)], "D", color=color, markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.2)
        ax.annotate(name, (2.5, f(2.5)), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK, va="center")
    ax.annotate("Test « ×0,5 » observé\n(0,27 → 0,18 ; 0,13 → 0,08)", (0.5, 0.64), xytext=(10, -34),
                textcoords="offset points", fontsize=7, color=INK_2,
                arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 0.6})
    ax.annotate("Échelle choisie\n(×1,3 / ×1,6)", (1.6, curves["Arousal"][1](1.6)), xytext=(8, -36),
                textcoords="offset points", fontsize=7, color=INK_2,
                arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 0.6})
    ax.set_xlabel("Dispersion de la sortie (multiple de celle du lexique)", fontsize=8)
    ax.set_ylabel("Score relatif (1 = lexique)", fontsize=8)
    ax.set_ylim(0.3, 1.25)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    _style(ax)
    _save(fig, "fig3_echelle_de_sortie")


def fig4_leaderboard() -> None:
    """The ladder: one change per submission, leaderboard score after each step."""
    x = np.arange(len(LEADERBOARD))
    width = 0.36
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    for offset, (col, color, label) in zip((-width / 2 - 0.01, width / 2 + 0.01),
                                           (("valence", BLUE, "Valence"), ("arousal", ORANGE, "Arousal"))):
        bars = ax.bar(x + offset, LEADERBOARD[col], width=width, color=color, label=label,
                      edgecolor=SURFACE, linewidth=1)
        for i in (0, len(x) - 1):  # selective labels: start and finish
            ax.annotate(f"{LEADERBOARD[col].iat[i]:.2f}", (x[i] + offset, LEADERBOARD[col].iat[i]),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7, color=INK)
    ax.set_xticks(x, LEADERBOARD["step"], fontsize=7, color=INK_2)
    ax.set_ylabel("Score au leaderboard (intermédiaire)", fontsize=8)
    ax.set_ylim(0, 0.42)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    _style(ax)
    _save(fig, "fig4_progression_leaderboard")


def fig5_parliaments(model: EmotionIndexModel) -> pd.DataFrame:
    """Predicted emotionality by parliament and year (train + test, cfinal model)."""
    cols = sorted(set(model.required_columns()) | {"date", "source"})
    frames = []
    for split in ("train", "test"):
        df = load_features(split, cols)
        pred = model.predict(df)
        frames.append(pd.DataFrame({"source": df["source"].to_numpy(),
                                    "year": pd.to_datetime(df["date"], errors="coerce").dt.year.to_numpy(),
                                    "valence": pred.iloc[:, 1].to_numpy(), "arousal": pred.iloc[:, 2].to_numpy()}))
    data = pd.concat(frames).dropna(subset=["year"])
    yearly = data.groupby(["source", "year"]).agg(valence=("valence", "mean"), arousal=("arousal", "mean"),
                                                  n=("valence", "size")).reset_index()
    yearly = yearly[(yearly["n"] >= 500) & (yearly["year"] >= 1995)]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, target in zip(axes, ("arousal", "valence")):
        for source, (label, color) in PARLIAMENTS.items():
            g = yearly[yearly["source"] == source]
            ax.plot(g["year"], g[target], color=color, linewidth=2, label=label)
        ax.set_title(f"{target.capitalize()} moyenne prédite", fontsize=8, color=INK, loc="left")
        ax.set_xlabel("Année", fontsize=8)
        _style(ax)
    # One shared legend under both panels: end-of-line labels collided (lines end close).
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, "fig5_emotion_par_parlement")
    return yearly


def main() -> None:
    cols = ["nrc_V_mean", "nrc_V_std", "nrc_A_mean", "nrc_A_std", "nrc_hit_count_log",
            "ctx_negative_high_arousal_fraction", "nrc_V_mean_abs_neutral", "exclamation_density",
            "en_confrontation_density", "en_pronoun_you_density", "question_density", "en_intensifier_density"]
    train = load_features("train", cols)
    noise = fig1_noise_share(train)
    corr = fig2_arousal_dimensions(train)
    fig3_scale()
    fig4_leaderboard()
    yearly = fig5_parliaments(EmotionIndexModel.load(latest_model_path("cfinal")))
    noise.to_csv(OUT_DIR / "fig1_data.csv")
    corr.to_csv(OUT_DIR / "fig2_data.csv")
    LEADERBOARD.to_csv(OUT_DIR / "fig4_data.csv", index=False)
    yearly.to_csv(OUT_DIR / "fig5_data.csv", index=False)
    print(f"data     : fig*_data.csv in {OUT_DIR}")


if __name__ == "__main__":
    main()
