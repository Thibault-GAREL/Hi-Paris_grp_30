# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Emotion by theme (organizers' thematic dictionary) and the 2023 test.

1. Polysemy: how many speeches a polysemous term alone would wrongly tag.
2. Emotion by theme, measured as a gap to the mean of the SAME parliament: French and
   English speeches are not on the same lexicon scale (translation), so a raw comparison
   across parliaments would mix the theme effect with the language effect.
3. The 2023 hypothesis: the Assemblée's predicted arousal peaks in 2023. Is it the
   pension reform? We recompute the yearly series without the pension speeches.

Prerequisite: python -m src.data.themes (theme tags), python -m src.models.train_index cfinal.

Usage:
    python -m src.analysis.emotion_themes
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.emotion_paper_figures import AQUA, BLUE, INK, INK_2, ORANGE, OUT_DIR, _save, _style
from src.data.feature_store import load_features
from src.data.themes import load_themes
from src.models.emotion_index import EmotionIndexModel
from src.models.predict import latest_model_path

PENSIONS = "retraites_social"
THEME_LABELS = {
    "economie_emploi": "Économie & emploi",
    "finances_publiques": "Finances publiques",
    "retraites_social": "Retraites & social",
    "immigration_asile": "Immigration & asile",
    "europe_souverainete": "Europe & souveraineté",
    "climat_energie": "Climat & énergie",
    "sante_crise_sanitaire": "Santé & crise sanitaire",
    "institutions_democratie": "Institutions & démocratie",
    "international_defense": "International & défense",
    "numerique_ia_info": "Numérique, IA & info",
}
MIN_SPEECHES = 300  # per parliament x theme (or year) cell


def speeches_with_themes() -> pd.DataFrame:
    """Train + test: predicted emotion (cfinal), parliament, year and theme flags."""
    model = EmotionIndexModel.load(latest_model_path("cfinal"))
    cols = sorted(set(model.required_columns()) | {"id", "date", "source"})
    frames = []
    for split in ("train", "test"):
        feats = load_features(split, cols)
        themes = load_themes(split)
        if not (themes["id"].to_numpy() == feats["id"].astype(str).to_numpy()).all():
            raise ValueError(f"{split}: theme tags and features are not aligned")
        pred = model.predict(feats)
        frame = pd.DataFrame({
            "source": feats["source"].to_numpy(),
            "year": pd.to_datetime(feats["date"], errors="coerce").dt.year.to_numpy(),
            "valence": pred.iloc[:, 1].to_numpy(), "arousal": pred.iloc[:, 2].to_numpy(),
        })
        for theme in THEME_LABELS:
            frame[theme] = themes[f"{theme}_hits"].to_numpy() > 0  # non-polysemous terms only
            frame[f"{theme}_poly_only"] = (themes[f"{theme}_hits"].to_numpy() == 0) & (themes[f"{theme}_poly"].to_numpy() > 0)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def polysemy_table(data: pd.DataFrame) -> pd.DataFrame:
    """Share of speeches tagged per theme, and the false tags a polysemous term alone would add."""
    rows = []
    for theme, label in THEME_LABELS.items():
        rows.append({"theme": label, "share_tagged": data[theme].mean(),
                     "share_polysemous_only": data[f"{theme}_poly_only"].mean()})
    table = pd.DataFrame(rows)
    table["extra_if_polysemous_counted"] = table["share_polysemous_only"] / table["share_tagged"]
    return table.sort_values("share_tagged", ascending=False)


def theme_gaps(data: pd.DataFrame) -> pd.DataFrame:
    """Mean emotion of each theme minus its parliament's mean, averaged over parliaments."""
    base = data.groupby("source")[["valence", "arousal"]].mean()
    rows = []
    for theme, label in THEME_LABELS.items():
        tagged = data[data[theme]]
        by_source = tagged.groupby("source").agg(valence=("valence", "mean"), arousal=("arousal", "mean"),
                                                 n=("valence", "size"))
        by_source = by_source[by_source["n"] >= MIN_SPEECHES]
        gaps = by_source[["valence", "arousal"]] - base.loc[by_source.index]
        weights = by_source["n"] / by_source["n"].sum()
        row = {"theme": label, "n": int(by_source["n"].sum()),
               "valence_gap": float((gaps["valence"] * weights).sum()),
               "arousal_gap": float((gaps["arousal"] * weights).sum())}
        row.update({f"arousal_gap_{s}": gaps.loc[s, "arousal"] for s in gaps.index})
        row.update({f"valence_gap_{s}": gaps.loc[s, "valence"] for s in gaps.index})
        rows.append(row)
    return pd.DataFrame(rows).sort_values("arousal_gap")


def assemblee_years(data: pd.DataFrame, first: int = 2012) -> pd.DataFrame:
    """Assemblée yearly arousal: all speeches, without pension speeches, pension speeches only."""
    an = data[(data["source"] == "assemblee") & (data["year"] >= first)]
    out = an.groupby("year").agg(all=("arousal", "mean"), n=("arousal", "size"),
                                 pension_share=(PENSIONS, "mean"))
    out["without_pensions"] = an[~an[PENSIONS]].groupby("year")["arousal"].mean()
    pens = an[an[PENSIONS]].groupby("year")["arousal"].agg(["mean", "size"])
    out["pensions_only"] = pens["mean"].where(pens["size"] >= MIN_SPEECHES)
    return out[out["n"] >= 500]


def figure(gaps: pd.DataFrame, years: pd.DataFrame) -> None:
    """(a) emotion gap of each theme; (b) the Assemblée 2023 peak with and without pensions."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.4), gridspec_kw={"width_ratios": [1.15, 1]})

    y = np.arange(len(gaps))
    ax1.axvline(0, color=INK_2, linewidth=0.8)
    for col, color, label, dy in (("valence_gap", BLUE, "Valence", 0.15), ("arousal_gap", ORANGE, "Arousal", -0.15)):
        ax1.hlines(y + dy, 0, gaps[col], color=color, linewidth=2)
        ax1.scatter(gaps[col], y + dy, s=22, color=color, edgecolors="white", linewidths=1, zorder=3, label=label)
    ax1.set_yticks(y)
    ax1.set_yticklabels(gaps["theme"], fontsize=7)
    ax1.set_xlabel("Écart à la moyenne du même parlement", fontsize=7.5)
    ax1.set_title("a. Émotion prédite par thème", fontsize=8, color=INK, loc="left")
    _style(ax1)
    ax1.grid(axis="y", visible=False)
    ax1.grid(axis="x", color="#e6e5e0", linewidth=0.8)
    ax1.set_xticks([-0.01, 0, 0.01, 0.02])
    ax1.set_xticklabels(["−0,01", "0", "+0,01", "+0,02"])
    ax1.legend(fontsize=7, frameon=False, loc="lower right")

    ax2.plot(years.index, years["all"], color=BLUE, linewidth=2, label="Tous les discours")
    ax2.plot(years.index, years["without_pensions"], color=AQUA, linewidth=2, label="Sans « Retraites & social »")
    ax2.plot(years.index, years["pensions_only"], color=ORANGE, linewidth=2, label="« Retraites & social » seuls")
    ax2.set_title("b. Assemblée nationale : arousal moyen prédit", fontsize=8, color=INK, loc="left")
    ax2.set_xlabel("Année", fontsize=7.5)
    ax2.set_xticks([2012, 2015, 2018, 2021, 2024])
    _style(ax2)
    ax2.legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout()
    _save(fig, "fig7_emotion_par_theme")


def main() -> None:
    data = speeches_with_themes()
    print(f"speeches : {len(data):,}, with at least one theme: {data[list(THEME_LABELS)].any(axis=1).mean():.1%}")

    poly = polysemy_table(data)
    gaps = theme_gaps(data)
    years = assemblee_years(data)
    pd.set_option("display.width", 220)
    print("\nPolysemy\n", poly.round(4).to_string(index=False))
    print("\nGaps\n", gaps[["theme", "n", "valence_gap", "arousal_gap"]].round(4).to_string(index=False))
    print("\nAssemblée\n", years.round(4).to_string())

    figure(gaps, years)
    poly.to_csv(OUT_DIR / "fig7_polysemie.csv", index=False)
    gaps.to_csv(OUT_DIR / "fig7_ecarts_par_theme.csv", index=False)
    years.to_csv(OUT_DIR / "fig7_assemblee_par_annee.csv")
    print(f"data     : fig7_*.csv in {OUT_DIR}")


if __name__ == "__main__":
    main()
