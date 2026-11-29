# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Figure and numbers of the task 1 paper, from the submitted predictions (cfinal).

Joins the cfinal predictions on the test split (372,812 speeches) with the parliament
and the date of each speech, then draws the mean predicted valence and arousal per
parliament and year. Only aggregates leave this script, never a speech.

Usage, from the project root (pytorch_py310, it reads the feature parquet):

    python -m src.paper.paper_task1_assets

Outputs, in paper/scientific_paper/: assets/fig_emotion.pdf and tables/emotion_numbers.tex.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "scientific_paper"
PREDICTIONS = ROOT / "outputs" / "results" / "cfinal.csv"
FEATURES = ROOT / "data" / "2-processed" / "features.parquet"
V, A = "valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"
SOURCES = {
    "us_congress": ("US Congress", "#2c7bd6"),
    "uk_commons": ("UK Commons", "#d28e05"),
    "assemblee": ("Assemblée nationale", "#e76624"),
    "senat": ("Sénat", "#00a888"),
}
MIN_SPEECHES = 300  # a year with fewer test speeches is too noisy to plot


def load() -> pd.DataFrame:
    features = pd.read_parquet(FEATURES, columns=["id", "date", "source"])
    data = features.merge(pd.read_csv(PREDICTIONS), on="id")
    data["source"] = data["source"].astype(str)
    data["year"] = pd.to_datetime(data["date"], errors="coerce").dt.year
    return data.dropna(subset=["year"])


def figure(data: pd.DataFrame) -> Path:
    yearly = data.groupby(["source", "year"]).agg(v=(V, "mean"), a=(A, "mean"), n=(V, "size")).reset_index()
    yearly = yearly[(yearly["n"] >= MIN_SPEECHES) & (yearly["year"] >= 1996)]
    plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 1.85))
    for ax, column, title in ((axes[0], "v", "Mean predicted valence"), (axes[1], "a", "Mean predicted arousal")):
        for source, (label, color) in SOURCES.items():
            part = yearly[yearly["source"] == source].sort_values("year")
            ax.plot(part["year"], part[column], color=color, lw=1.3, marker="o", ms=1.6, label=label)
        ax.set_title(title, fontsize=8, loc="left")
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_xlim(1995, 2027)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.88))
    path = OUT / "assets" / "fig_emotion.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)
    return path


def numbers(data: pd.DataFrame) -> Path:
    stats = data.groupby("source").agg(v=(V, "mean"), a=(A, "mean"), asd=(A, "std"))
    corr = data[[V, A]].corr().iloc[0, 1]
    macros = {
        "nTest": f"{len(data):,}".replace(",", "{,}"),
        "corrVA": f"{corr:.2f}",
    }
    for source, key in (("us_congress", "Us"), ("uk_commons", "Uk"), ("assemblee", "An"), ("senat", "Senat")):
        macros[f"val{key}"] = f"{stats.loc[source, 'v']:.3f}"
        macros[f"aro{key}"] = f"{stats.loc[source, 'a']:.3f}"
        macros[f"aroSd{key}"] = f"{stats.loc[source, 'asd']:.3f}"
    path = OUT / "tables" / "emotion_numbers.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()), encoding="utf-8")
    return path


if __name__ == "__main__":
    frame = load()
    print(f"speeches : {len(frame):,}")
    print(f"figure   : {figure(frame)}")
    print(f"numbers  : {numbers(frame)}")
