# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Build the figure and the test table of the 2-page scientific paper from the latest run.

No number of the paper's Table II is typed by hand: every row comes from
marker_excess.csv of the latest LLM vocabulary run.

Usage, from the project root (basic_env is enough):

    python -m src.paper.paper_assets

Outputs, in paper/scientific_paper/:
    assets/fig_index.pdf   AI vocabulary index by half-year, one line per chamber
    tables/tests.tex       rows of Table II (excess against the pre-ChatGPT trend)
    tables/numbers.tex     \\newcommand macros for the numbers quoted in the text
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "scientific_paper"

# Chambers shown, with the series that covers them after ChatGPT.
SERIES = {
    "us_congress": ("US Congress", "#2c7bd6"),
    "assemblee": ("Assemblée nationale", "#e76624"),
    "senat": ("Sénat", "#00a888"),
    "uk_open": ("UK Commons (open data)", "#9c6500"),
    "italia_open": ("Italian Chamber (open data)", "#6c3c97"),
}
CHATGPT = 2022 + 334 / 365  # 30 Nov 2022
ROWS = [  # (test, source, year, label) of Table II, in reading order
    ("real", "us_congress", 2024, "US Congress"),
    ("real_dedup", "us_congress", 2024, "\\quad without templates"),
    ("real", "assemblee", 2024, "Assemblée nationale"),
    ("real", "senat", 2025, "Sénat"),
    ("real", "uk_open", 2025, "UK Commons (open data)"),
    ("real", "italia_open", 2025, "Italian Chamber (open data)"),
]


def latest_run() -> Path:
    runs = sorted((ROOT / "outputs" / "results").glob("llm-vocab_run-*"))
    if not runs:
        raise FileNotFoundError("no llm-vocab run, launch python -m src.analysis.run_llm_vocabulary")
    return runs[-1]


def figure(run: Path) -> Path:
    index = pd.read_csv(run / "marker_index_by_half_year.csv")
    plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.1, 1.6))
    ax.axhline(100, color="#9c9c9c", lw=0.8, ls="--", zorder=1)
    ax.axvline(CHATGPT, color="#555555", lw=0.8, zorder=1)
    ax.text(CHATGPT - 0.08, 268, "ChatGPT", ha="right", va="top", fontsize=7, color="#555555")
    for source, (label, color) in SERIES.items():
        part = index[index["source"] == source].sort_values("x")
        width = 1.8 if source == "us_congress" else 1.1
        ax.plot(part["x"], part["index"], color=color, lw=width, marker="o", ms=1.8, label=label, zorder=3)
    ax.set_xlim(2012, 2027)
    ax.set_ylim(40, 275)
    ax.set_xticks(range(2012, 2027, 2))
    ax.set_ylabel("index, 2016 to 2022 = 100")
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.legend(ncol=5, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.2), fontsize=7, handlelength=1.6)
    fig.tight_layout(pad=0.3)
    path = OUT / "assets" / "fig_index.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)
    return path


def tables(run: Path) -> list[Path]:
    excess = pd.read_csv(run / "marker_excess.csv")

    def row(test: str, source: str, year: int) -> pd.Series:
        hit = excess[(excess["test"] == test) & (excess["source"] == source) & (excess["year"] == year)]
        return hit.iloc[0]

    lines = []
    for test, source, year, label in ROWS:
        r = row(test, source, year)
        z = f"{r['rate_z']:.1f}".replace("-", "$-$")
        strong = abs(r["rate_z"]) >= 2
        ratio = f"\\textbf{{{r['rate_ratio']:.2f}}}" if strong else f"{r['rate_ratio']:.2f}"
        lines.append(f"{label} & {year} & {r['rate_per_million']:.0f} & {r['rate_expected_per_million']:.0f} & "
                     f"{ratio} & {z} & {r['share_observed'] * 100:.1f} & {r['share_expected'] * 100:.1f} \\\\")
    tests = OUT / "tables" / "tests.tex"
    tests.parent.mkdir(parents=True, exist_ok=True)
    tests.write_text("\n".join(lines) + "\n", encoding="utf-8")

    placebo = excess[excess["test"] == "placebo"]
    index = pd.read_csv(run / "marker_index_by_half_year.csv")
    us = index[index["source"] == "us_congress"].set_index("period")["index"]
    words = pd.read_csv(run / "excess_words_us_congress.csv")
    us_row, dedup = row("real", "us_congress", 2024), row("real_dedup", "us_congress", 2024)
    macros = {
        "nSpeeches": f"{int(index['n_speeches'].sum()):,}".replace(",", "{,}"),
        "usRatio": f"{us_row['rate_ratio']:.2f}",
        "usZ": f"{us_row['rate_z']:.1f}",
        "usShare": f"{us_row['share_observed'] * 100:.1f}",
        "usShareExp": f"{us_row['share_expected'] * 100:.1f}",
        "usGap": f"{us_row['share_gap'] * 100:.1f}",
        "usDedupRatio": f"{dedup['rate_ratio']:.2f}",
        "usPeak": f"{us['2024-H1']:.0f}",
        "usLast": f"{us['2024-H2']:.0f}",
        "placeboSig": str(int((placebo["rate_z"].abs() >= 2).sum())),
        "placeboN": str(len(placebo)),
        "usWords": str(len(words)),
        "usReplicated": f"{words['replicated'].mean() * 100:.0f}",
        "runName": run.name.split("_date")[0].replace("_", r"\_"),
    }
    numbers = OUT / "tables" / "numbers.tex"
    numbers.write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()), encoding="utf-8")
    return [tests, numbers]


if __name__ == "__main__":
    run = latest_run()
    print(f"run      : {run.name}")
    print(f"figure   : {figure(run)}")
    for path in tables(run):
        print(f"table    : {path}")
