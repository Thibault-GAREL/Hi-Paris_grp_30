# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Figures of the LLM vocabulary study (PNG for the web page, PDF for the paper).

Each parliament keeps the same colour on every figure (categorical slots 1 to 4 of
a colour-blind checked palette). A legend is always shown, and lines are also
labelled directly, so the reader never has to decode a colour alone.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

SOURCE_LABELS = {
    "us_congress": "US Congress",
    "assemblee": "Assemblée nationale",
    "senat": "Sénat",
    "uk_commons": "UK Commons",
    "italia": "Italian Parliament",
    "uk_open": "UK Commons (open data)",
    "italia_open": "Italian Chamber (open data)",
}
SOURCE_COLORS = {
    "us_congress": "#257de0",
    "assemblee": "#f47230",
    "senat": "#00b894",
    "uk_commons": "#f2a600",
    "italia": "#9b59b6",
    "uk_open": "#9c6500",
    "italia_open": "#5b2c83",
}
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
REFERENCE = "#9c9c9c"

# Header band, in inches from the top edge of the figure.
TITLE_TOP_IN = 0.04
SUBTITLE_TOP_IN = 0.28
LINE_HEIGHT_IN = 0.16
LEGEND_HEIGHT_IN = 0.24


def decimal_year(date: str) -> float:
    """'2022-11-30' -> 2022.91, to place a date on a year axis."""
    stamp = pd.Timestamp(date)
    return stamp.year + (stamp.dayofyear - 1) / 365.25


def _style() -> None:
    """Quiet axes and grid, so the data carries the ink."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "text.color": TEXT_PRIMARY,
            "axes.edgecolor": REFERENCE,
            "axes.linewidth": 0.6,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 9,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "lines.linewidth": 1.6,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def _legend_handles(sources: list[str]) -> list[Line2D]:
    return [Line2D([], [], color=SOURCE_COLORS[s], lw=2, label=SOURCE_LABELS[s]) for s in sources]


def _layout(fig: plt.Figure, title: str, subtitle: str, legend_sources: list[str] | None = None) -> None:
    """Reserve a header band of fixed height, lay the panels out below it, then fill it.

    The band holds the title, the subtitle (one or more lines) and, when given, a
    one-row legend. Its height is fixed in inches, so the header never runs into
    the panels whatever the figure height.
    """
    height = fig.get_figheight()
    n_lines = subtitle.count("\n") + 1
    legend_top = SUBTITLE_TOP_IN + n_lines * LINE_HEIGHT_IN + 0.04
    band = legend_top + (LEGEND_HEIGHT_IN if legend_sources else 0.0) + 0.06
    fig.tight_layout(rect=(0, 0, 1, 1 - band / height))

    def y(inches: float) -> float:
        return 1 - inches / height

    fig.text(0.01, y(TITLE_TOP_IN), title, fontsize=11, fontweight="bold", va="top", ha="left")
    fig.text(0.01, y(SUBTITLE_TOP_IN), subtitle, fontsize=8.5, color=TEXT_SECONDARY, va="top", ha="left",
             linespacing=1.3)
    if legend_sources:
        fig.legend(handles=_legend_handles(legend_sources), loc="upper left", bbox_to_anchor=(0.005, y(legend_top)),
                   ncol=len(legend_sources), handlelength=1.6, columnspacing=1.4, borderaxespad=0)


def _save(fig: plt.Figure, stem: Path) -> list[Path]:
    """Save as PNG and PDF next to each other, then free the figure."""
    paths = []
    for ext in ("png", "pdf"):
        path = stem.with_suffix(f".{ext}")
        fig.savefig(path)
        paths.append(path)
    plt.close(fig)
    return paths


def _release_rows(releases: dict[str, str], years_per_char: float = 0.14) -> list[tuple[str, float, int]]:
    """Spread the release labels over rows so that no two labels overlap.

    Greedy: each label goes to the first row whose previous label has ended.
    """
    rows_end: list[float] = []
    placed = []
    for name, date in sorted(releases.items(), key=lambda item: item[1]):
        x = decimal_year(date)
        width = 0.1 + years_per_char * len(name)
        row = next((i for i, end in enumerate(rows_end) if end < x), len(rows_end))
        if row == len(rows_end):
            rows_end.append(0.0)
        rows_end[row] = x + width
        placed.append((name, x, row))
    return placed


def _direct_labels(ax: plt.Axes, ends: list[tuple[str, float, float]], margin_after: float) -> None:
    """Label each line at its end.

    Lines that run to the recent years are labelled in the right margin, spread
    vertically so labels never touch, with a dotted leader in the series colour.
    Lines that stop earlier (UK Commons in 2019) are labelled just above their end.
    """
    margin = [end for end in ends if end[1] >= margin_after]
    inner = [end for end in ends if end[1] < margin_after]
    for source, x, y in inner:
        ax.annotate(SOURCE_LABELS[source], (x, y), xytext=(0, 7), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)

    low, high = ax.get_ylim()
    min_gap = 0.07 * (high - low)
    to_margin = blended_transform_factory(ax.transAxes, ax.transData)
    label_y = None
    for source, x, y in sorted(margin, key=lambda end: end[2]):
        label_y = y if label_y is None else max(y, label_y + min_gap)
        ax.plot([x, ax.get_xlim()[1]], [y, label_y], color=SOURCE_COLORS[source], lw=0.7, ls=":", zorder=1)
        ax.text(1.01, label_y, SOURCE_LABELS[source], transform=to_margin, va="center", ha="left", fontsize=8)


def plot_marker_index(index: pd.DataFrame, releases: dict[str, str], stem: Path) -> list[Path]:
    """Marker index per parliament and half-year, with public model releases."""
    _style()
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    ax.grid(axis="x", visible=False)
    ax.axhline(100, color=REFERENCE, lw=0.8, ls=(0, (3, 3)), zorder=1)

    sources = list(dict.fromkeys(index["source"]))
    ends = []
    for source in sources:
        part = index[index["source"] == source].sort_values("x")
        ax.plot(part["x"], part["index"], color=SOURCE_COLORS[source], marker="o", ms=3, zorder=3)
        ends.append((source, part["x"].iloc[-1], part["index"].iloc[-1]))

    x_max = index["x"].max()
    ax.set_xlim(index["x"].min() - 0.3, x_max + 0.4)
    ax.set_xticks(range(int(index["x"].min()) + 1, int(x_max) + 1, 2))
    ax.set_ylim(min(0.0, index["index"].min()), index["index"].max() * 1.32)
    ax.set_ylabel("index (2016 to 2022 average = 100)")

    for name, x, row in _release_rows(releases):
        ax.axvline(x, color=GRID, lw=1.0, zorder=0)
        ax.text(x + 0.05, 0.985 - 0.065 * row, name, transform=ax.get_xaxis_transform(),
                va="top", ha="left", fontsize=6.5, color=TEXT_SECONDARY)

    _direct_labels(ax, ends, margin_after=x_max - 2.5)
    _layout(
        fig,
        "LLM-style vocabulary in parliamentary speeches",
        "A priori marker words per million words, by half-year, indexed to the 2016 to 2022 average.\n"
        "Grey lines: public model releases (dates only, no attribution).",
        legend_sources=sources,
    )
    return _save(fig, stem)


def plot_word_rates(
    rates: pd.DataFrame,
    words: list[str],
    sources: list[str],
    chatgpt_date: str,
    stem: Path,
    title: str,
) -> list[Path]:
    """Small multiples, one panel per word: occurrences per million words per year."""
    _style()
    ncols = 4
    nrows = -(-len(words) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.4, 1.7 * nrows + 0.8), sharex=True)
    chatgpt = decimal_year(chatgpt_date)

    for ax, word in zip(axes.flat, words):
        ax.grid(axis="x", visible=False)
        ax.axvline(chatgpt, color=REFERENCE, lw=0.8, ls=(0, (3, 3)), zorder=0)
        for source in sources:
            part = rates[(rates["source"] == source) & (rates["word"] == word)].sort_values("year")
            ax.plot(part["year"] + 0.5, part["per_million"], color=SOURCE_COLORS[source], lw=1.4)
        ax.set_title(word, fontsize=8.5)
        ax.set_ylim(bottom=0)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(words):]:
        ax.set_visible(False)

    _layout(
        fig,
        title,
        "Occurrences per million words, by year. Dashed line: ChatGPT release (30 Nov 2022).",
        legend_sources=sources,
    )
    return _save(fig, stem)


def plot_excess_words(
    tables: dict[str, pd.DataFrame], top_k: int, year: int, stem: Path
) -> list[Path]:
    """Top replicated excess words per parliament, as a ratio to the trend."""
    _style()
    fig, axes = plt.subplots(1, len(tables), figsize=(7.4, 0.2 * top_k + 1.4))
    axes = [axes] if len(tables) == 1 else list(axes)

    for ax, (source, table) in zip(axes, tables.items()):
        ax.set_title(SOURCE_LABELS[source])
        top = table[table["replicated"]].nlargest(top_k, "ratio").iloc[::-1]
        if top.empty:
            ax.axis("off")
            ax.set_title(SOURCE_LABELS[source], loc="left")
            ax.text(0.0, 0.5, f"No word passes the test in {year}\n(ratio ≥ 1.5, z ≥ 4, replicated)",
                    transform=ax.transAxes, ha="left", va="center", fontsize=8, color=TEXT_SECONDARY)
            continue
        positions = range(len(top))
        ax.barh(positions, top["ratio"], height=0.62, color=SOURCE_COLORS[source], zorder=2)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"×{value:g}"))
        ax.axvline(1, color=REFERENCE, lw=0.8)
        ax.grid(axis="y", visible=False)
        ax.set_yticks(list(positions), labels=top.index, fontsize=7.5)
        for label, literature in zip(ax.get_yticklabels(), top["literature"]):
            if literature:
                label.set_fontweight("bold")
        for pos, ratio in zip(positions, top["ratio"]):
            ax.text(ratio, pos, f" ×{ratio:.1f}", va="center", fontsize=6.5, color=TEXT_SECONDARY)
        ax.set_xlabel("share of speeches / trend", fontsize=7)
        ax.tick_params(axis="x", labelsize=7)
        ax.set_xlim(right=ax.get_xlim()[1] * 1.8)

    _layout(
        fig,
        f"Words with the largest excess in {year}, all causes",
        "Found on the train split, replicated on the test split. Bold: a priori LLM marker.\n"
        "The other words can be policy topics and must be annotated before any claim.",
    )
    return _save(fig, stem)
