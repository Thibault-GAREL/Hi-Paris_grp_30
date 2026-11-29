# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Print in the terminal the exact numbers behind one chart of the web page.

Usage, from the project root (after `python -m src.web.build_site`):

    python -m src.web.show                          # list the charts
    python -m src.web.show index-us                 # marker index of the US Congress
    python -m src.web.show words-us --word crucial  # one word, per year
    python -m src.web.show words-france             # every French marker, summary

It reads web/data/llm_vocab.json, the very file the page displays, so the terminal
and the browser always show the same numbers.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable

import pandas as pd

from src.web.build_site import WEB_DATA_DIR

US = ["us_congress", "uk_commons"]
EUROPE = ["assemblee", "senat", "uk_commons", "italia"]
ITALY = ["italia", "italia_open"]
# UK and Italy rebuilt from open data up to 2026, next to the organizers' series
OPEN_DATA = ["uk_commons", "uk_open", "italia", "italia_open"]
FRANCE = ["assemblee", "senat"]
BASELINE = (2016, 2022)
SUMMARY_YEAR = 2024


def load() -> dict:
    path = WEB_DATA_DIR / "llm_vocab.json"
    if not path.is_file():
        raise SystemExit("web/data/llm_vocab.json is missing, run `python -m src.web.build_site` first")
    return json.loads(path.read_text(encoding="utf-8"))


def index_table(data: dict, sources: list[str]) -> pd.DataFrame:
    """Marker index per half-year (100 = average of 2016 to 2022), one column per parliament."""
    table = pd.DataFrame(data["marker_index"])
    table = table[table["source"].isin(sources)]
    return table.pivot(index="period", columns="source", values="index")[
        [s for s in sources if s in set(table["source"])]
    ].round(1)


def word_table(data: dict, sources: list[str], word: str | None) -> pd.DataFrame:
    """One word per year (per million words), or a summary of every marker word."""
    rates = pd.DataFrame(data["word_rates"])
    rates = rates[rates["source"].isin(sources)]
    if word:
        if word not in set(rates["word"]):
            raise SystemExit(f"unknown word {word!r}, choose among: {', '.join(sorted(set(rates['word'])))}")
        one = rates[rates["word"] == word]
        return one.pivot(index="year", columns="source", values="per_million").round(1)

    in_base = rates["year"].between(*BASELINE)
    baseline = rates[in_base].groupby(["word", "source"])["per_million"].mean().unstack()
    latest = rates[rates["year"] == SUMMARY_YEAR].set_index(["word", "source"])["per_million"].unstack()
    summary = pd.concat(
        {f"mean {BASELINE[0]}-{BASELINE[1]}": baseline, str(SUMMARY_YEAR): latest,
         f"ratio {SUMMARY_YEAR}/mean": latest / baseline},
        axis=1,
    )
    sort_key = (f"ratio {SUMMARY_YEAR}/mean", sources[0])
    return summary.sort_values(sort_key, ascending=False).round(2)


def italy_words(data: dict, word: str | None) -> pd.DataFrame:
    """Italian marker words per year (per million words), organizers' data then open data."""
    if word:
        return word_table(data, ITALY, word)
    rates = pd.DataFrame(data["word_rates"])
    rates = rates[rates["source"].isin(ITALY)]
    return rates.pivot_table(index="year", columns=["source", "word"], values="per_million").round(1)


def excess_table(data: dict, sources: list[str]) -> pd.DataFrame:
    """Words discovered on the train split and checked on the test split."""
    frames = []
    for source in sources:
        rows = data["excess_words"].get(source, [])
        if not rows:
            print(f"{source}: no word passes the test")
            continue
        frame = pd.DataFrame(rows).assign(source=source)
        frame["observed %"] = frame["observed"] * 100
        frame["expected %"] = frame["expected"] * 100
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    table = pd.concat(frames)
    columns = ["source", "word", "observed %", "expected %", "ratio", "z", "ratio_test", "replicated", "literature"]
    return table[columns].sort_values(["source", "ratio"], ascending=[True, False]).round(2)


def overlap_table(data: dict) -> pd.DataFrame:
    """Marker rate per million words, open data and organizers' data, on the years both cover."""
    table = pd.DataFrame(data.get("open_data_overlap", []))
    if table.empty:
        return table
    table["ratio"] = table["open_per_million"] / table["organizers_per_million"]
    return table.round(2)


def tests_table(data: dict) -> pd.DataFrame:
    """Marker set against the pre-ChatGPT trend, placebo and copy-paste robustness."""
    table = pd.DataFrame(data["marker_excess"])
    table["share observed %"] = table["share_observed"] * 100
    table["share expected %"] = table["share_expected"] * 100
    columns = ["test", "source", "year", "rate_per_million", "rate_expected_per_million", "rate_ratio",
               "rate_z", "share observed %", "share expected %"]
    return table[columns].round(2)


CHARTS: dict[str, tuple[str, Callable[[dict, argparse.Namespace], pd.DataFrame]]] = {
    "index-overview": ("marker index, every parliament", lambda d, a: index_table(d, ["us_congress", *EUROPE])),
    "index-us": ("marker index, US Congress", lambda d, a: index_table(d, ["us_congress"])),
    "index-europe": ("marker index, European parliaments", lambda d, a: index_table(d, EUROPE)),
    "words-us": ("English marker words (use --word)", lambda d, a: word_table(d, US, a.word)),
    "words-france": ("French marker words (use --word)", lambda d, a: word_table(d, FRANCE, a.word)),
    "index-italy": ("marker index, Italian Parliament (control)", lambda d, a: index_table(d, ITALY)),
    "words-italy": ("Italian marker words, per year (use --word)", lambda d, a: italy_words(d, a.word)),
    "excess-us": ("discovered excess words, US Congress", lambda d, a: excess_table(d, ["us_congress"])),
    "excess-france": ("discovered excess words, French Parliament", lambda d, a: excess_table(d, FRANCE)),
    "tests": ("statistical tests and controls", lambda d, a: tests_table(d)),
    "index-open": ("marker index, UK and Italy, organizers' data and open data", lambda d, a: index_table(d, OPEN_DATA)),
    "open-overlap": ("open data against the organizers' data, common years", lambda d, a: overlap_table(d)),
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Print the numbers behind one chart of the web page.")
    parser.add_argument("chart", nargs="?", choices=sorted(CHARTS), help="chart identifier")
    parser.add_argument("--word", help="one marker word, for words-us, words-france and words-italy")
    args = parser.parse_args(argv)

    if args.chart is None:
        print("charts:")
        for name, (label, _) in CHARTS.items():
            print(f"  {name:15s} {label}")
        return

    data = load()
    label, builder = CHARTS[args.chart]
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.max_columns", 20)
    print(f"{label}  (run {data.get('run', '?')})")
    print(builder(data, args).to_string())


if __name__ == "__main__":
    main()
