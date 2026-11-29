# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Run the whole LLM vocabulary study and save its tables, figures and web data.

Usage, from the project root, with the venv pytorch_py310:

    python -m src.analysis.run_llm_vocabulary            # reuse the parquet corpus
    python -m src.analysis.run_llm_vocabulary --rebuild  # re-read the raw CSVs first

Everything lands in outputs/results/llm-vocab_run-<NN>_date-<YYYY-MM-DD>/, the journal
in outputs/logs/llm-vocab_run-<NN>/run.log, and the summary metrics in MLflow (mlruns/).
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import pandas as pd

from src.analysis.llm_markers import (
    EN_CONTROLS,
    EN_MARKERS,
    FR_CONTROLS,
    FR_MARKERS,
    IT_CONTROLS,
    IT_MARKERS,
    markers_for,
)
from src.analysis.llm_vocabulary import (
    aggregate,
    count_markers,
    discover_excess_words,
    excess,
    first_of_template,
    marker_index,
    valid_years,
    word_rates,
    yearly_document_counts,
)
from src.analysis.plots import (
    SOURCE_COLORS,
    SOURCE_LABELS,
    plot_excess_words,
    plot_marker_index,
    plot_word_rates,
)
from src.config import Config, config
from src.data.make_dataset import build_italy_corpus, build_text_corpus, load_text_corpus
from src.run_logger import RunLogger


def count_all_sources(
    corpus: pd.DataFrame, cfg: Config, run: RunLogger
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Count the a priori markers of each parliament.

    Returns:
        (per year, per year with each copy-paste template counted once, per half-year).
    """
    by_year, by_year_unique, by_half = [], [], []
    for source in run.track(cfg.LLM_SOURCES, desc="markers"):
        markers, controls, confounds = markers_for(source)
        part = corpus[corpus["source"] == source]
        counts = count_markers(part, {**markers, **controls}, list(markers), confounds)
        unique = first_of_template(part)
        by_year.append(aggregate(counts, part[["source", "year"]]))
        by_year_unique.append(aggregate(counts[unique], part.loc[unique, ["source", "year"]]))
        by_half.append(aggregate(counts, part[["source", "year", "half"]]))
        run.log(
            f"  {source:12s}: {len(part):>7,} speeches, {counts['n_markers'].sum():>6,} marker occurrences, "
            f"{1 - unique.mean():.0%} copies of a template"
        )
    totals = ["n_speeches", "n_words", "n_markers", "any_marker"]
    return pd.concat(by_year), pd.concat(by_year_unique)[totals], pd.concat(by_half)[totals]


def test_marker_set(by_year: pd.DataFrame, cfg: Config, run: RunLogger, tag: str = "") -> pd.DataFrame:
    """Excess of the whole marker set after ChatGPT, plus the placebo with a fake break.

    Two measures per year: the marker rate per word (Poisson) and the share of
    speeches with at least one marker (binomial). The excess share is a lower bound
    on the share of speeches whose wording moved towards LLM style (Kobak et al.).
    `tag` is appended to the test names, for example "_dedup" for the robustness run.
    """
    tests = {
        "real": (cfg.LLM_BASELINE_START, cfg.LLM_BASELINE_END),
        "placebo": (cfg.LLM_PLACEBO_BASELINE_START, cfg.LLM_PLACEBO_BASELINE_END),
    }
    rows = []
    for source in cfg.LLM_SOURCES:
        table = by_year.loc[source]
        years = valid_years(table["n_speeches"], cfg.LLM_MIN_SPEECHES_PER_YEAR)
        table = table.loc[years]
        for test, baseline in tests.items():
            base_years = [y for y in years if baseline[0] <= y <= baseline[1]]
            targets = [y for y in years if y > baseline[1]] if test == "real" else cfg.LLM_PLACEBO_YEARS
            targets = [y for y in targets if y in years]
            if len(base_years) < 3 or not targets:
                continue
            for year in targets:
                rate = excess(table[["n_markers"]], table["n_words"], baseline, year, "rate").iloc[0]
                share = excess(table[["any_marker"]], table["n_speeches"], baseline, year, "share").iloc[0]
                rows.append(
                    {
                        "test": f"{test}{tag}",
                        "source": source,
                        "year": year,
                        "rate_per_million": rate["observed"] * 1e6,
                        "rate_expected_per_million": rate["expected"] * 1e6,
                        "rate_ratio": rate["ratio"],
                        "rate_ratio_kobak": rate["ratio_kobak"],
                        "rate_z": rate["z"],
                        "share_observed": share["observed"],
                        "share_expected": share["expected"],
                        "share_gap": share["gap"],
                        "share_z": share["z"],
                    }
                )
                prefix = f"{test}{tag}/{source}/{year}"
                run.metric(
                    **{
                        f"{prefix}/rate_ratio": rate["ratio"],
                        f"{prefix}/rate_z": rate["z"],
                        f"{prefix}/share_gap_pts": share["gap"] * 100,
                    }
                )
                run.log(
                    f"  {test + tag:13s} {source:12s} {year}: markers x{rate['ratio']:.2f} vs trend "
                    f"(z={rate['z']:+.1f}), speeches with a marker {share['observed']:.1%} "
                    f"vs {share['expected']:.1%} expected ({share['gap'] * 100:+.1f} pts, z={share['z']:+.1f})"
                )
    return pd.DataFrame(rows)


# Open data series and the organizers' series of the same chamber.
OPEN_DATA_PAIRS = {"uk_open": "uk_commons", "italia_open": "italia"}


def check_open_data(by_year: pd.DataFrame, cfg: Config, run: RunLogger) -> pd.DataFrame:
    """Marker rate of each open data series against the organizers' corpus, on common years.

    The open data go through our own cleaning, not the organizers' one. If the two
    rates agree on the years both cover, the open data series can be read like the
    others. Each series keeps its own trend anyway, so a level gap would not bias
    its post-ChatGPT test, only its comparison with the organizers' curve.
    """
    rows = []
    for open_source, organizers in OPEN_DATA_PAIRS.items():
        if open_source not in by_year.index.get_level_values(0) or organizers not in by_year.index.get_level_values(0):
            continue
        a, b = by_year.loc[open_source], by_year.loc[organizers]
        years = sorted(set(valid_years(a["n_speeches"], cfg.LLM_MIN_SPEECHES_PER_YEAR))
                       & set(valid_years(b["n_speeches"], cfg.LLM_MIN_SPEECHES_PER_YEAR)))
        for year in years:
            rate_a = a.loc[year, "n_markers"] / a.loc[year, "n_words"] * 1e6
            rate_b = b.loc[year, "n_markers"] / b.loc[year, "n_words"] * 1e6
            rows.append({"source": open_source, "organizers": organizers, "year": year,
                         "open_per_million": rate_a, "organizers_per_million": rate_b,
                         "open_words": int(a.loc[year, "n_words"]), "organizers_words": int(b.loc[year, "n_words"])})
        if years:
            part = pd.DataFrame([r for r in rows if r["source"] == open_source])
            ratio = part["open_per_million"].sum() / part["organizers_per_million"].sum()
            corr = part["open_per_million"].corr(part["organizers_per_million"]) if len(part) > 2 else float("nan")
            run.metric(**{f"open_data/{open_source}/level_ratio": ratio})
            run.log(f"  {open_source:12s} vs {organizers:10s}: {len(years)} common years ({years[0]} to {years[-1]}), "
                    f"marker rate x{ratio:.2f} of the organizers' one, year to year correlation {corr:+.2f}")
    return pd.DataFrame(rows)


def discover_all_sources(corpus: pd.DataFrame, cfg: Config, run: RunLogger) -> dict[str, pd.DataFrame]:
    """Data-driven discovery of excess words for every parliament with data in the target year."""
    baseline = (cfg.LLM_BASELINE_START, cfg.LLM_BASELINE_END)
    discovered = {}
    for source in cfg.LLM_SOURCES:
        part = corpus[corpus["source"] == source]
        per_year = part["year"].value_counts()
        if per_year.get(cfg.LLM_DISCOVERY_YEAR, 0) < cfg.LLM_MIN_SPEECHES_PER_YEAR:
            run.log(f"  {source:12s}: no data in {cfg.LLM_DISCOVERY_YEAR}, skipped")
            continue
        kept_years = valid_years(per_year, cfg.LLM_MIN_SPEECHES_PER_YEAR)
        part = part[part["year"].isin(kept_years)]
        doc_counts = yearly_document_counts(part, cfg.LLM_DISCOVERY_MIN_DF)
        table = discover_excess_words(
            doc_counts,
            source,
            baseline,
            cfg.LLM_DISCOVERY_YEAR,
            cfg.LLM_DISCOVERY_MIN_DOCS,
            cfg.LLM_DISCOVERY_MIN_RATIO,
            cfg.LLM_DISCOVERY_MIN_Z,
        )
        discovered[source] = table
        replicated = float(table["replicated"].mean()) if len(table) else 0.0
        literature = int(table["literature"].sum())
        run.metric(
            **{
                f"discovery/{source}/n_words": len(table),
                f"discovery/{source}/replication_rate": replicated,
                f"discovery/{source}/n_literature_markers": literature,
            }
        )
        top = ", ".join(table[table["replicated"]].nlargest(8, "ratio").index)
        run.log(
            f"  {source:12s}: {len(table)} words above trend in {cfg.LLM_DISCOVERY_YEAR}, "
            f"{replicated:.0%} replicated on test, {literature} a priori markers. Top ratios: {top}"
        )
    return discovered


def most_frequent_words(rates: pd.DataFrame, sources: list[str], markers: dict, controls: dict, k: int) -> list[str]:
    """Words for the small multiples: controls first, then the k most frequent markers.

    A fixed rule (frequency over all years) rather than a choice made after seeing the
    curves, so the figure cannot be cherry-picked.
    """
    part = rates[rates["source"].isin(sources) & rates["word"].isin(list(markers))]
    by_count = part.groupby("word")["count"].sum().sort_values(ascending=False)
    return list(controls) + list(by_count.index[: k - len(controls)])


def write_web_data(
    path: Path,
    cfg: Config,
    index: pd.DataFrame,
    rates: pd.DataFrame,
    summary: pd.DataFrame,
    discovered: dict[str, pd.DataFrame],
    overlap: pd.DataFrame | None = None,
) -> None:
    """One JSON file with every aggregate the web page needs (no speech text, no name)."""
    data = {
        "generated": date.today().isoformat(),
        "baseline": [cfg.LLM_BASELINE_START, cfg.LLM_BASELINE_END],
        "sources": SOURCE_LABELS,
        "colors": SOURCE_COLORS,
        "releases": cfg.LLM_MODEL_RELEASES,
        "marker_index": index.to_dict("records"),
        "word_rates": rates[["source", "year", "word", "per_million"]].to_dict("records"),
        "marker_excess": summary.to_dict("records"),
        "excess_words": {
            source: table.reset_index().head(50).to_dict("records") for source, table in discovered.items()
        },
        "open_data_overlap": [] if overlap is None else overlap.to_dict("records"),
    }
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="LLM vocabulary study on parliamentary speeches.")
    parser.add_argument("--rebuild", action="store_true", help="re-read the raw CSVs into the parquet corpus")
    args = parser.parse_args(argv)
    cfg = config
    baseline = (cfg.LLM_BASELINE_START, cfg.LLM_BASELINE_END)

    with RunLogger("llm-vocab") as run:
        run.config(cfg.llm_study_params())
        out = run.results_dir

        run.section("1. corpus")
        build_text_corpus(cfg, force=args.rebuild, log=run.log)
        build_italy_corpus(cfg, force=args.rebuild, log=run.log)
        corpus = load_text_corpus(cfg, sources=cfg.LLM_SOURCES, min_year=cfg.LLM_FIRST_YEAR)
        run.log(f"corpus   : {len(corpus):,} speeches since {cfg.LLM_FIRST_YEAR}")

        run.section("2. a priori marker words")
        by_year, by_year_unique, by_half = count_all_sources(corpus, cfg, run)
        index = marker_index(by_half, baseline, cfg.LLM_MIN_SPEECHES_PER_HALF)
        all_words = list({**EN_MARKERS, **EN_CONTROLS, **FR_MARKERS, **FR_CONTROLS, **IT_MARKERS, **IT_CONTROLS})
        rates = word_rates(by_year, all_words, cfg.LLM_MIN_SPEECHES_PER_YEAR)
        index.to_csv(out / "marker_index_by_half_year.csv", index=False)
        rates.to_csv(out / "word_rates_by_year.csv", index=False)

        run.section("3. marker set against the pre-ChatGPT trend (and placebo)")
        summary = test_marker_set(by_year, cfg, run)
        run.log("  robustness: every copy-paste template counted once")
        summary = pd.concat([summary, test_marker_set(by_year_unique, cfg, run, tag="_dedup")], ignore_index=True)
        summary.to_csv(out / "marker_excess.csv", index=False)
        run.log("  open data against the organizers' corpus, on common years")
        overlap = check_open_data(by_year, cfg, run)
        overlap.to_csv(out / "open_data_overlap.csv", index=False)

        run.section("4. data-driven discovery (train) and replication (test)")
        discovered = discover_all_sources(corpus, cfg, run)
        for source, table in discovered.items():
            table.to_csv(out / f"excess_words_{source}.csv")

        run.section("5. figures and web data")
        chatgpt = cfg.LLM_MODEL_RELEASES["ChatGPT"]
        k = cfg.LLM_WORDS_PER_FIGURE
        figures = plot_marker_index(index, cfg.LLM_MODEL_RELEASES, out / "fig1_marker_index")
        en_sources = ["us_congress", "uk_commons", "uk_open"]
        en_words = most_frequent_words(rates, en_sources, EN_MARKERS, EN_CONTROLS, k)
        figures += plot_word_rates(rates, en_words, en_sources, chatgpt, out / "fig2_words_en",
                                   "LLM marker words in English-speaking parliaments")
        fr_sources = ["assemblee", "senat"]
        fr_words = most_frequent_words(rates, fr_sources, FR_MARKERS, FR_CONTROLS, k)
        figures += plot_word_rates(rates, fr_words, fr_sources, chatgpt, out / "fig3_words_fr",
                                   "LLM marker words in the French Parliament")
        it_sources = ["italia", "italia_open"]
        it_words = most_frequent_words(rates, it_sources, IT_MARKERS, IT_CONTROLS, k)
        if it_words:
            figures += plot_word_rates(rates, it_words, it_sources, chatgpt, out / "fig5_words_it",
                                       "LLM marker words in the Italian Chamber (organizers' data, then open data)")
        if discovered:
            # Three panels at most: the UK and Italian open data words are shown on the website.
            shown = {s: discovered[s] for s in ("us_congress", "assemblee", "senat") if s in discovered}
            figures += plot_excess_words(shown, cfg.LLM_DISCOVERY_TOP_K, cfg.LLM_DISCOVERY_YEAR,
                                         out / "fig4_excess_words")
        write_web_data(out / "web_data.json", cfg, index, rates, summary, discovered, overlap)
        run.log(f"figures  : {len(figures)} files in {out}")

        if run.run_id:
            try:
                import mlflow

                mlflow.log_artifacts(str(out), artifact_path="results")
            except Exception as exc:  # noqa: BLE001
                run.log(f"mlflow   : results not attached ({exc.__class__.__name__})")
        run.done()


if __name__ == "__main__":
    main()
