# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Excess vocabulary of LLMs in parliamentary speeches.

Method (after Kobak et al., 2025, "excess vocabulary"):
    1. Measure, per year, how often a word is used (rate per word, or share of
       speeches that contain it).
    2. Fit the trend of the years before ChatGPT and extend it: this is the
       counterfactual, what we would expect without LLMs.
    3. The excess is observed minus expected. Its z-score includes both the counting
       noise of the target year and the year to year noise of the baseline trend.

Two complementary views:
    - a priori markers (`llm_markers.py`), fixed from the literature, give the index
      curve and a lower bound on the share of speeches touched by LLM wording,
    - a data-driven discovery over the whole lower-case vocabulary, run on the train
      split and replicated on the test split, so that no word is cherry-picked.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from src.analysis.llm_markers import is_literature_marker

# Lower-case words of 3 letters or more. Capitalised tokens (names of members,
# places, sentence-initial words) never enter the vocabulary, so the discovery
# stays about style and never points at a person.
LOWERCASE_WORD = r"(?u)\b[a-zàâäéèêëïîôöùûüÿçœæ]{3,}\b"


# --- Counting -----------------------------------------------------------------


def count_markers(
    corpus: pd.DataFrame,
    patterns: dict[str, str],
    index_words: list[str],
    confounds: list[str],
) -> pd.DataFrame:
    """Count every pattern in every speech.

    Args:
        corpus: speeches with a `clean_text` column (any extra column is kept).
        patterns: name -> regular expression, applied to lower-cased text.
        index_words: names of the patterns that form the marker index (controls
            such as "critical" are counted but left out of it).
        confounds: topic phrases blanked out before counting.

    Returns:
        One row per speech: `n_words`, one count column per pattern, `n_markers`
        (sum over `index_words`) and `any_marker` (1 if the speech has one or more).
    """
    text = corpus["clean_text"].str.lower()
    if confounds:
        text = text.str.replace("|".join(confounds), " ", regex=True)

    counts = pd.DataFrame(index=corpus.index)
    counts["n_words"] = text.str.count(r"\S+").astype("int32")
    for name, pattern in patterns.items():
        counts[name] = text.str.count(pattern).astype("int32")
    counts["n_markers"] = counts[index_words].sum(axis=1).astype("int32")
    counts["any_marker"] = (counts["n_markers"] > 0).astype("int32")
    return counts


def template_key(texts: pd.Series) -> pd.Series:
    """Text with capitalised tokens and digits masked, to spot copy-paste templates.

    Two tributes that differ only by the name of the person honoured, or by a date,
    get the same key.
    """
    masked = texts.str.replace(r"\b[A-ZÀ-ÖØ-ÞŒ][\w'.-]*", "X", regex=True)
    masked = masked.str.replace(r"\d+", "0", regex=True)
    return masked.str.replace(r"\s+", " ", regex=True).str.strip()


def first_of_template(corpus: pd.DataFrame) -> pd.Series:
    """True for the first speech of each template, per parliament and year.

    Used as a robustness check: if the excess survives when every template counts
    once, it does not come from one office pasting the same text again and again.
    """
    keys = pd.DataFrame(
        {"source": corpus["source"], "year": corpus["year"], "key": template_key(corpus["clean_text"])}
    )
    return ~keys.duplicated()


def aggregate(counts: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    """Sum per-speech counts over groups (for example source and year).

    Adds `n_speeches`, the number of speeches of each group.
    """
    table = pd.concat([keys, counts.assign(n_speeches=1)], axis=1)
    return table.groupby(list(keys.columns)).sum()


# --- Counterfactual and excess ----------------------------------------------------


def linear_counterfactual(
    years: np.ndarray, values: np.ndarray, target_year: float
) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares trend over the baseline years, extended to `target_year`.

    Works on many series at once: `values` has one row per year and one column per
    series (a 1-D array is one series).

    Returns:
        (expected value, standard error of a new observation at `target_year`).
        The standard error is the classic prediction interval of a linear
        regression, so it grows with the noise of the baseline and with the
        distance to the last baseline year. The expected value is clipped at 0.
    """
    years = np.asarray(years, dtype=float)
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    n = len(years)
    if n < 3:
        raise ValueError(f"a trend needs at least 3 baseline years, got {n}")

    centered = years - years.mean()
    sxx = (centered**2).sum()
    slope = centered @ (values - values.mean(axis=0)) / sxx
    intercept = values.mean(axis=0) - slope * years.mean()
    residuals = values - (intercept + np.outer(years, slope))
    noise_var = (residuals**2).sum(axis=0) / (n - 2)

    expected = np.clip(intercept + slope * target_year, 0.0, None)
    se = np.sqrt(noise_var * (1 + 1 / n + (target_year - years.mean()) ** 2 / sxx))
    return expected, se


def kobak_counterfactual(years: np.ndarray, values: np.ndarray, target_year: float) -> np.ndarray:
    """Counterfactual of Kobak et al. (2025), used as a robustness check.

    Last baseline value plus the last yearly increase, never a decrease:
    q = p[-1] + max(p[-1] - p[-2], 0) * (target_year - last_year).
    """
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    slope = np.clip(values[-1] - values[-2], 0.0, None)
    return values[-1] + slope * (target_year - years[-1])


def excess(
    counts: pd.DataFrame,
    totals: pd.Series,
    baseline: tuple[int, int],
    target_year: int,
    kind: str,
) -> pd.DataFrame:
    """Observed against counterfactual usage of each column of `counts`.

    Args:
        counts: table indexed by year, one column per item (a word, or the whole
            marker set). Values are occurrences (kind "rate") or numbers of speeches
            containing the item (kind "share").
        totals: words (kind "rate") or speeches (kind "share") per year.
        baseline: first and last year of the trend, inclusive. Missing years are
            simply skipped (for example UK Commons after 2019).
        target_year: year to test.
        kind: "rate" for Poisson counting noise, "share" for binomial noise.

    Returns:
        One row per item with `count, observed, expected, expected_kobak, ratio,
        ratio_kobak, gap, z`.
    """
    rates = counts.div(totals, axis=0)
    base = rates[(rates.index >= baseline[0]) & (rates.index <= baseline[1])]
    expected, se_trend = linear_counterfactual(base.index.values, base.values, target_year)
    expected_kobak = kobak_counterfactual(base.index.values, base.values, target_year)

    n_target = float(totals.loc[target_year])
    observed = rates.loc[target_year].to_numpy(dtype=float)
    count = counts.loc[target_year].to_numpy(dtype=float)
    if kind == "rate":
        se_obs = np.sqrt(count) / n_target
    elif kind == "share":
        se_obs = np.sqrt(observed * (1 - observed) / n_target)
    else:
        raise ValueError(f"unknown kind {kind!r}, expected 'rate' or 'share'")

    # Half an occurrence as the smallest expectation, so a word absent before
    # 2022 gets a large but finite ratio.
    floor = 0.5 / n_target
    se = np.sqrt(se_obs**2 + se_trend**2 + floor**2)
    return pd.DataFrame(
        {
            "count": count,
            "observed": observed,
            "expected": expected,
            "expected_kobak": expected_kobak,
            "ratio": observed / np.maximum(expected, floor),
            "ratio_kobak": observed / np.maximum(expected_kobak, floor),
            "gap": observed - expected,
            "z": (observed - expected) / se,
        },
        index=counts.columns,
    )


def valid_years(totals: pd.Series, minimum: int) -> list[int]:
    """Years whose total (speeches) reaches `minimum`."""
    return [int(year) for year, total in totals.items() if total >= minimum]


# --- Marker index -------------------------------------------------------------------


def marker_index(
    by_half: pd.DataFrame,
    baseline: tuple[int, int],
    min_speeches: int,
) -> pd.DataFrame:
    """Marker rate per half-year, indexed to its baseline average (= 100).

    Args:
        by_half: output of `aggregate` grouped by source, year and half.
        baseline: years whose half-years define the 100 level of each parliament.
        min_speeches: half-years with fewer speeches are dropped.

    Returns:
        One row per source and half-year: `period` (e.g. "2024-H1"), `x` (decimal
        year of the middle of the half), `per_million` and `index`.
    """
    table = by_half[by_half["n_speeches"] >= min_speeches].reset_index()
    table["per_million"] = table["n_markers"] / table["n_words"] * 1e6
    table["period"] = table["year"].astype(str) + "-H" + table["half"].astype(str)
    table["x"] = table["year"] + 0.25 + 0.5 * (table["half"] - 1)

    in_base = table["year"].between(*baseline)
    reference = table[in_base].groupby("source")["per_million"].mean()
    table["index"] = table["per_million"] / table["source"].map(reference) * 100
    return table[["source", "period", "x", "year", "n_speeches", "per_million", "index"]]


def word_rates(by_year: pd.DataFrame, words: list[str], min_speeches: int) -> pd.DataFrame:
    """Long table of occurrences per million words, per source, year and word."""
    table = by_year[by_year["n_speeches"] >= min_speeches].reset_index()
    present = [w for w in words if w in table.columns]
    long = table.melt(
        id_vars=["source", "year", "n_words"], value_vars=present, var_name="word", value_name="count"
    )
    # English words are not counted in French speeches and the other way round.
    long = long.dropna(subset=["count"])
    long["count"] = long["count"].astype(int)
    long["per_million"] = long["count"] / long["n_words"] * 1e6
    return long.reset_index(drop=True)


# --- Data-driven discovery --------------------------------------------------------


def yearly_document_counts(
    corpus: pd.DataFrame, min_df: int
) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Number of speeches containing each lower-case word, per split and year.

    Args:
        corpus: speeches of ONE parliament, with `clean_text`, `year` and `split`.
        min_df: words found in fewer speeches overall are dropped.

    Returns:
        split -> (year x word table of speech counts, speeches per year).
    """
    vectorizer = CountVectorizer(
        token_pattern=LOWERCASE_WORD, lowercase=False, binary=True, min_df=min_df, dtype=np.int32
    )
    matrix = vectorizer.fit_transform(corpus["clean_text"])
    vocabulary = vectorizer.get_feature_names_out()

    result = {}
    for split in ("train", "test"):
        mask = (corpus["split"] == split).to_numpy()
        years = corpus.loc[mask, "year"].to_numpy()
        unique_years, year_pos = np.unique(years, return_inverse=True)
        one_hot = sparse.csr_matrix(
            (np.ones(len(years), dtype=np.int32), (np.arange(len(years)), year_pos)),
            shape=(len(years), len(unique_years)),
        )
        per_year = (one_hot.T @ matrix[mask]).toarray()
        counts = pd.DataFrame(per_year, index=unique_years, columns=vocabulary)
        speeches = pd.Series(np.bincount(year_pos), index=unique_years)
        result[split] = (counts, speeches)
    return result


def discover_excess_words(
    doc_counts: dict[str, tuple[pd.DataFrame, pd.Series]],
    source: str,
    baseline: tuple[int, int],
    target_year: int,
    min_docs: int,
    min_ratio: float,
    min_z: float,
) -> pd.DataFrame:
    """Words whose share of speeches jumps in `target_year`, found on the train split.

    Every discovered word is then measured again on the test split, which the
    discovery never saw. A word is `replicated` when it is still above its trend
    there (ratio > 1 and z > 2).

    Returns:
        One row per discovered word, sorted by excess share (`gap`), with the train
        statistics, `ratio_test`, `z_test`, `replicated` and `literature` (True when
        the word belongs to the a priori marker list).
    """
    train_counts, train_speeches = doc_counts["train"]
    found = excess(train_counts, train_speeches, baseline, target_year, kind="share")
    keep = (found["count"] >= min_docs) & (found["ratio"] >= min_ratio) & (found["z"] >= min_z)
    found = found[keep]

    test_counts, test_speeches = doc_counts["test"]
    check = excess(test_counts[found.index], test_speeches, baseline, target_year, kind="share")
    found = found.join(check[["ratio", "z"]].add_suffix("_test"))
    found["replicated"] = (found["ratio_test"] > 1) & (found["z_test"] > 2)
    found["literature"] = [is_literature_marker(word, source) for word in found.index]
    found.index.name = "word"
    return found.sort_values("gap", ascending=False)
