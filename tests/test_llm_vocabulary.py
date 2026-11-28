# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Unit tests of the LLM vocabulary study, on tiny hand-made data.

Run with `python -m tests.test_llm_vocabulary` (no pytest needed) or with pytest.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.analysis.llm_markers import (
    EN_CONFOUNDS,
    EN_CONTROLS,
    EN_MARKERS,
    FR_MARKERS,
    IT_MARKERS,
    is_literature_marker,
)
from src.analysis.llm_vocabulary import (
    LOWERCASE_WORD,
    count_markers,
    excess,
    first_of_template,
    kobak_counterfactual,
    linear_counterfactual,
    template_key,
)

YEARS = np.arange(2016, 2023)


def test_linear_counterfactual_extends_a_perfect_trend():
    values = 0.010 + 0.001 * (YEARS - 2016)
    expected, se = linear_counterfactual(YEARS, values, 2024)
    assert np.isclose(expected[0], 0.018)
    assert se[0] < 1e-9


def test_linear_counterfactual_never_goes_below_zero():
    values = 0.006 - 0.001 * (YEARS - 2016)
    expected, _ = linear_counterfactual(YEARS, values, 2024)
    assert expected[0] == 0.0


def test_kobak_counterfactual_ignores_a_falling_trend():
    values = np.array([0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.02])
    assert np.isclose(kobak_counterfactual(YEARS, values, 2024)[0], 0.02)


def test_excess_detects_a_jump_and_not_a_flat_series():
    years = list(range(2016, 2025))
    totals = pd.Series(100_000, index=years)
    flat = [100] * 9
    jump = [100] * 7 + [100, 300]
    counts = pd.DataFrame({"flat": flat, "jump": jump}, index=years)
    result = excess(counts, totals, (2016, 2022), 2024, kind="rate")
    assert np.isclose(result.loc["flat", "ratio"], 1.0)
    assert result.loc["jump", "ratio"] > 2.5
    assert result.loc["jump", "z"] > 10


def test_count_markers_handles_inflections_and_confounds():
    corpus = pd.DataFrame(
        {
            "clean_text": [
                "We must delve into this crucial bill. It is a testament to our work.",
                "Critical race theory and critical minerals are not style.",
                "This is critical for our nation.",
            ]
        }
    )
    patterns = {**EN_MARKERS, **EN_CONTROLS}
    counts = count_markers(corpus, patterns, list(EN_MARKERS), EN_CONFOUNDS)
    assert counts.loc[0, ["delve", "crucial", "testament"]].tolist() == [1, 1, 1]
    assert counts.loc[0, "n_markers"] == 3
    assert counts.loc[1, "critical"] == 0
    assert counts.loc[2, "critical"] == 1
    assert counts["any_marker"].tolist() == [1, 0, 0]


def test_french_markers_match_inflected_forms():
    text = "un enjeu crucial, des réformes cruciales, son soutien indéfectible qui témoigne de notre engagement"
    assert len(re.findall(FR_MARKERS["crucial"], text)) == 2
    assert re.search(FR_MARKERS["indéfectible"], text)
    assert re.search(FR_MARKERS["témoigne de"], text)
    assert is_literature_marker("cruciales", "assemblee")
    assert not is_literature_marker("retraites", "assemblee")


def test_templates_differing_only_by_names_are_counted_once():
    corpus = pd.DataFrame(
        {
            "source": ["us_congress"] * 3,
            "year": [2024] * 3,
            "clean_text": [
                "I rise to honor John Smith, an Eagle Scout since 2019.",
                "I rise to honor Émile Durand, an Eagle Scout since 2021.",
                "I rise to honor a remarkable teacher.",
            ],
        }
    )
    assert template_key(corpus["clean_text"]).iloc[0] == template_key(corpus["clean_text"]).iloc[1]
    assert first_of_template(corpus).tolist() == [True, False, True]


def test_discovery_vocabulary_skips_capitalised_names():
    tokens = re.findall(LOWERCASE_WORD, "Mr. DELAHUNT said Madam Speaker the bill is pivotal à l'Assemblée")
    assert "pivotal" in tokens and "said" in tokens
    assert not any(t in tokens for t in ("delahunt", "elahunt", "madam", "speaker", "assemblée", "ssemblée"))


def test_italian_markers_match_their_forms_and_nothing_close():
    text = (
        "una scelta cruciale e di primaria importanza, un pilastro imprescindibile, facendo leva "
        "sul panorama europeo, testimonia un impegno incrollabile: approfondire un mosaico robusto"
    )
    corpus = pd.DataFrame({"clean_text": [text, "un panoramico pilastrino, il testimone cruciverba"]})
    counts = count_markers(corpus, IT_MARKERS, list(IT_MARKERS), [])
    for word in ("cruciale", "di primaria importanza", "pilastro", "imprescindibile", "fare leva",
                 "panorama", "testimonia", "incrollabile", "approfondire", "mosaico", "robusto"):
        assert counts.loc[0, word] == 1, word
    assert counts.loc[1, "n_markers"] == 0


if __name__ == "__main__":
    tests = [obj for name, obj in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} tests passed")
