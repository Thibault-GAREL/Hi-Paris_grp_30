# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Marker words of LLM-written text, fixed BEFORE looking at our data.

English list: style words with a documented excess since ChatGPT in
    - Kobak et al. (2025), Science Advances: excess vocabulary in PubMed abstracts,
    - Liang et al. (2024), ICML: adjectives over-used in AI-modified peer reviews,
    - Yakura et al. (2024), arXiv 2409.01754: ChatGPT words adopted in spoken language,
    - Juzek and Ward (2025), COLING: why ChatGPT says "delve" so much.

French list: our own translation of the same style words. No published French list
exists, so it is a hypothesis. The data-driven discovery in `llm_vocabulary.py`
checks which of these words really rise, and which other words do.

Italian list: the French list translated word for word, used only as a
pre-ChatGPT control (the Italian data stop in September 2022).

Each marker is a regular expression applied to lower-cased text, so one entry covers
the inflected forms of a word.
"""

from __future__ import annotations

import re

EN_MARKERS: dict[str, str] = {
    "delve": r"\bdelv(?:e|es|ed|ing)\b",
    "showcase": r"\bshowcas(?:e|es|ed|ing)\b",
    "underscore": r"\bunderscor(?:e|es|ed|ing)\b",
    "intricate": r"\bintricate(?:ly)?\b",
    "meticulous": r"\bmeticulous(?:ly)?\b",
    "commendable": r"\bcommendabl[ey]\b",
    "pivotal": r"\bpivotal\b",
    "crucial": r"\bcrucial(?:ly)?\b",
    "notably": r"\bnotably\b",
    "comprehensive": r"\bcomprehensive(?:ly)?\b",
    "realm": r"\brealms?\b",
    "tapestry": r"\btapestr(?:y|ies)\b",
    "testament": r"\btestaments?\b",
    "navigate": r"\bnavigat(?:e|es|ed|ing)\b",
    "landscape": r"\blandscapes?\b",
    "seamless": r"\bseamless(?:ly)?\b",
    "multifaceted": r"\bmulti-?faceted\b",
    "nuanced": r"\bnuanced\b",
    "unwavering": r"\bunwavering(?:ly)?\b",
    "vibrant": r"\bvibrant\b",
    "paramount": r"\bparamount\b",
    "bolster": r"\bbolster(?:s|ed|ing)?\b",
    "embark": r"\bembark(?:s|ed|ing)?\b",
    "resonate": r"\bresonat(?:e|es|ed|ing)\b",
    "transformative": r"\btransformative\b",
    "holistic": r"\bholistic(?:ally)?\b",
    "adept": r"\badept\b",
    "robust": r"\brobust(?:ly)?\b",
}

FR_MARKERS: dict[str, str] = {
    "crucial": r"\bcruci(?:al|ale|aux|ales)\b",
    "primordial": r"\bprimordi(?:al|ale|aux|ales)\b",
    "incontournable": r"\bincontournables?\b",
    "indéfectible": r"\bindéfectible(?:s|ment)?\b",
    "indéniable": r"\bindéniable(?:s|ment)?\b",
    "minutieux": r"\bminutieu(?:x|se|ses|sement)\b",
    "méticuleux": r"\bméticuleu(?:x|se|ses|sement)\b",
    "témoigne de": r"\btémoign(?:e|ent) d(?:e\b|u\b|es\b|')",
    "naviguer": r"\bnavigu(?:er|e|ent|ons|ez)\b",
    "paysage": r"\bpaysages?\b",
    "robuste": r"\brobustes?\b",
    "holistique": r"\bholistiques?\b",
    "transformateur": r"\btransformat(?:eur|eurs|rice|rices)\b",
    "nuancé": r"\bnuancé(?:e|s|es)?\b",
    "pilier": r"\bpiliers?\b",
    "levier": r"\bleviers?\b",
    "mosaïque": r"\bmosaïques?\b",
    "approfondi": r"\bapprofondi(?:r|e|es|s)?\b",
}

# Italian list: our translation of the French list, word for word, so the two
# hypotheses stay parallel. The Italian Parliament data stop in September 2022,
# before ChatGPT, so this list only serves the pre-ChatGPT control: its index must
# stay flat. Very common words ("fondamentale", "sottolineare", "rafforzare") are
# left out, as in French, because they would drown the style signal.
IT_MARKERS: dict[str, str] = {
    "cruciale": r"\bcrucial[ei]\b",
    "di primaria importanza": r"\bdi primaria importanza\b",
    "imprescindibile": r"\bimprescindibil[ei]\b",
    "incrollabile": r"\b(?:incrollabil[ei]|indefettibil[ei])\b",
    "innegabile": r"\binnegabil(?:e|i|mente)\b",
    "minuzioso": r"\bminuzios(?:o|a|i|e|amente)\b",
    "meticoloso": r"\bmeticolos(?:o|a|i|e|amente)\b",
    "testimonia": r"\btestimonia(?:no)?\b",
    "navigare": r"\bnavig(?:are|a|ano|hiamo)\b",
    "panorama": r"\bpanoram[ai]\b",
    "robusto": r"\brobust[oaie]\b",
    "olistico": r"\bolistic(?:o|a|i|he)\b",
    "trasformativo": r"\btrasformativ[oaie]\b",
    "sfumato": r"\bsfumat[oaie]\b",
    "pilastro": r"\bpilastr[oi]\b",
    "fare leva": r"\b(?:fare|far|fa|fanno|faccia|facciamo|facendo) leva\b",
    "mosaico": r"\bmosaic(?:o|i)\b",
    "approfondire": r"\bapprofondi(?:re|to|ta|ti|te)\b",
}

# Shown on the figures for comparison, never counted in the marker index.
# "critical" was our first intuition, but it rises steadily since 2012 and is
# driven by policy topics (see EN_CONFOUNDS).
EN_CONTROLS: dict[str, str] = {"critical": r"\bcritical(?:ly)?\b"}
FR_CONTROLS: dict[str, str] = {}
IT_CONTROLS: dict[str, str] = {}

# Topic phrases removed from the text before counting, so that a policy debate
# ("critical race theory", "critical minerals") is not mistaken for a style change.
EN_CONFOUNDS: list[str] = [
    r"\bcritical (?:race|minerals?|infrastructure|care|access)\b",
]
FR_CONFOUNDS: list[str] = []
IT_CONFOUNDS: list[str] = []

LANGUAGE_OF_SOURCE: dict[str, str] = {
    "us_congress": "en",
    "uk_commons": "en",
    "assemblee": "fr",
    "senat": "fr",
    "italia": "it",
    # Same chambers rebuilt from open data, 2016 to today (src/data/open_data.py).
    "uk_open": "en",
    "italia_open": "it",
}

_LISTS = {
    "en": (EN_MARKERS, EN_CONTROLS, EN_CONFOUNDS),
    "fr": (FR_MARKERS, FR_CONTROLS, FR_CONFOUNDS),
    "it": (IT_MARKERS, IT_CONTROLS, IT_CONFOUNDS),
}


def markers_for(source: str) -> tuple[dict[str, str], dict[str, str], list[str]]:
    """Return (markers, controls, confounds) in the language of a parliament."""
    return _LISTS[LANGUAGE_OF_SOURCE[source]]


def is_literature_marker(word: str, source: str) -> bool:
    """True when a single discovered word matches one of the a priori markers."""
    markers, _, _ = markers_for(source)
    return any(re.search(pattern, word) for pattern in markers.values())
