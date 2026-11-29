# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Theme tags from the organizers' thematic dictionary (Info/dictionnaire_thematiques_parlement.xlsx).

The dictionary lists ~50 terms per theme (10 themes) in French, English and Italian, each
flagged "polysémique" or not. A speech is tagged with a theme when it contains at least
one NON-polysemous term of that theme, in its own language (French for the Assemblée and
the Sénat, English for the UK Commons and the US Congress). Polysemous terms ("emploi",
"budget", "guerre", ...) are counted apart and never tag a speech on their own: alone,
they would tag many speeches that are not about the theme.

Matching: whole words, case-insensitive, an optional plural "s"/"x" on single words;
acronyms (PIB, OTAN, GDP, ...) are matched case-sensitively so that "UN" never matches
"un". One regex per language, one pass per text, chunks of the CSV in parallel processes.

Output: data/2-processed/themes_{train,test}.parquet, one row per speech (same order as
the feature store): id, <theme>_hits (non-polysemous) and <theme>_poly (polysemous).

Usage:
    python -m src.data.themes
"""

from __future__ import annotations

import re
import time
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT

DICTIONARY = PROJECT_ROOT / "Info" / "dictionnaire_thematiques_parlement.xlsx"
OUT_DIR = PROJECT_ROOT / "data" / "2-processed"
CSV = {"train": PROJECT_ROOT / "Info" / "x_train_final.csv", "test": PROJECT_ROOT / "Info" / "x_test_final.csv"}
LANGUAGE = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en"}
TERM_COLUMN = {"fr": "Terme (FR)", "en": "English", "it": "Italiano"}
CHUNK = 50_000
WORKERS = 6


def slug(theme: str) -> str:
    """'03 Retraites & social' -> 'retraites_social' (ASCII column names)."""
    text = unicodedata.normalize("NFKD", theme).encode("ascii", "ignore").decode()
    text = re.sub(r"^\d+\s*", "", text.lower())
    return re.sub(r"[^a-z]+", "_", text).strip("_")


def load_dictionary(path: Path = DICTIONARY) -> pd.DataFrame:
    """Long table: theme, fr, en, it, kind (mot / expression), polysemous (bool).

    Cached as CSV next to the parquet files: the pinned environment has no Excel reader
    (openpyxl), so the cache is written once by any Python that has one.
    """
    cache = OUT_DIR / "theme_dictionary.csv"
    if cache.exists():
        return pd.read_csv(cache)
    frames = []
    for sheet in pd.ExcelFile(path).sheet_names:
        raw = pd.read_excel(path, sheet_name=sheet, header=None)
        header = raw.index[raw.iloc[:, 1].astype(str).str.strip() == "Terme (FR)"][0]
        table = raw.iloc[header + 1:].copy()
        table.columns = [str(c).strip() for c in raw.iloc[header]]
        table = table.dropna(subset=["Terme (FR)"])
        frames.append(pd.DataFrame({
            "theme": slug(sheet),
            "fr": table["Terme (FR)"].astype(str).str.strip(),
            "en": table["English"].astype(str).str.strip(),
            "it": table["Italiano"].astype(str).str.strip(),
            "kind": table["Type"].astype(str).str.strip(),
            "polysemous": table["Polysémique"].astype(str).str.strip().str.lower().eq("oui"),
        }))
    dictionary = pd.concat(frames, ignore_index=True)
    dictionary.to_csv(cache, index=False)
    return dictionary


def _is_acronym(term: str) -> bool:
    return term.isupper() and len(term) <= 6


def _term_regex(term: str) -> str:
    body = re.escape(term.replace("’", "'"))
    if _is_acronym(term):
        return body  # case-sensitive
    plural = "(?:s|x)?" if " " not in term and not term.endswith(("s", "x")) else ""
    return f"(?i:{body}{plural})"


class ThemeMatcher:
    """One regex per language; maps every match back to its (theme, polysemous) entries."""

    def __init__(self, dictionary: pd.DataFrame, language: str):
        col = language
        self.themes = sorted(dictionary["theme"].unique())
        self.lookup: dict[str, list[tuple[str, bool]]] = {}
        for term, theme, poly in dictionary[[col, "theme", "polysemous"]].itertuples(index=False):
            key = term.replace("’", "'") if _is_acronym(term) else term.replace("’", "'").lower()
            self.lookup.setdefault(key, []).append((theme, bool(poly)))
        terms = sorted(dictionary[col].unique(), key=len, reverse=True)  # longest first
        self.regex = re.compile(r"(?<!\w)(?:" + "|".join(_term_regex(t) for t in terms) + r")(?!\w)")

    def _key(self, match: str) -> str:
        if match in self.lookup:
            return match
        low = match.lower()
        if low in self.lookup:
            return low
        return re.sub(r"(s|x)$", "", low)  # optional plural added by the pattern

    def count(self, text: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for m in self.regex.finditer(text.replace("’", "'")):
            for theme, poly in self.lookup.get(self._key(m.group(0)), []):
                name = f"{theme}_{'poly' if poly else 'hits'}"
                counts[name] = counts.get(name, 0) + 1
        return counts


def _tag_chunk(args: tuple[pd.DataFrame, pd.DataFrame]) -> pd.DataFrame:
    """Worker: theme counts for one CSV chunk (each speech in its own language)."""
    chunk, dictionary = args
    matchers = {lang: ThemeMatcher(dictionary, lang) for lang in ("fr", "en")}
    themes = matchers["fr"].themes
    columns = [f"{t}_{k}" for t in themes for k in ("hits", "poly")]
    rows = []
    for source, text in zip(chunk["source"], chunk["clean_text"].fillna("").astype(str)):
        rows.append(matchers[LANGUAGE.get(source, "en")].count(text))
    out = pd.DataFrame(rows, columns=columns).fillna(0).clip(upper=255).astype("uint8")
    out.insert(0, "id", chunk["id"].astype(str).to_numpy())
    return out


def build_theme_store(split: str, force: bool = False) -> Path:
    """Tag one split and write data/2-processed/themes_<split>.parquet."""
    out = OUT_DIR / f"themes_{split}.parquet"
    if out.exists() and not force:
        print(f"{out.name}: already built")
        return out
    dictionary = load_dictionary()
    start = time.time()
    reader = pd.read_csv(CSV[split], usecols=["id", "source", "clean_text"], chunksize=CHUNK, dtype={"id": str})
    with ProcessPoolExecutor(WORKERS) as pool:
        parts = list(pool.map(_tag_chunk, ((chunk, dictionary) for chunk in reader)))
    table = pd.concat(parts, ignore_index=True)
    table.to_parquet(out, index=False)
    print(f"{out.name}: {len(table):,} speeches tagged in {time.time() - start:.0f} s")
    return out


def load_themes(split: str) -> pd.DataFrame:
    return pd.read_parquet(OUT_DIR / f"themes_{split}.parquet")


if __name__ == "__main__":
    for split in ("train", "test"):
        build_theme_store(split)
