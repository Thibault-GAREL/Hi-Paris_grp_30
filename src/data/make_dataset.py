# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Turn the organizers' CSV files into a light parquet corpus of speeches.

The raw CSVs weigh 2.8 GB because they carry 214 numeric features. The text studies
only need four columns, so we read them once and keep a parquet copy that loads in a
few seconds instead of about three minutes.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd

from src.config import Config
from src.config import config as default_config

TEXT_COLUMNS = ["id", "date", "source", "clean_text"]


def build_text_corpus(
    cfg: Config = default_config,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> Path:
    """Read the train and test CSVs (text columns only) and save them as one parquet.

    Args:
        cfg: project configuration (paths and chunk size).
        force: rebuild the parquet even if it already exists.
        log: function used to report progress (`RunLogger.log` or `print`).

    Returns:
        Path of the parquet corpus.
    """
    out_path = cfg.PROCESSED_DIR / cfg.CORPUS_FILE
    if out_path.exists() and not force:
        log(f"corpus   : {out_path.name} already built, reused")
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for split, file_name in (("train", cfg.TRAIN_FILE), ("test", cfg.TEST_FILE)):
        reader = pd.read_csv(
            cfg.RAW_DIR / file_name,
            usecols=TEXT_COLUMNS,
            dtype={"date": str, "source": str, "clean_text": str},
            chunksize=cfg.CSV_CHUNKSIZE,
        )
        for i, chunk in enumerate(reader, start=1):
            chunk["split"] = split
            frames.append(chunk)
            log(f"corpus   : {file_name} chunk {i} read ({len(chunk):,} speeches)")

    corpus = pd.concat(frames, ignore_index=True)
    corpus["date"] = pd.to_datetime(corpus["date"], errors="coerce")
    corpus["clean_text"] = corpus["clean_text"].fillna("")
    corpus["source"] = corpus["source"].astype("category")
    corpus["split"] = corpus["split"].astype("category")
    corpus.to_parquet(out_path, index=False)
    log(f"corpus   : {len(corpus):,} speeches saved to {out_path}")
    return out_path


ITALY_SOURCE = "italia"
OPEN_SOURCES = ["uk_open", "italia_open"]


def build_italy_corpus(
    cfg: Config = default_config,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> Path | None:
    """Read the Italian Parliament CSV (date and text only) into its own parquet.

    The file was delivered apart from train and test: it has no id, no source and no
    target. It gets the source "italia", an id "it_<row>" and the split "italia", so
    it never mixes with the train/test split used by the discovery. Kept in a
    separate parquet, so the corpus of the other studies is left unchanged.

    Returns:
        Path of the parquet, or None when the raw file is missing.
    """
    out_path = cfg.PROCESSED_DIR / cfg.ITALY_CORPUS_FILE
    if out_path.exists() and not force:
        log(f"italy    : {out_path.name} already built, reused")
        return out_path
    raw = cfg.RAW_DIR / cfg.ITALY_FILE
    if not raw.is_file():
        log(f"italy    : {raw.name} not found, Italian Parliament skipped")
        return None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    reader = pd.read_csv(raw, usecols=["date", "clean_text"], dtype=str, chunksize=cfg.CSV_CHUNKSIZE)
    for i, chunk in enumerate(reader, start=1):
        frames.append(chunk)
        log(f"italy    : {raw.name} chunk {i} read ({len(chunk):,} speeches)")
    corpus = pd.concat(frames, ignore_index=True)
    corpus.insert(0, "id", "it_" + corpus.index.astype(str))
    corpus["source"] = ITALY_SOURCE
    corpus["date"] = pd.to_datetime(corpus["date"], errors="coerce")
    corpus["clean_text"] = corpus["clean_text"].fillna("")
    corpus["split"] = ITALY_SOURCE
    corpus = corpus[TEXT_COLUMNS + ["split"]]
    corpus.to_parquet(out_path, index=False)
    log(f"italy    : {len(corpus):,} speeches saved to {out_path}")
    return out_path


def read_feature_csv(path: Path, chunksize: int | None = None, log: Callable[[str], None] = print) -> pd.DataFrame:
    """Read one organizers' CSV without the speech text, numbers as float32.

    Used for the full train and test files and for the 10,000-row sample of the
    live code assessment, so the three go through exactly the same reading.
    """
    header = pd.read_csv(path, nrows=0).columns
    keep = [c for c in header if c != "clean_text"]
    numeric = {c: "float32" for c in keep if c not in ("id", "date", "source")}
    reader = pd.read_csv(path, usecols=keep, dtype={"date": str, "source": str, **numeric},
                         chunksize=chunksize or 10**9)
    frames = []
    for i, chunk in enumerate(reader, start=1):
        frames.append(chunk)
        if chunksize:
            log(f"features : {path.name} chunk {i} read ({len(chunk):,} rows)")
    return pd.concat(frames, ignore_index=True)


def build_feature_table(
    cfg: Config = default_config,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> Path:
    """Save the 214 numeric features of train and test as one parquet (no text).

    Returns:
        Path of the parquet table, with `id, date, source, split` and every feature.
    """
    out_path = cfg.PROCESSED_DIR / cfg.FEATURES_FILE
    if out_path.exists() and not force:
        log(f"features : {out_path.name} already built, reused")
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    parts = []
    for split, file_name in (("train", cfg.TRAIN_FILE), ("test", cfg.TEST_FILE)):
        part = read_feature_csv(cfg.RAW_DIR / file_name, cfg.CSV_CHUNKSIZE, log)
        part["split"] = split
        parts.append(part)
    table = pd.concat(parts, ignore_index=True)
    table["source"] = table["source"].astype("category")
    table["split"] = table["split"].astype("category")
    table.to_parquet(out_path, index=False)
    log(f"features : {len(table):,} rows x {table.shape[1]} columns saved to {out_path}")
    return out_path


def load_feature_table(cfg: Config = default_config, split: str | None = None) -> pd.DataFrame:
    """Load the feature parquet, optionally one split ("train" or "test")."""
    table = pd.read_parquet(cfg.PROCESSED_DIR / cfg.FEATURES_FILE)
    if split is not None:
        table = table[table["split"] == split].reset_index(drop=True)
    table["source"] = table["source"].astype(str)
    return table


def load_text_corpus(
    cfg: Config = default_config,
    sources: Iterable[str] | None = None,
    min_year: int | None = None,
) -> pd.DataFrame:
    """Load the parquet corpus and add the time columns used by the studies.

    Speeches without a valid date (3 in train, 3 in test) are dropped.

    Args:
        cfg: project configuration.
        sources: parliaments to keep, all of them when None. The Italian
            Parliament ("italia") is only loaded when it is named here.
        min_year: first year to keep, all years when None.

    Returns:
        One row per speech with `id, date, source, clean_text, split, year, half`,
        where `half` is 1 for January to June and 2 for July to December.
    """
    corpus = pd.read_parquet(cfg.PROCESSED_DIR / cfg.CORPUS_FILE)
    extra = []
    italy_path = cfg.PROCESSED_DIR / cfg.ITALY_CORPUS_FILE
    if sources is not None and ITALY_SOURCE in list(sources) and italy_path.is_file():
        extra.append(pd.read_parquet(italy_path))
    # Open data extension (src/data/open_data.py), only when one of its sources is named.
    open_path = cfg.PROCESSED_DIR / cfg.OPEN_CORPUS_FILE
    if sources is not None and set(OPEN_SOURCES) & set(sources) and open_path.is_file():
        extra.append(pd.read_parquet(open_path))
    if extra:
        corpus = pd.concat(
            [part.astype({"source": str, "split": str}) for part in [corpus, *extra]],
            ignore_index=True,
        )
    corpus = corpus.dropna(subset=["date"])
    if sources is not None:
        corpus = corpus[corpus["source"].isin(list(sources))]
    corpus = corpus.assign(
        year=corpus["date"].dt.year.astype(int),
        half=(corpus["date"].dt.month > 6).astype(int) + 1,
    )
    if min_year is not None:
        corpus = corpus[corpus["year"] >= min_year]
    corpus["source"] = corpus["source"].astype(str)
    corpus["split"] = corpus["split"].astype(str)
    return corpus.reset_index(drop=True)
