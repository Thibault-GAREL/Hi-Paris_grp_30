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


def load_text_corpus(
    cfg: Config = default_config,
    sources: Iterable[str] | None = None,
    min_year: int | None = None,
) -> pd.DataFrame:
    """Load the parquet corpus and add the time columns used by the studies.

    Speeches without a valid date (3 in train, 3 in test) are dropped.

    Args:
        cfg: project configuration.
        sources: parliaments to keep, all of them when None.
        min_year: first year to keep, all years when None.

    Returns:
        One row per speech with `id, date, source, clean_text, split, year, half`,
        where `half` is 1 for January to June and 2 for July to December.
    """
    corpus = pd.read_parquet(cfg.PROCESSED_DIR / cfg.CORPUS_FILE)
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
