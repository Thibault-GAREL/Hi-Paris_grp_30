# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Convert the organizers' feature CSVs into columnar parquet files, once.

Why: `x_train_final.csv` weighs 2 GB and takes minutes to parse. Parquet stores each
column separately, so a study that needs 20 features reads 20 columns in seconds.
The text column is dropped (the text corpus already lives in `corpus_text.parquet`),
and floats are stored as float32 to halve memory.

The CSV is read chunk by chunk, so peak memory stays around one chunk (~200 MB),
whatever the file size.

Usage:
    python -m src.data.feature_store            # builds train and test parquet files
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import Config
from src.config import config as default_config

ID_COLUMNS = ["id", "date", "source"]
TEXT_COLUMN = "clean_text"


def _to_store_dtypes(chunk: pd.DataFrame) -> pd.DataFrame:
    """Drop the text and downcast numeric columns to float32 (ids stay int64)."""
    chunk = chunk.drop(columns=[TEXT_COLUMN], errors="ignore")
    numeric = [c for c in chunk.columns if c not in ID_COLUMNS]
    chunk[numeric] = chunk[numeric].astype("float32")
    chunk["id"] = chunk["id"].astype("int64")
    chunk["date"] = chunk["date"].astype(str)
    chunk["source"] = chunk["source"].astype(str)
    return chunk


def csv_to_parquet(
    csv_path: Path,
    out_path: Path,
    chunksize: int,
    log: Callable[[str], None] = print,
) -> Path:
    """Stream one CSV into one parquet file, chunk by chunk.

    Args:
        csv_path: organizers' CSV (features + text).
        out_path: parquet file to write.
        chunksize: rows read per chunk (memory bound).
        log: progress reporter.

    Returns:
        Path of the parquet file.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer: pq.ParquetWriter | None = None
    n_rows = 0
    try:
        for i, chunk in enumerate(pd.read_csv(csv_path, chunksize=chunksize), start=1):
            table = pa.Table.from_pandas(_to_store_dtypes(chunk), preserve_index=False)
            if writer is None:  # the schema of the first chunk fixes the file schema
                writer = pq.ParquetWriter(out_path, table.schema, compression="zstd")
            writer.write_table(table)
            n_rows += len(chunk)
            log(f"store    : {csv_path.name} chunk {i} written ({n_rows:,} rows)")
    finally:
        if writer is not None:
            writer.close()
    return out_path


def build_feature_store(
    cfg: Config = default_config,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Path]:
    """Build `features_train.parquet` and `features_test.parquet` in PROCESSED_DIR.

    Args:
        cfg: project configuration (paths and chunk size).
        force: rebuild even if the files exist.
        log: progress reporter.

    Returns:
        {"train": path, "test": path}
    """
    paths = {}
    for split, file_name in (("train", cfg.TRAIN_FILE), ("test", cfg.TEST_FILE)):
        out_path = cfg.PROCESSED_DIR / f"features_{split}.parquet"
        if out_path.exists() and not force:
            log(f"store    : {out_path.name} already built, reused")
        else:
            csv_to_parquet(cfg.RAW_DIR / file_name, out_path, cfg.CSV_CHUNKSIZE, log)
        paths[split] = out_path
    return paths


def load_features(
    split: str,
    columns: list[str] | None = None,
    cfg: Config = default_config,
) -> pd.DataFrame:
    """Load some columns of the train or test feature store (fast, columnar).

    Args:
        split: "train" or "test".
        columns: columns to read; all of them when None.
        cfg: project configuration.
    """
    path = cfg.PROCESSED_DIR / f"features_{split}.parquet"
    if not path.exists():  # first run on a fresh clone: build the store once (a few minutes)
        build_feature_store(cfg)
    return pd.read_parquet(path, columns=columns)


if __name__ == "__main__":
    build_feature_store()
