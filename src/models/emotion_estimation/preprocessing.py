"""Read authorized features, split DEBUG by text, and standardize on development."""

from __future__ import annotations

from collections.abc import Iterator
from hashlib import blake2b

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from .config import DEBUG_SEED, DEBUG_SIZE, NEUTRAL_CONTEXT_DEFAULTS, PRIOR_DEBUG_SEED, EmotionEstimationConfig


def read_train_chunks(
    config: EmotionEstimationConfig, features: list[str], *,
    include_source: bool = False, include_text: bool = False,
    include_prior_debug: bool = False,
) -> Iterator[pd.DataFrame]:
    """Read train features in CSV order, with the original uniform DEBUG draw."""
    columns = ["id", *(["source"] if include_source else []), *(["clean_text"] if include_text else []), *features]
    header = pd.read_csv(config.train_path, nrows=0).columns
    missing = sorted(set(columns) - set(header))
    if missing:
        raise ValueError(f"Missing authorized train columns: {missing}")
    skiprows = None
    if config.mode == "DEBUG":
        with pd.read_csv(
            config.train_path, usecols=["id"], dtype={"id": "string"},
            chunksize=config.csv_chunksize, skip_blank_lines=False,
        ) as reader:
            row_count = sum(len(chunk) for chunk in reader)
        if not row_count:
            raise ValueError("The train CSV contains no speeches.")
        prior = np.random.default_rng(PRIOR_DEBUG_SEED).choice(row_count, DEBUG_SIZE, replace=False)
        available = np.ones(row_count, dtype=bool)
        available[prior] = False
        sample = np.random.default_rng(DEBUG_SEED).choice(
            np.flatnonzero(available), DEBUG_SIZE, replace=False,
        )
        chosen = np.sort(np.r_[sample, prior] if include_prior_debug else sample)
        prior_mask = ~available[chosen]
        selected_records = set((chosen + 1).tolist())

        def skiprows(record: int) -> bool:
            return record != 0 and record not in selected_records

    metadata = ["id", "source"] if include_source else ["id"]
    if include_text:
        metadata.append("clean_text")
    with pd.read_csv(
        config.train_path,
        usecols=columns,
        dtype={**dict.fromkeys(metadata, "string"), **dict.fromkeys(features, np.float64)},
        float_precision="round_trip",
        chunksize=config.csv_chunksize,
        skiprows=skiprows,
        skip_blank_lines=False,
    ) as reader:
        offset = 0
        for chunk in reader:
            if config.mode == "DEBUG" and include_prior_debug:
                chunk = chunk.assign(_prior_debug=prior_mask[offset:offset + len(chunk)])
                offset += len(chunk)
            yield chunk


def speech_groups(ids: pd.Series, texts: pd.Series) -> np.ndarray:
    """Group identical nonempty texts when no original speech key is available."""
    groups = []
    for speech_id, text in zip(ids, texts):
        normalized = " ".join(text.casefold().split()) if isinstance(text, str) else ""
        groups.append(
            blake2b(normalized.encode("utf-8"), digest_size=16).hexdigest()
            if normalized else f"id:{speech_id}"
        )
    return np.asarray(groups)


def split_development(
    groups: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Split the sampled train by normalized text group, with no group overlap."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=.20,
                                 random_state=DEBUG_SEED)
    return next(splitter.split(groups, groups=groups))


def fit_space(frame: pd.DataFrame, columns: list[str]) -> tuple[dict, np.ndarray, list[dict]]:
    """Refit DEBUG's constant filter, median imputation and scaler on the whole train."""
    values = frame[columns].replace([np.inf, -np.inf], np.nan)
    unique = values.nunique(dropna=True)
    keep = [name for name in columns if unique[name] > 1]
    if not keep:
        raise ValueError("The entire contextual space is constant or missing.")
    medians = values[keep].median()
    x = values[keep].fillna(medians).to_numpy(dtype=float)
    scaler = StandardScaler(copy=False)
    scaled = scaler.fit_transform(x)
    profile = [{"feature": name, "retained": name in keep, "distinct": int(unique[name]),
                "zero_fraction": values[name].eq(0).mean(), "missing_fraction": values[name].isna().mean()}
               for name in columns]
    return {"features": keep, "medians": medians, "scaler": scaler}, scaled, profile


def project(weighted: np.ndarray, model: dict) -> np.ndarray:
    """Apply only the retained orthogonal PCA directions in their fitted order."""
    pca = model["pca"]
    components = pca.components_[:model["n_components"]]
    return weighted @ components.T - pca.mean_ @ components.T


def contextual_evidence(frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Require at least one finite input different from its documented fallback."""
    values = frame[features].to_numpy(dtype=float)
    defaults = np.asarray([.5 if name in NEUTRAL_CONTEXT_DEFAULTS else 0. for name in features])
    return (np.isfinite(values) & (values != defaults)).any(axis=1)


def transform(frame: pd.DataFrame, model: dict) -> np.ndarray:
    """Apply the persisted train-only transformation in its original operation order."""
    features = model["scaler_features"]
    clean = frame[features].replace([np.inf, -np.inf], np.nan).fillna(model["medians"])
    x = model["scaler"].transform(clean.to_numpy(dtype=float))
    x = x[:, model["representative_indices"]]
    if clip := model["recipe"]["clip"]:
        np.clip(x, -clip, clip, out=x)
    return project(x * np.sqrt(model["weights"]), model)
