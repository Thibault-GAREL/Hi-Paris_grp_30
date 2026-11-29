"""Predict from the restored model with ordered, resumable FULL batches."""

from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import DIAGNOSTICS_NAME, ESTIMATORS, EXPORT_NAME, FULL_TEST_ROWS, LENGTH_FEATURE, TARGET_COLUMNS, EmotionEstimationConfig
from .model import debug_data, load_model, model_path
from .neighbors import neighborhood_quality, unique_query_neighbors
from .prediction import fuse
from .preprocessing import contextual_evidence, transform
from .statistical import NRC_COLUMNS, lexical_signals
from .storage import path_hash, resources, write_json


def predict_batch(frame: pd.DataFrame, models: dict, config: EmotionEstimationConfig) -> pd.DataFrame:
    """Apply every frozen transformation, then the validated adaptive fusion."""
    lexical = lexical_signals(frame)
    lengths = np.rint(np.expm1(frame[LENGTH_FEATURE]))
    metadata = lexical[["id", "source", "nrc_matched_tokens", "nrc_word_coverage",
                        "V_original_mean", "A_original_mean"]].assign(
                            length_words=lengths.where(np.isfinite(lengths)).astype("Int64"))
    blocks = [metadata.join(lexical.drop(columns=metadata.columns.intersection(lexical.columns)))]
    for name in ESTIMATORS:
        model = models[name]
        axis = model["recipe"]["axis"]
        usable_features = contextual_evidence(frame, model["features"])
        observed = np.flatnonzero(usable_features)
        neighbor_fields = ["context", "neighbor_count", "nearest_distance", "mean_distance",
                           "weighted_confidence", "weighted_dispersion"]
        if len(observed):
            queries = frame.iloc[observed]
            profile = unique_query_neighbors(model, transform(queries, model), queries["id"].to_numpy(), config)
            profile.index = frame.index[observed]
            scores = profile.reindex(frame.index)
        else:
            scores = pd.DataFrame(np.nan, index=frame.index, columns=neighbor_fields)
        scores["neighbor_count"] = scores["neighbor_count"].fillna(0).astype(int)
        scores = scores.assign(
            stat=lexical[name], confidence=lexical[f"C_{axis}"],
            nearest_distance_scale=model["nearest_distance_scale"],
            mean_distance_scale=model["mean_distance_scale"],
            nrc_matched_tokens=lexical["nrc_matched_tokens"], nrc_word_coverage=lexical["nrc_word_coverage"],
        )
        scores["quality"] = neighborhood_quality(scores, model["nearest_distance_scale"],
                                                 model["mean_distance_scale"])
        fused = fuse(scores, scores["confidence"], scores["quality"])
        block = scores[["stat", "context", "confidence", "quality", "neighbor_count",
                        "nearest_distance", "mean_distance", "weighted_confidence",
                        "weighted_dispersion"]].join(fused)
        block["distance_ratio"] = scores["nearest_distance"] / scores["nearest_distance_scale"]
        block["contextual_default"] = ~usable_features
        block["route"] = np.select(
            [block["neutral_fallback"], block["context_weight"].eq(1), block["context_weight"].eq(0)],
            ["neutral_fallback", "context_only", "stat_only"], default="mixed",
        )
        blocks.append(block.add_prefix(f"{name}_"))
    return pd.concat(blocks, axis=1)


def check_checkpoint_ids(ids: pd.Series, previous: pd.DataFrame) -> None:
    """Reject a previously written checkpoint with inconsistent IDs or order."""
    if previous["id"].tolist() != ids.tolist():
        raise ValueError("Checkpoint IDs differ from the source batch.")


def verify_prediction_columns(records: pd.DataFrame) -> None:
    """Require all final scores to be finite and bounded by the NRC scale."""
    values = records[[f"{name}_prediction" for name in ESTIMATORS]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("A prediction is missing, infinite or outside [0, 1].")


def temporary_file(stack: ExitStack, directory: Path, suffix: str) -> Path:
    """Register an unpublished output for cleanup if assembly fails."""
    with NamedTemporaryFile(dir=directory, suffix=suffix, delete=False) as handle:
        path = Path(handle.name)
    stack.callback(path.unlink, missing_ok=True)
    return path


def scores_only(records: pd.DataFrame) -> pd.DataFrame:
    """Export the two estimator scores on the provisional NRC scale."""
    return records[["id", *(f"{name}_prediction" for name in ESTIMATORS)]].set_axis(
        ["id", *TARGET_COLUMNS.values()], axis=1,
    )


def verify_export(path: Path, expected_ids: pd.Index) -> pd.DataFrame:
    """Check the exact schema and ID order, uniqueness and numeric validity."""
    data = pd.read_csv(path, dtype={"id": "string"}, float_precision="round_trip")
    if data.columns.tolist() != ["id", *TARGET_COLUMNS.values()]:
        raise ValueError("The prediction export schema differs from the final schema.")
    if not pd.Index(data["id"]).equals(expected_ids) or not data["id"].is_unique or data["id"].isna().any():
        raise ValueError("Unexpected or duplicate identifiers in the prediction export.")
    scores = data[list(TARGET_COLUMNS.values())].to_numpy(dtype=float)
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Export scores must be finite and in [0, 1].")
    return data


def assemble(parts: list[Path], directory: Path, expected_ids: pd.Index) -> dict:
    """Publish fresh results or verify and preserve an existing FULL CSV byte for byte."""
    target = directory / EXPORT_NAME
    with ExitStack() as cleanup:
        candidate = temporary_file(cleanup, directory, ".csv")
        diagnostics = temporary_file(cleanup, directory, ".parquet")
        rows = 0
        with pq.ParquetWriter(diagnostics, pq.read_schema(parts[0]), compression="snappy") as writer:
            for path in parts:
                table = pq.read_table(path)
                records = table.to_pandas()
                verify_prediction_columns(records)
                scores_only(records).to_csv(candidate, mode="a", header=rows == 0, index=False)
                writer.write_table(table)
                rows += len(records)
        regenerated = verify_export(candidate, expected_ids)
        preserved = target.exists()
        delta = 0.
        if preserved:
            original = verify_export(target, expected_ids)
            delta = float(np.abs(regenerated.iloc[:, 1:].to_numpy() - original.iloc[:, 1:].to_numpy()).max())
            if delta > 1e-12:
                raise ValueError(f"Existing FULL predictions differ by {delta:.3g}; they were preserved.")
        else:
            candidate.replace(target)
        diagnostics.replace(directory / DIAGNOSTICS_NAME)
    return {"rows": rows, "unique_ids": True, "original_order": True, "finite_in_unit_interval": True,
            "preserved_existing_csv": preserved, "max_absolute_delta_to_existing": delta,
            "csv_sha256": path_hash(target)}


def predict(config: EmotionEstimationConfig) -> dict:
    """Predict only from the saved model, using held-out train in DEBUG and test in FULL."""
    start = perf_counter()
    out = config.directory
    before = resources(out)
    bundle = load_model(config)
    models = bundle["models"]
    train_ids = bundle["training_ids"]
    features = list(dict.fromkeys(feature for model in models.values() for feature in model["scaler_features"]))
    if config.mode == "DEBUG":
        data, _, validation = debug_data(config, features)
        query = data.iloc[validation].reset_index(drop=True)
        if query["id"].tolist() != bundle["validation_ids"] or (train_ids.get_indexer(query["id"]) >= 0).any():
            raise ValueError("DEBUG validation differs from the held-out training manifest.")
        records = predict_batch(query, models, config)
        verify_prediction_columns(records)
        from .validation import summarize_debug

        summarize_debug(records, models, out)
        with ExitStack() as cleanup:
            for name, parquet in (("predictions_debug.csv", False), ("predictions_debug.parquet", True)):
                stage = temporary_file(cleanup, out, ".parquet" if parquet else ".csv")
                if parquet:
                    records.to_parquet(stage, index=False)
                else:
                    scores_only(records).to_csv(stage, index=False)
                    verify_export(stage, pd.Index(query["id"]))
                stage.replace(out / name)
        result = {"rows": len(records), "mode": "DEBUG", "shared_training_ids": 0}
    else:
        result = predict_full(config, models, train_ids, features)
    result.update(seconds=perf_counter() - start, resources_before=before, resources_after=resources(out))
    write_json(out / "export_verification.json", result)
    print(f"{config.mode} · {result['rows']:,} prédictions · {result['seconds']:.1f} s", flush=True)
    return result


def predict_full(config: EmotionEstimationConfig, models: dict, train_ids: pd.Index, features: list[str]) -> dict:
    """Resume exact ordered batches and validate the finished FULL artefacts."""
    out = config.directory
    batch_size = config.full_prediction_batch_size
    checkpoint = out / ".batches"
    checkpoint.mkdir(exist_ok=True)
    modules = ("config", "pipeline", "neighbors", "statistical", "preprocessing", "prediction")
    signature = {"test_sha256": path_hash(config.test_path), "model_sha256": path_hash(model_path(config)),
                 "batch_size": batch_size, "rows": FULL_TEST_ROWS,
                 "code": {name: path_hash(Path(__file__).with_name(f"{name}.py")) for name in modules}}
    manifest = checkpoint / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != signature:
            raise ValueError("The checkpoint belongs to different data, models or inference code.")
    else:
        write_json(manifest, signature)
    numeric = [*NRC_COLUMNS, LENGTH_FEATURE, *features]
    parts, ordered_ids = [], []
    seen = set()
    reused = 0
    with pd.read_csv(config.test_path, usecols=["id", "source", *numeric], chunksize=batch_size,
                     dtype={"id": "string", "source": "string", **dict.fromkeys(numeric, float)},
                     float_precision="round_trip", skip_blank_lines=False) as reader:
        for number, frame in enumerate(reader):
            frame = frame.reset_index(drop=True)
            ids = frame["id"]
            if (ids.isna().any() or ids.str.strip().eq("").any() or ids.duplicated().any()
                    or seen.intersection(ids) or frame["source"].isna().any()
                    or (train_ids.get_indexer(ids) >= 0).any()):
                raise ValueError(f"Invalid test ID or source in batch {number + 1}.")
            seen.update(ids)
            ordered_ids.append(ids)
            path = checkpoint / f"batch_{number:06d}.parquet"
            if path.exists():
                check_checkpoint_ids(ids, pd.read_parquet(path, columns=["id"]))
                reused += 1
            else:
                records = predict_batch(frame, models, config)
                check_checkpoint_ids(ids, records)
                verify_prediction_columns(records)
                with ExitStack() as cleanup:
                    stage = temporary_file(cleanup, checkpoint, ".parquet")
                    records.to_parquet(stage, index=False)
                    stage.replace(path)
            parts.append(path)
            print(f"Test {len(seen):,}/{FULL_TEST_ROWS:,} · lot {number + 1}", flush=True)
    if len(seen) != FULL_TEST_ROWS or sorted(checkpoint.glob("batch_*.parquet")) != parts:
        raise ValueError("FULL test or checkpoint is incomplete.")
    result = assemble(parts, out, pd.Index(pd.concat(ordered_ids, ignore_index=True)))
    return {**result, "mode": "FULL", "shared_training_ids": 0, "computed_batches": len(parts) - reused,
            "reused_batches": reused, "test_sha256": signature["test_sha256"]}
