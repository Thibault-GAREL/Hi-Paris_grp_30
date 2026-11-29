"""Train, persist, and reload the symmetric NRC and contextual estimators."""

from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .config import (
    CALIBRATION_SEED, CALIBRATION_SIZE, DEBUG_SIZE, EPSILON, ESTIMATORS, FEATURES_BY_AXIS,
    FULL_TRAIN_ROWS, LENGTH_FEATURE, MODEL_VERSION, PCA_THRESHOLDS, RECIPES, EmotionEstimationConfig, Recipe,
)
from .feature_selection import feature_weights, select_representatives
from .neighbors import build_index, distance_scale, neighbor_profile, retrieve_neighbors
from .preprocessing import contextual_evidence, fit_space, project, read_train_chunks, speech_groups, split_development
from .references import emotional_intervals, reference_budget, select_references
from .statistical import NRC_COLUMNS, lexical_signals
from .storage import path_hash, resources, save_bundle, write_json

def model_path(config: EmotionEstimationConfig) -> Path:
    return config.directory / "models" / "emotion.joblib"


def candidate_features(config: EmotionEstimationConfig) -> list[str]:
    header = pd.read_csv(config.train_path, nrows=0).columns
    names = list(dict.fromkeys(name for space in FEATURES_BY_AXIS.values() for name in space))
    missing = sorted(set(names) - set(header))
    if missing:
        raise ValueError(f"Missing historical contextual inputs: {missing}")
    return names


def debug_data(config: EmotionEstimationConfig, features: list[str]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Replay the same 10,000-row draw and split normalized duplicate texts together."""
    chunks = read_train_chunks(config, [*NRC_COLUMNS, LENGTH_FEATURE, *features],
                               include_source=True, include_text=True, include_prior_debug=True)
    data = pd.concat(chunks, ignore_index=True)
    groups = speech_groups(data["id"], data.pop("clean_text"))
    prior = data.pop("_prior_debug").to_numpy()
    prior_groups = set(groups[prior])
    data = data.loc[~prior].reset_index(drop=True)
    groups = groups[~prior]
    if len(data) != DEBUG_SIZE or not data["id"].is_unique or data["id"].isna().any():
        raise ValueError("The DEBUG draw must contain 10,000 speeches with unique IDs.")
    train, validation = split_development(groups)
    prior_overlap = np.isin(groups[validation], list(prior_groups))
    train = np.sort(np.r_[train, validation[prior_overlap]])
    validation = validation[~prior_overlap]
    if not len(validation) or set(groups[train]).intersection(groups[validation]):
        raise ValueError("A normalized text crossed the DEBUG split.")
    return data, train, validation


def fit_estimator(train: pd.DataFrame, data: pd.DataFrame, recipe: Recipe, budget: int,
                  config: EmotionEstimationConfig) -> tuple[dict, pd.DataFrame, dict]:
    """Refit Pearson weights, PCA, reference indices and quality scales."""
    started = perf_counter()
    base, scaled, profile = fit_space(train, FEATURES_BY_AXIS[recipe.axis])
    names = base["features"]
    indices, pearson, clusters = select_representatives(scaled, names, recipe.clustering_cut)
    features = [names[i] for i in indices]
    x = scaled[:, indices]
    if recipe.clip:
        np.clip(x, -recipe.clip, recipe.clip, out=x)
    target = data[recipe.estimator].to_numpy()
    raw, weights = feature_weights(x, target, recipe.association)
    x *= np.sqrt(weights)
    pca = PCA(svd_solver="full").fit(x)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    if not np.isfinite(cumulative).all():
        raise ValueError("The weighted space has no PCA variance.")
    thresholds = {
        f"{threshold:.2f}": min(int(np.searchsorted(cumulative, threshold)) + 1, len(cumulative))
        for threshold in PCA_THRESHOLDS
    }
    count = thresholds[f"{recipe.pca:.2f}"]
    geometry = {"pca": pca, "n_components": count}
    evidence = contextual_evidence(train, features)
    eligible_calibration = np.flatnonzero(evidence & np.isfinite(target))
    calibration = np.random.default_rng(CALIBRATION_SEED).choice(
        eligible_calibration, min(len(eligible_calibration), CALIBRATION_SIZE), replace=False,
    )
    bank, audit = select_references(data, recipe, budget, evidence)
    projection, queries = project(x[bank.index], geometry), project(x[calibration], geometry)
    index = build_index(projection, config.knn_workers)
    ids = bank["id"].to_numpy()
    scores, confidence = bank["score"].to_numpy(), bank["confidence"].to_numpy()
    result = retrieve_neighbors(projection, ids, queries, data.iloc[calibration]["id"].to_numpy(),
                                recipe.k, config.knn_query_batch_size, fitted_index=index)
    stats = neighbor_profile(result.indices, result.distances, scores, confidence,
                             recipe.k, recipe.power, EPSILON)
    model = {**base, **geometry, "scaler_features": names, "features": features, "representative_indices": indices,
             "recipe": asdict(recipe), "weights": weights, "raw_association": raw,
             "reference_ids": ids, "reference_space": projection, "reference_scores": scores,
             "reference_confidence": confidence, "index": index,
             "nearest_distance_scale": distance_scale(stats["nearest_distance"]),
             "mean_distance_scale": distance_scale(stats["mean_distance"])}
    audit.update(association_fit_rows=int(np.isfinite(target).sum()), calibration_rows=len(calibration),
                 dimensions_before=scaled.shape[1], representatives=len(features), dimensions_after=count,
                 variance_retained=float(cumulative[count - 1]), pca_dimensions_by_threshold=thresholds,
                 contextual_default_rows=int((~evidence).sum()),
                 reference_count=len(bank), nearest_distance_scale=model["nearest_distance_scale"],
                 mean_distance_scale=model["mean_distance_scale"], elapsed_seconds=perf_counter() - started)
    output = config.directory / "statistics"
    pearson.to_csv(output / f"{recipe.axis}_feature_pearson.csv")
    clusters.to_csv(output / f"{recipe.axis}_feature_clusters.csv", index=False)
    pd.DataFrame(profile).to_csv(output / f"{recipe.axis}_feature_profile.csv", index=False)
    pd.DataFrame({"component": np.arange(1, len(cumulative) + 1),
                  "variance_ratio": pca.explained_variance_ratio_, "cumulative_variance": cumulative,
                  "retained": np.arange(len(cumulative)) < count}).to_csv(
        output / f"{recipe.axis}_pca_variance.csv", index=False,
    )
    return model, bank, audit


def load_model(config: EmotionEstimationConfig) -> dict:
    """Verify the schema, fixed recipes and input corpus of a local trusted artifact."""
    bundle = joblib.load(model_path(config))
    if bundle["version"] != MODEL_VERSION or bundle["mode"] != config.mode:
        raise ValueError("Model schema or mode does not match the requested run.")
    if bundle["train_sha256"] != path_hash(config.train_path) or set(bundle["models"]) != set(ESTIMATORS):
        raise ValueError("Model does not match the authorized train or the two fixed estimators.")
    ids = bundle["training_ids"]
    if not ids.is_unique or ids.hasnans or len(ids) != bundle["fit_rows"]:
        raise ValueError("Invalid train identifier manifest in the model.")
    if config.mode == "FULL" and bundle["fit_rows"] != FULL_TRAIN_ROWS:
        raise ValueError("The FULL model must be fitted on the complete train.")
    for recipe in RECIPES:
        model = bundle["models"][recipe.estimator]
        if model["recipe"] != asdict(recipe):
            raise ValueError(f"Unexpected saved recipe for {recipe.estimator}.")
        references = pd.Index(model["reference_ids"])
        if not references.is_unique or (ids.get_indexer(references) < 0).any():
            raise ValueError(f"A reference escaped authorized development for {recipe.estimator}.")
        count = model["n_components"]
        retained = model["pca"].explained_variance_ratio_[:count].sum()
        if retained + 1e-12 < recipe.pca or count != model["reference_space"].shape[1]:
            raise ValueError(f"PCA dimensions do not satisfy the recipe for {recipe.estimator}.")
    return bundle


def fit(config: EmotionEstimationConfig) -> dict:
    """Fit on the complete train or the DEBUG development partition."""
    if model_path(config).exists():
        print(f"Réutilisation du modèle {config.mode} sauvegardé.", flush=True)
        return load_model(config)
    start = perf_counter()
    out = config.directory
    (out / "statistics").mkdir(parents=True, exist_ok=True)
    before = resources(out)
    features = candidate_features(config)
    validation_ids = []
    if config.mode == "DEBUG":
        data, development, validation = debug_data(config, features)
        validation_ids = data.iloc[validation]["id"].tolist()
        train = data.iloc[development].reset_index(drop=True)
    else:
        batches, rows = [], 0
        for batch in read_train_chunks(config, [*NRC_COLUMNS, *features], include_source=True):
            batches.append(batch)
            rows += len(batch)
            print(f"Train {rows:,}/{FULL_TRAIN_ROWS:,}", flush=True)
        if rows != FULL_TRAIN_ROWS:
            raise ValueError("Expected the complete FULL development corpus.")
        train = pd.concat(batches, ignore_index=True)
        del batches
    ids = pd.Index(train["id"])
    if not ids.is_unique or ids.hasnans or train["source"].isna().any():
        raise ValueError("Expected unique train IDs and a source on every row.")
    data = lexical_signals(train)
    budget = reference_budget(len(train))
    models, audits, references = {}, {}, []
    for recipe in RECIPES:
        name = recipe.estimator
        model, bank, audit = fit_estimator(train, data, recipe, budget, config)
        models[name], audits[name] = model, audit
        columns = ["id", "source", "score", "confidence", "probability",
                   "nrc_word_coverage", "nrc_matched_tokens"]
        references.append(bank[columns].assign(estimator=name, interval=emotional_intervals(bank["score"])))
        print(f"{name} · {len(bank):,} références · {model['reference_space'].shape[1]} dimensions", flush=True)
    bundle = {"version": MODEL_VERSION, "mode": config.mode, "train_sha256": path_hash(config.train_path),
              "fit_rows": len(train), "training_ids": ids, "validation_ids": validation_ids, "models": models}
    pd.concat(references, ignore_index=True).to_parquet(out / "statistics/train_references.parquet", index=False)
    pd.DataFrame([
        {"estimator": name, "feature": feature, "association": raw, "weight": weight}
        for name, model in models.items()
        for feature, raw, weight in zip(model["features"], model["raw_association"], model["weights"])
    ]).to_csv(out / "statistics/train_feature_weights.csv", index=False)
    write_json(out / "final_configuration.json", {
        "mode": config.mode, "train_rows": len(train), "train_sha256": bundle["train_sha256"],
        "recipes": [asdict(recipe) for recipe in RECIPES],
        "reference_budget": budget, "fit_audit": audits,
        "features": {name: model["features"] for name, model in models.items()},
    })
    save_bundle(model_path(config), bundle)
    write_json(out / "fit_resources.json", {"seconds": perf_counter() - start, "before": before,
                                            "after": resources(out), "model_bytes": model_path(config).stat().st_size})
    return bundle
