# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Unsupervised tour of the 14 indicators of cfinal, for the paper.

Same space as the PCA / k-means of `emotion_structure`: the z-scores the index averages.
Four questions:

1. Non-linear views (fig8): does any embedding reveal more than the PCA plane? Kernel
   PCA, t-SNE, UMAP, Isomap, LLE and MDS on the same 5 000 speeches, each scored by its
   trustworthiness (how well it keeps the 10 nearest neighbours of the original space).
2. Clustering (fig9): do the speech types of k-means survive other algorithms? GMM,
   Ward, BIRCH, spectral, DBSCAN and HDBSCAN, compared by silhouette and by agreement
   with k-means (adjusted Rand index), drawn on the UMAP map.
3. Anomalies: what do Isolation Forest, LOF and One-Class SVM flag as atypical?
4. Measurement models (fig10): what weights would PCA (first axis) or factor analysis
   give to the indicators, compared with the equal weights of cfinal?

z-scores are clipped to [-4, 4] for the maps and the clusterings, so that a handful of
extreme interjections do not squeeze every other speech into one point; a 1e-6 jitter
separates the many identical rows (speeches without any cue), which manifold methods
cannot handle.

Usage:
    python -m src.analysis.emotion_unsupervised
"""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering, Birch, KMeans, SpectralClustering
from sklearn.decomposition import PCA, FactorAnalysis, KernelPCA
from sklearn.ensemble import IsolationForest
from sklearn.manifold import MDS, TSNE, Isomap, LocallyLinearEmbedding, trustworthiness
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM

from src.analysis.emotion_paper_figures import AQUA, BLUE, INK, INK_2, ORANGE, OUT_DIR, YELLOW, _save
from src.analysis.emotion_structure import NAMED, TYPE_COLORS, indicator_z, name_clusters
from src.config import PROJECT_ROOT
from src.data.feature_store import load_features
from src.models.emotion_index import EmotionIndexModel, lexicon_hits
from src.models.predict import latest_model_path

SEED = 0
N_SAMPLE = 200_000  # k-means reference, anomalies and factor analysis
N_MAP = 5_000  # embeddings and clusterings (several of them are O(n^2))
N_ANOMALY = 50_000
CLIP = 4.0
K = 4
MAGENTA, GREEN, VIOLET, GREY = "#e87ba4", "#008300", "#6250d6", "#c9c8c3"
CLUSTER_COLORS = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET]  # fixed order, by cluster size
SEQUENTIAL = LinearSegmentedColormap.from_list("blue_ramp", ["#cde2fb", "#6da7ec", "#2a78d6", "#184f95"])


def fr(x: float, digits: int = 2) -> str:
    """French decimal comma, for numbers only (abbreviations keep their period)."""
    return f"{x:.{digits}f}".replace(".", ",")


def _clean_axes(ax: plt.Axes, title: str) -> None:
    ax.set_title(title, fontsize=7.5, color=INK, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color("#e6e5e0")


def load_space() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """200k train speeches: raw indicator z-scores, cfinal predictions, k-means types."""
    model = EmotionIndexModel.load(latest_model_path("cfinal"))
    cols = sorted(set(model.required_columns()) | {"id", "source"})
    df = load_features("train", cols).sample(N_SAMPLE, random_state=SEED)
    positions = df.index.to_numpy()  # row positions in the train CSV, for the texts
    df = df.reset_index(drop=True)
    z = pd.concat([indicator_z(model.valence, df), indicator_z(model.arousal, df)], axis=1)
    pred = model.predict(df)
    info = pd.DataFrame({"position": positions, "valence": pred.iloc[:, 1].to_numpy(),
                         "arousal": pred.iloc[:, 2].to_numpy(), "words": lexicon_hits(df),
                         "source": df["source"].to_numpy()})
    km = KMeans(K, n_init=4, random_state=SEED).fit(z)
    profile = pd.DataFrame({"share": pd.Series(km.labels_).value_counts(normalize=True).sort_index(),
                            "valence": info.groupby(km.labels_)["valence"].mean(),
                            "arousal": info.groupby(km.labels_)["arousal"].mean()})
    names = name_clusters(profile)
    info["type"] = [names[c] for c in km.labels_]
    return z, info, profile, km.labels_


# --- 1. non-linear views ------------------------------------------------------


def embeddings(X: np.ndarray) -> dict[str, tuple[np.ndarray, float, float]]:
    """2-D maps of the same points: {name: (coordinates, trustworthiness, seconds)}."""
    methods = {
        "ACP (linéaire)": lambda: PCA(2, random_state=SEED),
        "ACP à noyau (RBF)": lambda: KernelPCA(2, kernel="rbf", gamma=1 / X.shape[1], random_state=SEED),
        "t-SNE": lambda: TSNE(2, perplexity=30, init="pca", random_state=SEED),
        "UMAP": lambda: umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=SEED),
        "Isomap": lambda: Isomap(n_neighbors=15, n_components=2),
        "LLE": lambda: LocallyLinearEmbedding(n_neighbors=15, n_components=2, random_state=SEED),
        "MDS": lambda: MDS(2, n_init=1, max_iter=150, random_state=SEED, normalized_stress="auto"),
    }
    out = {}
    for name, factory in methods.items():
        start = time.time()
        coords = factory().fit_transform(X)
        out[name] = (coords, trustworthiness(X, coords, n_neighbors=10), time.time() - start)
        print(f"map      : {name:18s} trustworthiness {out[name][1]:.3f} in {out[name][2]:.0f} s")
    return out


def figure_maps(maps: dict, types: pd.Series, arousal: np.ndarray) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.0))
    for ax, (name, (coords, trust, _)) in zip(axes.flat, maps.items()):
        for type_name, color in TYPE_COLORS.items():
            mine = (types == type_name).to_numpy()
            ax.scatter(coords[mine, 0], coords[mine, 1], s=1.2, color=color, alpha=0.6, linewidths=0,
                       rasterized=True, label=type_name)
        _clean_axes(ax, f"{name}\nT = {fr(trust)}")
    ax = axes.flat[-1]
    coords = maps["UMAP"][0]
    order = np.argsort(arousal)
    ax.scatter(coords[order, 0], coords[order, 1], c=arousal[order], cmap=SEQUENTIAL, s=1.2, linewidths=0,
               rasterized=True, vmin=np.quantile(arousal, 0.02), vmax=np.quantile(arousal, 0.98))
    _clean_axes(ax, "UMAP, couleur = arousal prédit\n(clair = calme, foncé = agité)")
    # Proxy markers: resizing the scatter handles themselves would also enlarge the points.
    labels = list(TYPE_COLORS)
    handles = [Line2D([], [], marker="o", linestyle="", markersize=4, color=TYPE_COLORS[t]) for t in labels]
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, "fig8_visualisations_non_lineaires")


# --- 2. clustering ---------------------------------------------------------------


def clusterings(X: np.ndarray, reference: np.ndarray) -> tuple[dict[str, np.ndarray], pd.DataFrame, pd.Series]:
    """Every algorithm on the same points; noise label = -1 (DBSCAN, HDBSCAN)."""
    kdist = NearestNeighbors(n_neighbors=10).fit(X).kneighbors(X)[0][:, -1]
    methods = {
        "k-means (k = 4)": lambda: KMeans(K, n_init=4, random_state=SEED),
        "GMM (k = 4)": lambda: GaussianMixture(K, covariance_type="full", random_state=SEED),
        "Ward (k = 4)": lambda: AgglomerativeClustering(K, linkage="ward"),
        "BIRCH (k = 4)": lambda: Birch(n_clusters=K, threshold=0.5),
        "Spectral (k = 4)": lambda: SpectralClustering(K, affinity="nearest_neighbors", n_neighbors=15,
                                                       assign_labels="cluster_qr", random_state=SEED),
        "DBSCAN": lambda: DBSCAN(eps=float(np.quantile(kdist, 0.9)), min_samples=10),
        "HDBSCAN": lambda: HDBSCAN(min_cluster_size=50),
    }
    labels, rows = {}, []
    for name, factory in methods.items():
        start = time.time()
        lab = np.asarray(factory().fit_predict(X))
        labels[name] = lab
        kept = lab >= 0
        n_clusters = len(set(lab[kept]))
        scores = {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
        if n_clusters >= 2:
            scores = {"silhouette": silhouette_score(X[kept], lab[kept]),
                      "davies_bouldin": davies_bouldin_score(X[kept], lab[kept]),
                      "calinski_harabasz": calinski_harabasz_score(X[kept], lab[kept])}
        rows.append({"method": name, "clusters": n_clusters, "noise_pct": 100 * (~kept).mean(), **scores,
                     "ari_vs_kmeans_types": adjusted_rand_score(reference, lab), "seconds": time.time() - start})
        print(f"cluster  : {name:18s} {n_clusters:3d} clusters, noise {100 * (~kept).mean():4.1f} %, "
              f"silhouette {scores['silhouette']:.3f}, ARI vs k-means types {rows[-1]['ari_vs_kmeans_types']:.3f}")
    bic = pd.Series({k: GaussianMixture(k, covariance_type="full", random_state=SEED).fit(X).bic(X)
                     for k in range(2, 11)}, name="bic")
    return labels, pd.DataFrame(rows), bic


def figure_clusters(coords: np.ndarray, labels: dict[str, np.ndarray], table: pd.DataFrame, bic: pd.Series) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.0))
    for ax, (name, lab) in zip(axes.flat, labels.items()):
        sizes = pd.Series(lab[lab >= 0]).value_counts()
        colors = {c: CLUSTER_COLORS[i] if i < len(CLUSTER_COLORS) else GREY for i, c in enumerate(sizes.index)}
        point_colors = [colors.get(c, GREY) for c in lab]
        ax.scatter(coords[:, 0], coords[:, 1], c=point_colors, s=1.2, linewidths=0, rasterized=True)
        row = table.set_index("method").loc[name]
        extra = f", bruit {fr(row['noise_pct'], 0)} %" if row["noise_pct"] > 0 else ""
        _clean_axes(ax, f"{name}\nsilhouette {fr(row['silhouette'])}, ARI {fr(row['ari_vs_kmeans_types'])}{extra}")
    ax = axes.flat[-1]
    ax.plot(bic.index, bic.to_numpy() / 1e3, color=BLUE, linewidth=2, marker="o", markersize=3)
    ax.axvline(int(bic.idxmin()), color=INK_2, linewidth=0.8, linestyle="--")
    best = int(bic.idxmin())
    note = ("baisse jusqu'au bout :\npas de nombre naturel de groupes" if best == int(bic.index.max())
            else f"minimum à k = {best}")
    ax.set_title(f"GMM : BIC selon k\n{note}", fontsize=7.5, color=INK, loc="left")
    ax.tick_params(labelsize=6, colors=INK_2)
    ax.set_xlabel("k", fontsize=6.5)
    ax.set_ylabel("BIC (milliers)", fontsize=6.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    _save(fig, "fig9_clustering_comparaison")


# --- 3. anomalies -------------------------------------------------------------------


def anomalies(X: np.ndarray, info: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Top 1 % atypical speeches for three detectors, with their profile and texts."""
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X), N_ANOMALY, replace=False)
    Xa = X[idx]
    scores = {
        "Isolation Forest": -IsolationForest(n_estimators=300, random_state=SEED).fit(Xa).score_samples(Xa),
        "LOF": -LocalOutlierFactor(n_neighbors=35).fit(Xa).negative_outlier_factor_,
    }
    svm_idx = rng.choice(N_ANOMALY, N_MAP, replace=False)
    svm = OneClassSVM(nu=0.01, gamma="scale").fit(Xa[svm_idx])
    scores["One-Class SVM"] = -svm.score_samples(Xa)
    flagged = {name: s >= np.quantile(s, 0.99) for name, s in scores.items()}
    sub = info.iloc[idx].reset_index(drop=True)
    rows = []
    for name, mask in flagged.items():
        rows.append({"method": name, "n": int(mask.sum()), "median_words": float(sub.loc[mask, "words"].median()),
                     "median_words_all": float(sub["words"].median()),
                     "valence_mean": sub.loc[mask, "valence"].mean(), "arousal_mean": sub.loc[mask, "arousal"].mean(),
                     **{f"jaccard_vs_{o}": (mask & m).sum() / (mask | m).sum() for o, m in flagged.items() if o != name}})
    texts = _texts(sub.loc[flagged["Isolation Forest"], "position"].to_numpy())
    return pd.DataFrame(rows), texts


def _texts(positions: np.ndarray, per_text_limit: int = 120) -> pd.DataFrame:
    """Most frequent texts among the given train rows (chunked read, persons skipped)."""
    wanted = set(int(p) for p in positions)
    counts: dict[str, int] = {}
    start = 0
    for chunk in pd.read_csv(PROJECT_ROOT / "Info" / "x_train_final.csv", usecols=["clean_text"], chunksize=100_000):
        stop = start + len(chunk)
        for pos, text in zip(range(start, stop), chunk["clean_text"].astype(str)):
            if pos in wanted and not NAMED.search(text):
                key = text[:per_text_limit]
                counts[key] = counts.get(key, 0) + 1
        start = stop
    return pd.Series(counts, name="count").sort_values(ascending=False).head(15).rename_axis("text").reset_index()


# --- 4. measurement models -------------------------------------------------------------


def measurement(z: pd.DataFrame, info: pd.DataFrame, model: EmotionIndexModel) -> pd.DataFrame:
    """Weights that PCA (axis 1) and factor analysis would give, vs cfinal's equal weights."""
    rows = []
    blocks = {"valence": [c for c in z.columns if c.startswith("V ")],
              "arousal": [c for c in z.columns if c.startswith("A ")]}
    for target, cols in blocks.items():
        Z = z[cols].to_numpy()
        pca = PCA(1).fit(Z)
        load_pca = pca.components_[0] * np.sign(pca.components_[0].sum())
        fa1 = FactorAnalysis(1, random_state=SEED).fit(Z)
        load_fa1 = fa1.components_[0] * np.sign(fa1.components_[0].sum())
        fa2 = FactorAnalysis(2, rotation="varimax", random_state=SEED).fit(Z)
        # A factor's sign is arbitrary: orient each one so its loadings sum to a positive value.
        fa2.components_ *= np.sign(fa2.components_.sum(axis=1, keepdims=True))
        equal_index = Z.mean(axis=1)
        pca_index = Z @ load_pca
        fa_index = fa1.transform(Z)[:, 0] * np.sign(fa1.components_[0].sum())
        for j, col in enumerate(cols):
            rows.append({"target": target, "indicator": col, "equal_weight": 1 / len(cols),
                         "pca_axis1_loading": load_pca[j], "fa1_loading": load_fa1[j],
                         "fa1_uniqueness": fa1.noise_variance_[j],
                         "fa2_factor1": fa2.components_[0, j], "fa2_factor2": fa2.components_[1, j]})
        print(f"measure  : {target}: corr(equal, PCA axis 1) {np.corrcoef(equal_index, pca_index)[0, 1]:.3f}, "
              f"corr(equal, factor score) {np.corrcoef(equal_index, fa_index)[0, 1]:.3f}, "
              f"PCA axis 1 explains {pca.explained_variance_ratio_[0]:.0%}")
    return pd.DataFrame(rows)


def figure_measurement(table: pd.DataFrame) -> None:
    """Loadings heatmap: equal weights vs PCA axis 1 vs 1 factor vs 2 rotated factors."""
    cols = ["equal_weight", "pca_axis1_loading", "fa1_loading", "fa2_factor1", "fa2_factor2"]
    names = ["Poids égaux\n(cfinal)", "ACP\naxe 1", "AF\n1 facteur", "AF 2 fact.\nfacteur 1", "AF 2 fact.\nfacteur 2"]
    data = table.set_index("indicator")[cols]
    scaled = data / data.abs().max()  # each column on [-1, 1] so the shapes compare
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    cmap = LinearSegmentedColormap.from_list("div", ["#eb6834", "#f0efec", "#2a78d6"])
    ax.imshow(scaled.to_numpy(), cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(data.to_numpy()):
        ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center", fontsize=6, color=INK)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(names, fontsize=6.5)
    ax.set_yticks(range(len(data)))
    ax.set_yticklabels(data.index, fontsize=6.5)
    n_v = (table["target"] == "valence").sum()
    ax.axhline(n_v - 0.5, color=INK, linewidth=1)
    ax.set_title("Poids que donneraient les modèles de mesure (chaque colonne ramenée à [-1, 1])",
                 fontsize=7.5, color=INK, loc="left")
    for side in ax.spines.values():
        side.set_visible(False)
    fig.tight_layout()
    _save(fig, "fig10_modeles_de_mesure")


def main() -> None:
    start = time.time()
    z, info, profile, km_labels = load_space()
    model = EmotionIndexModel.load(latest_model_path("cfinal"))
    X_all = np.clip(z.to_numpy(), -CLIP, CLIP)
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(X_all), N_MAP, replace=False)
    X = X_all[pick] + rng.normal(0, 1e-6, (N_MAP, X_all.shape[1]))
    types = info["type"].iloc[pick].reset_index(drop=True)

    maps = embeddings(X)
    figure_maps(maps, types, info["arousal"].to_numpy()[pick])
    pd.DataFrame({name: {"trustworthiness": t, "seconds": s} for name, (_, t, s) in maps.items()}).T \
        .to_csv(OUT_DIR / "fig8_data.csv")

    labels, table, bic = clusterings(X, km_labels[pick])
    figure_clusters(maps["UMAP"][0], labels, table, bic)
    table.to_csv(OUT_DIR / "fig9_data.csv", index=False)
    bic.to_csv(OUT_DIR / "fig9_gmm_bic.csv")

    anomaly_table, anomaly_texts = anomalies(X_all, info)
    print(anomaly_table.round(3).to_string(index=False))
    print(anomaly_texts.to_string(index=False))
    anomaly_table.to_csv(OUT_DIR / "anomalies_profil.csv", index=False)
    anomaly_texts.to_csv(OUT_DIR / "anomalies_textes_frequents.csv", index=False)

    weights = measurement(z, info, model)
    figure_measurement(weights)
    weights.to_csv(OUT_DIR / "fig10_data.csv", index=False)
    pd.set_option("display.width", 220)
    print(weights.round(3).to_string(index=False))
    print(f"done     : fig8, fig9, fig10 and anomalies in {OUT_DIR} ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
