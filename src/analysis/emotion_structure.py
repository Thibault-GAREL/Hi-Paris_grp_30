# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Unsupervised look at the 14 indicators of the cfinal index: PCA, then k-means.

Two questions, no labels needed:
1. PCA: do the indicators organise themselves along the two axes we aim at? On 200 000
   speeches, PC1 (24.5 % of the variance) correlates 0.89 with the predicted valence and
   PC2 (15.9 %) 0.68 with the predicted arousal: the valence/arousal plane emerges by
   itself (Russell's circumplex). The indicators of style (exclamations, "you",
   confrontation) load on neither: they are separate dimensions, which is why
   aggregating them helps arousal.
2. k-means: what kinds of speeches exist? k = 4 maximises the silhouette (with k = 3),
   and gives four speech types at the four corners of the plane. The silhouette is low
   (about 0.26): these are regions of a continuum, not separate groups.

No kNN here: kNN predicts from labelled neighbours, and there are no labels. Used as a
smoother, it would be a denoiser, and denoising lost points on the leaderboard.

Usage:
    python -m src.analysis.emotion_structure
"""

from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from src.analysis.emotion_paper_figures import AQUA, BLUE, INK, INK_2, ORANGE, OUT_DIR, YELLOW, _save, _style
from src.config import PROJECT_ROOT
from src.data.feature_store import load_features
from src.models.emotion_index import EmotionIndexModel, TargetIndex, lexicon_hits
from src.models.predict import latest_model_path

SEED = 0
N_SAMPLE = 200_000  # train speeches used to fit PCA and k-means
N_SILHOUETTE = 10_000  # the silhouette is O(n^2): computed on a subsample
NAMED = re.compile(r"\b(M\.|Mme|Mmes|MM\.|Mr\.|Mrs\.|Ms\.)\s")  # texts naming a person are skipped
K = 4
SHORT_NAMES = {  # indicator -> readable name (families in brackets)
    "nrc_V_mean - 1.74": "V lexique, négation (B, H)",
    "ctx_extreme_positive": "V polarité (H)",
    "nrc_V_fraction_above_060": "V équilibre (B)",
    "en_positive_frame": "V cadrage (G)",
    "nrc_A_mean": "A lexique (B)",
    "ctx_high_arousal": "A mots activants (H)",
    "ctx_negative_high_arousal": "A colère (H)",
    "exclamation": "A exclamations (A)",
    "en_confrontation": "A confrontation (G)",
    "en_intensifier": "A intensifieurs (G)",
    "nrc_V_mean_abs_neutral": "A extrémité (B)",
    "ctx_lexical_emotional": "A magnitude (H)",
    "en_pronoun_you": "A « you » (G)",
    "question": "A questions (A)",
}
TYPE_COLORS = {  # fixed colour per speech type, never per cluster number
    "Discours développés": BLUE,
    "Objections, indignations": ORANGE,
    "Approbations": AQUA,
    "Procédure, questions": YELLOW,
}


LABEL_OFFSETS = {  # (dx, dy, ha, va) in points, so the four labels never collide
    "Discours développés": (34, 0, "left", "center"),
    "Procédure, questions": (-24, 0, "right", "center"),
    "Approbations": (0, -12, "center", "top"),
    "Objections, indignations": (10, 0, "left", "center"),
}


def short_name(expr: str) -> str:
    """Readable name of a component expression (the longest matching key wins)."""
    keys = [k for k in SHORT_NAMES if expr.startswith(k)]
    return SHORT_NAMES[max(keys, key=len)] if keys else expr


def indicator_z(index: TargetIndex, df: pd.DataFrame) -> pd.DataFrame:
    """The z-scores the index averages, with the train parameters of the fitted model."""
    raw = index._clean_components(df)
    z = (raw - pd.Series(index.means)) / pd.Series(index.stds)
    return z.rename(columns=short_name)


def name_clusters(profile: pd.DataFrame) -> dict[int, str]:
    """Name clusters from their profile, so names do not depend on k-means numbering."""
    names = {int(profile["share"].idxmax()): "Discours développés"}
    rest = profile.drop(index=list(names))
    names[int(rest["arousal"].idxmax())] = "Objections, indignations"
    rest = rest.drop(index=list(names), errors="ignore")
    names[int(rest["valence"].idxmax())] = "Approbations"
    for c in profile.index:
        names.setdefault(int(c), "Procédure, questions")
    return names


def fit_structure(model: EmotionIndexModel, df: pd.DataFrame):
    """PCA + k-means on the 14 z-scores; returns the fitted objects and a per-speech table."""
    z = pd.concat([indicator_z(model.valence, df), indicator_z(model.arousal, df)], axis=1)
    pred = model.predict(df)
    pca = PCA(random_state=SEED).fit(z)
    scores = pca.transform(z)
    km = KMeans(K, n_init=4, random_state=SEED).fit(z)
    sub = np.random.default_rng(SEED).choice(len(z), N_SILHOUETTE, replace=False)
    silhouette = silhouette_score(z.to_numpy()[sub], km.labels_[sub])
    speeches = pd.DataFrame({
        "cluster": km.labels_, "pc1": scores[:, 0], "pc2": scores[:, 1],
        "valence": pred.iloc[:, 1].to_numpy(), "arousal": pred.iloc[:, 2].to_numpy(),
        "words": lexicon_hits(df), "source": df["source"].to_numpy(),
    })
    return z, pca, km, silhouette, speeches


def profiles(speeches: pd.DataFrame) -> pd.DataFrame:
    """One row per speech type: share, predicted emotion, length, parliaments."""
    g = speeches.groupby("cluster")
    prof = pd.DataFrame({
        "share": g.size() / len(speeches), "valence": g["valence"].mean(), "arousal": g["arousal"].mean(),
        "median_words": g["words"].median(), "pc1": g["pc1"].mean(), "pc2": g["pc2"].mean(),
    })
    prof = prof.join(pd.crosstab(speeches["cluster"], speeches["source"], normalize="index").add_prefix("share_"))
    prof["type"] = prof.index.map(name_clusters(prof))
    return prof


def frequent_phrases(model: EmotionIndexModel, z_columns: pd.Index, km: KMeans, names: dict[int, str],
                     per_type: int = 5) -> pd.DataFrame:
    """Most repeated short texts of each speech type, over the whole train split.

    Repeated phrases ("Très bien !", "Hear, hear.") are what a type typically looks
    like, and they name nobody. The CSV is read in chunks, text column only.
    """
    cols = sorted(set(model.required_columns()) | {"id"})
    feats = load_features("train", cols)
    z = pd.concat([indicator_z(model.valence, feats), indicator_z(model.arousal, feats)], axis=1)[z_columns]
    labels = km.predict(z)
    ids = feats["id"].astype(str).to_numpy()
    counts: dict[tuple[int, str], int] = {}
    start = 0
    for chunk in pd.read_csv(PROJECT_ROOT / "Info" / "x_train_final.csv", usecols=["id", "clean_text"],
                             chunksize=100_000, dtype={"id": str}):
        stop = start + len(chunk)
        if not (chunk["id"].to_numpy() == ids[start:stop]).all():
            raise ValueError("feature store and CSV rows are not aligned")
        for lab, text in zip(labels[start:stop], chunk["clean_text"].astype(str)):
            if len(text) <= 60 and not NAMED.search(text):
                counts[(lab, text)] = counts.get((lab, text), 0) + 1
        start = stop
    rows = pd.DataFrame([(names[c], t, n) for (c, t), n in counts.items()], columns=["type", "text", "count"])
    return rows.sort_values("count", ascending=False).groupby("type").head(per_type).sort_values(["type", "count"], ascending=[True, False])


def figure(speeches: pd.DataFrame, prof: pd.DataFrame, pca: PCA) -> None:
    """(a) the PCA plane coloured by speech type; (b) the four types in predicted V/A."""
    ev = pca.explained_variance_ratio_
    r_v = np.corrcoef(speeches["pc1"], speeches["valence"])[0, 1]
    r_a = np.corrcoef(speeches["pc2"], speeches["arousal"])[0, 1]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.3))

    plot = speeches.sample(20_000, random_state=SEED)
    order = prof.sort_values("share", ascending=False)  # big types drawn first, rare ones on top
    for c, row in order.iterrows():
        pts = plot[plot["cluster"] == c]
        ax1.scatter(pts["pc1"], pts["pc2"], s=1.5, alpha=0.35, color=TYPE_COLORS[row["type"]],
                    linewidths=0, label=row["type"], rasterized=True)
    ax1.set_xlim(np.quantile(plot["pc1"], [0.002, 0.998]))
    ax1.set_ylim(np.quantile(plot["pc2"], [0.002, 0.998]))
    ax1.set_xlabel(f"PC1 ({ev[0]:.0%} de la variance) ≈ valence (r = {r_v:.2f})".replace(".", ","), fontsize=7.5)
    ax1.set_ylabel(f"PC2 ({ev[1]:.0%}) ≈ arousal (r = {r_a:.2f})".replace(".", ","), fontsize=7.5)
    ax1.set_title("a. Plan de l'ACP, 20 000 discours", fontsize=8, color=INK, loc="left")
    _style(ax1)
    ax1.grid(axis="x", color="#e6e5e0", linewidth=0.8)

    for _, row in prof.iterrows():
        color = TYPE_COLORS[row["type"]]
        ax2.scatter(row["valence"], row["arousal"], s=60 + 2400 * row["share"], color=color,
                    edgecolors="white", linewidths=2, zorder=3)
        label = f"{row['type']}\n{row['share']:.1%} · ~{row['median_words']:.0f} mots".replace(".", ",")
        dx, dy, ha, va = LABEL_OFFSETS[row["type"]]
        ax2.annotate(label, (row["valence"], row["arousal"]), xytext=(dx, dy), textcoords="offset points",
                     ha=ha, va=va, fontsize=6.5, color=INK_2)
    ax2.set_xlim(0.25, 0.85)
    ax2.set_ylim(0.30, 0.90)
    ax2.set_xlabel("Valence moyenne prédite", fontsize=7.5)
    ax2.set_ylabel("Arousal moyen prédit", fontsize=7.5)
    ax2.set_title("b. Les 4 types de prise de parole (k-means)", fontsize=8, color=INK, loc="left")
    _style(ax2)
    ax2.grid(axis="x", color="#e6e5e0", linewidth=0.8)

    # Proxy markers: resizing the scatter handles themselves would also enlarge the points.
    labels = list(order["type"])
    handles = [Line2D([], [], marker="o", linestyle="", markersize=4, color=TYPE_COLORS[t]) for t in labels]
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, "fig6_acp_kmeans")


def main() -> None:
    model = EmotionIndexModel.load(latest_model_path("cfinal"))
    cols = sorted(set(model.required_columns()) | {"source"})
    df = load_features("train", cols).sample(N_SAMPLE, random_state=SEED).reset_index(drop=True)

    z, pca, km, silhouette, speeches = fit_structure(model, df)
    prof = profiles(speeches)
    ev = pca.explained_variance_ratio_
    print(f"PCA      : explained variance {np.round(ev[:6], 3).tolist()} (5 first: {ev[:5].sum():.0%})")
    print(f"k-means  : k = {K}, silhouette = {silhouette:.3f}")
    print(prof.round(3).to_string())

    loadings = pd.DataFrame(pca.components_[:3].T, index=z.columns, columns=["PC1", "PC2", "PC3"])
    loadings.loc["variance expliquée"] = ev[:3]
    profile_z = z.groupby(km.labels_).mean().T.rename(columns=lambda c: prof.loc[c, "type"])
    ex = frequent_phrases(model, z.columns, km, dict(prof["type"]))
    print(ex.to_string())

    figure(speeches, prof, pca)
    prof.assign(silhouette=silhouette).to_csv(OUT_DIR / "fig6_data.csv")
    loadings.round(3).to_csv(OUT_DIR / "fig6_acp_loadings.csv")
    profile_z.round(3).to_csv(OUT_DIR / "fig6_kmeans_profils_z.csv")
    ex.to_csv(OUT_DIR / "fig6_phrases_frequentes.csv", index=False)
    print(f"data     : fig6_*.csv in {OUT_DIR}")


if __name__ == "__main__":
    main()
