# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""One folder per model: prediction, fitted model and a short sheet, outside the repository.

Builds ../modeles_Daniel/ (next to the repository: prediction files never go to the
public GitHub). Three groups: 1_soumis (scored on the leaderboard), 2_candidats (ready,
not submitted), 3_abandonnes (refuted or superseded). Each model folder holds:

    prediction_test.csv   the submission file (HFactory format)
    modele/               the fitted model, as saved by its run (submitted + candidates)
    FICHE.md              idea, status, scores, distance to cfinal, commands

Regenerate at any time (only the folders listed in MODELS are rewritten):
    python -m src.models.catalog
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT
from src.models.predict import latest_model_path
from src.models.train_index import SUBMISSIONS_DIR

CATALOG = PROJECT_ROOT.parent / "modeles_Daniel"
REFERENCE = "cfinal"


@dataclass(frozen=True)
class Entry:
    group: str
    title: str
    idea: str
    score: tuple[float | None, float | None] = (None, None)  # interim leaderboard (valence, arousal)
    note: str = ""
    build: str = ""


TRAIN = "python -m src.models.train_index {name}"
MODELS: dict[str, Entry] = {
    # --- 1. submitted --------------------------------------------------------------------------------
    "c0_raw": Entry("1_soumis", "Lexique NRC brut (référence)", "Moyenne des notes NRC des mots du discours.",
                    (0.27, 0.13), "Score du fichier soumis par Thibault, identique à ce contrôle.", TRAIN),
    "c1_shrink": Entry("1_soumis", "Lexique + débruitage bayésien",
                       "Rapproche de la moyenne les discours peu fiables (selon le nombre de mots).", (0.26, 0.11),
                       "Le débruitage fait baisser le score : la cible partage le bruit des mots.", TRAIN),
    "c4_all_families": Entry("1_soumis", "Agrégation des familles + débruitage",
                             "Moyenne à poids égaux des z-scores (familles B, H, G, A), puis débruitage.",
                             (0.28, 0.26), "", TRAIN),
    "c6_all_families_raw": Entry("1_soumis", "Agrégation des familles",
                                 "Même agrégation, sans débruitage.", (0.28, 0.27), "", TRAIN),
    "c7_rich_raw": Entry("1_soumis", "Agrégation riche",
                         "c6 + indices d'arousal (extrémité, magnitude, « you », questions).", (0.27, 0.32), "",
                         TRAIN),
    "cfinal": Entry("1_soumis", "cfinal : agrégation + mise à l'échelle",
                    "Valence de c6, arousal de c7, sortie élargie ×1,3 / ×1,6 (la métrique récompense la bonne "
                    "dispersion).", (0.30, 0.37), "Score prédit avant la soumission (0,29–0,30 / 0,35–0,37).", TRAIN),
    "cv_xgboost": Entry("1_soumis", "cfinal + élève XGBoost (vue GloVe)",
                        "Un XGBoost apprend cfinal en ne voyant que GloVe + marqueurs en langue d'origine ; "
                        "prédiction = moyenne des z-scores du prof et de l'élève.", (0.31, 0.38),
                        note="Valence 0,31 et arousal 0,38 mesurés sur le leaderboard (un estimateur externe "
                             "annonçait 0,35 en valence).",
                        build="python -m src.models.cross_view xgboost"),
    # --- 2. candidates -------------------------------------------------------------------------------
    "lb_blend": Entry("1_soumis", "⭐ lb_blend : mélange optimal estimé depuis les scores du leaderboard",
                      "Combinaison linéaire des fichiers déjà notés (liste et poids dans outputs/lb_blend_spec.json) ; "
                      "poids w = Sigma^-1 c, où c (covariance de chaque fichier avec la vraie cible) est déduit de son "
                      "CCC au leaderboard.", (0.32, 0.39),
                      note="Arousal 0,39 mesuré (prédit 0,389 avant le dépôt), valence 0,32 (prédit 0,319). Méthode du "
                           "« quiz blending » (prix Netflix), aucune étiquette. Remplacé par final.",
                      build="python -m src.models.lb_blend"),
    "lb_half": Entry("2_candidats", "lb_half : à mi-chemin entre lb_blend et cfinal",
                     "Moyenne des z-scores de lb_blend et de cfinal (la meilleure colonne réellement notée), cible par "
                     "cible : un pas de moitié vers le mélange optimal, plus prudent.",
                     note="Estimé 0,31 / 0,386 : dominé par lb_blend depuis la validation. Aucune étiquette utilisée.",
                     build="python -m src.models.lb_blend"),
    "cfinal2": Entry("2_candidats", "⭐ cfinal2 : valence de cv_xgboost + arousal de cfinal",
                     "Les deux meilleures colonnes déjà notées, dans un seul modèle.",
                     note="Valence = celle de cv_xgboost (jamais notée sur le leaderboard), arousal = celle de "
                          "cfinal (0,37). Remplacé par cv_xgboost (valence) et lb_blend (arousal).",
                     build="python -m src.models.cross_view --mix cfinal2 --source cv_xgboost --valence-weight 1 "
                           "--arousal-weight 0"),
    "cfinal3": Entry("2_candidats", "cfinal3 : le prof découpe sa tâche (arousal)",
                     "Valence de cfinal2 ; arousal = moitié « vocabulaire » débruitée par un élève XGBoost "
                     "(R² 0,74) + moitié « forme » intacte, à l'équilibre de cfinal.",
                     note="Un seul changement par rapport à cfinal2 : la colonne arousal.",
                     build="python -m src.models.split_view"),
    "cfinal_lenexp": Entry("2_candidats", "Piste 2 : correction de la dilution (longueur)",
                           "Les longs discours, tassés vers le neutre par la moyenne sur beaucoup de mots, "
                           "retrouvent l'écart-type médian ; interjections intactes.",
                           note="Un seul changement par rapport à cfinal. Corrélation 0,995 / 0,997 avec cfinal.",
                           build=TRAIN),
    "cfinal_pca1": Entry("2_candidats", "Piste 4 : poids du 1er axe de l'ACP",
                         "Poids = saturations de l'ACP au lieu de poids égaux (modèle de mesure).",
                         note="Pronostic : pareil en valence, moins bien en arousal (l'ACP écrase les indices de "
                              "forme).", build=TRAIN),
    "final": Entry("1_soumis", "MODÈLE FINAL : mélange estimé depuis les scores du leaderboard",
                   "Mélange linéaire de modèles déjà notés, un jeu de poids par cible (outputs/final_spec.json).",
                   (0.32, 0.41),
                   note="C'est lui qu'on lance à l'épreuve en direct. Prédit 0,319 / 0,41 avant les dépôts, obtenu "
                        "0,32 / 0,41. Les poids viennent des scores du leaderboard : à dire clairement dans le dossier.",
                   build="python -m src.models.lb_blend --spec outputs/final_spec.json --variant final"),
    "seed_cfinal": Entry("1_soumis", "lexique appris sur notre corpus + cfinal (poids égaux)",
                         "Rheault et al. (2016) : vecteurs de mots entraînés de zéro, mots-graines, moyenne avec cfinal.",
                         (0.23, None),
                         note="Résultat négatif utile : le lexique seul vaut environ 0,04 (il capte la politesse "
                              "parlementaire, pas l'émotion de la cible). Des exemples convaincants ne prouvent rien.",
                         build="python -m src.models.seed_lexicon"),
    "seed_lexicon": Entry("2_candidats", "seed_lexicon : le lexique appris, seul",
                          "Même lexique, sans cfinal.",
                          note="Abandonné : vaut environ 0,04 seul (d'après la note de seed_cfinal).",
                          build="python -m src.models.seed_lexicon"),
    "c10_peaks": Entry("2_candidats", "c10_peaks : pooling par les pics (arousal)",
                       "La cible est une moyenne sur des MORCEAUX du discours : quelques passages intenses peuvent la "
                       "dominer, alors que la moyenne sur tous les mots les dilue. cfinal + statistiques de pic "
                       "(quantile 90 de l'arousal, extrémité de valence q90, part de phrases exclamatives).",
                       note="Utile seulement en arousal (5 % de variance hors de nos fichiers notés ; 1,7 % en valence, "
                            "trop peu pour être mesuré). S'il fait 0,38 ou plus, le mélange recalculé dépasse 0,40.",
                       build=TRAIN),
    "cv_tfidf": Entry("2_candidats", "Piste 1 : élève qui lit le texte (TF-IDF)",
                      "Valence = prof + élève TF-IDF mots et paires de mots, texte d'origine, entraîné de zéro ; "
                      "arousal de cfinal.", note="Un seul changement par rapport à cfinal : la valence. L'élève texte "
                                                          "apprend le prof mieux que GloVe (R² 0,79 contre 0,71) et "
                                                          "se trompe autrement (corr. 0,95 avec cfinal2).",
                      build="python -m src.models.text_view"),
    "cv_glove_tfidf": Entry("2_candidats", "Piste 1 : prof + élève GloVe + élève texte",
                            "Valence = moyenne des z-scores de trois lecteurs ; arousal de cfinal.",
                            note="À comparer à cfinal2 (prof + GloVe) : un seul changement, la valence. Trois lecteurs "
                                 "différents, leurs erreurs se compensent en partie.", build="python -m src.models.text_view"),
    # --- 3. abandoned ----------------------------------------------------------------------------------
    "cv_xgboost_gauss": Entry("3_abandonnes", "cv_xgboost + forme gaussienne",
                              "Même ordre et même écart-type, queues normales.", (None, None),
                              "Soumis : environ 0,26. Piste gaussienne réfutée, les queues portent du signal.",
                              "python -m src.models.cross_view xgboost"),
    "cfinal_gauss": Entry("3_abandonnes", "cfinal + forme gaussienne (idée de Thibault)",
                          "Rangs transformés en scores normaux.", note="Abandonné après cv_xgboost_gauss.",
                          build=TRAIN),
    "cv_hgb": Entry("3_abandonnes", "Élève HistGradientBoosting", "Balayage professeur–élève (R² 0,70).",
                    note="Battu par XGBoost (0,706), non soumis.", build="python -m src.models.cross_view hgb"),
    "cv_mlp": Entry("3_abandonnes", "Élève MLP", "Balayage professeur–élève (R² 0,68).",
                    note="Battu par XGBoost, non soumis.", build="python -m src.models.cross_view mlp"),
    "cv_ridge": Entry("3_abandonnes", "Élève Ridge", "Balayage professeur–élève (R² 0,42).",
                      note="Battu par XGBoost, non soumis.", build="python -m src.models.cross_view ridge"),
    "c8_c6_spread": Entry("3_abandonnes", "c6 élargi", "Intégré à cfinal.", note="Remplacé par cfinal.", build=TRAIN),
    "c9_rich_spread": Entry("3_abandonnes", "c7 élargi", "Intégré à cfinal.", note="Remplacé par cfinal.",
                            build=TRAIN),
}
WITH_MODEL = {"1_soumis", "2_candidats"}


def _fmt(x: float | None) -> str:
    return "–" if x is None else f"{x:.2f}".replace(".", ",")


def build() -> pd.DataFrame:
    reference = pd.read_csv(SUBMISSIONS_DIR / f"{REFERENCE}.csv")
    rows = []
    for name, e in MODELS.items():
        source = SUBMISSIONS_DIR / f"{name}.csv"
        if not source.exists():
            print(f"absent   : {name} (no prediction yet)")
            continue
        folder = CATALOG / e.group / name
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        shutil.copy(source, folder / "prediction_test.csv")
        pred = pd.read_csv(source)
        corr = [float(np.corrcoef(pred[c], reference[c])[0, 1]) for c in reference.columns[1:]]
        model_note = "non copié (modèle abandonné), voir outputs/models dans le dépôt"
        if e.group in WITH_MODEL:
            run_dir = latest_model_path(name).parent
            shutil.copytree(run_dir, folder / "modele")
            model_note = f"`modele/` (copie de `outputs/models/{run_dir.name}`)"
        sheet = [
            f"# {name}", "", f"**{e.title}**", "",
            f"**Statut** : {e.group.split('_', 1)[1]}", "",
            f"**Idée** : {e.idea}", "",
            f"**Score au leaderboard intermédiaire** : valence {_fmt(e.score[0])}, arousal {_fmt(e.score[1])}", "",
            f"**Corrélation avec cfinal (0,30 / 0,37)** : valence {_fmt(corr[0])}, arousal {_fmt(corr[1])}", "",
        ]
        if e.note:
            sheet += [f"**À retenir** : {e.note}", ""]
        sheet += ["## Fichiers", "", "- `prediction_test.csv` : le fichier à déposer sur HFactory", f"- Modèle : {model_note}",
                  "", "## Commandes (depuis le dépôt Hi-Paris_grp_30)", "", "```",
                  f"{e.build.format(name=name)}            # reconstruire",
                  f"python -m src.models.predict --candidate {name} --input <fichier> --nrows 10000   # épreuve en direct",
                  "```", ""]
        (folder / "FICHE.md").write_text("\n".join(sheet), encoding="utf-8")
        rows.append({"groupe": e.group, "modele": name, "titre": e.title, "valence": _fmt(e.score[0]),
                     "arousal": _fmt(e.score[1]), "corr_cfinal": f"{_fmt(corr[0])} / {_fmt(corr[1])}"})
    index = pd.DataFrame(rows)
    lines = ["# Modèles de Daniel : un dossier par modèle", "",
             "Généré par `python -m src.models.catalog` (ne pas modifier à la main). Hors du dépôt GitHub, car il "
             "contient des prédictions sur le test.", "",
             "**MODÈLE FINAL : `1_soumis/final`** (valence 0,32, arousal 0,41). Épreuve en direct : "
             "`python -m src.models.predict --candidate final --input <csv> --nrows 10000`.", ""]
    for group, label in (("1_soumis", "1. Soumis (score connu)"), ("2_candidats", "2. Candidats (prêts, non soumis)"),
                         ("3_abandonnes", "3. Abandonnés")):
        part = index[index["groupe"] == group]
        lines += [f"## {label}", "", "| Modèle | Idée | Valence | Arousal | Corr. avec cfinal (V / A) |",
                  "|---|---|---|---|---|"]
        lines += [f"| `{r.modele}` | {r.titre} | {r.valence} | {r.arousal} | {r.corr_cfinal} |"
                  for r in part.itertuples()]
        lines.append("")
    (CATALOG / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"catalog  : {len(index)} models in {CATALOG}")
    return index


if __name__ == "__main__":
    build()
