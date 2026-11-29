# Estimation de la valence et de l’arousal

Le modèle apprend sur les agrégats NRC et les features contextuelles existantes. Les seules références émotionnelles sont des estimations NRC. Les prédictions restent sur l’échelle de travail [0,1].

| Réglage | Valence | Arousal |
|---|---|---|
| Pondération symétrique NRC | β = 1 | β = 2 |
| Espace initial | 28 features NRC contextuelles | 28 features M1 contextuelles et linguistiques |
| Clustering Pearson, average linkage | Coupure 0,20 | Coupure 0,40 |
| Pondération des features | Pearson absolu | Spearman absolu |
| Clipping après standardisation | Sans clipping | ±2 |
| Rétention PCA | 90 % | 99 % |
| Voisins et exposant de distance | K = 5, p = 3 | K = 3, p = 3 |
| Banque | S2, équilibrage émotionnel | R4_70, équilibrage émotionnel et par parlement |

Les recettes géométriques proviennent des lignes `V_midpoint_1` et `A_midpoint_2` de l’ancien `best_configurations.csv`. Pour la valence, la banque historique `V1` correspond à S2. Les coupures 0,20 et 0,40 appartiennent à la grille historique et sont appliquées ici avec Pearson. Le classement intra-strate utilise la concentration gaussienne. Les essais historiques couvrent 80 %, 90 %, 95 % et 99 % de variance PCA. Le pipeline indique le nombre de composantes nécessaires à 90 %, 95 % et 99 %, d’après le spectre du développement. Les scores officiels communiqués évaluent les anciens pipelines complets, avec 0,27 et 0,10 pour V1, puis 0,27 et 0,11 pour V2. Le modèle restauré n’a pas de résultat officiel.

Dans le KNN d’origine, S1 classait les discours par confiance, S2 les répartissait par bande émotionnelle et S3 ajoutait une strate par source. R4 module le plancher dans les intervalles émotionnels peu peuplés. Dans l’étude gaussienne, l’appellation S3 désignait aussi un autre coefficient, fondé sur l’erreur-type. Les diagnostics rejouent les demi-fenêtres gaussiennes 0,05, 0,10 et 0,15, ainsi que les seuils de concentration de 0,60 à 0,90 par pas de 0,10.

## Calculs

- **NRC.** Pour z = x − 0,5, on pose m = E|z|, q = E[z²] et D = 1 + βm. La moyenne pondérée vaut 0,5 + (E[z] + βE[z|z|])/D. La variance pondérée vaut (q + βE[|z|³])/D − (μw − 0,5)². L’effectif efficace vaut nD²/(1 + 2βm + β²q).
- **Bornes.** La moyenne est déterminée pour des scores tous du même côté de 0,5. Avec deux ou trois correspondances, le minimum, le maximum et la somme permettent aussi de retrouver la variance pondérée si les agrégats concordent. Lorsque les moments manquent, le pipeline utilise le milieu des intervalles calculés. Il borne le troisième moment absolu à partir du support et des deux premiers moments de |z|. Le modèle conserve aussi les moments NRC originaux.
- **Confiance.** P = 2Φ(0,10/σw) − 1 est la masse centrale sous l’hypothèse gaussienne. Une dispersion nulle observée donne P = 1. La confiance C = P × couverture × n_eff/(n_eff + 5) tient compte de la quantité d’information. Les références exigent au moins cinq tokens et privilégient P au sein des strates. L’erreur-type indicative σw/√n_eff porte sur la moyenne et suppose l’indépendance des observations.
- **Géométrie.** Après imputation médiane et StandardScaler, le clustering utilise d = 1 − |ρ_Pearson|. On conserve la feature la plus centrale de chaque groupe. Après clipping éventuel, chaque dimension est multipliée par la racine de son poids, normalisé à une moyenne de 1. La PCA est ajustée sur ces dimensions pondérées. La requête KNN utilise la distance euclidienne exacte dans la projection PCA retenue.
- **Voisins.** Les scores des références sont moyennés avec les poids a_i = C_i/(d_i + 10⁻⁸)^p. Une distance nulle donne un poids fini. La qualité Q combine proximité, confiance pondérée et homogénéité max(0, 1 − 2σ_voisins). Les vecteurs dont toutes les features retenues sont manquantes ou à leur repli documenté (0 ou 0,5) sont écartés.
- **Fusion.** Les poids C et (1 − C)Q sont normalisés. Le poids contextuel est plafonné par 0,75 × Q/(Q + 0,10) × [1 − couverture × n/(n + 5)]. Un voisinage au-delà de trois fois l’échelle de proximité est écarté. Sans NRC, le KNN seul requiert Q ≥ 0,05. Si les deux poids sont nuls, le score NRC disponible ou, à défaut, 0,5 est utilisé.

## Exécution

Depuis la racine du dépôt.

```powershell
.\.venv\Scripts\python.exe -B -m src.models.emotion_estimation all --mode DEBUG
.\.venv\Scripts\python.exe -B -m src.models.emotion_estimation fit --mode FULL
.\.venv\Scripts\python.exe -B -m src.models.emotion_estimation predict --mode FULL
.\.venv\Scripts\python.exe -B -m unittest tests.test_emotion_final
```

Le DEBUG rejoue le découpage 2718 par groupes de textes identiques, avec 8 214 discours de développement et 1 786 de validation. Toutes les transformations, banques et échelles de distance apprises proviennent du développement. Le FULL utilise 869 896 discours du train et vérifie l’ordre des 372 812 identifiants du test. Le modèle, les diagnostics et les lots reprenables sont enregistrés dans `outputs/emotion_estimation/{debug,full}/`.

La concordance DEBUG mesure la proximité avec NRC. Les agrégats seuls ne permettent pas de vérifier la normalité des scores pondérés. Le diagnostic compare les quantiles NRC d’origine à ceux d’une gaussienne ajustée à ces moments. Les extrêmes disponibles dans les banques restent déterminés par les discours observés et leur couverture NRC.
