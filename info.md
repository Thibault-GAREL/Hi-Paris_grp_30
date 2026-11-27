# Hi!ckathon #7 · Groupe 30 · IA & Démocratie

Équipe : Daniel Bal, Noah Belz, Rayane Djoma, Thibault Garel, Joao Pedro Pereira de Almeida Tavares de Lima. Salle 13.15.

Sources de ce fichier : `Info/Reglement_Hickathon2026.pdf`, `Info/Opening_Hi!ckathon7.pdf` (slides 34 à 41 et 58 à 74), `Info/Features_dictionary_EN_FR.xlsx`, et nos échanges avec les organisateurs.

## Premier conseil des coachs : valence, arousal et lexique

- **Valence** : à quel point un texte est positif ou négatif (agréable ou désagréable). Sur l'échelle NRC, 0 est très négatif et 1 très positif.
- **Arousal** : à quel point il est intense ou activant (calme ou agité). La colère, c'est une valence basse avec un arousal haut. L'espoir, une valence haute avec un arousal haut.
- **Dominance** : le troisième axe NRC (maîtrise ou soumission). Il existe seulement en variables (`nrc_D_*`), ce n'est pas une cible.
- **Lexique** : un dictionnaire qui donne un score à chaque mot. Ici, c'est le **lexique NRC VAD** (environ 20 000 mots anglais notés par des humains sur V, A et D, entre 0 et 1). Les variables `nrc_*` et `ctx_*` viennent de la recherche de chaque mot de la version anglaise du discours dans ce lexique. C'est peu coûteux et explicable, mais aveugle au contexte (négation, ironie, sarcasme). D'où les variables `ctx_negation_scope_*` et `ctx_intensifier_scope_*`.
- **Cibles** : `valence_chunks_weighted_mean` et `arousal_chunks_weighted_mean`. Le discours est découpé en morceaux (chunks), chaque morceau reçoit un score, et la cible est la moyenne pondérée de ces scores. Voir « Vérité terrain » plus bas.

## Dates clés

| Quand | Quoi |
|---|---|
| Dim. 29 nov., **16 h** | Tous les rendus déposés sur HFactory. Leaderboard figé (prix du meilleur score). Le règlement dit 18 h, les slides disent 16 h : on vise 16 h. |
| Dim. 29 nov., 16 h à 17 h | **Évaluation du code en direct** : on lance le prétraitement puis l'inférence sur 10 000 lignes devant les coachs. Absent ou code qui ne tourne pas = disqualifié. |
| Dim. 29 nov., soir | Annonce des 12 équipes finalistes. |
| Lun. 30 nov., 18 h 30 | Cérémonie de clôture. Pitch de 3 minutes en direct pour les finalistes. Prix à 20 h. |

## Les 3 rendus (dimanche 29 nov., 16 h, sur HFactory)

### 1. Modèle data science et prédictions

**Ce qu'on dépose**

- Le code, en `.py` ou `.ipynb`, en Python uniquement, dans la section **Submissions**.
- Les prédictions sur `x_test_final.csv` (372 812 lignes), au format exact de `y_test_zero.csv` : `id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean`, dans la section **Leaderboard**.
- **10 soumissions au leaderboard au maximum** pour tout le week-end. Chaque soumission se prépare.

**Comment c'est noté**

- Le score au leaderboard, qui donne le prix du meilleur score.
- La qualité du code : il doit tourner en direct sur 10 000 lignes (`sample_x_test.csv` contient exactement ça, 10 000 lignes tirées du train). Structure claire avec fonctions ou classes, docstrings, commentaires, cellules markdown.

**Contraintes**

- **Aucun modèle pré-entraîné.** Pas de BERT, CamemBERT, sentence-transformers ni d'embeddings de LLM. Tout ce qu'on entraîne part de zéro. Les colonnes `glove_mean_*` sont des variables fournies par les organisateurs, on peut s'en servir.
- **Pas d'AutoML** : AutoGluon, H2O AutoML, auto-sklearn, FLAML et TPOT sont interdits.
- Licence open source (LGPL v3 de préférence) et cette phrase en tête de chaque fichier de code :

```text
The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
```

**Premières pistes**

- Base : gradient boosting (XGBoost) sur les 214 variables fournies, plus le parlement et l'année. Un modèle par cible, validation croisée à 5 plis stratifiée par parlement.
- Recalculer les familles TF-IDF manquantes (n-grammes de mots et de caractères) à partir de `clean_text`, entraîner une Ridge dessus, puis empiler avec le boosting.
- Train et test partagent les mêmes séances (même date, même parlement). Des agrégats par séance, calculés hors pli, peuvent donner du contexte aux discours très courts.
- Les valeurs SHAP du boosting donnent l'explicabilité presque gratuitement (piste 3, prix de l'excellence scientifique).

### 2. Papier scientifique (2 pages) et White Book (1 page)

Deux PDF séparés. **Dépasser le nombre de pages = disqualification.** Les visualisations sont bienvenues.

**Papier scientifique, 2 pages, sections I, III et IV**

- **I. Vue d'ensemble** : le problème (quel enjeu, pourquoi c'est critique), notre projet et notre solution, notre équipe.
- **III. Démarche scientifique** : socle technique (prétraitement, modèle). Comment on l'a rendu sobre, robuste et équitable.
- **IV. Résultats et potentiel**
  - Répondre au défi par des conclusions concrètes (évolution de l'émotionnalité, différences entre parlements, facteurs explicatifs, interruptions, événements).
  - Preuves chiffrées, comparaisons utiles, et **au moins une visualisation** qui répond à la question de recherche.
  - Interprétation : qu'est-ce qui explique les tendances, et tiennent-elles une fois le contexte et la méthode contrôlés ?
  - Limites de nos conclusions, et quelles analyses ou données en plus aideraient.

**White Book, 1 page, section II (impact sociétal et cas d'usage)**

- Problème et défi : quel enjeu on traite et pourquoi il compte.
- Résultats clés : tendances, différences ou relations, appuyées par des mesures.
- Valeur sociétale : ce que ça nous apprend sur le discours parlementaire, l'émotion en politique ou la démocratie.
- Cas d'usage réel : qui pourrait s'en servir (chercheurs, médias, institutions, citoyens), pour quoi et comment.
- Message clé : la conclusion ou la recommandation la plus importante, fondée sur les preuves.

Le règlement demande aussi que ce dossier couvre la méthodologie, ses **limites (surtout les biais)**, l'organisation de l'équipe et la démarche de valorisation.

### 3. Plateforme web

- Une simple page de présentation suffit (page github.io, application web, maquette cliquable Figma, ou fichier `.html`).
- Objectif : rendre nos résultats clés **faciles à explorer pour le grand public** (exemple des organisateurs : une carte interactive des thèmes par année).
- Le lien se dépose dans le même formulaire HFactory. Il doit rester en ligne au moins jusqu'à la fin des délibérations (lun. 30 nov. au soir).
- C'est la base du prix de l'innovation, et on peut la montrer pendant le pitch.

### Après la date limite, finalistes seulement : le pitch

- 3 minutes au maximum, en direct, lundi 30 nov. à 18 h 30.
- Le règlement décrit aussi une vidéo enregistrée (2 min 30 à 3 min, une seule prise sans montage, orateurs visibles à l'écran). Les slides ne la citent pas dans les rendus de dimanche. À confirmer avec les organisateurs.

## Règles qui disqualifient toute l'équipe

- **Outils d'IA** (précision des organisateurs, 27 nov.) : un abonnement ou une API d'IA payante ne doit **jamais répondre à notre place ni analyser directement les données** (par exemple faire noter les discours un par un par un LLM). On peut s'en servir pour **nous aider à écrire le code** de notre propre modèle. Le but est de construire une IA à nous.
- **GPU** : les GPU personnels sont interdits. Le GPU gratuit de **Kaggle** (offre gratuite) est autorisé, comme les ressources HFactory.
- **Pas de scraping**, pas de modèle pré-entraîné, pas d'AutoML.
- **Jeu de données** : utilisé seulement pour le concours, jamais partagé, supprimé à la fin. Sur Kaggle, uniquement en dataset **privé**, supprimé après le concours. Pas de ré-identification, pas de croisement avec d'autres données personnelles, et jamais de tentative pour reconstituer les cibles du test à partir de sources publiques.
- **Ne jamais attribuer d'intentions, d'opinions ou de comportements à une personne nommée** à partir des résultats d'un modèle. Sur la plateforme et dans le White Book, on agrège par parlement, thème et année. On ne classe jamais les parlementaires.
- Le plagiat (toutes les parties concernées) et une salle sale à la fin sont aussi sanctionnés.

## Vérité terrain (les cibles) : ce qu'on sait

- **Pas de `y_train`** : ni dans `Info/`, ni sur le Google Drive des organisateurs (vérifié le 27 nov.).
- **Réponse des organisateurs (27 nov.)** : avec les données de base, on peut retrouver valence, arousal et lexique. Les variables `nrc_V_mean` et `nrc_A_mean` sont déjà la valence et l'arousal du lexique NRC, calculés sur tout le discours.
- **Recherche web** : le nom `valence_chunks_weighted_mean` n'apparaît nulle part en ligne. L'étude dont vient le sujet (« La fièvre parlementaire », Algan, Subtil et Renault, Cepremap 2025) classe les émotions avec GPT-4o-mini. Les cibles pourraient donc venir d'un modèle et pas du lexique. **C'est une hypothèse, pas une info des organisateurs.**
- **Plan**
  1. Obtenir l'accès HFactory (obligatoire pour déposer quoi que ce soit).
  2. Demander la métrique du leaderboard et l'échelle des cibles.
  3. Première soumission « sonde » : `nrc_V_mean` et `nrc_A_mean` tels quels (1 soumission sur 10). Si le score est presque parfait, les cibles viennent du lexique. Sinon, elles viennent d'un modèle et il faut un `y_train`.
  4. S'il n'y a vraiment pas de `y_train` : pseudo-cibles tirées du lexique, puis un modèle à nous, entraîné de zéro sur le texte, qui corrige les défauts du lexique (négation, contexte, langue d'origine).

## Notre sujet : comparer les parlements face à l'IA générative (pistes 2 et 5)

**Question** : le vocabulaire typique des LLM progresse-t-il dans les parlements depuis ChatGPT (30 nov. 2022), où le plus vite, et ces discours sont-ils moins émotionnels ?

**Données utilisables** : US Congress (jusqu'à 2024), Assemblée (jusqu'à 2024), Sénat (jusqu'à juin 2026). Les Communes s'arrêtent en 2019 et l'Italie en septembre 2022, donc avant ChatGPT : elles servent seulement de période de référence.

**Premiers chiffres** (script de vérification du 27 nov., train et test réunis, occurrences par million de mots, à refaire proprement dans le code du projet) :

| Parlement | Mot | Avant (2019 à 2022) | 2023 | 2024 |
|---|---|---|---|---|
| US Congress | testament | 39 à 68 | 88 | **203** |
| US Congress | crucial | 59 à 74 | 81 | **195** |
| US Congress | pivotal | 8 à 26 | 25 | **48** |
| US Congress | navigate | 15 à 31 | 24 | **56** |
| US Congress | critical | 335 à 403 | 391 | 414 |
| Assemblée | crucial(e)(s) | 18 à 25 | 34 | **56** |

- **« critical » est un mauvais marqueur** : il monte régulièrement depuis 2012 (261 en 2012) et il est gonflé par des sujets politiques (« critical race theory », « critical minerals », « critical infrastructure »). « testament », « crucial » et « pivotal » font un vrai saut en 2024.
- **Sénat** : « crucial » monte dès 2021, donc avant ChatGPT. À creuser avant de conclure.
- Volume : environ 5 000 à 6 000 discours par an pour le Congrès dans nos fichiers (0,6 million de mots), assez pour des courbes annuelles, juste pour des courbes mensuelles.

**Méthode recommandée**

- **« Excess vocabulary »** (Kobak et al., 2025) : on compare la fréquence observée à la tendance d'avant 2022 prolongée. L'écart est la part attribuable aux LLM.
- **Contrôles** : des mots placebo (fréquents mais neutres), un faux point de rupture en 2019 (il ne doit rien montrer), et le retrait des expressions thématiques comme « critical race theory ».
- **Vagues par modèle** : on annote les sorties sur la courbe (ChatGPT nov. 2022, GPT-4 mars 2023, Claude 3 mars 2024, GPT-4o mai 2024). Attribuer un mot à un modèle précis demande des mots signature publiés. Sans ça, on parle de « vocabulaire LLM » en général.
- **Lien avec les cibles** : comparer la valence et l'arousal des discours avec et sans vocabulaire LLM. Ça relie le leaderboard à la question de société.
- **Plateforme web** : une courbe interactive par mot et par parlement, avec les dates de sortie des modèles.

**Références**

- [La fièvre parlementaire (Cepremap, 2025)](https://cepremap.fr/depot/2025/01/2025-01-Fievre-Parlementaire.pdf) et [la critique de sa méthode par Next](https://next.ink/165896/emotions-a-lassemblee-nationale-est-ce-vraiment-la-faute-des-reseaux-sociaux/)
- [Yakura et al. 2024, le vocabulaire de ChatGPT gagne la langue parlée](https://arxiv.org/pdf/2409.01754v3)
- [Juzek et Ward, COLING 2025, pourquoi ChatGPT dit « delve »](https://aclanthology.org/2025.coling-main.426)
- [Hausse des expressions typiques de ChatGPT chez les députés britanniques](https://www.yahoo.com/news/articles/chatgpt-triggers-surge-mps-using-132959577.html)

## Ce qu'on a

| Fichier | Lignes | Contenu |
|---|---|---|
| `x_train_final.csv` | 869 896 | ids 0 à 869 895, 217 474 discours par parlement |
| `x_test_final.csv` | 372 812 | ids 869 896 à 1 242 707, 93 203 par parlement |
| `y_test_zero.csv` | 372 812 | modèle de soumission (que des zéros) |
| `sample_x_test.csv` / `.xlsx` | 10 000 | lignes tirées du train, pour l'évaluation du code |
| `x_Italia.csv` | 438 394 | parlement italien de 2006 à 2022, sans id, sans source, sans cible |
| `Features_dictionary_EN_FR.xlsx` | 342 | définition de chaque variable |
| `dictionnaire_thematiques_parlement.xlsx` | 10 thèmes | environ 50 termes par thème, en FR, EN et IT |

- **Parlements** : `assemblee` (2007 à 2024), `senat` (1996 à 2026), `uk_commons` (1988 à 2019), `us_congress` (1994 à 2024).
- **Découpage aléatoire** : train et test couvrent les mêmes dates et les mêmes séances, équilibrés par parlement.
- **Discours très courts** : médiane de 12 mots au Sénat, 15 à l'Assemblée, 34 au Congrès, 68 aux Communes.
- **214 variables présentes** : A surface (29), B lexique NRC (32), D GloVe (50), F marqueurs dans la langue d'origine (37), G marqueurs en anglais (38), H lexique en contexte (28).
- **E (SVD du TF-IDF de mots) et I (SVD du TF-IDF de caractères)** sont dans le dictionnaire mais pas dans les CSV. On peut les recalculer à partir de `clean_text`.
- B, D, G et H ont été calculées sur une traduction anglaise qu'on n'a pas. On a seulement `clean_text` dans la langue d'origine.

## Les 5 pistes et les 6 prix

1. **Où l'émotionnalité monte-t-elle ?** Sur quels thèmes, au-delà de ce que le thème explique seul ? (10 thèmes et le jeu Vox Populi)
2. **Comparer les parlements** : différences d'émotionnalité, facteurs de contexte et de vocabulaire.
3. **Émotionnalité robuste et explicable** : qu'est-ce qui pilote vraiment l'évolution du discours ?
4. **Émotion et théâtralité** : les discours les plus chargés déclenchent-ils plus d'interruptions et d'exclamations ?
5. **Parlements et IA générative** : l'IA générative a-t-elle eu un effet, et comment détecter un discours écrit par une IA ?

**Six prix** (un seul par équipe) : meilleur pitch, excellence scientifique, meilleur score, innovation, prix du public, **prix international** (meilleures comparaisons entre parlements).

## Encore manquant (à demander sur Discord ou à un t-shirt bleu)

- [ ] **Accès HFactory** ([hfactory.io](https://hfactory.io/)) : invitation pas reçue. **Bloquant pour tous les rendus.**
- [ ] **`y_train`**, ou confirmation qu'il n'y en a pas. **Bloquant pour le rendu 1.**
- [ ] La **métrique du leaderboard**, et si elle note la valence seule ou valence et arousal (les slides disent valence, le modèle de fichier a les deux).
- [ ] L'**échelle des cibles** et leur calcul : qui ou quoi note les morceaux, taille des morceaux, poids.
- [ ] Le **jeu Vox Populi** (piste 1) et les données **allemandes** annoncées slide 34.
- [ ] Les ressources HFactory : guide étudiant, guide HFactory, notebook de chargement des données.
- [ ] La vidéo est-elle obligatoire, ou seulement le pitch en direct des finalistes ?
