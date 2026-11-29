# Estimation de la valence et de l’arousal

- Implémenter uniquement l’étape explicitement demandée. Une inspection en
  lecture seule s’arrête au diagnostic et à la proposition.
- Préserver le travail des autres contributeurs et leurs modifications locales.
  Aucun commit, push, reset ou changement de branche sans autorisation.
- Garder les modules dans ce package et les sorties du modèle final dans
  `outputs/emotion_estimation/{debug,full}`.
  Garder les données et les artefacts de ce modèle en local.
- Lire les CSV originaux en place, sans les modifier ni les déplacer. Configurer
  les chemins avec `pathlib.Path`. Sous Windows, utiliser le venv existant et
  suivre les conventions Python du dépôt.
- Écrire des fonctions modulaires, typées et documentées. Vérifier les noms
  exacts dans les en-têtes avant de sélectionner des colonnes. Lire uniquement
  les colonnes nécessaires à chaque étape et lire par blocs lorsque pertinent.
- En mode DEBUG, utiliser les 10 000 discours du train du découpage historique
  de graine 2718. Réserver ce mode au développement et à la validation interne.
  En mode FULL, traiter l’intégralité des données autorisées pour chaque étape.
  Vérifier les décisions définitives de sélection sur le train complet.
- Conserver `id` comme clé de suivi pour train et test. Pour un fichier sans
  `id`, préserver l’ordre des lignes et distinguer tout index technique d’un
  identifiant officiel. Traiter `id`, `source`, `date` et `clean_text` comme
  des métadonnées dans la première version.
- Préserver les features nécessaires à l’analyse statistique NRC. Utiliser les
  scores lexicaux comme supervision faible et calculer des confiances distinctes
  pour la valence et l’arousal. Tenir compte de la couverture et des valeurs de
  repli du lexique. Conserver l’échelle interne NRC de 0 à 1.
- Garder les features `ctx_*` et `en_*` des recettes finales. Ne pas créer de ratios,
  produits, interactions ou autres combinaisons entre les features originales.
  La PCA est obligatoire sur les deux axes et intervient après la standardisation,
  le clustering Pearson, la sélection des représentants et la pondération.
- Conserver les zéros significatifs. Retirer les colonnes constantes de
  l’espace contextuel. Signaler les features contextuelles dont la proportion
  de zéros dépasse le seuil configurable, fixé à 95 % par défaut. Justifier
  toute exclusion. Le prétraitement conserve tous les discours du jeu traité.
- Exclure les véritables cibles et leurs dérivés des entrées, de l’ajustement,
  de la sélection des features et du réglage des paramètres. Ne pas utiliser
  de modèle d’analyse de sentiments préentraîné.
- Ajuster le nettoyage appris, la sélection des features, les poids,
  la standardisation, la PCA et les références KNN uniquement
  sur le développement autorisé. Réserver le test à l’inférence et réserver
  `x_Italia.csv` à un usage ultérieur après confirmation de son rôle. En
  validation interne, exclure les lignes validées de l’ajustement et des
  références, ainsi que les autres lignes du même discours si une clé de
  regroupement est disponible.
- Pour le futur KNN, estimer les besoins en mémoire et le coût des recherches
  sur le train complet avant de choisir une stratégie. Éviter de matérialiser
  une matrice dense de toutes les distances entre requêtes et références.
- Documenter les hypothèses et les écarts de schéma. Vérifier l’échelle
  officielle des cibles et le format de sortie avant toute conversion finale
  ou production d’un fichier de soumission.
