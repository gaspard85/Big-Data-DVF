# DVF — Analyse du marché immobilier français à grande échelle

Projet académique de M2 Data Science · **Big Data at Scale** · réalisé en binôme sur Databricks.

## Résumé

Ce projet exploite les données géolocalisées des **Demandes de valeurs foncières (DVF)** pour étudier le prix au m² des logements en France, construire un modèle d'estimation immobilière et évaluer l'utilité du traitement distribué. Il couvre cinq années de transactions, de juillet 2021 à juin 2026.

L'étude s'articule autour de deux questions :

- Quels facteurs, notamment géographiques et immobiliers, sont associés au prix au m² ?
- À partir de quel volume d'apprentissage les gains prédictifs deviennent-ils marginaux, et dans quelles étapes Spark apporte-t-il réellement de la valeur ?

L'objectif n'est donc pas simplement d'entraîner un modèle sur le maximum de données, mais de comparer des architectures de traitement, des stratégies d'optimisation et des tailles d'échantillons sur un cas concret.

### Résultats clés

| Indicateur | Résultat observé |
|---|---:|
| Lignes brutes ingérées | 20 065 182 |
| Mutations distinctes dans les données brutes | 7 302 732 |
| Ventes résidentielles retenues après nettoyage | 4 211 496 |
| Couverture du jeu nettoyé | 33 128 communes, 97 départements |
| Stockage Bronze / Silver | 552 Mo / 156 Mo environ |
| Réduction du temps de requête CSV gzip → Delta | ≈ ×13 sur la mesure principale |
| Gain de la jointure broadcast mesurée | ≈ ×1,67 |
| Agrégation Gold | 11 636 lignes, ≈ 362 fois moins de lignes que Silver |
| Meilleure MAE sur l'échantillon de test 2025 | 731,6 €/m² (scikit-learn, 30 % du train) |
| Prédictions distribuées sur l'ensemble du test 2025 | 813 565 |
| MAE globale / modèles régionaux sur le test complet | 736,8 / 695,0 €/m² |

Les durées sont des observations réalisées dans l'environnement du projet, et non des garanties de performances sur d'autres infrastructures.

## 1. Données et environnement

- **Source :** données publiques DVF géolocalisées, issues des informations sur les mutations immobilières.
- **Période :** juillet 2021 à juin 2026.
- **Format initial :** six fichiers CSV annuels compressés gzip, environ 609,5 Mo cumulés, 42 colonnes.
- **Environnement :** Databricks Free Edition, calcul serverless, PySpark, Spark SQL, Delta Lake et Unity Catalog.
- **Machine learning :** pandas, scikit-learn, Spark MLlib, MLflow.
- **Calcul Python distribué :** pandas UDF, Apache Arrow et `applyInPandas`.

Une ligne DVF n'est pas nécessairement une vente indépendante : une mutation peut comporter un logement, des dépendances, des parcelles et plusieurs lignes partageant la même valeur foncière. Prendre directement la valeur foncière de chaque ligne comme le prix d'un bien produirait donc des doubles comptes ou des prix au m² incohérents.

## 2. Architecture du pipeline

```mermaid
flowchart TD
    A["6 fichiers CSV.gz — 20,1 M lignes"] --> B["Bronze — Delta brut"]
    B --> C["Silver — reconstruction et filtrage des ventes"]
    C --> D["Gold — agrégats géographiques et temporels"]
    C --> E["Features ML — historiques géographiques du train"]
    E --> F["scikit-learn — modèles locaux, échantillonnage"]
    E --> G["Spark MLlib — apprentissage distribué"]
    F --> H["pandas UDF — 813 565 prédictions"]
    E --> I["applyInPandas — 14 modèles régionaux"]
    F --> J["MLflow — suivi expérimental"]
    G --> J
    I --> J
```

| Notebook d'origine | Rôle |
|---|---|
| `DVF_01_telechargement_bronze` | Ingestion, conversion Delta, benchmark CSV/Delta |
| `DVF_02_silver` | Typage, reconstruction par mutation, contrôles qualité, nettoyage |
| `DVF_03_analyse_optimisation` | Jointures, plans physiques, analyses descriptives, agrégats Gold |
| `DVF_04_modele` | Feature engineering, baselines, comparaison scikit-learn/MLlib et volumes |
| `DVF_05_python_parallele` | Inférence distribuée, modèles régionaux, comparaison sur toute l'année 2025 |

## 3. Bronze — ingestion et stockage

Les fichiers CSV gzip sont conservés dans un volume puis convertis en table Delta `dvf_bronze`. Cette couche préserve les données sources avant les règles métier. Le typage est effectué explicitement en aval.

Le stockage Delta repose sur des fichiers Parquet, qui permettent notamment l'élagage des colonnes et l'exploitation de statistiques de fichiers ; le journal transactionnel Delta ajoute la gestion des versions et des transactions.

Sur le benchmark de calcul du prix moyen (une colonne), la durée mesurée est passée de **9,81 s (CSV gzip) à 0,74 s (Delta)**, soit un facteur d'environ 13,3. Une autre exécution a donné 9,50 s contre 0,79 s. Le format physique et le plan de lecture comptent autant que la quantité de données.

## 4. Silver — du fichier brut à une vente exploitable

La table `dvf_silver` représente une vente résidentielle retenue par mutation.

### Reconstruction

- Filtrage sur la nature de mutation « Vente » et conversion des dates et variables numériques.
- Identification des maisons et appartements et détection des locaux professionnels.
- Agrégation par `id_mutation` pour identifier les logements, la valeur foncière, la surface bâtie et les pièces ; vérification de la cohérence du prix et de la disposition.
- Déduplication des informations de parcelles et agrégation des surfaces de terrain séparément.
- Jointure gauche de ces deux tables au niveau de la mutation, afin de conserver les ventes qui n'ont pas de surface de terrain renseignée.
- Calcul du prix au m² = valeur foncière / surface bâtie.

### Entonnoir de nettoyage

| Règle cumulative | Ventes restantes |
|---|---:|
| Mutations de nature Vente reconstituées | 6 797 568 |
| Un seul logement identifié | 4 380 660 |
| Une disposition et une valeur foncière cohérente | 4 354 160 |
| Aucun local professionnel associé | 4 267 558 |
| Valeur foncière ≥ 1 000 € | 4 262 724 |
| Surface bâtie entre 9 et 1 000 m² | 4 260 627 |
| Prix entre 300 et 25 000 €/m² | **4 211 496** |

Les seuils sont des choix de qualité et de périmètre, pas une définition universelle d'une transaction valide. Cette sélection exclut notamment les ventes groupées et certains biens atypiques.

La table Silver est stockée en Delta avec clustering sur la date de mutation et le département. Les agrégations et jointures impliquent potentiellement des échanges réseau (*shuffles*) ; les plans physiques permettent d'identifier ces opérations.

## 5. Gold — analyse territoriale et optimisation

Une table de dimension associe chaque département à sa région. L'enrichissement est réalisé par **broadcast join** : la petite table de correspondance est diffusée aux exécutants pour éviter de redistribuer inutilement les millions de ventes par clé de jointure.

L'expérience compare une stratégie avec redistribution et une stratégie broadcast sur une même question analytique : **1,50 s contre 0,90 s**, environ ×1,67 sur les meilleures durées observées. Les plans montrent trois échanges de partitionnement par hachage contre un ; une collecte finale subsiste. Les médianes sont approchées : l'égalité stricte des sorties n'a pas été obtenue pour cette comparaison.

La table `dvf_gold_dep_mois` agrège **toutes les lignes Silver**, sans filtre métier supplémentaire, par région, département, année, mois et type de logement :

- nombre de ventes ;
- prix médian au m², calculé par percentile approximatif.

La région sert aux analyses régionales, mais n'ajoute pas de granularité au département dont elle dépend. La table passe de 4,21 millions à **11 636 lignes**. Sur un calcul de volumes par région et année, la lecture de Gold donne les mêmes comptes que Silver avec jointure, en 0,35 s contre 0,66 s. Les comptes sont additionnables ; une médiane de médianes ne permet pas de retrouver une médiane globale exacte.

### Observations descriptives

- La géographie est fortement associée aux différences de prix : pour les appartements, la médiane observée atteint environ 10 159 €/m² à Paris contre 1 000 €/m² dans la Nièvre.
- Les petits logements tendent à afficher un prix au m² plus élevé.
- Les trajectoires de prix varient selon les territoires et les années.
- Un échantillon de 1 % des ventes Silver ne couvre qu'environ 34 % des communes observées : un petit échantillon peut sous-représenter les marchés locaux.

Ces associations sont descriptives, non causales. Les variations annuelles peuvent aussi refléter la composition des logements vendus ; 2021 et 2026 sont des années partielles.

## 6. Modélisation prédictive

### Cible et protocole temporel

Le modèle estime le **prix de vente au m² d'un logement individuel**, non le volume de transactions ni la médiane Gold d'un département. Il s'entraîne sur Silver enrichie.

Après exclusion des coordonnées absentes :

- entraînement : juillet 2021 à décembre 2024, **3 004 035 ventes** ;
- test : 2025, **813 565 ventes** ;
- comparaison du notebook 4 : échantillon fixe du test de 199 808 ventes ;
- données 2026 non utilisées dans ces évaluations.

La métrique est la MAE, erreur absolue moyenne exprimée en €/m². Une MAE de 732 €/m² correspond à un écart absolu moyen de cette amplitude, pas à une garantie d'erreur pour chaque logement.

### Feature engineering

| Variante A — caractéristiques du bien | Variante B — enrichissement géographique |
|---|---|
| Surface bâtie, nombre de pièces, surface terrain | Toutes les variables A |
| Indicateur de dépendance et maison/appartement | Médiane historique du prix au m² commune × type |
| Longitude et latitude | Médiane historique département × type |
| | Nombre de ventes historiques commune × type |

Les statistiques géographiques reposent exclusivement sur la période d'entraînement. En cas d'historique communal insuffisant (moins de cinq observations), un repli vers la médiane départementale puis globale par type est prévu. Pour une validation rigoureuse, ces agrégats devraient aussi être calculés hors observation ou de façon chronologique pour les lignes d'entraînement.

### Comparaison des tailles et des approches

| Modèle | Part du train | Observations | MAE (€/m²) | Temps mesuré (s) |
|---|---:|---:|---:|---:|
| Baseline médiane département | — | — | 1 036 | — |
| Baseline médiane commune | — | — | 801 | — |
| scikit-learn HGB, A | 0,1 % | 2 989 | 1 010,3 | 3,7 |
| scikit-learn HGB, A | 1 % | 29 975 | 838,7 | 5,1 |
| scikit-learn HGB, A | 10 % | 300 097 | 795,2 | 8,5 |
| scikit-learn HGB, A | 30 % | 900 512 | 790,0 | 15,5 |
| scikit-learn HGB, B | 0,1 % | 2 989 | 850,0 | 3,9 |
| scikit-learn HGB, B | 1 % | 29 975 | 766,3 | 3,1 |
| scikit-learn HGB, B | 10 % | 300 097 | 735,6 | 8,0 |
| scikit-learn HGB, B | 30 % | 900 512 | **731,6** | 15,8 |
| Spark MLlib GBT, A | 100 % | 3 004 035 | 922,2 | 87,7 |
| Spark MLlib GBT, B | 10 % | 300 097 | 759,2 | 19,6 |
| Spark MLlib GBT, B | 100 % | 3 004 035 | 756,3 | 91,5 |
| Spark MLlib régression linéaire, B | 100 % | 3 004 035 | 795,4 | 10,1 |

**HGB** : Histogram-based Gradient Boosting ; **GBT** : Gradient-Boosted Trees. scikit-learn travaille sur un échantillon ramené en mémoire locale ; Spark MLlib entraîne sur un DataFrame distribué. Les temps ne couvrent pas exactement les mêmes opérations (conversion pandas et fit côté scikit-learn, fit du pipeline côté MLlib). Les algorithmes et hyperparamètres ne sont pas identiques ; il ne s'agit pas d'une comparaison contrôlée des bibliothèques.

**Résultat central :** la variante B à 10 % atteint 735,6 €/m², environ 8,2 % de mieux que la baseline communale. Passer de 10 % à 30 % n'améliore alors la MAE que de 4 €/m². Toutefois, les statistiques géographiques de B ont été calculées sur les **3 millions de ventes historiques** : réduire le nombre de lignes utilisées pour le fit n'équivaut pas à ne disposer que de 10 % de l'information initiale.

## 7. Python en parallèle

Deux approches complémentaires sont mises en œuvre :

1. **Inférence distribuée.** Un modèle scikit-learn B entraîné sur 10 % des ventes historiques est utilisé au sein d'une pandas UDF. Spark répartit les données de test et exécute la prédiction par lots, avec des échanges Arrow entre JVM et Python. Résultat : **813 565 prédictions sur 2025, MAE 736,8 €/m²**, en 24,80 s pour la prédiction et l'écriture Delta.
2. **Entraînement par région.** `groupBy("region").applyInPandas(...)` permet de traiter indépendamment les groupes régionaux avec scikit-learn. Les quatorze modèles sont entraînés sur leurs historiques régionaux complets, puis évalués sur les ventes 2025 correspondantes. La MAE pondérée descend à **695,0 €/m²**, soit 41,8 €/m² de moins (5,7 %).

L'expérience met en évidence la possibilité de distribuer les données et le code Python sans obliger à utiliser MLlib pour chaque modèle. La comparaison régionale combine toutefois spécialisation géographique et utilisation de davantage de lignes d'entraînement ; elle ne permet pas d'isoler leurs contributions.

## 8. Suivi expérimental et limites

MLflow conserve les paramètres, mesures et versions de tables de référence associées aux expériences : 12 runs de comparaison du notebook 4, puis un run synthétique du notebook 5. Le projet trace les performances mais ne déploie pas de modèle en production ni ne garantit une reproductibilité complète des modèles entraînés.

Principales pistes d'amélioration :

- validation temporelle glissante, jeu final indépendant (par exemple 2026), répétition des échantillonnages ;
- agrégats historiques calculés hors observation ou dans le passé strict ;
- comparaison à budget d'entraînement égal et avec les mêmes features ;
- analyse des erreurs par territoire, type de logement, gamme de prix et niveau de couverture ;
- mesures répétées de temps, mémoire, coûts et scalabilité sur plusieurs configurations ;
- traitement des limites de qualité de DVF et intégration de variables complémentaires.

## 9. Compétences mobilisées

| Domaine | Notions appliquées |
|---|---|
| Data engineering | Ingestion, ETL, architecture médaillon, reconstruction de transactions à partir de données tabulaires, typage, agrégations, déduplication, contrôles qualité |
| Big Data | Spark DataFrames, exécution paresseuse, driver/executors, partitions, shuffles, plans physiques, broadcast join |
| Stockage | Parquet, Delta Lake, ACID, versionnement, clustering et data skipping |
| Analyse | Statistiques descriptives, médianes, segmentation géographique, représentativité d'échantillons |
| Machine learning | Régression supervisée, gradient boosting, régression linéaire, feature engineering, baselines, MAE, courbe d'apprentissage, séparation temporelle |
| Expérimentation | Comparaison mesurée de stratégies, suivi des runs MLflow, discussion des biais, limites et compromis |
| Python distribué | pandas UDF, Arrow, groupement et exécution de fonctions Python via Spark |

## 10. Reproductibilité et disponibilité du code

Ce dépôt documente une étude académique réalisée sur Databricks. Le README décrit les notebooks d'origine et leurs résultats ; il ne suppose pas que ces notebooks ou les données soient publiés avec le dépôt.

Pour reproduire le projet, il faudrait récupérer les fichiers DVF géolocalisés de la période étudiée, configurer un environnement Spark compatible avec Delta Lake, recréer les tables et chemins de stockage, installer les dépendances Python et exécuter les cinq étapes dans l'ordre. Les notebooks intègrent des conventions propres à Databricks (Unity Catalog, volumes, affichage, calcul serverless et Photon). La logique PySpark, pandas et scikit-learn est réutilisable hors Databricks, moyennant adaptation de ces éléments et des fonctionnalités Delta utilisées.

Les données brutes, identifiants de transactions détaillés et paramètres propres à l'espace de travail n'ont pas vocation à être recopiés dans un dépôt de documentation.

## Conclusion

Cette étude montre qu'il faut distinguer **volume de données à traiter** et **volume d'apprentissage effectivement nécessaire**. Dans ce cas, Spark permet de reconstruire, contrôler, enrichir et analyser des millions de transactions ; un modèle local entraîné sur un échantillon bien informé peut ensuite atteindre une précision proche du plateau observé. Le calcul distribué reste également pertinent pour l'inférence à grande échelle et les traitements indépendants par territoire.

Ce n'est pas la preuve que plus de données seront toujours utiles, ni que Spark est indispensable pour les volumes étudiés. C'est une démarche expérimentale visant à choisir un niveau de calcul proportionné à chaque étape.
