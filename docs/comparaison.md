# Comparaison des modèles — séance 3

Recherche d'hyperparamètres par `GridSearchCV` sur le **train seulement** (60 % du fichier),
validation croisée stratifiée à 3 plis, score = PR AUC (`average_precision`).
Base de comparaison : un modèle qui devine au hasard a une PR AUC ≈ 0,117 (le taux de « oui »).

## Meilleure PR AUC (CV) par modèle et par normalisation

| Modèle | standard | robust | minmax |
|--------|---------:|-------:|-------:|
| logreg | 0.390 | 0.390 | 0.390 |
| hgb    | **0.430** | **0.430** | **0.430** |
| rf     | 0.417 | 0.417 | 0.417 |
| knn    | 0.337 | 0.317 | 0.351 |

## Meilleur réglage de chaque modèle

| Modèle | Meilleur réglage | Normalisation | PR AUC (CV) |
|--------|------------------|---------------|------------:|
| logreg | `C=1.0` | toutes (identiques) | 0.390 |
| hgb    | `learning_rate=0.05`, `max_depth=None` | toutes (identiques) | 0.430 |
| rf     | `max_depth=None`, `min_samples_leaf=5` | toutes (identiques) | 0.417 |
| knn    | `n_neighbors=100` | minmax | 0.351 |

**Meilleur modèle à ce stade : hgb** (0.430). Le choix final se fera dans MLflow, sur le coût métier
mesuré sur la validation (partie 3).

## Questions

### 1. Quel modèle la normalisation ne change-t-elle pas ? Lequel change-t-elle le plus ? Pourquoi ?

- **Les arbres (hgb et rf) ne bougent pas du tout** : mêmes scores au millième près, pour chaque réglage.
  Un arbre coupe sur des **seuils** (« `balance` < 1 200 ? »). Une normalisation garde l'ordre des
  valeurs : le seuil se déplace, mais il sépare exactement les mêmes clients.
- **knn change le plus** (de 0.317 à 0.351). Il compare des **distances** entre clients : une colonne
  aux grandes valeurs domine la distance et écrase les autres. Changer l'échelle change donc
  quels clients sont « voisins ».
- **logreg change à peine** : même meilleur score (0.390), petites différences seulement à faible `C`
  (0.372 / 0.373 / 0.368 pour `C=0.01`). Ses **poids** s'adaptent à l'échelle de chaque colonne, mais la
  régularisation pénalise la taille des poids, et cette taille dépend de l'échelle. Avec RobustScaler,
  lbfgs n'a d'ailleurs pas convergé en 1 000 itérations (`ConvergenceWarning`) à cause des grandes valeurs
  restantes.

### 2. Pourquoi knn est-il le moins bon avec RobustScaler ?

`pdays.describe()` : min = −1, **25 %, 50 % et 75 % = −1**, max = 871. Plus de 75 % des clients n'ont
jamais été contactés (`pdays = -1`), donc l'écart interquartile (Q3 − Q1) vaut **0**. RobustScaler ne peut
pas diviser par 0 : il divise par 1, c'est-à-dire qu'il **ne met pas `pdays` à l'échelle**. Ses valeurs
restent entre −1 et 871 alors que les autres colonnes tournent autour de 0 à quelques unités : `pdays`
(et `previous`, même problème) écrase la distance, et knn choisit ses voisins presque uniquement sur elle.
MinMaxScaler ramène `pdays` entre 0 et 1 : c'est la meilleure normalisation pour knn ici.

### 3. En standard, le meilleur k de knn est 100, le bord de la grille. Que faire ?

Le score monte encore au bord (0.314 → 0.332 → 0.337) : le meilleur k est peut-être **au-delà de 100**.
Il faut **élargir la grille** (par exemple 100, 150, 200, 300) et relancer la recherche, jusqu'à ce que
le meilleur k tombe à l'intérieur de la grille et non sur un bord.

### 4. Pourquoi chercher sur le train seulement, jamais sur la validation ni le test ?

Choisir des hyperparamètres, c'est apprendre quelque chose des données. Si on les choisit sur la
validation ou le test, ces jeux ne sont plus « jamais vus » : le score annoncé serait **trop optimiste**
(fuite). Chaque jeu a un rôle : le **train** apprend (y compris les hyperparamètres, par validation
croisée interne), la **validation** choisit (le modèle, le seuil), le **test** annonce le score final,
une seule fois.

## Partie 3 — Choix du modèle dans MLflow

Expérience MLflow `bank-marketing`, normalisation `standard`, un run par modèle
(meilleur réglage de la partie 1, seuil choisi sur la validation parmi 0,05 ; 0,10 ; … ; 0,50).
Tous les runs ont le même `data_md5` (`e6b0ca77…`) et `git_dirty = False` : mêmes données, code commité.

| Run | cv_pr_auc | seuil | cout_val (choix) | cout_test (annonce) | pr_auc (test) |
|-----|----------:|------:|-----------------:|--------------------:|--------------:|
| **hgb-standard**    | **0.430** | 0.10 | **28 800 €** | **28 955 €** | **0.456** |
| rf-standard     | 0.417 | 0.15 | 29 655 € | 29 890 € | 0.448 |
| logreg-standard | 0.390 | 0.10 | 32 165 € | 31 605 € | 0.407 |
| knn-standard    | 0.337 | 0.10 | 32 290 € | 33 275 € | 0.365 |

Repère : appeler les 9 042 clients de la validation coûterait 45 210 € ; n'en appeler aucun,
environ 53 000 € (≈ 1 058 souscripteurs manqués × 50 €).

### 1. Quel modèle choisissez-vous, et pourquoi ?

**hgb** (gradient boosting, `learning_rate=0.05`, `max_depth=None`, seuil 0,10) : c'est le run au
**plus petit `cout_val`** (28 800 €), soit 855 € de moins que rf et environ 3 400 € de moins que logreg
et knn sur la validation. Il est aussi le meilleur en PR AUC (CV 0.430), donc le classement par coût
confirme celui par score. Le seuil bas (0,10) s'explique par l'asymétrie des coûts : manquer un
souscripteur (50 €) coûte 10 fois plus qu'un appel (5 €), on préfère donc appeler large.
C'est ce modèle qui deviendrait `@champion` dans le registre.

### 2. Pourquoi choisir sur cout_val et pas sur cout_test ?

Le **test sert à annoncer**, pas à choisir. Si on prenait le modèle au plus petit `cout_test`, le test
aurait servi à une décision : il ne serait plus « jamais vu » et le coût annoncé serait trop optimiste
(on aurait gardé le modèle qui a eu de la chance sur ces 9 043 clients). On choisit donc sur la
validation (modèle et seuil), puis on lit `cout_test` **une seule fois** pour annoncer le coût attendu
en production : environ 29 000 € pour hgb, proche de son `cout_val`, ce qui montre que le choix
généralise bien.
