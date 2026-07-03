# Multilayer Perceptron — Détection du cancer du sein

Implémentation *from scratch* (uniquement `numpy`, pas de PyTorch/TensorFlow/scikit-learn pour le cœur du réseau) d'un perceptron multicouche entraîné à classifier des tumeurs comme **malignes (M)** ou **bénignes (B)** à partir de 30 caractéristiques numériques mesurées sur des noyaux cellulaires ([Breast Cancer Wisconsin dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)).

Le projet est découpé en 3 programmes indépendants, comme demandé par le sujet (`split.py` → `train.py` → `predict.py`), avec une couche `src/` qui contient toute la logique réutilisable du réseau.

## Sommaire

- [Vue d'ensemble](#vue-densemble)
- [Structure du projet](#structure-du-projet)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Le dataset](#le-dataset)
- [Concepts techniques](#concepts-techniques)
- [Optimisations et bonus implémentés](#optimisations-et-bonus-implémentés)
- [Glossaire](#glossaire)

## Vue d'ensemble

```
data.csv → split.py → data_train.csv / data_valid.csv → train.py → saved_model.npy + scaler.json + history.json
                                                                          ↓
                                                                    predict.py → métriques
```

1. **`split.py`** sépare le CSV brut en un jeu d'entraînement et un jeu de validation.
2. **`train.py`** entraîne le réseau par descente de gradient (avec choix de l'optimiseur), suit les métriques à chaque époque, applique l'early stopping si demandé, puis sauvegarde le modèle, le scaler et les courbes d'apprentissage.
3. **`predict.py`** recharge un modèle déjà entraîné et l'évalue sur un jeu de données (binary cross-entropy + accuracy/precision/recall/f1/matrice de confusion).
4. **`plot_compare.py`** superpose les courbes de plusieurs runs (`history_*.json`) pour comparer des optimiseurs ou des architectures entre eux.

## Structure du projet

```
mlp/
├── data.csv                      # dataset brut (569 échantillons, 32 colonnes)
├── split.py                      # Programme 1 : split train/valid
├── train.py                      # Programme 2 : entraînement
├── predict.py                    # Programme 3 : prédiction + évaluation
├── plot_compare.py               # bonus : comparaison de plusieurs historiques
└── src/
    ├── preprocessing.py          # chargement CSV, StandardScaler, one-hot, split
    ├── activations.py            # sigmoid, relu, softmax + dérivées
    ├── layers.py                 # DenseLayer : forward/backward d'une couche
    ├── network.py                # Network : assemble les couches, boucle fit()
    ├── losses.py                 # categorical cross-entropy (+ binary, bonus)
    ├── optimizer.py              # SGD, Momentum, Nesterov, RMSProp, Adam
    ├── metrics.py                # accuracy, precision, recall, f1, matrice de confusion
    ├── early_stopping.py         # arrêt anticipé + restauration des meilleurs poids
    ├── history.py                # historique des métriques, sérialisé en JSON
    └── visualize.py              # courbes loss/accuracy + schéma du réseau (bonus)
```

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install numpy matplotlib
```

Aucune autre dépendance : tout le calcul (forward, backward, gradients, optimiseurs) est écrit à la main avec `numpy`. `matplotlib` ne sert qu'à la visualisation.

## Utilisation

### 1. Séparer les données

```bash
python split.py --dataset data.csv --valid_ratio 0.2 --seed 42
# → data_train.csv, data_valid.csv
```

### 2. Entraîner le réseau

```bash
python train.py \
    --dataset_train data_train.csv --dataset_valid data_valid.csv \
    --layer 24 24 24 --activation sigmoid \
    --epochs 84 --batch_size 8 --learning_rate 0.0314 \
    --optimizer adam --early_stopping --patience 15 \
    --visualize_network
```

Principales options (voir `python train.py --help`) :

| Option | Rôle |
|---|---|
| `--layer` | tailles des couches cachées, ex. `24 24 24` |
| `--activation` | `sigmoid`, `relu` ou `tanh` pour les couches cachées (la sortie est toujours `softmax`) |
| `--optimizer` | `sgd`, `momentum`, `nesterov`, `rmsprop`, `adam` |
| `--early_stopping` / `--patience` | arrêt anticipé sur la validation loss |
| `--visualize_network` | sauvegarde en plus un schéma de la topologie et des poids appris |

Produit : `saved_model.npy` (topologie + poids), `scaler.json` (moyenne/écart-type pour la normalisation), `history.json` (métriques par époque), `learning_curves.png`.

### 3. Prédire et évaluer

```bash
python predict.py --dataset data_valid.csv --model saved_model.npy --scaler scaler.json
```

Affiche la binary cross-entropy ainsi que l'accuracy, la precision, le recall, le f1-score et la matrice de confusion.

### 4. Comparer plusieurs entraînements (bonus)

```bash
python plot_compare.py --histories history_adam.json history_sgd.json --out comparison.png
```

## Le dataset

`data.csv` contient 569 lignes sans en-tête :

- colonne 0 : identifiant (ignoré)
- colonne 1 : diagnostic, `M` (malin) ou `B` (bénin)
- colonnes 2 à 31 : 30 mesures numériques (rayon, texture, périmètre, aire, symétrie, etc. — moyenne, erreur type et « pire valeur » pour 10 caractéristiques de base)

C'est un problème de **classification binaire**, mais le réseau est construit pour produire 2 sorties (one-hot `[malin, bénin]`) plutôt qu'une seule sortie sigmoïde, ce qui permet d'utiliser softmax + categorical cross-entropy en sortie (voir plus bas).

## Concepts techniques

### Perceptron multicouche (MLP)

Un réseau de neurones *feedforward* organisé en couches successives entièrement connectées (*dense*). Chaque couche calcule `Z = W·A_prev + b` puis applique une fonction d'activation non-linéaire `A = f(Z)`. Sans non-linéarité, empiler des couches reviendrait à une simple régression linéaire.

### Convention de shape : exemples en colonnes

Tout le projet utilise la convention `(n_features, n_samples)` plutôt que `(n_samples, n_features)` : chaque exemple est une **colonne**, pas une ligne. Cela permet d'écrire directement `W @ A_prev + b` sans transposer à chaque couche ([layers.py](src/layers.py)).

### Forward pass (propagation avant)

Calcule la sortie du réseau couche par couche : `A₀ = X`, puis `Aₗ = f(Wₗ·Aₗ₋₁ + bₗ)` jusqu'à la couche de sortie. Chaque couche garde en cache `A_prev`, `Z` et `A` car ils sont nécessaires au calcul du gradient pendant le backward.

### Backpropagation (rétropropagation du gradient)

Applique la règle de dérivation en chaîne en partant de la sortie vers l'entrée pour calculer, pour chaque couche : le gradient de la loss par rapport aux poids (`dW`), au biais (`db`), et à l'activation de la couche précédente (`dA_prev`, transmise à la couche suivante en remontant). C'est ce gradient que l'optimiseur utilise ensuite pour mettre à jour les poids.

**Raccourci softmax + cross-entropy** ([losses.py](src/losses.py)) : dériver softmax terme à terme demande une matrice jacobienne (coûteuse). Mathématiquement, quand la couche de sortie est un softmax et la loss une cross-entropy, `dL/dZ` se simplifie en `y_pred - y_true`. Le projet exploite cette simplification : `categorical_crossentropy_grad` renvoie directement `dZ`, et `DenseLayer.backward` détecte ce cas particulier (`activation_derivative is None`) pour ne pas re-multiplier par une dérivée.

### Fonctions d'activation ([activations.py](src/activations.py))

- **Sigmoïde** `1/(1+e⁻ᶻ)` : sortie entre 0 et 1, historique mais sujette au *vanishing gradient* (gradient proche de 0 pour les grandes valeurs de `|Z|`).
- **ReLU** `max(0, Z)` : plus rapide à calculer, évite le vanishing gradient côté positif, mais peut « mourir » (neurone bloqué à 0) si les poids partent trop dans le négatif.
- **Softmax** : transforme un vecteur de scores bruts en distribution de probabilités qui somme à 1, utilisée uniquement en sortie pour la classification multi-classes. La stabilité numérique est assurée en soustrayant le max de chaque colonne avant l'exponentielle (évite l'overflow de `exp`, mathématiquement neutre car `softmax(Z) = softmax(Z - c)`).

### Fonction de perte : categorical cross-entropy

Mesure l'écart entre la distribution prédite et la distribution réelle (one-hot). Plus la probabilité assignée à la bonne classe est proche de 1, plus la loss est basse. Les prédictions sont *clippées* (`np.clip(y_pred, 1e-15, 1-1e-15)`) pour éviter `log(0)`.

### Descente de gradient stochastique par mini-batchs

Plutôt que de calculer le gradient sur tout le dataset (lent, un seul pas par époque) ou sur un seul exemple à la fois (bruité), le dataset est découpé en petits lots (*mini-batches*, `--batch_size`) mélangés aléatoirement à chaque époque. Un pas de mise à jour des poids est effectué après chaque batch, ce qui accélère la convergence tout en gardant un signal de gradient relativement stable.

### Normalisation des features (`StandardScaler`)

Les 30 features ont des échelles très différentes (ex. `area` ~ plusieurs centaines vs `smoothness` ~ 0.1). Sans normalisation, le gradient serait dominé par les features à grande échelle. Le `StandardScaler` centre-réduit chaque feature (`(x - moyenne) / écart-type`) en calculant les statistiques **uniquement sur le train set**, puis en les réappliquant telles quelles sur le validation set — sauvegarder ces statistiques (`scaler.json`) et ne jamais les recalculer sur les données de test évite toute **fuite d'information (data leakage)**.

### Initialisation des poids (He)

Une mauvaise initialisation peut faire diverger ou stagner l'apprentissage. **He uniform/normal** tire les poids initiaux dans un intervalle dont la variance dépend de `1/input_size` de la couche, ce qui maintient une variance stable des activations à travers les couches en début d'entraînement — particulièrement adapté aux activations type ReLU/sigmoïde.

## Optimisations et bonus implémentés

Le sujet de base ne demande qu'un SGD simple ; ce projet implémente en plus toute la famille classique d'optimiseurs de descente de gradient ([optimizer.py](src/optimizer.py)), en gardant `Network.fit` totalement indépendant du choix de l'optimiseur (`optimizer.update(self.layers)` est le seul point de contact) :

| Optimiseur | Principe | Avantage |
|---|---|---|
| **SGD** | `W -= lr * dW` | simple, référence |
| **Momentum** | accumule une moyenne mobile (vitesse) des gradients passés pour lisser la trajectoire | traverse les plateaux, réduit les oscillations dans les vallées étroites |
| **Nesterov** | variante du momentum qui anticipe la position future avant de calculer la correction | convergence légèrement plus précise que le momentum classique |
| **RMSProp** | divise le taux d'apprentissage par une moyenne mobile du carré des gradients par paramètre | adapte le pas à chaque poids, utile quand les gradients ont des échelles très différentes |
| **Adam** | combine momentum (moyenne des gradients) et RMSProp (moyenne des gradients au carré), avec correction de biais en début d'entraînement | généralement le plus rapide à converger, choix par défaut du projet |

Autres optimisations et fonctionnalités bonus :

- **Early stopping** ([early_stopping.py](src/early_stopping.py)) : surveille la loss de validation, arrête l'entraînement si elle ne s'améliore plus depuis `patience` époques, et restaure les poids de la meilleure époque plutôt que ceux, potentiellement sur-appris (*overfit*), de la dernière époque.
- **Historique JSON réutilisable** ([history.py](src/history.py)) : chaque run sauvegarde ses métriques par époque, ce qui permet à `plot_compare.py` de superposer plusieurs entraînements (différents optimiseurs, architectures, hyperparamètres) sur un même graphe pour les comparer objectivement.
- **Métriques d'évaluation étendues** ([metrics.py](src/metrics.py)) : au-delà de l'accuracy, le projet calcule precision, recall et f1-score avec comme classe positive « malin » — dans un contexte médical, un faux négatif (tumeur maligne classée bénigne) est bien plus coûteux qu'un faux positif, d'où l'intérêt du recall en complément de l'accuracy.
- **Visualisation de la topologie du réseau** ([visualize.py](src/visualize.py), bonus) : schéma des couches où chaque connexion est tracée avec une couleur selon le signe du poids appris et une opacité selon sa magnitude — permet de visualiser concrètement ce que le réseau a appris.
- **Choix de l'activation cachée** (`sigmoid`, `relu`, `tanh`) et de l'initialisation des poids (`heUniform`, `heNormal`, `random`), configurables en ligne de commande.

## Glossaire

- **Époque (epoch)** : un passage complet sur l'ensemble du jeu d'entraînement.
- **Batch / mini-batch** : sous-ensemble d'exemples utilisé pour un seul pas de mise à jour des poids.
- **Taux d'apprentissage (learning rate)** : facteur multipliant le gradient dans la mise à jour des poids ; trop grand → divergence, trop petit → convergence lente.
- **Overfitting (sur-apprentissage)** : le modèle apprend le bruit du train set plutôt que la tendance générale, se traduisant par une loss de validation qui remonte alors que la loss d'entraînement continue de baisser.
- **Gradient** : dérivée de la loss par rapport à un paramètre, indique la direction et l'intensité de correction à appliquer.
- **One-hot encoding** : représentation d'une classe catégorielle sous forme de vecteur binaire (ex. `M → [1, 0]`, `B → [0, 1]`).
- **Data leakage (fuite de données)** : information du jeu de test/validation qui s'infiltre involontairement dans l'entraînement (ex. normaliser avec des statistiques calculées sur tout le dataset au lieu du train set uniquement), faussant l'évaluation réelle du modèle.
