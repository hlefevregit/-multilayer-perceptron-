"""
Fonctions de perte.
 
On travaille avec des labels one-hot et une sortie softmax de shape
(n_classes, n_samples) -- ici n_classes = 2 (bénin, malin).
 
categorical_crossentropy_grad renvoie directement dZ pour la couche de
sortie (et non dA), en exploitant la simplification mathématique:
 
    d(crossentropy) / dZ = y_pred - y_true
 
quand la dernière couche utilise softmax. C'est un raccourci standard qui
évite de calculer la dérivée du softmax terme à terme (qui est une matrice
jacobienne, plus coûteuse) puis de la multiplier par la dérivée de la loss.
"""

import numpy as np

EPS = 1e-15 # pour éviter log(0)

def categorical_crossentropy(y_true, y_pred):
    # y_true: shape (n_classes, n_samples)
    # y_pred: shape (n_classes, n_samples)
    # On clip y_pred pour éviter log(0)
    y_pred_clipped = np.clip(y_pred, EPS, 1 - EPS)
    n_samples = y_true.shape[1]
    loss = -np.sum(y_true * np.log(y_pred_clipped)) / n_samples
    return loss

def categorical_crossentropy_grad(y_true, y_pred):
    # raccourci softmax + crossentropy combinés, voir docstring du module
    return y_pred - y_true

def binary_correntropy(y_true, y_pred):
    # y_true, y_pred : shape (1, n_samples) ou (n_samples,)
    y_pred_clipped = np.clip(y+red, EPS, 1 - EPS)
    n_samples = y_true.shape[-1]
    loss = -np.sum(y_true * np.log(y_pred_clipped) + (1 - y_true) * np.log(1 - y_pred_clipped)) / n_samples
    return loss

LOSSES = {
    "categoricalCrossentropy": (categorical_crossentropy, categorical_crossentropy_grad),
    "binaryCorrentropy": (binary_correntropy, None),  # Pas de dérivée implémentée pour binary_correntropy
}

def get_loss(name):
    if name not in LOSSES:
        raise ValueError(f"Loss function '{name}' is not supported.")
    return LOSSES[name]