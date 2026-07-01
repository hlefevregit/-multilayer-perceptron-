"""
Chargement du dataset, split train/valid, et normalisation.
 
Le csv brut n'a pas d'en-tête: colonne 0 = id (ignoré), colonne 1 = diagnosis
(M/B), colonnes 2..31 = les 30 features numériques.
"""

import numpy as np

def load_csv(path):
	raw = np.genfromtxt(path, delimiter=',', dtype=str)
	ids = raw[:, 0]  # ids, pas utilisés
	diagnosis = raw[:, 1]  # M ou B
	features = raw[:, 2:].astype(float)  # shape (n_samples, n_features)
	return ids, diagnosis, features

def train_valid_split(features, diagnosis, valid_ratio=0.2, seed=None):
	if seed is not None:
		np.random.seed(seed)
	
	n_samples = features.shape[0]
	indices = np.random.permutation(n_samples)
	n_valid = int(n_samples * valid_ratio)

	valid_idx = indices[:n_valid]
	train_idx = indices[n_valid:]

	return (
		features[train_idx], diagnosis[train_idx],
		features[valid_idx], diagnosis[valid_idx],
	)

class StandardScaler:
	"""Standardisation (moyenne 0, écart-type 1), stats calculées sur le train
	uniquement puis réappliquées telles quelles sur le validation set, afin
	d'éviter toute fuite d'information entre les deux."""

	def __init__(self):
		self.mean = None
		self.std = None
	
	def fit(self, X):
		"""Calcule la moyenne et l'écart-type sur le train set."""
		self.mean = X.mean(axis=0)
		self.std = X.std(axis=0)
		self.std[self.std == 0] = 1.0  # éviter division par zéro pour les features constantes
		return self

	def transform(self, X):
		return (X - self.mean) / self.std

	def fit_transform(self, X):
		return self.fit(X).transform(X)

def one_hot_diagnosis(diagnosis):
	"""M -> [1, 0] (malin), B -> [0, 1] (bénin). Shape renvoyée: (2, n_samples)
	pour matcher la convention "exemples en colonnes" utilisée partout ailleurs."""

	is_malignant = (diagnosis == 'M').astype(float)
	one_hot = np.stack([is_malignant, 1 - is_malignant], axis=0)  # shape (2, n_samples)
	return one_hot


def to_column_major(X):
	"""Convertit un tableau 2D de shape (n_samples, n_features) en shape
	(n_features, n_samples), pour matcher la convention "exemples en colonnes"
	utilisée partout ailleurs."""
	return X.T
