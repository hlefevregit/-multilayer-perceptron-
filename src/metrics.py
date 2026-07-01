"""
Métriques calculées à partir de prédictions one-hot ou de classes.
 
Convention: la classe positive est "malin" (index 0 dans le one-hot produit
par preprocessing.one_hot_diagnosis). C'est la classe pour laquelle un faux
négatif est le plus coûteux dans ce contexte médical, d'où l'intérêt du
recall en plus de l'accuracy.
"""
 
import numpy as np

def to_classes(one_hot_or_probs):
	"""Convertit un tableau de shape (n_classes, n_samples) en shape (n_samples,)
	contenant les indices des classes prédites (argmax par colonne)."""
	return np.argmax(one_hot_or_probs, axis=0)

def accuracy(y_true, y_pred):
	"""y_true, y_pred: shape (n_classes, n_samples)"""
	yt = to_classes(y_true)
	yp = to_classes(y_pred)
	return float(np.mean(yt == yp))

def confusion_matrix(y_true, y_pred, positive_class=0):
	"""y_true, y_pred: shape (n_classes, n_samples)"""
	yt = to_classes(y_true)
	yp = to_classes(y_pred)
	tp = int(np.sum((yt == positive_class) & (yp == positive_class)))
	fp = int(np.sum((yt != positive_class) & (yp == positive_class)))
	tn = int(np.sum((yt != positive_class) & (yp != positive_class)))
	fn = int(np.sum((yt == positive_class) & (yp != positive_class)))
	return {"TP": tp, "FP": fp, "TN": tn, "FN": fn}

def precision(y_true, y_pred, positive_class=0):
	cm = confusion_matrix(y_true, y_pred, positive_class)
	denom = cm["TP"] + cm["FP"]
	return cm["TP"] / denom if denom > 0 else 0.0

def recall(y_true, y_pred, positive_class=0):
	cm = confusion_matrix(y_true, y_pred, positive_class)
	denom = cm["TP"] + cm["FN"]
	return cm["TP"] / denom if denom > 0 else 0.0

def f1_score(y_true, y_pred, positive_class=0):
	p = precision(y_true, y_pred, positive_class)
	r = recall(y_true, y_pred, positive_class)
	denom = p + r
	return 2 * p * r / denom if denom > 0 else 0.0

def compute_all_metrics(y_true, y_pred):
	cm = confusion_matrix(y_true, y_pred, positive_class=0)
	return {
		"accuracy": accuracy(y_true, y_pred),
		"precision": precision(y_true, y_pred),
		"recall": recall(y_true, y_pred),
		"f1_score": f1_score(y_true, y_pred),
		"confusion_matrix": cm,
	}