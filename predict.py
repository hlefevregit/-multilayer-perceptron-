"""
Programme 3: charge le modèle et le scaler entraînés, prédit sur un
dataset donné, puis évalue avec la binary cross-entropy demandée par le
sujet ainsi que les métriques bonus (accuracy, precision, recall, f1,
matrice de confusion).

Usage:
	python predict.py --dataset data_valid.csv --model saved_model.npy --scaler scaler.json
"""

import argparse
import json
import sys
import os

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from preprocessing import load_csv, one_hot_diagnosis, to_column_major
from network import Network
from metrics import compute_all_metrics

EPS = 1e-15


def binary_cross_entropy_score(y_true_malignant, p_malignant):
	p = np.clip(p_malignant, EPS, 1 - EPS)
	n = y_true_malignant.shape[0]
	return -np.sum(
		y_true_malignant * np.log(p) + (1 - y_true_malignant) * np.log(1 - p)
	) / n


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--dataset", required=True)
	parser.add_argument("--model", default="saved_model.npy")
	parser.add_argument("--scaler", default="scaler.json")
	args = parser.parse_args()

	_, diagnosis, X_raw = load_csv(args.dataset)

	with open(args.scaler) as f:
		scaler_params = json.load(f)
	mean = np.array(scaler_params["mean"])
	std = np.array(scaler_params["std"])
	X = to_column_major((X_raw - mean) / std)

	y_true = one_hot_diagnosis(diagnosis)

	network = Network.load(args.model)
	y_pred = network.predict(X)

	# index 0 = classe "malin", voir preprocessing.one_hot_diagnosis
	bce = binary_cross_entropy_score(y_true[0], y_pred[0])
	print(f"binary cross-entropy error: {bce:.4f}")

	results = compute_all_metrics(y_true, y_pred)
	print(f"accuracy  : {results['accuracy']:.4f}")
	print(f"precision : {results['precision']:.4f}")
	print(f"recall    : {results['recall']:.4f}")
	print(f"f1-score  : {results['f1_score']:.4f}")
	print(f"confusion matrix (classe positive = malin): {results['confusion_matrix']}")


if __name__ == "__main__":
	main()