
"""
Programme 1: sépare le dataset brut en un fichier d'entraînement et un
fichier de validation. Le format de sortie est identique au format d'entrée
(id, diagnosis, 30 features), pour rester lisible et réutilisable tel quel
par train.py.
 
Usage:
	python split.py --dataset data.csv --valid_ratio 0.2 --seed 42
"""

import argparse
import numpy as np

def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--dataset", type=str, required=True, help="Chemin vers le fichier CSV brut.")
	parser .add_argument("--valid_ratio", type=float, default=0.2, help="Proportion du dataset à utiliser pour la validation.")
	parser.add_argument("--seed", type=int, default=None, help="Graine pour le générateur de nombres aléatoires (pour reproductibilité).")
	parser.add_argument("--out_train", type=str, default="data_train.csv", help="Chemin vers le fichier CSV d'entraînement à générer.")
	parser.add_argument("--out_valid", type=str, default="data_valid.csv", help="Chemin")
	args = parser.parse_args()

	if args.seed is not None:
		np.random.seed(args.seed)

	rows = np.genfromtxt(args.dataset, delimiter=',', dtype=str)
	n_samples = rows.shape[0]
	indices = np.random.permutation(n_samples)
	n_valid = int(n_samples * args.valid_ratio)

	valid_rows = rows[indices[:n_valid]]
	train_rows = rows[indices[n_valid:]]

	np.savetxt(args.out_train, train_rows, delimiter=',', fmt='%s')
	np.savetxt(args.out_valid, valid_rows, delimiter=',', fmt='%s')

	print(f"Fichier d'entraînement généré: {args.out_train} ({train_rows.shape[0]} exemples)")

if __name__ == "__main__":
	main()