"""
Programme 2: entraîne le MLP sur le train set, valide sur le valid set,
sauvegarde le modèle final (topologie + poids), le scaler utilisé pour la
normalisation, et l'historique des métriques par époque.

Usage:
	python train.py --dataset_train data_train.csv --dataset_valid data_valid.csv \
		--layer 24 24 24 --epochs 84 --loss categoricalCrossentropy \
		--batch_size 8 --learning_rate 0.0314 --optimizer adam \
		--early_stopping --patience 15
"""

import argparse
import json
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from preprocessing import load_csv, StandardScaler, one_hot_diagnosis, to_column_major
from network import Network
from optimizer import get_optimizer
from history import History
from early_stopping import EarlyStopping
from visualize import plot_learning_curves, plot_network_architecture


def build_layer_specs(input_size, hidden_sizes, output_size, hidden_activation):
	sizes = [input_size] + hidden_sizes + [output_size]
	specs = []
	for i in range(len(sizes) - 1):
		is_output = (i == len(sizes) - 2)
		specs.append({
			"input_size": sizes[i],
			"output_size": sizes[i + 1],
			"activation": "softmax" if is_output else hidden_activation,
			"weights_initializer": "heUniform",
		})
	return specs


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--dataset_train", required=True)
	parser.add_argument("--dataset_valid", required=True)
	parser.add_argument("--layer", nargs="+", type=int, default=[24, 24],
						 help="tailles des couches cachées, ex: --layer 24 24 24")
	parser.add_argument("--activation", default="sigmoid", choices=["sigmoid", "relu", "tanh"])
	parser.add_argument("--epochs", type=int, default=84)
	parser.add_argument("--loss", default="categoricalCrossentropy")
	parser.add_argument("--batch_size", type=int, default=8)
	parser.add_argument("--learning_rate", type=float, default=0.0314)
	parser.add_argument("--optimizer", default="adam",
						 choices=["sgd", "momentum", "nesterov", "rmsprop", "adam"])
	parser.add_argument("--early_stopping", action="store_true")
	parser.add_argument("--patience", type=int, default=15)
	parser.add_argument("--seed", type=int, default=None)
	parser.add_argument("--model_out", default="saved_model.npy")
	parser.add_argument("--scaler_out", default="scaler.json")
	parser.add_argument("--history_out", default="history.json")
	parser.add_argument("--curves_out", default="learning_curves.png",
						 help="courbes loss/accuracy, affichées à la fin (exigence du sujet IV.3)")
	parser.add_argument("--show_curves", action="store_true",
						 help="ouvre une fenêtre matplotlib en plus de sauvegarder le png")
	parser.add_argument("--visualize_network", action="store_true",
						 help="bonus: sauvegarde aussi un schéma de la topologie/poids du réseau")
	parser.add_argument("--network_out", default="network_architecture.png")
	args = parser.parse_args()

	if args.seed is not None:
		import numpy as np
		np.random.seed(args.seed)

	_, diag_train, X_train_raw = load_csv(args.dataset_train)
	_, diag_valid, X_valid_raw = load_csv(args.dataset_valid)

	scaler = StandardScaler()
	X_train = to_column_major(scaler.fit_transform(X_train_raw))
	X_valid = to_column_major(scaler.transform(X_valid_raw))

	y_train = one_hot_diagnosis(diag_train)
	y_valid = one_hot_diagnosis(diag_valid)

	print(f"x_train shape : {X_train.shape}")
	print(f"x_valid shape : {X_valid.shape}")

	layer_specs = build_layer_specs(
		input_size=X_train.shape[0],
		hidden_sizes=args.layer,
		output_size=2,
		hidden_activation=args.activation,
	)
	network = Network.create_network(layer_specs)
	optimizer = get_optimizer(args.optimizer, args.learning_rate)
	history = History(name=f"{args.optimizer}_{'-'.join(map(str, args.layer))}")
	early_stopping = EarlyStopping(patience=args.patience) if args.early_stopping else None

	network.fit(
		X_train, y_train, X_valid, y_valid,
		optimizer=optimizer, loss=args.loss, epochs=args.epochs,
		batch_size=args.batch_size, early_stopping=early_stopping, history=history,
	)

	network.save(args.model_out)
	history.save(args.history_out)
	with open(args.scaler_out, "w") as f:
		json.dump({"mean": scaler.mean.tolist(), "std": scaler.std.tolist()}, f)

	print(f"> saving model '{args.model_out}' to disk...")
	print(f"> saving history '{args.history_out}' to disk...")
	plot_learning_curves(history, out_path=args.curves_out, show=args.show_curves)
	print(f"> saving learning curves '{args.curves_out}' to disk...")

	if args.visualize_network:
		plot_network_architecture(network, out_path=args.network_out)
		print(f"> saving network diagram '{args.network_out}' to disk...")


if __name__ == "__main__":
	main()