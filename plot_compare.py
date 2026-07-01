"""
Trace les courbes de loss et d'accuracy d'un ou plusieurs historiques
(fichiers json produits par train.py), superposées sur un même graphe.

Usage:
    python plot_compare.py --histories history_adam.json history_sgd.json
"""

import argparse
import sys
import os

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from history import History


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--histories", nargs="+", required=True)
    parser.add_argument("--out", default="learning_curves.png")
    args = parser.parse_args()

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 5))

    for path in args.histories:
        h = History.load(path)
        epochs = range(1, len(h.data["loss"]) + 1)
        ax_loss.plot(epochs, h.data["loss"], label=f"{h.name} - train")
        ax_loss.plot(epochs, h.data["val_loss"], "--", label=f"{h.name} - valid")
        ax_acc.plot(epochs, h.data["acc"], label=f"{h.name} - train")
        ax_acc.plot(epochs, h.data["val_acc"], "--", label=f"{h.name} - valid")

    ax_loss.set_xlabel("epochs")
    ax_loss.set_ylabel("loss")
    ax_loss.set_title("Loss")
    ax_loss.legend(fontsize=8)

    ax_acc.set_xlabel("epochs")
    ax_acc.set_ylabel("accuracy")
    ax_acc.set_title("Accuracy")
    ax_acc.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(args.out, dpi=120)
    print(f"> courbes sauvegardées dans {args.out}")


if __name__ == "__main__":
    main()