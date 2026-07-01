"""
Visualisation:
  - plot_learning_curves : les deux courbes exigées par le sujet (loss et
    accuracy, train + valid), affichées/sauvegardées à la fin de l'entraînement.
  - plot_network_architecture : schéma de la topologie du réseau, neurones
    reliés par des traits dont la couleur indique le signe du poids appris
    et l'opacité sa magnitude. Utile pour "voir" ce que le réseau a appris,
    et pour illustrer feedforward/backprop à l'oral.
"""

import numpy as np
import matplotlib.pyplot as plt


def plot_learning_curves(history, out_path="learning_curves.png", show=False):
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 5))
    epochs = range(1, len(history.data["loss"]) + 1)

    ax_loss.plot(epochs, history.data["loss"], label="training loss")
    ax_loss.plot(epochs, history.data["val_loss"], "--", label="validation loss")
    ax_loss.set_xlabel("epochs")
    ax_loss.set_ylabel("loss")
    ax_loss.set_title("Loss")
    ax_loss.legend()

    ax_acc.plot(epochs, history.data["acc"], label="training acc")
    ax_acc.plot(epochs, history.data["val_acc"], "--", label="validation acc")
    ax_acc.set_xlabel("epochs")
    ax_acc.set_ylabel("accuracy")
    ax_acc.set_title("Accuracy")
    ax_acc.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    if show:
        plt.show()
    plt.close(fig)
    return out_path


def plot_network_architecture(network, out_path="network_architecture.png",
                               max_neurons_per_layer=16):
    """Dessine la topologie du réseau. Les couches avec plus de
    max_neurons_per_layer neurones sont sous-échantillonnées pour rester
    lisibles (l'entrée a 30 features, les afficher toutes rendrait le
    schéma illisible)."""

    layer_sizes = [network.layers[0].input_size] + [l.output_size for l in network.layers]
    n_layers = len(layer_sizes)

    display_sizes = [min(s, max_neurons_per_layer) for s in layer_sizes]
    positions = []  # positions[layer_idx] = [(x, y, indice_original), ...]
    for li, (full, disp) in enumerate(zip(layer_sizes, display_sizes)):
        idxs = list(range(full)) if full <= disp else np.linspace(0, full - 1, disp).astype(int).tolist()
        ys = np.linspace(0, 1, len(idxs)) if len(idxs) > 1 else [0.5]
        positions.append(list(zip([li] * len(idxs), ys, idxs)))

    fig, ax = plt.subplots(figsize=(2.2 * n_layers, 6))

    for li, layer in enumerate(network.layers):
        W = layer.W  # shape (output_size, input_size)
        max_w = np.abs(W).max() if W.size else 1.0
        for (x0, y0, i0) in positions[li]:
            for (x1, y1, i1) in positions[li + 1]:
                w = W[i1, i0]
                alpha = min(abs(w) / (max_w + 1e-9), 1.0) * 0.6 + 0.05
                color = "#0F6E56" if w >= 0 else "#B23A48"
                ax.plot([x0, x1], [y0, y1], color=color, alpha=alpha, linewidth=1, zorder=1)

    for layer_positions in positions:
        for (x, y, idx) in layer_positions:
            ax.scatter(x, y, s=260, color="white", edgecolor="black", zorder=3)

    labels = ["input\n(30)"] + [f"{l.activation_name}\n({l.output_size})" for l in network.layers]
    for li, label in enumerate(labels):
        ax.text(li, 1.1, label, ha="center", fontsize=10)
        if layer_sizes[li] > max_neurons_per_layer:
            ax.text(li, -0.1, "échantillon affiché", ha="center", fontsize=7, color="gray")

    ax.set_xlim(-0.5, n_layers - 0.5)
    ax.set_ylim(-0.2, 1.25)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path