"""
Network : assemble des DenseLayer, et implémente la boucle d'entraînement.

Le forward, le backward et le calcul de la loss sont indépendants de
l'optimiseur choisi -- c'est optimizer.update(self.layers) qui varie entre
SGD et Adam. C'est ce découplage qui permet d'ajouter les optimiseurs bonus
sans dupliquer le reste de la classe.
"""

import numpy as np

from layers import DenseLayer
from losses import get_loss
from metrics import accuracy


def get_batches(X, y, batch_size, shuffle=True):
    # X : (n_features, n_samples), y : (n_classes, n_samples)
    n_samples = X.shape[1]
    indices = np.arange(n_samples)
    if shuffle:
        np.random.shuffle(indices)

    for start in range(0, n_samples, batch_size):
        batch_idx = indices[start:start + batch_size]
        yield X[:, batch_idx], y[:, batch_idx]


class Network:
    def __init__(self, layers):
        self.layers = layers

    @classmethod
    def create_network(cls, layer_specs):
        """layer_specs: liste de dicts, ex.
        [{"input_size": 30, "output_size": 24, "activation": "sigmoid"},
         {"input_size": 24, "output_size": 24, "activation": "sigmoid"},
         {"input_size": 24, "output_size": 2,  "activation": "softmax"}]
        """
        layers = [DenseLayer(**spec) for spec in layer_specs]
        return cls(layers)

    def forward(self, X):
        A = X
        for layer in self.layers:
            A = layer.forward(A)
        return A

    def backward(self, dZ_output):
        dA = dZ_output
        for layer in reversed(self.layers):
            dA = layer.backward(dA)

    def fit(self, X_train, y_train, X_valid, y_valid, optimizer,
            loss="categoricalCrossentropy", epochs=100, batch_size=8,
            early_stopping=None, history=None, verbose=True):

        loss_fn, loss_grad = get_loss(loss)

        for epoch in range(1, epochs + 1):
            for X_batch, y_batch in get_batches(X_train, y_train, batch_size):
                y_pred = self.forward(X_batch)
                dZ = loss_grad(y_batch, y_pred)  # raccourci softmax+crossentropy, voir losses.py
                self.backward(dZ)
                optimizer.update(self.layers)

            # métriques de fin d'époque sur l'ensemble complet (pas juste le dernier batch)
            train_pred = self.forward(X_train)
            valid_pred = self.forward(X_valid)

            train_loss = loss_fn(y_train, train_pred)
            valid_loss = loss_fn(y_valid, valid_pred)
            train_acc = accuracy(y_train, train_pred)
            valid_acc = accuracy(y_valid, valid_pred)

            if history is not None:
                history.add(loss=train_loss, val_loss=valid_loss,
                             acc=train_acc, val_acc=valid_acc)

            if verbose:
                print(f"epoch {epoch:02d}/{epochs} - loss: {train_loss:.4f} - "
                      f"val_loss: {valid_loss:.4f} - acc: {train_acc:.4f} - "
                      f"val_acc: {valid_acc:.4f}")

            if early_stopping is not None:
                should_stop = early_stopping.check(valid_loss, self, epoch)
                if should_stop:
                    if verbose:
                        print(f"> early stopping à l'époque {epoch} "
                              f"(meilleure époque: {early_stopping.best_epoch})")
                    early_stopping.restore_best(self)
                    break

    def predict(self, X):
        return self.forward(X)

    def save(self, path):
        topology = [
            {
                "input_size": layer.input_size,
                "output_size": layer.output_size,
                "activation": layer.activation_name,
            }
            for layer in self.layers
        ]
        weights = [(layer.W, layer.b) for layer in self.layers]
        payload = {"topology": topology, "weights": weights}
        np.save(path, np.array([payload], dtype=object), allow_pickle=True)

    @classmethod
    def load(cls, path):
        payload = np.load(path, allow_pickle=True)[0]
        layers = []
        for spec, (W, b) in zip(payload["topology"], payload["weights"]):
            layer = DenseLayer(**spec)
            layer.W = W
            layer.b = b
            layers.append(layer)
        return cls(layers)