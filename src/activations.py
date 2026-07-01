import numpy as np

def sigmoid(Z):
    Z = np.clip(Z, -500, 500)  # Prevent overflow
    return 1.0 / (1.0 + np.exp(-Z))

def sigmoid_derivative(Z):
    s = sigmoid(Z)
    return s * (1 - s)


def relu(Z):
    return np.maximum(0, Z)

def relu_derivative(Z):
    return (Z > 0).astype(float)


def softmax(Z):
    # Z : shape (n_classes, n_samples)
    # on soustrait le max par colonne (par exemple) pour la stabilité numérique
    # (softmax(Z) == softmax(Z - c) pour toute constante c)
    shift = Z - np.max(Z, axis=0, keepdims=True)
    exp = np.exp(shift)
    return exp / np.sum(exp, axis=0, keepdims=True)

ACTIVATIONS = {
    "sigmoid": (sigmoid, sigmoid_derivative),
    "relu": (relu, relu_derivative),
    "softmax": (softmax, None),  # Softmax derivative is handled differently
}

def get_activation(name):
    if name not in ACTIVATIONS:
        raise ValueError(f"Activation function '{name}' is not supported.")
    return ACTIVATIONS[name]