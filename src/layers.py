"""
Couche dense (fully connected).
 
Convention de shape utilisée dans tout le projet: les exemples sont en
colonnes, pas en lignes. Un batch de n_samples exemples à input_size
features est donc de shape (input_size, n_samples). C'est la convention
la plus naturelle pour écrire W @ A_prev + b sans transposer partout.
"""

import numpy as np
from activations import get_activation

def _init_weights(output_size, input_size, method):
	if method == "heUniform":
		limit = np.sqrt(6.0 / input_size)
		return np.random.uniform(-limit, limit, (output_size, input_size))
	if method == "heNormal":
		std = np.sqrt(2.0 / input_size)
		return np.random.normal(0, std, (output_size, input_size))
	if method == "random":
		return np.random.rand(output_size, input_size) * 0.01
	raise ValueError(f"Unknown weight initialization method: {method}") 

class DenseLayer:
	def __init__(self, input_size, output_size, activation="sigmoid", weights_initializer="heUniform"):
		self.input_size = input_size
		self.output_size = output_size
		self.activation_name = activation
		self.activation_fn, self.activation_derivative = get_activation(activation)
		self.W = _init_weights(output_size, input_size, weights_initializer)
		self.b = np.zeros((output_size, 1))

        # caches utilisés par backward, remplis pendant forward		
		self.A_prev = None
		self.Z = None
		self.A = None

        # gradients calculés par backward, lus par l'optimiseur
		self.dW = None
		self.db = None

	def forward(self, A_prev):
		# A_prev : shape (input_size, n_samples)
		self.A_prev = A_prev
		self.Z = self.W @ A_prev + self.b  # shape (output_size, n_samples)
		self.A = self.activation_fn(self.Z)  # shape (output_size, n_samples)
		return self.A

	def backward(self, dA):
		"""
		dA : dL/dA pour cette couche, shape (output_size, n_samples).
		Cas particulier softmax: le module activations.py ne fournit pas de
		activation_deriv pour softmax. Dans ce cas, on considère que dA REÇU
		EST DEJA dZ (c'est la responsabilité de l'appelant, voir losses.py
		categorical_crossentropy_grad et network.py). On ne multiplie alors
		pas par une dérivée supplémentaire.
		"""
		n_samples = self.A_prev.shape[1]

		if self.activation_derivative is None:
			dZ = dA  # cas softmax + crossentropy combinés, dA est déjà dZ
		else:
			dZ = dA * self.activation_derivative(self.Z)  # shape (output_size, n_samples)

		self.dW = (1 / n_samples) * dZ @ self.A_prev.T  # shape (output_size, input_size)
		self.db = (1 / n_samples) * np.sum(dZ, axis=1, keepdims=True)  # shape (output_size, 1)
		dA_prev = self.W.T @ dZ  # shape (input_size, n_samples)
		return dA_prev