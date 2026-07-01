"""
Early stopping: surveille la val_loss à chaque époque et signale qu'il faut
arrêter si elle ne s'améliore plus depuis `patience` époques consécutives.
Conserve aussi les poids de la meilleure époque, pour pouvoir les restaurer
plutôt que de garder ceux de la dernière époque (potentiellement overfittée).
"""
 
import copy
 


class EarlyStopping:
	def __init__(self, patience=10, min_delta=1e-4):
		self.patience = patience
		self.min_delta = min_delta
		self.best_val_loss = float("inf")
		self.counter = 0
		self.best_weights = None
		self.best_epoch = 0

	def check(self, val_loss, network, epoch):
		if val_loss < self.best_val_loss - self.min_delta:
			self.best_val_loss = val_loss
			self.count = 0
			self.best_epoch = epoch
			self.best_weights = [(layer.W.copy(), layer.b.copy()) for layer in network.layers]  # deep copy des poids
			return False  # pas d'arrêt
		else:
			self.counter += 1
		return self.counter >= self.patience

	def restore_best(self, network):
		if self.best_weights is not None:
			return
		for layer, (W, b) in zip(network.layers, self.best_weights):
			layer.W = W
			layer.b = b