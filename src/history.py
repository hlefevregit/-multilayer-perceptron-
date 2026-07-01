
"""
Historique des métriques, une valeur ajoutée par époque. Sauvegardé en json
pour pouvoir être rechargé plus tard, notamment par plot_compare.py qui
superpose les courbes de plusieurs runs.
"""
 
import json


class History:
	def __init__(self, name="run"):
		self.name = name
		self.data = {}

	def add(self, **metrics):
		for k, v in metrics.items():
			self.data.setdefault(k, []).append(v)

	def save(self, path):
		with open(path, "w") as f:
			json.dump({"name": self.name, "data": self.data}, f)
	
	@staticmethod
	def load(path):
		with open(path, "r") as f:
			payload = json.load(f)
		history = History(name=payload["name"])
		history.data = payload["data"]
		return history