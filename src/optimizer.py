import numpy as np

class Optimizer:
    def __init__(self, learning_rate=0.01):
        self.lr = learning_rate

    def update(self, layers):
        raise NotImplementedError("This method should be overridden by subclasses.")

class SGD(Optimizer):
    def update(self, layers):
        for layer in layers:
            layer.W -= self.lr * layer.dW
            layer.b -= self.lr * layer.db

class Momentum(Optimizer):
    def __init__(self, learning_rate, beta=0.9):
        super().__init__(learning_rate)
        self.beta = beta
        self.v = {}

    def update(self, layers):
        for layer in layers:
            vW, vb = self.v.setdefault(id(layer), (0, 0))
            vW = self.beta * vW - self.lr * layer.dW
            vb = self.beta * vb - self.lr * layer.db
            layer.W += vW
            layer.b += vb
            self.v[id(layer)] = (vW, vb)

class Adam(Optimizer):
    def __init__(self, learning_rate, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(learning_rate)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {}
        self.v = {}
        self.t = 0

    def update(self, layers):
        self.t += 1
        for layer in layers:
            mW, mb = self.m.setdefault(id(layer), (0, 0))
            vW, vb = self.v.setdefault(id(layer), (0, 0))

            mW = self.beta1 * mW + (1 - self.beta1) * layer.dW
            mb = self.beta1 * mb + (1 - self.beta1) * layer.db
            vW = self.beta2 * vW + (1 - self.beta2) * (layer.dW ** 2)
            vb = self.beta2 * vb + (1 - self.beta2) * (layer.db ** 2)

            mW_hat = mW / (1 - self.beta1 ** self.t)
            mb_hat = mb / (1 - self.beta1 ** self.t)
            vW_hat = vW / (1 - self.beta2 ** self.t)
            vb_hat = vb / (1 - self.beta2 ** self.t)

            layer.W -= self.lr * mW_hat / (np.sqrt(vW_hat) + self.eps)
            layer.b -= self.lr * mb_hat / (np.sqrt(vb_hat) + self.eps)

            self.m[id(layer)] = (mW, mb)
            self.v[id(layer)] = (vW, vb)

class Nesterov(Optimizer):
    def __init__(self, learning_rate, beta=0.9):
        super().__init__(learning_rate)
        self.beta = beta
        self.v = {}

    def update(self, layers):
        for layer in layers:
            vW, vb = self.v.setdefault(id(layer), (0, 0))
            vW_prev, vb_prev = vW, vb
            vW = self.beta * vW - self.lr * layer.dW
            vb = self.beta * vb - self.lr * layer.db
            layer.W += -self.beta * vW_prev + (1 + self.beta) * vW
            layer.b += -self.beta * vb_prev + (1 + self.beta) * vb
            self.v[id(layer)] = (vW, vb)

class RMSProp(Optimizer):
    def __init__(self, learning_rate, beta=0.9, eps=1e-8):
        super().__init__(learning_rate)
        self.beta = beta
        self.eps = eps
        self.s = {}

    def update(self, layers):
        for layer in layers:
            sW, sb = self.s.setdefault(id(layer), (0, 0))
            sW = self.beta * sW + (1 - self.beta) * (layer.dW ** 2)
            sb = self.beta * sb + (1 - self.beta) * (layer.db ** 2)
            layer.W -= self.lr * layer.dW / (np.sqrt(sW) + self.eps)
            layer.b -= self.lr * layer.db / (np.sqrt(sb) + self.eps)
            self.s[id(layer)] = (sW, sb)

OPTIMIZERS = {
    "sgd": SGD,
    "momentum": Momentum,
    "nesterov": Nesterov,
    "rmsprop": RMSProp,
    "adam": Adam,
}

def get_optimizer(name, learning_rate):
    if name not in OPTIMIZERS:
        raise ValueError(f"Optimizer '{name}' is not supported.")
    return OPTIMIZERS[name](learning_rate = learning_rate)