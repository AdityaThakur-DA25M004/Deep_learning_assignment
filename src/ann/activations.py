import numpy as np


class Activation:
    def forward(self, Z):
        raise NotImplementedError

    def backward(self, dL_dA):
        raise NotImplementedError

    def get_name(self):
        raise NotImplementedError


class Sigmoid(Activation):
    def forward(self, Z):
        self.sigma = 1.0 / (1.0 + np.exp(-np.clip(Z, -500, 500)))
        return self.sigma

    def backward(self, dL_dA):
        return dL_dA * self.sigma * (1.0 - self.sigma)

    def get_name(self):
        return "sigmoid"


class Tanh(Activation):
    def forward(self, Z):
        self.tanh = np.tanh(Z)
        return self.tanh

    def backward(self, dL_dA):
        return dL_dA * (1.0 - self.tanh ** 2)

    def get_name(self):
        return "tanh"


class ReLu(Activation):
    def forward(self, Z):
        self.Z = Z
        return np.maximum(0, Z)

    def backward(self, dL_dA):
        return dL_dA * (self.Z > 0).astype(float)

    def get_name(self):
        return "relu"


class LeakyReLu(Activation):
    def __init__(self, alpha=0.01):
        self.alpha = alpha

    def forward(self, Z):
        self.Z = Z
        return np.where(Z > 0, Z, self.alpha * Z)

    def backward(self, dL_dA):
        return dL_dA * np.where(self.Z > 0, 1, self.alpha)

    def get_name(self):
        return "leaky_relu"


class Softmax(Activation):
    def forward(self, Z):
        Z_shifted = Z - np.max(Z, axis=1, keepdims=True)
        exp_Z     = np.exp(Z_shifted)
        self.A    = exp_Z / np.sum(exp_Z, axis=1, keepdims=True)
        return self.A

    def backward(self, dL_dA):
        batch_size = self.A.shape[0]
        dL_dZ      = np.zeros_like(self.A)
        for i in range(batch_size):
            J         = np.diagflat(self.A[i]) - np.outer(self.A[i], self.A[i])
            dL_dZ[i]  = J @ dL_dA[i]
        return dL_dZ

    def get_name(self):
        return "softmax"


def get_activation(name):
    mapping = {
        "sigmoid":    Sigmoid,
        "tanh":       Tanh,
        "relu":       ReLu,
        "leaky_relu": LeakyReLu,
        "softmax":    Softmax,
    }
    if name not in mapping:
        raise ValueError(f"Unknown activation: {name}. Choose from: {list(mapping)}")
    return mapping[name]()