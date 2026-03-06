import numpy as np


class DenseLayer:
    def __init__(self, input_size, output_size, weight_init="xavier"):
        self.input_size  = input_size
        self.output_size = output_size

        if weight_init == "xavier":
            limit   = np.sqrt(6.0 / (input_size + output_size))
            self.W  = np.random.uniform(-limit, limit, (input_size, output_size))
        elif weight_init == "random":
            self.W  = np.random.uniform(-0.5, 0.5, (input_size, output_size))
        elif weight_init == "he":
            self.W  = np.random.normal(0, np.sqrt(2.0 / input_size), (input_size, output_size))
        elif weight_init == "zeros":
            self.W  = np.zeros((input_size, output_size))
        else:
            raise ValueError(f"Unknown init: {weight_init}")

        self.b      = np.zeros((1, output_size))
        self.grad_W = None
        self.grad_b = None
        self.X      = None

    def forward(self, X):
        self.X = X
        self.Z = X @ self.W + self.b
        return self.Z

    def backward(self, dL_dZ):
        self.grad_W = self.X.T @ dL_dZ
        self.grad_b = np.sum(dL_dZ, axis=0, keepdims=True)
        return dL_dZ @ self.W.T

    def get_weights(self):
        return self.W, self.b

    def get_gradients(self):
        return self.grad_W, self.grad_b

    def set_weights(self, W, b):
        self.W = W.copy()
        self.b = b.copy()