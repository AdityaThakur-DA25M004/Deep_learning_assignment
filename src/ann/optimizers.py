import numpy as np


class SGD:
    def __init__(self, learning_rate=0.01, weight_decay=0.0):
        self.lr           = learning_rate
        self.weight_decay = weight_decay

    def update(self, layer):
        layer.W -= self.lr * layer.grad_W + self.lr * self.weight_decay * layer.W
        layer.b -= self.lr * layer.grad_b

    def step(self):
        pass

    def get_name(self):
        return "sgd"


class Momentum:
    def __init__(self, learning_rate=0.01, beta=0.9, weight_decay=0.0):
        self.lr           = learning_rate
        self.beta         = beta
        self.weight_decay = weight_decay
        self.velocities_W = {}
        self.velocities_b = {}

    def update(self, layer):
        lid = id(layer)
        if lid not in self.velocities_W:
            self.velocities_W[lid] = np.zeros_like(layer.W)
            self.velocities_b[lid] = np.zeros_like(layer.b)

        self.velocities_W[lid] = self.beta * self.velocities_W[lid] + (1 - self.beta) * layer.grad_W
        self.velocities_b[lid] = self.beta * self.velocities_b[lid] + (1 - self.beta) * layer.grad_b

        layer.W -= self.lr * self.velocities_W[lid] + self.lr * self.weight_decay * layer.W
        layer.b -= self.lr * self.velocities_b[lid]

    def step(self):
        pass

    def get_name(self):
        return "momentum"


class NAG:
    def __init__(self, learning_rate=0.01, beta=0.9, weight_decay=0.0):
        self.lr           = learning_rate
        self.beta         = beta
        self.weight_decay = weight_decay
        self.velocities_W = {}
        self.velocities_b = {}

    def update(self, layer):
        lid = id(layer)
        if lid not in self.velocities_W:
            self.velocities_W[lid] = np.zeros_like(layer.W)
            self.velocities_b[lid] = np.zeros_like(layer.b)

        self.velocities_W[lid] = self.beta * self.velocities_W[lid] + self.lr * layer.grad_W
        self.velocities_b[lid] = self.beta * self.velocities_b[lid] + self.lr * layer.grad_b

        layer.W -= self.velocities_W[lid] + self.lr * self.weight_decay * layer.W
        layer.b -= self.velocities_b[lid]

    def step(self):
        pass

    def get_name(self):
        return "nag"


class RMSprop:
    def __init__(self, learning_rate=0.01, beta=0.9, epsilon=1e-8, weight_decay=0.0):
        self.lr           = learning_rate
        self.beta         = beta
        self.epsilon      = epsilon
        self.weight_decay = weight_decay
        self.ms_W         = {}
        self.ms_b         = {}

    def update(self, layer):
        lid = id(layer)
        if lid not in self.ms_W:
            self.ms_W[lid] = np.zeros_like(layer.W)
            self.ms_b[lid] = np.zeros_like(layer.b)

        self.ms_W[lid] = self.beta * self.ms_W[lid] + (1 - self.beta) * layer.grad_W ** 2
        self.ms_b[lid] = self.beta * self.ms_b[lid] + (1 - self.beta) * layer.grad_b ** 2

        layer.W -= self.lr * layer.grad_W / (np.sqrt(self.ms_W[lid]) + self.epsilon) + self.lr * self.weight_decay * layer.W
        layer.b -= self.lr * layer.grad_b / (np.sqrt(self.ms_b[lid]) + self.epsilon)

    def step(self):
        pass

    def get_name(self):
        return "rmsprop"


class Adam:
    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0):
        self.lr           = learning_rate
        self.beta1        = beta1
        self.beta2        = beta2
        self.epsilon      = epsilon
        self.weight_decay = weight_decay
        self.t            = 0
        self.m_W = {}; self.v_W = {}
        self.m_b = {}; self.v_b = {}

    def step(self):
        self.t += 1

    def update(self, layer):
        lid = id(layer)
        if lid not in self.m_W:
            self.m_W[lid] = np.zeros_like(layer.W)
            self.v_W[lid] = np.zeros_like(layer.W)
            self.m_b[lid] = np.zeros_like(layer.b)
            self.v_b[lid] = np.zeros_like(layer.b)

        self.m_W[lid] = self.beta1 * self.m_W[lid] + (1 - self.beta1) * layer.grad_W
        self.m_b[lid] = self.beta1 * self.m_b[lid] + (1 - self.beta1) * layer.grad_b
        self.v_W[lid] = self.beta2 * self.v_W[lid] + (1 - self.beta2) * layer.grad_W ** 2
        self.v_b[lid] = self.beta2 * self.v_b[lid] + (1 - self.beta2) * layer.grad_b ** 2

        m_W_hat = self.m_W[lid] / (1 - self.beta1 ** self.t)
        v_W_hat = self.v_W[lid] / (1 - self.beta2 ** self.t)
        m_b_hat = self.m_b[lid] / (1 - self.beta1 ** self.t)
        v_b_hat = self.v_b[lid] / (1 - self.beta2 ** self.t)

        layer.W -= self.lr * m_W_hat / (np.sqrt(v_W_hat) + self.epsilon) + self.lr * self.weight_decay * layer.W
        layer.b -= self.lr * m_b_hat / (np.sqrt(v_b_hat) + self.epsilon)

    def get_name(self):
        return "adam"


class Nadam:
    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0):
        self.lr           = learning_rate
        self.beta1        = beta1
        self.beta2        = beta2
        self.epsilon      = epsilon
        self.weight_decay = weight_decay
        self.t            = 0
        self.m_W = {}; self.v_W = {}
        self.m_b = {}; self.v_b = {}

    def step(self):
        self.t += 1

    def update(self, layer):
        lid = id(layer)
        if lid not in self.m_W:
            self.m_W[lid] = np.zeros_like(layer.W)
            self.v_W[lid] = np.zeros_like(layer.W)
            self.m_b[lid] = np.zeros_like(layer.b)
            self.v_b[lid] = np.zeros_like(layer.b)

        self.m_W[lid] = self.beta1 * self.m_W[lid] + (1 - self.beta1) * layer.grad_W
        self.m_b[lid] = self.beta1 * self.m_b[lid] + (1 - self.beta1) * layer.grad_b
        self.v_W[lid] = self.beta2 * self.v_W[lid] + (1 - self.beta2) * layer.grad_W ** 2
        self.v_b[lid] = self.beta2 * self.v_b[lid] + (1 - self.beta2) * layer.grad_b ** 2

        m_W_hat = self.m_W[lid] / (1 - self.beta1 ** self.t)
        m_b_hat = self.m_b[lid] / (1 - self.beta1 ** self.t)
        v_W_hat = self.v_W[lid] / (1 - self.beta2 ** self.t)
        v_b_hat = self.v_b[lid] / (1 - self.beta2 ** self.t)

        # Nesterov lookahead momentum
        m_W_nest = self.beta1 * m_W_hat + (1 - self.beta1) * layer.grad_W
        m_b_nest = self.beta1 * m_b_hat + (1 - self.beta1) * layer.grad_b

        layer.W -= self.lr * m_W_nest / (np.sqrt(v_W_hat) + self.epsilon) + self.lr * self.weight_decay * layer.W
        layer.b -= self.lr * m_b_nest / (np.sqrt(v_b_hat) + self.epsilon)

    def get_name(self):
        return "nadam"


def get_optimizer(optimizer_name, learning_rate=0.01, weight_decay=0.0):
    mapping = {
        "sgd":      SGD,
        "momentum": Momentum,
        "nag":      NAG,
        "rmsprop":  RMSprop,
        "adam":     Adam,
        "nadam":    Nadam,
    }
    if optimizer_name not in mapping:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    return mapping[optimizer_name](learning_rate=learning_rate, weight_decay=weight_decay)