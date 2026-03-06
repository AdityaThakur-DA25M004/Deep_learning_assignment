import numpy as np


class Loss:
    def forward(self, y_pred, y_true):
        raise NotImplementedError

    def backward(self, y_pred, y_true):
        raise NotImplementedError

    def get_name(self):
        raise NotImplementedError


class MSE(Loss):
    def forward(self, y_pred, y_true):
        batch_size = y_pred.shape[0]
        return np.sum((y_pred - y_true) ** 2) / batch_size

    def backward(self, y_pred, y_true):
        # Called with probs when used inside NeuralNetwork; gradient w.r.t. logits
        # is handled inline in NeuralNetwork.backward for MSE, so this path is
        # only reached if called directly with probabilities.
        n = y_pred.shape[0]
        return 2.0 * (y_pred - y_true) / n

    def get_name(self):
        return "mse"


class CrossEntropy(Loss):
    def forward(self, y_pred, y_true):
        # y_pred must be probabilities (after softmax)
        batch_size   = y_pred.shape[0]
        y_pred_clip  = np.clip(y_pred, 1e-10, 1.0)
        return -np.sum(y_true * np.log(y_pred_clip)) / batch_size

    def backward(self, y_pred, y_true):
        # Combined softmax + cross-entropy gradient: (probs - y_true) / N
        # y_pred here must be probabilities, NOT raw logits
        batch_size = y_pred.shape[0]
        return (y_pred - y_true) / batch_size

    def get_name(self):
        return "cross_entropy"


def get_loss(loss_name):
    loss_dict = {"mse": MSE, "cross_entropy": CrossEntropy}
    if loss_name not in loss_dict:
        raise ValueError(f"Unknown loss function: {loss_name}")
    return loss_dict[loss_name]()