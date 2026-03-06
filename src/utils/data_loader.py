"""
Data Loading utilities for MNIST and Fashion-MNIST.
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    from keras.datasets import mnist, fashion_mnist
except ImportError:
    try:
        from tensorflow.keras.datasets import mnist, fashion_mnist
    except ImportError:
        mnist = None
        fashion_mnist = None


def load_data(dataset_name="mnist", val_size=0.15, random_state=42):
    print(f"Loading dataset {dataset_name}")
    if dataset_name == "mnist":
        if mnist is None:
            raise ImportError("Install tensorflow or keras: pip install tensorflow")
        (x_train, y_train), (x_test, y_test) = mnist.load_data()
    elif dataset_name == "fashion_mnist":
        if fashion_mnist is None:
            raise ImportError("Install tensorflow or keras: pip install tensorflow")
        (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
    else:
        raise ValueError("Enter valid dataset name: (mnist or fashion_mnist)")

    x_train = x_train.reshape(-1, 784).astype(np.float32) / 255.0
    x_test  = x_test.reshape(-1, 784).astype(np.float32)  / 255.0

    X_train, X_val, Y_train, Y_val = train_test_split(
        x_train, y_train, test_size=val_size,
        random_state=random_state, stratify=y_train
    )
    print(f"X_train: {X_train.shape}, X_val: {X_val.shape}, X_test: {x_test.shape}")
    return X_train, X_val, x_test, Y_train, Y_val, y_test


def one_hot(target_column, num_classes=10):
    return np.eye(num_classes)[target_column]


class DataLoader:
    def __init__(self, X, Y, batch_size=32, shuffle=True, random_state=42):
        self.X           = X
        self.Y           = Y
        self.batch_size  = batch_size
        self.shuffle     = shuffle
        self.num_samples = X.shape[0]
        self.num_batches = int(np.ceil(self.num_samples / batch_size))
        self.indices     = np.arange(self.num_samples)

    def __iter__(self):
        if self.shuffle:
            np.random.shuffle(self.indices)
        self.current_batch = 0
        return self

    def __next__(self):
        if self.current_batch >= self.num_batches:
            raise StopIteration
        start = self.current_batch * self.batch_size
        end   = min(start + self.batch_size, self.num_samples)
        idx   = self.indices[start:end]
        self.current_batch += 1
        return self.X[idx], self.Y[idx]


def get_sample_images(input, target, samples_per_class=5, num_classes=10):
    sample_images = {}
    sample_labels = {}
    for c in range(num_classes):
        idxs = np.where(target == c)[0]
        sel  = np.random.choice(idxs, size=samples_per_class, replace=False)
        sample_images[c] = input[sel].reshape(-1, 28, 28)
        sample_labels[c] = target[sel]
    return sample_images, sample_labels


def get_class_distribution(target, num_classes=10):
    distribution = {c: int(np.sum(target == c)) for c in range(num_classes)}
    total        = len(target)
    percentages  = {c: distribution[c] / total * 100 for c in range(num_classes)}
    return distribution, percentages


def standardize_data(x_train, x_val, x_test):
    scaler = StandardScaler()
    return (scaler.fit_transform(x_train),
            scaler.transform(x_val),
            scaler.transform(x_test))