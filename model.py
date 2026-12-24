"""Training, prediction and storage of a network."""

import numpy as np

from metrics import accuracy, cross_entropy
from network import Network
from optimizer import OPTIMIZERS


class EarlyStopping:
    """Remembers the best network and tells when it stopped getting better."""

    def __init__(self, patience, min_delta):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.best_epoch = 0
        self.epochs_without_progress = 0
        self._weights = None
        self._biases = None

    def update(self, epoch, loss, network):
        if loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            self.best_epoch = epoch
            self.epochs_without_progress = 0
            # The optimizers replace these lists, they never change them.
            self._weights = network.weights
            self._biases = network.biases
        else:
            self.epochs_without_progress += 1

    def should_stop(self):
        return self.epochs_without_progress >= self.patience

    def restore(self, network):
        if self._weights is None:
            raise RuntimeError("training diverged: the validation loss never improved")
        network.weights = self._weights
        network.biases = self._biases


class Model:
    def __init__(self, hidden_layers, learning_rate=0.001, epochs=700, batch_size=8,
                 solver="adam", activation="relu", weights_initializer="heUniform",
                 patience=10, min_delta=1e-4):
        if solver not in OPTIMIZERS:
            raise ValueError(f"unknown solver: {solver}")
        self.hidden_layers = hidden_layers
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.solver = solver
        self.activation = activation
        self.weights_initializer = weights_initializer
        self.patience = patience
        self.min_delta = min_delta
        self.network = None
        self.mean = None
        self.std = None

    def fit(self, x_train, y_train, x_val, y_val):
        """Train until the validation loss stops improving. Return the history per epoch."""
        layers = [x_train.shape[1], *self.hidden_layers, y_train.shape[1]]
        self.network = Network(layers, self.activation, self.weights_initializer)
        self.mean = x_train.mean(axis=0)
        self.std = x_train.std(axis=0) + 1e-8
        x_train = self._standardize(x_train)
        x_val = self._standardize(x_val)

        optimizer = OPTIMIZERS[self.solver](self.learning_rate)
        stopping = EarlyStopping(self.patience, self.min_delta)
        history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
        for epoch in range(1, self.epochs + 1):
            self._train_epoch(optimizer, x_train, y_train)
            self._record(history, "", x_train, y_train)
            self._record(history, "val_", x_val, y_val)
            stopping.update(epoch, history["val_loss"][-1], self.network)
            self._print_progress(epoch, history, stopping)
            if stopping.should_stop():
                print(f"\nEarly stopping at epoch {epoch}")
                break
        stopping.restore(self.network)
        print(f"Restored the best weights, from epoch {stopping.best_epoch} "
              f"(val_loss: {stopping.best_loss:.6f})")
        return history

    def _standardize(self, x):
        """Always uses the mean and deviation of the training data."""
        return (x - self.mean) / self.std

    def _train_epoch(self, optimizer, x, y):
        order = np.arange(len(x))
        np.random.shuffle(order)
        for start in range(0, len(x), self.batch_size):
            batch = order[start:start + self.batch_size]
            self.network.forward(x[batch])
            optimizer.update(self.network, *self.network.backward(y[batch]))

    def _record(self, history, prefix, x, y):
        output = self.network.forward(x)
        history[prefix + "loss"].append(cross_entropy(y, output))
        history[prefix + "accuracy"].append(accuracy(y, output))

    def _print_progress(self, epoch, history, stopping):
        values = " - ".join(f"{name}: {values[-1]:.6f}" for name, values in history.items())
        print(f"Epoch {epoch}/{self.epochs} - {values}"
              f" - patience: {stopping.epochs_without_progress}/{self.patience}")

    def predict(self, x):
        """Return the probability of each class for every row."""
        return self.network.forward(self._standardize(x))

    def save(self, path):
        """Store the topology, the weights and the standardization, without pickle."""
        arrays = {"layers": self.network.layers, "activation": self.activation,
                  "mean": self.mean, "std": self.std}
        for i, (weights, biases) in enumerate(zip(self.network.weights, self.network.biases)):
            arrays[f"W{i}"] = weights
            arrays[f"b{i}"] = biases
        np.savez(path, **arrays)
        print(f"Model saved to {path}")

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            layers = data["layers"].tolist()
            model = cls(layers[1:-1], activation=data["activation"].item())
            model.mean = data["mean"]
            model.std = data["std"]
            model.network = Network(layers, model.activation)
            model.network.weights = [data[f"W{i}"] for i in range(len(layers) - 1)]
            model.network.biases = [data[f"b{i}"] for i in range(len(layers) - 1)]
        return model
