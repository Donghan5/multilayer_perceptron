"""Train the same network with Adam and with SGD, and compare the histories."""

import json

import numpy as np

from dataset import load_dataset
from model import Model
from plots import plot_curves

SEED = 42
HISTORIES_FILE = "optimizer_histories.json"
CURVES_FILE = "optimizer_comparison.png"

# SGD improves in smaller steps, so it gets more time and more patience.
SETTINGS = {
    "adam": dict(learning_rate=0.001, epochs=700, patience=5, min_delta=0.001),
    "sgd": dict(learning_rate=0.01, epochs=1000, patience=20, min_delta=1e-5),
}


def train(solver, training, validation):
    np.random.seed(SEED)    # both start from the same weights
    model = Model(hidden_layers=[32, 32, 16], solver=solver, **SETTINGS[solver])
    history = model.fit(*training, *validation)
    return {name: [float(value) for value in values] for name, values in history.items()}


def main():
    training = load_dataset("train.csv")
    validation = load_dataset("validation.csv")
    histories = {solver: train(solver, training, validation) for solver in SETTINGS}

    with open(HISTORIES_FILE, "w") as file:
        json.dump(histories, file, indent=2)
    print(f"Histories saved to {HISTORIES_FILE}")
    plot_curves({
        "Validation loss": {s: h["val_loss"] for s, h in histories.items()},
        "Validation accuracy": {s: h["val_accuracy"] for s, h in histories.items()},
    }, CURVES_FILE)


if __name__ == "__main__":
    main()
