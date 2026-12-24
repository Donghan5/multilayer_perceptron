"""Train the network and save it."""

import argparse

import numpy as np

from dataset import load_dataset
from model import Model
from network import ACTIVATIONS, INITIALIZERS
from optimizer import OPTIMIZERS
from plots import plot_curves

MODEL_FILE = "model.npz"
CURVES_FILE = "learning_curve.png"


def positive_int(text):
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data", default="train.csv", help="training data")
    parser.add_argument("--val_data", default="validation.csv", help="validation data")
    parser.add_argument("--layers", type=positive_int, nargs="+", default=[32, 32, 16],
                        help="sizes of the hidden layers, at least two")
    parser.add_argument("--epochs", type=positive_int, default=700, help="maximum number of epochs")
    parser.add_argument("--batch_size", type=positive_int, default=8, help="rows per update")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="step size")
    parser.add_argument("--solver", type=str.lower, choices=OPTIMIZERS, default="adam",
                        help="optimizer")
    parser.add_argument("--activation", choices=ACTIVATIONS, default="relu",
                        help="activation of the hidden layers")
    parser.add_argument("--weights_initializer", choices=INITIALIZERS, default="heUniform",
                        help="distribution of the initial weights")
    parser.add_argument("--seed", type=int, default=42, help="seed of the random numbers")
    args = parser.parse_args()
    if len(args.layers) < 2:
        parser.error("at least two hidden layers are required")
    return args


def main():
    args = parse_args()
    x_train, y_train = load_dataset(args.data)
    x_val, y_val = load_dataset(args.val_data)
    print(f"Training on {len(x_train)} samples, validating on {len(x_val)} samples.")

    np.random.seed(args.seed)
    model = Model(
        hidden_layers=args.layers,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        batch_size=args.batch_size,
        solver=args.solver,
        activation=args.activation,
        weights_initializer=args.weights_initializer,
    )
    history = model.fit(x_train, y_train, x_val, y_val)
    model.save(MODEL_FILE)
    plot_curves({
        "Loss": {"Training": history["loss"], "Validation": history["val_loss"]},
        "Accuracy": {"Training": history["accuracy"], "Validation": history["val_accuracy"]},
    }, CURVES_FILE)


if __name__ == "__main__":
    main()
