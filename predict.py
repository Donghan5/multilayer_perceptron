"""Predict the diagnoses of a dataset with a trained model and evaluate them."""

import argparse
import sys
import zipfile

import numpy as np

from dataset import CLASSES, MALIGNANT, load_dataset
from metrics import accuracy, binary_cross_entropy, classification_metrics
from model import Model


def load_model(path):
    try:
        return Model.load(path)
    except FileNotFoundError:
        sys.exit(f"Error: {path} not found. Run 'python main.py' to train a model.")
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        sys.exit(f"Error: {path} is not a valid model.")


def print_evaluation(y_true, probabilities):
    actual = np.argmax(y_true, axis=1)
    metrics = classification_metrics(actual, np.argmax(probabilities, axis=1))
    print(f"Loss: {binary_cross_entropy(actual, probabilities[:, MALIGNANT]):.4f}")
    print(f"Accuracy: {accuracy(y_true, probabilities):.4f}")
    print(f"Precision(M): {metrics['precision']:.4f}")
    print(f"Recall(M): {metrics['recall']:.4f}")
    print(f"F1(M): {metrics['f1']:.4f}")
    print(f"Specificity(B): {metrics['specificity']:.4f}")
    print("Confusion Matrix:")
    print(f"TP: {metrics['tp']}  FP: {metrics['fp']}")
    print(f"FN: {metrics['fn']}  TN: {metrics['tn']}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data", default="validation.csv", help="data to predict")
    parser.add_argument("--model", default="model.npz", help="trained model")
    args = parser.parse_args()

    model = load_model(args.model)
    x, y_true = load_dataset(args.data)
    if x.shape[1] != model.network.layers[0]:
        sys.exit(f"Error: {args.model} was trained on a different number of features.")
    probabilities = model.predict(x)
    print_evaluation(y_true, probabilities)
    print([CLASSES[i] for i in np.argmax(probabilities, axis=1)])


if __name__ == "__main__":
    main()
