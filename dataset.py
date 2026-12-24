"""Reading the breast cancer dataset: id, diagnosis (M or B), 30 features."""

import sys

import numpy as np
import pandas as pd

COLUMN_COUNT = 32
CLASSES = ["B", "M"]    # position = class number, so malignant is class 1
MALIGNANT = 1


def load_dataset(path):
    """Return the features and the one-hot encoded diagnoses. Exit if the file is unusable."""
    try:
        table = pd.read_csv(path, header=None)
        return extract_features(table), one_hot_encode(table.iloc[:, 1])
    except FileNotFoundError:
        sys.exit(f"Error: {path} not found. Run 'python split.py data.csv' to create the datasets.")
    except (OSError, ValueError) as error:
        sys.exit(f"Error: {path}: {error}")


def extract_features(table):
    if table.shape[1] != COLUMN_COUNT:
        raise ValueError(f"expected {COLUMN_COUNT} columns, got {table.shape[1]}")
    try:
        features = table.iloc[:, 2:].to_numpy(dtype=float)
    except ValueError as error:
        raise ValueError("the feature columns must be numeric") from error
    if not np.isfinite(features).all():
        raise ValueError("the feature columns contain missing or infinite values")
    return features


def one_hot_encode(labels):
    """'B' becomes [1, 0] and 'M' becomes [0, 1]."""
    labels = labels.astype(str).str.strip()
    unknown = sorted(set(labels) - set(CLASSES))
    if unknown:
        raise ValueError(f"unknown diagnoses {unknown}, expected 'B' or 'M'")
    return np.eye(len(CLASSES))[[CLASSES.index(label) for label in labels]]
