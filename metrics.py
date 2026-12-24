"""Losses and quality measures."""

import numpy as np

EPSILON = 1e-15     # keeps log() away from 0


def cross_entropy(y_true, y_pred):
    """Training loss. Both arguments have one column per class."""
    y_pred = np.clip(y_pred, EPSILON, 1 - EPSILON)
    return -np.sum(y_true * np.log(y_pred)) / len(y_true)


def binary_cross_entropy(y_true, p_positive):
    """Loss required by the subject for the evaluation. y_true holds 0 and 1."""
    p_positive = np.clip(p_positive, EPSILON, 1 - EPSILON)
    return -np.mean(y_true * np.log(p_positive) + (1 - y_true) * np.log(1 - p_positive))


def accuracy(y_true, y_pred):
    """Share of rows where the most probable class is the right one."""
    return np.mean(np.argmax(y_pred, axis=1) == np.argmax(y_true, axis=1))


def ratio(part, total):
    return part / total if total > 0 else 0.0


def classification_metrics(actual, predicted):
    """Count the four outcomes for class 1 and derive the usual ratios."""
    tp = np.sum((actual == 1) & (predicted == 1))
    tn = np.sum((actual == 0) & (predicted == 0))
    fp = np.sum((actual == 0) & (predicted == 1))
    fn = np.sum((actual == 1) & (predicted == 0))
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": ratio(2 * precision * recall, precision + recall),
        "specificity": ratio(tn, tn + fp),
    }
