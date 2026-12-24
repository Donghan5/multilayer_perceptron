"""Activation functions with their derivatives, and the softmax output."""

import numpy as np


def sigmoid(x):
    x = np.clip(x, -500, 500)
    return np.where(x >= 0, 1 / (1 + np.exp(-x)), np.exp(x) / (1 + np.exp(x)))


def sigmoid_prime(x):
    s = sigmoid(x)
    return s * (1 - s)


def relu(x):
    return np.maximum(0, x)


def relu_prime(x):
    return (x > 0).astype(int)


def softmax(x):
    """Turn each row into probabilities. Subtracting the maximum avoids overflow."""
    exps = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exps / np.sum(exps, axis=1, keepdims=True)
