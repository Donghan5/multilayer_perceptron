"""A fully connected network with a softmax output, trained on cross-entropy."""

import numpy as np

from functions import relu, relu_prime, sigmoid, sigmoid_prime, softmax

ACTIVATIONS = {
    "relu": (relu, relu_prime),
    "sigmoid": (sigmoid, sigmoid_prime),
}

# Bound of the uniform distribution the weights are drawn from.
INITIALIZERS = {
    "heUniform": lambda inputs, outputs: np.sqrt(6 / inputs),
    "xavierUniform": lambda inputs, outputs: np.sqrt(6 / (inputs + outputs)),
}


class Network:
    def __init__(self, layers, activation="relu", weights_initializer="heUniform"):
        """layers holds the number of neurons per layer, from input to output."""
        if activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation: {activation}")
        if weights_initializer not in INITIALIZERS:
            raise ValueError(f"unknown weights initializer: {weights_initializer}")
        self.layers = layers
        self.activation = activation
        self.weights = []
        self.biases = []
        for inputs, outputs in zip(layers, layers[1:]):
            limit = INITIALIZERS[weights_initializer](inputs, outputs)
            self.weights.append(np.random.uniform(-limit, limit, size=(inputs, outputs)))
            self.biases.append(np.zeros(outputs))
        self._sums = []         # weighted sums of each layer, before the activation
        self._outputs = []      # outputs of each layer; the first is the input

    def forward(self, x):
        """Return the class probabilities. Keeps every step for backward()."""
        activate, _ = ACTIVATIONS[self.activation]
        self._sums = []
        self._outputs = [x]
        for weights, biases in zip(self.weights, self.biases):
            self._sums.append(self._outputs[-1] @ weights + biases)
            is_last = len(self._sums) == len(self.weights)
            self._outputs.append((softmax if is_last else activate)(self._sums[-1]))
        return self._outputs[-1]

    def backward(self, y_true):
        """Return the gradients of the loss for the last forward() call.

        delta is the gradient with respect to the weighted sums of a layer. For
        softmax with cross-entropy it is simply prediction - truth.
        """
        _, derivative = ACTIVATIONS[self.activation]
        weight_gradients = [None] * len(self.weights)
        bias_gradients = [None] * len(self.biases)
        delta = (self._outputs[-1] - y_true) / len(y_true)
        for i in reversed(range(len(self.weights))):
            weight_gradients[i] = self._outputs[i].T @ delta
            bias_gradients[i] = np.sum(delta, axis=0)
            if i > 0:
                delta = (delta @ self.weights[i].T) * derivative(self._sums[i - 1])
        return weight_gradients, bias_gradients
