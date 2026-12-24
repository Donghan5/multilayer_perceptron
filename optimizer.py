"""Rules that turn gradients into new weights and biases."""

import numpy as np


class Sgd:
    """Stochastic gradient descent: one step against the gradient."""

    def __init__(self, learning_rate):
        self.learning_rate = learning_rate

    def update(self, network, weight_gradients, bias_gradients):
        network.weights = self._step(network.weights, weight_gradients)
        network.biases = self._step(network.biases, bias_gradients)

    def _step(self, parameters, gradients):
        return [p - self.learning_rate * g for p, g in zip(parameters, gradients)]


class Adam:
    """Adaptive moment estimation.

    Keeps a running mean of the gradient (momentum) and of its square (scale)
    for every parameter, so that each one gets its own step size. Both means
    start at 0; dividing by 1 - beta^t corrects that bias.
    """

    def __init__(self, learning_rate, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.timestep = 0
        self.means = None
        self.squares = None

    def update(self, network, weight_gradients, bias_gradients):
        parameters = network.weights + network.biases
        gradients = weight_gradients + bias_gradients
        if self.means is None:
            self.means = [np.zeros_like(p) for p in parameters]
            self.squares = [np.zeros_like(p) for p in parameters]
        self.timestep += 1
        updated = [self._step(i, p, g) for i, (p, g) in enumerate(zip(parameters, gradients))]
        network.weights = updated[:len(network.weights)]
        network.biases = updated[len(network.weights):]

    def _step(self, i, parameter, gradient):
        self.means[i] = self.beta1 * self.means[i] + (1 - self.beta1) * gradient
        self.squares[i] = self.beta2 * self.squares[i] + (1 - self.beta2) * gradient ** 2
        mean = self.means[i] / (1 - self.beta1 ** self.timestep)
        square = self.squares[i] / (1 - self.beta2 ** self.timestep)
        return parameter - self.learning_rate * mean / (np.sqrt(square) + self.epsilon)


OPTIMIZERS = {"adam": Adam, "sgd": Sgd}
