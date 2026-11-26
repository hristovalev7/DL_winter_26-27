import numpy as np

from dl_lib.losses.functional import mse
from dl_lib.perceptron.functional import numerical_gradient, dataset_loss, gradient_descent_step, dataset_loss_given_bias
from dl_lib.perceptron.perceptron import Perceptron


def train(model: Perceptron, dataset, learning_rate: float, epochs: int, log_every: int = 1, loss=mse) -> list[tuple[int, float]]:
    y_true = np.array([y for (_, y) in dataset])
    weight_loss = lambda w: dataset_loss(dataset, y_true, w, model.bias, model.activation, loss)
    bias_loss = lambda b: dataset_loss_given_bias(dataset, y_true, model.weights, model.activation, b, loss)
    recorded_epochs = []
    for epoch in range(1, epochs + 1):
        bias_gradient = 0.
        if model.use_bias:
            bias_gradient = numerical_gradient(bias_loss, np.array([model.bias]))[0]
        weights_gradient = numerical_gradient(weight_loss, model.weights)
        model.weights = gradient_descent_step(model.weights, weights_gradient, learning_rate)
        if model.use_bias:
            model.bias = gradient_descent_step(model.bias, bias_gradient, learning_rate)
        if epoch % log_every == 0 or epoch == epochs:
            epoch_loss = weight_loss(model.weights)
            recorded_epochs.append((epoch, epoch_loss))
    return recorded_epochs
