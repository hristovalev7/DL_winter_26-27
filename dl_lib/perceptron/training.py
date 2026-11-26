import numpy as np

from dl_lib.losses.functional import mse
from dl_lib.perceptron.functional import (
    dataset_loss,
    dataset_loss_given_bias,
    gradient_descent_step,
    numerical_gradient,
)
from dl_lib.perceptron.perceptron import Perceptron


def train(
    model: Perceptron,
    dataset,
    learning_rate: float,
    epochs: int,
    log_every: int = 1,
    loss=mse,
) -> list[tuple[int, float]]:
    y_true = np.array([y for (_, y) in dataset])
    weight_loss = lambda w: dataset_loss(
        dataset, y_true, w, model.bias, model.activation, loss
    )
    bias_loss = lambda b: dataset_loss_given_bias(
        dataset, y_true, model.weights, model.activation, b, loss
    )
    recorded_epochs = []
    for epoch in range(1, epochs + 1):
        weights_gradient = numerical_gradient(weight_loss, model.weights)
        model.weights = gradient_descent_step(
            model.weights, weights_gradient, learning_rate
        )
        if model.use_bias:
            bias_gradient = numerical_gradient(bias_loss, np.array([model.bias]))
            model.bias = gradient_descent_step(
                np.array([model.bias]), bias_gradient, learning_rate
            )[0]
        if epoch % log_every == 0 or epoch == epochs:
            epoch_loss = weight_loss(model.weights)
            recorded_epochs.append((epoch, epoch_loss))
    return recorded_epochs
