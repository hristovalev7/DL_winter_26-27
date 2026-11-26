import numpy as np
from pandas.core.reshape import reshape

from dl_lib.activations.functional import sigmoid
from dl_lib.losses.functional import mse


def initialize_weights(low, high, size, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(low, high, size)


def forward(
        inputs: np.ndarray, weights: np.ndarray, bias=0.0, activation=None
) -> np.ndarray:
    if activation is not None:
        return activation(inputs @ weights + bias)
    return inputs @ weights + bias


def numerical_gradient(loss_function, parameters: np.ndarray) -> np.ndarray:
    # За 1000000 път ме спъва така че нека fail-ва loudly
    assert isinstance(parameters, np.ndarray), "parameters needs to be a numpy array!"
    assert parameters.ndim >= 1, "parameters shouldn't be a scalar"
    
    epsilon = 1e-5
    gradient = np.zeros_like(parameters)
    for i in range(parameters.size):
        plus = parameters.copy()
        minus = parameters.copy()
        plus.flat[i] = plus.flat[i] + epsilon
        minus.flat[i] = minus.flat[i] - epsilon
        gradient.flat[i] = (loss_function(plus) - loss_function(minus)) / (2 * epsilon)
    return gradient


def gradient_descent_step(
        parameters: np.ndarray | float, gradient: np.ndarray | float, rate: float
) -> np.ndarray | float:
    return parameters - rate * gradient


def analytical_gradient(
        dataset, weights: np.ndarray, bias: float = 0.0, activation=None, activation_derivative=None, loss="mse"
):
    if loss == "bce":
        return _analytical_gradient_bce(dataset, weights, bias, activation)
    else:
        return _analytical_gradient(dataset, weights, bias, activation, activation_derivative)


def _analytical_gradient(dataset, weights, bias, activation, activation_derivative):
    x = _inputs_from(dataset)
    y = np.array([pair[1] for pair in dataset])
    z = forward(x, weights, bias)
    predictions = z
    if activation is not None:
        predictions = activation(z)
    errors = (predictions - y)
    if activation_derivative is not None:
        errors = errors * activation_derivative(z)
    errors = errors.reshape(-1, 1)
    return 2 * np.mean(x * errors, axis=0), 2 * np.mean(errors)


def _analytical_gradient_bce(dataset, weights, bias, activation):
    x = _inputs_from(dataset)
    y = np.array([pair[1] for pair in dataset])
    predictions = forward(x, weights, bias, activation)
    errors = (predictions - y).reshape(-1, 1)
    return np.mean(errors * x, axis=0), np.mean(errors)


def dataset_loss(dataset, targets: np.ndarray, weights: np.ndarray, bias: float = 0., activation=None, loss=mse):
    x = _inputs_from(dataset)
    predicted_values = forward(x, weights, bias, activation)
    return loss(targets, predicted_values)


def dataset_loss_given_bias(dataset, targets: np.ndarray, weights: np.ndarray, activation, bias: np.ndarray | float, loss=mse):
    x = _inputs_from(dataset)
    predicted_values = forward(x, weights, bias, activation)
    return loss(targets, predicted_values)


def _inputs_from(dataset) -> np.ndarray:
    x = np.array([x for (x, _) in dataset])
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    return x
