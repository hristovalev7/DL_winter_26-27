import numpy as np

from dl_lib.activations.functional import sigmoid
from dl_lib.losses.functional import binary_cross_entropy
from dl_lib.perceptron.datasets import and_dataset
from dl_lib.perceptron.functional import (
    analytical_gradient,
    dataset_loss,
    dataset_loss_given_bias,
    numerical_gradient,
)
from dl_lib.perceptron.perceptron import Perceptron


def main():
    dataset = and_dataset()
    y = np.array([y for (_, y) in dataset])
    and_model = Perceptron(2, -1, 1, 42, True, sigmoid)
    print(f"AND gate (sigmoid) - weights:{and_model.weights}, bias:{and_model.bias}")
    a_grad_weights, a_grad_bias = analytical_gradient(
        dataset, and_model.weights, and_model.bias, activation=sigmoid, loss="bce"
    )
    weight_loss = lambda w: dataset_loss(
        dataset, y, w, and_model.bias, sigmoid, binary_cross_entropy
    )
    n_grad_weights = numerical_gradient(weight_loss, and_model.weights)
    bias_loss = lambda b: dataset_loss_given_bias(
        dataset, y, and_model.weights, sigmoid, b, binary_cross_entropy
    )
    n_grad_bias = numerical_gradient(bias_loss, np.array([and_model.bias]))[0]
    print(f"Numerical weight gradient: {n_grad_weights}")
    print(f"Analytical weight gradient: {a_grad_weights}")
    print(f"Weight gradient difference: {n_grad_weights - a_grad_weights}")
    print(f"Numerical bias gradient: {n_grad_bias:.6f}")
    print(f"Analytical bias gradient: {a_grad_bias:.6f}")
    print(f"Bias gradient difference: {(n_grad_bias - a_grad_bias):.6f}")
