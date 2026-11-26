import numpy as np

from dl_lib.losses.functional import binary_cross_entropy
from dl_lib.perceptron.datasets import xor_dataset
from dl_lib.perceptron.functional import gradient_descent_step, numerical_gradient
from dl_lib.perceptron.xor import Xor, forward


def main():
    dataset = xor_dataset()
    true_labels = np.array([y for (_, y) in dataset])
    learning_rate = 0.5
    epochs = 10_000
    log_every = 2_000
    train(dataset, true_labels, 42, epochs, learning_rate, log_every)
    print()
    train(dataset, true_labels, 1, epochs, learning_rate, log_every)


def train(dataset, true_labels, seed, epochs, learning_rate, log_every):
    print(f"seed={seed}")
    model = Xor(-1, 1, seed)
    x0 = np.array([x[0] for (x, _) in dataset])
    x1 = np.array([x[1] for (x, _) in dataset])

    hidden_weight_loss_function = lambda w: hidden_weight_loss(
        model, x0, x1, true_labels, w
    )
    hidden_bias_loss_function = lambda b: hidden_bias_loss(
        model, x0, x1, true_labels, b
    )
    output_weight_loss_function = lambda w: output_weight_loss(
        model, x0, x1, true_labels, w
    )
    output_bias_loss_function = lambda b: output_bias_loss(
        model, x0, x1, true_labels, b
    )

    for epoch in range(1, epochs + 1):
        hidden_weight_gradient = numerical_gradient(
            hidden_weight_loss_function, model.hidden_weights
        )
        hidden_bias_gradient = numerical_gradient(
            hidden_bias_loss_function, model.hidden_bias
        )
        output_weight_gradient = numerical_gradient(
            output_weight_loss_function, model.output_weights
        )
        output_bias_gradient = numerical_gradient(
            output_bias_loss_function, np.array([model.output_bias])
        )

        model.hidden_weights = gradient_descent_step(
            model.hidden_weights, hidden_weight_gradient, learning_rate
        )
        model.hidden_bias = gradient_descent_step(
            model.hidden_bias, hidden_bias_gradient, learning_rate
        )
        model.output_weights = gradient_descent_step(
            model.output_weights, output_weight_gradient, learning_rate
        )
        model.output_bias = gradient_descent_step(
            model.output_bias, output_bias_gradient, learning_rate
        )[0]
        if epoch % log_every == 0:
            print(f"epoch {epoch}: loss={current_loss(model, x0, x1, true_labels):.6f}")
    predictions = forward(model, x0, x1)
    i = 0
    for x, y in dataset:
        print(f"XOR{(x[0], x[1])} = {predictions[i]:.6f}")
        i = i + 1


def hidden_weight_loss(model: Xor, x0, x1, true_labels, modified_weights):
    original_weights = model.hidden_weights
    model.hidden_weights = modified_weights
    loss = current_loss(model, x0, x1, true_labels)
    model.hidden_weights = original_weights
    return loss


def hidden_bias_loss(model: Xor, x0, x1, true_labels, modified_bias):
    original_bias = model.hidden_bias
    model.hidden_bias = modified_bias
    loss = current_loss(model, x0, x1, true_labels)
    model.hidden_bias = original_bias
    return loss


def output_weight_loss(model: Xor, x0, x1, true_labels, modified_weights):
    original_weights = model.output_weights
    model.output_weights = modified_weights
    loss = current_loss(model, x0, x1, true_labels)
    model.output_weights = original_weights
    return loss


def output_bias_loss(model: Xor, x0, x1, true_labels, modified_bias):
    original_bias = model.output_bias
    model.output_bias = modified_bias[0]
    loss = current_loss(model, x0, x1, true_labels)
    model.output_bias = original_bias
    return loss


def current_loss(model: Xor, x0, x1, true_labels):
    predictions = forward(model, x0, x1)
    return binary_cross_entropy(true_labels, predictions)


# def old_current_loss(model: Xor, dataset, true_labels):
#     predictions = []
#     for (x, _) in dataset:
#         x1 = x[0]
#         x2 = x[1]
#         prediction = forward(model, x1, x2)
#         predictions.append(prediction)
#     predictions_array = np.array(predictions)
#     return binary_cross_entropy(true_labels, predictions_array)
