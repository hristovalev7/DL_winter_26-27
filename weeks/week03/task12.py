import numpy as np

from dl_lib.losses.functional import mse
from dl_lib.perceptron.datasets import square_dataset
from dl_lib.perceptron.functional import gradient_descent_step, numerical_gradient
from dl_lib.perceptron.square_net import SquareNet


def main():
    dataset = square_dataset()
    inputs = np.array([x for (x, _) in dataset])
    true_values = np.array([y for (_, y) in dataset])
    model = SquareNet(12, -1, 1, 42)
    epochs = 80_000
    log_every = 10_000
    learning_rate = 0.01
    hidden_weights_loss_function = lambda w: hidden_weights_loss(
        model, inputs, true_values, w
    )
    hidden_bias_loss_function = lambda b: hidden_bias_loss(
        model, inputs, true_values, b
    )
    output_weights_loss_function = lambda w: output_weights_loss(
        model, inputs, true_values, w
    )
    output_bias_loss_function = lambda b: output_bias_loss(
        model, inputs, true_values, b
    )
    for epoch in range(1, epochs + 1):
        hidden_weights_gradient = numerical_gradient(
            hidden_weights_loss_function, model.hidden_weights
        )
        hidden_bias_gradient = numerical_gradient(
            hidden_bias_loss_function, model.hidden_bias
        )
        output_weights_gradient = numerical_gradient(
            output_weights_loss_function, model.output_weights
        )
        output_bias_gradient = numerical_gradient(
            output_bias_loss_function, np.array([model.output_bias])
        )

        model.hidden_weights = gradient_descent_step(
            model.hidden_weights, hidden_weights_gradient, learning_rate
        )
        model.hidden_bias = gradient_descent_step(
            model.hidden_bias, hidden_bias_gradient, learning_rate
        )
        model.output_weights = gradient_descent_step(
            model.output_weights, output_weights_gradient, learning_rate
        )
        model.output_bias = gradient_descent_step(
            model.output_bias, output_bias_gradient, learning_rate
        )[0]

        if epoch % log_every == 0:
            print(f"epoch {epoch}: loss={current_loss(model, inputs, true_values)}")

    for x, y in dataset:
        print(f"model({x}) = {model.forward(np.array([x]))[0]:.2f} (x^2 = {y})")

    # 69.02
    print(f"model(12)={model.forward(np.array(12))[0]:.2f}")
    print(f"model(25)={model.forward(np.array(12))[0]:.2f}")


def hidden_weights_loss(model: SquareNet, inputs, true_values, nudged_weights):
    original_weights = model.hidden_weights
    model.hidden_weights = nudged_weights
    loss = current_loss(model, inputs, true_values)
    model.hidden_weights = original_weights
    return loss


def hidden_bias_loss(model: SquareNet, inputs, true_values, nudged_bias):
    original_bias = model.hidden_bias
    model.hidden_bias = nudged_bias
    loss = current_loss(model, inputs, true_values)
    model.hidden_bias = original_bias
    return loss


def output_weights_loss(model: SquareNet, inputs, true_values, nudged_weights):
    original_weights = model.output_weights
    model.output_weights = nudged_weights
    loss = current_loss(model, inputs, true_values)
    model.output_weights = original_weights
    return loss


def output_bias_loss(model: SquareNet, inputs, true_values, nudged_bias):
    original_bias = model.output_bias
    model.output_bias = nudged_bias[0]
    loss = current_loss(model, inputs, true_values)
    model.output_bias = original_bias
    return loss


def current_loss(model: SquareNet, inputs, true_values):
    predictions = model.forward(inputs)
    return mse(true_values, predictions)


# def old_current_loss(model: SquareNet, dataset, true_values):
#     predictions = []
#     for (x, y) in dataset:
#         prediction = model.forward(x)
#         predictions.append(prediction)
#     predicted_values = np.array(predictions)
#     print(predicted_values)
#     return mse(true_values, predicted_values)
