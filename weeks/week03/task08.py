import matplotlib.pyplot as plt

from dl_lib.activations.functional import sigmoid
from dl_lib.perceptron.datasets import and_dataset
from dl_lib.perceptron.perceptron import Perceptron
from dl_lib.perceptron.training import train


def main():
    learning_rate = 0.1
    epochs = 100_000
    log_every = 1
    and_model_dataset = and_dataset()

    and_model = Perceptron(2, -1, 1, 42, True, None)
    no_activation_results = train(
        and_model, and_model_dataset, learning_rate, epochs, log_every
    )
    x_no_activation = [x for (x, _) in no_activation_results]
    y_no_activation = [y for (_, y) in no_activation_results]
    print(f"Without sigmoid - final loss: {y_no_activation[-1]:.6f}")
    for x, y in and_model_dataset:
        print(f"AND{x[0], x[1]} = {y} -> predicted {and_model.forward(x):.6f}")
    plt.plot(x_no_activation, y_no_activation, label="no activation")

    print()

    and_model_sigmoid = Perceptron(2, -1, 1, 42, True, sigmoid)
    sigmoid_results = train(
        and_model_sigmoid, and_model_dataset, learning_rate, epochs, log_every
    )
    x_sigmoid = [x for (x, _) in sigmoid_results]
    y_sigmoid = [y for (_, y) in sigmoid_results]
    print(f"With sigmoid - final loss: {y_sigmoid[-1]:.6f}")
    for x, y in and_model_dataset:
        print(f"AND{x[0], x[1]} = {y} -> predicted {and_model_sigmoid.forward(x):.6f}")
    plt.plot(x_sigmoid, y_sigmoid, label="with sigmoid")

    plt.ylabel("MSE loss")
    plt.xlabel("Epoch")
    plt.grid()
    plt.legend()
    plt.show()
