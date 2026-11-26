import numpy as np

from dl_lib.activations.functional import sigmoid
from dl_lib.losses.functional import binary_cross_entropy
from dl_lib.perceptron.datasets import nand_dataset
from dl_lib.perceptron.functional import forward
from dl_lib.perceptron.perceptron import Perceptron
from dl_lib.perceptron.training import train


def main():
    learning_rate = 0.1
    epochs = 100_000
    log_every = 10_000
    dataset = nand_dataset()
    x = np.array([x for (x, _) in dataset])
    model = Perceptron(2, -1, 1, 42, True, sigmoid)
    results = train(
        model, dataset, learning_rate, epochs, log_every, binary_cross_entropy
    )
    for epoch, loss in results:
        print(f"Epoch {epoch}: loss={loss}")
    print(f"NAND gate - final weights: {model.weights}, bias: {model.bias}")
    print("NAND gate predictions:")
    for x, y in dataset:
        print(
            f"NAND{(x[0], x[1])} = {int(not (x[0] and x[1]))} -> predicted {forward(x, model.weights, model.bias, model.activation)}"
        )
