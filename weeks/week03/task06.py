import numpy as np

from dl_lib.perceptron.datasets import and_dataset, or_dataset
from dl_lib.perceptron.perceptron import Perceptron
from dl_lib.perceptron.training import train


def main():
    and_model = Perceptron(2)
    print(f"Initial AND weights {and_model.weights}")
    result = train(and_model, and_dataset(), 0.01, 100000, 10000)
    for (epoch, loss) in result:
        print(f"Epoch {epoch}: loss={loss}")
    print(f"AND final weights {and_model.weights}")
    print("AND gate predictions")
    print(f"AND(0,0) = {np.array([0, 0]) @ and_model.weights}")
    print(f"AND(0,1) = {np.array([0, 1]) @ and_model.weights}")
    print(f"AND(1,0) = {np.array([1, 0]) @ and_model.weights}")
    print(f"AND(1,1) = {np.array([1, 1]) @ and_model.weights}")
    or_model = Perceptron(2)
    print(f"Initial OR weights {or_model.weights}")
    result = train(or_model, or_dataset(), 0.01, 100000, 10000)
    for (epoch, loss) in result:
        print(f"Epoch {epoch}: loss={loss}")
    print(f"OR final weights {or_model.weights}")
    print("OR gate predictions")
    print(f"OR(0,0) = {np.array([0, 0]) @ or_model.weights}")
    print(f"OR(0,1) = {np.array([0, 1]) @ or_model.weights}")
    print(f"OR(1,0) = {np.array([1, 0]) @ or_model.weights}")
    print(f"OR(1,1) = {np.array([1, 1]) @ or_model.weights}")
