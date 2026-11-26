from dl_lib.perceptron.datasets import or_dataset, and_dataset
from dl_lib.perceptron.perceptron import Perceptron
from dl_lib.perceptron.training import train


def main():
    learning_rate = 0.01
    epochs = 100_000
    log_every = 10_000
    and_model = Perceptron(2, -1, 1, 42, True)
    print(f"Initial AND weights: {and_model.weights}, bias: {and_model.bias}")
    and_model_dataset = and_dataset()
    result = train(and_model, and_model_dataset, learning_rate, epochs, log_every)
    for (epoch, loss) in result:
        print(f"Epoch {epoch}: loss={loss:.6f}")
    print(f"AND final weights: {and_model.weights}, bias: {and_model.bias}")
    print(f"AND gate predictions")
    for (x, y) in and_model_dataset:
        print(f"AND{x[0], x[1]} = {y} -> prediction = {and_model.forward(x):.6f}")
    print()
    or_model = Perceptron(2, -1, 1, 42, True)
    print(f"Initial OR weights: {or_model.weights}, bias: {or_model.bias}")
    or_model_dataset = or_dataset()
    result = train(or_model, or_model_dataset, learning_rate, epochs, log_every)
    for (epoch, loss) in result:
        print(f"Epoch {epoch}: loss={loss:.6f}")
    print(f"OR final weights: {or_model.weights}, bias: {or_model.bias}")
    print(f"OR gate predictions")
    for (x, y) in or_model_dataset:
        print(f"OR{x[0], x[1]} = {y} -> prediction = {or_model.forward(x):.6f}")
