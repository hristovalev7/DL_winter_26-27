import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import tensor

from dl_lib.optim.optimizers import SGD


def f(x: torch.Tensor) -> torch.Tensor:
    return x**4 + x**3 - 5 * x**2


def main():
    learning_rate = 0.01
    epochs = 100

    x = tensor(2.0, requires_grad=True)
    sgd = SGD([x], learning_rate)

    xs = [x.item()]
    for _ in range(epochs):
        sgd.zero_grad()
        f_value = f(x)
        f_value.backward()
        sgd.step()
        xs.append(x.item())

    print(f"Plain SGD final x {xs[-1]}, f(x) = {f(tensor(xs[-1]))}")
    x_axis = np.linspace(-3.0, 3.0, 100)
    plt.plot(x_axis, f(tensor(x_axis)), label="f(x)=x^4 + x^3 -5x^2")
    plt.plot(xs, [f(tensor(v)) for v in xs], "o-", label="SGD (momentum=0.0)")

    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.grid()
    plt.title("Plain SGD trajectory trapped in a local minimum")
    plt.legend()

    plt.show()
