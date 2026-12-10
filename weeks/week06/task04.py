import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import tensor

from dl_lib.optim.optimizer import Optimizer
from dl_lib.optim.optimizers import SGD


def f(x: torch.Tensor) -> torch.Tensor:
    return x**4 + x**3 - 5 * x**2


def f_ravine(x: torch.Tensor, y: torch.Tensor):
    return 10 * x**2 + 0.1 * y**2


def optimize(x: torch.Tensor, sgd: Optimizer, epochs) -> list[float]:
    xs = [x.item()]
    for _ in range(epochs):
        sgd.zero_grad()
        f_value = f(x)
        f_value.backward()
        sgd.step()
        xs.append(x.item())
    return xs


def optimize_ravine(p: torch.Tensor, sgd: SGD, epochs) -> list[tuple[float, float]]:
    points = [(p[0].item(), p[1].item())]
    for epoch in range(epochs):
        sgd.zero_grad()
        current_value = f_ravine(p[0], p[1])
        current_value.backward()
        sgd.step()
        points.append((p[0].item(), p[1].item()))
    return points


def main():
    learning_rate = 0.01
    epochs = 100
    x_momentum = tensor(2.0, requires_grad=True)
    x_no_momentum = tensor(2.0, requires_grad=True)
    ravine = tensor([-4.0, 4.0], requires_grad=True)

    sgd_momentum = SGD([x_momentum], learning_rate, 0.95)
    sgd_no_momentum = SGD([x_no_momentum], learning_rate)
    sgd_ravine = SGD([ravine], 0.05, 0.90)

    sgd_momentum_xs = optimize(x_momentum, sgd_momentum, epochs)
    sgd_no_momentum_xs = optimize(x_no_momentum, sgd_no_momentum, epochs)
    sgd_ravine_points = optimize_ravine(ravine, sgd_ravine, epochs)

    print(
        f"Plain SGD final x {sgd_no_momentum_xs[-1]}, f(x) = {f(tensor(sgd_no_momentum_xs[-1]))}"
    )
    print(
        f"Momentum SGD final x{sgd_momentum_xs[-1]}, f(x) = {f(tensor(sgd_momentum_xs[-1]))}"
    )
    print(f"Momentum SGD on ravine final: x={ravine[0]}, y={ravine[1]}")

    x_axis = np.linspace(-3.0, 3.0, epochs)
    plt.plot(x_axis, f(tensor(x_axis)), label="f(x)=x^4 + x^3 -5x^2")
    plt.plot(
        sgd_momentum_xs,
        [f(tensor(v)) for v in sgd_momentum_xs],
        "o-",
        label=f"SGD (momentum={sgd_momentum.momentum})",
    )
    plt.plot(
        sgd_no_momentum_xs,
        [f(tensor(v)) for v in sgd_no_momentum_xs],
        "o-",
        label=f"SGD (momentum={sgd_no_momentum.momentum})",
    )
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.grid()
    plt.title("Plain SGD trajectory trapped in a local minimum")
    plt.legend()

    plt.show()

    xs = torch.linspace(-4.5, 4.5, 200)
    ys = torch.linspace(-4.5, 4.5, 200)
    x, y = torch.meshgrid(xs, ys)
    z = f_ravine(x, y)
    plt.contour(x, y, z, levels=30)

    visited_x = [x for (x, _) in sgd_ravine_points]
    visited_y = [y for (_, y) in sgd_ravine_points]
    plt.plot(visited_x, visited_y, "o-", label=f"SGD (momentum={sgd_ravine.momentum}")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("SGD with momentum zig-zagging in a steep, narrow ravine")
    plt.legend()
    plt.show()
