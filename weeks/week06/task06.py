import matplotlib.pyplot as plt
import torch

from dl_lib.optim.optimizers import SGD, AdaGrad


def f_ravine(x: torch.Tensor, y: torch.Tensor):
    return 10 * x ** 2 + 0.1 * y ** 2


def f(x: torch.Tensor):
    return 0.5 * x ** 2


def first_part():
    x_sgd = torch.tensor([4.0, 4.0], requires_grad=True)
    x_ada_grad = torch.tensor([4.0, 4.0], requires_grad=True)
    sgd = SGD([x_sgd], 0.01, 0.95)
    ada_grad = AdaGrad([x_ada_grad], 1.0, 1e-7)
    sgd_points = [(x_sgd[0].item(), x_sgd[1].item())]
    ada_grad_points = [(x_ada_grad[0].item(), x_ada_grad[1].item())]
    for i in range(100):
        sgd.zero_grad()
        f_ravine(x_sgd[0], x_sgd[1]).backward()
        sgd.step()

        sgd_points.append((x_sgd[0].item(), x_sgd[1].item()))

        ########################################################

        ada_grad.zero_grad()
        f_ravine(x_ada_grad[0], x_ada_grad[1]).backward()
        ada_grad.step()

        ada_grad_points.append((x_ada_grad[0].item(), x_ada_grad[1].item()))

    xs = torch.linspace(-4.5, 4.5, 100)
    ys = torch.linspace(-4.5, 4.5, 100)
    x, y = torch.meshgrid(xs, ys)
    z = f_ravine(x, y)
    plt.contour(x, y, z, levels=30)

    sgd_x = [x for (x, _) in sgd_points]
    sgd_y = [y for (_, y) in sgd_points]
    plt.plot(sgd_x, sgd_y, "o-", label=f"SGD (momentum={sgd.momentum}")

    ada_grad_x = [x for (x, _) in ada_grad_points]
    ada_grad_y = [y for (_, y) in ada_grad_points]
    plt.plot(ada_grad_x, ada_grad_y, "o-", label="AdaGrad")

    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()

    plt.show()


def second_part():
    x_no_spike = torch.tensor([5.0], requires_grad=True)
    ada_grad_no_spike = AdaGrad([x_no_spike], 1.0)
    no_spike = [(x_no_spike[0].item(), 0)]

    for i in range(100):
        ada_grad_no_spike.zero_grad()
        f(x_no_spike).backward()
        ada_grad_no_spike.step()

        no_spike.append((x_no_spike[0].item(), i))

    x_spike = torch.tensor([5.0], requires_grad=True)
    ada_grad_spike = AdaGrad([x_spike], 1.0)
    spike = [(x_spike[0].item(), 0)]

    for i in range(100):
        ada_grad_spike.zero_grad()

        f(x_spike).backward()
        if i == 0:
            grad = x_spike.grad
            assert grad is not None
            with torch.no_grad():
                grad.mul_(50)
        ada_grad_spike.step()

        spike.append((x_spike[0].item(), i))

    x_axis_no_spike = [step for (_, step) in no_spike]
    y_axis_no_spike = [x for (x, _) in no_spike]
    plt.plot(x_axis_no_spike, y_axis_no_spike, label="AdaGrad (no spike)")

    x_axis_spike = [step for (_, step) in spike]
    y_axis_spike = [x for (x, _) in spike]
    plt.plot(x_axis_spike, y_axis_spike, label="AdaGrad (one early gradient spike)")

    plt.legend()
    plt.show()


def main():
    first_part()
    second_part()
