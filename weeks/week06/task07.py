import torch
from matplotlib import pyplot as plt

from dl_lib.optim.optimizer import Optimizer
from dl_lib.optim.optimizers import AdaGrad, RMSprop


def f(x: torch.Tensor):
    return 0.5 * x**2


def run_spike(
    optimizer: Optimizer, x: torch.Tensor, epochs: int
) -> list[tuple[float, int]]:
    x_step_pairs = [(x[0].item(), 0)]
    for i in range(epochs):
        optimizer.zero_grad()
        f(x).backward()
        if i == 0:
            grad = x.grad
            assert grad is not None
            with torch.no_grad():
                grad.mul_(50)
        optimizer.step()
        x_step_pairs.append((x[0].item(), i + 1))
    return x_step_pairs


def run(
    optimizer: Optimizer, x: torch.Tensor, epochs: int, noise: bool
) -> list[tuple[float, int]]:
    x_step_pairs = [(x[0].item(), 0)]
    for i in range(epochs):
        optimizer.zero_grad()
        f(x).backward()
        if noise:
            grad = x.grad
            assert grad is not None
            with torch.no_grad():
                grad.add_(torch.randn_like(grad))
        optimizer.step()
        x_step_pairs.append((x[0].item(), i + 1))
    return x_step_pairs


def main():
    torch.manual_seed(42)
    x_ada_grad_spike = torch.tensor([5.0], requires_grad=True)
    x_rms_prop_spike = torch.tensor([5.0], requires_grad=True)
    x_rms_prop_clean = torch.tensor([5.0], requires_grad=True)
    x_rms_prop_noisy = torch.tensor([5.0], requires_grad=True)

    ada_grad_spike = AdaGrad([x_ada_grad_spike], 0.5)
    rms_prop_spike = RMSprop([x_rms_prop_spike], 0.5)
    rms_prop_clean = RMSprop([x_rms_prop_clean], 0.1)
    rms_prop_noisy = RMSprop([x_rms_prop_noisy], 0.1)

    ada_x_step_pairs_spike = run_spike(ada_grad_spike, x_ada_grad_spike, 160)
    rms_x_step_pairs_spike = run_spike(rms_prop_spike, x_rms_prop_spike, 160)
    rms_x_step_pairs_clean = run(rms_prop_clean, x_rms_prop_clean, 160, False)
    rms_x_step_pairs_noisy = run(rms_prop_noisy, x_rms_prop_noisy, 160, True)

    ada_xs_spike = [x for (x, _) in ada_x_step_pairs_spike]
    ada_steps_spike = [step for (_, step) in ada_x_step_pairs_spike]
    print(f"AadGrad (early spike) final x: {ada_xs_spike[-1]}")
    plt.plot(ada_steps_spike, ada_xs_spike, label="AdaGrad (early spike)")

    rms_xs_spike = [x for (x, _) in rms_x_step_pairs_spike]
    rms_steps_spike = [step for (_, step) in rms_x_step_pairs_spike]
    print(f"RMSProp (early spike) final x: {rms_xs_spike[-1]}")
    plt.plot(rms_steps_spike, rms_xs_spike, label="RMSprop (early spike)")

    plt.figure()

    rms_xs_clean = [x for (x, _) in rms_x_step_pairs_clean]
    rms_steps_clean = [step for (_, step) in rms_x_step_pairs_clean]
    print(f"RMSProp (clean gradient) final x {rms_xs_clean[-1]}")
    plt.plot(rms_steps_clean, rms_xs_clean, label="RMSProp (clean gradient)")

    rms_xs_noisy = [x for (x, _) in rms_x_step_pairs_noisy]
    rms_steps_noisy = [step for (_, step) in rms_x_step_pairs_noisy]
    print(f"RMSProp (noisy gradient) final x {rms_xs_noisy[-1]}")
    plt.plot(rms_steps_noisy, rms_xs_noisy, label="RMSProp (noisy gradient)")

    plt.legend()
    plt.xlabel("steps")
    plt.ylabel("x")
    plt.show()
