import matplotlib.pyplot as plt
import torch

from dl_lib.optim.optimizer import Optimizer
from dl_lib.optim.optimizers import Adam, RMSprop


def f(x: torch.Tensor):
    return 0.5 * x**2


def run(optimizer: Optimizer, x: torch.Tensor, steps: int) -> list[tuple[float, int]]:
    x_step_pairs = [(x[0].item(), 0)]
    for step in range(1, steps):
        optimizer.zero_grad()
        f(x).backward()
        with torch.no_grad():
            grad = x.grad
            assert grad is not None
            grad.add_(torch.randn_like(grad))
        optimizer.step()
        x_step_pairs.append((x[0].item(), step))
    return x_step_pairs


def large_vs_small_second_moment():
    p_large = torch.tensor([1.0], requires_grad=True)
    p_small = torch.tensor([1.0], requires_grad=True)

    adam_large = Adam([p_large], 0.1, weight_decay=0.1)
    adam_small = Adam([p_small], 0.1, weight_decay=0.1)

    with torch.no_grad():
        adam_large.v[0].fill_(10)
        adam_small.v[0].fill_(0.1)

    adam_large_x_step_pairs = [(p_large[0].item(), 0)]
    adam_small_x_step_pairs = [(p_small[0].item(), 0)]
    for i in range(1, 100):
        p_large.grad = torch.zeros_like(p_large)
        adam_large.step()
        adam_large_x_step_pairs.append((p_large.item(), i))

        p_small.grad = torch.zeros_like(p_small)
        adam_small.step()
        adam_small_x_step_pairs.append((p_small.item(), i))

    adam_large_xs = [x for (x, _) in adam_large_x_step_pairs]
    adam_large_steps = [step for (_, step) in adam_large_x_step_pairs]

    adam_small_xs = [x for (x, _) in adam_small_x_step_pairs]
    adam_small_steps = [step for (_, step) in adam_small_x_step_pairs]

    plt.plot(adam_small_steps, adam_small_xs, label="Adam (small gradient history)")
    plt.plot(adam_large_steps, adam_large_xs, label="Adam (large gradient history)")
    plt.xlabel("step")
    plt.ylabel("p")
    plt.legend()

    print(f"Adam (large gradient history) final p: {adam_large_xs[-1]}")
    print(f"Adam (small gradient history) final p: {adam_small_xs[-1]}")


def main():
    torch.manual_seed(42)
    x_adam = torch.tensor([5.0], requires_grad=True)
    x_rms = torch.tensor([5.0], requires_grad=True)

    adam = Adam([x_adam], 0.1)
    rms = RMSprop([x_rms], 0.1)

    adam_x_step_pairs = run(adam, x_adam, 100)
    rms_x_step_pairs = run(rms, x_rms, 100)

    adam_xs = [x for (x, _) in adam_x_step_pairs]
    adam_steps = [step for (_, step) in adam_x_step_pairs]

    rms_xs = [x for (x, _) in rms_x_step_pairs]
    rms_steps = [step for (_, step) in rms_x_step_pairs]

    print(f"RMSprop (noisy gradient) final x: {rms_xs[-1]}")
    print(f"Adam (noisy gardient) final x: {adam_xs[-1]}")

    plt.plot(adam_steps, adam_xs, label="Adam (noisy gradient)")
    plt.plot(rms_steps, rms_xs, label="RMSprop (noisy gradient)")
    plt.legend()
    plt.xlabel("step")
    plt.ylabel("x")
    plt.figure()

    large_vs_small_second_moment()
    plt.show()
