import numpy as np
import torch

from dl_lib.optim.optimizers import SGD


def f(x: torch.Tensor) -> torch.Tensor:
    return x**4 + x**3 - 5 * x**2


def main():
    rng = np.random.default_rng(42)
    sample_size = 8
    learning_rates = rng.uniform(0.01, 0.05, sample_size)
    momentums = rng.uniform(0.0, 1.0, sample_size)
    lm_pairs = []
    for i in range(sample_size):
        lm_pairs.append((learning_rates[i], momentums[i]))
    xy_pairs = []
    for i in range(sample_size):
        x = torch.tensor(2.0, requires_grad=True)
        sgd = SGD([x], learning_rates[i], momentums[i])
        for e in range(100):
            sgd.zero_grad()
            f(x).backward()
            sgd.step()
        xy_pairs.append((x.item(), f(x).item()))

    # TODO idk how to format this properly
    print(f"lr\tm\tfin x\tf(x)")
    for i in range(sample_size):
        print(
            f"{lm_pairs[i][0]:.4f}\t{lm_pairs[i][1]:.4f}\t{xy_pairs[i][0]:.4f}\t{xy_pairs[i][1]:.4f}"
        )

    final_fs = [f(x) for (x, _) in xy_pairs]
    best_i = int(np.argmin(final_fs))
    print(
        f"Best config: lr={lm_pairs[best_i][0]:.4f}, momentum={lm_pairs[best_i][1]:.4f} -> x={xy_pairs[best_i][0]:.4f}, f(x)={xy_pairs[best_i][1]:.4f}"
    )
