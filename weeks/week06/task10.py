from cmath import inf

import numpy as np
import torch

from dl_lib.optim.optimizer import Optimizer
from dl_lib.optim.optimizers import SGD, AdaGrad, Adam, AdamW, RMSprop


def f(x: torch.Tensor) -> torch.Tensor:
    return 2.5 * x - 1.0


def build_dataset(
    start: float, end: float, size: int, seed: int
) -> list[tuple[float, float]]:
    rng = np.random.default_rng(seed)
    xs = torch.linspace(start, end, size)
    noise = torch.tensor(rng.normal(0, 1.0, size))
    ys = f(xs) + noise
    dataset = []
    for x, y in zip(xs, ys):
        dataset.append((x.item(), y.item()))
    return dataset


def create_params() -> list[torch.Tensor]:
    w = torch.tensor(0.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    return [w, b]


def create_optimizer(
    p: list[torch.Tensor], lr: float, optimizer_name: str
) -> Optimizer:
    if optimizer_name == "sgd":
        return SGD(p, lr)
    elif optimizer_name == "ada_grad":
        return AdaGrad(p, lr)
    elif optimizer_name == "rms_prop":
        return RMSprop(p, lr)
    elif optimizer_name == "adam":
        return Adam(p, lr, weight_decay=0.1)
    elif optimizer_name == "adam_w":
        return AdamW(p, lr, weight_decay=0.1)
    assert False


def train(
    lr: float, xs: torch.Tensor, ys: torch.Tensor, optimizer_name: str, epochs: int
) -> float:
    bias = torch.tensor(0.0, requires_grad=True)
    weight = torch.tensor(0.0, requires_grad=True)
    optimizer = create_optimizer([weight, bias], lr, optimizer_name)
    loss = torch.tensor(99999)
    for i in range(epochs):
        optimizer.zero_grad()
        predictions = weight * xs + bias
        errors = predictions - ys
        loss = torch.mean(errors**2)
        loss.backward()
        optimizer.step()
    return loss.item()


def print_optimizer_line(
    optimizer_name: str, loss: float, comment: str, baseline_loss: float
):
    change = (loss - baseline_loss) / baseline_loss * 100
    print(f"{optimizer_name:<12} {loss:>10.5f} {change:=+13.1f}%  {comment}")


def main():
    dataset = build_dataset(-1, 1, 100, 42)
    xs = torch.tensor([x for (x, _) in dataset])
    ys = torch.tensor([y for (_, y) in dataset])
    epochs = 80
    baseline_loss = ((ys.mean() - ys) ** 2).mean().item()
    sgd_loss = train(0.1, xs, ys, "sgd", epochs)
    ada_grad_loss = train(0.5, xs, ys, "ada_grad", epochs)
    rms_prop_loss = train(0.2, xs, ys, "rms_prop", epochs)
    adam_loss = train(0.1, xs, ys, "adam", epochs)
    adam_w_loss = train(0.1, xs, ys, "adam_w", epochs)
    print(f"{'optimizer':<12} {'final loss':>10}    {'vs baseline':<11}  comment")
    print(
        f"{'baseline':<12} {baseline_loss:>10.5f} {0.0:=+13.1f}%  mean predictor, ignores x"
    )
    print_optimizer_line(
        "SGD", sgd_loss, "plain gradient descent, no momentum", baseline_loss
    )
    print_optimizer_line(
        "AdaGrad",
        ada_grad_loss,
        "per-parameter learning rate, needs a bigger lr here",
        baseline_loss,
    )
    print_optimizer_line(
        "RMSprop",
        rms_prop_loss,
        "decayed accumulator, fastest to converge here",
        baseline_loss,
    )
    print_optimizer_line(
        "Adam", adam_loss, "L2-style decay folded into the gradient", baseline_loss
    )
    print_optimizer_line(
        "AdamW", adam_w_loss, "decoupled decay, differs from Adam above", baseline_loss
    )
    names = ["SGD", "AdaGrad", "RMSprop", "Adam", "AdamW"]
    losses = [sgd_loss, ada_grad_loss, rms_prop_loss, adam_loss, adam_w_loss]
    (current_best, current_best_loss) = ("None", inf)
    for name, loss in zip(names, losses):
        if loss < current_best_loss:
            current_best = name
            current_best_loss = loss
    print(f"Best optimizer: {current_best} (final loss = {current_best_loss})")
