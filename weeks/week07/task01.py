import matplotlib.pyplot as plt
import torch

from dl_lib.nn.activations import Tanh
from dl_lib.nn.module import Module
from dl_lib.nn.sequential import Sequential
from dl_lib.optim.optimizers import SGD, AdaGrad, RMSprop, Adam, AdamW


def main():
    weight_gen = torch.Generator().manual_seed(42)
    input_gen = torch.Generator().manual_seed(7)
    noise_gen = torch.Generator().manual_seed(77)
    true_w = torch.randn(10, 1, generator=weight_gen)
    x_train, y_train = generate_data(input_gen, noise_gen, 20, true_w)
    x_test, y_test = generate_data(input_gen, noise_gen, 200, true_w)
    network: Sequential = Sequential(
        Layer(10, 64), Tanh(), Layer(64, 64), Tanh(), Layer(64, 1)
    )

    sgd = SGD(network.parameters(), 0.02)
    train_losses_epochs = []
    test_losses_epochs = []
    for epoch in range(300):
        y_pred = network(x_train)
        loss = loss_fn(y_pred, y_train)

        sgd.zero_grad()
        loss.backward()
        sgd.step()

        train_losses_epochs.append((loss.item(), epoch))

        with torch.no_grad():
            y_pred = network(x_test)
            loss = loss_fn(y_pred, y_test)
            test_losses_epochs.append((loss.item(), epoch))

    train_losses = [loss for loss, _ in train_losses_epochs]
    train_epochs = [epoch for _, epoch in train_losses_epochs]

    test_losses = [loss for loss, _ in test_losses_epochs]
    test_epochs = [epoch for _, epoch in test_losses_epochs]

    print(
        f"Final losses: train loss = {train_losses[-1]:4f}, test loss = {test_losses[-1]:4f}"
    )

    plt.plot(train_epochs, train_losses, label="Train loss (20 examples)")
    plt.plot(test_epochs, test_losses, label="Test loss (200 examples)")
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.show()


class Layer(Module):
    def __init__(self, n_input: int, n_output: int):
        self.w = torch.randn(n_input, n_output, requires_grad=True)
        self.b = torch.randn(n_output, requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.w + self.b

    def parameters(self):
        return [self.w] + [self.b]


def generate_data(
    input_gen: torch.Generator, noise_gen: torch.Generator, n: int, true_w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(n, 10, generator=input_gen)
    noise = 0.1 * torch.randn(n, 1, generator=noise_gen)
    y = x @ true_w + noise
    return x, y


def loss_fn(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    errors = y_pred - y_true
    squared_errors = errors**2
    return squared_errors.mean()
