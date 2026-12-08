import torch
from torch import tensor

from dl_lib.nn.activations import ReLU
from dl_lib.nn.module import Module
from dl_lib.nn.sequential import Sequential


def main():
    weights1 = tensor(
        [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]]
    )
    bias1 = tensor([1.0, 2.0, 3.0, 4.0])
    weights2 = tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    bias2 = tensor([1.0, 2.0])
    s = Sequential(_SmallModule(weights1, bias1), ReLU(), _SmallModule(weights2, bias2))
    trainable_parameters = s.parameters()
    print(f"Number of learnable tensors = {len(trainable_parameters)}")
    for i in range(len(trainable_parameters)):
        print(f"params[{i}].shape = {tuple(trainable_parameters[i].shape)}")


class _SmallModule(Module):
    def __init__(self, weights: torch.Tensor, bias: torch.Tensor):
        self.weights = weights
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weights + self.bias

    def parameters(self):
        return [self.weights] + [self.bias]
