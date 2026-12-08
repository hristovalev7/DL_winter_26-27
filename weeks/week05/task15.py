import torch

from dl_lib.nn.activations import ReLU
from dl_lib.nn.module import Module
from dl_lib.nn.sequential import Sequential


def main():
    s = Sequential(_SmallModule(3, 4), ReLU(), _SmallModule(4, 2))
    trainable_parameters = s.parameters()
    print(f"Number of learnable tensors = {len(trainable_parameters)}")
    for i in range(len(trainable_parameters)):
        print(f"params[{i}].shape = {tuple(trainable_parameters[i].shape)}")


class _SmallModule(Module):
    def __init__(self, n_inputs, n_outputs):
        self.weights = torch.randn(n_inputs, n_outputs)
        self.bias = torch.randn(n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weights + self.bias

    def parameters(self):
        return [self.weights] + [self.bias]
