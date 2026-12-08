import torch
from torch import tensor

from dl_lib.nn.module import Module


def main():
    x = tensor([1.0, 2.0, 3.0])
    double = _DoubleInput()
    print(f"x = {x}")
    print(f"double(x) = {double(x)}")


class _DoubleInput(Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2.0
