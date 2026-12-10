import torch

from dl_lib.optim.optimizer import Optimizer


class SGD(Optimizer):

    def __init__(self, params: list[torch.Tensor], lr: float, momentum=0.0):
        super().__init__(params, lr)
        self.momentum = momentum

    def step(self) -> None:
        with torch.no_grad():
            for p in self.params:
                if p.grad is None:
                    continue
                p -= self.lr * p.grad
