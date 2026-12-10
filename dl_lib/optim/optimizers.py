import torch

from dl_lib.optim.optimizer import Optimizer


class SGD(Optimizer):
    def step(self) -> None:
        with torch.no_grad():
            for p in self.params:
                p -= self.lr * p.grad
