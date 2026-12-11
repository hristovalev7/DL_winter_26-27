import torch

from dl_lib.optim.optimizer import Optimizer


class SGD(Optimizer):
    def __init__(
        self,
        params: list[torch.Tensor],
        lr: float,
        momentum: float = 0.0,
    ):
        super().__init__(params, lr)
        self.momentum = momentum

        self.velocities = []
        for p in params:
            self.velocities.append(torch.zeros_like(p))

    def step(self) -> None:
        with torch.no_grad():
            for i in range(len(self.params)):
                if self.params[i].grad is None:
                    continue
                self.velocities[i] *= self.momentum
                self.velocities[i] += self.params[i].grad
                self.params[i] -= self.lr * self.velocities[i]


class AdaGrad(Optimizer):
    def __init__(self, params: list[torch.Tensor], lr: float, eps: float = 1e-10):
        super().__init__(params, lr)
        self.eps = eps

        self.accumulators = []
        for p in params:
            self.accumulators.append(torch.zeros_like(p))

    def step(self) -> None:
        with torch.no_grad():
            for i in range(len(self.params)):
                if self.params[i].grad is None:
                    continue
                self.accumulators[i] += self.params[i].grad ** 2
                self.params[i] -= self.lr * (
                    self.params[i].grad / (torch.sqrt(self.accumulators[i]) + self.eps)
                )
