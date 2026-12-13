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
            for parameter, accumulator in zip(self.params, self.accumulators):
                grad = parameter.grad
                if grad is None:
                    continue
                accumulator += grad**2
                parameter -= self.lr * grad / (torch.sqrt(accumulator) + self.eps)


class RMSprop(Optimizer):
    def __init__(
        self,
        params: list[torch.Tensor],
        lr: float,
        alpha: float = 0.99,
        eps: float = 1e-8,
    ):
        super().__init__(params, lr)
        self.alpha = alpha
        self.eps = eps
        self.accumulators: list[torch.Tensor] = []
        for p in self.params:
            self.accumulators.append(torch.zeros_like(p))

    def step(self) -> None:
        with torch.no_grad():
            for parameter, accumulator in zip(self.params, self.accumulators):
                if parameter.grad is None:
                    continue
                accumulator *= self.alpha
                accumulator += (1.0 - self.alpha) * (parameter.grad**2.0)
                parameter -= self.lr * (
                    parameter.grad / (torch.sqrt(accumulator) + self.eps)
                )


class Adam(Optimizer):
    def __init__(
        self,
        params: list[torch.Tensor],
        lr: float,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        super().__init__(params, lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m = []
        self.v = []
        for p in self.params:
            self.m.append(torch.zeros_like(p))
            self.v.append(torch.zeros_like(p))

    def step(self) -> None:
        self.t += 1
        for p, v, m in zip(self.params, self.v, self.m):
            grad = p.grad
            if grad is None:
                continue
            with torch.no_grad():
                grad += self.weight_decay * p
                m *= self.beta1
                m += (1.0 - self.beta1) * grad

                v *= self.beta2
                v += (1.0 - self.beta2) * grad**2

                m_hat = m / (1.0 - torch.pow(self.beta1, torch.tensor(self.t)))
                v_hat = v / (1.0 - torch.pow(self.beta2, torch.tensor(self.t)))

                p -= self.lr * (m_hat / (torch.sqrt(v_hat) + self.eps))


class AdamW(Adam):
    def step(self) -> None:
        self.t += 1
        for p, v, m in zip(self.params, self.v, self.m):
            grad = p.grad
            assert grad is not None
            with torch.no_grad():
                m *= self.beta1
                m += (1.0 - self.beta1) * grad

                v *= self.beta2
                v += (1.0 - self.beta2) * grad**2

                m_hat = m / (1.0 - torch.pow(self.beta1, torch.tensor(self.t)))
                v_hat = v / (1.0 - torch.pow(self.beta2, torch.tensor(self.t)))

                p -= self.lr * (m_hat / (torch.sqrt(v_hat) + self.eps))
                p -= self.lr * self.weight_decay * p
