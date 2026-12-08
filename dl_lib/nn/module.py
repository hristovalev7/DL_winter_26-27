from abc import ABC, abstractmethod

import torch


class Module(ABC):
    training = True

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma no cover
        pass

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)

    def train(self):
        self.training = True
        return self

    def eval(self):
        self.training = False
        return self

    def parameters(self):
        return []
