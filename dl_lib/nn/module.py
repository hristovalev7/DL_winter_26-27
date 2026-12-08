from abc import ABC, abstractclassmethod

import torch


class Module(ABC):
    training = True

    @abstractclassmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pass

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)

    def train(self):
        Module.training = True
        return self

    def eval(self):
        Module.training = False
        return self
