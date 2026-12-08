import torch

from dl_lib.nn.module import Module


class Sequential(Module):
    def __init__(self, *modules: Module):
        self.modules = list(modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = x
        for m in self.modules:
            result = m(result)
        return result

    def append(self, m: Module) -> None:
        self.modules.append(m)

    def extend(self, modules: list[Module]) -> None:
        self.modules.extend(modules)

    def insert(self, i: int, m: Module) -> None:
        self.modules.insert(i, m)

    def train(self):
        self.training = True
        for m in self.modules:
            m.train()
        return self

    def eval(self):
        self.training = False
        for m in self.modules:
            m.eval()
        return self

    def parameters(self):
        result = []
        for m in self.modules:
            result.extend(m.parameters())
        return result
