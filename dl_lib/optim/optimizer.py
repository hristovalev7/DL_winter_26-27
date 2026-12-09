from abc import ABC

import torch


class Optimizer(ABC):
    def __init__(self, params: torch.Tensor, lr: float):
        self.params = params
        self.lr = lr
