from torch import tensor

from dl_lib.nn.activations import ReLU, Tanh
from dl_lib.nn.sequential import Sequential


def main():
    x = tensor([-2.0, 2.0])
    sequential = Sequential(ReLU(), Tanh())
    print(f"x = {x}")
    print(f"sequential(x) = {sequential(x)}")
