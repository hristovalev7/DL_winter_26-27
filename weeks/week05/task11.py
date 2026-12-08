from torch import tensor

from dl_lib.nn.activations import Tanh


def main():
    x = tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
    tanh = Tanh()
    print(f"x = {x}")
    print(f"tanh(x) = {tanh(x)}")
