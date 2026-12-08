from torch import tensor

from dl_lib.nn.activations import ReLU


def main():
    x = tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    relu = ReLU()
    print(f"x = {x}")
    print(f"relu(x) = {relu(x)}")
