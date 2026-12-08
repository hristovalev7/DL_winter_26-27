from torch import tensor

from dl_lib.nn.activations import LeakyReLU


def main():
    x = tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    leaky_relu = LeakyReLU()
    print(f"x = {x}")
    print(f"leaky_relu(x) = {leaky_relu(x)}")
