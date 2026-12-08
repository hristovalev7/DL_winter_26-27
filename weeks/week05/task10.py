from torch import tensor

from dl_lib.nn.activations import Sigmoid


def main():
    x = tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
    sigmoid = Sigmoid()
    print(f"sigmoid(x) = {sigmoid(x)}")
