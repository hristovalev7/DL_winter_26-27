from dl_lib.engine.mlp import Neuron
from dl_lib.engine.value import Value


def main():
    neuron = Neuron(3)
    x = [Value(2.0), Value(3.0), Value(-1.0)]
    print(f"neuron.w = {neuron.w}")
    print(f"neuron.b = {neuron.b}")
    print(f"neuron(x) = {neuron(x)}")
