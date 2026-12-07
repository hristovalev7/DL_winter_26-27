from dl_lib.engine.mlp import Layer
from dl_lib.engine.value import Value


def main():
    layer = Layer(3, 4)
    x = [Value(2.0), Value(3.0), Value(-1.0)]
    print(f"layer(x) = {layer(x)}")
    print(f"Number of neurons: {len(layer.neurons)}")
