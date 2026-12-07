import random

from dl_lib.engine.value import Value


class Neuron:
    def __init__(self, n_inputs, rng=None):
        if rng is None:
            rng = random.Random(42)
        self.w = [Value(rng.uniform(-1, 1)) for _ in range(n_inputs)]
        self.b = Value(rng.uniform(-1, 1))

    def __call__(self, inputs: list[Value]) -> Value:
        wighted_sum = 0
        for x_i, w_i in zip(inputs, self.w):
            wighted_sum = wighted_sum + x_i * w_i
        wighted_sum = wighted_sum + self.b
        return wighted_sum.tanh()

    def parameters(self) -> list[Value]:
        return self.w + [self.b]


class Layer:
    def __init__(self, n_inputs, n_outputs, rng=None):
        if rng is None:
            rng = random.Random(42)

        neurons = []
        for i in range(n_outputs):
            neurons.append(Neuron(n_inputs, rng))
        self.neurons = neurons

    def __call__(self, inputs: list[Value]) -> list[Value]:
        outputs = []
        for neuron in self.neurons:
            outputs.append(neuron(inputs))
        return outputs

    def parameters(self) -> list[Value]:
        result = []
        for neuron in self.neurons:
            result = result + neuron.parameters()
        return result


class MLP:
    def __init__(self, n_inputs: int, n_outputs: list[int], rng=None):
        if rng is None:
            rng = random.Random(42)

        layers = [Layer(n_inputs, n_outputs[0], rng)]
        for i in range(1, len(n_outputs)):
            layers.append(Layer(n_outputs[i - 1], n_outputs[i], rng))

        self.layers = layers

    def __call__(self, inputs: list[Value]) -> list[Value] | Value:
        result = inputs
        for layer in self.layers:
            result = layer(result)
        if len(result) == 1:
            return result[0]
        return result

    def parameters(self) -> list[Value]:
        result = []
        for layer in self.layers:
            result = result + layer.parameters()
        return result
