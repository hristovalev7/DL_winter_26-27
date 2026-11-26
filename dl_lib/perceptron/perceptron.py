import numpy as np

from dl_lib.perceptron.functional import initialize_weights


class Perceptron:
    def __init__(
        self,
        number_of_inputs,
        low=0.0,
        high=1.0,
        seed=42,
        use_bias=False,
        activation=None,
    ):
        self.use_bias = use_bias
        self.activation = activation
        if use_bias:
            parameters = initialize_weights(low, high, number_of_inputs + 1, seed)
            self.weights = parameters[0:number_of_inputs]
            self.bias = parameters[number_of_inputs]
        else:
            self.weights = initialize_weights(low, high, number_of_inputs, seed)
            self.bias = 0.0

    def forward(self, inputs: np.ndarray):
        if self.activation is not None:
            return self.activation(self.weights @ inputs + self.bias)

        return self.weights @ inputs + self.bias
