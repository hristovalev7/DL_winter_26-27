import numpy as np

from dl_lib.activations.functional import sigmoid
from dl_lib.perceptron.functional import initialize_weights


class Xor:
    def __init__(self, low=0, high=1, seed=42):
        parameters = initialize_weights(low, high, 9, seed)
        self.hidden_weights = parameters[0:4].reshape(2, 2)
        self.hidden_bias = parameters[4:6]
        self.output_weights = parameters[6:8]
        self.output_bias = parameters[8]

    def forward(self, x: np.ndarray):
        assert x.shape == (2,)
        hidden_output = sigmoid(self.hidden_weights @ x + self.hidden_bias)
        return sigmoid(hidden_output @ self.output_weights + self.output_bias)


def forward(model: Xor, x1, x2):
    return model.forward(np.array([x1, x2]))
