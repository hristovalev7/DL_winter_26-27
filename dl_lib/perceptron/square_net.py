from dl_lib.activations.functional import sigmoid
from dl_lib.perceptron.functional import initialize_weights


class SquareNet:
    def __init__(self, hidden_units=12, low=-1, high=1, seed=42):
        weights = initialize_weights(low, high, hidden_units * 2 + hidden_units + 1, seed)
        self.hidden_weights = weights[0:hidden_units]
        self.hidden_bias = weights[hidden_units:hidden_units * 2]
        self.output_weights = weights[hidden_units * 2:hidden_units * 2 + hidden_units]
        self.output_bias = weights[hidden_units * 2 + hidden_units]

    def forward(self, x):
        hidden_output = sigmoid(self.hidden_weights * x + self.hidden_bias)
        return self.output_weights @ hidden_output + self.output_bias
