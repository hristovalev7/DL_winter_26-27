from dl_lib.perceptron.functional import initialize_weights


class SquareNet:
    def __init__(self, hidden_units, low=-1, high=1, seed=42):
        weights = initialize_weights(low, high, hidden_units * 2 + hidden_units + 1, seed)
        self.hidden_weights = weights[0:hidden_units]
        self.hidden_bias = weights[hidden_units:hidden_units * 2]
        self.output_weights = weights[hidden_units * 2:hidden_units * 2 + hidden_units]
        self.output_bias = weights[hidden_units * 2 + hidden_units]
