from dl_lib.perceptron.functional import initialize_weights


class Perceptron:
    def __init__(self, number_of_inputs, low=0., high=1., seed=42, use_bias=False, activation=None):
        self.use_bias = use_bias
        self.activation = activation
        self.weights = initialize_weights(low, high, number_of_inputs, seed)
        if use_bias:
            self.bias = initialize_weights(low, high, 1, seed)
        else:
            self.bias = 0.
