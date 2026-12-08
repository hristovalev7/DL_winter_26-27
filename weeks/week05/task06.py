from dl_lib.engine.mlp import MLP
from dl_lib.engine.value import Value


def main():
    dataset = [
        ([Value(2.0), Value(3.0), Value(-1.0)], Value(1.0)),
        ([Value(3.0), Value(-1.0), Value(0.5)], Value(-1.0)),
        ([Value(0.5), Value(1.0), Value(1.0)], Value(-1.0)),
        ([Value(1.0), Value(1.0), Value(-1.0)], Value(1.0)),
    ]
    neuron_network = MLP(3, [4, 4, 1])
    mse_loss = 0.0
    predictions = []
    for x, y in dataset:
        prediction_i = neuron_network(x)
        assert isinstance(prediction_i, Value)
        predictions.append(prediction_i)
        mse_loss = mse_loss + (prediction_i + (-1) * y) ** 2
    print(f"Predictions: {predictions}")
    print(f"MSE loss: {mse_loss}")
