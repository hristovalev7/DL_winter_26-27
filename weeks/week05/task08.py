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
    epochs = 20
    learning_rate = 0.05
    for epoch in range(epochs):
        grad_sum = 0.0
        mse_loss = Value(0.0)
        predictions = []
        network_parameters = neuron_network.parameters()
        for parameter in network_parameters:
            parameter.grad = 0.0
        for x, y in dataset:
            prediction_i = neuron_network(x)
            assert isinstance(prediction_i, Value)
            predictions.append(prediction_i)
            mse_loss = mse_loss + (prediction_i + (-1) * y) ** 2
        mse_loss.backward()
        for parameter in network_parameters:
            parameter.data = parameter.data - learning_rate * parameter.grad
            grad_sum = grad_sum + abs(parameter.grad)
        print(f"epoch {epoch}: loss={mse_loss}, sum|grad| == {grad_sum}")
