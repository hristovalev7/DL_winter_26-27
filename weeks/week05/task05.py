from dl_lib.engine.mlp import MLP


def main():
    neuron_network = MLP(3, [4, 4, 1])
    parameters = neuron_network.parameters()
    print(f"Number of parameters: {len(parameters)}")
    print(f"First three parameters: {parameters[0:3]}")

