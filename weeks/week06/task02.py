from torch import tensor

from dl_lib.optim.optimizers import SGD


def main():
    p = tensor([1.0, 2.0], requires_grad=True)
    p.grad = tensor([1.0, 2.0])
    sgd = SGD([p], 0.01)
    print(f"Before step: p = {p}")
    sgd.step()
    print(f"After step: p = {p}")
