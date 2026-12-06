import numpy as np

from dl_lib.activations.functional import tanh
from dl_lib.engine.graph import top_sort


class Value:
    def __init__(self, data: float, label: str = "", grad: float = 0.0):
        self.data = data
        self._prev = set()
        self._op = ""
        self.label = label
        self.grad = grad
        self._backward = lambda: None

    def __repr__(self) -> str:
        return f"Value(data={self.data})"

    def __add__(self, other):
        if not isinstance(other, Value):
            other = Value(other)
        result = Value(self.data + other.data)
        result._prev.add(self)
        result._prev.add(other)
        result._op = "+"

        def backward_add():
            self.grad = self.grad + result.grad
            other.grad = other.grad + result.grad

        result._backward = backward_add
        return result

    def __radd__(self, other: float):
        other_value = Value(other)
        return self + other_value

    def __mul__(self, other):
        if not isinstance(other, Value):
            other = Value(other)
        result = Value(self.data * other.data)
        result._prev.add(self)
        result._prev.add(other)
        result._op = "*"

        def backward_mul():
            self.grad = self.grad + other.data * result.grad
            other.grad = other.grad + self.data * result.grad

        result._backward = backward_mul
        return result

    def __rmul__(self, other: float):
        other_value = Value(other)
        return self * other_value

    def tanh(self):
        data = tanh(np.array([self.data]))
        result = Value(data[0])
        result._op = "tanh"
        result._prev = {self}

        def backward_tanh():
            self.grad = self.grad + (1 - result.data ** 2) * result.grad

        result._backward = backward_tanh
        return result

    def __pow__(self, power):
        data = pow(self.data, power)
        result = Value(data)
        result._op = "**"
        result._prev = {self}

        def backward_pow():
            self.grad = self.grad + power * pow(self.data, power - 1) * result.grad

        self._backward = backward_pow
        return result

    def __truediv__(self, other):
        return self * (other ** -1)

    def exp(self):
        exponent = np.exp(self.data)
        result = Value(exponent)
        result._op = "exp"
        result._prev = {self}

        def backward_exp():
            self.grad = self.grad + exponent * result.grad

        result._backward = backward_exp
        return result

    def backward(self):
        self.grad = 1.0
        nodes = top_sort(self)
        nodes.reverse()
        for node in nodes:
            node._backward()
