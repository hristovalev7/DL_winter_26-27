class _OverwritingValue:
    def __init__(self, data: float, label: str = "", grad: float = 0.0):
        self.data = data
        self._prev = set()
        self._op = ""
        self.label = label
        self.grad = grad
        self._backward = lambda: None

    def __repr__(self) -> str:
        return f"_OverWritingValue(data={self.data})"

    def __add__(self, other):
        result = _OverwritingValue(self.data + other.data)
        result._prev.add(self)
        result._prev.add(other)
        result._op = "+"

        def backward_add():
            self.grad = result.grad
            other.grad = result.grad

        result._backward = backward_add
        return result


def main():
    a = _OverwritingValue(3.0, "a")
    b = a + a
    b.grad = 1.0
    b._backward()
    print(f"b.data = {b.data}")
    print(f"a.grad = {a.grad}")
