class Value:
    def __init__(self, data: float, label: str = ""):
        self.data = data
        self._prev = set()
        self._op = ""
        self.label = label

    def __repr__(self) -> str:
        return f"Value(data={self.data})"

    def __add__(self, other):
        result = Value(self.data + other.data)
        result._prev.add(self)
        result._prev.add(other)
        result._op = "+"
        return result

    def __mul__(self, other):
        result = Value(self.data * other.data)
        result._prev.add(self)
        result._prev.add(other)
        result._op = "*"
        return result
