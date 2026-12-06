from dl_lib.engine.value import Value


def main():
    learning_rate = 0.01
    a = Value(2.0, "a")
    b = Value(-3.0, "b")
    e = a * b
    e.label = "e"
    c = Value(10.0, "c")
    d = e + c
    d.label = "d"
    f = Value(5.0, "f")
    output = d * f
    output.label = "output"

    output.grad = 1.0
    f.grad = d.data * output.grad
    d.grad = f.data * output.grad
    e.grad = d.grad
    c.grad = d.grad
    a.grad = b.data * e.grad
    b.grad = a.data * e.grad

    print(f"L before step: {output.data}")
    gradient_descent_step(a, b, c, f, learning_rate)
    e = a * b
    d = e + c
    output = d * f
    print(f"L after step: {output.data}")


def gradient_descent_step(a: Value, b: Value, c: Value, f: Value, learning_rate: float):
    a.data = a.data - learning_rate * a.grad
    b.data = b.data - learning_rate * b.grad
    c.data = c.data - learning_rate * c.grad
    f.data = f.data - learning_rate * f.grad
