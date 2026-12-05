from dl_lib.engine.value import Value


def calc(a: Value, b: Value, c: Value, f: Value) -> Value:
    e = a * b
    d = e + c
    return d * f


def manual_der(a: Value, b: Value, c: Value, f: Value):
    epsilon = 1e-7
    plus_a = Value(a.data + epsilon)
    minus_a = Value(a.data - epsilon)
    plus_b = Value(b.data + epsilon)
    minus_b = Value(b.data - epsilon)
    plus_c = Value(c.data + epsilon)
    minus_c = Value(c.data - epsilon)
    plus_f = Value(f.data + epsilon)
    minus_f = Value(f.data - epsilon)
    a_grad = (calc(plus_a, b, c, f).data - calc(minus_a, b, c, f).data) / (2 * epsilon)
    b_grad = (calc(a, plus_b, c, f).data - calc(a, minus_b, c, f).data) / (2 * epsilon)
    c_grad = (calc(a, b, plus_c, f).data - calc(a, b, minus_c, f).data) / (2 * epsilon)
    f_grad = (calc(a, b, c, plus_f).data - calc(a, b, c, minus_f).data) / (2 * epsilon)
    print(f"Numerical gradients: a={a_grad}, b={b_grad}, c={c_grad}, f={f_grad}")


def main():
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

    print(f"Manual gradients: a={a.grad}, b={b.grad}, c={c.grad}, f={f.grad}")
    manual_der(a, b, c, f)
