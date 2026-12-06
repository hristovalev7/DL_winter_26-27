from dl_lib.engine.value import Value


def main():
    a = Value(3.0, "a")
    b = a + a
    b.grad = 1.0
    b._backward()
    print(b)
    print(f"a.grad = {a.grad}")
