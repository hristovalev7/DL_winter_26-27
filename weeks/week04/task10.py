from dl_lib.engine.value import Value


def main():
    a = Value(7, "a")
    b = Value(-8, "b")
    c = a + b
    c.label = "c"
    c.backward()
    print(c)
    print(f"a.grad = {a.grad}")
    print(f"b.grad = {b.grad}")
