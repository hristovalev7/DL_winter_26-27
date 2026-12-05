from dl_lib.engine.value import Value


def main():
    a = Value(2.0)
    b = Value(-3.0)
    c = Value(10.0)
    print(a)
    print(b)
    print(c)
    print(a + b)
    print(a * b)
    print(a * b + c)
