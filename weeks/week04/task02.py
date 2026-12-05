from dl_lib.engine.value import Value


def main():
    a = Value(2.0)
    b = Value(-3.0)
    c = Value(10.0)
    e = a * b
    d = c + e
    print(d)
    print(f"d._op = '{d._op}'")
    print(f"d._prev = {d._prev}")
    print(e)
    print(f"e._op = {e._op}")
    print(f"e._prev = {e._prev}")

