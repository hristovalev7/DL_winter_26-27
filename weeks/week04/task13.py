from dl_lib.engine.value import Value


def main():
    a = Value(2.0)
    print(f"a + 1.0 = {a + 1.0}")
    print(f"1.0 + a = {1.0 + a}")
    print(f"a * 2.0 = {a * 2.0}")
    print(f"2.0 * a = {2.0 * a}")
    print(f"a ** 2.0 = {a ** 2.0}")
    print(f"a / 2.0 = {a / 2.0}")
    print(f"a.exp() = {a.exp()}")
