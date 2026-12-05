from dl_lib.engine.graph import draw_dot
from dl_lib.engine.value import Value


def main():
    a = Value(2, "a")
    b = Value(-3, "b")
    e = a * b
    e.label = "e"
    c = Value(10, "c")
    d = e + c
    d.label = "d"
    f = Value(5, "f")
    output = d * f
    output.label = "output"
    print(f"output = {output}")
    print(f"output.grad = {output.grad}")
    print(f"d.grad = {d.grad}")
    dot = draw_dot(output)
    dot.render("w04_graph", format="svg", view=True, cleanup=True)
