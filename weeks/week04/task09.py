import numpy as np

from dl_lib.activations.functional import tanh
from dl_lib.engine.graph import draw_dot
from dl_lib.engine.value import Value


def main():
    x1 = Value(2.0, "x1", 0.0)
    w1 = Value(-3.0, "w1", 0.0)
    z11 = x1 * w1
    z11.label = "x1*w1"

    x2 = Value(0.0, "x2", 0.0)
    w2 = Value(1.0, "w2", 0.0)
    z12 = x2 * w2
    z12.label = "x2*w2"

    z21 = z11 + z12
    z21.label = z11.label + " + " + z12.label
    b = Value(6.8813735870195432, "b", 0.0)

    logit = z21 + b
    logit.label = "logit"

    o = logit.tanh()
    o.label = "o"

    o.grad = 1.0
    logit.grad = 1 - tanh(np.array([logit.data]))[0] ** 2
    b.grad = logit.grad
    z21.grad = logit.grad
    z12.grad = z21.grad
    z11.grad = z21.grad

    w2.grad = x2.data * z12.grad
    x2.grad = w2.data * z12.grad
    w1.grad = x1.data * z11.grad
    x1.grad = w1.data * z11.grad

    print(f"x1.grad = {x1.grad}")
    print(f"w1.grad = {w1.grad}")
    print(f"x2.grad = {x2.grad}")
    print(f"w2.grad = {w2.grad}")
    dot = draw_dot(o)
    dot.render("w04_t09_graph", format="svg", view=True, cleanup=True)
