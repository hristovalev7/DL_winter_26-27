from dl_lib.engine.value import Value


def main():
    x1_1 = Value(2.0, "x1_1", 0.0)
    w1_1 = Value(-3.0, "w1_1", 0.0)
    z11_1 = x1_1 * w1_1
    z11_1.label = "x1_1*w1_1"

    x2_1 = Value(0.0, "x2_1", 0.0)
    w2_1 = Value(1.0, "w2_1", 0.0)
    z12_1 = x2_1 * w2_1
    z12_1.label = "x2_1*w2_1"

    z21_1 = z11_1 + z12_1
    z21_1.label = z11_1.label + " + " + z12_1.label
    b_1 = Value(6.8813735870195432, "b_1", 0.0)

    logit_1 = z21_1 + b_1
    logit_1.label = "logit_1"

    output_builtin = logit_1.tanh()
    output_builtin.backward()
    ######################################################################

    x1_2 = Value(2.0, "x1_2", 0.0)
    w1_2 = Value(-3.0, "w1_2", 0.0)
    z11_2 = x1_2 * w1_2
    z11_2.label = "x1_2*w1_2"

    x2_2 = Value(0.0, "x2_2", 0.0)
    w2_2 = Value(1.0, "w2_2", 0.0)
    z12_2 = x2_2 * w2_2
    z12_2.label = "x2_2*w2_2"

    z21_2 = z11_2 + z12_2
    z21_2.label = z11_2.label + " + " + z12_2.label
    b_2 = Value(6.8813735870195432, "b_2", 0.0)

    logit_2 = z21_2 + b_2
    logit_2.label = "logit_2"
    output_decomposition = tanh_for_task(logit_2)
    output_decomposition.backward()

    print(f"o (decomposed) = {output_decomposition}")
    print(f"x1.grad (decomposed) = {x1_2.grad}")
    print(f"w1.grad (decomposed) = {w1_2.grad}")
    print(f"o (built-in tanh) = {output_builtin}")
    print(f"x1.grad (built-in tanh) = {x1_1.grad}")
    print(f"w1.grad (built-in tanh) = {w1_1.grad}")


def tanh_for_task(x: Value) -> Value:
    power = 2 * x
    return (power.exp() + (-1)) / (power.exp() + 1)
