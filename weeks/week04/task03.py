from dl_lib.engine.graph import trace, draw_dot
from dl_lib.engine.value import Value


def main():
    a = Value(-3.0)
    b = Value(2.0)
    c = a * b
    d = Value(10.0)
    e = c + d
    (nodes, edges) = trace(e)
    print(f"Number of nodes: {len(nodes)}")
    print(f"Number of edges: {len(edges)}")
    dot = draw_dot(e)
    dot.render("w04_graph", format="svg", view=True, cleanup=True)
