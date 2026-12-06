from __future__ import annotations

from typing import TYPE_CHECKING

import graphviz

if TYPE_CHECKING:
    from dl_lib.engine.value import Value


def trace(root: Value) -> tuple[set[Value], set[tuple[Value, Value]]]:
    nodes = set()
    edges = set()
    _dfs_trace(root, nodes, edges)
    return nodes, edges


def _dfs_trace(node: Value, nodes: set[Value], edges: set[tuple[Value, Value]]) -> None:
    if node in nodes:
        return
    nodes.add(node)
    for child in node._prev:
        edges.add((child, node))
        _dfs_trace(child, nodes, edges)


def draw_dot(root: Value):
    dot = graphviz.Digraph(graph_attr={"rankdir": "LR"})
    (nodes, edges) = trace(root)
    for node in nodes:
        node_name = str(id(node))
        dot.node(
            name=node_name,
            label=f"{{ {node.label} | data: {node.data:.4f} | grad: {node.grad:.4f} }}",
            shape="record",
        )

        if node._op:
            op_node_name = node_name + node._op
            dot.node(name=op_node_name, label=node._op)
            dot.edge(op_node_name, node_name)

    for child, parent in edges:
        child_name = str(id(child))
        parent_name = str(id(parent))
        op_node_name = parent_name + parent._op
        dot.edge(child_name, op_node_name)

    return dot


def top_sort(root: Value) -> list[Value]:
    visited = set()
    stack = []
    _dfs_top_sort(root, visited, stack)
    return stack


def _dfs_top_sort(root: Value, visited: set[Value], stack: list[Value]):
    if root in visited:
        return
    visited.add(root)
    for child in root._prev:
        _dfs_top_sort(child, visited, stack)
    stack.append(root)
