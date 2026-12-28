"""Automatic differentiation on matrices: the reverse mode, the forward mode and checkpointing.

Every operation returns a node that stores its value, its parents and two linear maps:
pull carries an adjoint from the node to its parents (vector-Jacobian product), and
push carries tangents from the parents to the node (Jacobian-vector product).
Scalars are 1x1 matrices.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass(eq=False)  # nodes are compared by identity, so they can be keys of a dictionary
class Node:
    name: str
    value: Array
    parents: tuple[Node, ...] = ()
    pull: Callable[[Array], tuple[Array, ...]] = field(default=lambda _: ())
    push: Callable[[tuple[Array, ...]], Array] | None = None


def leaf(value: object, name: str = "input") -> Node:
    return Node(name, np.atleast_2d(np.asarray(value, dtype=np.float64)))


def reduce_to(grad: Array, shape: tuple[int, ...]) -> Array:
    """A value that was broadcast contributes to several outputs, so its adjoints are summed."""
    for axis in (0, 1):
        if shape[axis] == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis, keepdims=True)
    return grad


def add(a: Node, b: Node) -> Node:
    return Node("add", a.value + b.value, (a, b),
                lambda g: (reduce_to(g, a.value.shape), reduce_to(g, b.value.shape)),
                lambda t: t[0] + t[1])


def sub(a: Node, b: Node) -> Node:
    return Node("sub", a.value - b.value, (a, b),
                lambda g: (reduce_to(g, a.value.shape), reduce_to(-g, b.value.shape)),
                lambda t: t[0] - t[1])


def mul(a: Node, b: Node) -> Node:
    """Element-wise product."""
    return Node("mul", a.value * b.value, (a, b),
                lambda g: (reduce_to(g * b.value, a.value.shape),
                           reduce_to(g * a.value, b.value.shape)),
                lambda t: t[0] * b.value + a.value * t[1])


def div(a: Node, b: Node) -> Node:
    out = a.value / b.value
    return Node("div", out, (a, b),
                lambda g: (reduce_to(g / b.value, a.value.shape),
                           reduce_to(-g * out / b.value, b.value.shape)),
                lambda t: (t[0] - out * t[1]) / b.value)


def matmul(a: Node, b: Node) -> Node:
    return Node("matmul", a.value @ b.value, (a, b),
                lambda g: (g @ b.value.T, a.value.T @ g),
                lambda t: t[0] @ b.value + a.value @ t[1])


def transpose(a: Node) -> Node:
    return Node("transpose", a.value.T, (a,), lambda g: (g.T,), lambda t: t[0].T)


def total(a: Node) -> Node:
    """Sum of all elements, a scalar."""
    return Node("total", a.value.sum(keepdims=True), (a,),
                lambda g: (g * np.ones_like(a.value),), lambda t: t[0].sum(keepdims=True))


def elementwise(name: str, a: Node, value: Array, slope: Array) -> Node:
    """The Jacobian is diagonal, so both modes multiply by the derivative of each element."""
    return Node(name, value, (a,), lambda g: (g * slope,), lambda t: t[0] * slope)


def exp(a: Node) -> Node:
    out = np.exp(a.value)
    return elementwise("exp", a, out, out)


def log(a: Node) -> Node:
    return elementwise("log", a, np.log(a.value), 1 / a.value)


def sin(a: Node) -> Node:
    return elementwise("sin", a, np.sin(a.value), np.cos(a.value))


def cos(a: Node) -> Node:
    return elementwise("cos", a, np.cos(a.value), -np.sin(a.value))


def tanh(a: Node) -> Node:
    out = np.tanh(a.value)
    return elementwise("tanh", a, out, 1 - out * out)


def sigmoid(a: Node) -> Node:
    # Both branches have a nonpositive exponent, so neither overflows.
    e = np.exp(-np.abs(a.value))
    out = np.where(a.value >= 0, 1 / (1 + e), e / (1 + e))
    return elementwise("sigmoid", a, out, out * (1 - out))


def relu(a: Node) -> Node:
    return elementwise("relu", a, np.maximum(a.value, 0), (a.value > 0).astype(float))


def cross_entropy(scores: Node, labels: list[int]) -> Node:
    """Mean cross-entropy of the softmax of each row, as one operation.

    The derivative with respect to the scores is p - onehot(label), so the logarithm of a
    probability that underflows to 0 never occurs.
    """
    z = scores.value - scores.value.max(1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(1, keepdims=True))
    rows = np.arange(len(labels))
    slope = np.exp(log_p)
    slope[rows, labels] -= 1
    slope /= len(labels)
    return Node("cross_entropy", np.array([[-log_p[rows, labels].mean()]]), (scores,),
                lambda g: (g * slope,), lambda t: (t[0] * slope).sum(keepdims=True))


def evaluation_order(output: Node) -> list[Node]:
    """Every node after its parents. The stack replaces recursion, which fails on deep graphs."""
    order: list[Node] = []
    done: set[Node] = set()
    stack = [(output, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
        elif node not in done:
            done.add(node)
            stack.append((node, True))
            stack.extend((p, False) for p in reversed(node.parents))
    return order


def adjoints(output: Node, seed: Array | None = None) -> dict[Node, Array]:
    """Reverse mode: the derivative of the output with respect to every node, in one sweep."""
    grad = {output: np.ones_like(output.value) if seed is None else seed}
    for node in reversed(evaluation_order(output)):
        for parent, part in zip(node.parents, node.pull(grad[node]), strict=True):
            grad[parent] = grad[parent] + part if parent in grad else part
    return grad


def tangents(output: Node, seeds: dict[Node, Array]) -> dict[Node, Array]:
    """Forward mode: the derivative of every node along one direction of the inputs."""
    dot: dict[Node, Array] = {}
    for node in evaluation_order(output):
        if node.push is None:
            dot[node] = seeds.get(node, np.zeros_like(node.value))
        else:
            dot[node] = node.push(tuple(dot[p] for p in node.parents))
    return dot


def finite_difference(f: Callable[[Array], float], x: Array, h: float = 1e-5) -> Array:
    """Central differences: two evaluations per element."""
    out = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        step = np.zeros_like(x)
        step[i] = h
        out[i] = (f(x + step) - f(x - step)) / (2 * h)
    return out


@dataclass
class ChainCost:
    evaluations: int  # number of layer evaluations, including the repeated ones
    stored: int       # largest number of states held at the same time


def chain_gradient(layers: Sequence[Callable[[Node], Node]], x: Array, every: int
                   ) -> tuple[Array, ChainCost]:
    """Gradient of the sum of the last state of a chain, with a checkpoint every few layers.

    The first sweep keeps only the input of each segment. The backward sweep evaluates one
    segment again, differentiates it and discards it.
    """
    starts = range(0, len(layers), every)
    checkpoints = []
    state = x
    for at in starts:
        checkpoints.append(state)
        for layer in layers[at:at + every]:
            state = layer(leaf(state)).value
    evaluations, stored = len(layers), 0
    grad = np.ones_like(state)
    for at in reversed(starts):
        first = node = leaf(checkpoints[-1])
        segment = layers[at:at + every]
        for layer in segment:
            node = layer(node)
        evaluations += len(segment)
        # The checkpoint of this segment is its first state, so it is counted once.
        stored = max(stored, len(checkpoints) + len(segment))
        checkpoints.pop()
        grad = adjoints(node, grad)[first]
    return grad, ChainCost(evaluations, stored)
