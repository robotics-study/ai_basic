from collections.abc import Callable

import numpy as np
import pytest

from ai.foundations import autodiff as ad
from ai.foundations import mlp
from ai.foundations.points import sample
from ai.foundations.rng import Rng

UNARY = [ad.exp, ad.log, ad.sin, ad.cos, ad.tanh, ad.sigmoid, ad.relu, ad.transpose, ad.total]
BINARY = [ad.add, ad.sub, ad.mul, ad.div]


def check(build: Callable[..., ad.Node], *values: ad.Array) -> None:
    """Both modes against each other and against central differences."""
    rng = np.random.default_rng(5)
    leaves = [ad.leaf(v) for v in values]
    out = build(*leaves)
    seed = rng.normal(size=out.value.shape)
    dots = {n: rng.normal(size=n.value.shape) for n in leaves}
    grad = ad.adjoints(out, seed)
    pushed = ad.tangents(out, dots)[out]
    # <u, J v> = <J^T u, v>
    assert (seed * pushed).sum() == pytest.approx(sum((grad[n] * dots[n]).sum() for n in leaves))
    for i, n in enumerate(leaves):
        def f(v: ad.Array, i: int = i) -> float:
            moved = [ad.leaf(v if j == i else m.value) for j, m in enumerate(leaves)]
            return float((build(*moved).value * seed).sum())
        np.testing.assert_allclose(grad[n], ad.finite_difference(f, n.value), atol=1e-7)


@pytest.mark.parametrize("op", UNARY)
def test_unary_operations(op: Callable[[ad.Node], ad.Node]) -> None:
    check(op, np.random.default_rng(0).uniform(0.2, 2, (3, 4)))


@pytest.mark.parametrize("op", BINARY)
@pytest.mark.parametrize("shape", [(3, 4), (1, 4), (3, 1), (1, 1)])
def test_binary_operations_with_broadcasting(op: Callable[..., ad.Node],
                                             shape: tuple[int, int]) -> None:
    rng = np.random.default_rng(1)
    a, b = rng.uniform(0.5, 2, (3, 4)), rng.uniform(0.5, 2, shape)
    check(op, a, b)
    check(op, b, a)


def test_matmul_and_cross_entropy() -> None:
    rng = np.random.default_rng(2)
    check(ad.matmul, rng.normal(size=(3, 4)), rng.normal(size=(4, 2)))
    check(lambda s: ad.cross_entropy(s, [1, 0, 4]), rng.normal(size=(3, 5)))
    huge = ad.leaf([[1000.0, -1000]])
    loss = ad.cross_entropy(huge, [1])
    assert loss.value[0, 0] == pytest.approx(2000)
    np.testing.assert_allclose(ad.adjoints(loss)[huge], [[1, -1]])


def test_sigmoid_and_its_slope_are_finite_everywhere() -> None:
    x = ad.leaf([[-1000.0, 0, 1000]])
    y = ad.sigmoid(x)
    np.testing.assert_allclose(y.value, [[0, 0.5, 1]])
    np.testing.assert_allclose(ad.adjoints(y)[x], [[0, 0.25, 0]])


def test_worked_example() -> None:
    """f = x1 tanh(x1 x2 + x2) at (1, 0.5): both inputs are used twice."""
    x1, x2 = ad.leaf(1.0), ad.leaf(0.5)
    v = ad.add(ad.mul(x1, x2), x2)
    f = ad.mul(x1, ad.tanh(v))
    grad = ad.adjoints(f)
    slope = 1 - np.tanh(1) ** 2
    assert grad[x1][0, 0] == pytest.approx(np.tanh(1) + slope * 0.5)
    assert grad[x2][0, 0] == pytest.approx(slope * 2)
    along = ad.tangents(f, {x1: np.ones((1, 1))})[f]  # the other input keeps the tangent 0
    assert along[0, 0] == pytest.approx(grad[x1][0, 0])


def test_agrees_with_backpropagation_written_by_layers() -> None:
    x, y = sample("xor", 20, 1)
    spec = mlp.Spec((2, 5, 4, 1), "tanh")
    params = mlp.init(spec, Rng(3))
    trace = mlp.forward(spec, params, x)
    loss, d = mlp.squared_loss(trace.z[-1], y)
    want, delta = mlp.backward(spec, params, trace, d)
    nodes = {k: ad.leaf(v, k) for k, v in params.items()}
    a: ad.Node = ad.leaf(x)
    sums = []
    for k in (1, 2, 3):
        z = ad.add(ad.matmul(a, ad.transpose(nodes[f"W{k}"])), nodes[f"b{k}"])
        sums.append(z)
        a = ad.tanh(z)
    gap = ad.sub(sums[-1], ad.leaf(y))
    out = ad.mul(ad.total(ad.mul(gap, gap)), ad.leaf(0.5 / len(x)))
    assert out.value[0, 0] == pytest.approx(loss)
    grad = ad.adjoints(out)
    for name, node in nodes.items():
        np.testing.assert_allclose(grad[node], want[name], atol=1e-12)
    for k, z in enumerate(sums, 1):
        np.testing.assert_allclose(grad[z], delta[k], atol=1e-12)


def test_deep_graphs_do_not_exhaust_the_stack() -> None:
    x = node = ad.leaf(1.0)
    for _ in range(5000):
        node = ad.add(node, x)
    assert ad.adjoints(node)[x][0, 0] == 5001


@pytest.mark.parametrize("every", [1, 3, 4, 16, 100])
def test_checkpointing_changes_the_cost_but_not_the_gradient(every: int) -> None:
    rng = np.random.default_rng(6)
    length, x = 16, rng.normal(size=(2, 3))
    weights = [ad.leaf(rng.normal(size=(3, 3))) for _ in range(length)]
    layers = [lambda a, w=w: ad.tanh(ad.matmul(a, w)) for w in weights]
    node = first = ad.leaf(x)
    for layer in layers:
        node = layer(node)
    grad, cost = ad.chain_gradient(layers, x, every)
    np.testing.assert_allclose(grad, ad.adjoints(node, np.ones_like(node.value))[first])
    assert cost.evaluations == 2 * length
    assert cost.stored <= -(-length // every) + min(every, length)
