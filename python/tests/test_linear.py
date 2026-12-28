import itertools
from functools import partial

import numpy as np
import pytest

from ai.foundations import linear
from ai.foundations.autodiff import finite_difference
from ai.foundations.points import sample


def test_least_squares_matches_the_worked_example() -> None:
    x = np.array([[1.0, 0], [1, 1], [1, 2]])
    w, variance = linear.least_squares(x, np.array([[1.0], [2], [2]]))
    np.testing.assert_allclose(w[:, 0], [7 / 6, 1 / 2])
    assert variance == pytest.approx(1 / 18)


def test_least_squares_maximizes_the_gaussian_likelihood() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 3))
    y = x @ np.array([[1.0], [-2], [0.5]]) + rng.normal(size=(30, 1))
    w, variance = linear.least_squares(x, y)
    # The residual is orthogonal to every column of X.
    np.testing.assert_allclose(x.T @ (y - x @ w), 0, atol=1e-10)
    best = linear.gaussian_nll(x, y, w, variance)
    for _ in range(50):
        other = w + 0.1 * rng.normal(size=w.shape)
        assert linear.gaussian_nll(x, y, other, variance * np.exp(0.1 * rng.normal())) > best


def test_softmax_gradient_and_invariance() -> None:
    rng = np.random.default_rng(1)
    x, w, labels = rng.normal(size=(12, 3)), rng.normal(size=(4, 3)), rng.integers(4, size=12)
    loss, grad = linear.softmax_objective(w, x, labels)
    numeric = finite_difference(lambda v: linear.softmax_objective(v, x, labels)[0], w)
    np.testing.assert_allclose(grad, numeric, atol=1e-9)
    # The same vector added to the weights of every class changes nothing.
    shifted = w + rng.normal(size=(1, 3))
    assert linear.softmax_objective(shifted, x, labels)[0] == pytest.approx(loss)
    np.testing.assert_allclose(grad.sum(0), 0, atol=1e-12)
    assert linear.softmax_objective(0 * w, x, labels)[0] == pytest.approx(np.log(4))


def test_softmax_objective_is_finite_for_large_scores() -> None:
    loss, grad = linear.softmax_objective(np.array([[1000.0], [-1000]]), np.ones((1, 1)),
                                          np.array([1]))
    assert loss == pytest.approx(2000) and np.isfinite(grad).all()


def test_two_classes_reduce_to_the_logistic_model() -> None:
    x, y = sample("overlapping", 40, 3)
    w = np.array([[0.3, -1.0], [1.1, 0.4]])
    loss, grad = linear.softmax_objective(w, x, y[:, 0].astype(int))
    single, d = linear.logistic_objective((w[1] - w[0])[:, None], x, y)
    assert single == pytest.approx(loss)
    np.testing.assert_allclose(d[:, 0], grad[1])


def test_hessian_is_positive_semidefinite_and_bounded() -> None:
    x, y = sample("overlapping", 40, 3)

    def slope(i: int, v: np.ndarray) -> float:
        return float(linear.logistic_objective(v, x, y, 0.1)[1][i, 0])

    rng = np.random.default_rng(2)
    for _ in range(20):
        w = 3 * rng.normal(size=(2, 1))
        h = linear.logistic_hessian(w, x, 0.1)
        numeric = np.stack([finite_difference(partial(slope, i), w)[:, 0] for i in range(2)])
        np.testing.assert_allclose(h, numeric, atol=1e-8)
        values = np.linalg.eigvalsh(h)
        assert values[0] >= 0.1 and values[-1] <= linear.smoothness(x, 0.1) + 1e-12
    # At w = 0 every p (1 - p) is 1/4, so the bound is attained.
    assert np.linalg.eigvalsh(linear.logistic_hessian(np.zeros((2, 1)), x))[-1] == (
        pytest.approx(linear.smoothness(x)))


def test_convex_objective_has_one_minimum_when_it_is_attained() -> None:
    x, y = sample("overlapping", 60, 1)
    rate = 1 / linear.smoothness(x)
    ends = [linear.descend(x, y, np.array(s, dtype=float)[:, None], rate, 1000)
            for s in ((0, 0), (4, -4), (-3, 2))]
    for path in ends:
        assert (np.diff(path[:, 2]) <= 1e-15).all()
        np.testing.assert_allclose(path[-1], ends[0][-1], atol=1e-6)


def test_separable_data_have_no_minimizer() -> None:
    x, y = sample("separable", 60, 1)
    w = linear.descend(x, y, np.zeros((2, 1)), 1 / linear.smoothness(x), 200)[-1, :2, None]
    assert linear.accuracy(w, x, y) == 1
    losses = [linear.logistic_objective(c * w, x, y)[0] for c in (1, 2, 4, 8, 64)]
    assert (np.diff(losses) < 0).all() and losses[-1] < 1e-6
    # Weight decay makes a finite minimizer exist.
    path = linear.descend(x, y, np.zeros((2, 1)), 1 / linear.smoothness(x, 0.1), 1000, 0.1)
    w = path[-1, :2, None]
    np.testing.assert_allclose(linear.logistic_objective(w, x, y, 0.1)[1], 0, atol=1e-9)


def test_no_line_separates_xor() -> None:
    x = np.array([[1.0, 1, 1], [1, -1, -1], [1, 1, -1], [1, -1, 1]])
    y = np.array([[0.0], [0], [1], [1]])
    values = np.linspace(-2, 2, 21)
    best = max(linear.accuracy(np.array(w)[:, None], x, y)
               for w in itertools.product(values, repeat=3))
    assert best == 0.75
    loss, grad = linear.logistic_objective(np.zeros((3, 1)), x, y)
    assert loss == pytest.approx(np.log(2))
    np.testing.assert_allclose(grad, 0, atol=1e-15)
