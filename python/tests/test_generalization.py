import numpy as np
import pytest

from ai.foundations.generalization import (
    bias_variance,
    errors,
    features,
    problem,
    random_units,
    ridge,
    solve,
    stopped,
    svd,
)
from ai.foundations.measure_training import decomposition, isotropic_risk, sweep
from ai.foundations.rng import Rng


@pytest.mark.parametrize("shape", [(5, 9), (9, 5), (6, 6)])
def test_svd_matches_numpy(shape: tuple[int, int]) -> None:
    a = Rng(1).normals(shape[0] * shape[1]).reshape(shape)
    d = svd(a)
    np.testing.assert_allclose(d.u * d.s @ d.v.T, a, atol=1e-12)
    np.testing.assert_allclose(sorted(d.s)[::-1], np.linalg.svd(a)[1], atol=1e-12)
    for m in (d.u, d.v):
        np.testing.assert_allclose(m.T @ m, np.eye(len(d.s)), atol=1e-10)


def test_svd_drops_zero_directions() -> None:
    a = np.outer([1.0, 2, 3], [1.0, 0, -1, 2])
    d = svd(a)
    assert len(d.s) == 1 and d.s[0] == pytest.approx(np.sqrt(14 * 6))
    assert len(svd(np.zeros((2, 3))).s) == 0


def test_ridge_is_the_posterior_mode() -> None:
    q = problem(0, 20, 8, 0.1)
    f = features(q.x, q.units)
    want = np.linalg.solve(f.T @ f + 0.03 * np.eye(8), f.T @ q.y)
    np.testing.assert_allclose(solve(q.d, q.y, ridge(q.d.s, 0.03)), want, atol=1e-10)


def test_gradient_descent_from_zero_reaches_the_minimum_norm_solution() -> None:
    q = problem(1, 10, 40, 0.1)
    f = features(q.x, q.units)
    w, rate = np.zeros(40), 1 / float(np.max(q.d.s)) ** 2
    for t in range(3000):
        if t == 300:
            np.testing.assert_allclose(w, solve(q.d, q.y, stopped(q.d.s, 300)), atol=1e-9)
        w -= rate * f.T @ (f @ w - q.y)
    np.testing.assert_allclose(w, solve(q.d, q.y, stopped(q.d.s, 3000)), atol=1e-8)
    shortest = solve(q.d, q.y, ridge(q.d.s, 0))
    np.testing.assert_allclose(shortest, np.linalg.pinv(f) @ q.y, atol=1e-7)
    np.testing.assert_allclose(f @ shortest, q.y, atol=1e-8)
    # The iterates stay in the row space, so a component outside it never appears.
    outside = np.eye(40) - q.d.v @ q.d.v.T
    np.testing.assert_allclose(outside @ w, 0, atol=1e-10)
    other = shortest + outside @ Rng(0).normals(40)
    np.testing.assert_allclose(f @ other, q.y, atol=1e-8)
    assert np.linalg.norm(other) > np.linalg.norm(shortest)


def test_features_of_a_wider_network_contain_the_narrow_ones() -> None:
    np.testing.assert_array_equal(random_units(9, Rng(3))[:4], random_units(4, Rng(3)))


def test_bias_and_variance_add_up_to_the_error() -> None:
    predictions, truth = Rng(0).normals(60).reshape(6, 10), Rng(1).normals(10)
    bias, variance = bias_variance(predictions, truth)
    assert bias + variance == pytest.approx(((predictions - truth) ** 2).mean())


def test_double_descent_and_its_removal_by_ridge() -> None:
    test = {p: np.median(sweep(p, 0, 10), 0)[1] for p in (14, 32, 200)}
    assert test[32] > 10 * test[14] and test[32] > 10 * test[200]
    assert np.median(sweep(32, 0, 10), 0)[0] < 0.01
    assert np.median(sweep(32, 0.01, 10), 0)[1] < test[14]


def test_penalty_trades_variance_for_bias() -> None:
    weak = decomposition(30, lambda s: ridge(s, 1e-4), 8)
    strong = decomposition(30, lambda s: ridge(s, 0.3), 8)
    assert weak[0] < strong[0] and weak[1] > strong[1]


def test_errors_against_the_noise_free_function() -> None:
    q = problem(2, 12, 40, 0.2)
    x = np.zeros((1, 2))
    w = solve(q.d, q.y, ridge(q.d.s, 0))
    train, test = errors(q, w, x, np.array([0.0]))
    assert train < 1e-15 and test == pytest.approx(float((features(x, q.units) @ w)[0] ** 2))


def test_risk_of_least_squares_with_isotropic_features() -> None:
    """Closed forms on the page: p/(n-p-1) below and 1 - n/p + n/(p-n-1) above the threshold."""
    for p, want in ((10, 10 / 9), (60, 1 - 20 / 60 + 20 / 39)):
        assert isotropic_risk(p, 3000) == pytest.approx(want, rel=0.05)


def test_dropout_in_linear_regression_is_a_penalty() -> None:
    rng = np.random.default_rng(1)
    x, y, w, q = rng.normal(size=(5, 3)), rng.normal(size=5), np.array([1.0, -2, 0.5]), 0.3
    masks = (rng.random((200_000, 5, 3)) > q) / (1 - q)
    got = ((y - (x * masks) @ w) ** 2).sum(1).mean()
    want = ((y - x @ w) ** 2).sum() + q / (1 - q) * (w**2 * (x**2).sum(0)).sum()
    assert got == pytest.approx(want, rel=0.01)
