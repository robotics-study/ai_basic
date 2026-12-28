import math

import numpy as np
import pytest

from ai.foundations.arm import LARGEST, examples, torque
from ai.foundations.mlp import (
    EPSILON,
    Activation,
    Norm,
    Spec,
    backward,
    forward,
    init,
    logistic_loss,
    squared_loss,
)
from ai.foundations.optimization import Optimizer
from ai.foundations.rng import Rng
from ai.foundations.training import Run


def test_generator_is_uniform_normal_and_a_permutation() -> None:
    rng = Rng(1)
    u = np.array([rng.uniform() for _ in range(20_000)])
    assert 0 <= u.min() and u.max() < 1
    np.testing.assert_allclose([u.mean(), u.var()], [1 / 2, 1 / 12], atol=0.01)
    z = rng.normals(20_000)
    np.testing.assert_allclose([z.mean(), z.var(), (z**4).mean()], [0, 1, 3], atol=0.15)
    assert sorted(rng.permutation(50)) == list(range(50))
    assert Rng(3).uniform() == Rng(3).uniform() != Rng(4).uniform()


def test_torque_of_the_arm() -> None:
    # Horizontal arm: 9.81 * (2 * 0.2 + 1.5 * 0.55). Upright arm: no torque.
    np.testing.assert_allclose(torque(np.zeros((1, 2))), 9.81 * 1.225)
    np.testing.assert_allclose(torque(np.array([[np.pi / 2, 0]])), 0, atol=1e-12)
    x, y = examples(20_000, Rng(0))
    np.testing.assert_allclose(x.var(0), 1, atol=0.02)
    assert np.abs(y).max() <= 1 and LARGEST == pytest.approx(9.81 * 1.225)
    noisy = examples(20_000, Rng(0), 0.1)[1]
    assert np.std(noisy - y) == pytest.approx(0.1, rel=0.03)


@pytest.mark.parametrize("activation", ["relu", "tanh", "identity"])
@pytest.mark.parametrize("norm", ["none", "batch", "layer"])
@pytest.mark.parametrize("residual", [False, True])
def test_gradients_match_finite_differences(
        activation: Activation, norm: Norm, residual: bool) -> None:
    rng = Rng(3)
    x, y = rng.normals(18).reshape(6, 3), (rng.normals(6) > 0).astype(float)[:, None]
    spec = Spec((3, 5, 5, 5, 1), activation, 2, norm, residual)
    params = init(spec, Rng(1))
    for v in params.values():
        v += 0.1 * rng.normals(v.size).reshape(v.shape)
    for objective in (squared_loss, logistic_loss):
        t = forward(spec, params, x)
        grads, delta = backward(spec, params, t, objective(t.z[-1], y)[1])
        assert grads.keys() == params.keys() and [d.shape for d in delta] == [z.shape for z in t.z]
        for k, v in {**params, "x": x}.items():
            got = np.zeros_like(v)
            for i in np.ndindex(v.shape):
                kept = v[i]
                v[i] = kept + 1e-6
                up = objective(forward(spec, params, x).z[-1], y)[0]
                v[i] = kept - 1e-6
                down = objective(forward(spec, params, x).z[-1], y)[0]
                v[i] = kept
                got[i] = (up - down) / 2e-6
            np.testing.assert_allclose(delta[0] if k == "x" else grads[k], got, atol=1e-7)


def test_logistic_loss_is_finite_for_every_logit() -> None:
    out = np.array([[-1000.0], [1000], [0], [40]])
    loss, grad = logistic_loss(out, np.array([[0.0], [0], [1], [1]]))
    assert loss == pytest.approx((1000 + math.log(2) + math.exp(-40)) / 4)
    np.testing.assert_allclose(4 * grad[:, 0], [0, 1, -0.5, 0], atol=1e-15)


def test_he_initialization_keeps_the_second_moment() -> None:
    """The ratio of successive mean squares has mean 1 and variance 5 / n for gain 2."""
    n = 32
    x = np.ones((1, n))
    ratios = []
    for seed in range(400):
        spec = Spec((n, n, n, n), "relu", 2)
        z = forward(spec, init(spec, Rng(seed)), x).z
        ratios += [(z[2] ** 2).mean() / (z[1] ** 2).mean(), (z[3] ** 2).mean() / (z[2] ** 2).mean()]
    assert np.mean(ratios) == pytest.approx(1, abs=0.05)
    assert np.var(ratios) == pytest.approx(5 / n, rel=0.2)


def test_batch_normalization_jacobian_and_invariance() -> None:
    spec = Spec((3, 4, 1), "identity", 2, "batch")
    params = init(spec, Rng(0))
    x = Rng(1).normals(30).reshape(10, 3)
    t = forward(spec, params, x)
    s = t.standard[1]
    np.testing.assert_allclose(s.mean(0), 0, atol=1e-12)
    np.testing.assert_allclose((s**2).mean(0), 1, atol=1e-3)
    grads, delta = backward(spec, params, t, Rng(2).normals(10)[:, None])
    # The gradient is orthogonal to the constant vector, and to s up to the constant EPSILON.
    np.testing.assert_allclose(delta[1].sum(0), 0, atol=1e-12)
    np.testing.assert_allclose((delta[1] * s).sum(0), 0, atol=1e-3)
    # Scaling the weights of a unit leaves the output unchanged and divides the gradient.
    np.testing.assert_allclose((grads["W1"] * params["W1"]).sum(1), 0, atol=1e-3)
    params["W1"] = 10 * params["W1"]
    u = forward(spec, params, x)
    np.testing.assert_allclose(u.z[-1], t.z[-1], atol=1e-4)
    again = backward(spec, params, u, Rng(2).normals(10)[:, None])[0]
    np.testing.assert_allclose(10 * again["W1"], grads["W1"], atol=1e-3)
    assert EPSILON < 1e-3


def test_stored_statistics_make_a_prediction_independent_of_the_batch() -> None:
    x = Rng(1).normals(24).reshape(8, 3)
    batch, layer = (Spec((3, 6, 6, 1), "relu", 2, norm) for norm in ("batch", "layer"))
    params = init(batch, Rng(0))
    t = forward(batch, params, x)
    np.testing.assert_allclose(forward(batch, params, x[:1], t).z[-1], t.z[-1][:1])
    # One example has no spread, so without stored statistics the output is a constant.
    assert forward(batch, params, x[:1]).z[-1] == pytest.approx(0)
    whole = forward(layer, params, x).z[-1]
    np.testing.assert_allclose(forward(layer, params, x[:1]).z[-1], whole[:1])


def test_residual_block_with_zero_weights_is_the_identity() -> None:
    spec = Spec((4, 4, 4, 4), "relu", 2, "none", True)
    params = init(spec, Rng(0))
    params["W2"][:] = params["W3"][:] = 0
    t = forward(spec, params, Rng(1).normals(8).reshape(2, 4))
    np.testing.assert_array_equal(t.z[3], t.z[1])
    assert not spec.skips(1)


def test_training_reduces_the_loss_and_repeats() -> None:
    x, y = examples(64, Rng(0))
    runs = [Run(Spec((2, 16, 16, 1), "tanh", 1), Optimizer("adam", 0.01), x, y, 16, 5)
            for _ in range(2)]
    before = runs[0].loss()
    losses = [[run.advance() for _ in range(150)] for run in runs]
    assert losses[0] == losses[1]
    assert runs[0].loss() < 0.1 * before
