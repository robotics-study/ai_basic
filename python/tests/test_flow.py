import math
from pathlib import Path

import numpy as np
import pytest

from ai.core import load_weights
from ai.foundations.mlp import init
from ai.foundations.rng import Rng
from ai.generative import diffusion, flow, planar, train_flow


def test_velocity_satisfies_the_continuity_equation() -> None:
    """dp/dt + div(p u) = 0 for the density of x_t and the marginal velocity."""
    x, h, t = 0.8 * Rng(0).normals(12).reshape(-1, 2), 1e-4, 0.6
    fields = {
        "linear": (flow.linear("objects"), lambda t: (t, 1 - t)),
        "curved": (flow.curved("objects"), lambda t: (
            math.sqrt(diffusion.keep(1 - t)), math.sqrt(1 - diffusion.keep(1 - t))))}
    for velocity, path in fields.values():
        def flux(at: np.ndarray, axis: int, u: flow.Velocity = velocity,
                 scale: tuple[float, float] = path(t)) -> np.ndarray:
            return planar.density("objects", at, *scale) * u(at, t)[:, axis]

        change = (planar.density("objects", x, *path(t + h))
                  - planar.density("objects", x, *path(t - h))) / (2 * h)
        divergence = sum((flux(x + h * e, i) - flux(x - h * e, i)) / (2 * h)
                         for i, e in enumerate(np.eye(2)))
        np.testing.assert_allclose(change, -divergence, atol=1e-5)


def test_marginal_velocity_is_the_conditional_expectation() -> None:
    """Regression of x1 - x0 on x_t near one point gives the closed form."""
    rng, t, at = Rng(1), 0.5, np.array([[0.3, 0.1]])
    x1 = planar.draw("sides", 60000, rng)
    x0 = rng.normals(2 * len(x1)).reshape(-1, 2)
    near = ((t * x1 + (1 - t) * x0 - at) ** 2).sum(1) < 0.15**2
    mean = (x1 - x0)[near].mean(0)
    np.testing.assert_allclose(mean, flow.linear("sides")(at, t)[0], atol=0.12)


def test_two_modes_have_a_hyperbolic_tangent_velocity(monkeypatch: pytest.MonkeyPatch) -> None:
    modes = planar.Mixture((0.5, 0.5), ((-1.0, 0.0), (1.0, 0.0)), 0.0)
    monkeypatch.setitem(planar.MIXTURES, "sides", modes)
    x = np.array([[0.3, 0.0], [-1.2, 0.0]])
    for t in (0.0, 0.5, 0.9):
        want = (np.tanh(t * x[:, 0] / (1 - t) ** 2) - x[:, 0]) / (1 - t)
        np.testing.assert_allclose(flow.linear("sides")(x, t)[:, 0], want)


def test_gaussian_paths_share_their_trajectories() -> None:
    """The diffusion path at the same ratio alpha / sigma is the straight path up to a scale."""
    x = Rng(2).normals(20).reshape(-1, 2)
    straight = flow.integrate(flow.linear("objects"), x, 4000)
    # The diffusion path starts at a slightly positive ratio, where the two states differ little.
    curved = flow.integrate(flow.curved("objects"), x, 4000)
    r = 2800
    a = math.sqrt(diffusion.keep(1 - r / 4000))
    s = math.sqrt(1 - a * a)
    t = round(a / (a + s) * 4000)
    np.testing.assert_allclose(curved[r] / (a + s), straight[t], atol=0.02)


def test_euler_step_of_the_straight_path_is_the_ddim_step() -> None:
    x, t, h = Rng(3).normals(8).reshape(-1, 2), 0.4, 0.1
    data = planar.posterior_mean("rim", x, t, 1 - t)
    eps = planar.noise("rim", x, t, 1 - t)
    np.testing.assert_allclose(x + h * flow.linear("rim")(x, t), (t + h) * data + (1 - t - h) * eps)


def test_straightness_vanishes_only_for_straight_lines() -> None:
    x = Rng(4).normals(6).reshape(-1, 2)
    line = flow.integrate(lambda at, t: np.ones_like(at), x, 10)
    assert flow.straightness(line) == pytest.approx(0, abs=1e-20)
    assert flow.straightness(flow.integrate(flow.linear("sides"), x, 100)) > 0.1


def test_rectification_straightens_the_paths_and_keeps_the_transport_cost(tmp_path: Path) -> None:
    train_flow.main([str(tmp_path / "flow.bin"), "1500"], pairs=2048)
    params, about = load_weights(tmp_path / "flow.bin")
    assert about == {"steps": 1500, "pairs": 2048}
    field = flow.learned({k[6:]: v for k, v in params.items() if k.startswith("sides.")})
    x = Rng(5).normals(400).reshape(-1, 2)
    first = flow.integrate(flow.linear("sides"), x, 200)
    second = flow.integrate(field, x, 200)
    assert flow.straightness(second) < 0.05 * flow.straightness(first)
    cost = [float(((p[-1] - x) ** 2).sum(1).mean()) for p in (first, second)]
    assert cost[1] < 1.02 * cost[0]
    # Euler steps are exact on straight paths, so one step loses less than for the first flow.
    one = [np.sqrt(((flow.integrate(f, x, 1)[-1] - p[-1]) ** 2).sum(1).mean())
           for f, p in ((flow.linear("sides"), first), (field, second))]
    assert one[1] < 0.3 * one[0]


def test_network_has_the_expected_shapes() -> None:
    params = init(flow.NETWORK, Rng(0))
    assert flow.learned(params)(np.zeros((5, 2)), 0.3).shape == (5, 2)
