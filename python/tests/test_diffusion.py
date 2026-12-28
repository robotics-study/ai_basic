import math

import numpy as np
import pytest

from ai.foundations.rng import Rng
from ai.generative import diffusion as d
from ai.generative import planar


def exact(kind: planar.Kind) -> d.Noise:
    def noise(x: np.ndarray, t: float) -> np.ndarray:
        kept = float(d.keep(t))
        return planar.noise(kind, x, math.sqrt(kept), math.sqrt(1 - kept))
    return noise


def gaussian(c: float) -> d.Noise:
    """Exact noise prediction for data from N(0, c^2)."""
    return lambda x, t: math.sqrt(1 - float(d.keep(t))) * x / variance(c, t)


def variance(c: float, t: float) -> float:
    return float(d.keep(t)) * c**2 + 1 - float(d.keep(t))


def test_kept_share_solves_its_differential_equation() -> None:
    h = 1e-6
    for t in (0.1, 0.5, 0.9):
        slope = (d.keep(t + h) - d.keep(t - h)) / (2 * h)
        assert slope == pytest.approx(-d.rate(t) * d.keep(t), rel=1e-6)
    assert d.keep(0) == 1 and d.keep(1) < 1e-4


def test_marginal_equals_the_composition_of_small_steps() -> None:
    ts = np.linspace(0, 0.7, 50)
    mean, var = 1.0, 0.0
    for s, t in zip(ts[:-1], ts[1:], strict=True):
        alpha = float(d.keep(t) / d.keep(s))
        mean, var = math.sqrt(alpha) * mean, alpha * var + 1 - alpha
    assert mean == pytest.approx(math.sqrt(d.keep(0.7))) and var == pytest.approx(1 - d.keep(0.7))


def test_clean_inverts_diffuse() -> None:
    x, eps = Rng(0).normals(6).reshape(3, 2), Rng(1).normals(6).reshape(3, 2)
    np.testing.assert_allclose(d.clean(d.diffuse(x, eps, 0.4), eps, 0.4), x)


def test_posterior_and_bound_agree_with_bayes_rule() -> None:
    """q(x_s | x_t, x_0) is proportional to q(x_t | x_s) q(x_s | x_0)."""
    t, s, x0, xt = 0.6, 0.5, 0.7, -0.3
    kt, ks = float(d.keep(t)), float(d.keep(s))
    alpha = kt / ks

    def posterior_mean(x0: float) -> tuple[float, float]:
        precision = alpha / (1 - alpha) + 1 / (1 - ks)
        mean = (math.sqrt(alpha) * xt / (1 - alpha) + math.sqrt(ks) * x0 / (1 - ks)) / precision
        return mean, math.sqrt(1 / precision)

    mean, std = posterior_mean(x0)
    assert d.posterior_std(t, s) == pytest.approx(std)
    eps = (xt - math.sqrt(kt) * x0) / math.sqrt(1 - kt)
    moved = d.step(np.array([xt]), np.array([eps]), t, s, 1, np.zeros(1))
    assert moved[0] == pytest.approx(mean)
    # The KL divergence of two Gaussians with this variance is the weighted squared noise error.
    other, _ = posterior_mean(1.1)
    wrong = (xt - math.sqrt(kt) * 1.1) / math.sqrt(1 - kt)
    assert (mean - other) ** 2 / (2 * std**2) == pytest.approx(
        d.bound_weight(t, s) * (eps - wrong) ** 2)


def test_score_is_minus_the_noise_over_its_scale() -> None:
    x, h = Rng(2).normals(10).reshape(-1, 2), 1e-5
    a, s = 0.6, 0.8
    score = np.stack([(np.log(planar.density("objects", x + h * e, a, s))
                       - np.log(planar.density("objects", x - h * e, a, s))) / (2 * h)
                      for e in np.eye(2)], 1)
    np.testing.assert_allclose(-planar.noise("objects", x, a, s) / s, score, rtol=1e-6)


def test_density_integrates_to_one_and_matches_samples() -> None:
    axis = np.linspace(-3, 3, 241)
    grid = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    for kind in planar.MIXTURES:
        p = planar.density(kind, grid) * (axis[1] - axis[0]) ** 2
        assert p.sum() == pytest.approx(1, abs=1e-6)
        points = planar.draw(kind, 4000, Rng(1))
        np.testing.assert_allclose(points.mean(0), p @ grid, atol=0.08)
        np.testing.assert_allclose((points**2).mean(0), p @ grid**2, atol=0.08)


def test_probability_flow_scales_gaussian_data_by_the_standard_deviation() -> None:
    c, last = 0.5, 0.0
    exact_ratio = math.sqrt(variance(c, last) / variance(c, 1))
    x = np.array([[1.0]])
    gaps = [abs(float(d.sample(gaussian(c), x, n, 0, Rng(0))[-1][0, 0]) - exact_ratio)
            for n in (50, 100, 200)]
    # DDIM is a method of first order.
    assert gaps[0] / gaps[1] == pytest.approx(2, abs=0.2)
    assert gaps[1] / gaps[2] == pytest.approx(2, abs=0.2)


def test_ddim_and_euler_agree_for_small_steps() -> None:
    x, noise = Rng(3).normals(8).reshape(-1, 2), exact("rim")
    eps, t = noise(x, 0.5), 0.5
    gaps = [np.abs(d.step(x, eps, t, t - h, 0, x) - d.euler(x, eps, t, t - h)).max()
            for h in (1e-2, 5e-3)]
    assert gaps[0] / gaps[1] == pytest.approx(4, abs=0.4)       # local errors of second order


@pytest.mark.parametrize("eta", [0, 1])
def test_samplers_reach_the_data_distribution(eta: float) -> None:
    n = 1500
    x = d.sample(exact("objects"), Rng(4).normals(2 * n).reshape(-1, 2), 200, eta, Rng(5))[-1]
    mixture = planar.MIXTURES["objects"]
    near = ((x[:, None] - np.array(mixture.center)) ** 2).sum(-1).argmin(1)
    np.testing.assert_allclose(np.bincount(near, minlength=3) / n, mixture.weight, atol=0.04)
    for k, center in enumerate(mixture.center):
        np.testing.assert_allclose(x[near == k].std(0), mixture.spread, atol=0.02)
        np.testing.assert_allclose(x[near == k].mean(0), center, atol=0.03)


def test_guidance_is_an_extrapolation() -> None:
    a, b = np.array([1.0, 2.0]), np.array([0.0, 1.0])
    np.testing.assert_allclose(d.guided(a, b, 0), a)
    np.testing.assert_allclose(d.guided(a, b, 1), 2 * a - b)
