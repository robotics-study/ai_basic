import math
from pathlib import Path
from typing import get_args

import numpy as np
import pytest
import torch
from test_training_data import fake_mnist

from ai.core import load_weights
from ai.representation import contrastive as c
from ai.representation import measure_ssl as measure
from ai.representation import train_ssl as training

RNG = np.random.default_rng(0)


def sphere(n: int, d: int, seed: int = 0) -> np.ndarray:
    x = np.random.default_rng(seed).normal(size=(n, d))
    return np.asarray(x / np.linalg.norm(x, axis=1, keepdims=True))


def test_info_nce_gradient() -> None:
    u, v = sphere(5, 3, 1), sphere(5, 3, 2)
    _, grad = c.info_nce(u, v, 0.3)
    for index in np.ndindex(u.shape):
        step = np.zeros_like(u)
        step[index] = 1e-6
        numeric = (c.info_nce(u + step, v, 0.3)[0] - c.info_nce(u - step, v, 0.3)[0]) / 2e-6
        assert grad[index] == pytest.approx(numeric, abs=1e-7)


def test_collapsed_embeddings() -> None:
    same = np.tile(sphere(1, 3), (8, 1))
    assert c.info_nce(same, same, 0.1)[0] == pytest.approx(math.log(8))
    assert c.alignment(same, same) == 0 and c.uniformity(same) == pytest.approx(0)
    np.testing.assert_allclose(c.info_nce(same, same, 0.1)[1], 0, atol=1e-12)


def test_uniform_points_reach_the_minimum_of_the_potential() -> None:
    """On the sphere in three dimensions the mean of exp(-2 |u - v|^2) is (1 - e^-8) / 8."""
    got = c.uniformity(sphere(3000, 3))
    assert got == pytest.approx(math.log((1 - math.exp(-8)) / 8), abs=0.02)


def test_the_loss_approaches_the_two_terms() -> None:
    u = sphere(4000, 3, 1)
    v = u + 0.2 * RNG.normal(size=u.shape)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    align, spread = c.many_negatives(u, v, 0.5)
    gaps = []
    for n in (4, 40, 400):
        losses = [c.info_nce(u[i : i + n], v[i : i + n], 0.5)[0] for i in range(0, 4000, n)]
        gaps.append(abs(float(np.mean(losses)) - math.log(n) - align - spread))
    assert gaps[0] > gaps[1] > gaps[2] and gaps[2] < 0.02


def test_the_bound_is_below_log_n_and_the_information() -> None:
    sizes = [2, 16, 128, 1024]
    for information in (0.0, 1.0, 6.0):
        got = c.gaussian_bound(information, sizes)
        assert all(b <= min(math.log(n), information + 0.15) + 1e-9
                   for b, n in zip(got, sizes, strict=True))
    assert c.gaussian_bound(1.0, [1024])[0] == pytest.approx(1, abs=0.1)
    assert c.gaussian_bound(0.0, sizes) == pytest.approx([0] * 4)
    assert c.gaussian_bound(6.0, [2])[0] > 0.98 * math.log(2)


def test_bits_by_hand() -> None:
    """x = y is a fair bit: the bound is log N - E log(1 + Binomial(N - 1, 1/2))."""
    def bound(n: int) -> float:
        rest = [math.comb(n - 1, k) * math.log(1 + k) for k in range(n)]
        return math.log(n) - sum(rest) / 2 ** (n - 1)
    assert [round(bound(n), 3) for n in (2, 3)] == [0.347, 0.477]
    assert bound(200) == pytest.approx(math.log(2), abs=0.01)


def test_predictor_flow_against_the_closed_forms() -> None:
    spread, decay = 0.5, 0.1
    low, high = c.fixed_points(spread, decay) or (0, 0)
    assert high * (1 - (1 + spread) * high) == pytest.approx(decay)
    w, p = c.predictor_flow(0.7, low + 0.05, spread, decay, "both", 40_000, 0.01)[-1]
    assert (w * w, p) == pytest.approx((high**2, high), abs=1e-6)
    path = np.array(c.predictor_flow(0.9, 0.5, spread, decay, "both", 1000, 1e-3))
    gap = path[:, 0] ** 2 - path[:, 1] ** 2
    np.testing.assert_allclose(gap, gap[0] * np.exp(-2 * decay * 1e-3 * np.arange(1001)), atol=1e-3)
    # Too much decay leaves only the collapsed solution.
    assert c.fixed_points(spread, 0.17) is None
    assert abs(c.predictor_flow(0.9, 0.5, spread, 0.17, "both", 4000)[-1][0]) < 1e-4


def test_collapse_without_predictor_or_stop_gradient() -> None:
    spread, decay, dt = 0.5, 0.1, 1e-3
    w = np.array(c.predictor_flow(1, 1, spread, decay, "no predictor", 3000, dt))[:, 0]
    np.testing.assert_allclose(w, np.exp(-(spread + decay) * dt * np.arange(3001)), rtol=1e-3)
    w = np.array(c.predictor_flow(1, 1, spread, decay, "no stop-gradient", 3000, dt))[:, 0]
    rate = 1 + spread - 1 / (1 + spread) + decay
    assert (w <= np.exp(-rate * dt * np.arange(3001)) + 1e-3).all()


def test_two_views_differ_and_half_of_them_lose_a_square() -> None:
    x = torch.rand(400, 1, 28, 28) + 0.1
    generator = torch.Generator().manual_seed(0)
    a, b = training.views(x, generator), training.views(x, generator)
    assert a.shape == x.shape and not torch.equal(a, b)
    # A window of 6 x 6 zeros in the center needs a square whose corner is in 13 of 21 rows and
    # columns, so the expected fraction is (13 / 21)^2 / 2 = 0.19.
    empty = torch.nn.functional.max_pool2d(a[:, :, 6:22, 6:22], 6, 1).flatten(1).amin(1) == 0
    assert 0.13 < float(empty.float().mean()) < 0.26


def test_numpy_and_torch_agree() -> None:
    net = training.Views(0)
    net(torch.rand(50, 1, 28, 28))                      # fills the running mean and variance
    net.eval()
    x = torch.rand(1, 1, 28, 28)
    h, z = c.embed(net.export(), x[0, 0].double().numpy())
    np.testing.assert_allclose(z, net(x).detach().numpy()[0], atol=1e-5)
    np.testing.assert_allclose(h, net.features(x).detach().numpy()[0], atol=1e-5)


def test_every_method_trains_and_is_stored(tmp_path: Path,
                                           capsys: pytest.CaptureFixture[str]) -> None:
    fake_mnist(tmp_path)
    out = tmp_path / "frames.bin"
    training.main([str(tmp_path), str(out), "3"])
    p, about = load_weights(out)
    assert about["methods"] == list(get_args(training.Method))
    z = p["z0"]
    assert z.shape[1:] == (2, 200, 3) and len(np.array(about["labels"])) == 200
    np.testing.assert_allclose(np.linalg.norm(z, axis=-1), 1, atol=0.02)
    assert capsys.readouterr().out.count("spread") == 6


def test_probe_separates_what_is_linear() -> None:
    h = torch.randn(400, 5, generator=torch.Generator().manual_seed(0))
    y = (h[:, 0] > 0).long()
    assert measure.probe(h[:300], y[:300], h[300:], y[300:]) > 0.95


def test_labeled_subsets_are_balanced() -> None:
    y = torch.arange(500) % 10
    pick = measure.labeled(y, 3, 0)
    assert torch.equal(y[pick].bincount(), torch.full((10,), 3))


def test_measurement_prints_every_row(tmp_path: Path,
                                      capsys: pytest.CaptureFixture[str]) -> None:
    fake_mnist(tmp_path)
    measure.main([str(tmp_path), "1"], steps=2)
    text = capsys.readouterr().out
    assert all(f"probe on {m}" in text for m in ("random weights", "negatives", "stop-gradient"))
    assert "seed 1 supervised" in text
