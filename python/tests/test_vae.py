import math
from pathlib import Path

import numpy as np
import pytest
from test_training_data import fake_mnist

from ai.core import Params, load_weights
from ai.foundations.mlp import init
from ai.foundations.rng import Rng
from ai.generative import train_vae, vae


def small(latent: int = 2, hidden: int = 8) -> Params:
    rng = Rng(0)
    return {f"{name}.{k}": v for name, spec in (("enc", vae.encoder(latent, hidden)),
                                                ("dec", vae.decoder(latent, hidden)))
            for k, v in init(spec, rng).items()}


def test_log_likelihood_matches_the_bernoulli_formula() -> None:
    logits, x = np.array([[2.0, -1.0, 0.5]]), np.array([1.0, 0.0, 1.0])
    p = 1 / (1 + np.exp(-logits[0]))
    want = math.log(p[0]) + math.log(1 - p[1]) + math.log(p[2])
    assert vae.log_likelihood(logits, x)[0] == pytest.approx(want)
    assert np.isfinite(vae.log_likelihood(np.array([[900.0, -900.0, 0.0]]), x)).all()


def test_gaussian_kl_matches_numerical_integration() -> None:
    mean, logvar = 0.8, -1.2
    z = np.linspace(-10, 10, 20001)
    q = np.exp(-(z - mean) ** 2 / (2 * math.exp(logvar)) - (math.log(2 * math.pi) + logvar) / 2)
    log_ratio = -(z - mean) ** 2 / (2 * math.exp(logvar)) - logvar / 2 + z**2 / 2
    want = float((q * log_ratio).sum() * (z[1] - z[0]))
    assert vae.gaussian_kl(np.array(mean), np.array(logvar)) == pytest.approx(want, rel=1e-6)
    assert vae.gaussian_kl(np.array(0.0), np.array(0.0)) == 0


def test_evidence_is_exact_when_the_decoder_ignores_the_latent_variable() -> None:
    params = small()
    params["dec.W3"] = np.zeros_like(params["dec.W3"])
    x = (Rng(1).normals(784) > 0).astype(float)
    e = vae.evidence(params, vae.tabulate(params), x)
    assert e.reconstruction == pytest.approx(784 * math.log(0.5), rel=1e-6)
    # The posterior is then the prior, so the gap is the whole divergence of q from it.
    assert e.gap == pytest.approx(e.kl, abs=1e-3)


def test_gap_is_the_divergence_from_the_posterior() -> None:
    params = small()
    x = (Rng(2).normals(784) > 0.5).astype(float)
    e = vae.evidence(params, vae.tabulate(params), x)
    mean, logvar = vae.encode(params, x[None])
    # Direct computation on a wide grid: KL(q || p(z | x)) with p(z | x) from Bayes' rule.
    axis = np.arange(-8, 8, 0.05)
    z = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    joint = vae.log_likelihood(vae.decode(params, z), x) - (z**2).sum(1) / 2
    log_post = joint - joint.max() - math.log(np.exp(joint - joint.max()).sum() * 0.05**2)
    log_q = (-(z - mean) ** 2 / np.exp(logvar) - logvar - math.log(2 * math.pi)).sum(1) / 2
    want = float((np.exp(log_q) * (log_q - log_post)).sum() * 0.05**2)
    assert e.gap == pytest.approx(want, abs=0.01) and e.gap > 0


def test_evidence_does_not_depend_on_the_cell_size() -> None:
    params = small()
    x = (Rng(3).normals(784) > 0).astype(float)
    values = [vae.log_evidence(params, vae.tabulate(params, cell), x) for cell in (0.04, 0.05)]
    assert values[0] == pytest.approx(values[1], abs=1e-3)


def test_aggregate_posterior_integrates_to_one() -> None:
    axis = np.arange(-6, 6, 0.1)
    z = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    p = vae.aggregate(np.array([[0.0, 1.0], [1.0, -1.0]]), np.array([[0.0, -1.0], [-1.0, 0.0]]), z)
    assert p.sum() * 0.01 == pytest.approx(1, abs=1e-6)


def test_gradient_estimators_have_the_derived_mean_and_variance() -> None:
    pathwise, score = vae.gradient_samples(np.array([1.0]), 200000, Rng(0))
    assert pathwise.mean() == pytest.approx(2, abs=0.02)
    assert pathwise.var() == pytest.approx(4, rel=0.02)
    assert score.mean() == pytest.approx(2, abs=0.05) and score.var() == pytest.approx(30, rel=0.05)
    d = 10
    _, score = vae.gradient_samples(np.zeros(d), 20000, Rng(1))
    assert score.var(0).mean() == pytest.approx((d + 2) * (d + 4), rel=0.05)


def objective(w: float, v: float, s2: float, variance: float, noise: float, beta: float) -> float:
    """beta-weighted bound of the linear autoencoder, averaged over the data, without constants."""
    error = variance * (1 - w * v) ** 2 + w * w * s2
    return -error / (2 * noise) - beta * (v * v * variance + s2 - 1 - math.log(s2)) / 2


@pytest.mark.parametrize(("variance", "beta"), [(2.0, 1.0), (2.0, 3.0), (2.0, 5.0), (0.4, 1.0)])
def test_linear_optimum_cannot_be_improved(variance: float, beta: float) -> None:
    noise = 0.5
    w, v, s2, kl = vae.linear_optimum(variance, noise, beta)
    best = objective(w, v, s2, variance, noise, beta)
    rng = np.random.default_rng(0)
    for _ in range(3000):
        a, b, c = rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(0.01, 2)
        assert objective(a, b, c, variance, noise, beta) <= best + 1e-9
    assert (w == 0) == (variance <= beta * noise) and (kl == 0) == (w == 0)


def test_training_improves_the_bound_and_stores_the_test_images(tmp_path: Path) -> None:
    fake_mnist(tmp_path)
    train_vae.main([str(tmp_path), str(tmp_path), "20"])
    params, about = load_weights(tmp_path / "digits_vae_1.bin")
    assert params["test.mean"].shape == (200, 2) and about["beta"] == 1
    x = train_vae.binary(np.zeros((1, 28, 28)), 0)
    assert x.sum() == 0
    bar = np.zeros((28, 28))
    bar[6:22, 10] = 1
    assert vae.evidence(params, vae.tabulate(params), bar.ravel()).elbo > 784 * math.log(0.5)
