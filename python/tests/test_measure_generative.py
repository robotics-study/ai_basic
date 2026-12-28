from pathlib import Path

import numpy as np
import pytest
from test_training_data import fake_mnist

from ai.foundations.rng import Rng
from ai.generative import measure_diffusion, measure_flow, measure_vae


def test_the_error_of_the_exact_fields_decreases_and_the_rectified_flow_needs_one_step() -> None:
    rows = measure_flow.by_steps("sides", n=200, fine=400)
    diffusion, straight, rectified = ([e for e, _ in rows[k]] for k in rows)
    assert straight[2] < diffusion[2] / 2 and diffusion[-1] < 0.05 and straight[-1] < 0.05
    assert rectified[0] < 0.15 < straight[0] / 4


def test_rectification_lowers_the_straightness_and_not_the_cost() -> None:
    table = measure_flow.geometry("objects", n=200, steps=100)
    (_, cost_diffusion), (bend, cost), (bend_rectified, cost_rectified) = table.values()
    assert bend_rectified < 0.01 * bend
    assert cost_diffusion == pytest.approx(cost, rel=0.03) == cost_rectified
    # Convex transport cost does not exceed that of independent pairs.
    assert cost < measure_flow.independent("objects", 200)[0]


def test_few_points_cause_the_remaining_error_of_the_rectified_flow() -> None:
    count, others = measure_flow.far_ends("sides", 16, fine=400)
    assert 0 < count < 10 and others < 0.03


def test_two_modes_follow_the_table_of_the_page() -> None:
    assert [round(v, 3) for v in measure_flow.two_modes(0.3, 10)[::2]] == [
        0.3, 0.244, 0.21, 0.251, 0.58, 1.0]
    assert measure_flow.two_modes(-1.2, 10)[-1] == pytest.approx(-1, abs=1e-3)


def test_flow_report(capsys: pytest.CaptureFixture[str]) -> None:
    measure_flow.main(n=50, fine=70)
    assert capsys.readouterr().out.count("straightness") == 9


def test_ddim_error_for_gaussian_data_is_of_first_order() -> None:
    errors = [abs(path[-1] - end) for path, end in
              (measure_diffusion.gaussian_example(n) for n in (128, 256))]
    assert errors[0] / errors[1] == pytest.approx(2, rel=0.1)


def test_guided_field_is_not_the_score_of_the_noisy_tilted_density() -> None:
    noisy, guided = measure_diffusion.guided_variances(1, 2, 1, 1)
    assert (noisy, guided) == pytest.approx((5 / 3, 1.5))


def test_frechet_distance_of_two_gaussians() -> None:
    a = np.random.default_rng(0).normal(size=(200000, 2))
    # mean 1 and standard deviation 2 in both coordinates: 2 * (1 + (2 - 1)^2)
    assert measure_diffusion.frechet(a, 1 + 2 * a) == pytest.approx(4, abs=0.05)
    assert measure_diffusion.frechet(a, a) == pytest.approx(0, abs=1e-6)


def test_diffusion_report(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                          monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(measure_diffusion, "particles", lambda kind, steps, eta: 0.0)
    measure_diffusion.main([])
    assert "accuracy" not in capsys.readouterr().out
    fake_mnist(tmp_path)
    measure_diffusion.main([str(tmp_path), "20"], ((4, 0.0, 1.0),))
    line = capsys.readouterr().out.splitlines()[-1]
    # Four DDIM steps with guidance already give digits that the classifier recognizes.
    assert float(line.split("accuracy ")[1].split(",")[0]) >= 0.7


def test_particles_approach_the_data() -> None:
    few, many = (measure_diffusion.particles("rim", n, 0, 300) for n in (5, 40))
    assert many < few / 2


def test_bounds_and_neighbors_of_the_stored_networks() -> None:
    x = (Rng(1).normals(2 * 784).reshape(2, -1) > 1.5).astype(float)
    row = measure_vae.bound(16, x)
    assert row["elbo"] == pytest.approx(row["reconstruction"] - row["kl"])
    assert row["gap"] >= 0 and row["kl 1"] < 0.05
    assert measure_vae.neighbors(1) > 0.5


def test_vae_report(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                    monkeypatch: pytest.MonkeyPatch) -> None:
    fake_mnist(tmp_path)
    monkeypatch.setattr(measure_vae, "SHOWN", 4)
    measure_vae.main([str(tmp_path), "collapse"], latents=(3,), epochs=1)
    out = capsys.readouterr().out
    assert out.count("3 dimensions") == 3 and out.count("neighbors") == 3

