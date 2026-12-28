import math

import numpy as np
import pytest

from ai.foundations import measure_training
from ai.foundations.measure_training import (
    deep,
    iterations,
    last_mean,
    mean_cosine,
    output_after_one_step,
    rms_per_layer,
    stationary,
    tuned,
)
from ai.foundations.optimization import (
    NEWTON_SCHULZ,
    SADDLE,
    VALLEY,
    Kind,
    Optimizer,
    State,
    Surface,
    descend,
    noise_floor,
    online,
    orthogonalize,
    quadratic,
    radius,
    schedule,
    step,
)
from ai.foundations.rng import Rng


def run(opt: Optimizer, grads: list[list[float]], theta: list[float]) -> np.ndarray:
    state, x = State(), {"x": np.array([theta])}
    for g in grads:
        x = step(opt, x, {"x": np.array([g])}, state)
    return x["x"][0]


def test_rates_on_a_quadratic() -> None:
    for kappa in (4.0, 25, 100):
        plain, heavy = tuned(kappa)
        best = (math.sqrt(kappa) - 1) / (math.sqrt(kappa) + 1)
        for curvature in (1 / kappa, 1):
            assert abs(1 - plain.lr * curvature) == pytest.approx((kappa - 1) / (kappa + 1))
            assert radius(heavy.lr, heavy.beta1, curvature) == pytest.approx(best, abs=1e-6)
        # No other pair of constants has a smaller radius over the whole spectrum.
        for eta in np.linspace(0.05, 4, 40):
            for beta in np.linspace(0, 0.99, 40):
                worst = max(radius(eta, beta, 1 / kappa), radius(eta, beta, 1))
                assert worst >= best - 1e-9


def test_radius_is_the_spectral_radius() -> None:
    for eta, beta, h in ((1, 0.9, 0.3), (0.1, 0.2, 0.3), (9, 0.5, 0.3), (1, 0, 0.3)):
        matrix = np.array([[1 + beta - eta * h, -beta], [1, 0]])
        assert radius(eta, beta, h) == pytest.approx(np.abs(np.linalg.eigvals(matrix)).max())


def test_iterations_follow_the_rate() -> None:
    plain, heavy = tuned(100)
    assert iterations(plain, 100) == math.ceil(math.log(1e-6) / math.log(99 / 101))
    assert 60 < iterations(heavy, 100) < 120


def test_noise_floor_matches_a_simulation() -> None:
    for eta, beta in ((0.1, 0.0), (0.05, 0.8)):
        want = noise_floor(eta, beta, 1, 1)
        assert stationary(eta, beta, 100_000) == pytest.approx(want, rel=0.06)
    assert noise_floor(0.1, 0, 2, 3) == pytest.approx(0.1 * 9 / (2 * (2 - 0.2)))


def test_first_adam_step_does_not_depend_on_the_scale() -> None:
    for scale in (1e-3, 1.0, 1e3):
        moved = run(Optimizer("adam", 0.1), [[scale, -scale]], [1, 1])
        np.testing.assert_allclose(moved, [0.9, 1.1], atol=1e-5)
    # Without the correction the first step is (1 - beta1) / sqrt(1 - beta2) times larger.
    raw = run(Optimizer("adam", 0.1, correct=False), [[1.0]], [1])
    assert 1 - raw[0] == pytest.approx(0.1 * 0.1 / math.sqrt(0.001), rel=1e-4)


def test_worked_example_of_three_adam_steps() -> None:
    got = run(Optimizer("adam", 0.1), [[1, 0.01], [1, 0.01], [-1, 0.01]], [1, 1])
    np.testing.assert_allclose(got, [0.7738, 0.7], atol=1e-4)


def test_decoupled_decay_shrinks_all_weights_equally() -> None:
    grads = [[1.0, 0.01]] * 20
    plain = run(Optimizer("adam", 0.01), grads, [1, 1])
    coupled = run(Optimizer("adam", 0.01, decay=0.1), grads, [1, 1])
    apart = run(Optimizer("adamw", 0.01, decay=0.1), grads, [1, 1])
    np.testing.assert_allclose(coupled, plain, atol=5e-3)
    assert (apart < plain - 0.01).all() and apart[0] == pytest.approx(apart[1], abs=1e-5)
    # With SGD both forms are the same factor 1 - lr * decay.
    assert run(Optimizer("sgd", 0.1, decay=0.5), [[2.0]], [4])[0] == pytest.approx(4 * 0.95 - 0.2)


def test_adam_moves_to_the_worst_point_and_amsgrad_does_not() -> None:
    for large in (3.0, 10.0):
        beta2 = 1 / (1 + large**2)
        assert last_mean("adam", beta2, large, 3000) > 0.95
        assert last_mean("amsgrad", beta2, large, 30_000) < -0.95
    assert last_mean("adam", 0.99) < -0.95
    path = online(Optimizer("sgd", 0.1), lambda t: -1, 0, 30)
    assert path[-1] == 1 and len(path) == 31


def test_orthogonalize_acts_on_the_singular_values() -> None:
    for shape in ((4, 6), (6, 4)):
        m = Rng(2).normals(24).reshape(shape)
        u, s, vt = np.linalg.svd(m, full_matrices=False)
        a, b, c = NEWTON_SCHULZ
        x = s / np.linalg.norm(s)
        for _ in range(5):
            x = a * x + b * x**3 + c * x**5
        got = orthogonalize(m)
        np.testing.assert_allclose(got, u * x @ vt, atol=1e-10)
        values = np.linalg.svd(got)[1]
        assert 0.68 < np.min(values) and np.max(values) < 1.14
    np.testing.assert_array_equal(orthogonalize(np.zeros((2, 2))), 0)


def test_muon_step_has_the_scale_of_adamw() -> None:
    params = {"W": np.zeros((40, 10)), "b": np.ones((1, 3))}
    grads = {"W": Rng(1).normals(400).reshape(40, 10), "b": np.ones((1, 3))}
    new = step(Optimizer("muon", 1, decay=0.1, hidden=("W",)), params, grads, State())
    assert np.sqrt((new["W"] ** 2).mean()) == pytest.approx(0.2, rel=0.2)
    np.testing.assert_allclose(new["b"], 0.9 - 1, atol=1e-6)


def test_schedules() -> None:
    assert [schedule("cosine", t, 100) for t in (0, 50)] == pytest.approx([1, 0.5])
    assert schedule("linear", 75, 100) == 0.25 and schedule("constant", 75, 100) == 1
    assert [schedule("linear", t, 12, 4) for t in range(5)] == [0.25, 0.5, 0.75, 1, 1]


@pytest.mark.parametrize("surface", [quadratic(10), VALLEY, SADDLE])
def test_surfaces(surface: Surface) -> None:
    x, y, e = 0.7, -0.4, 1e-6
    want = [(surface.value(x + e, y) - surface.value(x - e, y)) / (2 * e),
            (surface.value(x, y + e) - surface.value(x, y - e)) / (2 * e)]
    np.testing.assert_allclose(surface.gradient(x, y), want, atol=1e-8)
    kinds: tuple[Kind, ...] = ("sgd", "momentum", "adam")
    for kind in kinds:
        path = descend(Optimizer(kind, 0.02), surface, (0.1, 1), 2000)
        assert surface.value(*path[-1]) < 1e-3
    assert len(descend(Optimizer("sgd", 5), quadratic(2), (1, 1), 500, 0.1)) < 30


def test_standard_parametrization_blows_up_with_the_width() -> None:
    size = [[np.median([abs(output_after_one_step(width, maximal, s)) for s in range(201)])
             for width in (32, 512)] for maximal in (False, True)]
    assert size[0][1] / size[0][0] == pytest.approx(16, rel=0.3)
    assert size[1][1] == pytest.approx(2, abs=0.2)


def test_signal_through_a_deep_network() -> None:
    z, g = rms_per_layer(deep("relu", 1, "none", False, 20), 0)
    # Halving the variance divides the root mean square by sqrt(2) per layer.
    assert z[18] / z[0] < 2**-7 and g[0] / g[18] < 2**-7
    z, _ = rms_per_layer(deep("relu", 2, "batch", True, 20), 0)
    assert 2 < z[18] / z[0] < 5
    assert mean_cosine(deep("relu", 2, "none", False, 20), 0, 19) > 0.8


def test_measurements_run(
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(measure_training, "iterations", lambda o, k: 1)
    monkeypatch.setattr(measure_training, "stationary", lambda e, b: 1.0)
    monkeypatch.setattr(measure_training, "last_mean", lambda k, b: 1.0)
    monkeypatch.setattr(measure_training, "RATES", {"sgd": (0.1,)})
    monkeypatch.setattr(measure_training, "REMEDIES", (("relu", 2, "none", False),))
    real = measure_training.final_losses
    monkeypatch.setattr(measure_training, "final_losses",
                        lambda spec, opt, steps, batch, seeds, kind="constant":
                        real(spec, opt, 2, batch, (0,), kind))
    monkeypatch.setattr(measure_training, "isotropic_risk", lambda p: 1.0)
    sweep = measure_training.sweep
    decomposition = measure_training.decomposition
    monkeypatch.setattr(measure_training, "sweep", lambda p, penalty: sweep(6, penalty, 2, 8))
    monkeypatch.setattr(measure_training, "decomposition",
                        lambda p, keep: decomposition(6, keep, 2, 8))
    for section in measure_training.SECTIONS.values():
        section()
    out = capsys.readouterr().out
    assert "nan" not in out and "sgd 0.1" in out and "penalty 0.1" in out
