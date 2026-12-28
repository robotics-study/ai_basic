import numpy as np
import pytest

from ai.foundations import approximation as ap
from ai.foundations import measure_linear_mlp_autodiff as measure
from ai.foundations import mlp
from ai.foundations.points import sample
from ai.foundations.rng import Rng


def tent(x: ap.Array) -> ap.Array:
    return 1 - np.abs(2 * x - 1)


def pieces(values: ap.Array, x: ap.Array) -> int:
    """Number of affine pieces of a function sampled on a grid that contains its knots."""
    slopes = np.diff(values) / np.diff(x)
    return 1 + int((np.abs(np.diff(slopes)) > 1e-6).sum())


def test_interpolation_has_n_units_and_obeys_the_bounds() -> None:
    x = np.linspace(0, 1, 4001)
    for n in (1, 3, 10, 40):
        for f, lipschitz, curvature in ((np.sin, 1.0, np.sin(1)), (np.exp, np.e, np.e),
                                        (lambda v: np.abs(v - 0.37), 1.0, np.inf)):
            net = ap.interpolate(f, n)
            assert len(net.weights) == n
            np.testing.assert_allclose(net(np.arange(n + 1) / n), f(np.arange(n + 1) / n),
                                       atol=1e-12)
            error = np.abs(net(x) - f(x)).max()
            assert error <= lipschitz / (2 * n) + 1e-12 and error <= curvature / (8 * n * n) + 1e-12


def test_error_bound_is_attained_by_a_parabola() -> None:
    x = np.linspace(0, 1, 4001)
    assert np.abs(ap.interpolate(np.square, 4)(x) - x * x).max() == pytest.approx(2 / (8 * 16))


def test_shallow_network_has_at_most_n_plus_one_pieces() -> None:
    rng = np.random.default_rng(0)
    x = np.linspace(-1, 1, 2001)
    for n in (1, 4, 9):
        knots = rng.choice(np.arange(-900, 900), n, replace=False) / 1000
        net = ap.ReluSum(0.3, knots, rng.choice([-1, 1], n) * rng.uniform(1, 2, n))
        assert pieces(net(x), x) == n + 1


def test_deep_sawtooth_equals_the_composition() -> None:
    x = np.linspace(0, 1, 2**9 + 1)
    for depth in range(1, 7):
        spec, params = ap.sawtooth(depth)
        want = x
        for _ in range(depth):
            want = tent(want)
        out = mlp.forward(spec, params, x[:, None]).z[-1][:, 0]
        np.testing.assert_allclose(out, want, atol=1e-12)
        assert pieces(out, x) == 2**depth
        assert ap.patterns(spec, params, (x[:-1] + 1e-4)[:, None]) == 2**depth


def test_shallow_networks_miss_the_sawtooth() -> None:
    """Fewer than 2^(L-1) units leave an error of at least 1/2."""
    depth = 5
    x = np.arange(2**depth + 1) / 2**depth
    saw = np.arange(2**depth + 1) % 2
    rng = np.random.default_rng(1)
    for _ in range(50):
        knots = np.concatenate([[0], rng.uniform(0, 1, 2 ** (depth - 1) - 2)])
        design = np.column_stack([np.ones_like(x), np.maximum(x[:, None] - knots, 0)])
        weights = np.linalg.lstsq(design, saw, rcond=None)[0]
        assert np.abs(design @ weights - saw).max() >= 0.5 - 1e-12
    exact = ap.interpolate(lambda v: np.round(v * 2**depth) % 2, 2**depth)
    assert np.abs(exact(x) - saw).max() < 1e-9


def test_number_of_regions_of_lines_in_the_plane() -> None:
    assert [ap.most_regions(n) for n in range(5)] == [1, 2, 4, 7, 11]
    axis = np.linspace(-20, 20, 801)
    grid = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    for seed in range(5):
        spec = mlp.Spec((2, 4, 1))
        params = mlp.init(spec, Rng(seed))
        params["b1"] = np.array([[0.5, -0.4, 0.3, 0.8]])
        assert ap.patterns(spec, params, grid) <= ap.most_regions(4)
    # Three lines in general position reach the bound.
    params = {"W1": np.array([[1.0, 0], [0, 1], [1, 1]]), "b1": np.array([[0.0, 0, -1]]),
              "W2": np.ones((1, 3)), "b2": np.zeros((1, 1))}
    assert ap.patterns(mlp.Spec((2, 3, 1)), params, grid) == 7


def test_xor_by_two_units() -> None:
    x = np.array([[0.0, 0], [0, 1], [1, 0], [1, 1]])
    params = {"W1": np.ones((2, 2)), "b1": np.array([[0.0, -1]]),
              "W2": np.array([[1.0, -2]]), "b2": np.zeros((1, 1))}
    trace = mlp.forward(mlp.Spec((2, 2, 1)), params, x)
    np.testing.assert_array_equal(trace.a[1], [[0, 0], [1, 0], [1, 0], [2, 1]])
    np.testing.assert_array_equal(trace.z[2][:, 0], [0, 1, 1, 0])


def test_rescaling_and_permutation_keep_the_function() -> None:
    x, _ = sample("rings", 30, 2)
    spec = mlp.Spec((2, 5, 1))
    p = mlp.init(spec, Rng(4))
    c = np.array([0.5, 2, 3, 1, 10])
    order = [3, 1, 4, 0, 2]
    q = {"W1": (p["W1"] * c[:, None])[order], "b1": (p["b1"] * c)[:, order],
         "W2": (p["W2"] / c)[:, order], "b2": p["b2"]}
    np.testing.assert_allclose(mlp.forward(spec, p, x).z[2], mlp.forward(spec, q, x).z[2])


def test_training_solves_xor_and_rings() -> None:
    for kind in ("xor", "rings"):
        for activation in ("relu", "tanh"):
            run = ap.train(mlp.Spec((2, 8, 1), activation), kind, 0, 1.0, 1000)  # type: ignore[arg-type]
            assert run.accuracy == 1 and run.losses[-1] < 0.05 < run.losses[0]


def test_measurements() -> None:
    rows = measure.logistic_runs(200)
    assert len(rows) == 6 and rows[0]["loss"] < np.log(2)
    assert all(error <= bound for error, bound in measure.interpolation_errors((4, 8)))
    assert measure.xor_successes((8,), 2, 500) == [2]
    assert sum(measure.xor_end_values(3, 100).values()) == 3
    forward, central = measure.difference_errors()[4]
    assert central < forward
    costs = measure.checkpoint_costs()
    assert min(costs, key=lambda c: c.stored).stored == 16  # 2 sqrt(64)


def test_measurement_script_prints_every_table(monkeypatch: pytest.MonkeyPatch,
                                               capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(measure, "logistic_runs", lambda: [{"loss": 0.5}])
    monkeypatch.setattr(measure, "xor_successes", lambda: [1])
    monkeypatch.setattr(measure, "xor_end_values", lambda: {(0.35, 30): 1})
    measure.main()
    assert len(capsys.readouterr().out.splitlines()) == 6
