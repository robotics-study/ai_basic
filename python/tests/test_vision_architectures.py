import numpy as np
import pytest

from ai.vision import measure_architectures as measure
from ai.vision.architectures import (
    Layer,
    Style,
    efficientnet,
    influence,
    inverted,
    networks,
    report,
    separable,
    stack,
)
from ai.vision.cnn import init_params


@pytest.mark.parametrize(("name", "parameters", "low", "high"), [
    # Parameters of the public models; multiplications (in 1e9) as printed in the papers.
    ("VGG-16", 138_357_544, 15.3, 15.6), ("ResNet-34", 21_797_672, 3.6, 3.7),
    ("ResNet-50", 25_557_032, 3.8, 3.9), ("MobileNet", 4_231_976, 0.568, 0.570),
    ("EfficientNet-B0", 5_288_548, 0.38, 0.40), ("ConvNeXt-T", 28_589_128, 4.4, 4.5),
])
def test_costs_agree_with_the_published_models(
        name: str, parameters: int, low: float, high: float) -> None:
    rows = report(next(n for n in networks() if n.name == name))
    assert sum(r.parameters for r in rows) == parameters
    assert low < sum(r.multiplications for r in rows) / 1e9 < high


def test_depthwise_separable_ratio() -> None:
    full = Layer(64, 128, 3, extra=0).multiplications(14)
    parts = [Layer(a.inp, a.out, a.k, groups=a.groups, extra=0) for a in separable(64, 128)]
    assert sum(p.multiplications(14) for p in parts) / full == pytest.approx(1 / 128 + 1 / 9)


def test_inverted_bottleneck_formula() -> None:
    assert sum(Layer(a.inp, a.out, a.k, groups=a.groups, extra=0).parameters()
               for a in inverted(96, 7)) == 49 * 96 + 8 * 96**2


def test_receptive_field_equals_the_support_of_the_influence() -> None:
    for style in ("plain", "bottleneck", "separable", "convnext"):
        chosen: Style = style
        net = stack(chosen, 1, 3, 2, True)
        for i, row in enumerate(report(net)[:-1]):
            assert np.count_nonzero(influence(net, i).sum(0)) == min(row.field, net.size)


@pytest.mark.parametrize("residual", [False, True])
def test_variance_of_the_influence(residual: bool) -> None:
    net = stack("plain", 2, 3, 1, residual)
    last = report(net)[-2]
    g = influence(net, len(net.blocks) - 1)
    profile, x = g.sum(0), np.arange(net.size)
    assert last.field < net.size and profile.sum() == pytest.approx(1)
    mean = profile @ x
    assert profile @ (x - mean) ** 2 == pytest.approx(last.variance)


def test_scaling_multiplies_the_cost() -> None:
    def cost(*factors: float) -> int:
        depth, width, size = factors
        return sum(r.multiplications for r in report(efficientnet(depth, width, int(size))))

    base = cost(1, 1, 224)
    assert cost(1, 1, 448) / base == pytest.approx(4, rel=0.01)
    assert cost(2, 1, 224) / base == pytest.approx(2, rel=0.05)
    assert cost(1, 2, 224) / base == pytest.approx(4, rel=0.1)


def test_linear_probe_separates_a_separable_set() -> None:
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(4), 10)
    x = 5 * np.eye(4)[y] + rng.normal(0, 0.1, (40, 4))
    w = measure.linear_probe(x, y)
    assert ((np.hstack([x, np.ones((40, 1))]) @ w.T).argmax(1) == y).all()


def test_transfer_runs_every_method() -> None:
    digits = init_params(np.random.default_rng(0))
    for method in ("pixels", "random features", "scratch", "frozen features", "fine-tuning"):
        chosen: measure.Method = method
        value = measure.transfer_accuracy(digits, chosen, 2, 0, steps=3, test=5)
        assert 0 <= value <= 1


def test_the_distance_to_the_solution_with_few_examples() -> None:
    """Gradient descent from w0 keeps the part of the error that the examples do not see."""
    rng = np.random.default_rng(1)
    p, n = 12, 5
    target, start = rng.normal(size=p), rng.normal(size=p)
    lost = []
    for _ in range(4000):
        x = rng.normal(size=(n, p))
        w = start + np.linalg.pinv(x) @ (x @ target - x @ start)
        lost.append(np.sum((w - target) ** 2))
    assert np.mean(lost) == pytest.approx((1 - n / p) * np.sum((target - start) ** 2), rel=0.03)


def test_tables_are_printed(
        capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(measure, "load_weights",
                        lambda _: (init_params(np.random.default_rng(0)), {}))
    monkeypatch.setattr(measure, "transfer_accuracy", lambda *_: 0.5)
    measure.main(["none"], (1, 2), 2)
    out = capsys.readouterr().out
    assert "138,357,544" in out and "fine-tuning      50.0±0.0 50.0±0.0" in out


def test_rank_theorem_of_the_separable_convolution() -> None:
    """The best factorization with one kernel per map loses the smaller singular value."""
    kernels = np.array([[1.0, 2, 1], [-1, 0, 1]])
    u, s, v = np.linalg.svd(kernels, full_matrices=False)
    np.testing.assert_allclose(s**2, [6, 2])
    left = kernels - s[0] * np.outer(u[:, 0], v[0])
    assert np.sum(left**2) / np.sum(kernels**2) == pytest.approx(1 / 4)


def test_bounds_on_the_gradient_of_residual_blocks() -> None:
    rng, c, n = np.random.default_rng(2), 0.1, 50
    delta = start = rng.normal(size=8)
    for _ in range(n):
        j = rng.normal(size=(8, 8))
        delta = delta + c * (j / np.linalg.norm(j, 2)).T @ delta
    ratio = np.linalg.norm(delta) / np.linalg.norm(start)
    assert (1 - c) ** n <= ratio <= (1 + c) ** n
