import itertools
from pathlib import Path

import numpy as np
import pytest
import torch

from ai.core import save_weights
from ai.vision import detection as d
from ai.vision import measure_detection as measure
from ai.vision import train_detection as training
from ai.vision.shapes import photograph

RNG = np.random.default_rng(0)
Box = tuple[float, float, float, float]


def random_boxes(n: int) -> np.ndarray:
    low = RNG.uniform(0, 40, (n, 2))
    return np.hstack([low, low + RNG.uniform(4, 24, (n, 2))])


def random_detections(n: int) -> list[d.Detection]:
    return [d.Detection(int(RNG.integers(2)), float(RNG.uniform()), tuple(b))
            for b in random_boxes(n)]


def test_iou_is_symmetric_bounded_and_scale_invariant() -> None:
    a, b = random_boxes(20), random_boxes(30)
    value = d.iou(a, b)
    np.testing.assert_allclose(value, d.iou(b, a).T)
    np.testing.assert_allclose(value, d.iou(7 * a + 3, 7 * b + 3))
    np.testing.assert_allclose(np.diag(d.iou(a, a)), 1)
    assert np.min(value) >= 0 and np.max(value) < 1


def test_iou_by_hand() -> None:
    one = np.array([[0.0, 0, 10, 10]])
    np.testing.assert_allclose(d.iou(one, np.array([[5.0, 0, 15, 10]])), 1 / 3)
    s = 10 * (1 - np.sqrt(2 / 3))           # diagonal shift with an IoU of one half
    np.testing.assert_allclose(d.iou(one, one + s), 0.5)
    assert d.iou(one, one + 20).item() == 0


@pytest.mark.parametrize("threshold", [0.0, 0.3, 0.7])
def test_nms_keeps_separated_boxes_and_explains_every_removal(threshold: float) -> None:
    found = random_detections(60)
    kept = d.nms(found, threshold)
    assert d.nms(kept, threshold) == kept
    for a, b in itertools.combinations(kept, 2):
        assert a.kind != b.kind or d.iou(np.array([a.box]), np.array([b.box])) <= threshold
    for a in set(found) - set(kept):
        assert any(k.kind == a.kind and k.score >= a.score
                   and d.iou(np.array([a.box]), np.array([k.box])) > threshold for k in kept)


def test_nms_removes_nothing_at_threshold_one() -> None:
    found = random_detections(20)
    assert sorted(d.nms(found, 1), key=repr) == sorted(found, key=repr)


@pytest.mark.parametrize("gamma", [0, 0.5, 2, 5])
def test_focal_gradient(gamma: float) -> None:
    x = np.linspace(-6, 6, 25)
    for label in (0.0, 1.0):
        y, h = np.full(25, label), 1e-6
        numeric = (d.focal(x + h, y, gamma, 0.25)[0] - d.focal(x - h, y, gamma, 0.25)[0]) / (2 * h)
        np.testing.assert_allclose(d.focal(x, y, gamma, 0.25)[1], numeric, atol=1e-7)


def test_focal_loss_without_focusing_is_the_cross_entropy() -> None:
    x = np.array([-2.0, 0.5])
    loss, grad = d.focal(x, np.array([0.0, 1]), 0)
    p = d.sigmoid(x)
    np.testing.assert_allclose(loss, [-0.5 * np.log(1 - p[0]), -0.5 * np.log(p[1])])
    np.testing.assert_allclose(grad, [0.5 * p[0], 0.5 * (p[1] - 1)])
    assert np.isfinite(d.focal(np.array([-500.0, 500]), np.array([1.0, 0]), 2)[0]).all()


@pytest.mark.parametrize(("n", "m"), [(1, 1), (3, 3), (3, 6), (5, 5), (4, 7)])
def test_hungarian_against_enumeration(n: int, m: int) -> None:
    for _ in range(10):
        cost = RNG.normal(size=(n, m))
        chosen = d.hungarian(cost)
        least = min(sum(cost[i, j] for i, j in enumerate(p))
                    for p in itertools.permutations(range(m), n))
        assert len(set(chosen)) == n
        assert sum(cost[i, j] for i, j in enumerate(chosen)) == pytest.approx(least)


def test_matching_prefers_the_right_class_and_place() -> None:
    truth = [d.Detection(0, 1, (0, 0, 10, 10)), d.Detection(1, 1, (20, 20, 30, 30))]
    found = [d.Detection(1, 0.9, (21, 20, 31, 30)), d.Detection(0, 0.3, (0, 0, 10, 9)),
             d.Detection(0, 0.8, (40, 40, 50, 50))]
    assert d.match(found, truth) == [1, 0]


def test_average_precision_by_hand() -> None:
    """Three objects and the detections hit, miss, hit, miss, hit in order of their scores."""
    truth = [[d.Detection(0, 1, (10 * i, 0, 10 * i + 8, 8)) for i in range(3)]]
    boxes: list[Box] = [(0, 0, 8, 8), (0, 1, 8, 8), (10, 0, 18, 8), (50, 0, 58, 8), (20, 0, 28, 8)]
    found = [[d.Detection(0, 0.9 - 0.1 * i, b) for i, b in enumerate(boxes)]]
    recall, precision = d.curve(found, truth, 0, 0.5)
    np.testing.assert_allclose(recall, np.array([1, 1, 2, 2, 3]) / 3)
    np.testing.assert_allclose(precision, [1, 1 / 2, 2 / 3, 1 / 2, 3 / 5])
    assert d.average_precision(recall, precision) == pytest.approx((1 + 2 / 3 + 3 / 5) / 3)
    assert d.mean_ap(found, truth, 0.5) == d.average_precision(recall, precision)
    assert d.mean_ap(truth, truth, 0.95) == 1
    assert d.mean_ap([[]], truth, 0.5) == 0


def test_a_location_decodes_to_the_box_it_was_trained_on() -> None:
    scene, _ = photograph(4)
    kinds, boxes = training.targets(scene)
    center = d.STRIDE * (np.arange(16) + 0.5)
    x, y = np.meshgrid(center, center)
    distances = np.stack([x, y, x, y]) * np.array([1, 1, -1, -1])[:, None, None]
    distances = distances - boxes * np.array([1, 1, -1, -1])[:, None, None]
    p = (kinds == np.arange(d.CLASSES)[:, None, None]).astype(float)
    found, truth = d.decode(p, distances, 0.5), measure.objects(scene)
    assert found and {f.box for f in found} <= {t.box for t in truth}


def test_iou_loss_agrees_with_the_boxes() -> None:
    a, b = RNG.uniform(1, 9, (4, 1)), RNG.uniform(1, 9, (4, 1))
    boxes = [np.concatenate([-v[:2], v[2:]]).T for v in (a, b)]
    value = training.iou_loss(torch.tensor(a), torch.tensor(b)).item()
    assert value == pytest.approx(-np.log(d.iou(boxes[0], boxes[1]).item()))


def test_training_measuring_and_the_numpy_pass(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "d.bin"
    training.main([str(path), "4", "2", "1"], count=8)
    params, about = measure.load_weights(path)
    assert about["gamma"] == 2 and "75560 parameters" in capsys.readouterr().out
    image = photograph(1)[1]
    out = d.forward(params, image)
    assert out["p"].shape == (4, 16, 16) and (out["d"] > 0).all()
    assert d.detect(params, image, 0.5, 0.5) == d.nms(d.decode(out["p"], out["d"], 0.5), 0.5)
    params["head.b"][:4] += 2                       # some boxes, so that every table has content
    save_weights(path, params, (), gamma=2)
    measure.main([str(path), str(path)], count=3)
    text = capsys.readouterr().out
    assert "nms 1.0" in text and "gamma 2: easy negatives" in text and "mean" in text


def test_the_exported_layers_equal_the_trained_ones() -> None:
    net = training.network(0)
    x = torch.rand(4, 3, 64, 64)
    net(x)                                          # moves the running statistics
    net.eval()
    want = net(x[:1]).detach().numpy()[0]
    out = d.forward(training.export(net), x[0].double().numpy())
    np.testing.assert_allclose(out["p"], d.sigmoid(want[:4]), atol=1e-6)


def test_crowded_images() -> None:
    a, b = d.Detection(0, 1, (0, 0, 10, 10)), d.Detection(0, 1, (4, 0, 14, 10))
    assert measure.crowded([[a, b], [a, d.Detection(1, 1, b.box)]]) == [True, False]


def test_spacing_of_anchors_bounds_the_iou() -> None:
    w, s = 32.0, 16.0
    grid = np.array([[x - w / 2, y - w / 2, x + w / 2, y + w / 2]
                     for x in np.arange(0, 65, s) for y in np.arange(0, 65, s)])
    center = np.vstack([RNG.uniform(0, 64, (200, 2)), [[24, 24]]])
    best = np.max(d.iou(np.hstack([center - w / 2, center + w / 2]), grid), 1)
    q = (1 - s / (2 * w)) ** 2
    assert np.min(best) >= q / (2 - q) - 1e-12 and best[-1] == pytest.approx(q / (2 - q))


def test_certificate_of_the_matching_example() -> None:
    cost = np.array([[1.0, 2, 8], [2, 6, 9], [5, 7, 4]])
    u, v = np.array([2, 3, 4]), np.array([-1, 0, 0])
    chosen = d.hungarian(cost)
    reduced = cost - u[:, None] - v
    assert chosen == [1, 0, 2] and np.min(reduced) == 0
    assert all(reduced[i, j] == 0 for i, j in enumerate(chosen)) and u.sum() + v.sum() == 8


def test_minimum_of_the_expected_focal_loss_is_not_the_probability() -> None:
    p = np.linspace(0.001, 0.999, 9981)
    x = np.log(p / (1 - p))
    def expected(gamma: float) -> np.ndarray:
        return 0.1 * d.focal(x, np.ones(9981), gamma)[0] + 0.9 * d.focal(x, 0 * x, gamma)[0]
    assert p[np.argmin(expected(0))] == pytest.approx(0.1, abs=1e-3)
    assert p[np.argmin(expected(2))] == pytest.approx(0.306, abs=1e-3)
