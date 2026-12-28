from pathlib import Path

import numpy as np
import pytest
import torch

from ai.vision import measure_segmentation as measure
from ai.vision import segmentation as s
from ai.vision import train_segmentation as training
from ai.vision.shapes import photograph
from ai.vision.training import export

RNG = np.random.default_rng(0)


def test_cross_entropy_gradient() -> None:
    scores, labels = RNG.normal(size=(4, 6)), RNG.integers(4, size=6)
    _, grad = s.cross_entropy(scores, labels)
    for index in np.ndindex(scores.shape):
        step = np.zeros_like(scores)
        step[index] = 1e-6
        numeric = (s.cross_entropy(scores + step, labels)[0]
                   - s.cross_entropy(scores - step, labels)[0]) / 2e-6
        assert grad[index] == pytest.approx(numeric, abs=1e-8)


@pytest.mark.parametrize("smooth", [0, 1])
def test_dice_gradient(smooth: float) -> None:
    p, g = RNG.uniform(size=8), RNG.integers(2, size=8).astype(float)
    _, grad = s.dice_loss(p, g, smooth)
    for i in range(8):
        step = 1e-6 * np.eye(8)[i]
        numeric = (s.dice_loss(p + step, g, smooth)[0] - s.dice_loss(p - step, g, smooth)[0]) / 2e-6
        assert grad[i] == pytest.approx(numeric, abs=1e-7)


def test_dice_is_a_function_of_the_iou_for_masks() -> None:
    a, b = RNG.integers(2, size=50), RNG.integers(2, size=50)
    j = np.sum(a & b) / np.sum(a | b)
    assert 1 - s.dice_loss(a.astype(float), b.astype(float))[0] == pytest.approx(2 * j / (1 + j))


def test_confusion_and_iou_by_hand() -> None:
    truth, predicted = np.array([0, 0, 0, 0, 1, 1]), np.array([0, 0, 0, 1, 1, 0])
    counts = s.confusion(truth, predicted, 3)
    np.testing.assert_array_equal(counts, [[3, 1, 0], [1, 1, 0], [0, 0, 0]])
    np.testing.assert_allclose(s.class_iou(counts), [3 / 5, 1 / 3, 0])


def test_components() -> None:
    m = np.array([[1, 1, 0, 1], [0, 1, 0, 0], [1, 0, 0, 1]], bool)
    np.testing.assert_array_equal(s.components(m), [[1, 1, 0, 2], [0, 1, 0, 0], [3, 0, 0, 4]])


def test_prompt_marks_a_disc() -> None:
    image = photograph(1)[1]
    x = s.prompted(image, 10, 20)
    assert x.shape == (4, 64, 64) and x[3].sum() == 13 and x[3, 10, 22] == 1


def test_touching_and_near_edges() -> None:
    own = np.array([[0, 0, 1], [-1, 2, 2]])
    assert measure.touching(own, np.array([0, 0, 1])) == {0, 1}
    labels = np.zeros((64, 64), int)
    labels[:, 32:] = 1
    assert measure.near_edges(labels).sum() == 4 * 64
    assert measure.mask_iou(own == 0, own == 0) == 1


@pytest.mark.parametrize("skip", [True, False])
def test_the_exported_network_equals_the_trained_one(skip: bool) -> None:
    torch.manual_seed(0)
    net = training.UNet(3, 5, skip)
    x = torch.rand(4, 3, 64, 64)
    net(x)
    net.eval()
    out = s.forward(export(net), x[0].double().numpy())
    np.testing.assert_allclose(out["out"], net(x[:1]).detach().numpy()[0], atol=1e-5)
    assert out["mid"].shape == (48, 8, 8) and out["dec2"].shape == (16, 32, 32)


def test_training_and_measuring_every_variant(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    names = []
    for variant in ("skip", "plain", "dice", "prompt"):
        names.append(str(tmp_path / f"{variant}.bin"))
        training.main([names[-1], variant, "2"], count=6)
    assert "86213 parameters" in capsys.readouterr().out
    measure.main(names, count=2)
    text = capsys.readouterr().out
    assert text.count("mIoU") == 3 and "prompt alone" in text
