from pathlib import Path

import numpy as np
import pytest
import torch
from test_training_data import fake_mnist

from ai.core import load_weights, softmax
from ai.vision import measure_vit as measure
from ai.vision import train_vit as training
from ai.vision import vit
from ai.vision.conv import conv2d

RNG = np.random.default_rng(0)


def tiny(seed: int = 0) -> tuple[training.VisionTransformer, dict[str, np.ndarray]]:
    torch.manual_seed(seed)
    net = training.VisionTransformer(width=16, depth=2)
    return net, training.export(net)


def test_the_patch_projection_is_a_strided_convolution() -> None:
    image, weight = RNG.normal(size=(3, 12, 8)), RNG.normal(size=(5, 3 * 16))
    rows = vit.patches(image, 4) @ weight.T
    maps = conv2d(image[None], weight.reshape(5, 3, 4, 4), stride=4, padding=0)[0]
    np.testing.assert_allclose(rows.T.reshape(maps.shape), maps, atol=1e-12)


def test_assemble_inverts_patches() -> None:
    image = RNG.normal(size=(2, 8, 12))
    np.testing.assert_array_equal(vit.assemble(vit.patches(image, 4), image.shape, 4), image)


def test_numpy_and_torch_agree() -> None:
    net, p = tiny()
    image = RNG.uniform(size=(1, 28, 28))
    scores, stream, weights = vit.forward(p, image, 4, 4)
    want = net(torch.from_numpy(image[None]).float()).detach().numpy()[0]
    np.testing.assert_allclose(scores, want, atol=1e-5)
    assert len(stream) == 3 and weights[0].shape == (4, 50, 50)


def test_moving_patches_with_their_positions_changes_nothing() -> None:
    _, p = tiny()
    image = RNG.uniform(size=(1, 28, 28))
    order = RNG.permutation(49).tolist()
    moved = vit.assemble(vit.patches(image, 4)[order], (1, 28, 28), 4)
    base, _, attention = vit.forward(p, image, 4, 4)
    same, _, other = vit.forward(vit.permute_positions(p, order), moved, 4, 4)
    np.testing.assert_allclose(same, base, atol=1e-12)
    np.testing.assert_allclose(other[1][:, 0, 1:], attention[1][:, 0, 1:][:, order], atol=1e-12)
    assert np.abs(vit.forward(p, moved, 4, 4)[0] - base).max() > 1e-6


def test_nine_heads_reproduce_a_convolution() -> None:
    """Head h scores the offset d by -a |d - D_h|^2, and its value matrix is one kernel entry."""
    x, w = RNG.normal(size=(2, 7, 7)), RNG.normal(size=(3, 2, 3, 3))
    at = np.indices((7, 7)).reshape(2, -1).T
    offsets = at[None] - at[:, None]
    out = np.zeros((49, 3))
    for row in range(3):
        for col in range(3):
            scores = -60.0 * ((offsets - [row - 1, col - 1]) ** 2).sum(-1)
            out += softmax(scores) @ x.reshape(2, -1).T @ w[:, :, row, col].T
    want = conv2d(x[None], w)[0]
    inner = out.T.reshape(3, 7, 7)[:, 1:-1, 1:-1]
    np.testing.assert_allclose(inner, want[:, 1:-1, 1:-1], atol=1e-12)


def test_cost_by_counting() -> None:
    assert vit.attention_cost(3136, 96) == (115_605_504, 1_888_223_232)
    assert vit.attention_cost(3136, 96, 7) == (115_605_504, 29_503_488)
    # One window that covers all tokens is global attention.
    assert vit.attention_cost(49, 8, 7) == vit.attention_cost(49, 8)


def test_the_torch_cnn_equals_the_numpy_cnn() -> None:
    from ai.vision import cnn
    x = RNG.uniform(size=(2, 1, 28, 28))
    want = cnn.forward(cnn.init_params(np.random.default_rng(3)), x)["scores"]
    got = training.Cnn(3)(torch.from_numpy(x).float()).detach().numpy()
    np.testing.assert_allclose(got, want, atol=1e-5)
    assert training.Cnn(3, 7)(torch.zeros(1, 1, 28, 28)).shape == (1, 7)


def test_shuffled_images_have_the_requested_patches() -> None:
    x, order = torch.rand(2, 1, 28, 28), torch.randperm(49)
    moved = training.shuffled(x, order)
    want = vit.patches(x[1].numpy(), 4)[order.numpy()]
    np.testing.assert_array_equal(vit.patches(moved[1].numpy(), 4), want)
    assert training.shuffled(x, None) is x


def test_position_similarity_by_hand() -> None:
    e = np.array([[9, 9], [1, 0], [0, 1], [1, 0], [0, 2]], float)
    got = measure.position_similarity({"position": e})
    assert got == pytest.approx({0: 1, 1: 0.5, 2: 0})


def test_training_and_measuring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                capsys: pytest.CaptureFixture[str]) -> None:
    fake_mnist(tmp_path)
    monkeypatch.setattr(measure, "SEEDS", 1)
    out = tmp_path / "vit.bin"
    training.main([str(tmp_path), str(out), "3"])
    p, about = load_weights(out)
    assert about["patch"] == 4 and p["position"].shape == (50, 64)
    for args in (["size", "20"], ["order", "20"], ["distill", "20"], ["position", str(out)]):
        measure.main([str(tmp_path), *args], steps=2)
    measure.rates(training.digits(tmp_path, "train"), 2, count=20, held_out=10)
    text = capsys.readouterr().out
    for name in ("CNN 20 rearranged", "distilled ViT 20", "squared distance 72", "ViT rate 0.003"):
        assert name in text


def test_the_rate_command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    asked = []
    monkeypatch.setattr(measure, "digits", lambda *a: (torch.zeros(1), torch.zeros(1)))
    monkeypatch.setattr(measure, "rates", lambda train, steps: asked.append(steps))
    measure.main([str(tmp_path), "rate"], steps=5)
    assert asked == [5]
