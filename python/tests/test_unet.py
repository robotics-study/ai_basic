from pathlib import Path

import numpy as np
import torch
from test_training_data import fake_mnist

from ai.core import load_weights
from ai.generative import train_unet, unet

MAPS = (8, 8, 16)


def test_numpy_network_equals_the_trained_one() -> None:
    tensors = {k: v.detach().double() + 0.1 for k, v in train_unet.init(0, MAPS).items()}
    params = {k: v.numpy() for k, v in tensors.items()}
    x = np.random.default_rng(0).normal(size=(2, 1, 28, 28))
    t, label = np.array([0.1, 0.8]), [3, 10]
    torch.set_default_dtype(torch.float64)
    try:
        want = train_unet.forward(tensors, torch.tensor(x), torch.tensor(t), torch.tensor(label))
    finally:
        torch.set_default_dtype(torch.float32)
    np.testing.assert_allclose(
        unet.forward(params, x, t, np.array(label))["out"], want.numpy(), atol=1e-9)


def test_group_norm_standardizes_each_group() -> None:
    x = np.random.default_rng(1).normal(3, 5, (2, 16, 4, 4))
    y = unet.group_norm(x, np.ones(16), np.zeros(16)).reshape(2, unet.GROUPS, -1)
    np.testing.assert_allclose(y.mean(-1), 0, atol=1e-12)
    np.testing.assert_allclose(y.var(-1), 1, atol=1e-4)


def test_doubling_reverses_halving_on_constant_blocks() -> None:
    x = np.arange(8.0).reshape(1, 2, 2, 2)
    np.testing.assert_allclose(unet.halve(unet.double(x)), x)


def test_time_features_separate_neighboring_levels() -> None:
    f = unet.time_features(np.array([0.1, 0.101, 0.9]), 32)
    assert f.shape == (3, 32) and np.abs(f).max() <= 1
    assert np.linalg.norm(f[0] - f[1]) > 0.5


def test_training_lowers_the_loss_and_writes_int8(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    fake_mnist(tmp_path)
    small = train_unet.train
    monkeypatch.setattr(train_unet, "train",
                        lambda x, y, steps: small(x, y, steps, batch=16, maps=MAPS))
    train_unet.main([str(tmp_path), str(tmp_path / "unet.bin"), "120"])
    params, about = load_weights(tmp_path / "unet.bin")
    loss = about["loss"]
    assert about["steps"] == 120 and isinstance(loss, float) and loss < 0.7
    assert params["class.w"].shape == (11, 64)
