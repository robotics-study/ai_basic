import gzip
from pathlib import Path

import numpy as np
import pytest

from ai import export_golden
from ai.core import load_weights, save_weights
from ai.sequence import train_chars
from ai.vision import cnn, cnn_train, measure_cnn


def write_idx(path: Path, values: np.ndarray) -> None:
    dims = b"".join(n.to_bytes(4, "big") for n in values.shape)
    path.write_bytes(gzip.compress(bytes([0, 0, 8, values.ndim]) + dims + values.tobytes()))


def fake_mnist(folder: Path, n: int = 200) -> None:
    """Digit d is a bright bar at column 2d + 4, which a tiny run can learn."""
    labels = np.arange(n, dtype=np.uint8) % 10
    images = np.zeros((n, 28, 28), np.uint8)
    for image, label in zip(images, labels, strict=True):
        image[6:22, 2 * int(label) + 4] = 255
    for split in ("train", "t10k"):
        write_idx(folder / f"{split}-images-idx3-ubyte.gz", images)
        write_idx(folder / f"{split}-labels-idx1-ubyte.gz", labels)


def test_load_scales_pixels(tmp_path: Path) -> None:
    fake_mnist(tmp_path)
    x, y = cnn_train.load(tmp_path, "train")
    assert x.shape == (200, 1, 28, 28) and np.max(x) == 1 and y[13] == 3


def test_training_learns_an_easy_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_mnist(tmp_path)
    # A shift would turn one bar into the next digit's bar, so leave the images in place here.
    monkeypatch.setattr(cnn_train, "shift", lambda x, rng: x)
    x, y = cnn_train.load(tmp_path, "train")
    params = cnn_train.train(x, y, epochs=30, rng=np.random.default_rng(0), batch=20)
    assert cnn_train.accuracy(params, x, y) > 0.9


def test_shift_moves_at_most_two_pixels() -> None:
    x = np.zeros((1, 1, 28, 28))
    x[0, 0, 14, 14] = 1
    for seed in range(20):
        _, _, r, c = np.argwhere(cnn_train.shift(x, np.random.default_rng(seed)))[0]
        assert abs(r - 14) <= 2 and abs(c - 14) <= 2


def test_translation_fills_with_zeros() -> None:
    x = np.arange(9.0).reshape(1, 1, 3, 3) + 1
    down, left = (measure_cnn.translate(x, *m)[0, 0] for m in ((1, 0), (0, -1)))
    np.testing.assert_array_equal(down, [[0, 0, 0], [1, 2, 3], [4, 5, 6]])
    np.testing.assert_array_equal(left, [[2, 3, 0], [5, 6, 0], [8, 9, 0]])


def test_measure_cnn_reports_every_shift(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fake_mnist(tmp_path, 40)
    save_weights(tmp_path / "cnn.bin", cnn.init_params(np.random.default_rng(0)))
    measure_cnn.main([str(tmp_path), str(tmp_path / "cnn.bin")])
    train, shift, test = (line.split() for line in capsys.readouterr().out.splitlines())
    assert [int(s) for s in shift[1:]] == list(measure_cnn.SHIFTS)
    # Both splits hold the same images, so the accuracy without a shift equals the training one.
    assert len(test) == len(shift) and test[1] == train[1]


def test_golden_covers_every_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_mnist(tmp_path)
    (tmp_path / "src/data").mkdir(parents=True)
    (tmp_path / "src/weights").symlink_to(export_golden.DOCS / "src/weights")
    monkeypatch.setattr(export_golden, "DOCS", tmp_path)
    out = export_golden.golden(tmp_path)
    assert set(out) == {"cnn", "rnn", "lstm", "transformer", "seq2seq", "llm", "vlm", "vla"}
    assert (tmp_path / "src/data/digits.json").exists()


def test_commands_write_weights(tmp_path: Path) -> None:
    fake_mnist(tmp_path)
    cnn_train.main([str(tmp_path), str(tmp_path / "cnn.bin")], epochs=1)
    params, about = load_weights(tmp_path / "cnn.bin")
    assert params["fc.w"].shape == (784, 10) and "test_accuracy" in about
    (tmp_path / "text.txt").write_text("the cat sat on the mat. " * 200)
    train_chars.main(["rnn", str(tmp_path / "text.txt"), str(tmp_path / "rnn.bin"), "2"])
    params, about = load_weights(tmp_path / "rnn.bin")
    assert params["U"].shape == (256, 256) and about["alphabet"] == train_chars.ALPHABET
