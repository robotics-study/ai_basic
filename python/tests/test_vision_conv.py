import numpy as np
import pytest

from ai.vision.cnn import conv
from ai.vision.conv import conv2d, conv_matrix, conv_transpose2d

RNG = np.random.default_rng(0)


def test_default_arguments_give_the_layer_of_the_cnn_page() -> None:
    x, w, b = RNG.normal(size=(2, 3, 8, 8)), RNG.normal(size=(4, 3, 3, 3)), RNG.normal(size=4)
    np.testing.assert_allclose(conv2d(x, w, b), conv(x, w, b))


def test_groups_are_independent_convolutions() -> None:
    x, w = RNG.normal(size=(1, 4, 6, 6)), RNG.normal(size=(6, 2, 3, 3))
    parts = [conv2d(x[:, :2], w[:3]), conv2d(x[:, 2:], w[3:])]
    np.testing.assert_allclose(conv2d(x, w, groups=2), np.concatenate(parts, 1))


def test_dilation_equals_a_kernel_with_zeros() -> None:
    x, w = RNG.normal(size=(1, 1, 9, 9)), RNG.normal(size=(1, 1, 3, 3))
    wide = np.zeros((1, 1, 5, 5))
    wide[:, :, ::2, ::2] = w
    np.testing.assert_allclose(conv2d(x, w, dilation=2), conv2d(x, wide))


@pytest.mark.parametrize(("k", "stride", "padding", "size"),
                         [(2, 2, 0, 8), (3, 1, 1, 7), (4, 2, 1, 8), (3, 2, 1, 7)])
def test_transposed_convolution_is_the_adjoint(
        k: int, stride: int, padding: int, size: int) -> None:
    w = RNG.normal(size=(5, 3, k, k))
    x = RNG.normal(size=(2, 3, size, size))
    forward = conv2d(x, w, stride=stride, padding=padding)
    y = RNG.normal(size=forward.shape)
    back = conv_transpose2d(y, w, np.zeros(3), stride, padding)
    assert back.shape == x.shape
    assert np.sum(forward * y) == pytest.approx(np.sum(x * back))


def test_matrix_of_the_layer() -> None:
    w, x = np.array([1.0, 2, 3]), RNG.normal(size=7)
    m = conv_matrix(w, 7, stride=2, padding=1)
    image = np.tile(x[None, None, None], (1, 1, 1, 1))
    kernel = np.zeros((1, 1, 3, 3))
    kernel[0, 0, 1] = w                 # acts along the columns only
    np.testing.assert_allclose(m @ x, conv2d(image, kernel, stride=2)[0, 0, 0])
    assert conv_matrix(w, 7, dilation=2).shape == (3, 7)


def test_overlap_of_the_kernels_is_even_only_if_the_stride_divides_the_size() -> None:
    counts = {k: conv_transpose2d(np.ones((1, 1, 6, 6)), np.ones((1, 1, k, k)), stride=2)[0, 0, 6]
              for k in (3, 4)}
    assert set(counts[4][3:-3]) == {4} and len(set(counts[3][3:-3])) == 2


@pytest.mark.parametrize(("dilations", "width", "used"),
                         [((1, 2, 4), 15, 15), ((2, 2, 2), 13, 7), ((1, 1, 1), 7, 7)])
def test_pixels_read_by_dilated_layers(dilations: tuple[int, ...], width: int, used: int) -> None:
    x = np.eye(41 * 41).reshape(-1, 1, 41, 41)[41 * 20:41 * 21]   # the pixels of the middle row
    for dilation in dilations:
        x = conv2d(x, np.ones((1, 1, 3, 3)), padding=dilation, dilation=dilation)
    read = np.flatnonzero(x[:, 0, 20, 20])
    assert read[-1] - read[0] + 1 == width and len(read) == used


def test_bilinear_upsampling() -> None:
    m = conv_matrix(np.array([1.0, 3, 3, 1]) / 4, 8, stride=2, padding=1)
    np.testing.assert_allclose(m.T @ [0, 4, 8, 12], [0, 1, 3, 5, 7, 9, 11, 9])
