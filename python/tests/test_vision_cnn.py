import numpy as np

from ai.vision import cnn


def test_conv_matches_hand_computed_values() -> None:
    x = np.arange(9.0).reshape(1, 1, 3, 3)
    w = np.zeros((1, 1, 3, 3))
    w[0, 0, 1, 0], w[0, 0, 1, 2] = -1, 1  # right neighbour minus left neighbour
    out = cnn.conv(x, w, np.array([0.5]))[0, 0]
    np.testing.assert_allclose(out, [[1.5, 2.5, -0.5], [4.5, 2.5, -3.5], [7.5, 2.5, -6.5]])


def test_pool_keeps_the_largest_value() -> None:
    x = np.arange(16.0).reshape(1, 1, 4, 4)
    np.testing.assert_array_equal(cnn.pool(x)[0, 0], [[5, 7], [13, 15]])


def test_gradients_match_finite_differences() -> None:
    rng = np.random.default_rng(0)
    params = cnn.init_params(rng)
    x, y = rng.uniform(0, 1, (3, 1, 28, 28)), np.array([1, 7, 4])
    _, grads = cnn.loss_and_grads(params, x, y)
    for name, p in params.items():
        for _ in range(6):
            i = tuple(int(rng.integers(n)) for n in p.shape)
            keep, eps = p[i], 1e-6
            p[i] = keep + eps
            up = cnn.loss_and_grads(params, x, y)[0]
            p[i] = keep - eps
            down = cnn.loss_and_grads(params, x, y)[0]
            p[i] = keep
            assert abs((up - down) / (2 * eps) - grads[name][i]) < 1e-6, name


def test_shapes_and_probabilities() -> None:
    a = cnn.forward(cnn.init_params(np.random.default_rng(1)), np.zeros((2, 1, 28, 28)))
    assert a["pool1"].shape == (2, 8, 14, 14) and a["pool2"].shape == (2, 16, 7, 7)
    np.testing.assert_allclose(a["probs"].sum(1), 1)
