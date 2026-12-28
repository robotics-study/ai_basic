import numpy as np
import pytest

from ai.vision.shapes import (
    MOST,
    SIZE,
    box,
    classes,
    mask,
    owners,
    photograph,
    render,
)


@pytest.mark.parametrize("seed", range(1, 30))
def test_every_object_is_inside_the_image_and_at_least_half_visible(seed: int) -> None:
    scene, image = photograph(seed)
    own = owners(scene)
    assert 1 <= len(scene.things) <= MOST and image.shape == (3, SIZE, SIZE)
    for i, thing in enumerate(scene.things):
        left, top, right, bottom = box(thing)
        assert 0 <= left < right <= SIZE and 0 <= top < bottom <= SIZE
        whole = mask(thing)
        assert whole.sum() <= (right - left) * (bottom - top)
        assert 2 * np.sum(own == i) >= whole.sum()


def test_labels_and_pixels_belong_to_the_same_object() -> None:
    scene, image = photograph(3)
    own, labels, clean = owners(scene), classes(scene), render(scene)
    assert ((labels == 0) == (own < 0)).all()
    np.testing.assert_allclose(clean[:, own < 0], scene.table)
    for i, thing in enumerate(scene.things):
        assert set(labels[own == i]) == {1 + thing.kind}
        assert np.max(np.ptp(clean[:, own == i], axis=1)) == 0
    assert np.std(image - clean) == pytest.approx(0.08, rel=0.03)


def test_the_seed_determines_the_image() -> None:
    np.testing.assert_array_equal(photograph(5)[1], photograph(5)[1])
    assert photograph(5)[0] != photograph(6)[0]
