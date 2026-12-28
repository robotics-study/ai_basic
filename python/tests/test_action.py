from pathlib import Path

import numpy as np
import pytest
import torch

from ai.action import measure_vla, tabletop, train_vla, vla
from ai.action.tabletop import Goal, Thing, World
from ai.core import load_weights
from ai.multimodal import clip, train_clip, train_vlm

RED = Thing(8, 8, "red", "circle")
BLUE = Thing(24, 24, "blue", "square")


def test_expert_finishes_every_episode() -> None:
    rng = np.random.default_rng(0)
    for _ in range(60):
        world, goal = tabletop.reset(rng)
        assert goal.cell not in {(t.y // 16) * 2 + t.x // 16 for t in world.things}
        for _ in range(16):
            world = tabletop.step(world, *tabletop.expert(world, goal))
            if tabletop.done(world, goal):
                break
        assert tabletop.done(world, goal)


def test_reset_where_filters_instructions() -> None:
    rng = np.random.default_rng(1)
    for _ in range(20):
        _, goal = tabletop.reset_where(rng, lambda g: "cross" not in g.words)
        assert "cross" not in goal.words


def test_render_marks_the_gripper() -> None:
    world = World((RED,), 16, 16)
    def white(image: np.ndarray) -> int:
        return int((image.min(0) == 1).sum())

    assert white(tabletop.render(world)) == 28
    assert white(tabletop.render(World((RED,), 16, 16, closed=True))) == 16
    held = World((RED,), 20, 20, closed=True, held=0)
    image = tabletop.render(held)
    assert tuple(image[:, 23, 23]) == (1.0, 0.15, 0.15) and image[:, 7, 7].sum() == 0
    noisy = tabletop.render(world, np.random.default_rng(0))
    assert np.min(noisy) >= 0 and np.max(noisy) <= 1


def test_step_grasps_carries_and_releases() -> None:
    world = World((RED, BLUE), 6, 7)
    assert tabletop.step(world, 0, 0, True).held is None           # two pixels away
    world = tabletop.step(world, 1, 0, True)
    assert world.held == 0 and world.closed
    world = tabletop.step(world, 3, -3, True)
    assert world.held == 0 and world.things[0] == RED              # moves only when released
    world = tabletop.step(world, 0, 0, False)
    assert world.held is None and (world.things[0].x, world.things[0].y) == (10, 4)
    edge = tabletop.step(World((), 31, 1), 3, -3, False)
    assert (edge.x, edge.y) == (32, 0)


def test_done_needs_the_object_released_in_the_cell() -> None:
    goal = Goal(0, 3, [])
    assert tabletop.done(World((Thing(25, 22, "red", "circle"),), 0, 0), goal)
    assert not tabletop.done(World((Thing(25, 22, "red", "circle"),), 0, 0, True, 0), goal)
    assert not tabletop.done(World((RED,), 0, 0), goal)
    assert tabletop.tokens(-3, 2, True) == ["x-3", "y+2", "close"]


def test_policy_decodes_one_token_per_slot() -> None:
    torch.manual_seed(0)
    p = train_vla.Vla().double().export()
    world, goal = tabletop.reset(np.random.default_rng(2))
    dx, dy, close = vla.act(p, tabletop.render(world), goal.words)
    assert -3 <= dx <= 3 and -3 <= dy <= 3 and isinstance(close, bool)
    assert vla.prompt(["put"])[-1] == vla.INDEX["?"]


def test_targets_are_the_three_action_tokens() -> None:
    images, rows = train_vla.collect(3, 0)
    assert len(images) == len(rows) and images.shape[1:] == (16, 192)
    tokens, targets = train_vla.batch(rows[:2], "cpu")
    for r, t in zip(rows[:2], targets.tolist(), strict=True):
        assert [x for x in t if x != -100] == r[-3:]
    assert tokens.shape[1] == max(map(len, rows[:2])) - 1


@pytest.fixture(scope="module")
def models(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("vla")
    train_clip.main([str(folder / "clip.bin"), "2"], count=300)
    train_vlm.main([str(folder / "clip.bin"), str(folder / "vlm.bin"), "2"], count=300)
    train_vla.main([str(folder / "pre.bin"), "4", "2", "--from", str(folder / "clip.bin"),
                    str(folder / "vlm.bin"), "--hold-out", "cross", "--co-train"])
    train_vla.main([str(folder / "raw.bin"), "4", "2"])
    return folder


def test_starting_from_the_vision_language_model(models: Path) -> None:
    language, _ = load_weights(models / "vlm.bin")
    vision, _ = load_weights(models / "clip.bin")
    model = train_vla.Vla()
    model.start_from(vision, language)
    p = model.export()
    np.testing.assert_allclose(p["token"][: len(language["token"])], language["token"], atol=1e-7)
    np.testing.assert_allclose(p["v.patch"], vision["v.patch"], atol=1e-7)
    _, about = load_weights(models / "pre.bin")
    assert about["pretrained"] is True and about["co_train"] is True
    assert about["held_out"] == "cross"
    image = tabletop.render(World((RED,), 9, 9))
    assert clip.patches(image).shape == (16, 192)


def test_disagreement_is_zero_for_the_expert_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    worlds: list[tuple[World, Goal]] = []
    real = tabletop.expert

    def expert(world: World, goal: Goal) -> tuple[int, int, bool]:
        worlds.append((world, goal))
        return real(world, goal)

    monkeypatch.setattr(tabletop, "expert", expert)
    monkeypatch.setattr(measure_vla, "act", lambda p, image, words: real(*worlds[-1]))
    assert measure_vla.disagreement({}, 3, True) == (0, 0)
    assert measure_vla.disagreement({}, 3, False) == (0, 0)
    monkeypatch.setattr(measure_vla, "act", lambda p, image, words: (0, 0, False))
    wrong, slight = measure_vla.disagreement({}, 3, True)
    assert 0 <= slight < wrong <= 1


def test_measurement_splits_the_held_out_shape(models: Path,
                                               capsys: pytest.CaptureFixture[str]) -> None:
    measure_vla.main([str(models / "pre.bin"), str(models / "raw.bin"), "--episodes", "2"])
    out = capsys.readouterr().out.splitlines()
    rows = [line for line in out[1:] if "disagreement" not in line]
    assert [line.split()[4] for line in rows] == ["without_cross", "with_cross", "all"]
    assert len(out) - 1 - len(rows) == 4
    assert set(measure_vla.groups("")) == {"all"}
    p, _ = load_weights(models / "raw.bin")
    success, _ = measure_vla.run(p, 2)
    assert 0 <= success <= 1
