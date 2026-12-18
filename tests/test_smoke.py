import cv2
import numpy as np
import pytest

from jutsu_cam.effects.base import Shot
from jutsu_cam.effects.smoke import CLEARS_BY, SWAP_AT, SWAP_BLEND, SmokePoof

SHAPE = (1080, 1920, 3)
ROOM = np.full(SHAPE, (60, 90, 120), np.uint8)
LIVE = np.full(SHAPE, (60, 90, 120), np.uint8)


def person(x=960, arm=True, scale=1.0):
    mask = np.zeros(SHAPE[:2], np.float32)
    cv2.ellipse(mask, (x, 450), (int(140 * scale), int(190 * scale)), 0, 0, 360, 1, -1)
    cv2.ellipse(mask, (x, 1100), (int(430 * scale), int(460 * scale)), 0, 180, 360, 1, -1)
    if arm:
        cv2.line(mask, (x + 350, 1000), (x + 440, 420), 1, 110)
    return mask


def start(mask, seed=0):
    effect = SmokePoof(seed)
    effect.trigger(Shot(LIVE, ROOM, lambda frame: mask), 0.0)
    return effect


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(
    "mask",
    [person(), person(arm=False), person(x=300), person(x=1750), person(scale=0.35), person(scale=1.6)],
    ids=["arm up", "arm down", "left edge", "right edge", "far", "close"],
)
def test_smoke_hides_the_silhouette_at_the_swap(mask, seed):
    effect = start(mask, seed)
    for age in (SWAP_AT - SWAP_BLEND, SWAP_AT, SWAP_AT + SWAP_BLEND):
        alpha = effect.smoke_layer(SHAPE, age)[:, :, 3]
        inside = cv2.resize(mask, alpha.shape[::-1]) > 0.5
        assert (alpha[inside] >= 230).mean() >= 0.98


def test_smoke_is_gone_at_the_end():
    assert start(person()).smoke_layer(SHAPE, CLEARS_BY).max() == 0


def test_nobody_in_view_still_poofs_in_the_middle():
    alpha = start(np.zeros(SHAPE[:2], np.float32)).smoke_layer(SHAPE, SWAP_AT)[:, :, 3]
    assert alpha[270, 480] == 255


def test_inputs_are_not_modified():
    live, room = LIVE.copy(), ROOM.copy()
    effect = SmokePoof(0)
    shot = Shot(live, room, lambda frame: person())
    effect.trigger(shot, 0.0)
    for age in (0.1, SWAP_AT, 0.6):
        effect.render(shot, age)
    assert (live == LIVE).all() and (room == ROOM).all()
