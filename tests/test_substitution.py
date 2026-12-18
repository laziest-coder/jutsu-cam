import cv2
import numpy as np
import pytest

from jutsu_cam.effects.base import Shot
from jutsu_cam.effects.smoke import SWAP_AT, SWAP_BLEND
from jutsu_cam.effects.substitution import DROPS_AT, Substitution
from tests.test_smoke import LIVE, ROOM, SHAPE, person

BODIES = {
    "arm up": person(),
    "left edge": person(x=300),
    "right edge": person(x=1750),
    "far": person(scale=0.35),
    "close": person(scale=1.6),
    "nobody": np.zeros(SHAPE[:2], np.float32),
}


@pytest.fixture(params=BODIES, scope="module")
def vanished(request):
    """The effect after its first trigger, and the mask it was triggered with."""
    mask = BODIES[request.param]
    effect = Substitution(seed=0)
    effect.trigger(Shot(LIVE, ROOM, lambda frame: mask), 0.0)
    return effect, mask


def log_alpha(effect, age):
    blank = np.zeros((*SHAPE[:2], 4), np.uint8)
    effect._log.draw(blank, age)
    return blank[:, :, 3]


def covered(effect, shape_mask):
    """Worst share of the given shape hidden by smoke around the swap."""
    shares = []
    for age in (SWAP_AT - SWAP_BLEND, SWAP_AT, SWAP_AT + SWAP_BLEND):
        alpha = effect.smoke_layer(SHAPE, age)[:, :, 3]
        inside = cv2.resize(shape_mask, alpha.shape[::-1], interpolation=cv2.INTER_AREA) > 0.5
        shares.append((alpha[inside] >= 230).mean())
    return min(shares)


def test_log_appears_only_behind_the_smoke(vanished):
    effect, _ = vanished
    assert covered(effect, log_alpha(effect, SWAP_AT).astype(np.float32) / 255) >= 0.97


def test_log_falls_lands_and_comes_to_rest(vanished):
    effect, _ = vanished
    log = effect._log
    heights = [log.pose(age)[1] for age in np.linspace(DROPS_AT, DROPS_AT + log.fall_time, 10)]
    assert heights == sorted(heights) and heights[-1] > heights[0]
    assert log.pose(effect.duration - 1 / 30) == pytest.approx(log.pose(effect.duration), abs=1.0)


def test_resting_log_stands_in_view_on_the_bottom_edge(vanished):
    effect, _ = vanished
    alpha = log_alpha(effect, effect.duration)
    left, top, width, height = cv2.boundingRect(alpha)
    assert top + height == SHAPE[0]
    assert height > 150
    assert 0 < left and left + width < SHAPE[1]


def test_log_stays_while_hidden_and_returning_smoke_hides_it():
    live = np.full(SHAPE, 200, np.uint8)
    mask = person(x=700)
    effect = Substitution(seed=0)
    effect.trigger(Shot(live, ROOM, lambda frame: mask), 0.0)
    effect.render(Shot(live, ROOM, lambda frame: mask), 1.0)
    hidden = effect.render(Shot(live, ROOM, lambda frame: mask), 5.0)
    log = log_alpha(effect, effect.duration)
    room = hidden[log == 0]
    assert (room == room[0]).all()  # nothing but the room around the log
    assert (hidden[log == 255] != room[0]).any()

    elsewhere = person(x=1500)  # you moved while hidden
    effect.trigger(Shot(live, ROOM, lambda frame: elsewhere), 10.0)
    assert covered(effect, log.astype(np.float32) / 255) >= 0.98
    assert covered(effect, elsewhere) >= 0.98
    back = effect.render(Shot(live, ROOM, lambda frame: elsewhere), 11.9)
    assert (back == live).all()
