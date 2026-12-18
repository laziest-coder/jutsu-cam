import numpy as np
import pytest

from jutsu_cam.effects.base import Shot
from jutsu_cam.effects.crows import LEAVE_BY, Crows
from tests.test_smoke import SHAPE, person
from tests.test_snap import ROOM, SHIRT, scene


def share_of(color, picture):
    return (np.abs(picture.astype(int) - color).max(axis=2) < 12).mean()


def started(mask, seed=0):
    effect = Crows(seed)
    effect.trigger(scene(mask), 0.0)
    return effect


def test_you_leave_piece_by_piece_until_only_the_room_is_left():
    shot, effect = scene(person()), started(person())
    frames = [effect.render(shot, age) for age in np.arange(0, effect.duration, 1 / 15)]
    you = [share_of(SHIRT, frame) for frame in frames]
    assert you[0] > 0.9 * (person() > 0.5).mean()
    assert all(later <= earlier + 0.002 for earlier, later in zip(you, you[1:], strict=False))
    assert share_of(SHIRT, effect.render(shot, LEAVE_BY + 0.05)) == 0
    assert (effect.render(shot, effect.duration) == ROOM).all()


def test_the_face_goes_last():
    mask = person(arm=False)
    effect = started(mask)
    picture = effect.render(scene(mask), 0.95)
    face, chest = np.s_[300:600, 850:1070], np.s_[850:1080, 700:1220]
    assert share_of(SHIRT, picture[face]) > share_of(SHIRT, picture[chest]) + 0.2


def test_black_birds_fill_the_air():
    effect = started(person())
    picture = effect.render(scene(person()), LEAVE_BY)
    dark = picture.max(axis=2) < 60
    dark[person() > 0] = False
    assert dark.mean() > 0.01


def test_second_sign_puts_you_back_where_you_are_now():
    effect = started(person(x=600))
    for age in (1.0, effect.duration):
        effect.render(scene(person(x=600)), age)
    now_here = scene(person(x=1300))
    effect.trigger(now_here, 10.0)
    almost = effect.render(now_here, 10.0 + effect.duration - 0.02)
    assert np.abs(almost.astype(int) - now_here.live).mean() < 1.5
    assert effect.render(now_here, 10.0 + effect.duration) is now_here.live
    assert not effect.active


@pytest.mark.parametrize("shape", [(720, 1280), SHAPE[:2], (1328, 1760), (487, 861)])
def test_any_frame_size_works_even_with_nobody_in_it(shape):
    room = np.random.default_rng(0).integers(0, 255, (*shape, 3), np.uint8)
    for mask in (np.zeros(shape, np.float32), np.ones(shape, np.float32)):
        shot = Shot(room.copy(), room, lambda frame, mask=mask: mask)
        effect = Crows(seed=0)
        effect.trigger(shot, 0.0)
        for age in np.arange(0.0, effect.duration, 0.2):
            assert effect.render(shot, age).shape == (*shape, 3)
        assert (shot.room == room).all()
