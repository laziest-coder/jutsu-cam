import numpy as np
import pytest

from jutsu_cam.effects.base import Shot
from jutsu_cam.effects.snap import CRUMBLE_BY, FLASH_SECONDS, ThanosSnap
from tests.test_smoke import SHAPE, person

ROOM = np.full(SHAPE, (60, 90, 120), np.uint8)
SHIRT = (200, 40, 40)


def scene(mask, color=SHIRT):
    live = ROOM.copy()
    live[mask > 0.5] = color
    return Shot(live, ROOM, lambda frame: mask)


def changed(picture):
    """Where the picture differs from the empty room."""
    return (np.abs(picture.astype(int) - ROOM).max(axis=2) > 12).mean()


def play(effect, shot, start=0.0, fps=30):
    frames = [effect.render(shot, start + i / fps) for i in range(int(effect.duration * fps))]
    return frames[int(FLASH_SECONDS * fps) + 1 :]  # the flash changes every pixel, so skip it


def test_you_crumble_until_only_the_room_is_left():
    shot = scene(person())
    effect = ThanosSnap(seed=0)
    effect.trigger(shot, 0.0)
    frames = play(effect, shot)
    intact = [(np.abs(f.astype(int) - SHIRT).max(axis=2) < 12).mean() for f in frames]
    assert intact[0] > 0.9 * (person() > 0.5).mean()
    assert all(later <= earlier + 0.002 for earlier, later in zip(intact, intact[1:], strict=False))
    assert changed(frames[-1]) < 0.001
    assert (effect.render(shot, effect.duration) == ROOM).all()


def test_dust_blows_away_from_where_you_were():
    mask = person(x=600, arm=False)
    shot = scene(mask)
    effect = ThanosSnap(seed=0)
    effect.trigger(shot, 0.0)
    halfway = play(effect, shot)[30]
    outside = np.abs(halfway.astype(int) - ROOM).max(axis=2) > 12
    outside[mask > 0] = False
    columns = np.nonzero(outside)[1]
    assert len(columns) > 2000
    assert np.median(columns) > 600  # toward the side of the frame with more room


def test_body_stays_live_while_it_crumbles():
    mask = person()
    effect = ThanosSnap(seed=0)
    effect.trigger(scene(mask), 0.0)
    effect.render(scene(mask), 0.5)
    green = effect.render(scene(mask, color=(40, 200, 40)), 0.6)
    assert (np.abs(green.astype(int) - (40, 200, 40)).max(axis=2) < 12).mean() > 0.8 * (mask > 0.5).mean()


def test_moving_into_a_crumbled_spot_changes_nothing():
    still, moved = ThanosSnap(seed=0), ThanosSnap(seed=0)
    for effect in (still, moved):
        effect.trigger(scene(person()), 0.0)
        for age in np.arange(0.0, CRUMBLE_BY + 0.1, 1 / 30):
            effect.render(scene(person()), age)
    everywhere = scene(np.ones(SHAPE[:2], np.float32))
    age = CRUMBLE_BY + 0.15
    assert (moved.render(everywhere, age) == still.render(scene(person()), age)).all()


def test_second_snap_puts_you_back_where_you_are_now():
    effect = ThanosSnap(seed=0)
    effect.trigger(scene(person(x=600)), 0.0)
    play(effect, scene(person(x=600)))
    effect.render(scene(person(x=600)), 5.0)
    now_here = scene(person(x=1300))
    effect.trigger(now_here, 10.0)
    frames = play(effect, now_here, start=10.0)
    assert np.abs(frames[-1].astype(int) - now_here.live).mean() < 1.0
    assert effect.render(now_here, 10.1 + effect.duration) is now_here.live
    assert not effect.active


@pytest.mark.parametrize("shape", [(720, 1280), (1080, 1920), (1328, 1760), (487, 861)])
def test_any_frame_size_works_even_with_nobody_in_it(shape):
    rng = np.random.default_rng(0)
    room = rng.integers(0, 255, (*shape, 3), np.uint8)
    for mask in (np.zeros(shape, np.float32), np.ones(shape, np.float32)):
        shot = Shot(room.copy(), room, lambda frame, mask=mask: mask)
        effect = ThanosSnap(seed=0)
        effect.trigger(shot, 0.0)
        for age in np.arange(0.0, effect.duration, 0.2):
            assert effect.render(shot, age).shape == (*shape, 3)
