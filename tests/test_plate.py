from concurrent.futures import Future

import numpy as np
import pytest

from jutsu_cam.plate import LOOK_EVERY, Room, match_brightness
from jutsu_cam.vision import LIKELY
from tests.test_fill import wall
from tests.test_smoke import person

SHIRT = (40, 30, 160)


def right_away(work, *args):
    done = Future()
    done.set_result(work(*args))
    return done


class Sitter:
    """Someone sitting in front of a wall while the room is being learned."""

    def __init__(self, submit=right_away):
        self.room = Room(submit)
        self.wall = wall()
        self.now = 0.0

    def sit(self, looks, x=960, light=1.0, mask=None):
        mask = person(x, arm=False) if mask is None else mask
        frame = np.clip(self.wall * light, 0, 255).astype(np.uint8)
        frame[mask > 0] = SHIRT
        for _ in range(looks):
            assert self.room.is_due(self.now)
            self.room.look(frame, mask, self.now)
            self.now += LOOK_EVERY
        return self

    def error(self, light=1.0):
        truth = np.clip(self.wall * light, 0, 255)
        return np.abs(self.room.picture - truth).max(axis=2)


NOBODY = np.zeros((1080, 1920), np.float32)


def test_ready_in_about_a_second_without_stepping_away():
    sitter = Sitter().sit(5)
    assert sitter.room.ready
    assert (sitter.error() > 40).mean() < 0.01
    assert 0.15 < sitter.room.guessed < 0.4


def test_moving_aside_shows_the_real_room():
    sitter = Sitter().sit(5)
    before = sitter.room.guessed
    sitter.sit(5, x=500).sit(5, x=1450)
    assert sitter.room.guessed < before / 2
    sitter.sit(5, mask=NOBODY)
    assert sitter.room.guessed == 0
    assert np.median(sitter.error()) <= 1


def test_sitting_still_for_long_never_becomes_part_of_the_room():
    sitter = Sitter().sit(100)
    assert (np.abs(sitter.room.picture - np.array(SHIRT)).max(axis=2) > 40).all()


def test_someone_missed_at_first_is_removed_once_noticed():
    sitter = Sitter()
    missed = wall()
    missed[person(arm=False) > 0] = SHIRT
    for _ in range(6):
        sitter.room.look(missed, NOBODY, sitter.now)
        sitter.now += LOOK_EVERY
    assert sitter.room.ready and sitter.room.guessed == 0
    sitter.sit(15)
    assert (np.abs(sitter.room.picture - np.array(SHIRT)).max(axis=2) > 40).all()
    assert (sitter.error() > 40).mean() < 0.01


def test_a_generous_outline_does_not_undo_what_was_learned():
    sitter = Sitter().sit(5, mask=NOBODY)
    outline = np.where(person(arm=False, scale=1.3) > 0, np.float32(LIKELY), 0)
    outline[person(arm=False, scale=0.6) > 0] = 1
    frame = wall()
    frame[person(arm=False) > 0] = SHIRT
    for _ in range(5):
        sitter.room.look(frame, outline, sitter.now)
        sitter.now += LOOK_EVERY
    assert sitter.room.guessed == 0


def test_something_moving_is_not_mistaken_for_the_room():
    room, now = Room(right_away), 0.0
    for step in range(25):
        frame = wall()
        frame[300:700, 100 + step * 60 : 300 + step * 60] = (0, 255, 0)  # not recognized as a person
        room.look(frame, NOBODY, now)
        now += LOOK_EVERY
    green = (room.picture[:, :, 1].astype(int) - room.picture[:, :, 0]) > 120
    assert green.mean() < 0.005


def test_the_hidden_part_follows_the_light():
    sitter = Sitter().sit(5)
    for light in (0.97, 0.94, 0.91, 0.88, 0.85, 0.85, 0.85):
        sitter.sit(1, light=light)
    behind = person(arm=False) > 0
    assert np.median(sitter.error(0.85)[behind]) <= 8


def test_moving_the_camera_starts_over():
    sitter = Sitter().sit(5)
    sitter.wall = np.rot90(wall((1920, 1080))).copy()
    sitter.sit(4)
    assert not sitter.room.ready
    sitter.sit(8)
    assert sitter.room.ready
    assert np.median(sitter.error()) <= 4


def test_a_different_frame_size_starts_over():
    room = Sitter().sit(5).room
    room.look(wall((720, 1280)), np.zeros((720, 1280), np.float32), 100.0)
    assert not room.ready
    assert room.picture.shape == (720, 1280, 3)


def test_what_was_seen_while_guessing_is_kept():
    jobs = []

    def later(work, *args):
        jobs.append((Future(), work, args))
        return jobs[-1][0]

    sitter = Sitter(later).sit(5)
    assert not sitter.room.ready
    sitter.sit(5, mask=NOBODY)
    future, _, (picture, _) = jobs[0]
    future.set_result(np.zeros_like(picture))
    sitter.sit(1, mask=NOBODY)
    assert sitter.room.ready
    assert sitter.error().max() <= 2


def test_brightness_follows_the_room_and_not_the_person():
    room = np.full((1080, 1920, 3), (100, 120, 140), np.uint8)
    live = (room * 1.2).astype(np.uint8)
    mask = np.zeros((1080, 1920), np.float32)
    mask[300:, 600:1300] = 1.0
    live[mask > 0.5] = 0
    assert np.abs(match_brightness(room, live, mask).astype(int) - (120, 144, 168)).max() <= 2


@pytest.mark.parametrize("mask", [np.ones((1080, 1920), np.float32), NOBODY], ids=["close up", "nobody"])
def test_brightness_match_returns_its_own_copy(mask):
    room = np.full((1080, 1920, 3), 100, np.uint8)
    matched = match_brightness(room, room, mask)
    assert (matched == 100).all()
    assert matched is not room
