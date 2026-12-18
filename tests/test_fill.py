import cv2
import numpy as np
import pytest

from jutsu_cam.fill import fill_hole
from tests.test_smoke import person


def wall(shape=(1080, 1920)):
    """A wall lit from the left, with a skirting board and a floor."""
    height, width = shape
    picture = np.full((height, width, 3), (190, 200, 210), np.float32)
    picture[round(height * 0.78) :] = (235, 235, 235)
    picture[round(height * 0.80) :] = (70, 100, 140)
    picture *= np.linspace(1.05, 0.8, width, dtype=np.float32)[None, :, None]
    return np.clip(picture, 0, 255).astype(np.uint8)


def with_person(room, hole):
    picture = room.copy()
    picture[hole] = (40, 30, 160)
    return picture


def test_a_plain_room_comes_back_almost_exactly():
    room, hole = wall(), person(arm=False) > 0
    filled = fill_hole(with_person(room, hole), hole)
    error = np.abs(filled.astype(int) - room).max(axis=2)[hole]
    assert np.median(error) <= 4
    assert (error > 30).mean() < 0.03


def test_a_wall_lit_from_one_side_has_no_seam():
    room, hole = wall(), person(arm=False) > 0
    filled = fill_hole(with_person(room, hole), hole)
    row = cv2.GaussianBlur(filled, (0, 0), 8)[800, 600:1320, 1].astype(int)
    assert np.abs(row[10:] - row[:-10]).max() <= 3


def test_no_trace_of_the_person_is_left():
    room, hole = wall(), person() > 0
    filled = fill_hole(with_person(room, hole), hole)
    redness = filled[:, :, 2].astype(int) - filled[:, :, 0]
    assert redness[hole].max() < 100  # the floor is the reddest thing in the room, at 70


def test_everything_outside_the_hole_is_untouched():
    room, hole = wall(), person() > 0
    picture = with_person(room, hole)
    before = picture.copy()
    filled = fill_hole(picture, hole)
    far = cv2.dilate(hole.astype(np.uint8), np.ones((31, 31))) == 0
    assert (filled[far] == picture[far]).all()
    assert (picture == before).all()


@pytest.mark.parametrize("shape", [(720, 1280), (1080, 1920), (1328, 1760), (487, 861)])
@pytest.mark.parametrize("covered", [0.0, 0.5, 0.95, 1.0])
def test_any_size_and_any_amount_hidden(shape, covered):
    hole = np.zeros(shape, bool)
    hole[:, : round(shape[1] * covered)] = True
    assert fill_hole(wall(shape), hole).shape == (*shape, 3)
