import numpy as np
import pytest

from jutsu_cam.camera import CameraError, find_camera
from jutsu_cam.check import color_bars, same_bars
from jutsu_cam.output import fit

NAMES = ["OBS Virtual Camera", "Logitech Brio", "MacBook Pro Camera"]


def test_built_in_camera_is_the_default():
    assert find_camera(None, NAMES) == 2
    assert find_camera(None, NAMES[:2]) == 1


def test_camera_is_found_by_part_of_its_name():
    assert find_camera("brio", NAMES) == 1


@pytest.mark.parametrize("wanted", ["OBS", "missing"])
def test_virtual_camera_is_never_used_as_input(wanted):
    with pytest.raises(CameraError, match="Logitech Brio"):
        find_camera(wanted, NAMES)


def test_fit_fills_the_frame_without_stretching():
    tall = np.zeros((1328, 1760, 3), np.uint8)
    tall[664 - 100 : 664 + 100, 880 - 100 : 880 + 100] = 255
    result = fit(tall, 1920, 1080)
    assert result.shape == (1080, 1920, 3)
    white = result[:, :, 0] > 127
    assert white.any(axis=0).sum() == pytest.approx(white.any(axis=1).sum(), abs=2)


def test_color_bars_survive_resizing_but_a_blank_picture_fails():
    assert same_bars(color_bars(1280, 720))
    assert not same_bars(np.zeros((720, 1280, 3), np.uint8))
