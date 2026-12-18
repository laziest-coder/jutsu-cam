import itertools
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import Quartz
from Foundation import NSURL

from jutsu_cam.app import run
from jutsu_cam.background import Background, BackgroundError, load_picture
from jutsu_cam.cli import parse_args
from jutsu_cam.effects.cinema import BAR, AbsoluteCinema
from jutsu_cam.output import fit
from jutsu_cam.plate import match_brightness
from jutsu_cam.stage import Stage
from tests.test_fill import wall
from tests.test_smoke import person
from tests.test_stage import LIVE, Cut, FakeVision

SIZE = (1920, 1080)


def beach(width=1200, height=900):
    picture = np.full((height, width, 3), (235, 190, 110), np.uint8)
    picture[height // 2 :] = (150, 205, 235)
    picture[: height // 3, : width // 3] = (40, 40, 220)  # marks the top left
    return picture


def save(path, picture, kind, orientation=1):
    """Write a picture the way a phone does, with a note on how to turn it."""
    cv2.imwrite(str(path.with_suffix(".png")), picture)
    png = Quartz.CGImageSourceCreateWithURL(NSURL.fileURLWithPath_(str(path.with_suffix(".png"))), None)
    target = Quartz.CGImageDestinationCreateWithURL(NSURL.fileURLWithPath_(str(path)), kind, 1, None)
    details = {Quartz.kCGImagePropertyOrientation: orientation}
    Quartz.CGImageDestinationAddImage(target, Quartz.CGImageSourceCreateImageAtIndex(png, 0, None), details)
    assert Quartz.CGImageDestinationFinalize(target)
    return path


@pytest.mark.parametrize(
    "name, kind", [("a.png", "public.png"), ("a.jpg", "public.jpeg"), ("a.heic", "public.heic")]
)
def test_common_picture_files_open_with_their_colors(tmp_path, name, kind):
    loaded = load_picture(save(tmp_path / name, beach(), kind))
    assert loaded.shape == beach().shape
    assert np.abs(loaded.astype(int) - beach()).mean() < 2


def test_sideways_phone_photos_are_turned_upright(tmp_path):
    sideways = cv2.rotate(beach(), cv2.ROTATE_90_COUNTERCLOCKWISE)
    loaded = load_picture(save(tmp_path / "a.jpg", sideways, "public.jpeg", orientation=6))
    assert loaded.shape == beach().shape
    assert np.abs(loaded.astype(int) - beach()).mean() < 2


def test_missing_and_broken_files_say_what_is_wrong(tmp_path):
    with pytest.raises(BackgroundError, match="no picture at .*missing.jpg"):
        load_picture(tmp_path / "missing.jpg")
    with pytest.raises(BackgroundError, match="no picture at"):
        load_picture(tmp_path)
    (tmp_path / "notes.jpg").write_text("not a picture")
    with pytest.raises(BackgroundError, match="notes.jpg is not a picture"):
        load_picture(tmp_path / "notes.jpg")


def test_background_is_optional():
    assert parse_args([]).background is None
    assert parse_args(["--background", "beach.jpg"]).background.name == "beach.jpg"


def test_works_at_once_and_shows_exactly_your_picture_while_hidden():
    picture = fit(beach(), *SIZE)
    stage = Stage(FakeVision(), [Cut()], Background(picture))
    assert stage.process(LIVE, 0.0) is LIVE
    assert stage.status == "ready, you are visible"
    stage.look_again()
    stage.request()
    for now in np.arange(0.1, 2.0, 1 / 30):
        hidden = stage.process(LIVE, now)
    assert (hidden == picture).all()
    stage.request()
    for now in np.arange(2.1, 4.0, 1 / 30):
        back = stage.process(LIVE, now)
    assert back is LIVE


def test_a_photo_of_your_own_room_follows_the_light_but_another_place_does_not():
    mask = person(arm=False)
    live = (wall() * 0.85).astype(np.uint8)
    live[mask > 0] = (40, 30, 160)
    assert np.abs(match_brightness(wall(), live, mask).astype(int) - wall() * 0.85).max() <= 3
    elsewhere = fit(beach(), *SIZE)
    assert (match_brightness(elsewhere, live, mask) == elsewhere).all()


class TallCamera:
    """Delivers a taller picture than the output, like some MacBooks do."""

    def __init__(self, frames):
        self.left = frames

    def read(self, timeout):
        self.left -= 1
        return np.full((1328, 1760, 3), 130, np.uint8) if self.left >= 0 else None


class Recorder:
    def __init__(self):
        self.frames = []

    def send(self, frame):
        self.frames.append(frame)


def test_effects_are_placed_in_what_others_see_not_in_the_taller_camera_picture(monkeypatch):
    ticks = itertools.count()
    monkeypatch.setattr("jutsu_cam.app.time", SimpleNamespace(monotonic=lambda: next(ticks) / 60))
    stage, sent = Stage(FakeVision(), [AbsoluteCinema(0)], Background(fit(beach(), *SIZE))), Recorder()
    stage.request()
    run(TallCamera(60), stage, sent, None, SIZE, 30)
    last = sent.frames[-1]
    assert last.shape == (1080, 1920, 3)
    bar = round(BAR * 1080)
    assert last[: bar - 1].max() == 0 and last[-bar + 1 :].max() == 0
    assert last[bar + 60 : bar + 160, 800:1100].mean() > 60


@pytest.mark.parametrize("room, offered", [(None, True), (Background(fit(beach(), *SIZE)), False)])
def test_looking_again_is_only_offered_when_there_is_something_to_learn(room, offered, capsys):
    run(TallCamera(1), Stage(FakeVision(), [Cut()], room), None, None, SIZE, 30)
    assert ("r: look at the room again" in capsys.readouterr().out) == offered
