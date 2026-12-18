"""Runs the real Apple frameworks on drawn emoji, which Vision recognizes as hands."""

import AppKit
import cv2
import numpy as np
import pytest

from jutsu_cam.gestures import are_hands_up, is_seal, is_v_sign
from jutsu_cam.plate import SURE
from jutsu_cam.vision import LIKELY, VisionEngine


def draw_emoji(character, width=1920, height=1080, size=600):
    bitmap = AppKit.NSBitmapImageRep.alloc()
    bitmap = bitmap.initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(  # noqa: E501
        None, width, height, 8, 4, True, False, AppKit.NSDeviceRGBColorSpace, width * 4, 32
    )
    context = AppKit.NSGraphicsContext.graphicsContextWithBitmapImageRep_(bitmap)
    AppKit.NSGraphicsContext.setCurrentContext_(context)
    AppKit.NSColor.colorWithRed_green_blue_alpha_(0.45, 0.5, 0.55, 1).set()
    AppKit.NSRectFill(((0, 0), (width, height)))
    font = AppKit.NSFont.fontWithName_size_("Apple Color Emoji", size)
    AppKit.NSString.stringWithString_(character).drawAtPoint_withAttributes_(
        (width * 0.36, height * 0.18), {AppKit.NSFontAttributeName: font}
    )
    pixels = np.frombuffer(bitmap.bitmapData(), np.uint8, count=width * height * 4)
    return cv2.cvtColor(pixels.reshape(height, width, 4), cv2.COLOR_RGBA2BGR)


@pytest.fixture(scope="module")
def engine():
    return VisionEngine()


@pytest.fixture(autouse=True)
def unrelated_pictures(monkeypatch):
    monkeypatch.setattr("jutsu_cam.vision.FACES_EVERY", 0)


@pytest.mark.parametrize("character", ["✋🏼", "🖖🏼"])
@pytest.mark.parametrize("size", [(1920, 1080), (1278, 718)], ids=["1080p", "padded rows"])
def test_open_hands_are_seen_but_are_not_a_v_sign(engine, character, size):
    hands = engine.hands(draw_emoji(character, *size, size=size[1] * 0.55))
    assert hands
    assert not any(is_v_sign(hand, size[1]) or is_seal(hand, size[1]) for hand in hands)
    points = hands[0].points
    assert points[12][1] < points[0][1]  # fingertip above the wrist: the image is the right way up


def test_mask_of_an_empty_picture_is_empty(engine):
    mask = engine.person_mask(np.full((1080, 1920, 3), 128, np.uint8))
    assert mask.shape == (1080, 1920)
    assert mask.max() < 0.5


def test_two_raised_palms_are_hands_up(engine):
    one = draw_emoji("✋🏼", 960, 1080, 450)
    both = np.hstack((one, cv2.flip(one, 1)))
    assert are_hands_up(engine.hands(both), 1080)
    assert not are_hands_up(engine.hands(np.hstack((one, np.full_like(one, 130)))), 1080)


@pytest.mark.parametrize("size", [(1920, 1080), (1278, 718)], ids=["1080p", "padded rows"])
def test_a_face_without_a_mask_still_counts_as_a_person(engine, size, monkeypatch):
    width, height = size
    picture = draw_emoji("🧍🏽‍♂️", 2 * height, 2 * height, 1.2 * height)
    rows, columns = np.nonzero(np.abs(picture.astype(int) - picture[0, 0]).max(axis=2) > 8)
    top, middle = rows.min(), (columns.min() + columns.max()) // 2
    frame = np.full((height, width, 3), picture[0, 0])
    below, half = height - height // 6, height // 2
    left = width // 2 - half
    frame[height // 6 :, left : left + 2 * half] = picture[top : top + below, middle - half : middle + half]
    monkeypatch.setattr(engine, "_silhouette", lambda frame: np.zeros(frame.shape[:2], np.float32))
    mask = engine.person_mask(frame)
    figure = np.abs(frame.astype(int) - picture[0, 0]).max(axis=2) > 8
    assert (mask[figure] >= LIKELY).mean() > 0.97
    assert (mask > 0).mean() < 0.6
    assert figure[mask > SURE].mean() > 0.9  # the certain part is really the person
