"""A picture of your own to show while you are hidden, instead of the room the camera sees."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import Quartz
from Foundation import NSURL

LARGEST = 4096  # pixels along the longer side; phone photos are bigger than any webcam picture


class BackgroundError(RuntimeError):
    """The picture cannot be used; the message says why."""


class Background:
    """Stands in for plate.Room, with nothing to learn."""

    ready = True
    guessed = 0.0

    def __init__(self, picture: np.ndarray):
        self.picture = picture

    def is_due(self, now: float) -> bool:
        return False

    def look(self, frame: np.ndarray, mask: np.ndarray, now: float) -> None:
        pass

    def forget(self) -> None:
        pass


def load_picture(path: Path) -> np.ndarray:
    """BGR, upright. macOS does the reading, so iPhone photos (HEIC) and their colors work too."""
    path = path.expanduser()
    if not path.is_file():
        raise BackgroundError(f"There is no picture at {path}")
    source = Quartz.CGImageSourceCreateWithURL(NSURL.fileURLWithPath_(str(path.resolve())), None)
    options = {
        Quartz.kCGImageSourceCreateThumbnailFromImageAlways: True,
        Quartz.kCGImageSourceCreateThumbnailWithTransform: True,  # turn photos the right way up
        Quartz.kCGImageSourceThumbnailMaxPixelSize: LARGEST,
    }
    image = Quartz.CGImageSourceCreateThumbnailAtIndex(source, 0, options) if source else None
    if image is None:
        raise BackgroundError(f"{path} is not a picture that macOS can open")

    width, height = Quartz.CGImageGetWidth(image), Quartz.CGImageGetHeight(image)
    pixels = np.zeros((height, width, 4), np.uint8)
    context = Quartz.CGBitmapContextCreate(
        pixels,
        width,
        height,
        8,
        4 * width,
        Quartz.CGColorSpaceCreateWithName(Quartz.kCGColorSpaceSRGB),
        Quartz.kCGImageAlphaPremultipliedFirst | Quartz.kCGBitmapByteOrder32Little,  # BGRA
    )
    Quartz.CGContextDrawImage(context, Quartz.CGRectMake(0, 0, width, height), image)
    return pixels[:, :, :3].copy()
