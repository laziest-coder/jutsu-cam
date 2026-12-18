"""Absolute cinema: raise both palms and the call turns into a black-and-white film still.

You stay in the picture, so this one needs no empty room. It ends by itself.
"""

from __future__ import annotations

import AppKit
import cv2
import numpy as np

from jutsu_cam.effects.base import Effect, Shot
from jutsu_cam.effects.sprites import over

CAPTION = "ABSOLUTE CINEMA"
FONTS = ("Didot-Bold", "Baskerville-Bold", "TimesNewRomanPS-BoldMT")
SECONDS = 5.5
FADE_IN, FADE_OUT = 0.45, 0.5
CAPTION_FROM, CAPTION_FADE = 0.7, 0.5
ZOOM = 0.16  # how much closer the slow push gets
BAR = 0.095  # height of each black bar, as a share of the frame
GRAIN = 9.0


class AbsoluteCinema(Effect):
    name = "cinema"
    gesture = "hands_up"

    def __init__(self, seed: int | None = None):
        self._rng = np.random.default_rng(seed)
        self._started: float | None = None
        self._size: tuple[int, int] | None = None

    @property
    def active(self) -> bool:
        return self._started is not None

    @property
    def busy(self) -> bool:
        return self.active

    def trigger(self, shot: Shot, now: float) -> None:
        self._started = now
        if self._size != shot.live.shape[:2]:
            self._prepare(*shot.live.shape[:2])
        self._focus = _face(shot.mask)

    def render(self, shot: Shot, now: float) -> np.ndarray:
        age = now - self._started
        if age >= SECONDS:
            self._started = None
            return shot.live
        height, width = self._size
        strength = min(_ease(age / FADE_IN), _ease((SECONDS - age) / FADE_OUT))

        close = 1 + ZOOM * _ease(age / SECONDS) * strength
        x, y = self._focus
        # Keep the point of focus still while everything else grows around it.
        matrix = np.float32([[close, 0, x * (1 - close)], [0, close, y * (1 - close)]])
        picture = cv2.warpAffine(shot.live, matrix, (width, height), flags=cv2.INTER_LINEAR)

        film = cv2.LUT(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), self._curve)
        film = cv2.multiply(film, self._vignette, scale=1 / 255)
        down, right = self._rng.integers(0, 64, 2)
        film = cv2.add(film, self._grain[down : down + height, right : right + width], dtype=cv2.CV_8U)
        picture = cv2.addWeighted(cv2.cvtColor(film, cv2.COLOR_GRAY2BGR), strength, picture, 1 - strength, 0)

        bar = round(BAR * height * strength)
        picture[:bar] = picture[height - bar :] = 0
        shown = min(_ease((age - CAPTION_FROM) / CAPTION_FADE), strength)
        if shown > 0:
            rows, columns = self._caption.shape[:2]
            top, left = round(height * (1 - BAR) - rows * 1.25), (width - columns) // 2
            area = picture[top : top + rows, left : left + columns]
            caption = cv2.convertScaleAbs(self._caption, alpha=shown)
            area[:] = over(caption[:, :, :3], caption[:, :, 3], area)
        return picture

    def _prepare(self, height: int, width: int) -> None:
        self._size = (height, width)
        level = np.linspace(0, 1, 256)
        contrast = level + 0.16 * np.sin(2 * np.pi * (level - 0.5))  # deeper shadows, brighter lights
        self._curve = np.clip(contrast * 255, 0, 255).astype(np.uint8)
        y, x = np.mgrid[0:height, 0:width].astype(np.float32)
        away = np.hypot((x / width - 0.5) / 0.5, (y / height - 0.45) / 0.55)
        self._vignette = (255 * np.clip(1.08 - 0.5 * away**2.2, 0.15, 1)).astype(np.uint8)
        grain = self._rng.normal(0, GRAIN, ((height + 64) // 2 + 1, (width + 64) // 2 + 1)).astype(np.float32)
        grain = cv2.resize(grain, (width + 64, height + 64), interpolation=cv2.INTER_LINEAR)
        self._grain = grain.astype(np.int16)
        self._caption = _write(CAPTION, width, round(height * 0.105))


def _face(mask: np.ndarray) -> tuple[float, float]:
    """Roughly where the face is: near the top of the person, or the middle if nobody is found."""
    height, width = mask.shape
    rows = np.flatnonzero((mask > 0.5).sum(axis=1) > 0.03 * width)
    if not len(rows):
        return width / 2, height / 2
    columns = np.flatnonzero((mask > 0.5).any(axis=0))
    return float(columns.mean()), min(rows[0] + 0.2 * height, 0.6 * height)


def _ease(progress: float) -> float:
    progress = min(max(progress, 0.0), 1.0)
    return progress * progress * (3 - 2 * progress)


def _write(text: str, widest: int, size: int) -> np.ndarray:
    """White letters with a soft shadow, as a premultiplied BGRA picture."""
    font = next(filter(None, (AppKit.NSFont.fontWithName_size_(name, size) for name in FONTS)), None)
    style = {
        AppKit.NSFontAttributeName: font or AppKit.NSFont.boldSystemFontOfSize_(size),
        AppKit.NSForegroundColorAttributeName: AppKit.NSColor.whiteColor(),
        AppKit.NSKernAttributeName: size * 0.12,
    }
    words = AppKit.NSAttributedString.alloc().initWithString_attributes_(text, style)
    room = size // 3
    width, height = round(words.size().width) + 2 * room, round(words.size().height) + 2 * room
    bitmap = AppKit.NSBitmapImageRep.alloc()
    bitmap = bitmap.initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(  # noqa: E501
        None, width, height, 8, 4, True, False, AppKit.NSDeviceRGBColorSpace, width * 4, 32
    )
    AppKit.NSGraphicsContext.saveGraphicsState()
    AppKit.NSGraphicsContext.setCurrentContext_(
        AppKit.NSGraphicsContext.graphicsContextWithBitmapImageRep_(bitmap)
    )
    words.drawAtPoint_((room, room))
    AppKit.NSGraphicsContext.restoreGraphicsState()
    letters = np.frombuffer(bitmap.bitmapData(), np.uint8, count=width * height * 4)[3::4]
    letters = letters.reshape(height, width).copy()
    shadow = cv2.convertScaleAbs(cv2.GaussianBlur(letters, (0, 0), size / 14), alpha=0.9)
    alpha = cv2.max(letters, shadow)
    picture = cv2.merge([letters, letters, letters, alpha])
    if width > 0.94 * widest:
        scale = 0.94 * widest / width
        picture = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return picture
