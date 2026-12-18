"""Substitution jutsu: the smoke clears on a wooden log, which drops and stays until you return."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from jutsu_cam.effects.base import Transition
from jutsu_cam.effects.smoke import LAYER_SCALE, SWAP_AT, SmokePoof
from jutsu_cam.effects.sprites import draw_sprite

LOG_IMAGE = Path(__file__).parents[1] / "assets" / "log.png"
DROPS_AT = 1.02  # it hangs in the air until the smoke is thin enough to see it fall
GRAVITY = 3.4  # frame heights per second squared
HANGING_ANGLE, RESTING_ANGLE = 14.0, -7.0  # degrees, counterclockwise


@dataclass(frozen=True)
class Log:
    sprite: np.ndarray  # already at its final size
    x: float
    hangs_at: float  # height of its center before and after the fall
    rests_at: float
    fall_time: float

    def pose(self, age: float) -> tuple[float, float, float]:
        """Center x, center y and angle."""
        falling = age - DROPS_AT
        if falling <= 0.0:
            return self.x, self.hangs_at, HANGING_ANGLE
        if falling < self.fall_time:
            done = (falling / self.fall_time) ** 2
            angle = HANGING_ANGLE + (RESTING_ANGLE - HANGING_ANGLE) * 0.6 * done
            return self.x, self.hangs_at + (self.rests_at - self.hangs_at) * done, angle
        # A thud, one small hop, and a short rock from side to side.
        since = falling - self.fall_time
        hop = abs(np.sin(since * 13.0)) * np.exp(-since * 7.5) * 0.09 * self.sprite.shape[0]
        rock = (HANGING_ANGLE - RESTING_ANGLE) * 0.4 * np.cos(since * 13.0) * np.exp(-since * 6.0)
        return self.x, self.rests_at - hop, RESTING_ANGLE + rock

    def draw(self, picture: np.ndarray, age: float) -> None:
        x, y, angle = self.pose(age)
        turn = np.radians(angle)
        height, width = self.sprite.shape[:2]
        across = (abs(np.cos(turn)) * width + abs(np.sin(turn)) * height) / 2
        down = (abs(np.sin(turn)) * width + abs(np.cos(turn)) * height) / 2
        draw_sprite(picture, self.sprite, (x, y), (across, down), angle)


class Substitution(SmokePoof):
    name = "log"
    gesture = "v_sign"
    duration = 2.4  # leaves time for the log to land and stop rocking

    def __init__(self, seed: int | None = None):
        super().__init__(seed)
        self._image = _load_premultiplied(LOG_IMAGE)
        self._log: Log | None = None

    def prepare(self, transition: Transition) -> None:
        if transition.appearing:
            # The returning smoke has to swallow the log as well as cover you.
            self._puffs = self.spawn(np.maximum(transition.mask, self._log_mask(transition.mask.shape)))
            return
        self._log = self._place(transition.mask)
        self._puffs = self.spawn(transition.mask) + self._dust(self._log, transition.mask.shape)

    def draw_behind_smoke(self, picture: np.ndarray, transition: Transition, age: float) -> None:
        if not transition.appearing and age >= SWAP_AT:
            self._log.draw(picture, age)

    def leave_behind(self, room: np.ndarray) -> np.ndarray:
        picture = room.copy()
        self._log.draw(picture, self.duration)
        return picture

    def _place(self, mask: np.ndarray) -> Log:
        """Put the log where your body is, sized to match, and find where it will land."""
        height, width = mask.shape
        body = mask > 0.5
        if body.mean() < 0.002:  # nobody found: use the middle of the frame, like the smoke does
            middle, top, tall = width / 2, height * 0.2, height * 0.8
        else:
            rows = np.flatnonzero(body.any(axis=1))
            top, tall = float(rows[0]), float(rows[-1] - rows[0])
            middle = float(np.median(np.nonzero(body)[1]))  # the median ignores a raised arm
        log_height = float(np.clip(tall * 0.68, height * 0.25, height * 0.66))
        scale = log_height / self._image.shape[0]
        sprite = cv2.resize(self._image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        hangs_at = min(top + tall * 0.42, height - log_height * 0.55)
        rests_at = height - log_height * 0.42  # its foot is just out of view, as if on the floor
        margin = sprite.shape[1] * 0.6
        return Log(
            sprite=sprite,
            x=float(np.clip(middle, margin, width - margin)),
            hangs_at=hangs_at,
            rests_at=rests_at,
            fall_time=float(np.sqrt(2 * max(rests_at - hangs_at, 1.0) / (GRAVITY * height))),
        )

    def _log_mask(self, shape: tuple[int, ...]) -> np.ndarray:
        blank = np.zeros((*shape[:2], 4), np.uint8)
        self._log.draw(blank, self.duration)
        return blank[:, :, 3].astype(np.float32) / 255.0

    def _dust(self, log: Log, shape: tuple[int, ...]) -> list:
        """Small puffs kicked up to both sides when the log hits the ground."""
        rng = self._rng
        lands = DROPS_AT + log.fall_time
        ground = np.array([log.x, shape[0] * 0.985]) * LAYER_SCALE
        reach = log.sprite.shape[1] * LAYER_SCALE
        puffs = []
        for side in (-1, 1):
            for _ in range(6):
                start = ground + (side * reach * 0.35, 0)
                rest = ground + (side * reach * rng.uniform(0.5, 1.15), -reach * rng.uniform(0.0, 0.22))
                born = lands + rng.uniform(0.0, 0.05)
                clears = born + rng.uniform(0.12, 0.25)
                size = reach * rng.uniform(0.12, 0.22)
                puffs.append(self.puff(start, rest, size, born, clears, rng.uniform(0.3, 0.5)))
        return puffs


def _load_premultiplied(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        raise RuntimeError(f"{path} must be a PNG with transparency")
    image[:, :, :3] = cv2.multiply(image[:, :, :3], cv2.merge([image[:, :, 3]] * 3), scale=1 / 255)
    return image
