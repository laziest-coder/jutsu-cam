"""Thanos snap: you crumble to dust that blows away on the wind. Snap again to reassemble.

The picture is cut into small cells. Each one has a moment at which it lets go, set by a ragged
front that sweeps across you. Until then it shows the live camera, so you can watch your own hands
fall apart. Coming back is the same thing played backward.
"""

from __future__ import annotations

import cv2
import numpy as np

from jutsu_cam.effects.base import Shot, Transition, VanishEffect
from jutsu_cam.effects.sprites import blend

CELLS_DOWN = 360  # rows of cells; at 1080p each cell is 3 x 3 pixels
FADE = 0.3  # the rest of the picture changes over this long, under the flash
CRUMBLE_FROM, CRUMBLE_BY = 0.25, 2.2
LIFE = (0.7, 1.4)  # seconds a piece of dust lasts
CHAR = 0.16  # seconds before letting go at which a cell starts turning to ash
FLASH_PEAK, FLASH_SECONDS = 0.75, 0.4

HAZE_SCALE = 8  # the soft cloud between the grains is drawn this much smaller
HAZE = 0.5  # its greatest opacity

ASH = np.array((58, 66, 78), np.float32)  # BGR
WIND = np.array((1.0, -0.42), np.float32)


class ThanosSnap(VanishEffect):
    name = "snap"
    gesture = "snap"
    duration = CRUMBLE_BY + LIFE[1]

    def __init__(self, seed: int | None = None):
        super().__init__()
        self._rng = np.random.default_rng(seed)

    def prepare(self, transition: Transition) -> None:
        rng = self._rng
        height, width = transition.mask.shape
        self._cell = max(1, round(height / CELLS_DOWN))
        rows, columns = height // self._cell, width // self._cell
        small = cv2.resize(transition.mask, (columns, rows), interpolation=cv2.INTER_AREA)
        left, top, wide, tall = cv2.boundingRect((small > 0.5).astype(np.uint8))
        if wide == 0:
            left, top, wide, tall = 0, 0, columns, rows
        # Blow toward the side with more room, so the dust stays in view.
        self._wind = WIND * ((1 if left + wide / 2 <= columns / 2 else -1), 1)

        y, x = np.mgrid[0:rows, 0:columns].astype(np.float32)
        downwind = (x - left) / wide if self._wind[0] > 0 else 1 - (x - left) / wide
        order = 0.62 * (1 - downwind) + 0.38 * (y - top) / tall  # far side and head first
        clumps = _noise(rng, (rows, columns), 14) * 0.65 + _noise(rng, (rows, columns), 45) * 0.35
        grain = rng.random((rows, columns), dtype=np.float32)
        order = 0.52 * np.clip(order, 0, 1) + 0.38 * clumps + 0.10 * grain
        low, high = np.percentile(order[small > 0.5], (0.5, 99.5)) if (small > 0.5).any() else (0, 1)
        progress = np.clip((order - low) / max(high - low, 1e-3), 0, 1)
        self._leaves_at = (CRUMBLE_FROM + (CRUMBLE_BY - CRUMBLE_FROM) * progress).astype(np.float32)

        count = rows * columns
        self._life = rng.uniform(*LIFE, count).astype(np.float32)
        self._speed = rng.uniform(0.55, 1.45, count).astype(np.float32)
        self._scatter = (rng.normal(0, 1, (count, 2)) * height).astype(np.float32)
        self._size = rng.choice((0.8, 1.1, 1.5, 2.6), count, p=(0.28, 0.42, 0.23, 0.07)).astype(np.float32)
        self._twinkle = rng.uniform(0, 2 * np.pi, count).astype(np.float32)
        self._shade = rng.uniform(0.55, 1.5, count).astype(np.float32)
        # Slow swirls in the air: neighbors are pushed the same way, which makes wisps, not static.
        swirl = [_noise(rng, (rows, columns), cells) - 0.5 for cells in (7, 7, 22, 22)]
        self._swirl = np.dstack((swirl[0] + 0.5 * swirl[2], swirl[1] + 0.5 * swirl[3])) * height
        self._ash = np.full((height, width, 3), ASH, np.uint8)
        self._haze = np.full((height, width, 3), ASH * 1.35, np.uint8)
        self._colors = np.zeros((count, 3), np.uint8)
        self._flying = np.zeros(count, bool)
        self._gone = np.zeros(count, bool)

    def draw(self, shot: Shot, transition: Transition, room: np.ndarray, age: float) -> np.ndarray:
        time = self.duration - age if transition.appearing else age
        height, width = room.shape[:2]
        rows, columns = self._leaves_at.shape
        centers = np.s_[self._cell // 2 :: self._cell, self._cell // 2 :: self._cell]

        left = self._leaves_at - time  # seconds until each cell lets go
        present = np.clip(left / 0.03 + 0.5, 0, 1)
        if present.max() > 0:
            everything = float(np.clip(1 - time / FADE, 0, 1))
            weight = np.maximum(shot.mask, everything) * _enlarge(present, width, height)
            picture = blend(shot.live, room, weight)
            self._char(picture, shot.mask, left)
        else:
            picture = room.copy()

        if transition.appearing:
            # These cells are on their way to where you are right now.
            flying = (left.ravel() <= 0) & (shot.mask[centers][:rows, :columns].ravel() > 0.5)
            colors = shot.live[centers][:rows, :columns].reshape(-1, 3)
        else:
            leaving = (left.ravel() <= 0) & ~self._gone
            if leaving.any():
                self._gone |= leaving
                leaving &= shot.mask[centers][:rows, :columns].ravel() > 0.5
                self._flying |= leaving
                self._colors[leaving] = shot.live[centers][:rows, :columns].reshape(-1, 3)[leaving]
            flying, colors = self._flying, self._colors
        self._draw_dust(picture, np.flatnonzero(flying & (-left.ravel() < self._life)), -left.ravel(), colors)
        return _flash(picture, age)

    def _char(self, picture: np.ndarray, mask: np.ndarray, left: np.ndarray) -> None:
        """Darken cells that are about to let go."""
        height, width = mask.shape
        ash = np.where(left > 0, np.clip(1 - left / CHAR, 0, 1), 0).astype(np.float32) * 0.75
        if ash.max() <= 0:
            return
        ash = _enlarge(ash, width, height) * (mask > 0.5)
        left_edge, top, wide, tall = cv2.boundingRect((ash > 0.02).astype(np.uint8))
        if wide == 0:
            return
        area = np.s_[top : top + tall, left_edge : left_edge + wide]
        picture[area] = blend(self._ash[area], picture[area], ash[area])

    def _draw_dust(
        self, picture: np.ndarray, which: np.ndarray, ages: np.ndarray, colors: np.ndarray
    ) -> None:
        if not len(which):
            return
        height, width = picture.shape[:2]
        columns = self._leaves_at.shape[1]
        age, life = ages[which], self._life[which]
        home = np.stack((which % columns, which // columns), axis=1).astype(np.float32) * self._cell

        # Starts gently, then the wind takes it.
        drift = (0.05 * age + 0.30 * age**2) * self._speed[which] * height
        position = home + self._wind * drift[:, None]
        spot = (position / self._cell).astype(np.int32)
        rows_at = np.clip(spot[:, 1], 0, self._leaves_at.shape[0] - 1)
        columns_at = np.clip(spot[:, 0], 0, columns - 1)
        position += self._swirl[rows_at, columns_at] * (0.42 * np.minimum(age, 1.2) ** 1.4)[:, None]
        position += self._scatter[which] * (0.018 * age**1.2)[:, None]

        remaining = np.clip(1 - age / life, 0, 1)
        flutter = 0.8 + 0.35 * np.sin(self._twinkle[which] + age * 11)
        size = self._size[which] * self._cell * (0.45 + 0.55 * remaining) * flutter
        side = np.clip(np.rint(size), 1, 8).astype(np.int32)

        x, y = np.rint(position[:, 0]).astype(np.int32), np.rint(position[:, 1]).astype(np.int32)
        inside = (x >= 0) & (y >= 0) & (x < width - 8) & (y < height - 8)
        which, x, y, age = which[inside], x[inside], y[inside], age[inside]
        side, remaining = side[inside], remaining[inside]

        weight = _haze_weight(picture.shape, x, y, remaining * side**2)
        picture[:] = blend(self._haze, picture, weight)

        burnt = np.clip(0.35 + age / 0.45, 0, 1)[:, None] * 0.85
        color = colors[which] * (1 - burnt) + ASH * self._shade[which][:, None] * burnt
        opacity = np.clip(remaining / 0.45, 0, 1)[:, None]
        color = np.clip(color * opacity + picture[y, x] * (1 - opacity), 0, 255).astype(np.uint8)

        flat = picture.reshape(-1, 3)
        start = y * width + x
        for length in range(1, side.max() + 1):
            chosen = side == length
            if not chosen.any():
                continue
            at, paint = start[chosen], color[chosen]
            for row in range(length):
                for column in range(length):
                    corner = row in (0, length - 1) and column in (0, length - 1)
                    if length < 4 or not corner:  # larger flakes get rounded off
                        flat[at + row * width + column] = paint


def _haze_weight(shape: tuple[int, ...], x: np.ndarray, y: np.ndarray, amount: np.ndarray) -> np.ndarray:
    """Fine dust too small to see as grains: a soft cloud wherever the grains are dense."""
    height, width = shape[:2]
    rows, columns = height // HAZE_SCALE + 1, width // HAZE_SCALE + 1
    where = (y // HAZE_SCALE) * columns + x // HAZE_SCALE
    density = np.bincount(where, amount, rows * columns).reshape(rows, columns).astype(np.float32)
    density = cv2.GaussianBlur(density / HAZE_SCALE**2, (0, 0), rows / 45)
    return cv2.resize(HAZE * (1 - np.exp(-1.6 * density)), (width, height), interpolation=cv2.INTER_LINEAR)


def _noise(rng: np.random.Generator, shape: tuple[int, int], cells: int) -> np.ndarray:
    """Smooth noise from 0 to 1, with about `cells` bumps across."""
    grid = rng.random((max(2, cells * shape[0] // shape[1]), cells), dtype=np.float32)
    return np.clip(cv2.resize(grid, shape[::-1], interpolation=cv2.INTER_CUBIC), 0, 1)


def _enlarge(cells: np.ndarray, width: int, height: int) -> np.ndarray:
    return cv2.resize(cells.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST)


def _flash(picture: np.ndarray, age: float) -> np.ndarray:
    strength = FLASH_PEAK * max(0.0, 1 - age / FLASH_SECONDS) ** 2
    if strength < 0.01:
        return picture
    return cv2.convertScaleAbs(picture, alpha=1 - strength, beta=255 * strength)
