"""Smoke poof: a burst of cel-shaded smoke covers you, and you are gone when it clears."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from jutsu_cam.effects.base import Shot, Transition, VanishEffect
from jutsu_cam.effects.sprites import draw_sprite, over

SWAP_AT = 0.24  # smoke is at its thickest here, so this is when you are replaced
SWAP_BLEND = 0.05  # half-width of the blend around the swap
CLEARS_FROM, CLEARS_BY = 0.36, 1.45

SPRITE_SIZE = 192
SPRITE_SHAPES = 6
EROSION_STEPS = 10
BILLOWS, RIM = 16, 24
LAYER_SCALE = 0.5  # smoke is soft, so drawing it at half size is invisible and four times cheaper

# BGR, from shadow to highlight.
SHADOW = np.array((203, 188, 179), np.float32)
BODY = np.array((232, 224, 218), np.float32)
LIGHT = np.array((255, 253, 251), np.float32)


@dataclass(frozen=True)
class Puff:
    start: np.ndarray  # position at birth
    rest: np.ndarray  # position once the burst has spread
    radius: float
    born: float
    clears: float  # when it starts to break up
    lifetime: float  # how long breaking up takes
    angle: float
    spin: float
    rise: float
    shape: int


class SmokePoof(VanishEffect):
    name = "smoke"
    gesture = "v_sign"
    duration = CLEARS_BY + 0.1

    def __init__(self, seed: int | None = None):
        super().__init__()
        self._rng = np.random.default_rng(seed)
        self._sprites = [_puff_sprites(np.random.default_rng(100 + i)) for i in range(SPRITE_SHAPES)]
        self._puffs: list[Puff] = []

    def prepare(self, transition: Transition) -> None:
        self._puffs = self.spawn(transition.mask)

    def draw(self, shot: Shot, transition: Transition, room: np.ndarray, age: float) -> np.ndarray:
        after = shot.live if transition.appearing else room
        progress = _ramp(age, SWAP_AT - SWAP_BLEND, SWAP_AT + SWAP_BLEND)
        if progress <= 0.0:
            picture = transition.before.copy()
        elif progress >= 1.0:
            picture = after.copy()
        else:
            picture = cv2.addWeighted(transition.before, 1.0 - progress, after, progress, 0.0)
        self.draw_behind_smoke(picture, transition, age)
        self._composite(picture, age)
        return picture

    def draw_behind_smoke(self, picture: np.ndarray, transition: Transition, age: float) -> None:
        """Hook for variants that reveal something as the smoke clears."""

    def smoke_layer(self, frame_shape: tuple[int, ...], age: float) -> np.ndarray:
        """Premultiplied BGRA smoke at LAYER_SCALE."""
        height, width = round(frame_shape[0] * LAYER_SCALE), round(frame_shape[1] * LAYER_SCALE)
        layer = np.zeros((height, width, 4), np.uint8)
        for puff in self._puffs:
            self._draw_puff(layer, puff, age)
        return layer

    def _composite(self, picture: np.ndarray, age: float) -> None:
        layer = self.smoke_layer(picture.shape, age)
        left, top, width, height = cv2.boundingRect(layer[:, :, 3])
        if width == 0:
            return
        x1, y1 = round(left / LAYER_SCALE), round(top / LAYER_SCALE)
        x2 = min(picture.shape[1], round((left + width) / LAYER_SCALE))
        y2 = min(picture.shape[0], round((top + height) / LAYER_SCALE))
        smoke = layer[top : top + height, left : left + width]
        smoke = cv2.resize(smoke, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
        area = picture[y1:y2, x1:x2]
        area[:] = over(cv2.cvtColor(smoke, cv2.COLOR_BGRA2BGR), smoke[:, :, 3], area)

    def _draw_puff(self, layer: np.ndarray, puff: Puff, age: float) -> None:
        since = age - puff.born
        erosion = (age - puff.clears) / puff.lifetime
        if since <= 0.0 or erosion >= 1.0:
            return
        spread = 1.0 - (1.0 - min(1.0, since / 0.2)) ** 3
        radius = puff.radius * (0.25 + 0.75 * spread) * (1.0 + 0.22 * max(0.0, since - 0.2))
        center = puff.start + (puff.rest - puff.start) * spread
        x, y = center[0], center[1] - puff.rise * since * since
        sprite = self._sprites[puff.shape][int(np.clip(erosion, 0.0, 0.999) * EROSION_STEPS)]

        angle = puff.angle + puff.spin * since
        draw_sprite(layer, sprite, (x, y), (radius, radius), angle, radius / (SPRITE_SIZE / 2))

    def spawn(self, mask: np.ndarray) -> list[Puff]:
        rng = self._rng
        height, width = round(mask.shape[0] * LAYER_SCALE), round(mask.shape[1] * LAYER_SCALE)
        small = (cv2.resize(mask, (width, height), interpolation=cv2.INTER_AREA) > 0.3).astype(np.uint8)
        if small.mean() < 0.002:  # nobody found: poof in the middle of the frame anyway
            cv2.ellipse(small, (width // 2, height // 2), (height // 5, height // 3), 0, 0, 360, 1, -1)
        # Fill in the gaps between head, shoulders and raised hand, so it reads as one cloud.
        points = cv2.findNonZero(small)
        cloud = cv2.fillConvexPoly(np.zeros_like(small), cv2.convexHull(points), 1)
        size = float(np.sqrt(cloud.sum()))
        middle = points.reshape(-1, 2).mean(axis=0)

        # A packed layer hides every part of the silhouette at the swap.
        radius = size * 0.2
        packed = []
        for spot in _cover(cloud, spacing=radius * 0.85):
            spot = spot + rng.uniform(-0.1, 0.1, 2) * radius
            start = middle + (spot - middle) * 0.7
            packed.append(self.puff(start, spot, radius * rng.uniform(1.05, 1.25), rng.uniform(0.0, 0.05)))
        # Big puffs give it volume, and a rim flying outward gives it the burst shape.
        billows = []
        for angle in np.arange(BILLOWS) * 2.4:  # golden angle: evenly scattered, no visible pattern
            direction = np.array([np.cos(angle), np.sin(angle)])
            rest = middle + direction * size * 0.6 * np.sqrt(angle / (2.4 * BILLOWS))
            billows.append(self.puff(middle, rest, size * rng.uniform(0.2, 0.3), rng.uniform(0.0, 0.06)))
        for angle in np.linspace(0.0, 2 * np.pi, RIM, endpoint=False) + rng.uniform(0, 0.3, RIM):
            direction = np.array([np.cos(angle), np.sin(angle) * 0.9])
            rest = middle + direction * size * rng.uniform(0.66, 0.95)
            start = middle + direction * size * 0.3
            billows.append(self.puff(start, rest, size * rng.uniform(0.1, 0.22), rng.uniform(0.0, 0.08)))
        # Lowest first, so each puff's shaded underside falls on the lit top of the one below.
        billows.sort(key=lambda puff: -puff.rest[1])
        return packed + billows

    def puff(
        self,
        start: np.ndarray,
        rest: np.ndarray,
        radius: float,
        born: float,
        clears: float | None = None,
        lifetime: float | None = None,
    ) -> Puff:
        rng = self._rng
        if clears is None:
            clears = rng.uniform(CLEARS_FROM, CLEARS_FROM + 0.4)
        return Puff(
            start=start,
            rest=rest,
            radius=radius,
            born=born,
            clears=clears,
            lifetime=rng.uniform(0.4, CLEARS_BY - clears) if lifetime is None else lifetime,
            angle=rng.uniform(-35, 35),  # small, so the light always comes from above
            spin=rng.uniform(-30, 30),
            rise=radius * rng.uniform(0.15, 0.5),
            shape=int(rng.integers(SPRITE_SHAPES)),
        )


def _cover(small: np.ndarray, spacing: float) -> np.ndarray:
    """Hexagonal grid of (x, y) points over every set pixel, including its edges."""
    reach = max(1, round(spacing * 0.5))
    grown = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2))
    height, width = small.shape
    spots = []
    for row, y in enumerate(np.arange(0.0, height + spacing, spacing * 0.866)):
        for x in np.arange(spacing / 2 * (row % 2), width + spacing, spacing):
            if grown[min(int(y), height - 1), min(int(x), width - 1)]:
                spots.append((x, y))
    return np.array(spots, np.float64).reshape(-1, 2)


def _puff_sprites(rng: np.random.Generator) -> list[np.ndarray]:
    """One cloud puff as premultiplied BGRA, at each step of breaking up."""
    axis = (np.arange(SPRITE_SIZE, dtype=np.float32) + 0.5) / SPRITE_SIZE * 2 - 1
    x, y = np.meshgrid(axis, axis)
    # Overlapping spheres make the bumpy outline and give the light something to fall on.
    bumps = [(0.0, 0.0, 0.68)]
    for angle in np.linspace(0, 2 * np.pi, 9, endpoint=False) + rng.uniform(0, 0.5, 9):
        distance = rng.uniform(0.46, 0.58)
        bumps.append((np.cos(angle) * distance, np.sin(angle) * distance, rng.uniform(0.28, 0.4)))
    surface = np.zeros_like(x)
    for bx, by, radius in bumps:
        surface = np.maximum(surface, np.sqrt(np.maximum(radius**2 - (x - bx) ** 2 - (y - by) ** 2, 0.0)))
    surface = surface.astype(np.float32)
    outline = _smoothstep(surface, 0.02, 0.2)

    smooth = cv2.GaussianBlur(surface, (0, 0), SPRITE_SIZE * 0.018)
    slope_x, slope_y = cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    flat = np.full_like(smooth, 8.0 / SPRITE_SIZE)
    light = (0.35 * slope_x + 0.75 * slope_y + 0.6 * flat) / np.sqrt(slope_x**2 + slope_y**2 + flat**2)
    shade = _smoothstep(light, -0.25, 0.05)[:, :, None]
    glow = _smoothstep(light, 0.5, 0.75)[:, :, None]
    color = SHADOW + (BODY - SHADOW) * shade
    color = color + (LIGHT - color) * glow

    noise = np.zeros_like(x)
    for cells, weight in ((4, 0.55), (9, 0.3), (20, 0.15)):
        grid = rng.random((cells, cells), dtype=np.float32)
        noise += weight * cv2.resize(grid, (SPRITE_SIZE, SPRITE_SIZE), interpolation=cv2.INTER_CUBIC)
    noise = (noise - noise.min()) / (noise.max() - noise.min())
    # Breaking up eats inward from the rim and through the noise, rather than fading evenly.
    strength = 0.55 * noise + 0.45 * surface / surface.max()

    sprites = []
    for step in range(EROSION_STEPS):
        gone = step / EROSION_STEPS
        alpha = outline * _smoothstep(strength, gone * 1.15 - 0.2, gone * 1.15 + 0.02) if step else outline
        alpha = alpha * (1.0 - 0.45 * gone)
        premultiplied = np.dstack((color * alpha[:, :, None], alpha * 255.0))
        sprites.append(np.clip(premultiplied + 0.5, 0, 255).astype(np.uint8))
    return sprites


def _smoothstep(values: np.ndarray, low: float, high: float) -> np.ndarray:
    t = np.clip((values - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _ramp(value: float, low: float, high: float) -> float:
    return min(1.0, max(0.0, (value - low) / (high - low)))
