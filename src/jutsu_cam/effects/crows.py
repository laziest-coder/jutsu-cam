"""Crows: you turn black, break apart into a flock and fly off. The same sign calls them back.

You are divided into ragged pieces, one per crow. A piece darkens, then takes off as its crow, and
the room shows where it was. Your face goes last. Coming back is the same thing played backward.
"""

from __future__ import annotations

from functools import cache

import cv2
import numpy as np

from jutsu_cam.effects.base import Shot, Transition, VanishEffect
from jutsu_cam.effects.sprites import blend, draw_sprite

FLOCK = 120  # crows made out of you
STRAYS = 45  # smaller ones that burst out between them
FEATHERS = 34
FADE = 0.35  # the rest of the picture changes over this long
LEAVE_FROM, LEAVE_BY = 0.3, 1.55
DARKEN = 0.3  # seconds before taking off at which a piece starts turning black
FLIGHT = 1.35
CELL = 4  # pieces are cut out of squares of this many pixels, at 1080p

BLACK = np.array((20, 14, 14), np.uint8)  # BGR
SHEEN = np.array((62, 46, 40), np.float32)
SPRITE = 200
FLAPS = 10


class Crows(VanishEffect):
    name = "crows"
    gesture = "seal"
    duration = LEAVE_BY + FLIGHT

    def __init__(self, seed: int | None = None):
        super().__init__()
        self._rng = np.random.default_rng(seed)
        _crow_sprites()  # drawing them takes a moment, so not during a call

    def prepare(self, transition: Transition) -> None:
        rng = self._rng
        height, width = transition.mask.shape
        self._black = np.full((height, width, 3), BLACK)
        self._cell = max(1, round(CELL * height / 1080))
        rows, columns = height // self._cell, width // self._cell
        small = cv2.resize(transition.mask, (columns, rows), interpolation=cv2.INTER_AREA) > 0.5
        if small.sum() < FLOCK:
            small[rows // 4 :, columns // 3 : 2 * columns // 3] = True
        body = np.stack(np.nonzero(small)[::-1], axis=1).astype(np.float32)
        homes = _spread_out(rng, body, FLOCK)
        self._piece = _divide(rng, homes, rows, columns)

        # The face is near the top of the body, above its middle.
        face = np.array((np.median(body[:, 0]), np.percentile(body[:, 1], 12)), np.float32)
        away = np.linalg.norm(homes - face, axis=1)
        order = 1 - away / max(away.max(), 1.0) + rng.normal(0, 0.14, FLOCK)
        order = (order - order.min()) / max(np.ptp(order), 1e-6)
        leaves = LEAVE_FROM + (LEAVE_BY - LEAVE_FROM) * order**0.8
        self._leaves_at = leaves.astype(np.float32)

        strays = rng.integers(0, FLOCK, STRAYS)
        self._homes = np.vstack((homes, homes[strays] + rng.normal(0, 4, (STRAYS, 2)))) * self._cell
        self._takes_off = np.concatenate((leaves, leaves[strays] + rng.uniform(0, 0.15, STRAYS)))
        count = FLOCK + STRAYS
        middle = body.mean(axis=0) * self._cell
        outward = (self._homes - middle) / height + rng.normal(0, 0.16, (count, 2))
        outward[:, 0] += np.sign(outward[:, 0]) * 0.22
        outward[:, 1] = outward[:, 1] * 0.55 - rng.uniform(0.05, 0.5, count)  # mostly upward
        self._heading = outward / np.maximum(np.linalg.norm(outward, axis=1), 1e-3)[:, None]
        self._pace = rng.uniform(0.75, 1.35, count) * height
        self._sway = rng.uniform(0, 2 * np.pi, count)
        self._flap = rng.uniform(0, FLAPS, count)
        self._flap_rate = rng.uniform(4.2, 6.5, count) * FLAPS
        piece_size = np.sqrt(len(body) / FLOCK) * self._cell
        size = np.concatenate((rng.uniform(1.9, 2.7, FLOCK), rng.uniform(0.8, 1.4, STRAYS)))
        self._size = size * piece_size / SPRITE
        # Some come toward the camera, most shrink into the distance.
        self._closer = np.where(rng.random(count) < 0.18, rng.uniform(1.2, 2.6, count), -1.0)
        self._view = rng.integers(0, 2, count)

        picked = rng.integers(0, FLOCK, FEATHERS)
        self._feather_from = homes[picked] * self._cell
        self._feather_at = leaves[picked] + rng.uniform(0, 0.2, FEATHERS)
        self._feather_spin = rng.uniform(-140, 140, FEATHERS)
        self._feather_turn = rng.uniform(0, 360, FEATHERS)
        self._feather_size = rng.uniform(0.25, 0.6, FEATHERS) * height / 1080

    def draw(self, shot: Shot, transition: Transition, room: np.ndarray, age: float) -> np.ndarray:
        time = self.duration - age if transition.appearing else age
        height, width = room.shape[:2]
        left = self._leaves_at - time  # seconds until each piece takes off
        if left.max() > 0:
            present = (left > 0).astype(np.float32)[self._piece]
            present = cv2.resize(present, (width, height), interpolation=cv2.INTER_LINEAR)
            present = np.clip(3 * present - 1, 0, 1)  # crisp but not blocky
            rest = float(np.clip(1 - time / FADE, 0, 1))
            picture = blend(shot.live, room, np.maximum(shot.mask * present, rest))
            dark = np.clip(1 - left / DARKEN, 0, 1) * (left > 0)
            if dark.max() > 0:
                dark = cv2.resize(dark.astype(np.float32)[self._piece], (width, height))
                picture = blend(self._black, picture, dark * present * shot.mask)
        else:
            picture = room.copy()
        self._draw_feathers(picture, time)
        self._draw_flock(picture, time, homing=transition.appearing)
        return picture

    def _draw_flock(self, picture: np.ndarray, time: float, homing: bool) -> None:
        sprites = _crow_sprites()
        ages = time - self._takes_off
        for crow in np.argsort(self._closer):  # the ones coming closer are drawn last, on top
            age = ages[crow]
            if not 0 <= age < FLIGHT:
                continue
            along = age / FLIGHT
            distance = self._pace[crow] * (0.16 * age + 0.75 * age**2)
            heading = self._heading[crow]
            sway = np.sin(self._sway[crow] + age * 7) * 0.02 * picture.shape[0] * min(age * 3, 1)
            x, y = self._homes[crow] + heading * distance + np.array((-heading[1], heading[0])) * sway
            if self._closer[crow] > 0:
                growth = 1 + self._closer[crow] * along**1.5
            else:
                growth = (1 - 0.45 * along) * np.clip((1 - along) / 0.3, 0, 1)
            scale = self._size[crow] * growth * (0.75 + 0.25 * min(age / 0.12, 1))
            if scale < 0.02:
                continue
            heading = -heading if homing else heading  # always beak first
            facing_left = int(heading[0] < 0)
            climb = np.degrees(np.arctan2(-heading[1], abs(heading[0])))
            angle = float(np.clip(climb * 0.7, -40, 55)) * (-1 if facing_left else 1)
            frame = int(self._flap[crow] + age * self._flap_rate[crow]) % FLAPS
            reach = SPRITE * 0.62 * scale
            draw_sprite(
                picture, sprites[self._view[crow]][facing_left][frame], (x, y), (reach, reach), angle, scale
            )

    def _draw_feathers(self, picture: np.ndarray, time: float) -> None:
        height = picture.shape[0]
        for feather in range(FEATHERS):
            age = time - self._feather_at[feather]
            life = self.duration - self._feather_at[feather]
            if not 0 <= age < life:
                continue
            x, y = self._feather_from[feather]
            swing = np.sin(self._feather_turn[feather] + age * 4.5)
            x += swing * 0.035 * height * min(age * 2, 1)
            y += (0.05 * age + 0.2 * age**2) * height
            scale = self._feather_size[feather] * float(np.clip((life - age) / 0.35, 0, 1))
            if scale < 0.03:
                continue
            angle = self._feather_turn[feather] + self._feather_spin[feather] * age + swing * 25
            draw_sprite(picture, _feather_sprite(), (x, y), (60 * scale, 60 * scale), angle, scale)


def _spread_out(rng: np.random.Generator, body: np.ndarray, count: int) -> np.ndarray:
    """Pick points all over the body, roughly evenly spaced."""
    points = body[rng.integers(0, len(body), count)]
    sample = body[rng.integers(0, len(body), min(len(body), 4000))]
    for _ in range(6):
        nearest = _distances(sample, points).argmin(axis=1)
        totals = np.bincount(nearest, minlength=count)
        for axis in range(2):
            middle = np.bincount(nearest, sample[:, axis], count) / np.maximum(totals, 1)
            points[:, axis] = np.where(totals > 0, middle, points[:, axis])
    return points.astype(np.float32)


def _divide(rng: np.random.Generator, homes: np.ndarray, rows: int, columns: int) -> np.ndarray:
    """Give every cell of the frame to its nearest crow, with feathery borders."""
    y, x = np.mgrid[0:rows, 0:columns].astype(np.float32)
    ragged = [
        cv2.GaussianBlur(rng.normal(0, 1, (rows, columns)).astype(np.float32), (0, 0), 1.2) for _ in "xy"
    ]
    cells = np.stack((x + ragged[0] * 14, y + ragged[1] * 14), axis=2).reshape(-1, 2)
    piece = np.concatenate([_distances(part, homes).argmin(axis=1) for part in np.array_split(cells, 16)])
    return piece.reshape(rows, columns)


def _distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared distance between every pair, less the part that is the same for a whole row."""
    return (b**2).sum(axis=1) - 2 * (a @ b.T)


@cache
def _crow_sprites() -> list[list[list[np.ndarray]]]:
    """Every picture of a crow: [view][facing left][moment of the wing beat]."""
    views = []
    for view in range(2):
        right = [_draw_crow(view, np.cos(2 * np.pi * frame / FLAPS)) for frame in range(FLAPS)]
        views.append([right, [cv2.flip(sprite, 1) for sprite in right]])
    return views


def _draw_crow(view: int, lift: float) -> np.ndarray:
    """A crow flying right. `lift` is how far up its wings are, from -1 to 1."""
    big = SPRITE * 4
    shape, shade = np.zeros((big, big), np.uint8), np.zeros((big, big), np.uint8)

    def fill(points: np.ndarray, light: int) -> None:
        corners = np.rint((np.asarray(points) * 0.5 + 0.5) * big).astype(np.int32)
        cv2.fillPoly(shape, [corners], 255, cv2.LINE_AA)
        cv2.fillPoly(shade, [corners], light, cv2.LINE_AA)

    # Along the wing, then back from its front edge. The notches are the spread finger feathers.
    wing = np.array(
        [(0, -0.02), (0.22, -0.10), (0.45, -0.12), (0.72, -0.04), (1.0, 0.14), (0.86, 0.12), (0.95, 0.26)]
        + [(0.80, 0.20), (0.87, 0.36), (0.71, 0.27), (0.76, 0.43), (0.60, 0.32), (0.58, 0.45), (0.45, 0.35)]
        + [(0.36, 0.42), (0.25, 0.35), (0.12, 0.38), (0, 0.30)]
    )

    def add_wing(root: tuple[float, float], along: tuple[float, float], light: int) -> None:
        bend = 0.16 * wing[:, 0] * (1 - wing[:, 0]) * 4 * -np.sign(along[1] or 1)
        x = root[0] + wing[:, 0] * along[0] - wing[:, 1] * 0.95
        y = root[1] + wing[:, 0] * along[1] + bend + wing[:, 1] * 0.12
        fill(np.stack((x, y), axis=1), light)

    if view == 0:  # from the side
        add_wing((0.14, -0.04), (0.16, -0.78 * lift - 0.10), 70)
        near = (0.10, 0.0), (-0.20, -0.88 * lift - 0.06), 150
    else:  # from slightly behind, wings to both sides
        spread = 0.45 + 0.3 * (1 - abs(lift))
        add_wing((0.12, -0.05), (spread * 0.75, -0.60 * lift - 0.22), 70)
        near = (0.06, 0.0), (-spread, -0.70 * lift + 0.05), 150
    body = [(0.50, -0.05), (0.40, -0.13), (0.30, -0.15), (0.16, -0.12), (-0.10, -0.10), (-0.36, -0.03)]
    body += [(-0.72, -0.06), (-0.66, 0.01), (-0.75, 0.05), (-0.62, 0.08), (-0.34, 0.09), (-0.05, 0.14)]
    body += [(0.16, 0.12), (0.30, 0.04), (0.40, 0.00)]
    fill(np.array(body), 40)
    fill(np.array([(0.44, -0.10), (0.60, -0.04), (0.42, -0.01)]), 110)  # beak
    add_wing(*near)

    size = (SPRITE, SPRITE)
    alpha = cv2.resize(shape, size, interpolation=cv2.INTER_AREA)
    light = cv2.resize(cv2.GaussianBlur(shade, (0, 0), big / 60), size, interpolation=cv2.INTER_AREA)
    light = (light / 255.0)[..., None].astype(np.float32)
    color = BLACK * (1 - light) + SHEEN * light
    color = (color * (alpha[..., None] / 255.0)).astype(np.uint8)
    eye = (round(SPRITE * 0.695), round(SPRITE * 0.452))
    cv2.circle(color, eye, 2, (40, 30, 215), -1, cv2.LINE_AA)
    return np.dstack((cv2.min(color, cv2.merge([alpha] * 3)), alpha))


@cache
def _feather_sprite() -> np.ndarray:
    big = np.zeros((480, 480), np.uint8)
    t = np.linspace(0, 1, 30)
    half = 46 * np.sin(np.pi * t**0.8) ** 0.8
    x = 40 + 400 * t
    curve = 240 - 34 * np.sin(np.pi * t)
    outline = np.vstack((np.stack((x, curve - half), 1), np.stack((x, curve + half * 0.7), 1)[::-1]))
    cv2.fillPoly(big, [np.rint(outline).astype(np.int32)], 255, cv2.LINE_AA)
    cv2.line(big, (8, 240), (60, 236), 255, 9, cv2.LINE_AA)
    for notch in (170, 265, 330):
        cv2.line(big, (notch, 285), (notch + 26, 236), 0, 5, cv2.LINE_AA)
    alpha = cv2.resize(big, (120, 120), interpolation=cv2.INTER_AREA)
    color = (BLACK * 1.4 * (alpha[..., None] / 255.0)).astype(np.uint8)
    return np.dstack((color, alpha))
