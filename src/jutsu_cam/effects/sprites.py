"""Drawing images with transparency. Sprites are premultiplied BGRA."""

from __future__ import annotations

import cv2
import numpy as np


def over(color: np.ndarray, alpha: np.ndarray, below: np.ndarray) -> np.ndarray:
    """Place premultiplied color on top of an image that has the same number of channels."""
    keep = cv2.merge([255 - alpha] * below.shape[2])
    return cv2.add(cv2.multiply(below, keep, scale=1 / 255), color)


def draw_sprite(
    target: np.ndarray,
    sprite: np.ndarray,
    center: tuple[float, float],
    reach: tuple[float, float],
    angle: float = 0.0,
    scale: float = 1.0,
) -> None:
    """Draw a rotated, scaled sprite onto a BGR or BGRA image, clipped to its edges.

    `reach` is how far the drawn sprite extends from its center, across and down.
    """
    x, y = center
    x1, y1 = max(0, int(x - reach[0])), max(0, int(y - reach[1]))
    x2, y2 = min(target.shape[1], int(x + reach[0]) + 2), min(target.shape[0], int(y + reach[1]) + 2)
    if x1 >= x2 or y1 >= y2:
        return
    half_width, half_height = sprite.shape[1] / 2, sprite.shape[0] / 2
    matrix = cv2.getRotationMatrix2D((half_width, half_height), angle, scale)
    matrix[:, 2] += x - half_width - x1, y - half_height - y1
    patch = cv2.warpAffine(sprite, matrix, (x2 - x1, y2 - y1), flags=cv2.INTER_LINEAR)
    area = target[y1:y2, x1:x2]
    color = patch if target.shape[2] == 4 else cv2.cvtColor(patch, cv2.COLOR_BGRA2BGR)
    area[:] = over(color, patch[:, :, 3], area)


def blend(top: np.ndarray, bottom: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Mix two pictures pixel by pixel; 1 in `weight` shows only the top one."""
    weight = weight.astype(np.float32)
    return cv2.blendLinear(top, bottom, weight, 1 - weight)
