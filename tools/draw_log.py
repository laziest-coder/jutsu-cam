"""Draws src/jutsu_cam/assets/log.png. Run again after changing it: uv run python tools/draw_log.py"""

from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT, OVERSAMPLE = 560, 960, 3
RADIUS, TOP, BOTTOM, TILT = 205.0, 130.0, 850.0, 0.34  # TILT: how far the cut end is turned toward us
OUTPUT = Path(__file__).parents[1] / "src/jutsu_cam/assets/log.png"


def bgr(red, green, blue):
    return np.array((blue, green, red), np.float32)


INK = bgr(38, 24, 20)
BARK = [bgr(78, 50, 38), bgr(116, 77, 52), bgr(158, 110, 72), bgr(196, 146, 98)]
MOSS = [bgr(58, 72, 44), bgr(88, 108, 60), bgr(126, 148, 84), bgr(164, 184, 116)]
WOOD = [bgr(178, 132, 86), bgr(214, 172, 118), bgr(240, 208, 156)]


def noise(rng, shape, cells):
    """Smooth noise from 0 to 1 with the given number of cells (rows, columns)."""
    grid = rng.random(cells, dtype=np.float32)
    return np.clip(cv2.resize(grid, shape[::-1], interpolation=cv2.INTER_CUBIC), 0, 1)


def steps(values, thresholds, colors):
    """Cel shading: one flat color per band."""
    return np.stack(colors)[np.digitize(values, thresholds)]


def sample(texture, across, along):
    """Wrap a flat texture onto a surface; both coordinates run from 0 to 1."""
    rows, columns = texture.shape[:2]
    return cv2.remap(
        texture,
        (across * (columns - 1)).astype(np.float32),
        (along * (rows - 1)).astype(np.float32),
        cv2.INTER_LINEAR,
    )


def draw():
    rng = np.random.default_rng(12)
    flat = (1400, 1400)
    # Bark detail is stretched along the trunk, which gives long ragged strokes.
    strokes = 0.6 * noise(rng, flat, (7, 46)) + 0.4 * noise(rng, flat, (18, 110))
    cracks = np.abs(0.7 * noise(rng, flat, (5, 20)) + 0.3 * noise(rng, flat, (16, 60)) - 0.5)
    crack_width = 0.004 + 0.03 * noise(rng, flat, (6, 12)) ** 2
    moss = 0.65 * noise(rng, flat, (4, 5)) + 0.35 * noise(rng, flat, (14, 40))
    rim = noise(rng, (4, 1400), (2, 60))
    fade = np.linspace(0, 1, 120, dtype=np.float32)
    rim[:, -120:] = rim[:, -120:] * (1 - fade) + rim[:, :1] * fade  # meets its own start without a seam

    scale = OVERSAMPLE
    y, x = np.mgrid[0 : HEIGHT * scale, 0 : WIDTH * scale].astype(np.float32) / scale
    image = np.zeros((*x.shape, 3), np.float32)
    alpha = np.zeros(x.shape, np.float32)

    # A broken-off branch, behind the trunk.
    stub_axis = np.array([np.cos(np.radians(-38)), np.sin(np.radians(-38))])
    along = (x - 440) * stub_axis[0] + (y - 520) * stub_axis[1]
    across = -(x - 440) * stub_axis[1] + (y - 520) * stub_axis[0]
    stub_radius = 40 - along * 0.07
    stub = (np.abs(across) < stub_radius) & (along > -60) & (along < 84)
    light = (
        -across / stub_radius * 0.55
        + 0.42
        + 0.5 * (sample(strokes, np.clip(across / 90 + 0.5, 0, 1), np.clip(along / 400 + 0.3, 0, 1)) - 0.5)
    )
    image[stub] = steps(light, (0.1, 0.4, 0.75), BARK)[stub]
    alpha[stub] = 1
    cut = ((along - 84) / 15) ** 2 + (across / 34) ** 2
    image[cut < 1] = steps(np.sqrt(cut), (0.3, 0.62), WOOD)[cut < 1]
    alpha[cut < 1] = 1
    stub_lines = (np.abs(cut - 1) < 0.14) | (np.abs(cut - 0.28) < 0.05)
    image[stub_lines] = INK
    alpha[stub_lines] = 1

    # The trunk: a cylinder that bulges a little, lit from the upper left.
    position = np.clip((y - TOP) / (BOTTOM - TOP), 0, 1)
    wobble = np.interp(position, np.linspace(0, 1, 9), [1.03, 0.99, 1.0, 0.97, 0.98, 1.01, 0.99, 1.02, 1.05])
    sideways = (x - WIDTH / 2) / (RADIUS * wobble)
    curve = np.sqrt(np.clip(1 - sideways**2, 0, 1)) * RADIUS * TILT
    trunk = (np.abs(sideways) < 1) & (y > TOP + curve * 0.5) & (y < BOTTOM + curve)
    angle = np.arcsin(np.clip(sideways, -1, 1))
    u = angle / np.pi + 0.5
    v = np.clip((y - curve - TOP) / (BOTTOM - TOP), 0, 1)
    stroke = sample(strokes, u, v)
    light = np.cos(angle + 0.62) * 0.95 - 0.16 + 1.0 * (stroke - 0.5)
    bands = (0.16, 0.46, 0.84)
    bark = steps(light, bands, BARK)
    mossy = sample(moss, u, v) + 0.12 * (v < 0.25) > 0.69
    bark[mossy] = steps(light, bands, MOSS)[mossy]
    moss_edge = cv2.morphologyEx(mossy.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    bark[moss_edge] = BARK[0]
    bark[sample(cracks, u, v) < sample(crack_width, u, v)] = INK
    image[trunk], alpha[trunk] = bark[trunk], 1

    # A knot where another branch used to be.
    knot = np.hypot((x - 205) / 38, (y - 590) / 56) + 0.16 * (stroke - 0.5)
    for outer, color in ((1.0, INK), (0.92, BARK[1]), (0.7, INK), (0.63, BARK[0]), (0.34, INK)):
        image[(knot < outer) & trunk] = color

    # The cut end, with growth rings and a ragged ring of bark around it.
    end_x, end_y = (x - WIDTH / 2) / (RADIUS * 1.03), (y - TOP) / (RADIUS * 1.03 * TILT)
    distance = np.hypot(end_x, end_y)
    around = (np.arctan2(end_y, end_x) / (2 * np.pi)) % 1.0
    ragged = sample(rim, around, np.zeros_like(around))
    end = distance < 1
    image[end], alpha[end] = BARK[1], 1
    face = distance < 0.95 - 0.07 * ragged
    uneven = (ragged - 0.5) * np.clip(
        distance * 1.6 - 0.25, 0, 1
    )  # none at the center, or it looks like a star
    rings = np.hypot(end_x + 0.12, end_y + 0.05) + 0.04 * uneven
    image[face] = steps(end_x * -0.35 + end_y * -0.2 + 0.5 + 0.12 * uneven, (0.22, 0.45), WOOD)[face]
    ring_lines = (np.abs((rings * 7.5) % 1.0 - 0.5) < 0.085 + 0.06 * uneven) & face
    image[ring_lines] = WOOD[0] * 0.82
    image[(rings < 0.1) & face] = WOOD[0] * 0.7
    splits = np.zeros(x.shape, np.uint8)
    for turn, inner, length in ((0.4, 0.15, 0.75), (2.3, 0.3, 0.6), (4.4, 0.2, 0.62)):
        points = [
            (WIDTH / 2 + np.cos(turn + w) * r * RADIUS, TOP + np.sin(turn + w) * r * RADIUS * TILT)
            for r, w in ((inner, 0.0), ((inner + length) / 2, 0.09), (length, -0.02), (0.92, 0.03))
        ]
        line = (np.array(points) * scale).astype(np.int32)
        cv2.polylines(splits, [line], False, 1, 2 * scale)
    image[(splits > 0) & face] = INK
    image[np.abs(distance - (0.95 - 0.07 * ragged)) < 0.014] = INK

    # One ink line around everything.
    solid = (alpha > 0).astype(np.uint8)
    size = 2 * round(3.2 * scale) + 1
    grown = cv2.dilate(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    image[(grown > 0) & (solid == 0)] = INK
    edge = (np.abs(distance - 1) < 0.018) & (end_y > 0)
    image[edge] = INK

    picture = np.dstack((image * grown[:, :, None], grown * 255.0)).astype(np.float32)
    picture = cv2.resize(picture, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    coverage = np.maximum(picture[:, :, 3:] / 255.0, 1e-4)
    picture[:, :, :3] /= coverage
    return np.clip(picture + 0.5, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    OUTPUT.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(OUTPUT), draw(), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    print(f"wrote {OUTPUT}")
