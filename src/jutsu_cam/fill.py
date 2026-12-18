"""Erases something from a picture by filling the hole with matching pieces of the rest.

This is the idea behind content-aware fill (Wexler et al., "Space-Time Completion of Video"): start
with a blurry guess, find the most similar patch elsewhere in the picture for every patch in the
hole, rebuild the hole from those, and repeat from coarse to fine. Nothing is learned or downloaded.

Rooms mostly continue sideways: shelves, skirting boards and the edge of the floor look alike at the
same height. So the first guess runs from left to right, and patches from the same height are favored.
"""

from __future__ import annotations

import cv2
import numpy as np

PATCH = 7
RADIUS = PATCH // 2
WIDTHS = (64, 128, 256)  # the hole is solved at these picture widths, coarse to fine
PASSES = (12, 6, 3)
FEATURES = 24  # patches are compared by this many principal components
CHUNK = 2048
MOST_RELIGHTING = 30.0  # how far joining the pieces may shift a color, out of 255
PREFER_SAME_HEIGHT, PREFER_NEARBY = 1400.0, 250.0  # color difference that a full frame height is worth


def fill_hole(picture: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Return the picture with the True area of `hole` replaced by something plausible."""
    hole = hole.astype(bool)
    if not hole.any():
        return picture.copy()
    if hole.mean() > 0.9:
        return _smooth(picture, hole)

    guess = sources = None
    for width, passes in zip(WIDTHS, PASSES, strict=True):
        size = (width, max(PATCH * 2, round(width * picture.shape[0] / picture.shape[1])))
        small_hole = cv2.resize(hole.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.02
        small = _shrink(picture, hole, size)
        if guess is None:
            small = _across(small, small_hole)
        else:
            small[small_hole] = cv2.resize(guess, size, interpolation=cv2.INTER_LINEAR)[small_hole]
        result = _solve(small, small_hole, passes)
        if result is None:
            break
        guess, sources = result
    if sources is None:
        return _smooth(picture, hole)
    guess = _even_out(guess, small_hole, sources)
    return _copy_full_size(picture, hole, guess, sources)


def _shrink(picture: np.ndarray, hole: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Shrink without letting what is in the hole bleed into its surroundings."""
    known = (~hole).astype(np.float32)
    weight = cv2.resize(known, size, interpolation=cv2.INTER_AREA)
    color = cv2.resize(picture * known[..., None], size, interpolation=cv2.INTER_AREA)
    return (color / np.maximum(weight, 1e-3)[..., None]).astype(np.float32)


def _smooth(picture: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Spread the surrounding colors softly across the hole."""
    size = (64, max(2, 64 * picture.shape[0] // picture.shape[1]))
    small = _shrink(picture, hole, size)
    weight = cv2.resize((~hole).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    color, total = small * weight[..., None], weight.copy()
    spread_color, spread_total = color.copy(), total.copy()
    for sigma in (2, 4, 8, 16, 32):
        share = 0.02 ** np.log2(sigma)
        spread_color += share * cv2.GaussianBlur(color, (0, 0), sigma)
        spread_total += share * cv2.GaussianBlur(total, (0, 0), sigma)
    soft = spread_color / np.maximum(spread_total, 1e-9)[..., None]
    soft = cv2.resize(soft, picture.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    filled = picture.copy()
    filled[hole] = np.clip(soft, 0, 255)[hole].astype(picture.dtype)
    return filled


def _across(picture: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Continue the left and right edges of the hole into it, row by row."""
    filled = picture.copy()
    columns = np.arange(hole.shape[1])
    empty_rows = []
    for row in range(hole.shape[0]):
        known = np.flatnonzero(~hole[row])
        if not len(known):
            empty_rows.append(row)
            continue
        after = np.clip(np.searchsorted(known, columns), 0, len(known) - 1)
        before = np.maximum(after - 1, 0)
        left_is_nearer = columns - known[before] < known[after] - columns
        filled[row] = picture[row, np.where(left_is_nearer, known[before], known[after])]
    usable = np.setdiff1d(np.arange(hole.shape[0]), empty_rows)
    for row in empty_rows:
        filled[row] = filled[usable[np.abs(usable - row).argmin()]]
    return filled


def _solve(picture: np.ndarray, hole: np.ndarray, passes: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Fill the hole at one size. Returns the picture and, per pixel, where its patch came from."""
    rows, columns = hole.shape
    # A mirrored border lets patches reach the very edge of the picture.
    picture = cv2.copyMakeBorder(picture, *[RADIUS] * 4, cv2.BORDER_REFLECT_101)
    hole = cv2.copyMakeBorder(hole.astype(np.uint8), *[RADIUS] * 4, cv2.BORDER_REFLECT_101)
    height, width = hole.shape
    touched = cv2.dilate(hole, np.ones((PATCH, PATCH), np.uint8)) > 0
    inside = np.zeros_like(touched)
    inside[RADIUS : height - RADIUS, RADIUS : width - RADIUS] = True
    source = np.flatnonzero(~touched & inside)
    target = np.flatnonzero(touched & inside)
    if len(source) < 200:
        return None

    # Patches near the edge of the hole are the most trustworthy, so they count for more.
    depth = cv2.distanceTransform(hole, cv2.DIST_L2, 5)
    trust = (1.25 ** -np.minimum(depth, 40)).astype(np.float32)
    steps = np.arange(-RADIUS, RADIUS + 1)
    offsets = (steps[:, None] * width + steps).ravel()
    flat = picture.reshape(-1, 3)
    known = flat[source[:, None] + offsets].reshape(len(source), -1)
    mean = known.mean(axis=0)
    sample = known[:: max(1, len(known) // 4000)] - mean
    _, basis = np.linalg.eigh(sample.T @ sample)
    basis = basis[:, -FEATURES:].astype(np.float32)
    known_features = np.hstack(((known - mean) @ basis, _place(source, width, rows)))
    target_place = _place(target, width, rows)

    for _ in range(passes):
        wanted = (flat[target[:, None] + offsets].reshape(len(target), -1) - mean) @ basis
        best, distance = _nearest(np.hstack((wanted, target_place)), known_features)
        match = source[best]
        spread = max(float(np.percentile(distance, 75)), 1.0)
        weight = np.exp(-distance / (2 * spread)) * trust.ravel()[target] + 1e-8
        total = np.zeros(height * width)
        color = np.zeros((3, height * width))
        for offset in offsets:
            at = target + offset
            total += np.bincount(at, weight, height * width)
            for channel in range(3):
                color[channel] += np.bincount(at, weight * flat[match + offset, channel], height * width)
        where = np.flatnonzero((hole.ravel() > 0) & (total > 0))
        flat[where] = (color[:, where] / total[where]).T
        picture[:] = cv2.copyMakeBorder(
            picture[RADIUS:-RADIUS, RADIUS:-RADIUS], *[RADIUS] * 4, cv2.BORDER_REFLECT_101
        )

    origin = np.arange(height * width)
    origin[target] = match
    origin = origin.reshape(height, width)[RADIUS:-RADIUS, RADIUS:-RADIUS]
    origin = (origin // width - RADIUS) * columns + origin % width - RADIUS
    return picture[RADIUS:-RADIUS, RADIUS:-RADIUS], origin


def _even_out(picture: np.ndarray, hole: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Hide seams between pieces copied from brighter and darker parts of the room.

    Keeps the differences between neighboring pixels as they were where each piece came from, and
    solves for the colors that fit those and the edge of the hole (Poisson blending).
    """
    rows, columns = hole.shape
    flat = picture.reshape(-1, 3)
    unknown = hole.astype(np.float32)[..., None]
    y, x = np.mgrid[0:rows, 0:columns]
    from_y, from_x = origin // columns, origin % columns

    def step_at_origin(down: int, right: int) -> np.ndarray:
        """Difference to the next pixel, averaged over where this pixel and the next one came from."""
        here = flat[origin]
        next_y, next_x = np.clip(from_y + down, 0, rows - 1), np.clip(from_x + right, 0, columns - 1)
        mine = flat[next_y * columns + next_x] - here
        after_y, after_x = np.minimum(y + down, rows - 1), np.minimum(x + right, columns - 1)
        there = origin[after_y, after_x]
        back_y, back_x = (
            np.clip(there // columns - down, 0, rows - 1),
            np.clip(there % columns - right, 0, None),
        )
        theirs = flat[there] - flat[back_y * columns + back_x]
        return (mine + theirs) / 2

    down, right = step_at_origin(1, 0), step_at_origin(0, 1)
    down[-1], right[:, -1] = 0, 0

    def spread(values: np.ndarray) -> np.ndarray:
        """Sum of differences between each pixel and its neighbors."""
        result = np.zeros_like(values)
        vertical, horizontal = np.diff(values, axis=0), np.diff(values, axis=1)
        result[:-1] -= vertical
        result[1:] += vertical
        result[:, :-1] -= horizontal
        result[:, 1:] += horizontal
        return result

    wanted = np.zeros_like(picture)
    wanted -= down + right
    wanted[1:] += down[:-1]
    wanted[:, 1:] += right[:, :-1]

    # Conjugate gradient on the pixels of the hole only.
    solution = picture.copy()
    residual = (wanted - spread(solution)) * unknown
    direction = residual.copy()
    energy = (residual**2).sum(axis=(0, 1))
    for _ in range(1500):
        image = spread(direction) * unknown
        step = energy / np.maximum((direction * image).sum(axis=(0, 1)), 1e-9)
        solution += step * direction
        residual -= step * image
        previous, energy = energy, (residual**2).sum(axis=(0, 1))
        if energy.max() < 1e-4 * hole.sum():
            break
        direction = residual + energy / np.maximum(previous, 1e-9) * direction
    # Only light differences should move colors; a large change means unlike things meet here.
    change = MOST_RELIGHTING * np.tanh((solution - picture) / MOST_RELIGHTING)
    return np.clip(picture + change, 0, 255)


def _place(where: np.ndarray, width: int, rows: int) -> np.ndarray:
    down, across = where // width / rows, where % width / rows
    return np.stack((down * PREFER_SAME_HEIGHT, across * PREFER_NEARBY), axis=1).astype(np.float32)


def _nearest(wanted: np.ndarray, known: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    best = np.empty(len(wanted), np.int64)
    distance = np.empty(len(wanted), np.float32)
    lengths = (known**2).sum(axis=1)
    for start in range(0, len(wanted), CHUNK):
        part = wanted[start : start + CHUNK]
        scores = lengths - 2 * (part @ known.T)
        chosen = scores.argmin(axis=1)
        best[start : start + CHUNK] = chosen
        distance[start : start + CHUNK] = scores[np.arange(len(part)), chosen] + (part**2).sum(axis=1)
    return best, np.maximum(distance, 0)


def _copy_full_size(
    picture: np.ndarray, hole: np.ndarray, guess: np.ndarray, origin: np.ndarray
) -> np.ndarray:
    """Repeat the small solution with full-size pixels, so the fill is as sharp as the photo."""
    height, width = hole.shape
    rows, columns = origin.shape
    here_y, here_x = np.mgrid[0:rows, 0:columns]
    move_x = (origin % columns - here_x).astype(np.float32) * (width / columns)
    move_y = (origin // columns - here_y).astype(np.float32) * (height / rows)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    move_x = cv2.resize(move_x, (width, height), interpolation=cv2.INTER_NEAREST)
    move_y = cv2.resize(move_y, (width, height), interpolation=cv2.INTER_NEAREST)

    # Take fine detail from where each piece came from, and the broad colors from the solution.
    sigma = width / columns
    detail = picture.astype(np.float32) - cv2.GaussianBlur(picture, (0, 0), sigma)
    detail = cv2.remap(detail, x + move_x, y + move_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    broad = cv2.resize(guess, (width, height), interpolation=cv2.INTER_CUBIC)
    result = np.clip(cv2.GaussianBlur(broad, (0, 0), sigma / 2) + detail, 0, 255)
    edge = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 3)[..., None]
    edge = np.where(hole[..., None], 1.0, edge)
    return (result * edge + picture * (1 - edge)).astype(np.uint8)
