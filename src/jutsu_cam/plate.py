"""The empty-room picture that replaces you, worked out while you sit in front of it.

What the camera can see around you is the real room. The part behind you starts as a guess (fill.py)
and turns into the real thing wherever you move out of the way.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

import cv2
import numpy as np

from jutsu_cam.fill import fill_hole

LOOK_EVERY = 0.2  # seconds
SHRINK = 4  # what is visible and steady is decided on a picture this much smaller
MARGIN = 7  # keep this far from a person, in small pixels: masks are soft at the edge
SURE = 0.8  # mask value from which someone is certainly there
STEADY = 12  # a spot that changes by less than this between looks is holding still
LOOKS_NEEDED = 3  # a spot must hold still this many looks before it counts as the room
FRESH = 0.3  # how quickly known spots follow the live picture
ENOUGH = 0.8  # start guessing once this share of what is visible is known
PATIENCE = 4.0  # or after this many seconds, for pictures that never hold still
REFILL_AFTER = 0.01  # guess again when this much more of the frame has become known
REFILL_EVERY = 2.0
MISTAKEN = 0.25  # if this share of a person looks just like the stored room, the person is stored in it
MOVED = 0.3  # if this share of the known room looks different, the camera was moved
MOVED_LOOKS = 4


class Room:
    def __init__(self, submit: Callable[..., Future] | None = None):
        self._submit = submit or ThreadPoolExecutor(1, thread_name_prefix="room").submit
        self.forget()

    def forget(self) -> None:
        self._picture: np.ndarray | None = None
        self._known = np.zeros((0, 0), bool)  # small; True where the real room has been seen
        self._looks = np.zeros((0, 0), np.uint8)
        self._last: np.ndarray | None = None
        self._started = 0.0
        self._next_look = float("-inf")
        self._fill: Future | None = None
        self._filled_at = float("-inf")
        self._known_when_filled = -1.0
        self._odd_looks = 0
        self.ready = False

    @property
    def picture(self) -> np.ndarray:
        """Only valid once ready. Changes in place over time, so copy it to keep it."""
        return self._picture

    @property
    def guessed(self) -> float:
        """Share of the frame that has never been seen without someone in front of it."""
        return 1.0 - float(self._known.mean())

    def is_due(self, now: float) -> bool:
        return now >= self._next_look

    def look(self, frame: np.ndarray, mask: np.ndarray, now: float) -> None:
        """Learn from one frame. `mask` is where people are in it."""
        if self._picture is None or self._picture.shape != frame.shape:
            self.forget()
            self._started = now
            self._picture = frame.copy()
            small = (frame.shape[0] // SHRINK, frame.shape[1] // SHRINK)
            self._known, self._looks = np.zeros(small, bool), np.zeros(small, np.uint8)
        self._next_look = now + LOOK_EVERY
        self._collect_fill()

        rows, columns = self._known.shape
        people = cv2.resize(mask, (columns, rows), interpolation=cv2.INTER_AREA) > 0.1
        people = cv2.dilate(people.astype(np.uint8), np.ones((2 * MARGIN + 1,) * 2, np.uint8)) > 0
        small = cv2.GaussianBlur(
            cv2.resize(frame, (columns, rows), interpolation=cv2.INTER_AREA), (0, 0), 1.5
        )
        visible = ~people
        if self._was_moved(small, visible & self._known):
            self.forget()
            return
        self._unlearn_people(small, cv2.resize(mask, (columns, rows), interpolation=cv2.INTER_AREA) > SURE)
        self._learn(frame, small, visible)
        self._guess_the_rest(visible, now)

    def _learn(self, frame: np.ndarray, small: np.ndarray, visible: np.ndarray) -> None:
        if self._last is not None:
            steady = cv2.absdiff(small, self._last).max(axis=2) < STEADY
            self._looks = np.where(visible & steady, np.minimum(self._looks, 200) + 1, 0).astype(np.uint8)
        self._last = small
        settled = self._looks >= LOOKS_NEEDED
        new, known = settled & ~self._known, settled & self._known
        if known.any():
            blended = cv2.addWeighted(frame, FRESH, self._picture, 1 - FRESH, 0)
            cv2.copyTo(blended, _full_size(known, frame), self._picture)
        if new.any():
            cv2.copyTo(frame, _full_size(new, frame), self._picture)
            self._known |= new

    def _was_moved(self, small: np.ndarray, where: np.ndarray) -> bool:
        """Follow changes in the light, and notice when the whole view is different."""
        if where.mean() < 0.05:
            return False
        stored = self._small_picture()
        gain = light_change(stored[where], small[where])
        if np.abs(gain - 1).max() > 0.02:
            self._picture = relight(self._picture, gain)
            stored = relight(stored, gain)
        different = cv2.absdiff(small, stored).max(axis=2)[where] > 2 * STEADY
        self._odd_looks = self._odd_looks + 1 if different.mean() > MOVED else 0
        return self._odd_looks >= MOVED_LOOKS

    def _unlearn_people(self, small: np.ndarray, person: np.ndarray) -> None:
        """Forget spots where someone was missed earlier and became part of the room."""
        covered = person & self._known
        if not covered.any():
            return
        same = covered & (cv2.absdiff(small, self._small_picture()).max(axis=2) < STEADY)
        if same.sum() > MISTAKEN * person.sum():
            same = cv2.dilate(same.astype(np.uint8), np.ones((2 * MARGIN + 1,) * 2, np.uint8)) > 0
            self._known &= ~same
            self._looks[same] = 0
            self._known_when_filled = -1.0

    def _small_picture(self) -> np.ndarray:
        small = cv2.resize(self._picture, self._known.shape[::-1], interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(small, (0, 0), 1.5)

    def _guess_the_rest(self, visible: np.ndarray, now: float) -> None:
        if self._fill is not None:
            return
        known = float(self._known.mean())
        if not self.ready:
            enough = known >= ENOUGH * visible.mean() and known > 0
            if not enough and now - self._started < PATIENCE:
                return
        elif known - self._known_when_filled < REFILL_AFTER or now - self._filled_at < REFILL_EVERY:
            return
        self._known_when_filled, self._filled_at = known, now
        hole = _full_size(~self._known, self._picture) > 0
        self._fill = self._submit(fill_hole, self._picture.copy(), hole)
        self._collect_fill()

    def _collect_fill(self) -> None:
        if self._fill is None or not self._fill.done():
            return
        guess, self._fill = self._fill.result(), None
        # Some of the hole may have become known while the guess was being made.
        cv2.copyTo(guess, _full_size(~self._known, guess), self._picture)
        self.ready = True


def _full_size(where: np.ndarray, like: np.ndarray) -> np.ndarray:
    size = (like.shape[1], like.shape[0])
    return cv2.resize(where.astype(np.uint8) * 255, size, interpolation=cv2.INTER_NEAREST)


def light_change(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Per-channel factor between two sets of matching pixels, ignoring the odd moved object."""
    ratio = (after.astype(np.float32) + 1.0) / (before.astype(np.float32) + 1.0)
    return np.clip(np.median(ratio, axis=0), 0.7, 1.4)


def relight(picture: np.ndarray, gain: np.ndarray) -> np.ndarray:
    table = np.clip(np.arange(256, dtype=np.float32)[:, None] * gain + 0.5, 0, 255).astype(np.uint8)
    return cv2.LUT(picture, table.reshape(1, 256, 3))


def match_brightness(room: np.ndarray, live: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """A copy of the room in the current light, judged from the area around the person.

    A picture of somewhere else, such as a beach, keeps its own light.
    """
    size = (160, 90)
    visible = cv2.resize(mask, size, interpolation=cv2.INTER_AREA) < 0.05
    if visible.mean() < 0.05:
        return room.copy()
    small_room = cv2.resize(room, size, interpolation=cv2.INTER_AREA)
    small_live = cv2.resize(live, size, interpolation=cv2.INTER_AREA)
    gain = light_change(small_room[visible], small_live[visible])
    different = cv2.absdiff(relight(small_room, gain), small_live).max(axis=2)[visible] > 2 * STEADY
    return room.copy() if different.mean() > MOVED else relight(room, gain)
