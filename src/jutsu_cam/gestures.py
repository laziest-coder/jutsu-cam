"""Hand gestures. A detector watches the hands in every frame and fires once per gesture.

There are two kinds: a pose you hold (HeldPose) and a movement (Snap).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from jutsu_cam.vision import Hand

# Each finger is four joints: base, middle, upper joint, tip.
WRIST, THUMB, INDEX, MIDDLE, RING, LITTLE = 0, 1, 5, 9, 13, 17
THUMB_TIP, MIDDLE_TIP = THUMB + 3, MIDDLE + 3
MIN_CONFIDENCE = 0.3
MIN_HAND_HEIGHT = 0.05  # wrist to middle knuckle, as a share of the frame height


class Detector(Protocol):
    note: str  # what it last noticed, for --debug

    def update(self, hands: Sequence[Hand], frame_height: int, now: float) -> bool:
        """Look at one frame; True at the moment the gesture is complete."""


def is_v_sign(hand: Hand, frame_height: int) -> bool:
    """Index and middle fingers raised and spread, ring and little fingers folded."""
    return _two_fingers_up(hand, frame_height) and 10.0 <= _between_two_fingers(hand) <= 75.0


def is_seal(hand: Hand, frame_height: int) -> bool:
    """Index and middle fingers raised and pressed together, ring and little fingers folded."""
    if not _two_fingers_up(hand, frame_height):
        return False
    palm = np.linalg.norm(hand.points[MIDDLE] - hand.points[WRIST])
    gap = np.linalg.norm(hand.points[INDEX + 3] - hand.points[MIDDLE + 3])
    return bool(_between_two_fingers(hand) < 9.0 and gap < 0.4 * palm)


def are_hands_up(hands: Sequence[Hand], frame_height: int) -> bool:
    """Two open palms held up, one on each side."""
    palms = [hand for hand in hands if _is_open_palm(hand, frame_height)]
    if len(palms) < 2:
        return False
    one, other = palms[0].points, palms[1].points
    size = max(np.linalg.norm(hand[MIDDLE] - hand[WRIST]) for hand in (one, other))
    across, down = np.abs(one[WRIST] - other[WRIST])
    return bool(across > 2.0 * size and down < 2.5 * size)


def _is_open_palm(hand: Hand, frame_height: int) -> bool:
    fingers = (INDEX, MIDDLE, RING, LITTLE)
    needed = [WRIST, *(base + joint for base in fingers for joint in range(4))]
    return (
        _is_clear(hand, needed, frame_height)
        and all(_extended(hand, base) for base in fingers)
        and _points_up(hand.points[MIDDLE + 3] - hand.points[WRIST])
    )


def _two_fingers_up(hand: Hand, frame_height: int) -> bool:
    needed = [WRIST, *range(INDEX, INDEX + 4), *range(MIDDLE, MIDDLE + 4)]
    return (
        _is_clear(hand, needed, frame_height)
        and _extended(hand, INDEX)
        and _extended(hand, MIDDLE)
        and _folded(hand, RING)
        and _folded(hand, LITTLE)
        and _points_up(_direction(hand, INDEX) + _direction(hand, MIDDLE))
    )


def _is_clear(hand: Hand, joints: Sequence[int], frame_height: int) -> bool:
    """The joints are visible and the hand is near enough to judge."""
    palm = np.linalg.norm(hand.points[MIDDLE] - hand.points[WRIST])
    return bool(hand.confidence[joints].min() >= MIN_CONFIDENCE and palm >= MIN_HAND_HEIGHT * frame_height)


def _direction(hand: Hand, base: int) -> np.ndarray:
    return hand.points[base + 3] - hand.points[base]


def _between_two_fingers(hand: Hand) -> float:
    return _angle(_direction(hand, INDEX), _direction(hand, MIDDLE))


def _points_up(direction: np.ndarray) -> bool:
    return _angle(direction, np.array([0.0, -1.0])) <= 50.0


def _extended(hand: Hand, base: int) -> bool:
    joints = hand.points[base : base + 4]
    wrist = hand.points[WRIST]
    length = np.linalg.norm(np.diff(joints, axis=0), axis=1).sum()
    straight = np.linalg.norm(joints[3] - joints[0]) >= 0.9 * length
    return bool(straight and np.linalg.norm(joints[3] - wrist) > 1.2 * np.linalg.norm(joints[1] - wrist))


def _folded(hand: Hand, base: int) -> bool:
    if hand.confidence[base + 3] < MIN_CONFIDENCE:
        return True  # an extended fingertip is never hidden, a folded one often is
    wrist = hand.points[WRIST]
    tip, knuckle = hand.points[base + 3], hand.points[base + 1]
    return bool(np.linalg.norm(tip - wrist) < 1.1 * np.linalg.norm(knuckle - wrist))


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 180.0 if norm < 1e-6 else float(np.degrees(np.arccos(np.clip(np.dot(a, b) / norm, -1.0, 1.0))))


class GestureGate:
    """Fires once per deliberate pose: hold to fire, then lower the hand to re-arm."""

    def __init__(self, hold: float = 0.25, dropout: float = 0.15, release: float = 0.35):
        self._hold = hold
        self._dropout = dropout  # a pose may flicker this long without restarting the hold
        self._release = release
        self._since: float | None = None
        self._last_seen = float("-inf")
        self._armed = True

    def update(self, seen: bool, now: float) -> bool:
        if not seen:
            gone = now - self._last_seen
            if gone > self._dropout:
                self._since = None
            if gone > self._release:
                self._armed = True
            return False
        self._last_seen = now
        if self._since is None:
            self._since = now
        if not self._armed or now - self._since < self._hold:
            return False
        self._armed = False
        return True


class HeldPose:
    """A pose that has to be held for a moment."""

    def __init__(self, pose: Callable[[Sequence[Hand], int], bool], hold: float = 0.25):
        self._pose = pose
        self._gate = GestureGate(hold)
        self.note = ""

    def update(self, hands: Sequence[Hand], frame_height: int, now: float) -> bool:
        seen = self._pose(hands, frame_height)
        self.note = "seen" if seen else ""
        return self._gate.update(seen, now)


@dataclass
class _Press:
    """Thumb and middle fingertip pressed together, ready to snap."""

    started: float
    last_seen: float
    wrist: np.ndarray
    reach: float  # how far the middle fingertip is from the wrist, in palm lengths


class Snap:
    """A finger snap: the middle finger leaves the thumb and slaps down into the palm.

    The snap itself is too fast for the camera, so this compares the hand just before with the hand
    just after. Simply letting go does not count, because then the finger moves away from the palm.
    """

    PRESSED = 0.45  # fingertips closer than this are touching; all distances are in palm lengths
    SPREAD = 0.55  # and farther apart than this they have come apart
    CURL = 0.25  # how much closer to the wrist the middle fingertip must land
    HOLD = 0.06  # seconds the fingers must be pressed together first
    WINDOW = 0.35  # seconds the whole release may take
    COOLDOWN = 1.0

    def __init__(self) -> None:
        self._presses: list[_Press] = []
        self._fired_at = float("-inf")
        self.note = ""

    def update(self, hands: Sequence[Hand], frame_height: int, now: float) -> bool:
        self._presses = [press for press in self._presses if now - press.last_seen <= self.WINDOW]
        fired = False
        for hand in hands:
            fired = self._look(hand, frame_height, now) or fired
        if not self._presses:
            self.note = ""
        if not fired or now - self._fired_at < self.COOLDOWN:
            return False
        self._fired_at = now
        self._presses.clear()
        return True

    def _look(self, hand: Hand, frame_height: int, now: float) -> bool:
        points = hand.points
        if hand.confidence[[WRIST, MIDDLE, THUMB_TIP, MIDDLE_TIP]].min() < MIN_CONFIDENCE:
            return False
        palm = float(np.linalg.norm(points[MIDDLE] - points[WRIST]))
        if palm < MIN_HAND_HEIGHT * frame_height:
            return False
        gap = float(np.linalg.norm(points[THUMB_TIP] - points[MIDDLE_TIP])) / palm
        reach = float(np.linalg.norm(points[MIDDLE_TIP] - points[WRIST])) / palm
        press = next((p for p in self._presses if np.linalg.norm(p.wrist - points[WRIST]) < palm), None)

        if gap < self.PRESSED:
            if press is None:
                self._presses.append(_Press(now, now, points[WRIST], reach))
            else:
                press.last_seen, press.wrist = now, points[WRIST]
                # Forget slowly, so a frame caught halfway through the snap does not hide the drop.
                press.reach = max(reach, press.reach - 0.02)
            self.note = "fingers pressed together"
            return False
        if press is None or press.last_seen - press.started < self.HOLD:
            return False
        curl = press.reach - reach
        snapped = gap > self.SPREAD and curl > self.CURL
        self.note = (
            f"released: apart {gap:.2f} (needs {self.SPREAD}), curled {curl:.2f} (needs {self.CURL})"
            f"{' - snap!' if snapped else ''}"
        )
        return snapped


def _either_hand(pose: Callable[[Hand, int], bool]) -> Callable[[Sequence[Hand], int], bool]:
    return lambda hands, frame_height: any(pose(hand, frame_height) for hand in hands)


GESTURES: dict[str, Callable[[], Detector]] = {
    "v_sign": lambda: HeldPose(_either_hand(is_v_sign)),
    "snap": Snap,
    "seal": lambda: HeldPose(_either_hand(is_seal), hold=0.4),
    "hands_up": lambda: HeldPose(are_hands_up, hold=0.35),
}
