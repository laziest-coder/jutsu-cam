"""Synthetic hands: joint positions for a pose, without needing a photo."""

import numpy as np

from jutsu_cam.vision import Hand

FRAME_HEIGHT = 1080
# Each finger: where its base sits relative to the wrist, and the direction it points, in degrees from up.
FINGERS = {"thumb": (-60, -30, -50), "index": (-35, -130, -12), "middle": (0, -140, 3)}
FINGERS |= {"ring": (32, -130, 10), "little": (60, -110, 20)}


def make_hand(extended, spread=1.0, rotate=0.0, scale=1.0, hidden=()):
    """A hand with the named fingers extended and the others curled into the palm."""
    points, confidence = [(0.0, 0.0)], [0.9]
    for name, (x, y, lean) in FINGERS.items():
        angle = np.radians(lean * spread)
        forward = np.array([np.sin(angle), -np.cos(angle)])
        base = np.array([x, y], float)
        reach = (0, 45, 75, 100) if name in extended else (0, 35, 15, -10)
        points += [tuple(base + forward * step) for step in reach]
        confidence += [0.9, 0.9, 0.9, 0.05 if name in hidden else 0.9]
    turn = np.radians(rotate)
    matrix = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    placed = np.array(points) @ matrix.T * scale + (900, 700)
    return Hand(placed.astype(np.float32), np.array(confidence, np.float32))


def move(hand, across, down=0):
    return Hand(hand.points + np.float32((across, down)), hand.confidence)


V_SIGN = make_hand({"index", "middle"})
FIST = make_hand(set())
OPEN = make_hand(set(FINGERS))
HANDS_UP = [move(OPEN, -500), move(OPEN, 500)]


def _seal():
    """Index and middle fingers side by side, pointing straight up."""
    hand = make_hand({"index", "middle"})
    points = hand.points.copy()
    for base, x in ((5, -20), (9, 12)):
        points[base : base + 4] = [(900 + x, 700 - y) for y in (135, 180, 212, 238)]
    return Hand(points, hand.confidence)


SEAL = _seal()


def snapping_hand(middle_tip, thumb_tip, at=(900, 700), scale=1.0):
    """A hand about to snap, or just after, given where those two fingertips are from the wrist."""
    hand = make_hand({"index"})
    points = hand.points - (900, 700)
    points[12], points[4] = middle_tip, thumb_tip
    return Hand((points * scale + at).astype(np.float32), hand.confidence)


PRESSED = snapping_hand((-30, -200), (-45, -185))
SNAPPED = snapping_hand((10, -65), (-45, -170))
LET_GO = snapping_hand((0, -245), (-115, -110))
