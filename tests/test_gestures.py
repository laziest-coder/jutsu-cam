import numpy as np
import pytest

from jutsu_cam.gestures import GESTURES, GestureGate, Snap, are_hands_up, is_seal, is_v_sign
from jutsu_cam.vision import Hand
from tests.hands import (
    FIST,
    FRAME_HEIGHT,
    HANDS_UP,
    LET_GO,
    OPEN,
    PRESSED,
    SEAL,
    SNAPPED,
    V_SIGN,
    make_hand,
    move,
    snapping_hand,
)


@pytest.mark.parametrize(
    "hand",
    [
        V_SIGN,
        make_hand({"index", "middle"}, rotate=25),
        make_hand({"index", "middle"}, rotate=-25),
        make_hand({"index", "middle", "thumb"}),
        make_hand({"index", "middle"}, hidden={"ring", "little"}),
        make_hand({"index", "middle"}, scale=0.5),
    ],
    ids=["plain", "tilted right", "tilted left", "thumb out", "folded tips hidden", "farther away"],
)
def test_v_sign_is_recognized(hand):
    assert is_v_sign(hand, FRAME_HEIGHT)


@pytest.mark.parametrize(
    "hand",
    [
        FIST,
        make_hand({"index"}),
        make_hand({"index", "middle", "ring"}),
        make_hand({"thumb", "index", "middle", "ring", "little"}),
        make_hand({"index", "little"}),
        make_hand({"index", "middle"}, spread=0.2),
        make_hand({"index", "middle"}, rotate=90),
        make_hand({"index", "middle"}, rotate=180),
        make_hand({"index", "middle"}, scale=0.2),
        make_hand({"index", "middle"}, hidden={"middle"}),
    ],
    ids=[
        "fist",
        "pointing",
        "three fingers",
        "open palm",
        "horns",
        "fingers together",
        "sideways",
        "upside down",
        "far background",
        "fingertip not visible",
    ],
)
def test_other_poses_are_ignored(hand):
    assert not is_v_sign(hand, FRAME_HEIGHT)


def feed(gate, pattern, start=0.0, step=0.08):
    """Times at which the gate fired for a string of 'V' (seen) and '.' (not seen) looks."""
    return [i for i, look in enumerate(pattern) if gate.update(look == "V", start + i * step)]


def test_gate_fires_once_after_the_hold():
    assert feed(GestureGate(), "VVVVVVVVVVVVVVVVVVVV") == [4]


def test_gate_ignores_a_brief_pose():
    assert feed(GestureGate(), "VVV......VVV......") == []


def test_gate_survives_one_missed_look():
    assert feed(GestureGate(), "VV.VVV") == [4]


def test_gate_rearms_only_after_the_hand_is_lowered():
    assert feed(GestureGate(), "VVVVVV.VVVVVV") == [4]
    assert feed(GestureGate(), "VVVVVV......VVVVVV") == [4, 16]


def snaps(*moments, fps=30):
    """Frames at which a snap fires, for (hands, number of frames) moments played in order."""
    detector, fired, frame = Snap(), [], 0
    for hands, count in moments:
        for _ in range(count):
            if detector.update(hands, FRAME_HEIGHT, frame / fps):
                fired.append(frame)
            frame += 1
    return fired


def test_snap_fires_as_soon_as_the_finger_lands():
    assert snaps(([PRESSED], 6), ([SNAPPED], 10)) == [6]


def test_snap_survives_frames_where_the_blurred_hand_is_lost():
    assert snaps(([PRESSED], 6), ([], 5), ([SNAPPED], 10)) == [11]


def test_snap_survives_a_frame_caught_halfway():
    halfway = snapping_hand((-10, -130), (-45, -150))
    assert snaps(([PRESSED], 6), ([halfway], 1), ([SNAPPED], 5)) == [7]


def test_snap_works_with_either_hand_when_both_are_visible():
    other = make_hand({"thumb", "index", "middle", "ring", "little"})
    other = Hand(other.points - (600, 0), other.confidence)
    assert snaps(([other, PRESSED], 6), ([SNAPPED, other], 5)) == [6]


def test_second_snap_counts_after_a_pause():
    once = (([PRESSED], 6), ([SNAPPED], 6))
    assert snaps(*once, *once) == [6]
    assert snaps(*once, ([], 30), *once) == [6, 48]


@pytest.mark.parametrize(
    "moments",
    [
        [([PRESSED], 6), ([LET_GO], 20)],
        [([PRESSED], 1), ([SNAPPED], 20)],
        [([PRESSED], 6), ([], 15), ([SNAPPED], 20)],
        [([PRESSED], 60)],
        [([SNAPPED], 60)],
        [([FIST], 20), ([V_SIGN], 20), ([FIST], 20)],
        [([V_SIGN], 20), ([PRESSED], 1), ([FIST], 20)],
        [([PRESSED], 6), ([snapping_hand((10, -65), (-45, -170), at=(300, 700))], 20)],
    ],
    ids=[
        "letting go of a pinch",
        "fingers only brushed",
        "too slow",
        "pinch held",
        "closed hand held",
        "V sign",
        "V sign folding away",
        "a different hand",
    ],
)
def test_other_movements_are_not_a_snap(moments):
    assert snaps(*moments) == []


def test_trembling_fingers_do_not_snap():
    rng = np.random.default_rng(0)
    trembling = [
        ([snapping_hand(*(rng.normal(0, 8, (2, 2)) + [(-30, -200), (-75, -170)]))], 1) for _ in range(600)
    ]
    assert snaps(*trembling) == []


def test_each_pose_is_only_its_own_gesture():
    poses = {"v_sign": [V_SIGN], "seal": [SEAL], "hands_up": HANDS_UP, "none": [FIST], "palm": [OPEN]}
    for name, hands in poses.items():
        fired = set()
        for gesture, make in GESTURES.items():
            detector = make()
            if any(detector.update(hands, FRAME_HEIGHT, frame / 30) for frame in range(30)):
                fired.add(gesture)
        assert fired == ({name} if name in GESTURES else set())


def test_seal_needs_the_fingers_together_and_the_others_folded():
    assert is_seal(SEAL, FRAME_HEIGHT)
    for hand in (V_SIGN, OPEN, FIST, make_hand({"index"}), make_hand({"index", "middle", "ring"})):
        assert not is_seal(hand, FRAME_HEIGHT)


@pytest.mark.parametrize("lean", [-30, 0, 30])
def test_hands_up_may_lean_outward(lean):
    left, right = (make_hand({"index", "middle", "ring", "little"}, rotate=turn) for turn in (-lean, lean))
    assert are_hands_up([move(left, -450), move(right, 450, 80)], FRAME_HEIGHT)


@pytest.mark.parametrize(
    "hands",
    [
        [],
        [OPEN],
        [move(OPEN, -500), move(FIST, 500)],
        [move(OPEN, -60), move(OPEN, 60)],
        [move(OPEN, -500, -300), move(OPEN, 500, 300)],
        [make_hand({"index", "middle", "ring", "little"}, rotate=120), move(OPEN, 600)],
    ],
    ids=["nothing", "one hand", "one is a fist", "touching", "uneven", "one points down"],
)
def test_other_hand_positions_are_not_hands_up(hands):
    assert not are_hands_up(hands, FRAME_HEIGHT)
