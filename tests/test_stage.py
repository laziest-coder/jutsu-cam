import numpy as np
import pytest

from jutsu_cam.effects import EFFECTS
from jutsu_cam.effects.base import Effect, VanishEffect
from jutsu_cam.effects.cinema import AbsoluteCinema
from jutsu_cam.gestures import GESTURES
from jutsu_cam.plate import Room
from jutsu_cam.stage import Stage
from tests.hands import HANDS_UP, PRESSED, SNAPPED, V_SIGN
from tests.test_plate import right_away

SIZE = (1080, 1920)
ROOM = np.full((*SIZE, 3), 100, np.uint8)
LIVE = ROOM.copy()
LIVE[400:, 700:1200] = 220  # the person


class FakeVision:
    """Sees a person wherever the picture is bright, and a V sign when told to."""

    hand = None

    def hands(self, frame):
        return self.hand if isinstance(self.hand, list) else [self.hand] if self.hand else []

    def person_mask(self, frame):
        return (frame[:, :, 0] > 200).astype(np.float32)


class Cut(VanishEffect):
    """The simplest possible effect: shows gray while changing."""

    name, gesture, duration = "cut", "v_sign", 0.5

    def draw(self, shot, transition, room, age):
        return np.full_like(shot.live, 7)


class SnapCut(Cut):
    name, gesture = "snap cut", "snap"

    def draw(self, shot, transition, room, age):
        return np.full_like(shot.live, 9)


class Player:
    def __init__(self):
        self.vision = FakeVision()
        self.room = Room(right_away)
        self.stage = Stage(self.vision, [Cut(), SnapCut(), AbsoluteCinema()], self.room)
        self.now = 0.0

    def play(self, seconds, frame=LIVE):
        for _ in range(round(seconds * 30)):
            self.now += 1 / 30
            output = self.stage.process(frame, self.now)
        return output

    def v_sign(self, seconds=0.45):
        self.vision.hand = V_SIGN
        output = self.play(seconds)
        self.vision.hand = None
        return output

    def snap(self):
        self.vision.hand = PRESSED
        self.play(0.2)
        self.vision.hand = SNAPPED
        output = self.play(0.2)
        self.vision.hand = None
        return output


def is_empty_room(picture):
    return np.abs(picture.astype(int) - ROOM).max() <= 2


@pytest.fixture
def ready():
    player = Player()
    player.play(1.5)
    assert player.stage.status.startswith("ready, you are visible")
    return player


def test_gets_ready_while_you_sit_there_and_ignores_gestures_until_then():
    player = Player()
    player.stage.request()
    assert player.play(0.3) is LIVE
    assert player.stage.status == "looking at the room behind you"
    assert player.play(1.5) is LIVE
    assert "30% of the picture" in player.stage.status or "20% of the picture" in player.stage.status
    player.play(1.5, ROOM)
    assert player.stage.status == "ready, you are visible"


def test_untouched_frames_pass_straight_through(ready):
    assert ready.play(0.1) is LIVE


def test_v_sign_hides_and_a_second_one_brings_back(ready):
    assert (ready.v_sign() == 7).all()
    hidden = ready.play(1.0)
    assert is_empty_room(hidden)
    assert (ready.v_sign() == 7).all()
    assert ready.play(1.0) is LIVE


def test_hidden_picture_never_contains_the_live_one(ready):
    ready.v_sign()
    ready.play(1.0)
    for value in (0, 130, 255):
        assert is_empty_room(ready.play(0.1, np.full_like(LIVE, value)))


def test_holding_the_v_sign_does_not_toggle_back(ready):
    ready.v_sign(seconds=4.0)
    assert is_empty_room(ready.play(0.1))


def test_manual_trigger_works_and_is_ignored_mid_animation(ready):
    ready.stage.request()
    ready.play(0.2)
    ready.stage.request()
    assert is_empty_room(ready.play(1.0))


def test_each_gesture_starts_its_own_effect(ready):
    assert (ready.v_sign() == 7).all()
    ready.play(1.0)
    ready.v_sign()
    assert ready.play(1.0) is LIVE
    assert (ready.snap() == 9).all()
    ready.play(1.0)
    ready.snap()
    assert ready.play(1.0) is LIVE


def test_only_the_gesture_that_hid_you_brings_you_back(ready):
    ready.v_sign()
    ready.play(1.0)
    assert is_empty_room(ready.snap())
    assert is_empty_room(ready.play(1.0))


def test_any_effect_can_be_started_by_hand(ready):
    ready.stage.request(ready.stage.effects[1])
    assert (ready.play(0.2) == 9).all()


def test_room_is_left_alone_while_hidden(ready):
    ready.stage.request()
    ready.play(1.0)
    ready.stage.look_again()
    for value in (30, 180):
        ready.play(1.0, np.full_like(LIVE, value))
    assert is_empty_room(ready.room.picture)
    assert is_empty_room(ready.play(0.1))


def test_looking_again_starts_over(ready):
    ready.stage.look_again()
    assert ready.play(0.1) is LIVE
    assert ready.stage.status == "looking at the room behind you"
    ready.play(1.5)
    assert ready.stage.status.startswith("ready")


def test_hands_up_is_cinema_and_ends_by_itself(ready):
    ready.vision.hand = HANDS_UP
    assert np.ptp(ready.play(2.0).astype(int), axis=2).max() == 0
    assert ready.stage.status == "cinema: animating"
    assert ready.play(6.0) is LIVE  # still holding them up does not start it again


def test_registered_effects_are_complete():
    for name, effect in EFFECTS.items():
        assert issubclass(effect, Effect)
        assert effect.name == name
        assert effect.gesture in GESTURES
