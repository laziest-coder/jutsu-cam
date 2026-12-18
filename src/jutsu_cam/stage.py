"""Decides what the camera shows: the plain picture, or whichever effect is running."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from jutsu_cam.background import Background
from jutsu_cam.effects.base import Effect, Shot
from jutsu_cam.gestures import GESTURES
from jutsu_cam.plate import Room
from jutsu_cam.vision import Hand


class Vision(Protocol):
    def hands(self, frame: np.ndarray) -> list[Hand]: ...
    def person_mask(self, frame: np.ndarray) -> np.ndarray: ...


class Stage:
    def __init__(self, vision: Vision, effects: Sequence[Effect], room: Room | Background | None = None):
        self._vision = vision
        self.effects = list(effects)
        self._detectors = {effect.gesture: GESTURES[effect.gesture]() for effect in self.effects}
        self._current: Effect | None = None
        self._room = room or Room()
        self._requested: Effect | None = None

    @property
    def status(self) -> str:
        if self._current is not None:
            return f"{self._current.name}: {'animating' if self._current.busy else 'active'}"
        if not self._room.ready:
            return "looking at the room behind you"
        tenths = round(self._room.guessed * 10)
        if tenths == 0:
            return "ready, you are visible"
        return (
            f"ready, you are visible. About {tenths * 10}% of the picture, behind you, is a guess; "
            "lean to each side or step away for a moment to show it"
        )

    @property
    def learns_room(self) -> bool:
        return isinstance(self._room, Room)

    @property
    def gesture_notes(self) -> str:
        notes = [
            f"{gesture}: {detector.note}" for gesture, detector in self._detectors.items() if detector.note
        ]
        return ", ".join(notes)

    def request(self, effect: Effect | None = None) -> None:
        """Trigger an effect by hand: the running one, else the given one, else the first."""
        self._requested = self._current or effect or self.effects[0]

    def look_again(self) -> None:
        """Forget the room and work it out again; ignored while an effect is on screen."""
        if self._current is None:
            self._room.forget()

    def process(self, frame: np.ndarray, now: float) -> np.ndarray:
        segment = self._vision.person_mask
        if self._current is None and self._room.is_due(now):
            mask = self._vision.person_mask(frame)
            segment = lambda _: mask  # noqa: E731 - an effect starting on this frame can reuse it
            self._room.look(frame, mask, now)
        shot = Shot(frame, self._room.picture, segment)
        if self._current is None and not self._room.ready:
            self._requested = None
            return frame

        busy = self._current is not None and self._current.busy
        effect = None if busy else self._pick_trigger(frame, now)
        self._requested = None
        if effect is not None:
            effect.trigger(shot, now)
            self._current = effect
        if self._current is None:
            return frame
        output = self._current.render(shot, now)
        if not self._current.active:
            self._current = None
        return output

    def _pick_trigger(self, frame: np.ndarray, now: float) -> Effect | None:
        requested = self._requested
        hands = self._vision.hands(frame)
        for gesture, detector in self._detectors.items():
            if detector.update(hands, frame.shape[0], now) and requested is None:
                requested = self._effect_for(gesture)
        return requested

    def _effect_for(self, gesture: str) -> Effect | None:
        # While an effect is on screen, only its own gesture counts.
        candidates = [self._current] if self._current else self.effects
        return next((effect for effect in candidates if effect.gesture == gesture), None)
