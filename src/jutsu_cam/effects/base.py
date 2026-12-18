"""What an effect is, and the shared vanish/return cycle most effects build on.

To add an effect: subclass VanishEffect and implement draw(), or subclass Effect
for something that does not hide you (shadow clones, for example). Then list it
in effects/__init__.py.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from jutsu_cam.plate import match_brightness


@dataclass(frozen=True)
class Shot:
    """Everything an effect may need about the current frame."""

    live: np.ndarray
    room: np.ndarray  # the empty room, same size as live
    segment: Callable[[np.ndarray], np.ndarray]

    @cached_property
    def mask(self) -> np.ndarray:
        """Person mask, computed only if an effect asks for it."""
        return self.segment(self.live)


class Effect(ABC):
    name: str
    gesture: str  # a key of gestures.GESTURES

    @property
    @abstractmethod
    def active(self) -> bool:
        """False once the picture is back to the plain camera."""

    @property
    @abstractmethod
    def busy(self) -> bool:
        """True while an animation is running and triggers should be ignored."""

    @abstractmethod
    def trigger(self, shot: Shot, now: float) -> None:
        """The gesture was made. Called again to undo a lasting effect."""

    @abstractmethod
    def render(self, shot: Shot, now: float) -> np.ndarray:
        """The frame to send. Called for every frame while active."""


@dataclass(frozen=True)
class Transition:
    """One animated change between you and the empty room."""

    appearing: bool
    mask: np.ndarray  # you at the moment of the trigger
    before: np.ndarray  # picture being replaced, frozen at the trigger


class VanishEffect(Effect):
    """First trigger hides you, the next one brings you back."""

    duration: float

    def __init__(self) -> None:
        self._transition: Transition | None = None
        self._started = 0.0
        self._room: np.ndarray | None = None  # set from the first trigger until you are fully back
        self._hidden: np.ndarray | None = None  # what people see while you are gone

    @property
    def active(self) -> bool:
        return self._room is not None

    @property
    def busy(self) -> bool:
        return self._transition is not None

    def trigger(self, shot: Shot, now: float) -> None:
        appearing = self.active
        if not appearing:
            self._room = match_brightness(shot.room, shot.live, shot.mask)
        self._transition = Transition(appearing, shot.mask, self._hidden if appearing else shot.live.copy())
        self._started = now
        self.prepare(self._transition)

    def render(self, shot: Shot, now: float) -> np.ndarray:
        if self._transition is None:
            return self._hidden
        age = now - self._started
        if age < self.duration:
            return self.draw(shot, self._transition, self._room, age)
        appeared = self._transition.appearing
        self._transition = None
        if appeared:
            self._room = self._hidden = None
            return shot.live
        self._hidden = self.leave_behind(self._room)
        return self._hidden

    def prepare(self, transition: Transition) -> None:
        """Optional one-time setup when a transition starts."""

    def leave_behind(self, room: np.ndarray) -> np.ndarray:
        """Optional: the still picture shown while you are gone, such as the room with a log in it."""
        return room

    @abstractmethod
    def draw(self, shot: Shot, transition: Transition, room: np.ndarray, age: float) -> np.ndarray:
        """Return a new frame for `age` seconds into the transition; never modify the inputs."""
