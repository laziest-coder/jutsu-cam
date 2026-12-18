"""Frame sources: the webcam, or a video file for testing."""

from __future__ import annotations

import os
import threading
import time
from typing import Protocol

# We ask for permission ourselves; OpenCV's own request gives up before you can answer it.
os.environ.setdefault("OPENCV_AVFOUNDATION_SKIP_AUTH", "1")

import AVFoundation  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402

VIRTUAL_CAMERA_NAME = "OBS Virtual Camera"
AUTHORIZED, UNDETERMINED = 3, 0


class CameraError(RuntimeError):
    """The camera cannot be used; the message says what to do about it."""


class Source(Protocol):
    def read(self, timeout: float) -> np.ndarray | None:
        """The next frame to show, or None when the source has ended."""

    def close(self) -> None: ...


def devices() -> list:
    """Cameras in the order OpenCV numbers them, which is not the order macOS lists them."""
    device = AVFoundation.AVCaptureDevice
    found = [
        *device.devicesWithMediaType_(AVFoundation.AVMediaTypeVideo),
        *device.devicesWithMediaType_(AVFoundation.AVMediaTypeMuxed),
    ]
    return sorted(found, key=lambda each: str(each.uniqueID()))


def find_camera(wanted: str | None, names: list[str]) -> int:
    """Index of the camera whose name contains `wanted`, or of the built-in or first real one."""
    real = [(index, name) for index, name in enumerate(names) if name != VIRTUAL_CAMERA_NAME]
    if wanted is None:
        real.sort(key=lambda item: "macbook" not in item[1].lower() and "facetime" not in item[1].lower())
        matches = real
    else:
        matches = [item for item in real if wanted.lower() in item[1].lower()]
    if not matches:
        raise CameraError(
            f"No camera matches {wanted!r}. Available: {', '.join(n for _, n in real) or 'none'}"
        )
    return matches[0][0]


def ensure_permission(timeout: float = 60.0) -> None:
    device = AVFoundation.AVCaptureDevice
    if device.authorizationStatusForMediaType_(AVFoundation.AVMediaTypeVideo) == UNDETERMINED:
        answered = threading.Event()

        def on_answer(_granted: bool) -> None:
            answered.set()

        device.requestAccessForMediaType_completionHandler_(AVFoundation.AVMediaTypeVideo, on_answer)
        answered.wait(timeout)
    if device.authorizationStatusForMediaType_(AVFoundation.AVMediaTypeVideo) != AUTHORIZED:
        raise CameraError(
            "macOS is not allowing this terminal app to use the camera. Turn it on in System Settings > "
            "Privacy & Security > Camera, then start again. If your terminal is not listed there, run this "
            "from Terminal.app."
        )


def system_effect_warnings() -> list[str]:
    """macOS video effects that would spoil the picture."""
    device = AVFoundation.AVCaptureDevice
    warnings = []
    if device.reactionEffectGesturesEnabled():
        warnings.append("Reactions gestures are on, so a V sign also releases balloons")
    if device.isCenterStageEnabled():
        warnings.append("Center Stage is on, so the picture will not line up with the empty room")
    if device.isPortraitEffectEnabled():
        warnings.append("Portrait blur is on, so the empty room will not match")
    if device.isStudioLightEnabled():
        warnings.append("Studio Light is on, so the empty room will not match")
    return warnings


class Webcam:
    """Reads in the background and hands out only the newest frame, so delay never builds up."""

    def __init__(self, index: int, width: int, height: int, fps: int):
        self._capture = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if not self._capture.isOpened():
            raise CameraError("The camera did not open. Check that no other app has locked it.")
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._capture.set(cv2.CAP_PROP_FPS, fps)
        self._fresh = threading.Condition()
        self._frame: np.ndarray | None = None
        self._unread = False
        self._running = True
        self._thread = threading.Thread(target=self._pump, name="webcam", daemon=True)
        self._thread.start()

    def read(self, timeout: float) -> np.ndarray:
        """The newest frame. Waits for an unseen one, but repeats the last rather than stall."""
        with self._fresh:
            self._fresh.wait_for(lambda: self._unread or not self._running, timeout)
            self._unread = False
            if not self._running or self._frame is None:
                raise CameraError("The camera stopped sending pictures.")
            return self._frame

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=2.0)
        self._capture.release()

    def _pump(self) -> None:
        last_good = time.monotonic()
        while self._running:
            ok, frame = self._capture.read()
            if ok:
                last_good = time.monotonic()
            elif time.monotonic() - last_good > 3.0:
                break
            else:
                time.sleep(0.01)
                continue
            with self._fresh:
                self._frame, self._unread = frame, True
                self._fresh.notify()
        with self._fresh:
            self._running = False
            self._fresh.notify()


class Clip:
    """Plays a video file once, at its own speed."""

    def __init__(self, path: str, fps: float):
        self._capture = cv2.VideoCapture(path)
        if not self._capture.isOpened():
            raise CameraError(f"Could not open the video {path}")
        self._interval = 1.0 / (self._capture.get(cv2.CAP_PROP_FPS) or fps)
        self._due = time.monotonic()

    def read(self, timeout: float) -> np.ndarray | None:
        time.sleep(max(0.0, self._due - time.monotonic()))
        self._due = max(self._due + self._interval, time.monotonic())
        ok, frame = self._capture.read()
        return frame if ok else None

    def close(self) -> None:
        self._capture.release()
