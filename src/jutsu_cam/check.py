"""`jutsu-cam --check`: proves each link from the webcam to the virtual camera."""

from __future__ import annotations

import time

import cv2
import numpy as np

from jutsu_cam.camera import (
    VIRTUAL_CAMERA_NAME,
    CameraError,
    Webcam,
    devices,
    ensure_permission,
    find_camera,
    system_effect_warnings,
)
from jutsu_cam.output import VirtualCamera

BARS = ((255, 255, 255), (0, 255, 255), (255, 255, 0), (0, 255, 0), (255, 0, 255), (0, 0, 255), (255, 0, 0))


def color_bars(width: int, height: int) -> np.ndarray:
    row = np.array(BARS, np.uint8)[np.arange(width) * len(BARS) // width]
    return np.broadcast_to(row, (height, width, 3)).copy()


def same_bars(frame: np.ndarray, tolerance: int = 60) -> bool:
    """Compares the middle of each bar; video color conversion shifts the values a little."""
    width = frame.shape[1]
    middles = [(2 * i + 1) * width // (2 * len(BARS)) for i in range(len(BARS))]
    seen = frame[frame.shape[0] // 2, middles].astype(int)
    return bool(np.abs(seen - np.array(BARS)).max() <= tolerance)


def run_check(camera_name: str | None, width: int, height: int, fps: int) -> bool:
    ensure_permission()
    print("ok    camera permission")
    names = [str(device.localizedName()) for device in devices()]

    webcam = Webcam(find_camera(camera_name, names), width, height, fps)
    try:
        webcam.read(5.0)
        started, count = time.monotonic(), 0
        while time.monotonic() - started < 2.0:
            frame = webcam.read(1.0)
            count += 1
    finally:
        webcam.close()
    size_ok = frame.shape[:2] == (height, width)
    print(
        f"{'ok   ' if size_ok else 'WARN '} webcam: {frame.shape[1]}x{frame.shape[0]} at {count / 2:.0f} fps"
    )

    output_ok = _check_output(names, width, height, fps)
    print(f"{'ok   ' if output_ok else 'FAIL '} test picture came back through {VIRTUAL_CAMERA_NAME}")
    for warning in system_effect_warnings():
        print(f"WARN  {warning}")
    return output_ok


def _check_output(names: list[str], width: int, height: int, fps: int) -> bool:
    if VIRTUAL_CAMERA_NAME not in names:
        raise CameraError(f"{VIRTUAL_CAMERA_NAME} is not installed.")
    bars = color_bars(width, height)
    output = VirtualCamera(width, height, fps)
    reader = cv2.VideoCapture(names.index(VIRTUAL_CAMERA_NAME), cv2.CAP_AVFOUNDATION)
    try:
        for _ in range(fps * 4):
            output.send(bars)
            ok, frame = reader.read()
            if ok and same_bars(frame):
                return True
            time.sleep(1 / fps)
        return False
    finally:
        reader.release()
        output.close()
