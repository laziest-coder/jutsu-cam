"""Where finished frames go: the virtual camera, and optionally a preview window."""

from __future__ import annotations

import cv2
import numpy as np
import pyvirtualcam

PREVIEW_TITLE = "Jutsu Cam preview"


class OutputError(RuntimeError):
    """The virtual camera cannot be used; the message says what to do about it."""


class VirtualCamera:
    def __init__(self, width: int, height: int, fps: int):
        try:
            self._camera = pyvirtualcam.Camera(width, height, fps, fmt=pyvirtualcam.PixelFormat.BGR)
        except RuntimeError as error:
            raise OutputError(
                "Could not open the OBS Virtual Camera. Open OBS once, press Start Virtual Camera, approve "
                f"the camera extension if asked, then stop it and quit OBS. Details: {error}"
            ) from error

    def send(self, frame: np.ndarray) -> None:
        self._camera.send(np.ascontiguousarray(frame))

    def close(self) -> None:
        self._camera.close()


class Preview:
    """Mirrored, like the view of yourself in a call. The virtual camera itself is not mirrored."""

    def send(self, frame: np.ndarray) -> None:
        small = cv2.resize(frame, (960, 960 * frame.shape[0] // frame.shape[1]), interpolation=cv2.INTER_AREA)
        cv2.imshow(PREVIEW_TITLE, cv2.flip(small, 1))

    def key(self) -> str:
        code = cv2.waitKey(1)
        return chr(code & 0xFF) if code >= 0 else ""

    def close(self) -> None:
        cv2.destroyAllWindows()


def fit(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Scale to fill the output, trimming the longer side instead of stretching."""
    rows, columns = frame.shape[:2]
    if (columns, rows) == (width, height):
        return frame
    scale = max(width / columns, height / rows)
    crop_w, crop_h = min(columns, round(width / scale)), min(rows, round(height / scale))
    x, y = (columns - crop_w) // 2, (rows - crop_h) // 2
    crop = frame[y : y + crop_h, x : x + crop_w]
    return cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
