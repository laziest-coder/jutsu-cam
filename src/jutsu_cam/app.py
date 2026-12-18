"""The main loop: read a frame, let the stage change it, send it on."""

from __future__ import annotations

import select
import sys
import termios
import time
import tty
from collections import deque

import numpy as np

from jutsu_cam.camera import Source
from jutsu_cam.output import Preview, VirtualCamera, fit
from jutsu_cam.stage import Stage


class TerminalKeys:
    """Single key presses from the terminal, without waiting for Return."""

    def __enter__(self) -> TerminalKeys:
        self._saved = termios.tcgetattr(sys.stdin) if sys.stdin.isatty() else None
        if self._saved:
            tty.setcbreak(sys.stdin)
        return self

    def __exit__(self, *_: object) -> None:
        if self._saved:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._saved)

    def read(self) -> str:
        if self._saved and select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1)
        return ""


def run(
    source: Source,
    stage: Stage,
    camera: VirtualCamera | None,
    preview: Preview | None,
    size: tuple[int, int],
    fps: int,
    debug: bool = False,
) -> None:
    effect_keys = {str(number): effect for number, effect in enumerate(stage.effects, start=1)}
    triggers = "   ".join(f"{key}: {effect.name}" for key, effect in effect_keys.items())
    look_again = "   r: look at the room again" if stage.learns_room else ""
    print(f"{triggers}{look_again}   q: quit")
    status = notes = ""
    work_times: deque[float] = deque(maxlen=fps * 2)
    next_report = time.monotonic() + 2.0
    got_frame = False
    with TerminalKeys() as keys:
        while True:
            # A dim room can slow the camera down; repeating its last frame keeps animations smooth.
            frame = source.read(timeout=1.3 / fps if got_frame else 5.0)
            if frame is None:
                return
            got_frame = True
            started = time.monotonic()
            # Trim to the final shape first, so effects are placed in what others will see.
            output = stage.process(fit(frame, *size), started)
            if camera:
                camera.send(output)
            work_times.append(time.monotonic() - started)
            if preview:
                preview.send(output)

            if stage.status != status:
                status = stage.status
                print(f"[jutsu-cam] {status}", flush=True)
            if debug and stage.gesture_notes != notes:
                notes = stage.gesture_notes
                if notes:
                    print(f"[debug] {notes}", flush=True)
            if debug and started >= next_report:
                next_report = started + 2.0
                times = np.array(work_times) * 1000
                print(
                    f"[debug] ms per frame: median {np.median(times):.1f}, worst {times.max():.1f}",
                    flush=True,
                )

            for key in (keys.read(), preview.key() if preview else ""):
                if key in effect_keys:
                    stage.request(effect_keys[key])
                elif key == "v":
                    stage.request()
                elif key == "r":
                    stage.look_again()
                elif key == "q":
                    return
