"""Command line entry point."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from jutsu_cam.app import run
from jutsu_cam.background import Background, BackgroundError, load_picture
from jutsu_cam.camera import (
    CameraError,
    Clip,
    Source,
    Webcam,
    devices,
    ensure_permission,
    find_camera,
    system_effect_warnings,
)
from jutsu_cam.check import run_check
from jutsu_cam.effects import EFFECTS
from jutsu_cam.output import OutputError, Preview, VirtualCamera, fit
from jutsu_cam.stage import Stage
from jutsu_cam.vision import VisionEngine


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="jutsu-cam",
        description="Gesture-triggered webcam effects. In Zoom, choose 'OBS Virtual Camera' as your camera.",
    )
    parser.add_argument("--effect", choices=list(EFFECTS), action="append", help="default: all of them")
    parser.add_argument(
        "--background",
        type=Path,
        metavar="IMAGE",
        help="picture to show while you are hidden (default: the room behind you, seen by the camera)",
    )
    parser.add_argument("--camera", help="part of the webcam's name (default: the built-in camera)")
    parser.add_argument("--size", type=_size, default=(1920, 1080), help="default: 1920x1080")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--preview", action="store_true", help="also show the result in a window")
    parser.add_argument("--no-output", action="store_true", help="do not touch the virtual camera")
    parser.add_argument("--source", metavar="VIDEO", help="use a video file instead of the webcam")
    parser.add_argument("--debug", action="store_true", help="print frame times and gesture readings")
    parser.add_argument("--check", action="store_true", help="test the camera and virtual camera, then exit")
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    width, height = args.size
    closers = []
    try:
        if args.check:
            return 0 if run_check(args.camera, width, height, args.fps) else 1
        effects = [EFFECTS[name]() for name in dict.fromkeys(args.effect or EFFECTS)]
        room = Background(fit(load_picture(args.background), width, height)) if args.background else None
        stage = Stage(VisionEngine(), effects, room)
        source = _open_source(args, width, height)
        closers.append(source)
        camera = None if args.no_output else VirtualCamera(width, height, args.fps)
        preview = Preview() if args.preview else None
        closers += [each for each in (camera, preview) if each]
        run(source, stage, camera, preview, args.size, args.fps, args.debug)
        return 0
    except KeyboardInterrupt:
        return 0
    except (BackgroundError, CameraError, OutputError) as error:
        print(f"jutsu-cam: {error}", file=sys.stderr)
        return 1
    finally:
        for each in reversed(closers):
            each.close()


def _open_source(args: argparse.Namespace, width: int, height: int) -> Source:
    if args.source:
        return Clip(args.source, args.fps)
    ensure_permission()
    for warning in system_effect_warnings():
        print(f"[jutsu-cam] warning: {warning}. Change it from the green camera icon in the menu bar.")
    names = [str(device.localizedName()) for device in devices()]
    index = find_camera(args.camera, names)
    print(f"[jutsu-cam] using {names[index]}")
    return Webcam(index, width, height, args.fps)


def _size(text: str) -> tuple[int, int]:
    match = re.fullmatch(r"(\d+)x(\d+)", text)
    if not match:
        raise argparse.ArgumentTypeError("use WIDTHxHEIGHT, for example 1280x720")
    return int(match[1]), int(match[2])
