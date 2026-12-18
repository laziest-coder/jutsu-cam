"""Person masks and hand joints from Apple's Vision framework."""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np
import objc
import Quartz
import Vision

# Wrist, then thumb, index, middle, ring and little finger from base to tip.
JOINT_NAMES = (
    "VNHLKWRI",
    "VNHLKTCMC", "VNHLKTMP", "VNHLKTIP", "VNHLKTTIP",
    "VNHLKIMCP", "VNHLKIPIP", "VNHLKIDIP", "VNHLKITIP",
    "VNHLKMMCP", "VNHLKMPIP", "VNHLKMDIP", "VNHLKMTIP",
    "VNHLKRMCP", "VNHLKRPIP", "VNHLKRDIP", "VNHLKRTIP",
    "VNHLKPMCP", "VNHLKPPIP", "VNHLKPDIP", "VNHLKPTIP",
)  # fmt: skip


LIKELY = 0.75  # mask value where a person is likely but not certain
FACES_EVERY = 0.15  # seconds; faces move little between frames, and looking takes time
NEAR_FACE = 0.12  # faces shorter than this share of the frame may be posters, or far away


@dataclass(frozen=True)
class Hand:
    points: np.ndarray  # (21, 2) pixels, origin at the top left
    confidence: np.ndarray  # (21,) from 0 to 1


class VisionEngine:
    def __init__(self, max_hands: int = 2):
        self._buffers = {}
        self._hand_request = Vision.VNDetectHumanHandPoseRequest.alloc().init()
        self._hand_request.setMaximumHandCount_(max_hands)
        self._person_request = Vision.VNGeneratePersonSegmentationRequest.alloc().initWithCompletionHandler_(
            None
        )
        self._person_request.setQualityLevel_(Vision.VNGeneratePersonSegmentationRequestQualityLevelBalanced)
        self._person_request.setOutputPixelFormat_(Quartz.kCVPixelFormatType_OneComponent8)
        self._face_request = Vision.VNDetectFaceRectanglesRequest.alloc().init()
        self._faces_seen: tuple[float, tuple[int, ...], list] = (float("-inf"), (), [])
        self.person_mask(np.zeros((90, 160, 3), np.uint8))  # loads the models now, not mid-call

    def hands(self, frame: np.ndarray) -> list[Hand]:
        height, width = frame.shape[:2]
        found = []
        with objc.autorelease_pool():
            for observation in self._perform(self._hand_request, frame):
                joints, error = observation.recognizedPointsForGroupKey_error_(
                    Vision.VNRecognizedPointGroupKeyAll, None
                )
                if joints is None:
                    raise RuntimeError(f"Vision could not read hand joints: {error}")
                points = np.zeros((21, 2), np.float32)
                confidence = np.zeros(21, np.float32)
                for index, name in enumerate(JOINT_NAMES):
                    joint = joints.get(name)
                    if joint is None:
                        continue
                    points[index] = joint.x() * width, (1.0 - joint.y()) * height
                    confidence[index] = joint.confidence()
                found.append(Hand(points, confidence))
        return found

    def person_mask(self, frame: np.ndarray) -> np.ndarray:
        """Float mask the size of the frame, 1 where a person is.

        Now and then the mask misses someone. A face it does not cover gives that away, and then a
        rough outline of a head and shoulders stands in, so nobody is mistaken for furniture.
        """
        mask = self._silhouette(frame)
        for x, y, width, height in self._faces(frame):
            inside = mask[max(0, y) : y + height, max(0, x) : x + width]
            if height >= NEAR_FACE * frame.shape[0] and inside.size and inside.mean() < 0.5:
                _draw_bust(mask, x + width // 2, y + height // 2, height)
        return mask

    def _silhouette(self, frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        with objc.autorelease_pool():
            results = self._perform(self._person_request, frame)
            if not results:
                return np.zeros((height, width), np.float32)
            small = _gray_buffer_to_array(results[0].pixelBuffer())
        mask = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
        return mask.astype(np.float32) / 255.0

    def _faces(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Left, top, width and height of each face, from eyebrows to chin."""
        looked_at, shape, faces = self._faces_seen
        if shape == frame.shape and time.monotonic() - looked_at < FACES_EVERY:
            return faces
        rows, columns = frame.shape[:2]
        faces = []
        with objc.autorelease_pool():
            for observation in self._perform(self._face_request, frame):
                box = observation.boundingBox()
                left, width = box.origin.x * columns, box.size.width * columns
                top, height = (1 - box.origin.y - box.size.height) * rows, box.size.height * rows
                faces.append((round(left), round(top), round(width), round(height)))
        self._faces_seen = (time.monotonic(), frame.shape, faces)
        return faces

    def _perform(self, request, frame: np.ndarray):
        # An options dict, even an empty one, raises "key does not exist" through pyobjc.
        handler = Vision.VNImageRequestHandler.alloc().initWithCVPixelBuffer_options_(
            self._upload(frame), None
        )
        ok, error = handler.performRequests_error_([request], None)
        if not ok:
            raise RuntimeError(f"Vision request failed: {error}")
        return list(request.results() or [])

    def _upload(self, frame: np.ndarray):
        """Copy a BGR frame into a reusable pixel buffer; requests are synchronous, so reuse is safe."""
        height, width = frame.shape[:2]
        buffer = self._buffers.get((width, height))
        if buffer is None:
            status, buffer = Quartz.CVPixelBufferCreate(
                None,
                width,
                height,
                Quartz.kCVPixelFormatType_32BGRA,
                {Quartz.kCVPixelBufferIOSurfacePropertiesKey: {}},
                None,
            )
            if status != 0:
                raise RuntimeError(f"Could not create a {width}x{height} pixel buffer (error {status})")
            self._buffers[(width, height)] = buffer
        Quartz.CVPixelBufferLockBaseAddress(buffer, 0)
        try:
            stride = Quartz.CVPixelBufferGetBytesPerRow(buffer)
            raw = Quartz.CVPixelBufferGetBaseAddress(buffer).as_buffer(stride * height)
            rows = np.frombuffer(raw, np.uint8).reshape(height, stride)
            cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA, dst=rows[:, : width * 4].reshape(height, width, 4))
        finally:
            Quartz.CVPixelBufferUnlockBaseAddress(buffer, 0)
        return buffer


def _draw_bust(mask: np.ndarray, x: int, y: int, face: int) -> None:
    """Fill in a head and shoulders around the middle of a face, down to the bottom edge.

    The outline is wide, to leave nobody's edges behind, so it also takes in some of the room. Only
    the middle of it counts as surely a person.
    """
    bust = np.zeros_like(mask)
    shoulders = y + round(0.7 * face)
    for size, sure in ((1.0, LIKELY), (0.5, 1.0)):

        def part(length: float, scale: float = size) -> int:
            return round(length * face * scale)

        cv2.ellipse(bust, (x, y - round(0.15 * face)), (part(0.85), part(1.1)), 0, 0, 360, sure, -1)
        cv2.rectangle(bust, (x - part(0.5), y), (x + part(0.5), shoulders + face), sure, -1)
        top = shoulders + round(0.5 * face)
        cv2.ellipse(bust, (x, top), (part(1.7), part(0.5)), 0, 180, 360, sure, -1)
        cv2.rectangle(bust, (x - part(1.7), top), (x + part(1.7), mask.shape[0]), sure, -1)
    np.maximum(mask, bust, out=mask)


def _gray_buffer_to_array(buffer) -> np.ndarray:
    Quartz.CVPixelBufferLockBaseAddress(buffer, Quartz.kCVPixelBufferLock_ReadOnly)
    try:
        height = Quartz.CVPixelBufferGetHeight(buffer)
        width = Quartz.CVPixelBufferGetWidth(buffer)
        stride = Quartz.CVPixelBufferGetBytesPerRow(buffer)
        raw = Quartz.CVPixelBufferGetBaseAddress(buffer).as_buffer(stride * height)
        return np.frombuffer(raw, np.uint8).reshape(height, stride)[:, :width].copy()
    finally:
        Quartz.CVPixelBufferUnlockBaseAddress(buffer, Quartz.kCVPixelBufferLock_ReadOnly)
