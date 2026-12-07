"""Align and fuse five in-memory plate frames after selected manipulation.

Authors: Jacob Fowles and Araum Karimi.

The input is a list of five uint8 BGR frames.
``align_frames`` returns BGR frames; both fusion functions return a uint8 RGB
image for ``check_plate.check_plate``.
"""

from collections.abc import Sequence

import cv2
import numpy as np


def _validate_frames(frames: Sequence[np.ndarray]) -> None:
    if len(frames) != 5:
        raise ValueError("A track must contain exactly five frames")

    for number, frame in enumerate(frames, start=1):
        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.shape[0] == 0
            or frame.shape[1] == 0
        ):
            raise ValueError(
                f"Frame {number} must be a nonempty uint8 BGR image with three channels"
            )


def align_frames(frames: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Align five BGR crops to frame 1 using affine image registration.

    Each crop is first resized to frame 1's dimensions. OpenCV's enhanced
    correlation coefficient (ECC) method then estimates a small affine warp
    from the crop to frame 1. The input frames are not modified.
    """
    _validate_frames(frames)

    height, width = frames[0].shape[:2]
    reference_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    aligned = [frames[0].copy()]
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)

    for number, frame in enumerate(frames[1:], start=2):
        resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            _, warp = cv2.findTransformECC(
                reference_gray,
                gray,
                warp,
                cv2.MOTION_AFFINE,
                criteria,
                None,
                5,
            )
        except cv2.error as exc:
            raise RuntimeError(f"Could not align frame {number} to frame 1") from exc

        aligned.append(
            cv2.warpAffine(
                resized,
                warp,
                (width, height),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
        )

    return aligned


def fuse_frames(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Take the pixel median of five aligned BGR frames and return RGB."""
    _validate_frames(frames)

    height, width = frames[0].shape[:2]
    resized = [
        cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
        for frame in frames
    ]
    fused_bgr = np.median(np.stack(resized, axis=0), axis=0).astype(np.uint8)
    return cv2.cvtColor(fused_bgr, cv2.COLOR_BGR2RGB)


def fuse_frames_mean(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Take the pixel mean of five aligned BGR frames and return RGB."""
    _validate_frames(frames)

    height, width = frames[0].shape[:2]
    resized = [
        cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
        for frame in frames
    ]
    fused_bgr = np.rint(np.mean(resized, axis=0)).astype(np.uint8)
    return cv2.cvtColor(fused_bgr, cv2.COLOR_BGR2RGB)
