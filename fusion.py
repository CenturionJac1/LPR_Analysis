"""Fuse five in-memory plate frames after selected frames have been blurred.

Authors: Jacob Fowles and Araum Karimi.

The input is the uint8 BGR frame list returned by ``blur.blur_frames``. The
output is a uint8 RGB image for ``check_plate.check_plate``.
"""

from collections.abc import Sequence

import cv2
import numpy as np


def fuse_frames(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Resize five BGR frames to the first frame, then take their pixel median.

    Resizing makes the arrays the same size; it does not align characters that
    appear at different positions within the crops.
    """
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

    height, width = frames[0].shape[:2]
    resized = [
        cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
        for frame in frames
    ]
    fused_bgr = np.median(np.stack(resized, axis=0), axis=0).astype(np.uint8)
    return cv2.cvtColor(fused_bgr, cv2.COLOR_BGR2RGB)
