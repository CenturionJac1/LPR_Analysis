"""Apply controlled Gaussian blur to selected frames of a five-image track.

Frame numbers are 1-based, matching the names hr-001.png through hr-005.png
(or their lr equivalents). Blur the frames before passing them to image fusion
or per-frame OCR. The input images are never modified in place.
"""

from collections.abc import Iterable, Sequence

import cv2
import numpy as np


# Stronger default than the original 5x5, sigma=1.5 pilot blur.
DEFAULT_KERNEL_SIZE = 9
DEFAULT_SIGMA = 3.0


def blur_frames(
    frames: Sequence[np.ndarray],
    frame_numbers: Iterable[int] = (),
    *,
    kernel_size: int = DEFAULT_KERNEL_SIZE,
    sigma: float = DEFAULT_SIGMA,
) -> list[np.ndarray]:
    """Return five frames with Gaussian blur applied to 0, 1, or 2 of them.

    Args:
        frames: Five uint8 BGR images, ordered by frame number.
        frame_numbers: Which frames to blur, numbered 1 through 5.
        kernel_size: Width and height of the Gaussian kernel; positive and odd.
        sigma: Gaussian standard deviation in pixels; must be positive.

    Unselected frames are copied so callers can safely process the returned
    list without changing the clean control frames.
    """
    if len(frames) != 5:
        raise ValueError("A track must contain exactly five frames")

    selected = tuple(frame_numbers)
    if len(selected) > 2 or len(set(selected)) != len(selected):
        raise ValueError("Select zero, one, or two distinct frame numbers")
    if any(type(number) is not int or number not in range(1, 6) for number in selected):
        raise ValueError("Frame numbers must be integers from 1 through 5")
    if type(kernel_size) is not int or kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be a positive finite number")

    result = []
    for number, frame in enumerate(frames, start=1):
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Frame {number} must be a uint8 BGR image with three channels")
        if number in selected:
            result.append(cv2.GaussianBlur(frame, (kernel_size, kernel_size), sigmaX=sigma))
        else:
            result.append(frame.copy())
    return result
