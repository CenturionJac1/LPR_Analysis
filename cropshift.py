"""Shift selected plate frames in alternating directions."""

from collections.abc import Iterable, Sequence

import numpy as np

DEFAULT_SIGMA = 0.05


def crop_shift_frames(
    frames: Sequence[np.ndarray],
    frame_numbers: Iterable[int] = (),
    *,
    sigma: float = DEFAULT_SIGMA,
) -> list[np.ndarray]:
    """Return five frames with crop shift applied to 0, 1, or 2 of them.

    Args:
        frames: Five uint8 BGR images, ordered by frame number.
        frame_numbers: Which frames to shift, numbered 1 through 5.
        sigma: Fraction of the image width to shift.

    The lower-numbered selected frame shifts left; the higher-numbered one
    shifts right. Unselected frames are copied so callers can safely process
    the returned list without changing the clean control frames.
    """
    selected = set(frame_numbers)

    if len(frames) != 5:
        raise ValueError("crop_shift_frames takes only arrays with 5 frames")
    if len(selected) > 2:
        raise ValueError("Invalid selected, select 0-2 frames")
    if any(number not in range(1, 6) for number in selected):
        raise ValueError("Frame numbers must be between 1 and 5.")
    if not 0 <= sigma < 1:
        raise ValueError("Sigma must be between 0 and 1")

    output = []
    direction = 1

    for number, frame in enumerate(frames, start=1):
        result = frame.copy()

        if number in selected:
            width = frame.shape[1]
            shift = round(sigma * width)

            if shift > 0:
                direction *= -1

                if direction == 1:  # Shift right
                    result[:, shift:] = frame[:, :-shift]
                    result[:, :shift] = frame[:, :1]
                else:               # Shift left
                    result[:, :-shift] = frame[:, shift:]
                    result[:, -shift:] = frame[:, -1:]
        output.append(result)
    return output
