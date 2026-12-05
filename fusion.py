"""
Author: Jacob Fowles and Araum Karimi
This file contains multi-image fusion methods
"""

import numpy as np


def fuse_plate_frames(frames):
    """Fuse five aligned, same-size uint8 plate crops into one image."""

    #Remove the 2 lower lines if you are working with tracks of more or less than 5 images
    if len(frames) != 5:
        raise ValueError("Expected five frames from one plate track.")

    stack = np.stack(frames, axis=0)
    return np.median(stack, axis=0).astype(np.uint8)