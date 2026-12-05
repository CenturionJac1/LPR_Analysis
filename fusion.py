"""
Author: Jacob Fowles and Araum Karimi
This file contains multi-image fusion methods
"""

from pathlib import Path
import cv2
import numpy as np


def fuse_frames(track_dir, frame_type):
    """Fuse five aligned, same-size uint8 plate crops into one image."""

    image_paths = [track_dir / f"{frame_type}-{i:03d}.png" for i in range(1, 6)]

    frames = []
    for path in image_paths:
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Could not read image: {path}")
        frames.append(frame)

    #Take the height, width of the first frame
    height, width = frames[0].shape[:2]

    #Resize all frames to that height and width
    resized_frames = []
    for frame in frames:
        resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
        resized_frames.append(resized)

    #put all frames on a stack
    stack = np.stack(resized_frames, axis=0)

    #fuse and return
    fused = np.median(stack, axis=0).astype(np.uint8)
    return cv2.cvtColor(fused, cv2.COLOR_BGR2RGB)