"""Load a random UFPR low-resolution plate crop as a uint8 BGR image."""

import random
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


DEFAULT_FOLDER = Path(__file__).resolve().parent / "ufpr-sr-plates" / "1080_0960" / "brazillian"


@lru_cache(maxsize=8)
def _image_paths(folder: Path) -> tuple[Path, ...]:
    paths = []
    for track in sorted(folder.glob("plate-" + "[0-9]" * 6)):
        if track.is_dir() and int(track.name[6:]) <= 2869:
            paths.extend(sorted(p for p in track.glob("lr-00[1-5].png") if p.is_file()))
    if not paths:
        raise FileNotFoundError(f"No matching low-resolution plate images in {folder}")
    return tuple(paths)



def random_plate_image(
    folder: str | Path = DEFAULT_FOLDER, *, rng: random.Random | None = None
) -> np.ndarray:
    """Sample uniformly from existing lr-001.png through lr-005.png files.

    folder is the directory containing the plate-XXXXXX directories.
    Pass a seeded random.Random instance for repeatable draws.
    """
    paths = _image_paths(Path(folder).resolve())
    path = (rng if rng is not None else random).choice(paths)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Could not decode image: {path}")
    return image