"""Load a random UFPR low-resolution plate crop as a uint8 BGR image."""

import random
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


DEFAULT_FOLDER = Path(__file__).resolve().parent / "UFPR-SR-plates" / "1280_0960" / "brazilian"


@lru_cache(maxsize=8)
def _image_paths(folder: Path, training_only: bool = False) -> tuple[Path, ...]:
    training_tracks: set[Path] | None = None
    if training_only:
        split_file = folder.parent.parent / "split.txt"
        training_tracks = {
            (split_file.parent / relative_path).resolve()
            for line in split_file.read_text(encoding="utf-8").splitlines()
            for relative_path, _, split in [line.split(";", 2)]
            if split == "training"
        }
    paths = []
    for track in sorted(folder.glob("plate-" + "[0-9]" * 6)):
        if (track.is_dir() and int(track.name[6:]) <= 2869
                and (training_tracks is None or track.resolve() in training_tracks)):
            paths.extend(sorted(p for p in track.glob("lr-00[1-5].png") if p.is_file()))
    if not paths:
        raise FileNotFoundError(f"No matching low-resolution plate images in {folder}")
    return tuple(paths)



def random_plate_sample(
    folder: str | Path = DEFAULT_FOLDER, *, rng: random.Random | None = None,
    training_only: bool = False,
) -> tuple[np.ndarray, Path]:
    """Return a sampled LR plate crop and the path it came from.

    folder is the directory containing the plate-XXXXXX directories.
    Pass a seeded random.Random instance for repeatable draws. Set training_only
    to draw only from tracks labeled training in UFPR-SR-plates/split.txt.
    """
    paths = _image_paths(Path(folder).resolve(), training_only)
    path = (rng if rng is not None else random).choice(paths)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Could not decode image: {path}")
    return image, path


def random_plate_image(
    folder: str | Path = DEFAULT_FOLDER, *, rng: random.Random | None = None,
    training_only: bool = False,
) -> np.ndarray:
    """Sample an LR plate crop as a uint8 BGR image."""
    image, _ = random_plate_sample(folder, rng=rng, training_only=training_only)
    return image
