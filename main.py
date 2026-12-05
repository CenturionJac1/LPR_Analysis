from pathlib import Path
from check_plate import check_plate_path, check_plate
from fusion import fuse_frames


# check_plate.py and UFPR-SR-plates are both in the repository root.
repo_root = Path(__file__).resolve().parent

# DIRECTORY PATH FOR ONE SET OF PLATE IMAGES (5 images)
track_dir = (
    repo_root
    / "UFPR-SR-plates"
    / "1920_1080"
    / "brazilian"
    / "plate-000002"
)


# check_plate_path(track_dir, "hr")

fused_image = fuse_frames(track_dir, "hr")
check_plate(fused_image)