# Basic starter code to test a single set of five images from the UFPR-SR-plates dataset.
# Expected directory layout:
# LPR_Analysis/
# ├── check_plate.py
# └── UFPR-SR-plates/
#
# One-time setup (run from the LPR_Analysis directory):
#   python3 -m venv .venv
#   ./.venv/bin/python -m pip install "fast-plate-ocr[onnx]"
#
# Run the script (also from LPR_Analysis):
#   ./.venv/bin/python check_plate.py
#
# The model downloads automatically on the first run, so internet access is
# needed then. To test another track, edit track_dir below. Change frame_type
# between "hr" and "lr" to test the five high- or low-resolution images.
#
# Use the .venv Python for both installation and running the script; installing
# with another Python (such as Conda's base Python) will not install the module
# in this environment.


from pathlib import Path
from fast_plate_ocr import LicensePlateRecognizer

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

# CHANGE TO "lr" TO TEST THE FIVE LOW-RESOLUTION IMAGES
frame_type = "hr"
image_paths = [track_dir / f"{frame_type}-{i:03d}.png" for i in range(1, 6)]

for path in image_paths:
    if not path.is_file():
        raise FileNotFoundError(f"Could not find: {path}")

ocr = LicensePlateRecognizer("cct-s-v2-global-model", device="cpu")
predictions = ocr.run(
    [str(path) for path in image_paths],
    return_confidence=True,
)

for path, prediction in zip(image_paths, predictions):
    character_scores = prediction.char_probs[: len(prediction.plate)]

    print(f"\n{path.name}")
    print(f"  Predicted plate: {prediction.plate}")
    print(
        "  Character scores:",
        [(char, round(float(score), 3))
         for char, score in zip(prediction.plate, character_scores)],
    )
