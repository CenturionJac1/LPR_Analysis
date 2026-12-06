"""Save before-and-after images for the blur used by the experiment.

From the repository root, run:
    ./.venv/bin/python blur_testing/test_blur.py

By default this previews HR frame 2 of plate-000002. The PNGs are written to
blur_testing/. Use --track-dir, --frame-type, or --frame-number to inspect
another frame. The comparison image is enlarged with nearest-neighbor scaling
for viewing; the separate before and after PNGs contain the original pixels.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

BLUR_TESTING_DIR = Path(__file__).resolve().parent
REPO_ROOT = BLUR_TESTING_DIR.parent
sys.path.insert(0, str(REPO_ROOT))

from blur import DEFAULT_KERNEL_SIZE, DEFAULT_SIGMA, blur_frames


DEFAULT_TRACK = (
    REPO_ROOT / "UFPR-SR-plates" / "1920_1080" / "brazilian" / "plate-000002"
)


def comparison_image(before: np.ndarray, after: np.ndarray, scale: int, label: str) -> np.ndarray:
    """Put enlarged copies side by side without adding display blur."""
    enlarged_before = cv2.resize(
        before, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST
    )
    enlarged_after = cv2.resize(
        after, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST
    )
    height, width = enlarged_before.shape[:2]
    margin, title_height = 16, 44
    canvas = np.full((title_height + height + margin, 2 * width + 3 * margin, 3), 245, dtype=np.uint8)
    canvas[title_height : title_height + height, margin : margin + width] = enlarged_before
    canvas[
        title_height : title_height + height,
        2 * margin + width : 2 * margin + 2 * width,
    ] = enlarged_after
    cv2.putText(canvas, "BEFORE", (margin, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (25, 25, 25), 2)
    cv2.putText(
        canvas,
        label,
        (2 * margin + width, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (25, 25, 25),
        2,
    )
    return canvas


def save_png(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write image: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track-dir", type=Path, default=DEFAULT_TRACK)
    parser.add_argument("--frame-type", choices=("hr", "lr"), default="hr")
    parser.add_argument("--frame-number", type=int, choices=range(1, 6), default=2)
    parser.add_argument("--kernel-size", type=int, default=DEFAULT_KERNEL_SIZE)
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA)
    parser.add_argument("--output-dir", type=Path, default=BLUR_TESTING_DIR)
    args = parser.parse_args()

    frames = []
    for number in range(1, 6):
        path = args.track_dir / f"{args.frame_type}-{number:03d}.png"
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        frames.append(frame)

    before = frames[args.frame_number - 1]
    after = blur_frames(
        frames,
        (args.frame_number,),
        kernel_size=args.kernel_size,
        sigma=args.sigma,
    )[args.frame_number - 1]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sigma_label = f"{args.sigma:g}".replace(".", "p")
    stem = (
        f"{args.track_dir.name}_{args.frame_type}-{args.frame_number:03d}"
        f"_k{args.kernel_size}_s{sigma_label}"
    )
    before_path = args.output_dir / f"{stem}_before.png"
    after_path = args.output_dir / f"{stem}_after.png"
    comparison_path = args.output_dir / f"{stem}_comparison.png"
    save_png(before_path, before)
    save_png(after_path, after)
    label = f"AFTER (Gaussian {args.kernel_size}x{args.kernel_size}, sigma={args.sigma:g})"
    save_png(comparison_path, comparison_image(before, after, scale=6, label=label))

    print(f"Before: {before_path}")
    print(f"After: {after_path}")
    print(f"Side-by-side: {comparison_path}")


if __name__ == "__main__":
    main()
