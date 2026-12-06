"""Save visual previews of the same alignment, blur, and fusion used in a batch.

From the repository root, run:
    ./.venv/bin/python fusion_testing/test_fusion.py

By default, use the five HR crops from plate-000002, blur frame 2 for the
one-frame condition, and blur frames 2 and 4 for the two-frame condition.
The three fused PNGs are saved at frame 1's native resolution. The comparison
PNG enlarges each panel with nearest-neighbor scaling only for viewing.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

FUSION_TESTING_DIR = Path(__file__).resolve().parent
REPO_ROOT = FUSION_TESTING_DIR.parent
sys.path.insert(0, str(REPO_ROOT))

from blur import DEFAULT_KERNEL_SIZE, DEFAULT_SIGMA, blur_frames
from fusion import align_frames, fuse_frames


DEFAULT_TRACK = (
    REPO_ROOT / "UFPR-SR-plates" / "1920_1080" / "brazilian" / "plate-000002"
)


def comparison_image(
    conditions: list[tuple[tuple[int, ...], list[np.ndarray], np.ndarray]],
    scale: int,
) -> np.ndarray:
    """Show the five aligned inputs and fused output for each blur condition."""
    height, width = conditions[0][1][0].shape[:2]
    panel_width, panel_height = width * scale, height * scale
    margin, label_height, row_label_width = 16, 36, 145
    canvas = np.full(
        (
            margin + 3 * (label_height + panel_height + margin),
            row_label_width + 6 * (panel_width + margin) + margin,
            3,
        ),
        245,
        dtype=np.uint8,
    )
    ink = (35, 35, 35)

    for row, (blurred_numbers, frames, fused) in enumerate(conditions):
        top = margin + row * (label_height + panel_height + margin)
        cv2.putText(
            canvas, f"{len(blurred_numbers)} blurred", (margin, top + label_height + 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, ink, 2,
        )
        for column, panel in enumerate([*frames, fused]):
            left = row_label_width + margin + column * (panel_width + margin)
            label = (
                "FUSED" if column == 5 else
                f"FRAME {column + 1}" + (" BLURRED" if column + 1 in blurred_numbers else "")
            )
            cv2.putText(
                canvas, label, (left, top + 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, ink, 1, cv2.LINE_AA,
            )
            enlarged = cv2.resize(
                panel, (panel_width, panel_height), interpolation=cv2.INTER_NEAREST
            )
            canvas[
                top + label_height : top + label_height + panel_height,
                left : left + panel_width,
            ] = enlarged
            if column < 5 and column + 1 in blurred_numbers:
                cv2.rectangle(
                    canvas,
                    (left - 2, top + label_height - 2),
                    (left + panel_width + 1, top + label_height + panel_height + 1),
                    (0, 120, 255),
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
    parser.add_argument(
        "--blur-frames", type=int, nargs=2, choices=range(1, 6),
        default=(2, 4), metavar=("FIRST", "SECOND"),
        help="First frame is blurred in the 1-frame preview; both are blurred in the 2-frame preview",
    )
    parser.add_argument("--kernel-size", type=int, default=DEFAULT_KERNEL_SIZE)
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA)
    parser.add_argument("--scale", type=int, default=3, help="Comparison PNG enlargement factor")
    parser.add_argument("--output-dir", type=Path, default=FUSION_TESTING_DIR)
    args = parser.parse_args()
    if args.blur_frames[0] == args.blur_frames[1]:
        parser.error("--blur-frames must contain two different frame numbers")
    if args.scale < 1:
        parser.error("--scale must be positive")

    frames = []
    for number in range(1, 6):
        path = args.track_dir / f"{args.frame_type}-{number:03d}.png"
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        frames.append(frame)

    aligned = align_frames(frames)
    first, second = args.blur_frames
    selected_sets = ((), (first,), (first, second))
    conditions = []
    for selected in selected_sets:
        altered = blur_frames(
            aligned, selected, kernel_size=args.kernel_size, sigma=args.sigma
        )
        # fuse_frames returns RGB for OCR; OpenCV expects BGR when saving PNGs.
        fused_bgr = cv2.cvtColor(fuse_frames(altered), cv2.COLOR_RGB2BGR)
        conditions.append((selected, altered, fused_bgr))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sigma_label = f"{args.sigma:g}".replace(".", "p")
    stem = f"{args.track_dir.name}_{args.frame_type}_k{args.kernel_size}_s{sigma_label}"
    filenames = (
        f"{stem}_fused_clean.png",
        f"{stem}_fused_1blur_f{first}.png",
        f"{stem}_fused_2blur_f{first}-f{second}.png",
    )
    for filename, (_, _, fused_bgr) in zip(filenames, conditions, strict=True):
        path = args.output_dir / filename
        save_png(path, fused_bgr)
        print(f"Fused image: {path}")

    comparison_path = args.output_dir / f"{stem}_comparison_f{first}-f{second}.png"
    save_png(comparison_path, comparison_image(conditions, args.scale))
    print(f"Comparison: {comparison_path}")


if __name__ == "__main__":
    main()
