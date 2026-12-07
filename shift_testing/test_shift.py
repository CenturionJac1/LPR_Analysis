"""Preview the crop shift used by the batch runner, before and after fusion.

From the repository root, run:
    ./.venv/bin/python shift_testing/test_shift.py

The default uses the five HR crops of plate-000002, the current shift fraction,
and seed 6494. This previews the 0/1/2-frame setting of the batch runner
(--max-manipulated-frames 2). With no --shift-frames argument, it selects the
same frame numbers. Selected frames shift in opposite directions.
Images are aligned before shifting, as in batch_runner.py. Comparison PNGs
enlarge pixels with nearest-neighbor scaling only for viewing.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np


SHIFT_TESTING_DIR = Path(__file__).resolve().parent
REPO_ROOT = SHIFT_TESTING_DIR.parent
DATASET_ROOT = REPO_ROOT / "UFPR-SR-plates"
sys.path.insert(0, str(REPO_ROOT))

from cropshift import DEFAULT_SIGMA as DEFAULT_SHIFT_FRACTION, crop_shift_frames
from fusion import align_frames, fuse_frames


DEFAULT_TRACK = DATASET_ROOT / "1920_1080" / "brazilian" / "plate-000002"


def save_png(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write image: {path}")


def frame_comparison(
    aligned: list[np.ndarray], shifted: list[np.ndarray],
    numbers: tuple[int, int], directions: dict[int, str], scale: int,
) -> np.ndarray:
    """Show aligned-before and shifted-after crops for the two chosen frames."""
    height, width = aligned[0].shape[:2]
    panel_width, panel_height = width * scale, height * scale
    margin, label_height, row_label_width = 16, 38, 135
    canvas = np.full(
        (
            margin + 2 * (label_height + panel_height + margin),
            row_label_width + 2 * (panel_width + margin) + margin,
            3,
        ),
        245,
        dtype=np.uint8,
    )
    ink = (35, 35, 35)
    for row, number in enumerate(numbers):
        top = margin + row * (label_height + panel_height + margin)
        cv2.putText(
            canvas, f"FRAME {number}", (margin, top + label_height + 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, ink, 2,
        )
        for column, (label, panel) in enumerate((
            ("ALIGNED BEFORE", aligned[number - 1]),
            (f"SHIFTED {directions[number]}", shifted[number - 1]),
        )):
            left = row_label_width + margin + column * (panel_width + margin)
            cv2.putText(
                canvas, label, (left, top + 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, ink, 1, cv2.LINE_AA,
            )
            enlarged = cv2.resize(
                panel, (panel_width, panel_height), interpolation=cv2.INTER_NEAREST
            )
            canvas[
                top + label_height : top + label_height + panel_height,
                left : left + panel_width,
            ] = enlarged
    return canvas


def fusion_comparison(
    conditions: list[tuple[tuple[int, ...], list[np.ndarray], np.ndarray]],
    scale: int,
) -> np.ndarray:
    """Show five input crops and their fused image for 0, 1, and 2 shifts."""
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
    for row, (selected, frames, fused_bgr) in enumerate(conditions):
        top = margin + row * (label_height + panel_height + margin)
        cv2.putText(
            canvas, f"{len(selected)} shifted", (margin, top + label_height + 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, ink, 2,
        )
        for column, panel in enumerate([*frames, fused_bgr]):
            left = row_label_width + margin + column * (panel_width + margin)
            label = (
                "FUSED" if column == 5 else
                f"FRAME {column + 1}" + (" SHIFTED" if column + 1 in selected else "")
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
            if column < 5 and column + 1 in selected:
                cv2.rectangle(
                    canvas,
                    (left - 2, top + label_height - 2),
                    (left + panel_width + 1, top + label_height + panel_height + 1),
                    (0, 120, 255),
                    2,
                )
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track-dir", type=Path, default=DEFAULT_TRACK)
    parser.add_argument("--frame-type", choices=("hr", "lr"), default="hr")
    parser.add_argument("--seed", type=int, default=6494)
    parser.add_argument(
        "--shift-frames", type=int, nargs=2, choices=range(1, 6),
        metavar=("FIRST", "SECOND"),
        help="Override the batch-selected frames; FIRST is used in the 1-frame preview",
    )
    parser.add_argument("--shift-fraction", type=float, default=DEFAULT_SHIFT_FRACTION)
    parser.add_argument("--scale", type=int, default=3, help="Comparison PNG enlargement factor")
    parser.add_argument("--output-dir", type=Path, default=SHIFT_TESTING_DIR)
    args = parser.parse_args()
    if not math.isfinite(args.shift_fraction) or not 0 < args.shift_fraction < 1:
        parser.error("--shift-fraction must be between 0 and 1")
    if args.scale < 1:
        parser.error("--scale must be positive")
    try:
        relative_path = args.track_dir.resolve().relative_to(DATASET_ROOT.resolve())
    except ValueError:
        parser.error(f"--track-dir must be inside {DATASET_ROOT}")
    if len(relative_path.parts) != 3:
        parser.error("--track-dir must name a resolution/layout/plate track")

    if args.shift_frames is None:
        frame_rng = random.Random(
            f"{args.seed}:{relative_path.as_posix()}:{args.frame_type}"
        )
        first, second = frame_rng.sample(range(1, 6), 2)
    else:
        first, second = args.shift_frames
    if first == second:
        parser.error("--shift-frames must contain two distinct frame numbers")

    frames = []
    for number in range(1, 6):
        path = args.track_dir / f"{args.frame_type}-{number:03d}.png"
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        frames.append(frame)
    aligned = align_frames(frames)
    shift_pixels = round(args.shift_fraction * aligned[0].shape[1])
    if shift_pixels < 1:
        parser.error("--shift-fraction is too small to move a pixel on this track")

    pair = tuple(sorted((first, second)))
    directions = {pair[0]: "LEFT", pair[1]: "RIGHT"}
    shifted = crop_shift_frames(aligned, pair, sigma=args.shift_fraction)

    selected_sets = ((), (first,), pair)
    conditions = []
    for selected in selected_sets:
        altered = [
            shifted[number - 1] if number in selected else aligned[number - 1]
            for number in range(1, 6)
        ]
        # fuse_frames returns RGB for OCR; OpenCV expects BGR when saving PNGs.
        fused_bgr = cv2.cvtColor(fuse_frames(altered), cv2.COLOR_RGB2BGR)
        conditions.append((selected, altered, fused_bgr))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fraction_label = f"{args.shift_fraction:g}".replace(".", "p")
    stem = (
        f"{'_'.join(relative_path.parts)}_{args.frame_type}_shift{fraction_label}"
        f"_seed{args.seed}_f{first}-f{second}"
    )
    for number in pair:
        before_path = args.output_dir / f"{stem}_frame{number}_before.png"
        after_path = args.output_dir / f"{stem}_frame{number}_after.png"
        save_png(before_path, aligned[number - 1])
        save_png(after_path, shifted[number - 1])
        print(f"Frame {number}: {directions[number]} {shift_pixels} px")
        print(f"  Before: {before_path}")
        print(f"  After:  {after_path}")

    for count, (_, _, fused_bgr) in enumerate(conditions):
        fused_path = args.output_dir / f"{stem}_fused_{count}shift.png"
        save_png(fused_path, fused_bgr)
        print(f"Fused {count}: {fused_path}")

    frames_path = args.output_dir / f"{stem}_frames_comparison.png"
    fusion_path = args.output_dir / f"{stem}_fusion_comparison.png"
    save_png(frames_path, frame_comparison(aligned, shifted, pair, directions, args.scale))
    save_png(fusion_path, fusion_comparison(conditions, args.scale))
    print(f"Before/after comparison: {frames_path}")
    print(f"Fusion comparison:       {fusion_path}")


if __name__ == "__main__":
    main()
