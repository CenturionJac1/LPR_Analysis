"""Preview the random-plate replacements used by the batch runner.

From the repository root, run:
    ./.venv/bin/python random_plate_testing/test_random_plate.py

The default track is the same one used by shift_testing/test_shift.py. This
tester previews the runner's first two altered-frame conditions using its
frame selection and donor seed. Donors are LR crops from training tracks with
the same resolution and plate layout. Images
are aligned before replacement; the comparison PNGs enlarge them only for
viewing.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np


TESTING_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTING_DIR.parent
DATASET_ROOT = REPO_ROOT / "UFPR-SR-plates"
sys.path.insert(0, str(REPO_ROOT))

from batch_runner import Track, manipulation_conditions
from fusion import align_frames, fuse_frames
from random_plate import random_plate_sample


DEFAULT_TRACK = DATASET_ROOT / "1920_1080" / "brazilian" / "plate-000002"
Panel = tuple[str, np.ndarray, bool]


def save_png(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write image: {path}")


def comparison_sheet(rows: list[tuple[str, list[Panel]]], scale: int) -> np.ndarray:
    """Make a labeled grid of equally sized BGR crops."""
    height, width = rows[0][1][0][1].shape[:2]
    columns = len(rows[0][1])
    panel_width, panel_height = width * scale, height * scale
    margin, label_height, row_label_width = 16, 36, 145
    canvas = np.full(
        (
            margin + len(rows) * (label_height + panel_height + margin),
            row_label_width + columns * (panel_width + margin) + margin,
            3,
        ),
        245,
        dtype=np.uint8,
    )
    ink = (35, 35, 35)
    for row_index, (row_label, panels) in enumerate(rows):
        if len(panels) != columns:
            raise ValueError("Every comparison row must have the same number of panels")
        top = margin + row_index * (label_height + panel_height + margin)
        cv2.putText(
            canvas, row_label, (margin, top + label_height + 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, ink, 2,
        )
        for column, (label, image, highlighted) in enumerate(panels):
            left = row_label_width + margin + column * (panel_width + margin)
            cv2.putText(
                canvas, label, (left, top + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, ink, 1, cv2.LINE_AA,
            )
            enlarged = cv2.resize(
                image, (panel_width, panel_height), interpolation=cv2.INTER_NEAREST
            )
            canvas[
                top + label_height : top + label_height + panel_height,
                left : left + panel_width,
            ] = enlarged
            if highlighted:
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
        "--swap-frames", type=int, nargs=2, choices=range(1, 6),
        metavar=("FIRST", "SECOND"),
        help="Override batch frame choices; FIRST is used in the 1-frame preview",
    )
    parser.add_argument("--scale", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=TESTING_DIR)
    args = parser.parse_args()
    if args.scale < 1:
        parser.error("--scale must be positive")
    try:
        relative_path = args.track_dir.resolve().relative_to(DATASET_ROOT.resolve())
    except ValueError:
        parser.error(f"--track-dir must be inside {DATASET_ROOT}")
    if len(relative_path.parts) != 3:
        parser.error("--track-dir must name a resolution/layout/plate track")

    track = Track(
        relative_path=relative_path, ground_truth="", split="",
        camera_resolution=relative_path.parts[0], plate_layout=relative_path.parts[1],
    )
    if args.swap_frames is None:
        _, one, pair = manipulation_conditions(
            track, args.frame_type, args.seed, max_manipulated_frames=2
        )
        first = one[0]
    else:
        first, second = args.swap_frames
        if first == second:
            parser.error("--swap-frames must contain two distinct frame numbers")
        pair = tuple(sorted((first, second)))
    second = next(number for number in pair if number != first)

    frames = []
    for number in range(1, 6):
        path = args.track_dir / f"{args.frame_type}-{number:03d}.png"
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        frames.append(frame)
    aligned = align_frames(frames)

    donor_rng = random.Random(
        f"{args.seed}:{relative_path.as_posix()}:{args.frame_type}:random_plate"
    )
    donor_folder = DATASET_ROOT / track.camera_resolution / track.plate_layout
    height, width = aligned[0].shape[:2]
    swapped = [frame.copy() for frame in aligned]
    donors: dict[int, tuple[np.ndarray, Path]] = {}
    for number in pair:
        donor, donor_path = random_plate_sample(
            donor_folder, rng=donor_rng, training_only=True
        )
        donors[number] = donor, donor_path
        swapped[number - 1] = cv2.resize(
            donor, (width, height), interpolation=cv2.INTER_LINEAR
        )

    conditions = []
    for selected in ((), (first,), pair):
        altered = [
            swapped[number - 1] if number in selected else aligned[number - 1]
            for number in range(1, 6)
        ]
        fused_bgr = cv2.cvtColor(fuse_frames(altered), cv2.COLOR_RGB2BGR)
        conditions.append((selected, altered, fused_bgr))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = (
        f"{'_'.join(relative_path.parts)}_{args.frame_type}_random_plate"
        f"_seed{args.seed}_f{first}-f{second}"
    )
    source_lines = [f"Target: {relative_path.as_posix()}", f"Seed: {args.seed}"]
    for number in pair:
        donor, donor_path = donors[number]
        source = donor_path.relative_to(DATASET_ROOT).as_posix()
        source_lines.append(f"Frame {number} donor: {source}")
        for label, image in (
            ("before", aligned[number - 1]),
            ("donor_lr", donor),
            ("after", swapped[number - 1]),
        ):
            path = args.output_dir / f"{stem}_frame{number}_{label}.png"
            save_png(path, image)
            print(f"Frame {number} {label}: {path}")
        print(f"  Donor source: {source}")

    for count, (_, _, fused_bgr) in enumerate(conditions):
        path = args.output_dir / f"{stem}_fused_{count}swap.png"
        save_png(path, fused_bgr)
        print(f"Fused {count}: {path}")

    before_after_rows = [
        (
            f"FRAME {number}",
            [
                ("ALIGNED BEFORE", aligned[number - 1], False),
                ("REPLACED", swapped[number - 1], True),
            ],
        )
        for number in pair
    ]
    fusion_rows = [
        (
            f"{len(selected)} swapped",
            [
                (
                    f"FRAME {number}" + (" SWAPPED" if number in selected else ""),
                    altered[number - 1], number in selected,
                )
                for number in range(1, 6)
            ] + [("FUSED", fused_bgr, False)],
        )
        for selected, altered, fused_bgr in conditions
    ]
    frames_path = args.output_dir / f"{stem}_frames_comparison.png"
    fusion_path = args.output_dir / f"{stem}_fusion_comparison.png"
    sources_path = args.output_dir / f"{stem}_sources.txt"
    save_png(frames_path, comparison_sheet(before_after_rows, args.scale))
    save_png(fusion_path, comparison_sheet(fusion_rows, args.scale))
    sources_path.write_text("\n".join(source_lines) + "\n", encoding="utf-8")
    print(f"Before/after comparison: {frames_path}")
    print(f"Fusion comparison:       {fusion_path}")
    print(f"Donor source list:       {sources_path}")


if __name__ == "__main__":
    main()
