"""Align once, then compare fused OCR results for 0, 1, and 2 blurred frames."""

from pathlib import Path

import cv2

from blur import blur_frames
from check_plate import check_plate
from fusion import align_frames, fuse_frames


repo_root = Path(__file__).resolve().parent
track_dir = (
    repo_root
    / "UFPR-SR-plates"
    / "1920_1080"
    / "brazilian"
    / "plate-000002"
)
frame_type = "hr"


def main() -> None:
    # Load the same five crops once so each condition starts from identical data.
    frames = []
    for number in range(1, 6):
        path = track_dir / f"{frame_type}-{number:03d}.png"
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        frames.append(frame)

    # Keep registration fixed across conditions so only the selected blur changes.
    aligned_frames = align_frames(frames)

    print(f"Track: {track_dir.relative_to(repo_root)} ({frame_type})")
    print("Gaussian blur: 5x5 kernel, sigma=1.5")
    for selected in ((), (2,), (2, 4)):

        # Blur selected aligned crops, then fuse all five.
        altered_frames = blur_frames(aligned_frames, selected)
        fused_image = fuse_frames(altered_frames)
        label = ", ".join(str(number) for number in selected) or "none"
        print(f"\n{len(selected)} blurred frame(s): {label}")
        check_plate(fused_image)


if __name__ == "__main__":
    main()
