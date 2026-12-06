"""Run reproducible track-level blur experiments on UFPR-SR-Plates.

By default, sample 20 validation tracks from each camera-resolution/plate-layout
group (80 tracks), using the five HR crops per track. Testing defaults to 100
per group (400 tracks). For each track, draw one
random frame and then a second distinct frame with a fixed seed. Compare the
clean, one-blurred, and two-blurred conditions after aligning clean crops once.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any, Callable

import cv2

from blur import blur_frames
from fusion import align_frames, fuse_frames


REPO_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = REPO_ROOT / "UFPR-SR-plates"
SPLIT_FILE = DATASET_ROOT / "split.txt"
MODEL_NAME = "cct-s-v2-global-model"
METHODS = ("best_frame", "majority_vote", "pre_recognition_fusion")

RESULT_FIELDS = (
    "run_id", "random_seed", "split", "track", "camera_resolution", "plate_layout", "frame_type",
    "ground_truth", "blur_count", "blurred_frames", "blur_kernel", "blur_sigma",
    "ocr_model", "method", "prediction_raw", "prediction_normalized",
    "mean_character_confidence", "character_confidences", "selected_frame",
    "vote_support", "exact_match", "abstained", "clean_prediction",
    "clean_exact_match", "attack_success",
)
FRAME_FIELDS = (
    "run_id", "random_seed", "split", "track", "camera_resolution", "plate_layout", "frame_type",
    "ground_truth", "blur_count", "blurred_frames", "blur_kernel", "blur_sigma",
    "ocr_model", "frame_number", "is_blurred",
    "prediction_raw", "prediction_normalized", "mean_character_confidence",
    "character_confidences",
)
SUMMARY_FIELDS = (
    "run_id", "random_seed", "scope", "split", "frame_type", "camera_resolution", "plate_layout",
    "blur_kernel", "blur_sigma", "ocr_model", "method", "blur_count",
    "selected_tracks", "failed_tracks", "evaluated_tracks",
    "exact_matches", "exact_match_rate", "abstentions", "abstention_rate",
    "clean_correct_tracks", "attack_successes", "attack_success_rate",
)
FAILURE_FIELDS = (
    "run_id", "random_seed", "split", "track", "camera_resolution", "plate_layout", "frame_type",
    "ground_truth", "error_type", "error_message",
)


@dataclass(frozen=True)
class Track:
    relative_path: Path
    ground_truth: str
    split: str
    camera_resolution: str
    plate_layout: str


@dataclass(frozen=True)
class Prediction:
    raw: str
    normalized: str
    character_scores: tuple[float, ...]

    @property
    def mean_score(self) -> float:
        return fmean(self.character_scores) if self.character_scores else 0.0


@dataclass(frozen=True)
class MethodOutput:
    prediction: Prediction
    selected_frame: int | None = None
    vote_support: int | None = None
    mean_score_override: float | None = None

    @property
    def mean_score(self) -> float:
        if self.mean_score_override is not None:
            return self.mean_score_override
        return self.prediction.mean_score


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "--:--"
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, seconds_part = divmod(remainder, 60)
    return (
        f"{hours:02d}:{minutes:02d}:{seconds_part:02d}"
        if hours else f"{minutes:02d}:{seconds_part:02d}"
    )


class ProgressDisplay:
    """Show a live terminal bar, or periodic lines when output is redirected."""

    def __init__(self, total: int) -> None:
        self.total = total
        self.started = time.monotonic()
        self.interactive = sys.stdout.isatty()
        self.last_print = 0.0
        self.last_width = 0

    def update(
        self, completed: int, failures: int, stage: str, *, force: bool = False
    ) -> None:
        now = time.monotonic()
        if not self.interactive and not force and now - self.last_print < 5:
            return

        elapsed = now - self.started
        remaining = (
            elapsed * (self.total - completed) / completed
            if completed else None
        )
        filled = round(20 * completed / self.total)
        bar = "#" * filled + "." * (20 - filled)
        line = (
            f"[{bar}] {completed}/{self.total} "
            f"({100 * completed / self.total:.0f}%) "
            f"elapsed {_duration(elapsed)}  ETA {_duration(remaining)}  "
            f"failed {failures}  {stage}"
        )
        if self.interactive:
            width = shutil.get_terminal_size((120, 20)).columns
            line = line[: max(20, width - 1)]
            print("\r" + line.ljust(self.last_width), end="\n" if completed == self.total else "", flush=True)
            self.last_width = len(line)
        else:
            print(line, flush=True)
        self.last_print = now


def normalize_plate(text: str) -> str:
    """Ignore only case, whitespace, and punctuation in exact-match scoring."""
    return "".join(character for character in text.upper() if character.isalnum())


def read_tracks(split_file: Path, split: str) -> list[Track]:
    """Read the dataset's track-level labels and official split assignments."""
    tracks: list[Track] = []
    with split_file.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            parts = line.strip().split(";")
            if len(parts) != 3:
                raise ValueError(f"Malformed split.txt line {line_number}")
            path_text, truth_text, assigned_split = parts
            if assigned_split != split:
                continue
            relative_path = Path(path_text)
            if (
                relative_path.is_absolute()
                or ".." in relative_path.parts
                or len(relative_path.parts) != 3
            ):
                raise ValueError(f"Invalid track path on split.txt line {line_number}")
            truth = normalize_plate(truth_text)
            if not truth:
                raise ValueError(f"Missing plate label on split.txt line {line_number}")
            tracks.append(Track(
                relative_path, truth, assigned_split,
                relative_path.parts[0], relative_path.parts[1],
            ))
    if not tracks:
        raise ValueError(f"No {split!r} tracks found in {split_file}")
    return tracks


def select_tracks(tracks: list[Track], per_stratum: int, seed: int) -> list[Track]:
    """Sample equally by camera resolution and plate layout; zero means all."""
    if per_stratum < 0:
        raise ValueError("tracks_per_stratum must be zero or positive")
    groups: dict[tuple[str, str], list[Track]] = defaultdict(list)
    for track in tracks:
        groups[(track.camera_resolution, track.plate_layout)].append(track)
    rng = random.Random(seed)
    selected: list[Track] = []
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda track: track.relative_path.as_posix())
        if per_stratum and len(group) < per_stratum:
            raise ValueError(f"Only {len(group)} tracks available in {key}")
        selected.extend(rng.sample(group, per_stratum) if per_stratum else group)
    return sorted(selected, key=lambda track: track.relative_path.as_posix())


def blur_conditions(track: Track, frame_type: str, seed: int) -> tuple[tuple[int, ...], ...]:
    """Draw reproducible, nested one- and two-frame conditions per track."""
    rng = random.Random(f"{seed}:{track.relative_path.as_posix()}:{frame_type}")
    first, second = rng.sample(range(1, 6), 2)
    return (), (first,), tuple(sorted((first, second)))


def from_ocr(raw_prediction: Any) -> Prediction:
    text = str(raw_prediction.plate or "")
    probabilities = raw_prediction.char_probs
    scores = (
        tuple(float(value) for value in probabilities[: len(text)])
        if probabilities is not None else ()
    )
    return Prediction(text, normalize_plate(text), scores)


def method_outputs(
    frame_predictions: list[Prediction], fused_prediction: Prediction
) -> dict[str, MethodOutput]:
    """Select the best frame, require 3-of-5 agreement, and use fused OCR."""
    best_index = max(range(5), key=lambda index: frame_predictions[index].mean_score)
    counts = Counter(pred.normalized for pred in frame_predictions if pred.normalized)
    winner, support = counts.most_common(1)[0] if counts else ("", 0)
    if support >= 3:
        supporters = [pred for pred in frame_predictions if pred.normalized == winner]
        vote = MethodOutput(
            Prediction(winner, winner, ()),
            vote_support=support,
            mean_score_override=fmean(pred.mean_score for pred in supporters),
        )
    else:
        vote = MethodOutput(Prediction("", "", ()), vote_support=support)
    return {
        "best_frame": MethodOutput(frame_predictions[best_index], selected_frame=best_index + 1),
        "majority_vote": vote,
        "pre_recognition_fusion": MethodOutput(fused_prediction),
    }


def _score_text(scores: tuple[float, ...]) -> str:
    return json.dumps([round(score, 6) for score in scores]) if scores else ""


def process_track(
    track: Track,
    *, ocr: Any, frame_type: str, seed: int, kernel_size: int, sigma: float,
    run_id: str, progress: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Return complete track rows so a failed track never leaves partial data."""
    if progress is not None:
        progress("loading frames")
    track_dir = DATASET_ROOT / track.relative_path
    frames = []
    for number in range(1, 6):
        path = track_dir / f"{frame_type}-{number:03d}.png"
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        frames.append(frame)
    if progress is not None:
        progress("aligning frames")
    aligned_frames = align_frames(frames)
    result_rows: list[dict[str, object]] = []
    frame_rows: list[dict[str, object]] = []
    clean_outputs: dict[str, MethodOutput] | None = None
    base = {
        "run_id": run_id, "random_seed": seed, "split": track.split,
        "track": track.relative_path.as_posix(),
        "camera_resolution": track.camera_resolution,
        "plate_layout": track.plate_layout, "frame_type": frame_type,
        "ground_truth": track.ground_truth,
    }

    conditions = blur_conditions(track, frame_type, seed)
    if progress is not None:
        progress("OCR on clean frames")
    clean_raw = ocr.run(
        [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in aligned_frames],
        return_confidence=True,
    )
    if len(clean_raw) != 5:
        raise RuntimeError(f"Expected five clean OCR predictions, got {len(clean_raw)}")
    clean_frame_predictions = [from_ocr(prediction) for prediction in clean_raw]

    # Only two individual frames change; cache their OCR results for both
    # perturbed conditions instead of recognizing all five frames three times.
    perturbed_pair = conditions[-1]
    pair_frames = blur_frames(
        aligned_frames, perturbed_pair, kernel_size=kernel_size, sigma=sigma
    )
    if progress is not None:
        progress("OCR on blurred frames")
    perturbed_raw = ocr.run(
        [cv2.cvtColor(pair_frames[number - 1], cv2.COLOR_BGR2RGB)
         for number in perturbed_pair],
        return_confidence=True,
    )
    if len(perturbed_raw) != 2:
        raise RuntimeError(f"Expected two blurred OCR predictions, got {len(perturbed_raw)}")
    perturbed_predictions = {
        number: from_ocr(prediction)
        for number, prediction in zip(perturbed_pair, perturbed_raw, strict=True)
    }

    for selected in conditions:
        altered = blur_frames(
            aligned_frames, selected, kernel_size=kernel_size, sigma=sigma
        )
        frame_predictions = [
            perturbed_predictions[number] if number in selected
            else clean_frame_predictions[number - 1]
            for number in range(1, 6)
        ]
        if progress is not None:
            progress(f"fused OCR ({len(selected)} blurred)")
        fused_raw = ocr.run(fuse_frames(altered), return_confidence=True)
        if len(fused_raw) != 1:
            raise RuntimeError(f"Expected one fused OCR prediction, got {len(fused_raw)}")
        outputs = method_outputs(frame_predictions, from_ocr(fused_raw[0]))

        condition = {
            "blur_count": len(selected),
            "blurred_frames": "|".join(str(number) for number in selected),
        }
        for number, prediction in enumerate(frame_predictions, start=1):
            frame_rows.append({
                **base, **condition, "blur_kernel": kernel_size,
                "blur_sigma": sigma, "ocr_model": MODEL_NAME,
                "frame_number": number,
                "is_blurred": int(number in selected),
                "prediction_raw": prediction.raw,
                "prediction_normalized": prediction.normalized,
                "mean_character_confidence": round(prediction.mean_score, 6),
                "character_confidences": _score_text(prediction.character_scores),
            })

        if clean_outputs is None:
            clean_outputs = outputs
        for method in METHODS:
            output = outputs[method]
            clean_prediction = clean_outputs[method].prediction.normalized
            clean_correct = int(bool(clean_prediction) and clean_prediction == track.ground_truth)
            prediction = output.prediction.normalized
            abstained = int(not prediction)
            exact_match = int(bool(prediction) and prediction == track.ground_truth)
            attack_success = (
                "" if not selected or not clean_correct
                else int(not abstained and not exact_match)
            )
            result_rows.append({
                **base, **condition, "blur_kernel": kernel_size,
                "blur_sigma": sigma, "ocr_model": MODEL_NAME, "method": method,
                "prediction_raw": output.prediction.raw,
                "prediction_normalized": prediction,
                "mean_character_confidence": round(output.mean_score, 6) if prediction else "",
                "character_confidences": _score_text(output.prediction.character_scores),
                "selected_frame": output.selected_frame or "",
                "vote_support": output.vote_support if output.vote_support is not None else "",
                "exact_match": exact_match, "abstained": abstained,
                "clean_prediction": clean_prediction,
                "clean_exact_match": clean_correct, "attack_success": attack_success,
            })
    return result_rows, frame_rows


def summarize(
    result_rows: list[dict[str, object]], selected_tracks: list[Track],
    failed_tracks: list[Track], *, run_id: str, split: str, frame_type: str,
    seed: int, kernel_size: int, sigma: float,
) -> list[dict[str, object]]:
    """Summarize independent tracks overall and within each dataset stratum."""
    groups: dict[tuple[str, str, str, str, int], list[dict[str, object]]] = defaultdict(list)
    for row in result_rows:
        for scope, resolution, layout in (
            ("overall", "all", "all"),
            ("stratum", str(row["camera_resolution"]), str(row["plate_layout"])),
        ):
            groups[(scope, resolution, layout, str(row["method"]), int(row["blur_count"]))].append(row)

    scopes = [("overall", "all", "all")]
    scopes.extend(sorted({
        ("stratum", track.camera_resolution, track.plate_layout)
        for track in selected_tracks
    }))
    summary = []
    for scope, resolution, layout in scopes:
        selected_count = sum(
            scope == "overall" or
            (track.camera_resolution == resolution and track.plate_layout == layout)
            for track in selected_tracks
        )
        failed_count = sum(
            scope == "overall" or
            (track.camera_resolution == resolution and track.plate_layout == layout)
            for track in failed_tracks
        )
        for method in METHODS:
            for blur_count in (0, 1, 2):
                members = groups[(scope, resolution, layout, method, blur_count)]
                evaluated = len(members)
                correct = sum(int(row["exact_match"]) for row in members)
                abstentions = sum(int(row["abstained"]) for row in members)
                clean_correct = sum(int(row["clean_exact_match"]) for row in members)
                successes = sum(row["attack_success"] == 1 for row in members)
                summary.append({
                    "run_id": run_id, "random_seed": seed,
                    "scope": scope, "split": split,
                    "frame_type": frame_type, "camera_resolution": resolution,
                    "plate_layout": layout, "blur_kernel": kernel_size,
                    "blur_sigma": sigma, "ocr_model": MODEL_NAME,
                    "method": method, "blur_count": blur_count,
                    "selected_tracks": selected_count, "failed_tracks": failed_count,
                    "evaluated_tracks": evaluated, "exact_matches": correct,
                    "exact_match_rate": round(correct / evaluated, 6) if evaluated else "",
                    "abstentions": abstentions,
                    "abstention_rate": round(abstentions / evaluated, 6) if evaluated else "",
                    "clean_correct_tracks": clean_correct,
                    "attack_successes": successes if blur_count else "",
                    "attack_success_rate": (
                        round(successes / clean_correct, 6)
                        if blur_count and clean_correct else ""
                    ),
                })
    return summary


def run_batch(
    *, split: str = "validation", frame_type: str = "hr",
    tracks_per_stratum: int | None = None, seed: int = 6494,
    kernel_size: int = 5, sigma: float = 1.5,
    output_dir: Path = REPO_ROOT / "batch_results",
) -> dict[str, Path]:
    """Run and write labeled results, frame scores, summaries, and failures."""
    if split not in {"testing", "validation"}:
        raise ValueError("split must be testing or validation")
    if frame_type not in {"hr", "lr"}:
        raise ValueError("frame_type must be hr or lr")
    if kernel_size < 1 or kernel_size % 2 == 0 or not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Use a positive odd blur kernel and positive sigma")
    if tracks_per_stratum is None:
        tracks_per_stratum = 20 if split == "validation" else 100
    tracks = select_tracks(read_tracks(SPLIT_FILE, split), tracks_per_stratum, seed)

    # Import and initialize only when the user explicitly starts a run.
    print(f"Selected {len(tracks)} {split} {frame_type.upper()} tracks. Loading OCR model...", flush=True)
    from fast_plate_ocr import LicensePlateRecognizer

    ocr = LicensePlateRecognizer(MODEL_NAME, device="cpu")
    print("OCR model ready.", flush=True)
    sigma_label = f"{sigma:g}".replace(".", "p")
    run_prefix = (
        f"{split}_{frame_type}_{len(tracks)}tracks_seed{seed}_"
        f"k{kernel_size}_sigma{sigma_label}_"
        f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=f"{run_prefix}_", dir=output_dir))
    run_id = run_dir.name
    paths = {
        name: run_dir / f"{name}.csv"
        for name in ("summary", "results", "frames", "failures")
    }

    result_rows: list[dict[str, object]] = []
    failed_tracks: list[Track] = []
    progress = ProgressDisplay(len(tracks))
    with (
        paths["results"].open("w", newline="", encoding="utf-8") as result_file,
        paths["frames"].open("w", newline="", encoding="utf-8") as frame_file,
        paths["failures"].open("w", newline="", encoding="utf-8") as failure_file,
    ):
        result_writer = csv.DictWriter(result_file, fieldnames=RESULT_FIELDS)
        frame_writer = csv.DictWriter(frame_file, fieldnames=FRAME_FIELDS)
        failure_writer = csv.DictWriter(failure_file, fieldnames=FAILURE_FIELDS)
        result_writer.writeheader()
        frame_writer.writeheader()
        failure_writer.writeheader()
        for index, track in enumerate(tracks, start=1):
            def report(stage: str) -> None:
                progress.update(
                    index - 1, len(failed_tracks),
                    f"{track.relative_path.name}: {stage}",
                )

            try:
                track_results, track_frames = process_track(
                    track, ocr=ocr, frame_type=frame_type, seed=seed,
                    kernel_size=kernel_size, sigma=sigma, run_id=run_id,
                    progress=report,
                )
            except Exception as exc:
                failed_tracks.append(track)
                status = "failed"
                failure_writer.writerow({
                    "run_id": run_id, "random_seed": seed, "split": track.split,
                    "track": track.relative_path.as_posix(),
                    "camera_resolution": track.camera_resolution,
                    "plate_layout": track.plate_layout, "frame_type": frame_type,
                    "ground_truth": track.ground_truth,
                    "error_type": type(exc).__name__, "error_message": str(exc),
                })
            else:
                status = "complete"
                result_writer.writerows(track_results)
                frame_writer.writerows(track_frames)
                result_rows.extend(track_results)
            progress.update(
                index, len(failed_tracks),
                f"{track.relative_path.name}: {status}",
                force=index == len(tracks) or index == 1 or index % 10 == 0,
            )

    print("Writing summary CSV...", flush=True)
    summary_rows = summarize(
        result_rows, tracks, failed_tracks, run_id=run_id,
        split=split, frame_type=frame_type, seed=seed,
        kernel_size=kernel_size, sigma=sigma,
    )
    with paths["summary"].open("w", newline="", encoding="utf-8") as summary_file:
        summary_writer = csv.DictWriter(summary_file, fieldnames=SUMMARY_FIELDS)
        summary_writer.writeheader()
        summary_writer.writerows(summary_rows)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "testing"), default="validation")
    parser.add_argument("--frame-type", choices=("hr", "lr"), default="hr")
    parser.add_argument(
        "--tracks-per-stratum", type=int,
        help="Tracks per resolution/layout group; default: 20 validation or 100 testing; 0 uses all",
    )
    parser.add_argument("--seed", type=int, default=6494)
    parser.add_argument("--kernel-size", type=int, default=5)
    parser.add_argument("--sigma", type=float, default=1.5)
    parser.add_argument(
        "--output-dir", type=Path, default=REPO_ROOT / "batch_results",
        help="Parent directory for uniquely named run folders",
    )
    args = parser.parse_args()
    paths = run_batch(
        split=args.split, frame_type=args.frame_type,
        tracks_per_stratum=args.tracks_per_stratum, seed=args.seed,
        kernel_size=args.kernel_size, sigma=args.sigma, output_dir=args.output_dir,
    )
    for label, path in paths.items():
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
