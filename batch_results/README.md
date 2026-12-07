HOW TO READ BATCH RESULTS
=========================

Each subfolder is one batch run. The folder name records the dataset split,
image type (hr or lr), number of selected tracks, random seed, manipulation
and its strength, UTC timestamp, and a short unique suffix. A track is one
license plate with five numbered images. The ground-truth plate comes from
UFPR-SR-plates/split.txt.

Run blur with `./.venv/bin/python main.py` (default: 9x9 Gaussian kernel,
sigma = 3). Use `--kernel-size 5 --sigma 1.5` for the earlier mild blur.
Run crop shift with `./.venv/bin/python main.py --manipulation crop_shift`
(default shift: 5% of image width). Use `--shift-fraction 0.2`,
`--shift-fraction 0.175`, or `--shift-fraction 0.1` to repeat earlier strengths.
Run random plate replacement with
`./.venv/bin/python main.py --manipulation random_plate`. This draws LR donor
crops from training tracks with the same camera resolution and plate layout,
resizes them to the aligned target frame dimensions, and replaces the selected
frames. The donor draws are reproducible from the run seed.

For every track, the runner compares the same five aligned images under three
conditions: 0 manipulated frames (clean control), 1 manipulated frame, and
2 manipulated frames. The two-frame condition includes the frame changed in
the one-frame condition. Frame choices are randomized separately for each
track but reproducible with the same seed. Manipulations are applied after
alignment. For each track's drawn pair, crop shift moves the lower-numbered
frame left and the higher-numbered frame right by the chosen fraction of image
width, repeating edge pixels. The one-frame condition reuses that frame's
shift from the pair. Fusion takes the pixel
median of all five frames, then sends that image to OCR.

The current runner reports two methods:
  majority_vote          Use a plate text only if at least 3 of 5 frame OCR
                         predictions agree; otherwise abstain (no prediction).
  pre_recognition_fusion  Run OCR once on the fused image.

Older run folders may include best_frame and extra subgroup summary rows.
Runs created before crop shift was added use blur_count, blurred_frames, and
is_blurred instead of the generic columns described below. Their CSVs are
preserved as originally generated.
Crop-shift results generated before this update used seeded random directions;
the current runner alternates directions. Keep that difference in mind when
comparing older crop-shift runs with new ones.

FILES IN EACH RUN FOLDER
------------------------
summary.csv
  Start here. The current runner writes exactly six rows: majority_vote and
  pre_recognition_fusion at 0, 1, and 2 manipulated frames. Each row summarizes
  all selected tracks. Rates are fractions (0.825 means 82.5%).

  manipulation           blur, crop_shift, or random_plate.
  manipulated_count      Number of changed frames per track: 0, 1, or 2.
  blur_kernel / blur_sigma
                         Filled only for blur runs.
  shift_fraction         Filled only for crop-shift runs (0.2 means 20%).

  selected_tracks        Tracks chosen for this run.
  failed_tracks          Selected tracks that could not be processed.
  evaluated_tracks       Selected tracks with complete results.
  confidence_scored_tracks
                         Tracks with a nonempty output and a reported score.
  average_mean_character_confidence
                         Average of each scored track's mean character score.
                         Abstentions have no score and are excluded. The vote
                         uses supporting frame scores; fusion uses fused-image
                         OCR scores, so compare score changes within a method.
  exact_match_rate       exact_matches / evaluated_tracks. A prediction must
                         equal the ground truth to count; abstentions are not
                         exact matches.
  abstention_rate        abstentions / evaluated_tracks.
  attack_success_rate    attack_successes / clean_correct_tracks. This measures
                         how often manipulation caused a wrong, nonempty prediction
                         among tracks this method got right when clean. It is
                         blank for the clean condition or when the denominator
                         is zero. Abstentions are counted separately, not as
                         attack successes.

results.csv
  One row per track x manipulated count x method (normally 6 rows per track).
  Compare rows with the same "track" and "method" across counts 0, 1, 2.
  "manipulated_frames" lists 1-based image numbers separated by |, e.g. 2|4.
  "prediction_raw" is the OCR output; "prediction_normalized" removes case,
  spaces, and punctuation before comparison with "ground_truth".
  "exact_match" and "abstained" are 0/1 flags. "clean_prediction" and
  "clean_exact_match" repeat the clean baseline for that track and method.
  "attack_success" is 1 when a clean-correct method becomes wrong and still
  produces text under manipulation; it is 0 when that method was clean-correct and this
  condition did not do that. It is blank for clean rows and methods that were
  already incorrect or abstained when clean. "vote_support" applies only to
  majority_vote. Resolution and plate layout are retained here if you later
  want to analyze those subgroups.

frames.csv
  One row per image x track x manipulated count (normally 15 per track).
  Use "frame_number" and "is_manipulated" to see which images changed.
  "character_confidences" is a JSON list of OCR character scores, and
  "mean_character_confidence" is their average. Unblurred frame predictions
  can repeat across conditions because those images are unchanged. This file
  contains individual-frame OCR, not the fused-image prediction; find the
  latter in results.csv under pre_recognition_fusion.

failures.csv
  One row per track that could not be processed, with the error type and
  message. A header with no data rows means no track failures. Failed tracks
  are excluded from results.csv and frames.csv and counted in summary.csv.

HOW TO COMPARE CONDITIONS
-------------------------
Compare each method's three rows in summary.csv across manipulated_count 0, 1,
and 2. Compare blur and crop-shift runs only when they use the same track seed,
frame type, and split.
Inspect both accuracy and abstention: a lower exact-match rate
may reflect more abstentions rather than more wrong plate readings. Accuracy
can also rise under manipulation even if some originally correct tracks become wrong;
use results.csv to see those individual changes. Each run samples one random
choice of manipulated frames per track, so conclusions about robustness should be
checked across more than one seed. Validation and testing are distinct splits;
keep testing tracks held out while choosing settings on validation tracks.
