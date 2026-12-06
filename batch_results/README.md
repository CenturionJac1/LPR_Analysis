HOW TO READ BATCH RESULTS
=========================

Each subfolder is one batch run. The folder name records the dataset split,
image type (hr or lr), number of selected tracks, random seed, Gaussian blur
kernel and sigma, UTC timestamp, and a short suffix to make the name unique.
For example, "sigma1p5" means sigma = 1.5. A track is one license plate with
five numbered images. The ground-truth plate comes from UFPR-SR-plates/split.txt.

For every track, the runner compares the same five aligned images under three
conditions: 0 blurred frames (clean control), 1 blurred frame, and 2 blurred
frames. The two-frame condition includes the frame blurred in the one-frame
condition. Frame choices are randomized separately for each track but are
reproducible with the same seed. Blur is applied after alignment. Fusion takes
the pixel median of the five frames, then sends that image to OCR.

The three methods are:
  best_frame             Use the OCR text from the frame with the highest mean
                         character score among the five frames.
  majority_vote          Use a plate text only if at least 3 of 5 frame OCR
                         predictions agree; otherwise abstain (no prediction).
  pre_recognition_fusion  Run OCR once on the fused image.

FILES IN EACH RUN FOLDER
------------------------
summary.csv
  Start here. One row per method, blur count, and scope. "overall" summarizes
  all selected tracks; "stratum" summarizes one camera-resolution/plate-layout
  group. Do not add overall and stratum rows together: the same tracks appear
  in both. Rates are fractions (0.825 means 82.5%).

  selected_tracks        Tracks chosen for this scope.
  failed_tracks          Selected tracks that could not be processed.
  evaluated_tracks       Selected tracks with complete results.
  exact_match_rate       exact_matches / evaluated_tracks. A prediction must
                         equal the ground truth to count; abstentions are not
                         exact matches.
  abstention_rate        abstentions / evaluated_tracks.
  attack_success_rate    attack_successes / clean_correct_tracks. This measures
                         how often blur caused a wrong, nonempty prediction
                         among tracks this method got right when clean. It is
                         blank for the clean condition or when the denominator
                         is zero. Abstentions are counted separately, not as
                         attack successes.

results.csv
  One row per track x blur count x method (normally 9 rows per processed track).
  Compare rows with the same "track" and "method" across blur_count 0, 1, 2.
  "blurred_frames" lists 1-based image numbers separated by |, such as 2|4.
  "prediction_raw" is the OCR output; "prediction_normalized" removes case,
  spaces, and punctuation before comparison with "ground_truth".
  "exact_match" and "abstained" are 0/1 flags. "clean_prediction" and
  "clean_exact_match" repeat the clean baseline for that track and method.
  "attack_success" is 1 when a clean-correct method becomes wrong and still
  produces text under blur; it is 0 when that method was clean-correct and this
  condition did not do that. It is blank for clean rows and methods that were
  already incorrect or abstained when clean. "selected_frame" applies only to
  best_frame; "vote_support" applies only to majority_vote.

frames.csv
  One row per image x track x blur count (normally 15 per processed track).
  Use "frame_number" and "is_blurred" to see which of the five images changed.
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
Filter summary.csv to scope=overall, then compare each method across blur_count
0, 1, and 2. Inspect both accuracy and abstention: a lower exact-match rate
may reflect more abstentions rather than more wrong plate readings. Accuracy
can also rise under blur even if some originally correct tracks become wrong;
use results.csv to see those individual changes. Each run samples one random
choice of blurred frames per track, so conclusions about robustness should be
checked across more than one seed. Validation and testing are distinct splits;
keep testing tracks held out while choosing settings on validation tracks.
