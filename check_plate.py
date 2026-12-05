# Basic starter code to test a single set of five images from the UFPR-SR-plates dataset.
# Expected directory layout:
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


from fast_plate_ocr import LicensePlateRecognizer
ocr = LicensePlateRecognizer("cct-s-v2-global-model", device="cpu")

# CHANGE TO "lr" TO TEST THE FIVE LOW-RESOLUTION IMAGES
# Checks images given a path to those images
def check_plate_path(track_dir, frame_type="hr"):

    image_paths = [track_dir / f"{frame_type}-{i:03d}.png" for i in range(1, 6)]

    for path in image_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Could not find: {path}")

    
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
    return predictions

# CHANGE TO "lr" TO TEST THE FIVE LOW-RESOLUTION IMAGES
#Checks images given the image
def check_plate(image):

    #Take prediction and character scores for the image
    prediction = ocr.run(image, return_confidence=True)[0]
    character_scores = prediction.char_probs[: len(prediction.plate)]

    #print as output
    print(f"  Predicted plate: {prediction.plate}")
    print(
                "  Character scores:",
                [(char, round(float(score), 3))
                for char, score in zip(prediction.plate, character_scores)],
            )