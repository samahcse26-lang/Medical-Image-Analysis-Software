
from pathlib import Path
import random
import shutil

BASE_DIR = Path(__file__).resolve().parent
SOURCE_DIR = BASE_DIR / "dataset" / "bone"
OUTPUT_DIR = BASE_DIR / "dataset" / "bone_training"

CLASSES = ["fracture", "normal"]
TRAIN_RATIO = 0.8

random.seed(42)

# Avoid accidentally overwriting an existing split
if OUTPUT_DIR.exists():
    print("The bone training folders already exist.")
    print("No files were changed.")
    raise SystemExit

for category in CLASSES:

    source_folder = SOURCE_DIR / category

    images = [
        file for file in source_folder.iterdir()
        if file.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    ]

    random.shuffle(images)

    split_point = int(len(images) * TRAIN_RATIO)

    training_images = images[:split_point]
    validation_images = images[split_point:]

    train_folder = OUTPUT_DIR / "train" / category
    validation_folder = OUTPUT_DIR / "validation" / category

    train_folder.mkdir(parents=True)
    validation_folder.mkdir(parents=True)

    for image in training_images:
        shutil.copy2(image, train_folder / image.name)

    for image in validation_images:
        shutil.copy2(image, validation_folder / image.name)

    print(f"\n{category.upper()}")
    print("Training images:", len(training_images))
    print("Validation images:", len(validation_images))

print("\nBONE DATASET PREPARATION COMPLETE!")
