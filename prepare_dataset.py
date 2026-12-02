
import os
import zipfile
import shutil
import pandas as pd

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit


# Folder locations
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw_dataset"
ZIP_FILE = RAW_DIR / "sample.zip"
CSV_FILE = RAW_DIR / "sample_labels.csv"
IMAGE_DIR = RAW_DIR / "extracted"
OUTPUT_DIR = BASE_DIR / "dataset"

# Number of images to use from each category
IMAGES_PER_CLASS = 500


def prepare_dataset():

    print("Starting dataset preparation...")

    # Check whether the downloaded files exist
    if not ZIP_FILE.exists() or not CSV_FILE.exists():
        print("ERROR: Please place sample.zip and sample_labels.csv")
        print("inside the raw_dataset folder.")
        return

    # Extract images
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    print("Extracting X-ray images...")

    with zipfile.ZipFile(ZIP_FILE, "r") as zip_ref:
        zip_ref.extractall(IMAGE_DIR)

    # Read image labels
    print("Reading image labels...")

    data = pd.read_csv(CSV_FILE)

    # Keep only the required columns
    data = data[["Image Index", "Finding Labels", "Patient ID"]]

    # Remove rows with missing information
    data = data.dropna()

    # Assign Normal and Abnormal labels
    data["Category"] = data["Finding Labels"].apply(
        lambda label: "normal"
        if label.strip() == "No Finding"
        else "abnormal"
    )

    # Select a balanced sample
    normal_data = data[data["Category"] == "normal"]

    abnormal_data = data[data["Category"] == "abnormal"]

    normal_data = normal_data.sample(
        n=min(IMAGES_PER_CLASS, len(normal_data)),
        random_state=42
    )

    abnormal_data = abnormal_data.sample(
        n=min(IMAGES_PER_CLASS, len(abnormal_data)),
        random_state=42
    )

    data = pd.concat([normal_data, abnormal_data])

    print("Selected images:", len(data))

    # Find the downloaded image files
    print("Locating image files...")

    image_paths = {}

    for image_path in IMAGE_DIR.rglob("*"):
        if image_path.is_file():
            image_paths[image_path.name] = image_path

    # Keep only images that actually exist
    data["Image Path"] = data["Image Index"].map(image_paths)

    data = data.dropna(subset=["Image Path"]).copy()

    print("Images found:", len(data))

    if data.empty:
        print("ERROR: No matching images were found.")
        print("Check the contents of sample.zip.")
        return

    # Split by patient so images from the same patient
    # do not appear in different dataset splits.
    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_val_indices, test_indices = next(
        first_split.split(data, groups=data["Patient ID"])
    )

    train_val_data = data.iloc[train_val_indices]
    test_data = data.iloc[test_indices]

    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.125,
        random_state=42
    )

    train_indices, val_indices = next(
        second_split.split(
            train_val_data,
            groups=train_val_data["Patient ID"]
        )
    )

    train_data = train_val_data.iloc[train_indices]
    val_data = train_val_data.iloc[val_indices]

    # Create fresh output folders
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    for split in ["train", "validation", "test"]:
        for category in ["normal", "abnormal"]:
            (OUTPUT_DIR / split / category).mkdir(
                parents=True,
                exist_ok=True
            )

    # Copy images into their folders
    splits = {
        "train": train_data,
        "validation": val_data,
        "test": test_data
    }

    for split_name, split_data in splits.items():

        print("Preparing", split_name, "images...")

        for _, row in split_data.iterrows():

            source = Path(row["Image Path"])

            destination = (
                OUTPUT_DIR
                / split_name
                / row["Category"]
                / source.name
            )

            shutil.copy2(source, destination)

    # Display final counts
    print("\nDATASET PREPARATION COMPLETE!")

    for split_name, split_data in splits.items():

        print("\n", split_name.upper())

        print(
            "Normal:",
            len(split_data[split_data["Category"] == "normal"])
        )

        print(
            "Abnormal:",
            len(split_data[split_data["Category"] == "abnormal"])
        )

    print("\nYour dataset is ready for CNN training!")


if __name__ == "__main__":
    prepare_dataset()
