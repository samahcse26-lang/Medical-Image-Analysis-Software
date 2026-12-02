
from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset" / "bone_training"

extensions = {".jpg", ".jpeg", ".png", ".bmp"}
removed = 0

for folder in ["train", "validation"]:
    for category in ["fracture", "normal"]:

        image_folder = DATASET_DIR / folder / category

        for image_path in image_folder.iterdir():
            if image_path.suffix.lower() not in extensions:
                continue

            try:
                with Image.open(image_path) as image:
                    image.load()

            except Exception as error:
                print("Removing:", image_path.name)
                image_path.unlink()
                removed += 1

print("\nCLEANUP COMPLETE!")
print("Damaged images removed:", removed)
