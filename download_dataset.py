
from datasets import load_dataset
from pathlib import Path
from PIL import Image
import hashlib

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "dataset"

TARGET = 400
TRAIN_TARGET = 320
VALIDATION_TARGET = 80

names = {
    0: "normal",
    1: "abnormal"
}

counts = {
    0: {"train": 0, "validation": 0},
    1: {"train": 0, "validation": 0}
}

seen = {
    0: set(),
    1: set()
}

extensions = {".jpg", ".jpeg", ".png", ".bmp"}

print("Checking existing chest images...")

# Count existing images and avoid duplicates
for label, category in names.items():
    for folder in ["train", "validation"]:
        path = OUTPUT_DIR / folder / category
        path.mkdir(parents=True, exist_ok=True)

        for file in path.iterdir():
            if file.suffix.lower() in extensions:
                try:
                    image = Image.open(file).convert("RGB")
                    key = hashlib.sha256(
                        str(image.size).encode() + image.tobytes()
                    ).hexdigest()

                    if key not in seen[label]:
                        seen[label].add(key)
                        counts[label][folder] += 1
                except Exception:
                    pass

print("Existing images:", counts)

print("\nConnecting to chest X-ray dataset...")

dataset = load_dataset(
    "hf-vision/chest-xray-pneumonia",
    split="train",
    streaming=True
)

dataset = dataset.shuffle(seed=42, buffer_size=10000)

print("\nDownloading images...")

for item in dataset:
    label = item["label"]

    if label not in names:
        continue

    total = sum(counts[label].values())

    if total >= TARGET:
        if all(
            sum(counts[i].values()) >= TARGET
            for i in names
        ):
            break
        continue

    image = item["image"].convert("RGB")

    key = hashlib.sha256(
        str(image.size).encode() + image.tobytes()
    ).hexdigest()

    if key in seen[label]:
        continue

    if counts[label]["train"] < TRAIN_TARGET:
        folder = "train"
    elif counts[label]["validation"] < VALIDATION_TARGET:
        folder = "validation"
    else:
        continue

    category = names[label]
    number = total + 1

    filename = f"{category}_{number:04d}.jpg"

    save_path = OUTPUT_DIR / folder / category / filename

    image.save(save_path, format="JPEG", quality=95)

    seen[label].add(key)
    counts[label][folder] += 1

    print(
        category,
        sum(counts[label].values()),
        "of",
        TARGET,
        "saved"
    )

print("\nDOWNLOAD FINISHED!")

for label, category in names.items():
    print(
        category,
        "| Training:", counts[label]["train"],
        "| Validation:", counts[label]["validation"]
    )
