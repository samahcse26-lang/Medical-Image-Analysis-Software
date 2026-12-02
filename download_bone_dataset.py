
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
BONE_DIR = BASE_DIR / "dataset" / "bone"

ZIP_PATH = BONE_DIR / "FracAtlas.zip"
RAW_DIR = BONE_DIR / "FracAtlas_raw"

NORMAL_DIR = BONE_DIR / "normal"
FRACTURE_DIR = BONE_DIR / "fracture"

for folder in [BONE_DIR, NORMAL_DIR, FRACTURE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

print("Finding FracAtlas dataset...")

api_url = "https://api.figshare.com/v2/articles/22363012"

with urllib.request.urlopen(api_url) as response:
    article = json.loads(response.read().decode())

zip_file = next(
    file for file in article["files"]
    if file["name"].lower().endswith(".zip")
)

print("Downloading bone X-ray dataset...")

urllib.request.urlretrieve(
    zip_file["download_url"],
    ZIP_PATH
)

print("Download complete!")
print("Extracting images...")

RAW_DIR.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(ZIP_PATH, "r") as archive:
    archive.extractall(RAW_DIR)

fractured_source = None
normal_source = None

for folder in RAW_DIR.rglob("*"):
    if not folder.is_dir():
        continue

    name = folder.name.lower().replace("-", "_")

    if name == "fractured":
        fractured_source = folder

    if name in ["non_fractured", "nonfractured"]:
        normal_source = folder

if fractured_source is None or normal_source is None:
    raise FileNotFoundError(
        "Could not find the labelled image folders."
    )

extensions = {".jpg", ".jpeg", ".png"}

def copy_images(source, destination):
    count = 0

    for image in source.iterdir():
        if image.is_file() and image.suffix.lower() in extensions:
            shutil.copy2(image, destination / image.name)
            count += 1

    return count

fracture_count = copy_images(fractured_source, FRACTURE_DIR)
normal_count = copy_images(normal_source, NORMAL_DIR)

print("\nDATASET ORGANISATION COMPLETE!")
print("Fracture images:", fracture_count)
print("Normal images:", normal_count)
print("Images are ready in dataset/bone/")
