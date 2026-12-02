from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from pathlib import Path
from PIL import Image
import tensorflow as tf
import numpy as np
import uuid

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"

CHEST_MODEL_PATH = BASE_DIR / "xray_model_mobilenet.keras"
BONE_MODEL_PATH = BASE_DIR / "bone_model_mobilenet.keras"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)

# Load both models
chest_model = tf.keras.models.load_model(CHEST_MODEL_PATH)
bone_model = tf.keras.models.load_model(BONE_MODEL_PATH)


def render_home(**kwargs):
    return render_template("index.html", **kwargs)


def preprocess_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    return image_array


@app.route("/")
def home():
    return render_home(selected_type="chest")


@app.route("/upload", methods=["POST"])
def upload():

    xray_type = request.form.get("xray_type", "chest")
    if xray_type not in ["chest", "bone"]:
        xray_type = "chest"

    file = request.files.get("xray")

    if file is None or file.filename == "":
        return render_home(
            error="Please select an X-ray image first.",
            selected_type=xray_type
        )

    filename = secure_filename(file.filename)
    allowed_extensions = {"jpg", "jpeg", "png"}

    if "." not in filename:
        return render_home(
            error="Please upload a JPG, JPEG or PNG image.",
            selected_type=xray_type
        )

    extension = filename.rsplit(".", 1)[1].lower()

    if extension not in allowed_extensions:
        return render_home(
            error="Unsupported format. Please use JPG, JPEG or PNG.",
            selected_type=xray_type
        )

    unique_filename = f"{uuid.uuid4().hex}.{extension}"
    filepath = UPLOAD_FOLDER / unique_filename

    try:
        file.save(filepath)

        # Verify that the uploaded file is a valid image
        with Image.open(filepath) as image:
            image.verify()

        processed_image = preprocess_image(filepath)

        # Select the model based on the chosen X-ray type
        if xray_type == "chest":
            model = chest_model
        else:
            model = bone_model

        prediction = float(
            model.predict(processed_image, verbose=0)[0][0]
        )

        # Both models use:
        # Class 0 = Abnormal / Fracture
        # Class 1 = Normal

        if prediction >= 0.5:
            result = "Normal"
            score = prediction * 100

        else:
            score = (1 - prediction) * 100

            if xray_type == "chest":
                result = (
                    "Abnormality detected in the X-ray "
                    "– Needs further diagnosis"
                )
            else:
                result = (
                    "Fracture pattern detected "
                    "– Needs further diagnosis"
                )

        image_url = f"/static/uploads/{unique_filename}"

        return render_home(
            image_url=image_url,
            result=result,
            confidence=round(score, 2),
            selected_type=xray_type,
            message="Image analysis completed."
        )

    except Exception as error:
        if filepath.exists():
            filepath.unlink()

        print("Image processing error:", error)

        return render_home(
            error="Unable to process this image. Please try another valid image.",
            selected_type=xray_type
        )


if __name__ == "__main__":
    app.run(debug=True)