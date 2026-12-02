
import tensorflow as tf
import json
from pathlib import Path

# Project folders
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"

# Training settings
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 4
EPOCHS = 5

CLASS_NAMES = ["abnormal", "normal"]

print("Loading chest X-ray images...")

# Load training images
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "train",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="rgb",
    class_names=CLASS_NAMES,
    label_mode="binary"
)

# Load validation images
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "validation",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="rgb",
    class_names=CLASS_NAMES,
    label_mode="binary",
    shuffle=False
)

# Load pretrained MobileNetV2
print("\nLoading MobileNetV2...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained layers
base_model.trainable = False

# Build the new classification model
inputs = tf.keras.Input(shape=(224, 224, 3))

# MobileNetV2 expects values between -1 and 1
x = tf.keras.layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1
)(inputs)

x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.2)(x)

outputs = tf.keras.layers.Dense(
    1,
    activation="sigmoid"
)(x)

model = tf.keras.Model(inputs, outputs)

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nStarting MobileNetV2 training...")

# Stop early if validation performance stops improving
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

# Train
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[early_stopping]
)

# Evaluate
print("\nEvaluating model...")
loss, accuracy = model.evaluate(val_ds)

print("Validation accuracy:", round(accuracy * 100, 2), "%")
print("Validation loss:", round(loss, 4))

# Save separately so the old model remains untouched
model.save(BASE_DIR / "xray_model_mobilenet.keras")

with open(BASE_DIR / "class_names_mobilenet.json", "w") as file:
    json.dump(CLASS_NAMES, file)

print("\nTRAINING COMPLETE!")
print("New model saved as xray_model_mobilenet.keras")
