
import tensorflow as tf
import json
from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset" / "bone_training"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 4
EPOCHS = 5

CLASS_NAMES = ["fracture", "normal"]

print("Loading bone X-ray images...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "train",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="rgb",
    class_names=CLASS_NAMES,
    label_mode="binary"
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "validation",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="rgb",
    class_names=CLASS_NAMES,
    label_mode="binary",
    shuffle=False
)

# Give extra importance to the smaller fracture class
labels = np.concatenate([y.numpy().ravel() for x, y in train_ds])

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.array([0, 1]),
    y=labels
)

class_weights = {
    0: float(weights[0]),
    1: float(weights[1])
}

print("Class weights:", class_weights)

print("\nLoading MobileNetV2...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3))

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

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

print("\nStarting bone X-ray training...")

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=[early_stopping]
)

print("\nEvaluating bone model...")

loss, accuracy = model.evaluate(val_ds)

print("Validation accuracy:", round(accuracy * 100, 2), "%")
print("Validation loss:", round(loss, 4))

model.save(BASE_DIR / "bone_model_mobilenet.keras")

with open(BASE_DIR / "bone_class_names.json", "w") as file:
    json.dump(CLASS_NAMES, file)

print("\nBONE TRAINING COMPLETE!")
print("Saved as bone_model_mobilenet.keras")
