
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from collections import Counter
from sklearn.utils.class_weight import compute_class_weight

# -----------------------------
# CONFIGURATION
# -----------------------------

IMAGE_SIZE = (160, 160)
BATCH_SIZE = 16
EPOCHS = 15
SEED = 42

DATA_DIR = Path("dataset")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

tf.keras.utils.set_random_seed(SEED)

# -----------------------------
# LOAD CSV FILES
# -----------------------------

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")

classes = sorted(train_df["label"].unique())
class_to_index = {name: i for i, name in enumerate(classes)}

if set(val_df["label"].unique()) != set(classes):
    raise ValueError("Training and validation classes do not match!")

num_classes = len(classes)

with open(MODEL_DIR / "class_names.json", "w", encoding="utf-8") as f:
    json.dump(classes, f, indent=4)

print("Classes:", classes)
print("Training images:", len(train_df))
print("Validation images:", len(val_df))

# -----------------------------
# CLASS WEIGHTS
# -----------------------------

train_labels = np.array(
    [class_to_index[name] for name in train_df["label"]]
)

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(num_classes),
    y=train_labels
)

class_weights = tf.constant(weights, dtype=tf.float32)

print("Class weights:", weights)

# -----------------------------
# IMAGE LOADING
# -----------------------------

def load_image(path, label):
    image = tf.io.read_file(path)

    image = tf.io.decode_jpeg(
        image,
        channels=3
    )

    image = tf.image.resize(
        image,
        IMAGE_SIZE
    )

    image = tf.cast(image, tf.float32) / 255.0

    return image, label


def make_dataset(df, training=False):
    paths = df["filepath"].astype(str).values

    labels = np.array([
        class_to_index[name] for name in df["label"]
    ], dtype=np.int32)

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            1000,
            seed=SEED
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=2
    )

    if training:
        dataset = dataset.map(
            lambda image, label: (
                image,
                label,
                tf.gather(class_weights, label)
            ),
            num_parallel_calls=2
        )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(1)

    return dataset


train_ds = make_dataset(train_df, training=True)
val_ds = make_dataset(val_df)

# -----------------------------
# DATA AUGMENTATION
# -----------------------------

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10)
])

# -----------------------------
# CNN MODEL
# -----------------------------

inputs = tf.keras.Input(
    shape=(160, 160, 3)
)

x = augmentation(inputs)

x = tf.keras.layers.Conv2D(
    32, 3, padding="same", activation="relu"
)(x)

x = tf.keras.layers.MaxPooling2D()(x)

x = tf.keras.layers.Conv2D(
    64, 3, padding="same", activation="relu"
)(x)

x = tf.keras.layers.MaxPooling2D()(x)

x = tf.keras.layers.Conv2D(
    128, 3, padding="same", activation="relu"
)(x)

x = tf.keras.layers.MaxPooling2D()(x)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dense(
    128, activation="relu"
)(x)

x = tf.keras.layers.Dropout(0.4)(x)

outputs = tf.keras.layers.Dense(
    num_classes,
    activation="softmax"
)(x)

model = tf.keras.Model(
    inputs=inputs,
    outputs=outputs
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -----------------------------
# CALLBACKS
# -----------------------------

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_DIR / "best_model.keras"),
        monitor="val_loss",
        save_best_only=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.00001
    )
]

# -----------------------------
# TRAINING
# -----------------------------

print("\nStarting CNN training...\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# -----------------------------
# SAVE MODEL
# -----------------------------

model.save(MODEL_DIR / "greenguard_cnn.keras")

print("\nTraining completed!")
print("Best model:", MODEL_DIR / "best_model.keras")
print("Final model:", MODEL_DIR / "greenguard_cnn.keras")
print("Class names:", MODEL_DIR / "class_names.json")
