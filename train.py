import tensorflow as tf
import json
from pathlib import Path
from model import build_model

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "dataset" / "raw"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15

if not DATA_DIR.exists():
    raise FileNotFoundError(f"Dataset folder not found: {DATA_DIR}")

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="training",
    seed=42, image_size=IMG_SIZE, batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="validation",
    seed=42, image_size=IMG_SIZE, batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
if len(class_names) < 2:
    raise ValueError("At least two breed folders are required.")

with open(BASE / "class_names.json", "w") as f:
    json.dump(class_names, f, indent=4)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

model = build_model(len(class_names))

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        BASE / "best_breedai_model.keras",
        monitor="val_accuracy", save_best_only=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.2, patience=2
    )
]

history = model.fit(
    train_ds, validation_data=val_ds,
    epochs=EPOCHS, callbacks=callbacks
)

model.save(BASE / "breedai_model.keras")
print("Training complete!")
print("Classes:", class_names)
print("Best validation accuracy:", max(history.history["val_accuracy"]))
