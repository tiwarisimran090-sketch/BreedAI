
import tensorflow as tf
import json
from pathlib import Path
from model import build_model

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "dataset" / "raw"
MODEL_DIR = BASE / "models"
MODEL_DIR.mkdir(exist_ok=True)

IMG_SIZE = (160, 160)
BATCH_SIZE = 8
EPOCHS = 5

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="training",
    seed=42, image_size=IMG_SIZE, batch_size=BATCH_SIZE
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="validation",
    seed=42, image_size=IMG_SIZE, batch_size=BATCH_SIZE
)

classes = train_ds.class_names
with open(BASE / "class_names.json", "w") as f:
    json.dump(classes, f, indent=4)

model = build_model(len(classes))
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        MODEL_DIR / "breedai_model.keras",
        monitor="val_accuracy", save_best_only=True
    )
]

history = model.fit(
    train_ds, validation_data=val_ds,
    epochs=EPOCHS, callbacks=callbacks
)

model.save(MODEL_DIR / "breedai_model.keras")
print("Training complete!")
print("Best validation accuracy:", max(history.history["val_accuracy"]))
