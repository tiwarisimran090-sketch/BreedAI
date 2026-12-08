import tensorflow as tf
import json
from pathlib import Path
from model import build_model

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "dataset" / "raw"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names

with open(BASE / "class_names.json", "w") as f:
    json.dump(class_names, f)

model = build_model(len(class_names))
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

model.save(BASE / "breedai_model.keras")
print("Training complete!")
