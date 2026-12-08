import tensorflow as tf
import numpy as np
import json
import argparse
from pathlib import Path

BASE = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
parser.add_argument("image_path", help="Path to cattle image")
args = parser.parse_args()

model_path = BASE / "breedai_model.keras"
class_path = BASE / "class_names.json"
image_path = Path(args.image_path)

if not model_path.exists() or not class_path.exists():
    raise FileNotFoundError("Train the model first.")

if not image_path.exists():
    raise FileNotFoundError(f"Image not found: {image_path}")

model = tf.keras.models.load_model(model_path)

with open(class_path) as f:
    class_names = json.load(f)

img = tf.keras.utils.load_img(image_path, target_size=(224, 224))
arr = tf.keras.utils.img_to_array(img)
arr = tf.expand_dims(arr, 0)

predictions = model.predict(arr, verbose=0)[0]
top_indices = np.argsort(predictions)[::-1][:3]

print("\nBreedAI Prediction")
for i in top_indices:
    print(f"{class_names[i]}: {predictions[i]*100:.2f}%")
