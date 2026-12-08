
import tensorflow as tf
import numpy as np
import json
import argparse
from pathlib import Path

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "breedai_model.keras"
CLASS_PATH = BASE / "class_names.json"

parser = argparse.ArgumentParser(description="BreedAI Cattle Breed Recognition")
parser.add_argument("image_path", help="Path to cattle image")
args = parser.parse_args()

image_path = Path(args.image_path)

if not MODEL_PATH.exists():
    raise FileNotFoundError("Trained model not found in models folder.")

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH) as f:
    classes = json.load(f)

img = tf.keras.utils.load_img(image_path, target_size=(160, 160))
arr = tf.keras.utils.img_to_array(img)
arr = tf.expand_dims(arr, 0)

predictions = model.predict(arr, verbose=0)[0]

print("\\nBREEDAI PREDICTION")
for i in np.argsort(predictions)[::-1][:3]:
    print(f"{classes[i]}: {predictions[i]*100:.2f}%")
