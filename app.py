
import io
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, UploadFile, File, HTTPException

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "breedai_model.keras"
CLASS_PATH = BASE_DIR / "class_names.json"

app = FastAPI(title="BreedAI - Cattle Breed Recognition API")

# Load model once
model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, "r") as f:
    classes = json.load(f)

if isinstance(classes, dict):
    classes = [classes[str(i)] for i in range(len(classes))]

@app.get("/")
def home():
    return {"message": "BreedAI API is running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if file.content_type not in ["image/jpeg", "image/png", "image/webp"]:
        raise HTTPException(status_code=400, detail="Upload JPG, PNG or WEBP image")

    contents = await file.read()

    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Invalid image file")

    image = image.resize((160, 160))

    # Model already contains MobileNetV2 preprocessing
    arr = np.asarray(image, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)

    predictions = model.predict(arr, verbose=0)[0]
    top_indices = np.argsort(predictions)[::-1][:3]

    top_predictions = [
        {
            "breed": classes[int(i)],
            "confidence": round(float(predictions[i]) * 100, 2)
        }
        for i in top_indices
    ]

    return {
        "project": "BreedAI",
        "predicted_breed": top_predictions[0]["breed"],
        "confidence": top_predictions[0]["confidence"],
        "top_predictions": top_predictions
    }
