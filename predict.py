
import tensorflow as tf
import numpy as np
import json
import sys

model = tf.keras.models.load_model("breedai_model.keras")

with open("class_names.json", "r") as f:
    class_names = json.load(f)

image_path = sys.argv[1]

img = tf.keras.utils.load_img(image_path, target_size=(224, 224))
img_array = tf.keras.utils.img_to_array(img)
img_array = tf.expand_dims(img_array, 0)

predictions = model.predict(img_array)
index = np.argmax(predictions[0])

print("Predicted Breed:", class_names[index])
print("Confidence:", round(float(predictions[0][index]) * 100, 2), "%")
