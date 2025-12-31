from fastapi import FastAPI, File, UploadFile
from PIL import Image
import numpy as np
import tensorflow as tf
import io

model = tf.keras.models.load_model("best_model.keras")

IMG_HEIGHT, IMG_WIDTH = 224, 224

def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((IMG_WIDTH, IMG_HEIGHT))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

app = FastAPI(title="Chest X-ray Pneumonia Detector")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes))
    x = preprocess_image(image)
    pred = model.predict(x)[0][0]

    label = "Pneumonia" if pred >= 0.5 else "Normal"
    confidence = float(pred if pred >= 0.5 else 1 - pred)

    return {
        "prediction": label,
        "confidence": round(confidence * 100, 2)
    }
