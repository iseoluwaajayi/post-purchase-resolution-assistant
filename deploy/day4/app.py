from io import BytesIO

import joblib
from flask import Flask, jsonify, request
from PIL import Image, UnidentifiedImageError

from preprocess import image_to_hog

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1_000_000
model = joblib.load("/opt/ml/model/model.joblib")
labels = {0: "normal", 1: "anomaly"}

@app.get("/ping")
def ping():
    return "", 200

@app.post("/invocations")
def invoke():
    if request.mimetype != "image/jpeg":
        return jsonify(error="Use a JPEG"), 415

    try:
        with Image.open(BytesIO(request.get_data())) as img:
            if img.format != "JPEG" or img.width * img.height > 16_000_000:
                return jsonify(error="Invalid image format or dimensions"), 400
            features = image_to_hog(img)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return jsonify(error="Invalid image"), 400

    prediction = int(model.predict(features.reshape(1, -1))[0])
    return jsonify(label=labels[prediction], model_version="hog-svm-v1")
