

import json
import uuid
import numpy as np
import os

os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from datetime import datetime
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

from verification import verify_prediction

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
HISTORY_FILE = BASE_DIR / "prediction_history.json"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
IMAGE_SIZE = (160, 160)


# HISTORY FUNCTIONS
def load_prediction_history():
    if not HISTORY_FILE.exists():
        return []

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        app.logger.exception("History loading failed")
        return []


def save_prediction_history(history):
    temp_file = HISTORY_FILE.with_suffix(".tmp")

    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4, ensure_ascii=False)

    temp_file.replace(HISTORY_FILE)


# LOAD CNN MODEL WHEN FIRST PREDICTION IS REQUESTED
model = None

def get_model():
    global model

    if model is None:
        import tensorflow as tf

        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)

        app.logger.info("Loading GreenGuard CNN model...")

        model = tf.keras.models.load_model(
            MODEL_DIR / "best_model.keras"
        )

        app.logger.info("GreenGuard CNN model loaded.")

    return model


with open(MODEL_DIR / "class_names.json", encoding="utf-8") as f:
    class_names = json.load(f)


# HISTORY API
@app.route("/api/history")
def api_history():
    history = load_prediction_history()
    formatted_history = []

    for item in history:
        date_value = item.get("date", "")
        date_parts = date_value.split(" ", 1)

        formatted_history.append({
            "filename": item.get("filename", "Plant scan"),
            "prediction": item.get(
                "prediction",
                item.get("disease", "Unknown")
            ),
            "confidence": item.get("confidence", 0),
            "date": date_parts[0] if date_parts else "",
            "time": date_parts[1] if len(date_parts) > 1 else ""
        })

    return jsonify({
        "history": formatted_history,
        "total_scans": len(history)
    })


# MODEL INFO API
@app.route("/api/model-info")
def model_info():
    return jsonify({
        "model_name": "GreenGuard AI CNN",
        "architecture": "Convolutional Neural Network (CNN)",
        "input_size": "160 x 160",
        "framework": "TensorFlow / Keras",
        "total_classes": len(class_names)
    })


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# CNN PREDICTION
def predict_disease(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize(IMAGE_SIZE)

    image_array = np.array(image, dtype=np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    predictions = get_model().predict(image_array, verbose=0)[0]

    top_indices = np.argsort(predictions)[::-1][:3]

    verification_predictions = [
        (class_names[int(index)], float(predictions[index]))
        for index in top_indices
    ]

    verification = verify_prediction(verification_predictions)

    top_predictions = [
        {
            "name": class_names[int(index)],
            "confidence": round(float(predictions[index]) * 100, 2)
        }
        for index in top_indices
    ]

    disease_name = top_predictions[0]["name"]
    confidence = top_predictions[0]["confidence"]

    return disease_name, confidence, top_predictions, verification


# MAIN DASHBOARD
@app.route("/", methods=["GET", "POST"])
def home():
    image_url = None
    error = None
    prediction = None
    confidence = None
    top_predictions = None
    verification = None

    prediction_history = load_prediction_history()

    if request.method == "POST":
        file = request.files.get("plant_image")

        if not file or not file.filename:
            error = "Please select a plant image."

        elif not allowed_file(file.filename):
            error = "Only PNG, JPG, JPEG and WEBP images are allowed."

        else:
            try:
                filename = secure_filename(file.filename)
                extension = filename.rsplit(".", 1)[1].lower()

                new_name = f"{uuid.uuid4().hex}.{extension}"
                image_path = UPLOAD_FOLDER / new_name

                file.save(image_path)

                with Image.open(image_path) as img:
                    img.verify()

                (
                    prediction,
                    confidence,
                    top_predictions,
                    verification
                ) = predict_disease(image_path)

                image_url = f"uploads/{new_name}"

                history_item = {
                    "id": uuid.uuid4().hex,
                    "filename": filename,
                    "disease": prediction,
                    "confidence": confidence,
                    "date": datetime.now().strftime("%Y-%m-%d %H:%M")
                }

                prediction_history.insert(0, history_item)
                prediction_history = prediction_history[:100]

                save_prediction_history(prediction_history)

            except (UnidentifiedImageError, OSError, ValueError):
                error = "Unable to process this image. Please upload a valid image."

            except Exception:
                app.logger.exception("Prediction failed")
                error = "Prediction failed. Please check the server logs."

    return render_template(
        "index.html",
        image_url=image_url,
        error=error,
        prediction=prediction,
        confidence=confidence,
        top_predictions=top_predictions,
        verification=verification,
        prediction_history=prediction_history
    )


@app.errorhandler(413)
def file_too_large(error):
    return render_template(
        "index.html",
        image_url=None,
        error="Image size must be below 5 MB.",
        prediction=None,
        confidence=None,
        top_predictions=None,
        verification=None,
        prediction_history=load_prediction_history()
    ), 413



if __name__ == "__main__":
    print("GreenGuard AI Starting...", flush=True)
    print("Loading Flask Server...", flush=True)
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)

