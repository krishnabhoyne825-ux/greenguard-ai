import tensorflow as tf
from pathlib import Path

print("TensorFlow imported successfully", flush=True)

model_path = Path("models/best_model.keras")

print("Model exists:", model_path.exists(), flush=True)
print("Loading CNN model...", flush=True)

model = tf.keras.models.load_model(model_path)

print("MODEL LOADED SUCCESSFULLY!", flush=True)
print("Input:", model.input_shape, flush=True)
print("Output:", model.output_shape, flush=True)
