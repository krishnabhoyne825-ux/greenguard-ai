import tensorflow as tf
import faulthandler
import zipfile
from pathlib import Path

faulthandler.dump_traceback_later(30)

print("STEP 1: TensorFlow ready", flush=True)

path = Path("models/best_model.keras")

print("STEP 2: Checking model archive", flush=True)

with zipfile.ZipFile(path) as z:
    print(z.namelist(), flush=True)

print("STEP 3: Loading model", flush=True)

model = tf.keras.models.load_model(path)

print("STEP 4: Model loaded!", flush=True)
print("Input:", model.input_shape, flush=True)
print("Output:", model.output_shape, flush=True)

