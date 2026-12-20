import json
import os

import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = "best_animals_model.h5"

# Class order = alphabetical folder names (how Keras flow_from_directory assigns them).
# If a class_names.json file exists next to this script, it takes priority.
CLASS_NAMES = ["Deer", "Dog", "Hen", "Rabbit", "Sheep"]
if os.path.exists("class_names.json"):
    with open("class_names.json") as f:
        idx = json.load(f)  # {"Deer": 0, "Dog": 1, ...}
    CLASS_NAMES = [name for name, _ in sorted(idx.items(), key=lambda kv: kv[1])]

model = tf.keras.models.load_model(MODEL_PATH, compile=False)
assert model.output_shape[-1] == len(CLASS_NAMES), (
    f"Model has {model.output_shape[-1]} outputs but {len(CLASS_NAMES)} class names are set."
)


def predict(image):
    img = Image.fromarray(image).convert("RGB").resize((100, 100))
    x = np.asarray(img, dtype="float32")[None] / 255.0  # same rescale as training
    probs = model.predict(x, verbose=0)[0]
    return {name: float(p) for name, p in zip(CLASS_NAMES, probs)}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(label="Upload an animal photo"),
    outputs=gr.Label(num_top_classes=len(CLASS_NAMES), label="Prediction"),
    title="Animal Image Classifier",
    description="MobileNetV2 transfer learning. Classes: " + ", ".join(CLASS_NAMES),
)

if __name__ == "__main__":
    demo.launch()
