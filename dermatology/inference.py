"""Inference for the exported, unchanged six-class skin CNN."""
from pathlib import Path
from threading import Lock
import json
import numpy as np
from PIL import Image, ImageOps

MODEL_DIR = Path(__file__).resolve().parent
MAX_BYTES = 15 * 1024 * 1024


def prepare_image(image):
    if image.width * image.height > 20_000_000:
        raise ValueError("Please choose an image smaller than 20 megapixels.")
    image = ImageOps.exif_transpose(image).convert("RGB")
    resized = image.resize((224, 224), Image.Resampling.LANCZOS)
    return image, np.expand_dims(np.asarray(resized, dtype=np.float32), 0)


class SkinClassifier:
    def __init__(self):
        from ai_edge_litert.interpreter import Interpreter
        self.labels = json.loads((MODEL_DIR / "classes.json").read_text(encoding="utf-8"))
        self.runtime = Interpreter(model_path=str(MODEL_DIR / "skin_conditions.tflite"), num_threads=1)
        self.runtime.allocate_tensors()
        self.input_index = self.runtime.get_input_details()[0]["index"]
        self.output_index = self.runtime.get_output_details()[0]["index"]
        self.lock = Lock()

    def predict(self, batch):
        with self.lock:
            self.runtime.set_tensor(self.input_index, batch)
            self.runtime.invoke()
            scores = self.runtime.get_tensor(self.output_index)[0].copy()
        if scores.shape != (len(self.labels),) or not np.isfinite(scores).all():
            raise ValueError("The model returned an invalid result.")
        index = int(scores.argmax())
        return {"label": self.labels[index], "score": float(scores[index])}
