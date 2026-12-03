"""Export the existing trained classifier for lightweight cloud inference."""
from __future__ import annotations
import argparse
import json
import os
import tempfile
import zipfile
from pathlib import Path

os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import tensorflow as tf
import tf_keras as keras
from PIL import Image, ImageOps


def preprocess_input(x):
    return keras.applications.efficientnet.preprocess_input(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    # The source was saved with tf-keras 2.21. Ignore its false-only
    # InputLayer optional flag when opening with the installed 2.20 runtime.
    def compatible(value):
        if isinstance(value, dict):
            if value.get("class_name") == "InputLayer":
                assert not value["config"].get("optional", False)
                value["config"].pop("optional", None)
            for child in value.values():
                compatible(child)
        elif isinstance(value, list):
            for child in value:
                compatible(child)
    with tempfile.TemporaryDirectory() as temporary:
        patched = Path(temporary) / "compatible.keras"
        with zipfile.ZipFile(args.source / "skin_conditions_cnn.keras") as source:
            config = json.loads(source.read("config.json"))
            compatible(config)
            with zipfile.ZipFile(patched, "w") as destination:
                for name in source.namelist():
                    destination.writestr(name, json.dumps(config) if name == "config.json" else source.read(name))
        original = keras.models.load_model(
            patched, compile=False, safe_mode=False,
            custom_objects={"preprocess_input": preprocess_input},
        )
    # Remove only training augmentation and the identity preprocessing Lambda.
    inputs = keras.Input(shape=(224, 224, 3), batch_size=1)
    features = original.get_layer("efficientnetb0")(inputs, training=False)
    avg = original.get_layer("global_average_pooling2d")(features)
    maximum = original.get_layer("global_max_pooling2d")(features)
    x = original.get_layer("concatenate")([avg, maximum])
    for layer in original.layers[7:]:
        x = layer(x, training=False)
    inference = keras.Model(inputs, x)
    converter = tf.lite.TFLiteConverter.from_keras_model(inference)
    # Float32 preserves predictions; no accuracy-changing weight quantization.
    payload = converter.convert()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(payload)
    runtime = tf.lite.Interpreter(model_content=payload, num_threads=1)
    runtime.allocate_tensors()
    input_index = runtime.get_input_details()[0]["index"]
    output_index = runtime.get_output_details()[0]["index"]
    checks = []
    for filename in ("Eczema_19.jpg", "Carcinoma_42.jpg", "Keratosis_1.png", "Milia_54.jpg"):
        with Image.open(args.source / filename) as image:
            image = ImageOps.exif_transpose(image).convert("RGB").resize((224, 224), Image.Resampling.LANCZOS)
            batch = np.expand_dims(np.asarray(image, dtype=np.float32), 0)
        reference = np.asarray(original(batch, training=False))[0]
        runtime.set_tensor(input_index, batch)
        runtime.invoke()
        result = runtime.get_tensor(output_index)[0]
        error = float(np.max(np.abs(result - reference)))
        assert int(result.argmax()) == int(reference.argmax()), filename
        assert error < .001, (filename, error)
        checks.append(dict(sample=filename, class_index=int(result.argmax()), confidence=float(result.max()), max_error=error))
    print(json.dumps(dict(model_bytes=len(payload), checks=checks), indent=2), flush=True)
    args.output.with_suffix(".validation.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
