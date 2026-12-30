import argparse
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "artifacts" / "models"
OUTPUT_DIR = ROOT / "artifacts" / "generated"

def sampling(args):
    z_mean, z_log_var = args
    epsilon = tf.random.normal(shape=tf.shape(z_mean))
    return z_mean + tf.exp(0.5 * z_log_var) * epsilon


encoder = tf.keras.models.load_model(
    MODEL_DIR / "encoder.keras",
    custom_objects={"sampling": sampling},
    compile=False,
    safe_mode=False
)
decoder = tf.keras.models.load_model(
    MODEL_DIR / "decoder.keras", compile=False
)
label_encoder = joblib.load(MODEL_DIR / "label_encoder.pkl")

NUM_CLASSES = len(label_encoder.classes_)
LATENT_DIM = 128


def generate_variations(character, image_path, count=5):
    class_id = label_encoder.transform([character])[0]

    image = Image.open(image_path).convert("L")
    image = image.resize((64, 64))

    image_array = np.array(
        image, dtype=np.float32
    )[None, ..., None] / 255.0

    label = tf.one_hot([class_id], NUM_CLASSES)

    mean, log_var, _ = encoder.predict(
        [image_array, label], verbose=0
    )

    epsilon = tf.random.normal((count, LATENT_DIM))
    z = mean + tf.exp(0.5 * log_var) * epsilon

    labels = tf.repeat(label, count, axis=0)
    generated = decoder.predict([z, labels], verbose=0)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for i, result in enumerate(generated, start=1):
        output = np.clip(result.squeeze() * 255, 0, 255).astype(np.uint8)
        Image.fromarray(output).save(
            OUTPUT_DIR / f"{character}_{i}.png"
        )

    print(f"Generated {count} variations of '{character}'.")
    print(f"Saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--character", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--count", type=int, default=5)

    args = parser.parse_args()

    generate_variations(
        args.character,
        args.image,
        args.count
    )