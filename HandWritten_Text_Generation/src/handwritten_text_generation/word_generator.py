
import argparse
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "artifacts" / "models"
OUTPUT_DIR = ROOT / "artifacts" / "generated"

decoder = tf.keras.models.load_model(
    MODEL_DIR / "decoder.keras",
    compile=False
)

label_encoder = joblib.load(
    MODEL_DIR / "label_encoder.pkl"
)

NUM_CLASSES = len(label_encoder.classes_)
LATENT_DIM = 128


def generate_word(text):
    text = text.strip()

    if not text:
        raise ValueError("Please enter a word.")

    images = []

    for character in text:
        if character == " ":
            images.append(None)
            continue

        if character not in label_encoder.classes_:
            raise ValueError(f"Unsupported character: {character}")

        class_id = label_encoder.transform([character])[0]

        z = np.zeros((1, LATENT_DIM), dtype="float32")

        label = tf.one_hot(
            [class_id], NUM_CLASSES
        )

        generated = decoder.predict(
            [z, label], verbose=0
        )[0, :, :, 0]

        pixels = np.clip(
            generated * 255, 0, 255
        ).astype("uint8")

        images.append(Image.fromarray(pixels))

    character_width = 64
    spacing = 8

    total_width = sum(
        character_width if img is None else img.width
        for img in images
    ) + spacing * (len(images) - 1)

    canvas = Image.new(
        "L", (total_width, 64), color=255
    )

    x = 0

    for img in images:
        if img is None:
            x += character_width
        else:
            canvas.paste(img, (x, 0))
            x += img.width

        x += spacing

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"word_{text}.png"
    canvas.save(output_path)

    print(f"Word generated: {text}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--text",
        required=True,
        help="Word to generate"
    )

    args = parser.parse_args()
    generate_word(args.text)
