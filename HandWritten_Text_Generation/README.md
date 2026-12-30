# Handwritten Text Generation using Conditional Variational Autoencoder (CVAE)

A deep-learning project developed as part of the **CodSoft Machine Learning Internship**.

This project uses a Conditional Variational Autoencoder (CVAE) to learn handwritten character patterns and generate variations of individual characters. It also combines generated characters horizontally to produce word images.

## Project Overview

The model learns visual representations of handwritten characters and uses a latent space to generate new character variations.

**Main capabilities:**
- Generate handwritten character variations.
- Generate character images using a trained encoder and decoder.
- Generate word images by combining individually generated characters.
- Experiment with latent representations and character conditioning.

## Model Architecture

The project uses a Conditional Variational Autoencoder.

1. **Encoder:** Processes a character image and learns its latent representation.
2. **Latent space:** Represents learned character features using mean and variance.
3. **Sampling:** Samples a latent vector from the learned distribution.
4. **Decoder:** Uses the latent vector and character label to generate an image.

The model uses a latent dimension of 128 and supports 62 character classes: digits, uppercase letters and lowercase letters.

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Pillow
- Scikit-learn
- Joblib
- Matplotlib
- Google Colab

## Project Structure

```text
HandWritten_Text_Generation/
├── artifacts/
│   ├── checkpoints/
│   ├── generated/
│   └── models/
│       ├── encoder.keras
│       ├── decoder.keras
│       └── label_encoder.pkl
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   └── handwritten_character_generation.ipynb
├── src/
│   └── handwritten_text_generation/
│       ├── __init__.py
│       ├── data.py
│       ├── generate.py
│       └── word_generator.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup

Clone the repository and navigate to this project directory.

Create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Set the Python module path:

```powershell
$env:PYTHONPATH = "$PWD\src"
```

## Generating Characters

Run the character generation script:

```powershell
python -m handwritten_text_generation.generate
```

## Generating Words

Run the word generation script:

```powershell
python -m handwritten_text_generation.word_generator
```

Generated images are saved under `artifacts/generated/`.

## Training Notebook

The notebook used for model development and training is available at:

`notebooks/handwritten_character_generation.ipynb`

It can be opened and executed using Google Colab or Jupyter Notebook.

The trained model files are already included, so retraining is not required to run the generation scripts.

## Dataset

The raw dataset is not included in this repository. Place the required dataset in `data/raw/` before running the training notebook.

## Current Limitations

- Word generation combines independently generated character images horizontally.
- It does not currently generate continuous cursive handwriting or connected character strokes.
- Some generated character images may have fuzzy edges or visual imperfections.

## Future Improvements

- Improve character clarity and consistency.
- Explore better latent-space sampling strategies.
- Improve spacing and alignment during word generation.
- Explore connected handwriting generation.

---

**Developed as part of the CodSoft Machine Learning Internship.**