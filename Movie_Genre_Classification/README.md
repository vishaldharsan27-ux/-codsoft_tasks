# Movie Genre Classification

Predict movie genres from plot descriptions using exploratory data analysis, text preprocessing, TF-IDF features, and traditional machine-learning classifiers.

## Dataset

Download the [IMDb Genre Classification dataset from Kaggle](https://www.kaggle.com/datasets/hijest/genre-classification-dataset-imdb) and place the original dataset files in `data/raw/`. Dataset files and ZIP archives are excluded from Git. Inspect the downloaded files and their columns before loading or processing them; this project does not assume a particular filename or schema.

## Planned workflow

- Explore the dataset and prepare text and labels.
- Extract TF-IDF features from plot descriptions.
- Train and compare Naive Bayes, Logistic Regression, and Support Vector Machine classifiers.
- Evaluate the models and use the selected model to predict genres for new descriptions.

## Project layout

- `data/raw/`: Original downloaded dataset.
- `data/processed/`: Cleaned or transformed data.
- `notebooks/`: Developed Google Colab notebooks.
- `src/`: Reusable Python implementation modules.
- `models/`: Trained classifiers and fitted vectorizers.
- `outputs/`: Evaluation reports, plots, and prediction results.

Install the listed dependencies in an isolated Python environment when you are ready to develop or run the project:

```bash
pip install -r requirements.txt
```
