from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parents[1]

model = joblib.load(ROOT / "models/movie_genre_model.pkl")
tfidf = joblib.load(ROOT / "models/tfidf_vectorizer.pkl")

description = ["A detective investigates a mysterious murder."]
prediction = model.predict(tfidf.transform(description))[0]

print("Predicted Genre:", prediction)