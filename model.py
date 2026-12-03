import csv
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


DATASET_PATH = Path(__file__).parent / "data" / "symptoms.csv"


def train_model() -> Pipeline:
    """Train the text classifier from the mock symptom dataset."""
    with DATASET_PATH.open(encoding="utf-8", newline="") as dataset_file:
        rows = list(csv.DictReader(dataset_file))

    symptoms = [row["symptoms"] for row in rows]
    conditions = [row["condition"] for row in rows]

    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )
    model.fit(symptoms, conditions)
    return model


model = train_model()


def predict_conditions(symptoms: str, limit: int = 3) -> list[dict[str, str | float]]:
    """Return the highest-scoring conditions for a symptom description."""
    vectorizer = model.named_steps["tfidf"]
    symptom_vector = vectorizer.transform([symptoms])

    if symptom_vector.nnz == 0:
        return []

    classifier = model.named_steps["classifier"]
    probabilities = classifier.predict_proba(symptom_vector)[0]
    ranked_predictions = sorted(
        zip(classifier.classes_, probabilities),
        key=lambda prediction: prediction[1],
        reverse=True,
    )

    return [
        {"condition": condition, "confidence": round(float(confidence) * 100, 1)}
        for condition, confidence in ranked_predictions[:limit]
    ]
