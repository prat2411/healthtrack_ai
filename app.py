import csv
from io import StringIO

from flask import Flask, make_response, render_template, request

from model import predict_conditions


app = Flask(__name__)
PREDICTION_ERROR_MESSAGE = "Unable to predict conditions at this time"


def _predict_safely(symptoms: str) -> list[dict[str, str | float]] | None:
    """Log model errors and let the route display a friendly message."""
    try:
        return predict_conditions(symptoms)
    except (RuntimeError, ValueError):
        app.logger.exception("Model prediction failed")
        return None


@app.get("/")
def index():
    return render_template("index.html", symptoms="", error="")


@app.post("/")
def submit_symptoms():
    symptoms = request.form.get("symptoms", "").strip()

    if not symptoms:
        return render_template(
            "index.html",
            symptoms="",
            error="Please enter at least one symptom",
        )

    predictions = _predict_safely(symptoms)
    if not predictions:
        return render_template(
            "index.html",
            symptoms=symptoms,
            error=PREDICTION_ERROR_MESSAGE,
        )

    return render_template(
        "results.html",
        symptoms=symptoms,
        predictions=predictions,
    )


@app.post("/save-results")
def save_results():
    symptoms = request.form.get("symptoms", "").strip()
    if not symptoms:
        return render_template(
            "index.html",
            symptoms="",
            error="Please enter at least one symptom",
        ), 400

    predictions = _predict_safely(symptoms)

    if not predictions:
        return render_template(
            "index.html",
            symptoms=symptoms,
            error=PREDICTION_ERROR_MESSAGE,
        ), 503 if predictions is None else 422

    csv_file = StringIO(newline="")
    writer = csv.writer(csv_file)
    writer.writerow(["Potential condition", "Model confidence"])
    for prediction in predictions:
        writer.writerow(
            [prediction["condition"], f'{prediction["confidence"]}%']
        )

    response = make_response(csv_file.getvalue())
    response.headers["Content-Type"] = "text/csv; charset=utf-8"
    response.headers["Content-Disposition"] = (
        'attachment; filename="healthtrack-results.csv"'
    )
    return response


if __name__ == "__main__":
    app.run(debug=True)
