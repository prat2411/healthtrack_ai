# HealthTrack AI

I built this as a small Flask demo to try a basic symptom-to-condition model. It is for learning only, not for medical advice.

## Run it

Use Python 3.10 or newer. From the project folder, run these commands in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Model and training

The sample data is in `data/symptoms.csv`. It has 25 mock examples across five condition labels. When the app starts, `model.py` reads the CSV and trains a scikit-learn pipeline in memory. TF-IDF turns symptom text into word and two-word features, then Logistic Regression ranks the possible conditions.

There is no separate training command or saved model file. The model only knows the labels in this small dataset, so its confidence scores are not medical probabilities.

## Try it

Enter:

```text
fever cough sore throat runny nose
```

The page shows the top three conditions and their model confidence scores. For this example, the output is:

```text
Common cold — 44.2%
Seasonal allergies — 16.1%
Influenza — 15.2%
```

Use **Save results as CSV** to download the results to your computer. The app does not save them on the server.

## A few decisions

- I used Flask with regular HTML and CSS to keep the app small and easy to explain.
- I used mock data and a simple model instead of a medical API or a large language model.
- The app shows a disclaimer because these suggestions are not diagnoses.

## AI usage

I used GitHub Copilot in VS Code to help with the Flask routes, model code, page templates, styling, and this README. I checked the changes with the Flask test client and Python syntax checks, and adjusted the error handling and result display after reviewing the output.
