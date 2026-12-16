# Student Depression Prediction — Streamlit App

Interactive machine learning web application built with **Streamlit**, **scikit-learn**, and **Plotly** to screen and analyze student depression risk from academic, lifestyle, demographic, and health indicators.

## Project Structure

- `app.py` — Streamlit application (single prediction, batch CSV scoring, dataset EDA, and model performance dashboard)
- `train_model.py` — Training and model selection pipeline comparing 5 classifiers
- `data/student_depression.csv` — Student survey dataset (4,464 records, 12 features + target)
- `models/depression_model.joblib` — Serialized best-performing scikit-learn pipeline
- `models/model_metadata.json` — Model comparison metrics, confusion matrices, feature importances, and input schema
- `requirements.txt` — Python dependencies

## Setup & Run

```powershell
# 1. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 2. (Optional) Retrain the model
python train_model.py

# 3. Launch the Streamlit UI
streamlit run app.py
```

> **Disclaimer:** This application is an educational and statistical screening tool trained on survey data. It is not a medical or clinical diagnostic instrument.
