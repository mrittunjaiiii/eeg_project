# EEG Meditation State Demo

Student project prototype for exploring EEG features and meditation-state predictions.

## What it does

- Extracts features from EEG signal windows.
- Trains a machine-learning model.
- Shows predictions from a feature CSV in a Streamlit app.

## Run the app

Install packages with `pip install -r requirements.txt`, then start it with `streamlit run app.py`.

The app expects a feature CSV and a trained model. EEG data and trained model files are not included in this repository.

## Project folders

- `src/` — project Python scripts
- `app.py` — Streamlit app
- `data/` — local data folders, excluded from GitHub

## Note

This is an experimental educational demo, not a medical tool. Predictions may be inaccurate.
