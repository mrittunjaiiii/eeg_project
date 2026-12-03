from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


files = {
    "p2": Path("data/processed/p2_5.12_2024_features.csv"),
    "p3": Path("data/processed/p3_10.2_features.csv"),
    "p4": Path("data/processed/p4_30.1_features.csv"),
}

tables = []

for participant, file_path in files.items():
    table = pd.read_csv(file_path)
    table["participant"] = participant
    tables.append(table)

data = pd.concat(tables, ignore_index=True)

feature_columns = [
    column
    for column in data.columns
    if column not in {"label", "start_sample", "participant"}
]

X = data[feature_columns].fillna(0)
y = data["label"]
groups = data["participant"]

model_template = lambda: make_pipeline(
    StandardScaler(),
    LogisticRegression(class_weight="balanced", max_iter=2000),
)

splitter = LeaveOneGroupOut()

for train_indices, test_indices in splitter.split(X, y, groups):
    model = model_template()
    model.fit(X.iloc[train_indices], y.iloc[train_indices])
    predictions = model.predict(X.iloc[test_indices])

    held_out = groups.iloc[test_indices].iloc[0]
    print(f"\nParticipant held out: {held_out}")
    print(
        classification_report(
            y.iloc[test_indices],
            predictions,
            zero_division=0,
        )
    )

# Fit a demo model on both participants and save it for the app.
final_model = model_template()
final_model.fit(X, y)

Path("models").mkdir(exist_ok=True)
joblib.dump(
    {"model": final_model, "feature_columns": feature_columns},
    "models/meditation_demo.joblib",
)

print("Saved demo model to models/meditation_demo.joblib")