import joblib
import pandas as pd
import streamlit as st


st.title("EEG Meditation State Demo")
st.write("Upload a feature CSV created by the project to view predicted states.")

bundle = joblib.load("models/meditation_demo.joblib")
model = bundle["model"]
feature_columns = bundle["feature_columns"]

uploaded_file = st.file_uploader(
    "Choose a feature CSV",
    type=["csv"],
)

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    missing_columns = [
        column for column in feature_columns
        if column not in data.columns
    ]

    if missing_columns:
        st.error(
            "This file does not contain all the features required by the model."
        )
    else:
        predictions = model.predict(data[feature_columns].fillna(0))

        results = pd.DataFrame({
            "Window": range(1, len(predictions) + 1),
            "Predicted state": predictions,
        })

        st.subheader("Predicted state counts")
        counts = (
            results["Predicted state"]
            .value_counts()
            .rename_axis("State")
            .reset_index(name="Windows")
        )
        st.bar_chart(counts.set_index("State"))

        st.subheader("Window-by-window predictions")
        st.dataframe(results)

        csv = results.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download predictions",
            data=csv,
            file_name="eeg_predictions.csv",
            mime="text/csv",
        )