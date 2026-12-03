from pathlib import Path

import pandas as pd
from scipy.io import loadmat

from features import extract_features


session = Path("data/processed/p2_5.12_2024")

eeg = loadmat(session / "EEG_filtered.mat")["eeg_filtered"]
gsr = pd.read_csv(session / "GSR_filtered.csv", header=None)
events = pd.read_csv(session / "EVENT_selected.csv")

sampling_rate = 250
eeg_start_ms = float(gsr.iloc[-1, 0]) - (
    eeg.shape[1] / sampling_rate * 1000
)

meditation_start_ms = float(
    events.loc[
        (events["event name"] == "MEDITATION")
        & (events["event type"] == "START"),
        "unix time (ms)",
    ].iloc[0]
)
meditation_end_ms = float(
    events.loc[
        (events["event name"] == "MEDITATION")
        & (events["event type"] == "END"),
        "unix time (ms)",
    ].iloc[0]
)

start_sample = round(
    (meditation_start_ms - eeg_start_ms) * sampling_rate / 1000
)
end_sample = round(
    (meditation_end_ms - eeg_start_ms) * sampling_rate / 1000
)

window_size = sampling_rate
rows = []

segments = [
    ("meditation", start_sample, end_sample),
    ("post_meditation", end_sample, eeg.shape[1]),
]

for label, segment_start, segment_end in segments:
    for position in range(
        segment_start,
        segment_end - window_size + 1,
        window_size,
    ):
        row = {}

        for channel_number, window in enumerate(
            eeg[:, position : position + window_size],
            start=1,
        ):
            channel_features = extract_features(window)

            for feature_name, value in channel_features.items():
                row[f"ch{channel_number:02d}_{feature_name}"] = value

        row["label"] = label
        row["start_sample"] = position
        rows.append(row)
output = Path("data/processed/p2_5.12_2024_features.csv")
output.parent.mkdir(parents=True, exist_ok=True)

feature_table = pd.DataFrame(rows)
feature_table.to_csv(output, index=False)

print("Saved:", output)
print("Window counts:")
print(feature_table["label"].value_counts())