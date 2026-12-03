from pathlib import Path

import pandas as pd
from scipy.io import loadmat

session = Path(
    "data/raw/original_data_and_metada/original_data_and_metada/"
    "Filtered_p3_2025.11.03/p3_10.2"
)

eeg = loadmat(session / "EEG_filtered.mat")["eeg_filtered"]

# This CSV has no header row, so keep its first row as data.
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

print("EEG shape:", eeg.shape)
print("EEG start estimate:", eeg_start_ms)
print("Meditation sample range:", start_sample, "to", end_sample)
print("Samples before:", start_sample)
print("Samples during:", end_sample - start_sample)
print("Samples after:", eeg.shape[1] - end_sample)