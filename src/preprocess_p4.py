from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.io import savemat
from scipy.signal import butter, savgol_filter, sosfiltfilt


session = Path(
    "data/raw/original_data_and_metada/original_data_and_metada/"
    "p2/5.12.2025_c1"
)

raw_file = session / "p2_5_12_c1.mat"
gsr_file = session / "GSR_EB_1D_52_12_93_8E.csv"
event_files = sorted(session.glob("EVENT_*.csv"))

if not event_files:
    raise FileNotFoundError("No EVENT CSV file was found in the session folder.")

# Read the raw MATLAB matrix.
with h5py.File(raw_file, "r") as mat_file:
    raw = np.asarray(mat_file["Out"])

# MATLAB stores this as channels x samples; h5py may show it transposed.
if raw.shape[1] == 35:
    raw = raw.T

if raw.shape[0] < 33:
    raise ValueError(f"Unexpected raw EEG matrix shape: {raw.shape}")

sampling_rate = 250
first_sample_after_cut = 20 * sampling_rate

# MATLAB channels 18–33 become Python indices 17–32.
eeg = raw[17:33, first_sample_after_cut:].astype(float)

notch = butter(
    2, [49 / (sampling_rate / 2), 51 / (sampling_rate / 2)],
    btype="bandstop", output="sos"
)
high_pass = butter(
    4, 0.5 / (sampling_rate / 2),
    btype="highpass", output="sos"
)
low_pass = butter(
    4, 40 / (sampling_rate / 2),
    btype="lowpass", output="sos"
)

eeg_filtered = np.vstack([
    sosfiltfilt(low_pass, sosfiltfilt(high_pass, sosfiltfilt(notch, channel)))
    for channel in eeg
])

# Read timestamp and GSR value columns; discard any non-numeric header row.
gsr = pd.read_csv(gsr_file, header=None)
gsr = gsr.apply(pd.to_numeric, errors="coerce").dropna()

if len(gsr) < 7:
    raise ValueError("The GSR file needs at least 7 numeric rows.")

gsr_filtered = savgol_filter(gsr.iloc[:, 1].to_numpy(), 7, 4)
output = Path("data/processed/p2_5.12_2024")
output.mkdir(parents=True, exist_ok=True)

savemat(output / "EEG_filtered.mat", {"eeg_filtered": eeg_filtered})
pd.DataFrame({
    "timestamp_ms": gsr.iloc[:, 0].to_numpy(),
    "gsr": gsr_filtered,
}).to_csv(output / "GSR_filtered.csv", index=False, header=False)

# The three files showed identical events, so save one copy.
pd.read_csv(event_files[0]).to_csv(
    output / "EVENT_selected.csv", index=False
)

print("Saved processed p4 session to:", output)
print("Filtered EEG shape:", eeg_filtered.shape)
print("GSR rows:", len(gsr))
print("Event file used:", event_files[0].name)